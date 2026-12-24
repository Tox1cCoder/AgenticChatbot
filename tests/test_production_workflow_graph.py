"""Routing-v2 parent graph contract.

The parent graph owns exactly three things: it routes once per new turn, it
moves execution between specialists, and it terminates through one validated
finalizer. Nothing else may reach ``END``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langgraph.types import Command

from app.ai.workflow.contracts import (
    AgentTransition,
    RoutingDecision,
    TurnIdentity,
    WorkflowError,
    WorkflowRoutingException,
)
from app.ai.workflow.graph_builder import (
    PLANNING_ENTRY_NODE,
    SPECIALIST_NODE_NAMES,
    build_workflow_graph,
    make_route_node,
)
from app.ai.workflow.inventory import build_routing_inventory
from app.ai.workflow.planning_execution import PLANNING_NODE_NAMES
from app.ai.workflow.state import build_checkpoint_thread_id
from tests.planning_graph_support import stub_planning_node_factory

BASE_AGENT_IDS = [
    "chat_agent",
    "rag_agent",
    "search_agent",
    "image_generator_agent",
    "planning_agent",
    "canvas_agent",
]


def _inventory(custom_agents=None):
    return build_routing_inventory(base_agent_ids=BASE_AGENT_IDS, custom_agents=custom_agents or {})


def _turn_identity(conversation_id="conversation-1", turn_id="message-1") -> TurnIdentity:
    return TurnIdentity(
        request_id="request-1",
        turn_id=turn_id,
        checkpoint_thread_id=build_checkpoint_thread_id(conversation_id, turn_id),
    )


class FakeWorkflow:
    """Minimal stand-in exposing only what the graph builder consumes."""

    def __init__(self):
        self.agents = dict.fromkeys(BASE_AGENT_IDS)
        self.calls: list[str] = []

        async def _noop(state):
            return state

        for attribute in (
            "_chat_node",
            "_rag_node",
            "_search_node",
            "_image_generator_node",
            "_canvas_node",
            "_custom_agent_node",
            "_tool_node",
            "_approval_node",
            "_rag_tools_node",
        ):
            setattr(self, attribute, _noop)

        # Planning contributes six real nodes. The builder registers them from
        # this factory, so a topology test has to supply one to see the graph
        # the production builder actually produces.
        self.planning_node_factory = stub_planning_node_factory(
            base_agent_ids=tuple(BASE_AGENT_IDS)
        )

        async def _end(state):
            return "end"

        self._should_call_tools = _end
        self._should_call_rag_tools = lambda state: "end"
        self._should_call_planning_tools = lambda state: "end"
        self._should_continue_rag = lambda state: "end"
        self._should_continue_planning = lambda state: "end"
        self._route_tool_output = lambda state: "end"

    def build_transition_resolver(self):
        from app.ai.workflow.transitions import TransitionResolver

        return TransitionResolver(
            inventory=build_routing_inventory(base_agent_ids=BASE_AGENT_IDS, custom_agents={}),
            max_delegation_depth=5,
        )

    async def invoke_specialist_subgraph(self, node_name, state):  # pragma: no cover
        raise AssertionError("topology tests never execute a specialist")


@pytest.fixture
def compiled_graph():
    return build_workflow_graph(FakeWorkflow(), checkpointer=None)


def test_only_finalizer_reaches_end(compiled_graph):
    graph = compiled_graph.get_graph()
    end_sources = {edge.source for edge in graph.edges if edge.target == "__end__"}
    assert end_sources == {"finalize"}


def test_compatibility_specialists_still_end_through_finalizer(compiled_graph):
    graph = compiled_graph.get_graph()
    assert not any(edge.target == "__end__" and edge.source != "finalize" for edge in graph.edges)


def test_specialist_nodes_have_no_static_outgoing_edges(compiled_graph):
    """A node returning a dynamic Command must not also carry a static edge.

    Its declared destinations render as conditional edges, which is what makes
    the dynamic topology inspectable; a *static* edge alongside a Command is
    what would let one node execute two paths.
    """
    graph = compiled_graph.get_graph()
    for node_name in SPECIALIST_NODE_NAMES:
        outgoing = [edge for edge in graph.edges if edge.source == node_name]
        assert outgoing, node_name
        assert all(edge.conditional for edge in outgoing), node_name


def test_specialist_destinations_are_validation_or_execution_only(compiled_graph):
    graph = compiled_graph.get_graph()
    for node_name in SPECIALIST_NODE_NAMES:
        targets = {edge.target for edge in graph.edges if edge.source == node_name}
        assert "__end__" not in targets
        assert targets <= {
            "validate_output",
            "finalize",
            "resolve_transition",
            "tools",
            "approval",
            "rag_tools",
            *PLANNING_NODE_NAMES,
        }, (node_name, targets)


def test_finalize_is_the_only_static_terminal_edge(compiled_graph):
    graph = compiled_graph.get_graph()
    terminal = [edge for edge in graph.edges if edge.target == "__end__"]
    assert len(terminal) == 1
    assert terminal[0].source == "finalize"
    assert terminal[0].conditional is False


def test_graph_starts_at_the_route_node(compiled_graph):
    graph = compiled_graph.get_graph()
    assert {edge.target for edge in graph.edges if edge.source == "__start__"} == {"route"}


def test_graph_registers_validation_and_finalization_nodes(compiled_graph):
    nodes = set(compiled_graph.get_graph().nodes)
    assert {"route", "validate_output", "finalize", "resolve_transition"} <= nodes
    assert nodes >= SPECIALIST_NODE_NAMES


def test_transition_resolver_is_the_only_route_between_specialists(compiled_graph):
    """Every specialist can reach the resolver, and the resolver reaches them.

    No specialist targets another specialist directly: moving execution between
    agents is one component's job.
    """
    graph = compiled_graph.get_graph()
    for node_name in SPECIALIST_NODE_NAMES:
        targets = {edge.target for edge in graph.edges if edge.source == node_name}
        assert not (targets & SPECIALIST_NODE_NAMES), (node_name, targets)

    resolver_targets = {edge.target for edge in graph.edges if edge.source == "resolve_transition"}
    assert resolver_targets >= SPECIALIST_NODE_NAMES
    assert "__end__" not in resolver_targets


# ----------------------------------------------------------------------
# route node
# ----------------------------------------------------------------------


async def _build_context(state, inventory):
    return SimpleNamespace(serialized_json="{}", inventory_version=inventory.version)


def _runtime(routing_service, inventory=None):
    return SimpleNamespace(
        context=SimpleNamespace(
            routing_service=routing_service,
            inventory=inventory or _inventory(),
            build_routing_context=_build_context,
        )
    )


class FakeRoutingService:
    def __init__(self, decision=None, error=None):
        self.decision = decision
        self.error = error
        self.route = AsyncMock(side_effect=self._route)

    async def _route(self, *args, **kwargs):
        if self.error is not None:
            raise self.error
        return self.decision

    async def build_context(self, **kwargs):
        return None


async def test_route_node_returns_command_with_immutable_decision():
    decision = RoutingDecision(agent_id="search_agent", confidence=0.9, reason="current info")
    service = FakeRoutingService(decision=decision)
    node = make_route_node()

    command = await node({"turn_identity": _turn_identity(), "messages": []}, _runtime(service))

    assert isinstance(command, Command)
    assert command.goto == "search_agent"
    assert command.update["routing_decision"] == decision
    assert command.update["active_agent_id"] == "search_agent"
    assert command.update["execution_phase"] == "executing"
    assert command.update["agent_history"] == [
        AgentTransition(from_agent_id=None, to_agent_id="search_agent", source="router")
    ]


async def test_route_node_resolves_custom_targets_to_the_shared_node():
    inventory = _inventory(
        {"custom_agent:alpha": {"runtime_agent_id": "custom_agent:alpha", "name": "Alpha"}}
    )
    service = FakeRoutingService(
        decision=RoutingDecision(agent_id="custom_agent:alpha", confidence=0.8, reason="attached")
    )
    node = make_route_node()

    command = await node(
        {"turn_identity": _turn_identity(), "messages": []}, _runtime(service, inventory)
    )

    assert command.goto == "custom_agent"
    assert command.update["active_agent_id"] == "custom_agent:alpha"


async def test_ordinary_chat_enters_chat_without_a_router_model_call():
    from app.ai.workflow.routing import RoutingContext

    service = FakeRoutingService(
        error=WorkflowRoutingException(
            WorkflowError(code="routing_timeout", retriable=True, request_id="request-1")
        )
    )
    runtime = _runtime(service)

    async def build_context(state, inventory):
        return RoutingContext(message="Explain how a rainbow forms.")

    runtime.context.build_routing_context = build_context
    command = await make_route_node()({"turn_identity": _turn_identity()}, runtime)

    assert command.goto == "chat_agent"
    assert command.update["routing_decision"].agent_id == "chat_agent"
    service.route.assert_not_awaited()


async def test_reply_only_rejects_a_web_request_before_calling_any_model():
    from app.ai.workflow.routing import RoutingContext

    service = FakeRoutingService()
    runtime = _runtime(service)

    async def build_context(state, inventory):
        return RoutingContext(message="https://example.test/weather")

    runtime.context.build_routing_context = build_context
    command = await make_route_node()(
        {"turn_identity": _turn_identity(), "response_mode": "answer_only"}, runtime
    )

    assert command.goto == "finalize"
    assert command.update["workflow_error"].code == "response_mode_conflict"
    service.route.assert_not_awaited()


async def test_route_node_records_the_inventory_version():
    inventory = _inventory()
    service = FakeRoutingService(
        decision=RoutingDecision(agent_id="chat_agent", confidence=0.5, reason="general")
    )
    command = await make_route_node()(
        {"turn_identity": _turn_identity(), "messages": []}, _runtime(service, inventory)
    )
    assert command.update["routing_inventory_version"] == inventory.version


def _routing_failure(code: str) -> WorkflowRoutingException:
    error = WorkflowError(code=code, retriable=True, request_id="request-1")
    return WorkflowRoutingException(error)


def _state():
    return {"turn_identity": _turn_identity(), "messages": []}


# A chat-eligible turn that still reaches the router: by default only a bare link
# does, because every other ordinary conversation enters Chat directly.
ROUTED_CHAT_MESSAGE = "https://example.test/review"


async def _routable_chat_context(state, inventory, **overrides):
    from app.ai.workflow.routing import RoutingContext

    return RoutingContext(
        message=overrides.pop("message", ROUTED_CHAT_MESSAGE),
        inventory_version=inventory.version,
        **overrides,
    )


def _degradable_runtime(routing_service, inventory=None, **context_overrides):
    async def _build(state, inv):
        return await _routable_chat_context(state, inv, **context_overrides)

    return SimpleNamespace(
        context=SimpleNamespace(
            routing_service=routing_service,
            inventory=inventory or _inventory(),
            build_routing_context=_build,
        )
    )


def _assert_degraded_to_chat(command, inventory):
    assert command.goto == inventory.resolve_node("chat_agent")
    assert command.update["active_agent_id"] == "chat_agent"
    assert command.update["routing_decision"].agent_id == "chat_agent"
    assert command.update["routing_inventory_version"] == inventory.version
    assert command.update["execution_phase"] == "executing"
    assert command.update["agent_history"] == [
        AgentTransition(from_agent_id=None, to_agent_id="chat_agent", source="router_degraded")
    ]
    assert "workflow_error" not in command.update


@pytest.mark.parametrize(
    "code",
    [
        "routing_provider_unavailable",
        "routing_timeout",
        "routing_invalid_output",
        "routing_target_unavailable",
    ],
)
async def test_a_routing_failure_degrades_to_an_eligible_chat_agent(code, caplog):
    inventory = _inventory()
    service = FakeRoutingService(error=_routing_failure(code))

    command = await make_route_node()(_state(), _degradable_runtime(service, inventory))

    _assert_degraded_to_chat(command, inventory)
    assert command.update["router_degraded_reason"] == code
    assert code in caplog.text


async def test_a_degraded_route_publishes_the_existing_agent_selected_event():
    from app.services.event_streaming.events import make_event
    from app.services.event_streaming.graph_public_projection import (
        GraphPublicStreamProjector,
        StreamProjectionContext,
    )

    service = FakeRoutingService(error=_routing_failure("routing_timeout"))
    command = await make_route_node()(_state(), _degradable_runtime(service))
    projector = GraphPublicStreamProjector()
    update = make_event(
        "state_snapshot",
        sequence=0,
        node="route",
        data={"kind": "values", "values": command.update, "active_agent_id": command.goto},
    )

    public = list(projector.map_event(update, StreamProjectionContext()))

    selected = [event for event in public if event.type == "agent_selected"]
    assert len(selected) == 1
    assert (selected[0].agent or selected[0].data.get("agent")) == "chat_agent"
    assert selected[0].data["router_degraded"] is True
    assert selected[0].data["router_degraded_reason"] == "routing_timeout"


async def test_an_unresolvable_nominated_node_degrades_to_chat():
    inventory = _inventory()
    service = FakeRoutingService(
        decision=RoutingDecision(agent_id="not_in_inventory", confidence=0.9, reason="x")
    )

    command = await make_route_node()(_state(), _degradable_runtime(service, inventory))

    _assert_degraded_to_chat(command, inventory)


def _configuration_failure(cause: str) -> WorkflowRoutingException:
    error = WorkflowError(
        code="routing_provider_unavailable",
        retriable=False,
        request_id="request-1",
        details={"cause": cause},
    )
    return WorkflowRoutingException(error)


@pytest.mark.parametrize(
    "cause", ["provider_fallback", "missing_credentials", "missing_model", "missing_capabilities"]
)
async def test_a_router_configuration_error_fails_instead_of_degrading(cause):
    service = FakeRoutingService(error=_configuration_failure(cause))

    command = await make_route_node()(_state(), _degradable_runtime(service))

    assert command.goto == "finalize"
    error = command.update["workflow_error"]
    assert (error.code, error.details["cause"]) == ("routing_provider_unavailable", cause)
    assert "active_agent_id" not in command.update


@pytest.mark.parametrize(
    ("state_overrides", "context_overrides"),
    [
        ({"project_scoped": True}, {}),
        ({}, {"previous_final_agent_id": "search_agent"}),
        ({}, {"attachment_count": 1}),
        ({}, {"truncated_fields": ("documents",)}),
    ],
    ids=["project", "previous-specialist", "attachment", "documents-truncated"],
)
async def test_a_turn_that_needs_a_specialist_fails_instead_of_degrading(
    state_overrides, context_overrides
):
    service = FakeRoutingService(error=_routing_failure("routing_timeout"))
    state = {**_state(), **state_overrides}

    command = await make_route_node()(state, _degradable_runtime(service, **context_overrides))

    assert command.goto == "finalize"
    assert command.update["workflow_error"].code == "routing_timeout"
    assert "routing_decision" not in command.update


def _inventory_with_chat(*, enabled: bool = True, attached: bool = True, present: bool = True):
    from app.ai.workflow.inventory import AgentDescriptor, RoutingInventory

    descriptors = [
        AgentDescriptor(agent_id=agent_id, display_name=agent_id, kind="base")
        for agent_id in BASE_AGENT_IDS
        if agent_id != "chat_agent"
    ]
    if present:
        descriptors.append(
            AgentDescriptor(
                agent_id="chat_agent",
                display_name="Chat",
                kind="base",
                enabled=enabled,
                attached=attached,
            )
        )
    return RoutingInventory.from_descriptors(descriptors)


@pytest.mark.parametrize(
    "chat",
    [{"present": False}, {"enabled": False}, {"attached": False}],
    ids=["missing", "disabled", "detached"],
)
async def test_an_ineligible_chat_agent_keeps_the_original_routing_error(chat):
    inventory = _inventory_with_chat(**chat)
    service = FakeRoutingService(error=_routing_failure("routing_timeout"))

    command = await make_route_node()(_state(), _degradable_runtime(service, inventory))

    assert command.goto == "finalize"
    assert command.update["execution_phase"] == "failed"
    assert command.update["workflow_error"].code == "routing_timeout"
    assert "active_agent_id" not in command.update
    assert "routing_decision" not in command.update


async def test_missing_routing_runtime_is_a_wiring_failure_not_a_degradation():
    runtime = SimpleNamespace(
        context=SimpleNamespace(
            routing_service=None,
            inventory=_inventory(),
            build_routing_context=_build_context,
        )
    )

    command = await make_route_node()(_state(), runtime)

    assert command.goto == "finalize"
    assert command.update["workflow_error"].code == "routing_provider_unavailable"
    assert "active_agent_id" not in command.update


async def test_a_missing_context_builder_is_a_wiring_failure_not_a_degradation():
    service = FakeRoutingService(error=_routing_failure("routing_timeout"))
    runtime = SimpleNamespace(
        context=SimpleNamespace(routing_service=service, inventory=_inventory())
    )

    command = await make_route_node()(_state(), runtime)

    assert command.goto == "finalize"
    assert command.update["workflow_error"].code == "routing_provider_unavailable"
    service.route.assert_not_awaited()


async def test_cancelling_the_turn_during_routing_stays_cancellation():
    import asyncio

    service = FakeRoutingService(error=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await make_route_node()(_state(), _runtime(service))


@pytest.mark.parametrize(
    "message",
    [
        "Search the web for the latest review",
        "Busca en la web las últimas reseñas",
        "Tìm trên web các đánh giá mới nhất",
        "ウェブで最新のレビューを検索して",
    ],
)
async def test_an_ordinary_web_question_enters_chat_the_same_way_in_every_language(message):
    async def _context_with_message(state, inventory):
        return await _routable_chat_context(state, inventory, message=message)

    service = FakeRoutingService()
    inventory = _inventory()
    runtime = SimpleNamespace(
        context=SimpleNamespace(
            routing_service=service,
            inventory=inventory,
            build_routing_context=_context_with_message,
        )
    )

    command = await make_route_node()(_state(), runtime)

    service.route.assert_not_awaited()
    assert command.update["routing_decision"].agent_id == "chat_agent"


async def test_degraded_routing_preserves_a_link_request():
    async def _context_with_message(state, inventory):
        return await _routable_chat_context(state, inventory)

    inventory = _inventory()
    runtime = SimpleNamespace(
        context=SimpleNamespace(
            routing_service=FakeRoutingService(error=_routing_failure("routing_timeout")),
            inventory=inventory,
            build_routing_context=_context_with_message,
        )
    )

    command = await make_route_node()(_state(), runtime)

    decision = command.update["routing_decision"]
    assert decision.agent_id == "chat_agent"
    assert decision.requires_web is True
    assert decision.research_mode == "quick"


# ----------------------------------------------------------------------
# model routing metrics
# ----------------------------------------------------------------------


def test_provider_routing_is_labelled_as_provider_backed():
    from app.observability.routing import RoutingMetricsRecorder

    recorder = RoutingMetricsRecorder()
    recorder.routing_completed(
        agent_id="search_agent",
        provider="gemini",
        model="m",
        inventory_version="v" * 64,
        attempts=1,
        latency_ms=12.0,
        schema_ok=True,
    )

    assert recorder.export()["counters"]["routing.decided_by.provider"] == 1


# ----------------------------------------------------------------------
# turn isolation
# ----------------------------------------------------------------------


def test_every_turn_gets_its_own_checkpoint_thread():
    first = build_checkpoint_thread_id("conversation-1", "message-1")
    second = build_checkpoint_thread_id("conversation-1", "message-2")
    assert first == "routing-v2:conversation-1:message-1"
    assert second == "routing-v2:conversation-1:message-2"
    assert first != second


def test_state_has_no_legacy_routing_vocabulary():
    from app.ai.workflow.state import WorkflowState

    for forbidden in ("selected_agent", "last_agent", "delegation_count"):
        assert forbidden not in WorkflowState.__annotations__


def test_every_planning_node_is_registered_and_no_tool_stage_remains(compiled_graph):
    """Planning is six parent nodes. A planning tool stage is the old bug."""
    nodes = set(compiled_graph.get_graph().nodes)

    assert set(PLANNING_NODE_NAMES) <= nodes
    assert "planning_tools" not in nodes
    assert "planning_agent" not in nodes


def test_the_router_enters_planning_at_the_model_node(compiled_graph):
    """``planning_agent`` is a public agent ID; ``planning_model`` is its node.

    Entering ``planning_collect`` or ``planning_package`` instead would answer
    the turn for work that never ran.
    """
    inventory = _inventory()
    assert inventory.resolve_node("planning_agent") == PLANNING_ENTRY_NODE
    assert PLANNING_ENTRY_NODE in SPECIALIST_NODE_NAMES

    graph = compiled_graph.get_graph()
    route_targets = {edge.target for edge in graph.edges if edge.source == "route"}
    assert PLANNING_ENTRY_NODE in route_targets

    resolver_targets = {edge.target for edge in graph.edges if edge.source == "resolve_transition"}
    assert PLANNING_ENTRY_NODE in resolver_targets


def test_no_planning_node_reaches_end_directly(compiled_graph):
    graph = compiled_graph.get_graph()
    for node_name in PLANNING_NODE_NAMES:
        targets = {edge.target for edge in graph.edges if edge.source == node_name}
        assert "__end__" not in targets, node_name


def test_the_planning_package_node_revalidates_before_publication(compiled_graph):
    """Planning writes the public answer itself, so it is validated again."""
    graph = compiled_graph.get_graph()
    targets = {edge.target for edge in graph.edges if edge.source == "planning_package"}
    assert "validate_output" in targets
