"""Whole turns through the real routing-v2 graph, start to finish.

Every other suite pins one component. This one compiles the actual parent
graph against a real checkpointer and runs turns through it, because the
invariants that matter most are the ones no single component owns: that a turn
routes once, that only the finalizer reaches END, that a handoff moves the
active agent without touching the initial decision, that a failed turn
publishes nothing, and that two turns never see each other's state.

Only the model and the specialist loops are faked. Routing, transitions,
validation, finalization, persistence of graph state, and the topology itself
are the real implementations.

Scope note, so a green run is not read as more than it is: HITL resume across
a fresh process, planning worker fan-out, and streamed/non-streamed parity are
NOT covered here — they need the Task 7/8 cutover first, and are listed in the
plan's open items rather than silently omitted.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command

from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole
from app.ai.workflow.contracts import (
    AgentTransition,
    OutcomeProvenance,
    PendingTransition,
    ResponseOutcome,
    RoutingDecision,
    TurnIdentity,
    WorkflowError,
    WorkflowRoutingException,
)
from app.ai.workflow.graph_builder import build_workflow_graph
from app.ai.workflow.inventory import build_routing_inventory
from app.ai.workflow.planning_execution import PLANNING_AGENT_ID
from app.ai.workflow.runtime_context import WorkflowRuntimeContext
from app.ai.workflow.state import build_checkpoint_thread_id
from tests.planning_graph_support import scripted_planning_node_factory

BASE_AGENT_IDS = [
    "chat_agent",
    "rag_agent",
    "search_agent",
    "image_generator_agent",
    "planning_agent",
    "canvas_agent",
]

SUBGRAPH_AGENT_IDS = [
    "chat_agent",
    "search_agent",
    "image_generator_agent",
    "canvas_agent",
]


# ----------------------------------------------------------------------
# harness
# ----------------------------------------------------------------------


def _response(agent_id: str, content: str) -> AgentResponse:
    return AgentResponse(
        agent_type=AgentType.CHAT,
        agent_id=agent_id,
        message=AgentMessage(role=MessageRole.ASSISTANT, content=content),
        metadata={},
    )


def _answer(agent_id: str, content: str = "answer", **provenance) -> ResponseOutcome:
    return ResponseOutcome(
        agent_id=agent_id,
        response=_response(agent_id, content),
        provenance=OutcomeProvenance(**provenance),
    )


class ScriptedRoutingService:
    """Returns one decision per turn, or raises a typed routing failure."""

    def __init__(
        self, agent_id: str | None = None, *, error: WorkflowError | None = None,
        requires_web: bool = False,
    ):
        self._agent_id = agent_id
        self._error = error
        self._requires_web = requires_web
        self.calls = 0

    async def route(self, _context, _inventory, **_kwargs) -> RoutingDecision:
        self.calls += 1
        if self._error is not None:
            raise WorkflowRoutingException(self._error)
        return RoutingDecision(
            agent_id=self._agent_id, confidence=0.9, reason="scripted for the test",
            requires_web=self._requires_web,
            research_mode="quick" if self._requires_web else "none",
        )


class ScriptedContextBuilder:
    async def build(self, request):
        return {"message": request.message}


class RoutedChatContextBuilder:
    """A chat-eligible turn that still reaches the router: a web question.

    Chat may stand in for a failed router only on such a turn; every other
    ordinary conversation enters Chat without asking the router at all.
    """

    async def build(self, request):
        from app.ai.workflow.routing import RoutingContext

        return RoutingContext(
            message="Search the web for the latest review",
            inventory_version=request.inventory.version,
        )


class ScriptedWorkflow:
    """Real graph, scripted specialists.

    ``outcomes`` maps an agent id to the outcomes it produces in order, so a
    turn can hand off once and answer on the second visit.
    """

    def __init__(self, outcomes: dict[str, list], *, on_invoke=None):
        self.agents = dict.fromkeys(BASE_AGENT_IDS)
        self._outcomes = {key: list(value) for key, value in outcomes.items()}
        self.visited: list[str] = []
        self.states_seen: list[dict] = []
        self._on_invoke = on_invoke

        # Planning answers through its own nodes, so it is scripted from the
        # same ``outcomes`` mapping as every other specialist rather than
        # through ``invoke_specialist_subgraph``. RAG is an ordinary subgraph
        # specialist now -- there is no parent-level stage left to script.
        self.planning_node_factory = scripted_planning_node_factory(self._planning_model_turn)

    def _next(self, agent_id, state):
        self.visited.append(str(agent_id))
        self.states_seen.append(dict(state))
        if self._on_invoke is not None:
            self._on_invoke(agent_id, state)
        queue = self._outcomes.get(str(agent_id))
        return queue.pop(0) if queue else _answer(str(agent_id))

    async def _planning_model_turn(self, state):
        """One scripted Planning model turn.

        A queued ``PendingTransition`` becomes a ``hand_off`` call, which is how
        Planning delegates now: the model asks and the resolver decides.
        """
        outcome = self._next(PLANNING_AGENT_ID, state)
        if isinstance(outcome, PendingTransition):
            return SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        {
                            "name": "hand_off",
                            "id": outcome.tool_call_id,
                            "args": {
                                "to_agent_id": outcome.to_agent_id,
                                "reason": outcome.reason,
                            },
                        }
                    ],
                ),
                metadata={},
            )
        return SimpleNamespace(
            message=SimpleNamespace(content=outcome.response.message.content, tool_calls=[]),
            metadata={},
        )

    async def invoke_specialist_subgraph(self, _node_name, state):
        outcome = self._next(state.get("active_agent_id"), state)
        if isinstance(outcome, PendingTransition):
            # Run the handoff through a real subgraph, because that is what
            # makes it a parent command: LangGraph rewrites the namespace one
            # level up as the exception bubbles, and the wrapper never sees it.
            await _handoff_subgraph(outcome).ainvoke({})
            raise AssertionError("the handoff command did not leave the subgraph")
        return outcome

    def build_transition_resolver(self):
        from app.ai.workflow.transitions import TransitionResolver

        return TransitionResolver(
            inventory=build_routing_inventory(base_agent_ids=BASE_AGENT_IDS, custom_agents={}),
            max_delegation_depth=2,
        )


def _initial_state(
    *,
    conversation_id: str = "conversation-1",
    turn_id: str = "message-1",
    user_id: str = "user-1",
    device_id: str = "device-1",
) -> dict:
    from langchain_core.messages import HumanMessage

    return {
        "turn_identity": TurnIdentity(
            request_id=f"request-{turn_id}",
            turn_id=turn_id,
            checkpoint_thread_id=build_checkpoint_thread_id(conversation_id, turn_id),
        ),
        "messages": [HumanMessage(content="hello")],
        "assistant_message_id": f"assistant-{turn_id}",
        "conversation_id": conversation_id,
        "user_id": user_id,
        "device_id": device_id,
        "agent_history": [],
        "execution_phase": "routing",
    }


async def _run_turn(
    workflow: ScriptedWorkflow,
    routing_service: ScriptedRoutingService,
    *,
    checkpointer=None,
    state: dict | None = None,
    custom_agents: dict | None = None,
    inventory=None,
    disabled_agent_ids: set[str] | None = None,
    context_builder=None,
):
    """Compile the real graph and run one whole turn through it."""
    saver = checkpointer or InMemorySaver()
    graph = build_workflow_graph(
        workflow, checkpointer=saver, context_schema=WorkflowRuntimeContext
    )
    turn_state = state or _initial_state()
    context = WorkflowRuntimeContext(
        routing_service=routing_service,
        inventory=inventory or build_routing_inventory(
            base_agent_ids=BASE_AGENT_IDS,
            custom_agents=custom_agents or {},
            disabled_agent_ids=disabled_agent_ids,
        ),
        routing_context_builder=context_builder or ScriptedContextBuilder(),
    )
    config = {
        "configurable": {"thread_id": turn_state["turn_identity"].checkpoint_thread_id},
        "recursion_limit": 30,
    }
    final = await graph.ainvoke(turn_state, config=config, context=context)
    return final, saver


# ----------------------------------------------------------------------
# every specialist completes a whole turn
# ----------------------------------------------------------------------


@pytest.mark.parametrize("agent_id", BASE_AGENT_IDS)
async def test_a_turn_completes_through_every_base_specialist(agent_id):
    workflow = ScriptedWorkflow({agent_id: [_answer(agent_id, "the answer")]})
    routing = ScriptedRoutingService(agent_id)

    final, _ = await _run_turn(workflow, routing)

    assert final["execution_phase"] == "completed"
    assert final["final_agent_id"] == agent_id
    assert final["response"].message.content == "the answer"


async def test_a_turn_completes_through_a_dynamic_custom_specialist():
    custom_id = "custom_agent:writer"
    custom_agents = {custom_id: {"name": "Writer", "description": "writes", "enabled": True}}
    workflow = ScriptedWorkflow({custom_id: [_answer(custom_id, "custom answer")]})
    routing = ScriptedRoutingService(custom_id)

    final, _ = await _run_turn(workflow, routing, custom_agents=custom_agents)

    assert final["execution_phase"] == "completed"
    assert final["final_agent_id"] == custom_id


async def test_the_router_runs_exactly_once_per_turn():
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent")]})
    routing = ScriptedRoutingService("chat_agent")

    await _run_turn(workflow, routing)

    assert routing.calls == 1


# ----------------------------------------------------------------------
# handoffs
# ----------------------------------------------------------------------


def _pending(to_agent: str, *, from_agent: str = "chat_agent", call_id: str = "call-1"):
    """The state the real hand_off tool leaves behind.

    The tool returns ``Command(graph=PARENT, goto="resolve_transition")`` with
    this update, so it reaches the resolver without passing through the
    specialist wrapper at all. Seeding it is what makes these end-to-end rather
    than a re-test of the tool, which ``test_agent_transitions`` already owns.
    """
    return PendingTransition(
        from_agent_id=from_agent,
        to_agent_id=to_agent,
        tool_call_id=call_id,
        tool_message_id=f"handoff:{call_id}",
        reason="better suited",
    )


def _handoff_subgraph(pending: PendingTransition):
    """A one-node subgraph whose node returns the real hand_off command."""

    def emit(_state):
        return Command(
            graph=Command.PARENT,
            update={"pending_transition": pending},
            goto="resolve_transition",
        )

    graph = StateGraph(dict)
    graph.add_node("hand_off", emit)
    graph.add_edge(START, "hand_off")
    return graph.compile()


async def _run_handoff(workflow, *, pending, active="chat_agent", history=None):
    """Route to ``active``, which hands off, and let the resolver decide.

    The handoff arrives the way production delivers it: as a parent command
    raised out of the specialist subgraph, bypassing the wrapper entirely.
    """
    state = _initial_state()
    if history is not None:
        state["agent_history"] = history

    workflow._outcomes.setdefault(active, [pending])
    final, _ = await _run_turn(workflow, ScriptedRoutingService(active), state=state)
    return final


async def test_an_accepted_handoff_moves_the_active_agent_and_keeps_the_decision():
    workflow = ScriptedWorkflow({"search_agent": [_answer("search_agent", "searched")]})

    final = await _run_handoff(workflow, pending=_pending("search_agent"))

    assert final["routing_decision"].agent_id == "chat_agent", (
        "the initial decision is immutable; a handoff records a transition"
    )
    assert final["final_agent_id"] == "search_agent"
    assert workflow.visited == ["chat_agent", "search_agent"]


async def test_an_accepted_handoff_appends_one_ordered_transition():
    workflow = ScriptedWorkflow({"search_agent": [_answer("search_agent")]})

    final = await _run_handoff(workflow, pending=_pending("search_agent"))

    assert [(t.from_agent_id, t.to_agent_id) for t in final["agent_history"]] == [
        (None, "chat_agent"),
        ("chat_agent", "search_agent"),
    ]
    assert final["agent_history"][0].source == "router"
    assert final["agent_history"][1].source == "handoff"


async def test_a_self_handoff_is_refused():
    """Delegating to yourself is a control-plane error, not a retry."""
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "carried on")]})

    final = await _run_handoff(workflow, pending=_pending("chat_agent"))

    assert final["final_agent_id"] == "chat_agent"
    assert [t.to_agent_id for t in final["agent_history"]] == ["chat_agent"], (
        "a refused handoff must not append a transition"
    )


async def test_a_handoff_to_an_agent_that_already_answered_is_refused():
    """One agent per turn: a cycle is how a turn fails to terminate."""
    workflow = ScriptedWorkflow({"search_agent": [_answer("search_agent")]})
    history = [
        AgentTransition(from_agent_id=None, to_agent_id="chat_agent", source="router"),
        AgentTransition(
            from_agent_id="chat_agent",
            to_agent_id="search_agent",
            source="handoff",
            tool_call_id="c1",
        ),
    ]

    final = await _run_handoff(
        workflow,
        pending=_pending("chat_agent", from_agent="search_agent", call_id="c2"),
        active="search_agent",
        history=history,
    )

    assert final["final_agent_id"] == "search_agent"
    assert len([t for t in final["agent_history"] if t.source == "handoff"]) == 1


async def test_handoff_depth_is_bounded():
    """Past the configured depth the turn answers rather than delegating on."""
    workflow = ScriptedWorkflow({"canvas_agent": [_answer("canvas_agent")]})
    history = [
        AgentTransition(from_agent_id=None, to_agent_id="chat_agent", source="router"),
        AgentTransition(
            from_agent_id="chat_agent",
            to_agent_id="rag_agent",
            source="handoff",
            tool_call_id="a",
        ),
        AgentTransition(
            from_agent_id="rag_agent",
            to_agent_id="search_agent",
            source="handoff",
            tool_call_id="b",
        ),
    ]

    final = await _run_handoff(
        workflow,
        pending=_pending("canvas_agent", from_agent="search_agent", call_id="c"),
        active="search_agent",
        history=history,
    )

    accepted = [t for t in final["agent_history"] if t.source == "handoff"]
    assert len(accepted) == 2, "the depth limit did not bound the delegation chain"
    assert final["final_agent_id"] == "search_agent"


def test_a_handoff_reaches_the_resolver_without_a_specialist_outcome():
    """The wrapper has no handoff branch, and must not grow one back.

    A handoff is a parent command, not a value the specialist returns. A
    wrapper branch for it would be a second way to move between agents, which
    is exactly what the single transition resolver exists to prevent.
    """
    import ast
    import pathlib

    source = (
        pathlib.Path(__file__).resolve().parent.parent
        / "app"
        / "ai"
        / "workflow"
        / "specialists.py"
    ).read_text(encoding="utf-8")
    literals = {
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }

    assert "HandoffOutcome" not in source
    assert "resolve_transition" not in literals, (
        "a specialist wrapper must not be able to name the resolver as a target"
    )


# ----------------------------------------------------------------------
# failure paths publish nothing
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "routing_timeout",
        "routing_provider_unavailable",
        "routing_invalid_output",
        "routing_target_unavailable",
    ],
)
async def test_a_router_failure_degrades_to_chat_and_answers(code):
    """A routing hiccup must not cost the user an answer when Chat can take it."""
    error = WorkflowError(code=code, retriable=True, request_id="request-message-1")
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "the answer")]})
    routing = ScriptedRoutingService(error=error)

    final, _ = await _run_turn(workflow, routing, context_builder=RoutedChatContextBuilder())

    assert final["execution_phase"] == "completed"
    assert workflow.visited == ["chat_agent"]
    assert final["final_agent_id"] == "chat_agent"
    assert final["response"].message.content == "the answer"
    assert final["agent_history"][0].source == "router_degraded"
    routing_metadata = final["response"].metadata["workflow"]["routing"]
    assert routing_metadata["router_degraded"] is True
    assert routing_metadata["router_degraded_reason"] == code


async def test_a_router_failure_on_a_specialist_turn_ends_with_a_typed_error():
    """Chat does not answer for a turn the router had to decide."""
    error = WorkflowError(code="routing_timeout", retriable=True, request_id="request-message-1")
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "the answer")]})

    final, _ = await _run_turn(workflow, ScriptedRoutingService(error=error))

    assert final["execution_phase"] == "failed"
    assert workflow.visited == []
    assert final["workflow_error"].code == "routing_timeout"


@pytest.mark.parametrize(
    "code",
    [
        "routing_timeout",
        "routing_provider_unavailable",
        "routing_invalid_output",
        "routing_target_unavailable",
    ],
)
async def test_a_router_failure_without_an_eligible_chat_ends_with_a_typed_error(code):
    error = WorkflowError(code=code, retriable=True, request_id="request-message-1")
    workflow = ScriptedWorkflow({})

    final, _ = await _run_turn(
        workflow, ScriptedRoutingService(error=error), disabled_agent_ids={"chat_agent"}
    )

    assert final["execution_phase"] == "failed"
    assert final["workflow_error"].code == code
    assert workflow.visited == [], "a failed route must not execute a specialist"
    assert final.get("routing_decision") is None
    assert final.get("final_agent_id") is None


async def test_a_failed_turn_publishes_no_assistant_text():
    error = WorkflowError(
        code="routing_provider_unavailable", retriable=True, request_id="request-message-1"
    )
    final, _ = await _run_turn(
        ScriptedWorkflow({}),
        ScriptedRoutingService(error=error),
        disabled_agent_ids={"chat_agent"},
    )

    assert final["response"].message.content == ""
    assert not [message for message in final["messages"] if getattr(message, "type", None) == "ai"]


async def test_an_unknown_routing_target_degrades_to_chat_instead_of_guessing():
    """The nominated target is never reinterpreted; Chat takes the turn instead."""
    workflow = ScriptedWorkflow({})
    routing = ScriptedRoutingService("no_such_agent")

    final, _ = await _run_turn(workflow, routing, context_builder=RoutedChatContextBuilder())

    assert workflow.visited == ["chat_agent"]
    assert final["final_agent_id"] == "chat_agent"
    assert final["agent_history"][0].source == "router_degraded"


# ----------------------------------------------------------------------
# validation and finalization are mandatory
# ----------------------------------------------------------------------


async def test_an_empty_answer_fails_validation_rather_than_publishing():
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "")]})
    final, _ = await _run_turn(workflow, ScriptedRoutingService("chat_agent"))

    assert final["execution_phase"] == "failed"
    assert final["workflow_error"].code == "response_validation_failed"


async def test_a_completed_turn_appends_exactly_one_assistant_message():
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "just one")]})
    final, _ = await _run_turn(workflow, ScriptedRoutingService("chat_agent"))

    assistant = [message for message in final["messages"] if getattr(message, "type", None) == "ai"]
    assert len(assistant) == 1
    assert assistant[0].content == "just one"
    assert assistant[0].id == "assistant-message-1"


async def test_the_finalizer_records_all_three_agent_identities():
    """Initial, active, and final are separate facts after a handoff."""
    workflow = ScriptedWorkflow({"search_agent": [_answer("search_agent")]})

    final = await _run_handoff(workflow, pending=_pending("search_agent"))

    workflow_metadata = final["response"].metadata["workflow"]
    assert workflow_metadata["initial_agent_id"] == "chat_agent"
    assert workflow_metadata["active_agent_id"] == "search_agent"
    assert workflow_metadata["final_agent_id"] == "search_agent"


async def test_the_published_message_is_the_finalized_response():
    """One text, one place it comes from. The terminal message and the
    response the service persists must not be able to disagree."""
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "exact text")]})
    final, _ = await _run_turn(workflow, ScriptedRoutingService("chat_agent"))

    terminal = [message for message in final["messages"] if getattr(message, "type", None) == "ai"]
    assert len(terminal) == 1
    assert terminal[0].content == final["response"].message.content == "exact text"


# ----------------------------------------------------------------------
# turn isolation
# ----------------------------------------------------------------------


async def test_each_turn_gets_its_own_checkpoint_thread():
    saver = InMemorySaver()
    for turn_id in ("message-1", "message-2"):
        await _run_turn(
            ScriptedWorkflow({"chat_agent": [_answer("chat_agent")]}),
            ScriptedRoutingService("chat_agent"),
            checkpointer=saver,
            state=_initial_state(turn_id=turn_id),
        )

    threads = {
        checkpoint.config["configurable"]["thread_id"] async for checkpoint in saver.alist(None)
    }
    assert threads == {
        "routing-v2:conversation-1:message-1",
        "routing-v2:conversation-1:message-2",
    }


async def test_a_new_turn_does_not_inherit_the_previous_turns_agent():
    """Per-turn threads exist so an append reducer cannot read an older turn."""
    saver = InMemorySaver()
    await _run_turn(
        ScriptedWorkflow({"canvas_agent": [_answer("canvas_agent")]}),
        ScriptedRoutingService("canvas_agent"),
        checkpointer=saver,
        state=_initial_state(turn_id="message-1"),
    )
    final, _ = await _run_turn(
        ScriptedWorkflow({"chat_agent": [_answer("chat_agent")]}),
        ScriptedRoutingService("chat_agent"),
        checkpointer=saver,
        state=_initial_state(turn_id="message-2"),
    )

    assert final["final_agent_id"] == "chat_agent"
    assert len(final["agent_history"]) == 1


async def test_concurrent_turns_do_not_leak_user_or_device_context():
    seen: list[tuple[str, str, str]] = []

    def record(agent_id, state):
        seen.append((str(agent_id), str(state.get("user_id")), str(state.get("device_id"))))

    async def one(turn_id, user_id, device_id, agent_id):
        workflow = ScriptedWorkflow({agent_id: [_answer(agent_id)]}, on_invoke=record)
        return await _run_turn(
            workflow,
            ScriptedRoutingService(agent_id),
            state=_initial_state(
                conversation_id=f"conversation-{turn_id}",
                turn_id=turn_id,
                user_id=user_id,
                device_id=device_id,
            ),
        )

    left, right = await asyncio.gather(
        one("message-a", "user-a", "device-a", "search_agent"),
        one("message-b", "user-b", "device-b", "canvas_agent"),
    )

    assert left[0]["final_agent_id"] == "search_agent"
    assert right[0]["final_agent_id"] == "canvas_agent"
    assert ("search_agent", "user-a", "device-a") in seen
    assert ("canvas_agent", "user-b", "device-b") in seen
    assert not [entry for entry in seen if entry[1:] == ("user-a", "device-b")]
    assert not [entry for entry in seen if entry[1:] == ("user-b", "device-a")]


async def test_a_specialist_never_sees_another_turns_evidence():
    """Evidence is turn-scoped; a second turn starts from an empty pack."""
    saver = InMemorySaver()
    first = ScriptedWorkflow(
        {"rag_agent": [_answer("rag_agent", "grounded", evidence=({"evidence_id": "E1"},))]}
    )
    await _run_turn(
        first,
        ScriptedRoutingService("rag_agent"),
        checkpointer=saver,
        state=_initial_state(turn_id="message-1"),
    )

    second = ScriptedWorkflow({"rag_agent": [_answer("rag_agent", "second")]})
    await _run_turn(
        second,
        ScriptedRoutingService("rag_agent"),
        checkpointer=saver,
        state=_initial_state(turn_id="message-2"),
    )

    carried = second.states_seen[0].get("agent_outcome")
    assert carried is None, "the second turn started with the first turn's outcome"


# ----------------------------------------------------------------------
# grounding reaches the graph boundary
# ----------------------------------------------------------------------


async def test_an_answer_citing_unretrieved_evidence_fails_validation():
    """The graph-level backstop behind the citation rule.

    The renderer and the stream filter both drop an unresolvable marker, so one
    should never arrive here. If it does, publishing is the wrong answer.
    """
    workflow = ScriptedWorkflow(
        {
            "chat_agent": [
                _answer(
                    "chat_agent",
                    "Revenue rose [E9].",
                    evidence=({"evidence_id": "E1"},),
                )
            ]
        }
    )
    final, _ = await _run_turn(workflow, ScriptedRoutingService("chat_agent"))

    assert final["execution_phase"] == "failed"
    assert final["workflow_error"].code == "response_validation_failed"


async def test_an_answer_citing_retrieved_evidence_publishes():
    workflow = ScriptedWorkflow(
        {
            "chat_agent": [
                _answer(
                    "chat_agent",
                    "Revenue rose [E1].",
                    evidence=({"evidence_id": "E1"},),
                )
            ]
        }
    )
    final, _ = await _run_turn(workflow, ScriptedRoutingService("chat_agent"))

    assert final["execution_phase"] == "completed"
    assert "[E1]" in final["response"].message.content


async def test_a_real_rag_answer_with_citations_is_publishable():
    """The RAG path renders ``[E1]`` into its own answer text.

    A *claim* selects ``rag_grounding``, so the outcome has to carry the
    evidence the runtime retrieved -- otherwise every legitimate citation is
    read as invented and every grounded answer fails validation.
    """

    from app.ai.workflow.contracts import OutcomeProvenance, ResponseOutcome

    class GroundedRagWorkflow(ScriptedWorkflow):
        def __init__(self):
            super().__init__({})

        async def invoke_specialist_subgraph(self, node_name, state):
            self.visited.append(node_name)
            # What the shared RAG graph returns: the answer plus the evidence
            # the runtime actually retrieved, as server-owned provenance.
            return ResponseOutcome(
                agent_id="rag_agent",
                response=_response("rag_agent", "Revenue rose [E1]."),
                provenance=OutcomeProvenance(
                    output_policy_ids=("public_content", "rag_grounding"),
                    evidence=({"evidence_id": "E1"},),
                ),
            )

    final, _ = await _run_turn(GroundedRagWorkflow(), ScriptedRoutingService("rag_agent"))

    assert final["execution_phase"] == "completed", (
        "a grounded citation was rejected as invented — the wrapper is not "
        "carrying the evidence the runtime recorded"
    )
    assert "[E1]" in final["response"].message.content


async def test_an_artifact_the_runtime_never_recorded_fails_validation():
    response = _response("canvas_agent", "made a thing")
    response.tool_artifacts = [{"artifact_id": "forged"}]
    outcome = ResponseOutcome(
        agent_id="canvas_agent", response=response, provenance=OutcomeProvenance()
    )
    workflow = ScriptedWorkflow({"canvas_agent": [outcome]})

    final, _ = await _run_turn(workflow, ScriptedRoutingService("canvas_agent"))

    assert final["execution_phase"] == "failed"
    assert final["workflow_error"].code == "response_validation_failed"


# ----------------------------------------------------------------------
# the pending transition contract
# ----------------------------------------------------------------------


async def test_a_handoff_to_an_unknown_target_returns_to_the_originator():
    """An invalid target is refused, and the turn continues where it was."""
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "carried on")]})

    final = await _run_handoff(workflow, pending=_pending("no_such_agent"))

    assert final["execution_phase"] == "completed"
    assert final["final_agent_id"] == "chat_agent"
    assert [t.to_agent_id for t in final["agent_history"]] == ["chat_agent"]


async def test_the_pending_transition_is_cleared_after_resolution():
    workflow = ScriptedWorkflow({"search_agent": [_answer("search_agent")]})

    final = await _run_handoff(workflow, pending=_pending("search_agent"))

    assert final.get("pending_transition") is None


def test_pending_transition_requires_its_paired_tool_message_id():
    """The marker id is what lets a rejection replace the request in place."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PendingTransition(
            from_agent_id="chat_agent",
            to_agent_id="search_agent",
            tool_call_id="call-1",
            reason="because",
        )


# ----------------------------------------------------------------------
# Reply only
# ----------------------------------------------------------------------


async def test_a_reply_only_turn_uses_the_router_then_chat():
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "direct answer")]})
    routing = ScriptedRoutingService("chat_agent")
    state = {**_initial_state(), "response_mode": "answer_only"}

    final, saver = await _run_turn(workflow, routing, state=state)

    assert routing.calls == 1
    assert workflow.visited == ["chat_agent"]
    assert final["execution_phase"] == "completed"
    assert final["response"].message.content == "direct answer"
    # Recorded for the whole turn, where Resume and Continue read it.
    config = {"configurable": {"thread_id": state["turn_identity"].checkpoint_thread_id}}
    assert saver.get_tuple(config).checkpoint["channel_values"]["response_mode"] == (
        "answer_only"
    )


async def test_a_reply_only_conflict_fails_before_an_answer_model_call():
    from langchain_core.messages import HumanMessage

    workflow = ScriptedWorkflow({})
    routing = ScriptedRoutingService("chat_agent", requires_web=True)
    state = {
        **_initial_state(),
        "messages": [HumanMessage(content="今日のニュースを調べてください")],
        "response_mode": "answer_only",
    }

    final, _ = await _run_turn(workflow, routing, state=state)

    assert routing.calls == 1
    assert workflow.visited == []
    assert final["execution_phase"] == "failed"
    assert final["workflow_error"].code == "response_mode_conflict"
    assert final["response"].message.content == ""


async def test_an_omitted_mode_routes_through_the_router_once():
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "routed")]})
    routing = ScriptedRoutingService("chat_agent")

    final, _ = await _run_turn(workflow, routing)

    assert routing.calls == 1
    assert final["response"].message.content == "routed"


# ----------------------------------------------------------------------
# Automatic routing, approval, continuation and handoff
# ----------------------------------------------------------------------


def _asking(text: str, **extra) -> dict:
    from langchain_core.messages import HumanMessage

    return {**_initial_state(), "messages": [HumanMessage(content=text)], **extra}


async def test_an_unambiguous_chat_turn_uses_the_model_router():
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "direct answer")]})
    router = ScriptedRoutingService("chat_agent")
    inventory = build_routing_inventory(base_agent_ids=BASE_AGENT_IDS, custom_agents={})

    final, _ = await _run_turn(
        workflow,
        router,
        state=_asking("Explain recursion simply."),
        inventory=inventory,
    )

    assert router.calls == 1
    assert workflow.visited == ["chat_agent"], "one Chat execution after routing"
    assert final["execution_phase"] == "completed"
    decision = final["routing_decision"]
    assert decision.agent_id == "chat_agent"
    assert decision.confidence == 0.9
    assert decision.reason == "scripted for the test"
    assert (decision.requires_web, decision.research_mode) == (False, "none")
    assert final["routing_inventory_version"] == inventory.version
    assert final["agent_history"] == [
        AgentTransition(from_agent_id=None, to_agent_id="chat_agent", source="router")
    ]
    assistant = [message for message in final["messages"] if getattr(message, "type", None) == "ai"]
    assert [(message.id, message.content) for message in assistant] == [
        ("assistant-message-1", "direct answer")
    ], "exactly one finalized answer, under the reserved assistant ID"
    assert final["response"].metadata["workflow"]["initial_agent_id"] == "chat_agent"


async def test_a_web_required_turn_enters_chat_with_the_requirement_recorded():
    """The specialist receives the web requirement selected by the router."""
    workflow = ScriptedWorkflow({"chat_agent": [_answer("chat_agent", "searched answer")]})
    router = ScriptedRoutingService("chat_agent", requires_web=True)

    final, _ = await _run_turn(
        workflow,
        router,
        state=_asking("今日の金価格はいくらですか？"),
    )

    assert router.calls == 1
    assert workflow.visited == ["chat_agent"]
    seen = workflow.states_seen[0]["routing_decision"]
    assert (seen.requires_web, seen.research_mode) == (True, "quick")
    assert final["routing_decision"] == seen


@pytest.mark.parametrize(
    ("label", "extra_state", "custom_agents", "target"),
    [
        ("documents", {}, None, "rag_agent"),
        ("canvas", {}, None, "canvas_agent"),
        ("planning mode", {"planning_mode_enabled": True}, None, "planning_agent"),
        ("existing plan", {"has_existing_plan": True}, None, "planning_agent"),
        (
            "attachment",
            {"attachments": [{"name": "photo.png", "mime": "image/png", "data": "AAAA"}]},
            None,
            "chat_agent",
        ),
        (
            "custom agent",
            {},
            {"custom_agent:writer": {"name": "Writer", "enabled": True}},
            "custom_agent:writer",
        ),
    ],
)
async def test_an_unresolved_routing_decision_keeps_the_router(
    label, extra_state, custom_agents, target
):
    """Decided from server context, never by assuming what a signal selects."""
    workflow = ScriptedWorkflow({target: [_answer(target, f"{label} answer")]})
    routing = ScriptedRoutingService(target)

    final, _ = await _run_turn(
        workflow,
        routing,
        state=_asking("Explain recursion simply.", **extra_state),
        custom_agents=custom_agents,
    )

    assert routing.calls == 1, label
    assert workflow.visited == [target], label
    assert final["routing_decision"].reason == "scripted for the test"


async def test_a_router_target_error_is_not_replaced_with_chat():
    """The router decides among what is left, and its typed error stands."""
    inventory = build_routing_inventory(
        base_agent_ids=BASE_AGENT_IDS, custom_agents={}, disabled_agent_ids={"chat_agent"}
    )
    error = WorkflowError(
        code="routing_target_unavailable", retriable=True, request_id="request-message-1"
    )
    workflow = ScriptedWorkflow({})
    routing = ScriptedRoutingService(error=error)

    final, _ = await _run_turn(
        workflow,
        routing,
        state=_asking("Explain recursion simply."),
        inventory=inventory,
    )

    assert routing.calls == 1
    assert workflow.visited == []
    assert final["execution_phase"] == "failed"
    assert final["workflow_error"].code == "routing_target_unavailable"
    assert final.get("routing_decision") is None


async def test_an_approval_resume_never_calls_the_router():
    from langgraph.types import interrupt

    class ApprovingWorkflow(ScriptedWorkflow):
        async def invoke_specialist_subgraph(self, node_name, state):
            self.visited.append(node_name)
            decision = interrupt(
                {"action_requests": [{"tool_call_id": "c1", "name": "send_email", "args": {}}]}
            )
            return _answer("chat_agent", f"sent after {decision}")

    workflow = ApprovingWorkflow({})
    router = ScriptedRoutingService("chat_agent")
    saver = InMemorySaver()
    state = _asking("Email Ana that I am late.")
    paused, _ = await _run_turn(
        workflow, router, checkpointer=saver, state=state
    )
    assert "__interrupt__" in paused

    graph = build_workflow_graph(
        workflow, checkpointer=saver, context_schema=WorkflowRuntimeContext
    )
    context = WorkflowRuntimeContext(
        routing_service=router,
        inventory=build_routing_inventory(base_agent_ids=BASE_AGENT_IDS, custom_agents={}),
    )
    config = {"configurable": {"thread_id": state["turn_identity"].checkpoint_thread_id}}
    final = await graph.ainvoke(Command(resume="approve"), config=config, context=context)

    assert router.calls == 1
    assert final["execution_phase"] == "completed"
    assert final["response"].message.content == "sent after approve"
    assert final["routing_decision"].reason == "scripted for the test"
    assert len(final["agent_history"]) == 1


async def test_an_automatic_continuation_never_calls_the_router():
    partial = _answer("chat_agent", "partial answer")
    partial.response.metadata["execution_budget"] = {"exhausted_by": "tool_calls"}
    workflow = ScriptedWorkflow({"chat_agent": [partial, _answer("chat_agent", "finished")]})
    router = ScriptedRoutingService("chat_agent")

    final, _ = await _run_turn(
        workflow, router, state=_asking("Explain recursion simply.")
    )

    assert router.calls == 1
    assert workflow.visited == ["chat_agent", "chat_agent"], "the epoch rolled into Chat again"
    assert final["execution_epoch"] == 1
    assert final["response"].message.content == "finished"
    assert final["routing_decision"].agent_id == "chat_agent"


def _tool_handoff_subgraph(*, source: str, target: str, call_id: str):
    """A one-node subgraph that runs the real ``hand_off`` tool.

    The tool's own parent command carries the pending transition *and* the
    ToolMessage answering the call, which is what pairing is checked against.
    """
    from app.ai.hand_off_tool import HAND_OFF_TOOL_NAME, create_hand_off_tool

    tool = create_hand_off_tool(source_agent_id=source, allowed_targets=[target])

    def call_tool(_state):
        return tool.invoke(
            {
                "name": HAND_OFF_TOOL_NAME,
                "args": {"target_agent": target, "reason": "needs current sources"},
                "id": call_id,
                "type": "tool_call",
            }
        )

    graph = StateGraph(dict)
    graph.add_node("hand_off", call_tool)
    graph.add_edge(START, "hand_off")
    return graph.compile()


async def test_a_handoff_from_a_model_selected_entry_keeps_the_initial_decision():
    from langchain_core.messages import ToolMessage

    from app.ai.graph import MultiAgentWorkflow

    class ToolHandoffWorkflow(ScriptedWorkflow):
        async def invoke_specialist_subgraph(self, node_name, state):
            if state.get("active_agent_id") != "chat_agent":
                return await super().invoke_specialist_subgraph(node_name, state)
            self.visited.append("chat_agent")
            await _tool_handoff_subgraph(
                source="chat_agent", target="search_agent", call_id="call-7"
            ).ainvoke({})
            raise AssertionError("the hand_off command did not leave the subgraph")

    workflow = ToolHandoffWorkflow({"search_agent": [_answer("search_agent", "searched")]})
    router = ScriptedRoutingService("chat_agent")

    final, _ = await _run_turn(
        workflow, router, state=_asking("Explain recursion simply.")
    )

    assert router.calls == 1
    assert final["routing_decision"].agent_id == "chat_agent"
    assert final["routing_decision"].reason == "scripted for the test"
    assert [(t.source, t.from_agent_id, t.to_agent_id) for t in final["agent_history"]] == [
        ("router", None, "chat_agent"),
        ("handoff", "chat_agent", "search_agent"),
    ]
    assert final["agent_history"][1].tool_call_id == "call-7"
    assert final["final_agent_id"] == "search_agent"

    # The accepted call has exactly one result, answering it by id ...
    results = [
        message
        for message in final["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "call-7"
    ]
    assert [(m.id, m.name, m.status) for m in results] == [
        ("handoff:call-7", "hand_off", "success")
    ]
    assert final.get("pending_transition") is None
    # ... and the delegate is never sent that result without its call.
    scoped = MultiAgentWorkflow.__new__(MultiAgentWorkflow)._messages_for_active_agent(
        final, "search_agent", final["messages"]
    )
    assert not [message for message in scoped if isinstance(message, ToolMessage)]


async def test_a_handoff_from_a_model_selected_entry_reaches_only_authorized_targets():
    """An unattached agent is refused with a paired result, and Chat carries on."""
    from langchain_core.messages import ToolMessage

    workflow = ScriptedWorkflow(
        {"chat_agent": [_pending("custom_agent:ghost"), _answer("chat_agent", "carried on")]}
    )
    router = ScriptedRoutingService("chat_agent")

    final, _ = await _run_turn(
        workflow, router, state=_asking("Explain recursion simply.")
    )

    assert router.calls == 1
    assert workflow.visited == ["chat_agent", "chat_agent"]
    refusals = [
        message
        for message in final["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "call-1"
    ]
    assert len(refusals) == 1 and refusals[0].status == "error"
    assert [t.to_agent_id for t in final["agent_history"]] == ["chat_agent"]
    assert final["final_agent_id"] == "chat_agent"


# ----------------------------------------------------------------------
# the production entry points: execute_request and execute_request_stream
# ----------------------------------------------------------------------


class _Documents:
    """The document repository's routing lookup, scripted."""

    def __init__(self, rows=(), *, error: Exception | None = None):
        self._rows = list(rows)
        self._error = error
        self.calls = 0

    async def aget_routing_descriptors(self, _conversation_id, _limit=20):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return self._rows


class _CanvasHistory:
    """The history provider's canvas lookup, scripted."""

    def __init__(self, snapshot=None):
        self._snapshot = snapshot

    async def get_latest_canvas_artifact(self, **_kwargs):
        if isinstance(self._snapshot, Exception):
            raise self._snapshot
        return self._snapshot

    async def build_context(self, **_kwargs):
        return SimpleNamespace(messages=[], memory=None)


def _production_workflow(router, *, outcomes=None, documents=None, canvas=None):
    """The real ``MultiAgentWorkflow`` entry points over the real graph.

    ``__new__`` because the full constructor needs Qdrant and live models;
    only the specialists' model loops are scripted, counted per call.
    """
    from app.ai.graph import MultiAgentWorkflow
    from app.ai.workflow.routing import RoutingContextBuilder

    scripted = ScriptedWorkflow(outcomes or {"chat_agent": [_answer("chat_agent", "hi")]})
    workflow = MultiAgentWorkflow.__new__(MultiAgentWorkflow)
    workflow.agents = dict.fromkeys(BASE_AGENT_IDS)
    workflow.checkpointer = InMemorySaver()
    workflow.routing_service = router
    workflow.history_provider = _CanvasHistory(canvas)
    workflow.routing_context_builder = RoutingContextBuilder(
        history_provider=workflow.history_provider,
        document_repository=documents,
        settings=SimpleNamespace(),
    )
    workflow.chat_image_service = None
    workflow.planning_node_factory = scripted.planning_node_factory
    workflow.invoke_specialist_subgraph = scripted.invoke_specialist_subgraph
    workflow.graph = workflow._build_graph()
    return workflow, scripted


def _request(message: str = "Explain recursion simply.", **overrides):
    from app.ai.schemas import WorkflowExecutionRequest

    values = {
        "message": message,
        "conversation_id": "conversation-1",
        "user_id": "user-1",
        "user_message_id": "message-1",
        "assistant_message_id": "assistant-message-1",
        "turn_id": "message-1",
        "request_id": "request-1",
    }
    values.update(overrides)
    return WorkflowExecutionRequest(**values)


async def _saved_state(workflow):
    config = workflow._build_graph_config(build_checkpoint_thread_id("conversation-1", "message-1"))
    return (await workflow.graph.aget_state(config)).values


async def _stream(workflow, request):
    return [event async for event in workflow.execute_request_stream(request)]


async def test_execute_request_uses_the_router_for_plain_chat():
    router = ScriptedRoutingService("chat_agent")
    workflow, scripted = _production_workflow(
        router, outcomes={"chat_agent": [_answer("chat_agent", "direct answer")]}
    )

    response = await workflow.execute_request(_request())

    assert router.calls == 1
    assert scripted.visited == ["chat_agent"]
    assert response.message.content == "direct answer"
    state = await _saved_state(workflow)
    assert state["routing_decision"].reason == "scripted for the test"
    assistant = [message for message in state["messages"] if getattr(message, "type", None) == "ai"]
    assert [message.id for message in assistant] == ["assistant-message-1"]


async def test_execute_request_stream_uses_the_router_for_plain_chat():
    router = ScriptedRoutingService("chat_agent")
    workflow, scripted = _production_workflow(
        router, outcomes={"chat_agent": [_answer("chat_agent", "direct answer")]}
    )

    events = await _stream(workflow, _request())

    assert router.calls == 1
    assert scripted.visited == ["chat_agent"]
    assert not [event for event in events if event.type == "error"], events
    selected = [event for event in events if event.type == "agent_selected"]
    assert [(event.agent, event.data["cause"]) for event in selected] == [("chat_agent", "route")]
    complete = [event for event in events if event.type == "complete"]
    assert len(complete) == 1
    assert complete[0].data["response"].message.content == "direct answer"


@pytest.mark.parametrize("entry", ["execute_request", "execute_request_stream"])
async def test_a_web_required_turn_enters_chat_through_both_entry_points(entry):
    router = ScriptedRoutingService("chat_agent", requires_web=True)
    # Chat with web research enabled, whose answer admitted no source.
    workflow, scripted = _production_workflow(
        router,
        outcomes={"chat_agent": [_answer("chat_agent", "hi", web_research_available=True)]},
    )
    request = _request("Giá vàng hôm nay là bao nhiêu?")

    if entry == "execute_request":
        response = await workflow.execute_request(request)
    else:
        events = await _stream(workflow, request)
        assert not any(event.type == "message_delta" for event in events)
        response = next(event.data["response"] for event in events if event.type == "complete")

    assert router.calls == 1
    assert response.error == "web_evidence_unavailable"
    assert response.message.content == ""
    decision = scripted.states_seen[0]["routing_decision"]
    assert (decision.agent_id, decision.requires_web, decision.research_mode) == (
        "chat_agent",
        True,
        "quick",
    )


@pytest.mark.parametrize("entry", ["execute_request", "execute_request_stream"])
async def test_a_web_required_turn_without_research_still_answers(entry):
    """RAG, custom agents and Chat with research disabled cannot gather web
    evidence, so the router's requires_web cannot fail their answer."""
    router = ScriptedRoutingService("chat_agent", requires_web=True)
    workflow, _scripted = _production_workflow(
        router, outcomes={"chat_agent": [_answer("chat_agent", "knowledge answer")]}
    )
    request = _request("Giá vàng hôm nay là bao nhiêu?")

    if entry == "execute_request":
        response = await workflow.execute_request(request)
    else:
        events = await _stream(workflow, request)
        response = next(event.data["response"] for event in events if event.type == "complete")

    assert response.error is None
    assert response.message.content == "knowledge answer"


def _canvas_snapshot():
    return SimpleNamespace(descriptor=lambda: {"artifact_id": "canvas:main", "revision": 2})


@pytest.mark.parametrize("entry", ["execute_request", "execute_request_stream"])
@pytest.mark.parametrize(
    ("label", "workflow_kwargs", "request_kwargs", "target"),
    [
        ("documents", {"documents": _Documents([{"document_id": "d1"}])}, {}, "rag_agent"),
        ("unknown documents", {"documents": _Documents(error=OSError("down"))}, {}, "chat_agent"),
        ("unknown canvas", {"canvas": OSError("canvas store down")}, {}, "chat_agent"),
        ("canvas", {"canvas": _canvas_snapshot()}, {}, "canvas_agent"),
        (
            "planning",
            {},
            {"planning": {"planning_mode_enabled": True, "has_existing_plan": True}},
            "planning_agent",
        ),
        (
            "attachment",
            {},
            {"attachments": [{"name": "a.png", "mime": "image/png", "data": "AAAA"}]},
            "chat_agent",
        ),
        (
            "custom agent",
            {},
            {"custom_agents": {"custom_agent:writer": {"name": "Writer", "enabled": True}}},
            "custom_agent:writer",
        ),
    ],
)
async def test_an_unresolved_turn_routes_once_through_both_entry_points(
    entry, label, workflow_kwargs, request_kwargs, target
):
    routing = ScriptedRoutingService(target)
    workflow, scripted = _production_workflow(
        routing, outcomes={target: [_answer(target, f"{label} answer")]}, **workflow_kwargs
    )
    if target == "planning_agent":
        # The scripted planning factory answers from the same outcome queue.
        scripted._outcomes[PLANNING_AGENT_ID] = [_answer(PLANNING_AGENT_ID, "planned")]
    request = _request(**request_kwargs)

    if entry == "execute_request":
        await workflow.execute_request(request)
    else:
        await _stream(workflow, request)

    assert routing.calls == 1, label
    assert scripted.visited == [target], label


@pytest.mark.parametrize("entry", ["execute_request", "execute_request_stream"])
async def test_a_router_failure_is_still_typed(entry):
    """Policy never substitutes Chat for a turn the router could not place."""
    error = WorkflowError(code="routing_target_unavailable", retriable=True, request_id="request-1")
    routing = ScriptedRoutingService(error=error)
    workflow, scripted = _production_workflow(
        routing, documents=_Documents([{"document_id": "d1"}])
    )

    if entry == "execute_request":
        await workflow.execute_request(_request())
    else:
        await _stream(workflow, _request())

    assert routing.calls == 1
    assert scripted.visited == []
    state = await _saved_state(workflow)
    assert state["workflow_error"].code == "routing_target_unavailable"
    assert state.get("routing_decision") is None


class _NoCanvasLoader:
    """A history provider that cannot look canvases up at all."""


@pytest.mark.parametrize("history", [_CanvasHistory(OSError("down")), _NoCanvasLoader(), None])
async def test_the_canvas_snapshot_still_reads_none_when_the_lookup_cannot_answer(history):
    """Its other callers (canvas edit mode) keep their behavior."""
    workflow, _ = _production_workflow(ScriptedRoutingService("chat_agent"))
    workflow.history_provider = history

    assert await workflow._get_active_canvas_snapshot("conversation-1", "user-1") is None


def _real_history_provider(message_repository):
    from app.ai.history import ConversationHistoryProvider

    return ConversationHistoryProvider(
        message_repository=message_repository,
        summary_repository=SimpleNamespace(get_owned_valid_memory=lambda *_args: None),
        settings=SimpleNamespace(memory_cache_max_conversations=8, memory_cache_ttl_seconds=60),
    )


class _CanvasStoreDown:
    """The message repository's canvas reads, failing the way a database does."""

    def get_canvas_artifact_candidates(self, _conversation_id):
        raise OSError("canvas store down")

    def get_latest_assistant_by_conversation(self, _conversation_id):
        raise OSError("canvas store down")


@pytest.mark.parametrize("entry", ["execute_request", "execute_request_stream"])
async def test_a_failed_canvas_read_in_the_real_provider_keeps_the_turn_on_the_router(entry):
    """A failed canvas read does not stand in for a routing decision."""
    from uuid import uuid4

    routing = ScriptedRoutingService("chat_agent")
    workflow, scripted = _production_workflow(routing)
    workflow.history_provider = _real_history_provider(_CanvasStoreDown())
    request = _request(conversation_id=str(uuid4()), user_id=str(uuid4()))

    if entry == "execute_request":
        await workflow.execute_request(request)
    else:
        await _stream(workflow, request)

    assert routing.calls == 1
    assert scripted.visited == ["chat_agent"]


async def test_the_real_provider_still_reads_an_empty_canvas_store():
    from uuid import uuid4

    repository = SimpleNamespace(
        get_canvas_artifact_candidates=lambda _conversation_id: [],
        get_latest_assistant_by_conversation=lambda _conversation_id: None,
    )
    workflow, _ = _production_workflow(ScriptedRoutingService("chat_agent"))
    workflow.history_provider = _real_history_provider(repository)
    state = workflow._build_initial_state_from_request(
        _request(conversation_id=str(uuid4()), user_id=str(uuid4()))
    )

    context = await workflow._prepare_turn_runtime_context(state)

    assert context.active_canvas is None


@pytest.fixture(autouse=True)
def _use_model_routing(monkeypatch):
    """Exercise the full model routing option, including ordinary conversations."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "route_all_turns", True)
