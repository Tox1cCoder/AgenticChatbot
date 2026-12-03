"""Parent graph topology for the routing-v2 production workflow.

This module owns topology only. Every new turn enters one ``route`` node, and
every path out of a specialist ends at ``validate_output`` and then
``finalize``. ``finalize -> END`` is the graph's sole static terminal edge, so
no specialist can publish an answer or end a turn on its own.

Specialists and tool stages return dynamic ``Command`` values and therefore
carry no static outgoing edges: a node cannot both command and be routed by an
edge, which is what made the pre-v2 graph able to execute two paths.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.ai.utils import coerce_response_text
from app.ai.web_research.policy import enforce_web_requirement, message_requires_web
from app.ai.workflow.continuation import make_continuation_pause_node
from app.ai.workflow.contracts import (
    AgentTransition,
    RoutingDecision,
    WorkflowRoutingException,
)
from app.ai.workflow.errors import workflow_error
from app.ai.workflow.finalization import make_finalize_node, make_validate_output_node
from app.ai.workflow.planning_execution import PLANNING_NODE_NAMES
from app.ai.workflow.specialists import make_subgraph_specialist_wrapper
from app.ai.workflow.state import WorkflowState, is_reply_only

logger = logging.getLogger(__name__)

__all__ = [
    "AUTOMATIC_ENTRY_AGENT_ID",
    "AUTOMATIC_ENTRY_REASON",
    "BASE_SPECIALIST_NODES",
    "PLANNING_ENTRY_NODE",
    "PLANNING_NODE_NAMES",
    "TRANSITION_RESOLVER_NODE",
    "SUBGRAPH_SPECIALIST_NODES",
    "SPECIALIST_NODE_NAMES",
    "TOOL_STAGE_NODES",
    "POLICY_CONFIDENCE",
    "REPLY_ONLY_AGENT_ID",
    "REPLY_ONLY_REASON",
    "automatic_entry_decision",
    "build_workflow_graph",
    "make_route_node",
    "reply_only_route",
    "unresolved_entry_conditions",
]

# The one Planning node a router or a handoff may enter. Planning is six
# parent nodes; entering any other one would answer for work that never ran.
PLANNING_ENTRY_NODE = "planning_model"

BASE_SPECIALIST_NODES: tuple[str, ...] = (
    "chat_agent",
    "rag_agent",
    "search_agent",
    "image_generator_agent",
    PLANNING_ENTRY_NODE,
    "canvas_agent",
)

SPECIALIST_NODE_NAMES: frozenset[str] = frozenset({*BASE_SPECIALIST_NODES, "custom_agent"})

TRANSITION_RESOLVER_NODE = "resolve_transition"

# Specialists whose whole model/tool loop runs inside a compiled subgraph.
# ``rag_agent`` runs the shared ``RagExecutionGraph``; the rest run
# ``create_agent``. Either way the parent sees one node returning one outcome.
SUBGRAPH_SPECIALIST_NODES: tuple[str, ...] = (
    "chat_agent",
    "rag_agent",
    "search_agent",
    "image_generator_agent",
    "canvas_agent",
    "custom_agent",
)

# No parent-level tool stages remain. A tool call is one unit of work to the
# checkpointer, so a loop running inside one re-ran every completed sibling on
# resume -- which is why both Planning's and RAG's moved into topology.
TOOL_STAGE_NODES: tuple[str, ...] = ()


def make_route_node():
    """Build the single new-turn routing node.

    Server policy decides the turns it can decide from authoritative context,
    before any model runs:

    * Reply only goes to Chat, or fails with a typed conflict
      (``reply_only_route``).
    * An Automatic turn with no unresolved routing decision enters Chat, which
      can use its tools or hand off (``automatic_entry_decision``).

    Every other turn calls ``RoutingService.route`` exactly once. On failure
    the node records a typed error and goes to ``finalize``: it never selects
    an agent, and never falls back to chat.
    """

    async def route(state: dict[str, Any], runtime: Any) -> Command:
        context = getattr(runtime, "context", None)
        routing_service = getattr(context, "routing_service", None)
        inventory = getattr(context, "inventory", None)
        identity = state.get("turn_identity")
        request_id = getattr(identity, "request_id", None) or "unknown"

        try:
            if routing_service is None or inventory is None:
                raise WorkflowRoutingException(
                    _routing_error("routing_provider_unavailable", request_id, "runtime_missing")
                )
            policy_route = _policy_route(state, context, inventory, request_id)
            if policy_route is not None:
                return policy_route
            routing_context = await _build_routing_context(context, state, inventory, request_id)
            decision = await routing_service.route(
                routing_context,
                inventory,
                user_id=state.get("user_id"),
                model_request=state.get("model_request"),
                request_id=request_id,
                # The router runs inside the graph, so its model call streams
                # like any other -- and it returns a `RoutingDecision`. Without
                # this the raw control-plane JSON was published as the
                # assistant's reply. The stream layer also refuses text from
                # any non-answer node, so the leak cannot come back if this
                # annotation is ever dropped.
                run_config={"tags": ["internal"], "metadata": {"internal": True}},
            )
            target_node = inventory.resolve_node(decision.agent_id)
        except WorkflowRoutingException as exc:
            return Command(
                update={"workflow_error": exc.error, "execution_phase": "failed"},
                goto="finalize",
            )
        except KeyError:
            return Command(
                update={
                    "workflow_error": _routing_error(
                        "routing_target_unavailable", request_id, "unresolvable_node"
                    ),
                    "execution_phase": "failed",
                },
                goto="finalize",
            )

        return _routed(decision, inventory, target_node)

    return route


#: The specialist a Reply only turn runs: the same Chat agent Automatic uses,
#: with an empty effective tool list (see ``MultiAgentWorkflow._specialist_request_for``).
REPLY_ONLY_AGENT_ID = "chat_agent"

#: The specialist a first-cohort Automatic turn enters. It keeps its tools and
#: its ``hand_off`` tool, so entering it decides who starts, not who answers.
AUTOMATIC_ENTRY_AGENT_ID = "chat_agent"

#: Server-authored ``RoutingDecision.reason`` values, one per policy rule. They
#: double as the bounded metric label for the rule.
REPLY_ONLY_REASON = "reply_only"
AUTOMATIC_ENTRY_REASON = "automatic_chat"

#: ``RoutingDecision.confidence`` is a router self-report kept for telemetry
#: only. A policy selection has none; ``0.0`` keeps the field readable.
POLICY_CONFIDENCE = 0.0


def _policy_route(
    state: dict[str, Any], context: Any, inventory: Any, request_id: str
) -> Command | None:
    """The route server policy decides for this turn, or ``None`` for the router."""
    routing_service = getattr(context, "routing_service", None)
    reply_only = reply_only_route(state, inventory, request_id)
    if reply_only is not None:
        _record_policy_selection(routing_service, reply_only, inventory)
        return reply_only

    decision = automatic_entry_decision(state, getattr(context, "entry_facts", None), inventory)
    if decision is None:
        return None
    command = _routed(decision, inventory, inventory.resolve_node(decision.agent_id))
    _record_policy_selection(routing_service, command, inventory)
    return command


def automatic_entry_decision(
    state: dict[str, Any], facts: Any, inventory: Any
) -> RoutingDecision | None:
    """Chat for a first-cohort Automatic turn, or ``None`` to keep the router.

    The cohort is every Automatic turn with no unresolved document, project,
    planning, canvas, custom-agent, or attachment routing decision. Each is
    read from server context (``facts``, the request fields in ``state``, and
    the attached inventory), never from the message's wording. The one
    message-derived input is the existing server web policy, and it only
    narrows the cohort: a web-required turn enters Chat only when Chat's own
    tools can satisfy it, and carries ``requires_web`` exactly as a router
    decision would (``enforce_web_requirement``).

    An unavailable Chat agent leaves the turn to the router rather than
    failing it: Automatic never named Chat, so the router choosing among what
    is available is still the user's request.
    """
    if facts is None or is_reply_only(state):
        return None
    unresolved = unresolved_entry_conditions(state, facts, inventory)
    if unresolved:
        logger.debug("Automatic turn left to the router: %s", ",".join(unresolved))
        return None
    if not inventory.is_routable(AUTOMATIC_ENTRY_AGENT_ID):
        return None
    message = _current_user_text(state)
    if message_requires_web(message) and not facts.chat_web_research:
        return None
    decision = RoutingDecision(
        agent_id=AUTOMATIC_ENTRY_AGENT_ID,
        confidence=POLICY_CONFIDENCE,
        reason=AUTOMATIC_ENTRY_REASON,
    )
    return enforce_web_requirement(decision, message)


def unresolved_entry_conditions(
    state: dict[str, Any], facts: Any, inventory: Any
) -> tuple[str, ...]:
    """The routing decisions this turn still leaves open, as bounded labels.

    Project scope reaches the workflow two ways, and both are covered: a
    project's default agents are the conversation's attached custom agents,
    and its instructions are the persona Chat itself receives.
    """
    checks = (
        ("documents", facts.has_documents),
        ("planning", _planning_in_play(state)),
        ("canvas", facts.has_active_canvas),
        ("custom_agents", any(agent.kind == "custom" for agent in inventory.agents)),
        ("attachments", bool(state.get("attachments"))),
    )
    return tuple(label for label, present in checks if present)


def _planning_in_play(state: dict[str, Any]) -> bool:
    """Plan mode, a plan, or plan work exists for this conversation."""
    return bool(
        state.get("planning_mode_enabled")
        or state.get("has_existing_plan")
        or state.get("current_task")
        or state.get("todos")
        or state.get("all_tasks")
        or state.get("plan_lifecycle") is not None
    )


def _record_policy_selection(routing_service: Any, command: Command, inventory: Any) -> None:
    """Count a policy selection apart from provider-backed decisions.

    A refusal (no decision in the update) is not a selection. A routing
    service without the hook -- a test double -- records nothing.
    """
    update = command.update if isinstance(command.update, dict) else {}
    decision = update.get("routing_decision")
    record = getattr(routing_service, "record_policy_selection", None)
    if decision is None or not callable(record):
        return
    record(decision, inventory_version=inventory.version)


def reply_only_route(state: dict[str, Any], inventory: Any, request_id: str) -> Command | None:
    """The route for a Reply only turn, or ``None`` to leave it to the router.

    Decided from the checkpointed ``response_mode`` and the current user
    message only, so a Resume or Continue -- which never re-enters this node --
    cannot change it. Three outcomes, none of which calls a model:

    * Automatic (or no mode): ``None``.
    * Server policy requires web grounding for the message
      (``message_requires_web``): a typed ``response_mode_conflict``, because
      an answer without tools would skip the evidence the policy demands.
    * Otherwise: Chat, with the same update shape a router decision produces.
      An unavailable Chat agent fails as the router's would; nothing is
      substituted.
    """
    if not is_reply_only(state):
        return None
    if message_requires_web(_current_user_text(state)):
        return Command(
            update={
                "workflow_error": workflow_error(
                    "response_mode_conflict",
                    request_id=request_id,
                    details={"reason": "web_grounding_required"},
                ),
                "execution_phase": "failed",
            },
            goto="finalize",
        )
    if not inventory.is_routable(REPLY_ONLY_AGENT_ID):
        return Command(
            update={
                "workflow_error": _routing_error(
                    "routing_target_unavailable", request_id, "reply_only_target_unavailable"
                ),
                "execution_phase": "failed",
            },
            goto="finalize",
        )
    decision = RoutingDecision(
        agent_id=REPLY_ONLY_AGENT_ID, confidence=POLICY_CONFIDENCE, reason=REPLY_ONLY_REASON
    )
    return _routed(decision, inventory, inventory.resolve_node(REPLY_ONLY_AGENT_ID))


def _current_user_text(state: dict[str, Any]) -> str:
    """The message this turn asked: the last human message, never history."""
    for message in reversed(state.get("messages") or []):
        if getattr(message, "type", None) == "human":
            return coerce_response_text(getattr(message, "content", ""))
    return ""


def _routed(decision: RoutingDecision, inventory: Any, target_node: str) -> Command:
    """Record the turn's one initial route and enter its specialist."""
    return Command(
        update={
            "routing_decision": decision,
            "routing_inventory_version": inventory.version,
            "active_agent_id": decision.agent_id,
            "agent_history": [
                AgentTransition(from_agent_id=None, to_agent_id=decision.agent_id, source="router")
            ],
            "execution_phase": "executing",
        },
        goto=target_node,
    )


async def _build_routing_context(
    runtime_context: Any, state: dict[str, Any], inventory: Any, request_id: str
):
    """Assemble the bounded routing context for this turn.

    The runtime context owns context construction so the node stays a thin
    adapter: it must not learn how to read documents, canvas, or history.
    """
    build = getattr(runtime_context, "build_routing_context", None)
    if not callable(build):
        raise WorkflowRoutingException(
            _routing_error(
                "routing_provider_unavailable", request_id, "routing_context_builder_missing"
            )
        )
    return await build(state, inventory)


def _routing_error(code: str, request_id: str, reason: str):
    from app.ai.workflow.contracts import WorkflowError

    return WorkflowError(
        code=code, retriable=True, request_id=request_id, details={"reason": reason}
    )


def build_workflow_graph(
    workflow: Any,
    *,
    checkpointer: Any | None,
    context_schema: Any | None = None,
) -> Any:
    """Compile the routing-v2 parent graph.

    ``workflow`` supplies the specialist and stage callables. The topology
    below is the whole contract: one entry, dynamic transitions, one exit.
    """
    graph = (
        StateGraph(WorkflowState, context_schema=context_schema)
        if context_schema is not None
        else StateGraph(WorkflowState)
    )

    graph.add_node(
        "route",
        make_route_node(),
        destinations=tuple(sorted({*SPECIALIST_NODE_NAMES, "finalize"})),
    )

    # Every specialist runs its whole model/tool loop inside a compiled
    # subgraph, so none has a parent-level tool stage.
    subgraph_specialists = {
        node_name: make_subgraph_specialist_wrapper(
            node_name, _specialist_invoker(workflow, node_name)
        )
        for node_name in SUBGRAPH_SPECIALIST_NODES
    }

    for node_name, wrapper in subgraph_specialists.items():
        graph.add_node(
            node_name,
            wrapper,
            destinations=("finalize", "resolve_transition", "validate_output"),
        )

    # The one component allowed to choose the next top-level specialist. A
    # specialist's handoff tool records a pending transition and comes here;
    # nothing else may move execution between agents.
    graph.add_node(
        "resolve_transition",
        workflow.build_transition_resolver(),
        destinations=tuple(sorted({*SPECIALIST_NODE_NAMES, "finalize"})),
    )

    # Planning is real parent-graph topology: six nodes registered from one
    # inspectable descriptor table, each returning a dynamic Command and
    # therefore carrying no static outgoing edge. There is no planning tool
    # stage -- a tool call is one unit of work to the checkpointer, so fan-out
    # inside one re-ran every completed sibling on resume.
    for node_name, node, destinations in workflow.planning_node_factory.descriptors():
        graph.add_node(node_name, node, destinations=destinations)

    graph.add_node(
        "validate_output",
        make_validate_output_node(),
        destinations=("continuation_pause", "finalize"),
    )
    # A paused turn resumes into the specialist it already chose, or gives up
    # and finalizes. It never reaches END itself: ``finalize -> END`` stays the
    # graph's one terminal edge, which is what keeps a single place responsible
    # for the public message.
    graph.add_node(
        "continuation_pause",
        make_continuation_pause_node(),
        destinations=tuple(sorted({*SPECIALIST_NODE_NAMES, "finalize"})),
    )
    graph.add_node("finalize", make_finalize_node())

    graph.add_edge(START, "route")
    graph.add_edge("finalize", END)

    if checkpointer:
        return graph.compile(checkpointer=checkpointer)
    return graph.compile()


def _specialist_invoker(workflow: Any, node_name: str):
    """Bind the workflow's per-node subgraph entry point."""

    async def invoke(state: dict[str, Any]):
        return await workflow.invoke_specialist_subgraph(node_name, state)

    return invoke
