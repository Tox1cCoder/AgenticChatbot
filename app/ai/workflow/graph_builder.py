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

from app.ai.web_research.policy import enforce_web_requirement
from app.ai.workflow.continuation import make_continuation_pause_node
from app.ai.workflow.contracts import AgentTransition, RoutingDecision, WorkflowRoutingException
from app.ai.workflow.errors import workflow_error
from app.ai.workflow.finalization import make_finalize_node, make_validate_output_node
from app.ai.workflow.planning_execution import PLANNING_NODE_NAMES
from app.ai.workflow.routing import RoutingContext
from app.ai.workflow.specialists import make_subgraph_specialist_wrapper
from app.ai.workflow.state import WorkflowState, is_reply_only
from app.core.config import settings

logger = logging.getLogger(__name__)

__all__ = [
    "BASE_SPECIALIST_NODES",
    "PLANNING_ENTRY_NODE",
    "PLANNING_NODE_NAMES",
    "TRANSITION_RESOLVER_NODE",
    "SUBGRAPH_SPECIALIST_NODES",
    "SPECIALIST_NODE_NAMES",
    "TOOL_STAGE_NODES",
    "build_workflow_graph",
    "make_route_node",
]

# The one Planning node a router or a handoff may enter. Planning is six
# parent nodes; entering any other one would answer for work that never ran.
PLANNING_ENTRY_NODE = "planning_model"
REPLY_ONLY_AGENT_ID = "chat_agent"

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


DEGRADED_ROUTE_AGENT_ID = "chat_agent"

# Router failures Chat may stand in for: the router was reachable in principle
# and a resubmission could succeed. Anything else is a configuration error and
# must reach the user as one, not as a silently ordinary answer.
TRANSIENT_ROUTING_CODES = frozenset(
    {
        "routing_timeout",
        "routing_provider_unavailable",
        "routing_invalid_output",
        "routing_target_unavailable",
    }
)
# ``cause``/``reason`` values that mean the deployment or account is
# misconfigured. Retrying cannot fix them, so neither can Chat.
CONFIGURATION_ROUTING_CAUSES = frozenset(
    {
        "provider_fallback",
        "missing_credentials",
        "missing_model",
        "missing_capabilities",
        "runtime_missing",
        "routing_context_builder_missing",
    }
)


def make_route_node():
    """Build the single new-turn routing node.

    Ordinary conversations enter Chat directly. Context that can require a
    specialist still goes through the model router. Both paths record the
    same initial decision before a specialist executes.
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
            routing_context = await _build_routing_context(context, state, inventory, request_id)
        except WorkflowRoutingException as exc:
            return _routing_failed(exc.error)

        try:
            decision = None if settings.route_all_turns else _ordinary_chat_decision(
                routing_context, state, inventory
            )
            if decision is None:
                if is_reply_only(state) and not settings.route_all_turns:
                    raise WorkflowRoutingException(
                        workflow_error(
                            "response_mode_conflict",
                            request_id=request_id,
                            details={"reason": "automatic_required"},
                        )
                    )
                decision = await routing_service.route(
                    routing_context,
                    inventory,
                    user_id=state.get("user_id"),
                    model_request=state.get("model_request"),
                    request_id=request_id,
                    run_config={"tags": ["internal"], "metadata": {"internal": True}},
                )
            if is_reply_only(state) and (
                decision.requires_web
                or decision.requires_tools
                or decision.agent_id != REPLY_ONLY_AGENT_ID
            ):
                reason = "web_grounding_required" if decision.requires_web else "tools_required"
                raise WorkflowRoutingException(
                    workflow_error(
                        "response_mode_conflict",
                        request_id=request_id,
                        details={"reason": reason},
                    )
                )
            target_node = inventory.resolve_node(decision.agent_id)
        except WorkflowRoutingException as exc:
            error = exc.error
        except KeyError:
            error = _routing_error("routing_target_unavailable", request_id, "unresolvable_node")
        else:
            return _route_selected(decision, target_node, inventory, source="router")

        # Chat stands in only for a transient router failure on a turn Chat
        # could own anyway. Reply only, configuration errors, and turns that
        # need a specialist (documents, canvas, a plan, a custom agent) fail.
        if (
            is_reply_only(state)
            or not _is_transient_routing_error(error)
            or not _chat_eligible(routing_context, state, inventory)
        ):
            return _routing_failed(error)
        degraded_node = _degraded_chat_node(inventory)
        if degraded_node is None:
            return _routing_failed(error)
        logger.warning(
            "Router failed with %s; degrading turn %s to %s",
            error.code,
            request_id,
            DEGRADED_ROUTE_AGENT_ID,
        )
        degraded = enforce_web_requirement(
            RoutingDecision(
                agent_id=DEGRADED_ROUTE_AGENT_ID,
                confidence=0.0,
                reason=f"router unavailable ({error.code})",
            ),
            str(getattr(routing_context, "message", "") or ""),
        )
        return _route_selected(
            degraded,
            degraded_node,
            inventory,
            source="router_degraded",
            degraded_reason=error.code,
        )

    return route


def _is_transient_routing_error(error: Any) -> bool:
    if getattr(error, "code", None) not in TRANSIENT_ROUTING_CODES:
        return False
    details = getattr(error, "details", None) or {}
    return not CONFIGURATION_ROUTING_CAUSES.intersection(
        {details.get("cause"), details.get("reason")}
    )


def _chat_eligible(context: Any, state: dict[str, Any], inventory: Any) -> bool:
    """Whether Chat may own this turn without the router's decision.

    The one definition of an ordinary conversation, shared by the direct-entry
    path and the degraded path. The web requirement is not part of it: Chat
    answers a web question with ``requires_web`` enforced.
    """
    if not isinstance(context, RoutingContext) or not context.message.strip():
        return False
    return not (
        state.get("project_scoped")
        or context.documents
        or context.active_canvas is not None
        or context.planning.planning_mode_enabled
        or context.planning.has_existing_plan
        or context.attachment_count
        or context.custom_agents
        or (context.previous_final_agent_id not in {None, "chat_agent"})
        or {"documents", "custom_agents", "message"}.intersection(context.truncated_fields)
        or not inventory.is_routable("chat_agent")
    )


def _ordinary_chat_decision(
    context: RoutingContext, state: dict[str, Any], inventory: Any
) -> RoutingDecision | None:
    if not _chat_eligible(context, state, inventory):
        return None
    decision = enforce_web_requirement(
        RoutingDecision(
            agent_id="chat_agent", confidence=0.0, reason="Default conversation entry"
        ),
        context.message,
    )
    return None if decision.requires_web else decision


def _degraded_chat_node(inventory: Any) -> str | None:
    """Chat's node when Chat may take a turn the router could not decide."""
    if not inventory.is_routable(DEGRADED_ROUTE_AGENT_ID):
        return None
    try:
        return inventory.resolve_node(DEGRADED_ROUTE_AGENT_ID)
    except KeyError:
        return None


def _route_selected(
    decision: RoutingDecision,
    target_node: str,
    inventory: Any,
    *,
    source: str,
    degraded_reason: str | None = None,
) -> Command:
    update: dict[str, Any] = {
        "routing_decision": decision,
        "routing_inventory_version": inventory.version,
        "active_agent_id": decision.agent_id,
        "agent_history": [
            AgentTransition(from_agent_id=None, to_agent_id=decision.agent_id, source=source)
        ],
        "execution_phase": "executing",
    }
    if degraded_reason is not None:
        update["router_degraded_reason"] = degraded_reason
    return Command(update=update, goto=target_node)


def _routing_failed(error: Any) -> Command:
    return Command(
        update={"workflow_error": error, "execution_phase": "failed"},
        goto="finalize",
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
