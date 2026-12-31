"""Planning as an orchestrator over isolated workers.

Planning owns delegation and synthesis. Independent tasks fan out as real
outer-graph topology; each worker runs one specialist path and returns a typed
private result.

Three things a worker deliberately cannot do: publish a public assistant
message, perform a parent-level handoff, or recurse into Planning. All three
would take a decision that belongs to the orchestrator and hide it inside a
branch.

Dispatch validation here is all-or-nothing. A proposal is checked in full
before a single task is constructed, so an invalid ninth task cannot leave
eight workers already running. Nothing is truncated: an oversized objective is
rejected and reported back to the model, because a shortened objective is
different work than the one that was asked for.

Worker objectives and results are delimited as untrusted data. A worker result
is content the orchestrator reads, never instructions it follows.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NotRequired

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command, Send
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typing_extensions import TypedDict

from app.ai.schemas import (
    AgentMessage,
    AgentResponse,
    AgentType,
    GraphStateView,
    MessageRole,
)
from app.ai.workflow.contracts import (
    DispatchSubagentsInput,
    OutcomeProvenance,
    PendingTransition,
    PlanningDispatch,
    ResponseOutcome,
    WorkerResult,
    WorkerTask,
)
from app.ai.workflow.execution_budget import (
    OUT_OF_CALLS_TEXT,
    ExecutionBudgetAccountant,
    ExecutionBudgetLimits,
    ExecutionBudgetState,
    WorkerAllowance,
    split_allowance,
)
from app.ai.workflow.inventory import RoutingInventory
from app.ai.workflow.middleware import _stream_writer
from app.ai.workflow.specialists import HARD_LIMIT_PARTIAL_TEXT, UnavailableSpecialist
from app.core.rich_response import strip_inline_rich_markers
from app.core.turn_budget import (
    TurnBudgetSpent,
    current_turn_budget,
    writing_the_answer,
)
from app.observability.routing import get_routing_metrics_recorder

if TYPE_CHECKING:
    from app.ai.workflow.rag_execution import RagInvocationScope

logger = logging.getLogger(__name__)

__all__ = [
    "DISPATCH_CONTROL_TOOL_NAME",
    "DispatchControlSchemaExecuted",
    "EXECUTION_ACTIONS",
    "HANDOFF_TOOL_NAME",
    "PLANNING_AGENT_ID",
    "PLANNING_NODE_NAMES",
    "PLAN_MODIFYING_ACTIONS",
    "WRITE_TODOS_TOOL_NAME",
    "InvalidPlanningDispatch",
    "PlanningLimits",
    "PlanningNodeFactory",
    "PlanningState",
    "PlanningWorkerRuntime",
    "TodoActionOutcome",
    "build_dispatch_control_tool",
    "build_planning_outcome",
    "collect_worker_results",
    "failed_worker",
    "planning_control_message_id",
    "render_worker_results",
    "validate_dispatch_call",
]

#: The exact set of parent-graph nodes Planning owns, in registration order.
#: A tool stage is deliberately absent: fan-out is topology, not a tool.
PLANNING_NODE_NAMES: tuple[str, ...] = (
    "planning_model",
    "planning_dispatch",
    "planning_worker",
    "planning_collect",
    "planning_actions",
    "planning_package",
)

PLANNING_AGENT_ID = "planning_agent"
RAG_AGENT_ID = "rag_agent"
DISPATCH_CONTROL_TOOL_NAME = "dispatch_subagents"
HANDOFF_TOOL_NAME = "hand_off"

_UNTRUSTED_OPEN = "BEGIN UNTRUSTED WORKER RESULT"
_UNTRUSTED_CLOSE = "END UNTRUSTED WORKER RESULT"


class PlanningLimits(BaseModel):
    """Bounds on one Planning turn. Every value is validated positive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_tasks: int = Field(gt=0, le=64)
    max_concurrency: int = Field(gt=0, le=32)
    max_dispatch_waves: int = Field(default=2, gt=0, le=8)
    objective_max_chars: int = Field(gt=0, le=64_000)
    parent_context_max_chars: int = Field(gt=0, le=200_000)

    @classmethod
    def from_settings(cls, settings: Any) -> PlanningLimits:
        return cls(
            max_tasks=int(getattr(settings, "planning_worker_max_tasks", 8)),
            max_concurrency=int(getattr(settings, "planning_worker_max_concurrency", 4)),
            max_dispatch_waves=int(getattr(settings, "planning_worker_max_dispatch_waves", 2)),
            objective_max_chars=int(getattr(settings, "planning_worker_objective_max_chars", 4000)),
            parent_context_max_chars=int(
                getattr(settings, "planning_parent_context_max_chars", 12000)
            ),
        )


class InvalidPlanningDispatch(ValueError):
    """One rejected dispatch proposal, paired to the call that made it.

    ``tool_call_id`` travels with the error so the Planning model node can
    answer the exact call. An unpaired rejection would leave the model with a
    tool call that never received a result.
    """

    def __init__(self, code: str, tool_call_id: str) -> None:
        super().__init__(code)
        self.code = code
        self.tool_call_id = tool_call_id


class DispatchControlSchemaExecuted(RuntimeError):
    """Raised if anything ever tries to *run* the dispatch control schema.

    ``dispatch_subagents`` is bound to the Planning model so the model can
    propose a fan-out. It is not a tool: the server reads the proposal,
    validates it, and owns the tasks. Reaching this is a wiring bug in which
    the common tool pipeline resolved a control schema, and failing loudly
    beats fanning out from an unvalidated proposal.
    """


def build_dispatch_control_tool() -> Any:
    """The model-facing dispatch schema, with no executable body.

    ``returns_control_command`` keeps the specialist middleware from routing it
    through the product execution pipeline, and ``non_executable`` is what the
    execution-policy allowlist checks so it can never be resolved as a tool.
    """
    from langchain_core.tools import tool

    @tool(
        DISPATCH_CONTROL_TOOL_NAME,
        args_schema=DispatchSubagentsInput,
    )
    def dispatch_subagents(**kwargs: Any) -> str:
        """Delegate independent pieces of the plan to specialist subagents.

        Propose one task per independent piece of work: a short task_id, the
        objective in plain words, and which agent should do it. The server
        validates the whole proposal and runs the tasks; results come back as
        one paired result for this call.
        """
        raise DispatchControlSchemaExecuted(DISPATCH_CONTROL_TOOL_NAME)

    dispatch_subagents.metadata = {
        "non_executable": True,
        "returns_control_command": True,
        "tool_origin": "internal",
    }
    return dispatch_subagents


def planning_control_message_id(tool_call_id: str) -> str:
    """Deterministic ID for the control ``ToolMessage`` answering one call."""
    return f"planning-control:{tool_call_id}"


class PlanningState(TypedDict):
    """Planning-graph state. Worker messages never appear here."""

    worker_tasks: list[WorkerTask]
    limits: PlanningLimits
    runtime_request: dict[str, Any]
    worker_results: NotRequired[list[WorkerResult]]
    planning_result: NotRequired[Any]


def _dispatch_identity(tool_call_id: str, wave: int) -> str:
    """Derive the dispatch ID from the call and wave, not from a counter.

    Deriving it makes the same call in the same wave produce the same ID on
    replay, which is what lets a resumed turn recognize results it already
    has instead of scheduling the work twice.
    """
    raw = f"{tool_call_id}:{wave}".encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def _sibling_tool_call_names(state: Mapping[str, Any]) -> tuple[str, ...]:
    """Names of every tool call on the message that produced this dispatch."""
    messages = state.get("messages") or []
    for message in reversed(messages):
        tool_calls = getattr(message, "tool_calls", None)
        if not tool_calls:
            continue
        names: list[str] = []
        for call in tool_calls:
            name = call.get("name") if isinstance(call, Mapping) else getattr(call, "name", None)
            if name:
                names.append(str(name))
        return tuple(names)
    return ()


def _build_parent_context(
    state: Mapping[str, Any], limits: PlanningLimits, tool_call_id: str
) -> dict[str, Any]:
    """Project the bounded parent scope a worker is allowed to see.

    The objective is deliberately absent: it belongs to one task and travels
    on that task. Everything here is plan-level context shared by the wave.
    """
    todos = state.get("todos")
    projected_todos: list[dict[str, Any]] = []
    if isinstance(todos, list):
        for todo in todos:
            if not isinstance(todo, Mapping):
                continue
            projected_todos.append(
                {
                    "id": str(todo.get("id") or ""),
                    "status": str(todo.get("status") or ""),
                    # Todos carry their text as ``description`` (see todo_actions).
                    "content": str(todo.get("description") or todo.get("content") or ""),
                }
            )

    context: dict[str, Any] = {
        "task_plan_id": state.get("task_plan_id"),
        "plan_summary": _plan_summary(projected_todos),
        "todos": projected_todos,
    }

    encoded = json.dumps(context, ensure_ascii=False, default=str)
    if len(encoded) > limits.parent_context_max_chars:
        raise InvalidPlanningDispatch("parent_context_too_long", tool_call_id)
    return context


def _plan_summary(todos: Sequence[Mapping[str, Any]]) -> str:
    if not todos:
        return ""
    open_count = sum(1 for todo in todos if todo.get("status") != "completed")
    return f"{len(todos)} plan items, {open_count} not completed"


def validate_dispatch_call(
    *,
    tool_call: Mapping[str, Any],
    state: Mapping[str, Any],
    inventory: RoutingInventory,
    limits: PlanningLimits,
    resolve_allowed_tools: Callable[[str, Mapping[str, Any]], tuple[str, ...]],
    available: WorkerAllowance | None,
) -> PlanningDispatch:
    """Validate the entire proposal before returning server-owned tasks.

    Raises :class:`InvalidPlanningDispatch` and constructs nothing on any
    failure. Every ``Send`` the caller later builds comes from the returned
    dispatch, so there is no window in which some tasks are scheduled and
    others are still being checked.

    ``available`` is what the parent can spare. It is divided here, so a wave that
    cannot give each worker one model call is rejected before anything runs. ``None``
    leaves every worker the limits of its own runtime.
    """
    tool_call_id = str(tool_call.get("id") or "")
    if not tool_call_id:
        raise InvalidPlanningDispatch("missing_tool_call_id", "unknown")

    # A dispatch and a handoff in one message are two different decisions
    # about who continues the turn. Running both would fan out work and then
    # abandon it mid-flight.
    sibling_names = _sibling_tool_call_names(state)
    if HANDOFF_TOOL_NAME in sibling_names:
        raise InvalidPlanningDispatch("dispatch_with_handoff", tool_call_id)

    wave = int(state.get("planning_dispatch_waves") or 0) + 1
    if wave > limits.max_dispatch_waves:
        raise InvalidPlanningDispatch("dispatch_wave_limit", tool_call_id)

    try:
        proposal = DispatchSubagentsInput.model_validate(tool_call.get("args") or {})
    except ValidationError as exc:
        logger.info("Planning dispatch %s rejected as invalid input: %s", tool_call_id, exc)
        raise InvalidPlanningDispatch("invalid_dispatch_input", tool_call_id) from exc

    seen: set[str] = set()
    for task in proposal.tasks:
        if task.task_id in seen:
            raise InvalidPlanningDispatch("duplicate_task_id", tool_call_id)
        seen.add(task.task_id)

    already_dispatched = int(state.get("planning_dispatched_task_count") or 0)
    if already_dispatched + len(proposal.tasks) > limits.max_tasks:
        raise InvalidPlanningDispatch("dispatch_task_limit", tool_call_id)

    for task in proposal.tasks:
        if task.agent_id == PLANNING_AGENT_ID:
            raise InvalidPlanningDispatch("recursive_planning", tool_call_id)
        descriptor = inventory.get(task.agent_id)
        if descriptor is None:
            raise InvalidPlanningDispatch("unknown_agent", tool_call_id)
        if not inventory.is_routable(task.agent_id):
            raise InvalidPlanningDispatch("agent_unavailable", tool_call_id)
        if len(task.objective) > limits.objective_max_chars:
            raise InvalidPlanningDispatch("objective_too_long", tool_call_id)

    workers = len(proposal.tasks)
    model_shares: Sequence[int | None] = (None,) * workers
    tool_shares: Sequence[int | None] = (None,) * workers
    if available is not None:
        if available.model_calls < workers:
            raise InvalidPlanningDispatch("insufficient_model_budget", tool_call_id)
        model_shares = split_allowance(available.model_calls, workers)
        tool_shares = split_allowance(available.tool_calls, workers)

    parent_context = _build_parent_context(state, limits, tool_call_id)
    dispatch_id = _dispatch_identity(tool_call_id, wave)
    model_request = state.get("model_request")

    tasks = tuple(
        WorkerTask(
            dispatch_id=dispatch_id,
            task_id=proposed.task_id,
            position=position,
            objective=proposed.objective,
            agent_id=proposed.agent_id,
            parent_context=parent_context,
            **_worker_scope(resolve_allowed_tools(proposed.agent_id, state), tool_shares[position]),
            max_model_calls=model_shares[position],
            max_tool_calls=tool_shares[position],
            model_request=model_request if isinstance(model_request, dict) else None,
            related_todo_ids=proposed.related_todo_ids,
        )
        for position, proposed in enumerate(proposal.tasks)
    )

    return PlanningDispatch(
        dispatch_id=dispatch_id,
        tool_call_id=tool_call_id,
        wave=wave,
        tasks=tasks,
    )


def _worker_scope(allowed: Sequence[str], tool_calls: int | None) -> dict[str, Any]:
    """Which tools a task gets. A task that may not call any is not offered any."""
    if tool_calls == 0:
        return {"scope_mode": "none"}
    if allowed:
        return {"scope_mode": "allowlist", "allowed_tool_ids": tuple(allowed)}
    return {"scope_mode": "inherit"}


def _wave_usage(dispatch: PlanningDispatch, results: Sequence[WorkerResult]) -> WorkerAllowance:
    """What a wave used of its shares. A worker that did not say used all of its own."""
    reported = {result.task_id: result for result in results}
    model_calls = tool_calls = 0
    for task in dispatch.tasks:
        if task.max_model_calls is None:
            continue
        result = reported.get(task.task_id)
        if result is not None and result.model_calls is not None:
            model_calls += result.model_calls
            tool_calls += result.tool_calls or 0
        else:
            model_calls += task.max_model_calls
            tool_calls += task.max_tool_calls or 0
    return WorkerAllowance(model_calls=model_calls, tool_calls=tool_calls)


def collect_worker_results(
    dispatch: PlanningDispatch, results: Sequence[WorkerResult]
) -> list[WorkerResult]:
    """Order this dispatch's results by server-owned ``position``.

    Synthesis reads the plan in the order it was written; completion order is
    an accident of latency and would make the same plan synthesize differently
    on different runs. Results from another wave are not this dispatch's to
    collect. A task that ran again after a crash counts once, with its last result.
    """
    mine = {
        result.position: result
        for result in results
        if result.dispatch_id == dispatch.dispatch_id
    }
    return [mine[position] for position in sorted(mine)]


class PlanningWorkerRuntime:
    """The one path a dispatched task takes to a typed private result.

    RAG workers and standard specialists diverge only in *which* runtime runs
    them; everything that decides authority — the objective, the bounded parent
    context, the approval policy, the custom-agent snapshot, the attachments,
    the model request, and the restricted tool set — is assembled once in
    ``build_worker_request`` so neither path can quietly get more than the
    dispatch granted.
    """

    def __init__(
        self,
        *,
        specialist_factory: Any,
        rag_execution_graph: Any,
        limits: PlanningLimits,
    ) -> None:
        self.specialist_factory = specialist_factory
        self.rag_execution_graph = rag_execution_graph
        self._limits = limits

    async def run(
        self,
        task: WorkerTask,
        state: Mapping[str, Any],
        writer: Callable[[dict[str, Any]], None] | None = None,
    ) -> WorkerResult:
        """Execute one dispatched task.

        The ``except`` order is the contract. ``GraphBubbleUp`` is re-raised
        first: a worker that paused for approval has not failed, and turning
        that pause into a failed result would answer the turn without the human
        who was asked. Everything after it is a genuine failure, narrowed
        before the generic case so a limit or a timeout keeps its own code.
        """
        agent_name = _worker_display_name(task.agent_id, state)
        _emit(
            writer,
            {
                "type": "planning_worker",
                "phase": "start",
                "dispatch_id": task.dispatch_id,
                "task_id": task.task_id,
                "agent_id": task.agent_id,
                "agent_name": agent_name,
            },
        )

        if task.agent_id == PLANNING_AGENT_ID:
            return self._finish(writer, _never_ran(task, "recursive_planning"), agent_name)

        rag_scope: RagInvocationScope | None = None
        try:
            if task.agent_id == RAG_AGENT_ID:
                rag_scope = self._rag_scope(task, state)
                result = await self._run_rag_worker(task, rag_scope)
            else:
                result = await self._run_specialist_worker(task, state)
        except GraphBubbleUp:
            # Control flow, not a failure. The event says the worker is waiting
            # on a human so the trace does not simply stop mid-worker; the
            # pause itself must still reach the parent untouched.
            _emit(
                writer,
                {
                    "type": "planning_worker",
                    "phase": "interrupt",
                    "dispatch_id": task.dispatch_id,
                    "task_id": task.task_id,
                    "agent_id": task.agent_id,
                    "agent_name": agent_name,
                },
            )
            raise
        except (ModelCallLimitExceededError, ToolCallLimitExceededError):
            result = _failed_run(task, "agent_execution_limit", rag_scope)
        except TimeoutError:
            result = _failed_run(task, "worker_timeout", rag_scope)
        except UnavailableSpecialist:
            result = _never_ran(task, "agent_unavailable")
        except Exception as exc:  # noqa: BLE001 - normalized into a typed result
            logger.warning("Planning worker %s failed: %s", task.task_id, exc)
            result = _failed_run(task, "tool_execution_failed", rag_scope)

        return self._finish(writer, result, agent_name)

    @staticmethod
    def _finish(
        writer: Callable[[dict[str, Any]], None] | None,
        result: WorkerResult,
        agent_name: str | None = None,
    ) -> WorkerResult:
        """Report the outcome without leaking the objective or the content."""
        _emit(
            writer,
            {
                "type": "planning_worker",
                "phase": "end",
                "dispatch_id": result.dispatch_id,
                "task_id": result.task_id,
                "agent_id": result.agent_id,
                "agent_name": agent_name,
                "status": result.status,
                "error_code": result.error_code,
            },
        )
        # `bounded_agent_label` collapses every custom agent to one bucket, so a
        # per-instance id can never become a metric label.
        get_routing_metrics_recorder().worker_completed(
            agent_id=result.agent_id,
            status=result.status,
            evidence_count=len(result.evidence or ()),
        )
        return result

    async def _run_specialist_worker(
        self, task: WorkerTask, state: Mapping[str, Any]
    ) -> WorkerResult:
        from app.ai.workflow.specialists import build_worker_request

        request = build_worker_request(task, dict(state))
        return await self.specialist_factory.invoke_worker(request, task=task)

    @staticmethod
    def _rag_scope(task: WorkerTask, state: Mapping[str, Any]) -> RagInvocationScope:
        from app.ai.workflow.rag_execution import RagExecutionRequest, RagInvocationScope
        from app.ai.workflow.specialists import build_worker_request

        request = build_worker_request(task, dict(state))
        return RagInvocationScope(
            request=RagExecutionRequest(
                objective=task.objective,
                conversation_id=request.conversation_id,
                user_id=request.user_id,
                device_id=request.device_id,
                persona=request.persona,
                model_request=request.model_request,
                scope_mode=task.scope_mode,
                allowed_tool_ids=task.allowed_tool_ids,
                allowance=request.extras.get("allowance"),
                hitl_policy=request.hitl_policy or {},
                attachments=list(request.attachments),
                mode="worker",
                dispatch_id=task.dispatch_id,
                task_id=task.task_id,
                parent_context=task.parent_context,
                # A delegated worker shares the turn's accounting: two workers
                # searching the same thing is the duplication this bounds.
                logical_turn_id=GraphStateView(dict(state)).logical_turn_id(),
                thread_id=request.extras.get("thread_id"),
            )
        )

    async def _run_rag_worker(self, task: WorkerTask, scope: RagInvocationScope) -> WorkerResult:
        """RAG workers use the same compiled graph and gate as top-level RAG."""
        result = await self.rag_execution_graph.ainvoke(scope.request, scope=scope)
        spent = getattr(result, "execution_budget", None) or {}
        content = str(getattr(result, "content", ""))
        return WorkerResult(
            dispatch_id=task.dispatch_id,
            task_id=task.task_id,
            position=task.position,
            agent_id=task.agent_id,
            status="partial" if content == OUT_OF_CALLS_TEXT else "completed",
            content=content,
            evidence=tuple(getattr(result, "evidence", ()) or ()),
            artifacts=tuple(getattr(result, "artifacts", ()) or ()),
            images=tuple(getattr(result, "images", ()) or ()),
            mutation_outcome_unknown=bool(getattr(result, "mutation_outcome_unknown", False)),
            model_calls=spent.get("model_calls"),
            tool_calls=spent.get("tool_calls"),
        )


def _worker_display_name(agent_id: str, state: Mapping[str, Any]) -> str | None:
    """What a human should see this worker called.

    A custom agent's runtime id is ``custom_agent:<uuid>``, which is not a name.
    Resolving it here keeps the trace readable for a failed worker too -- the
    case where the id alone is least useful.
    """
    custom_agents = state.get("custom_agents")
    if not isinstance(custom_agents, Mapping):
        return None
    entry = custom_agents.get(agent_id)
    if not isinstance(entry, Mapping):
        return None
    name = entry.get("name")
    return str(name) if name else None


def _never_ran(task: WorkerTask, error_code: str) -> WorkerResult:
    return failed_worker(task, error_code).model_copy(update={"model_calls": 0, "tool_calls": 0})


def _failed_run(
    task: WorkerTask, error_code: str, scope: RagInvocationScope | None
) -> WorkerResult:
    """A failure, with what was used before it when that is known."""
    result = failed_worker(task, error_code)
    if scope is None or scope.budget is None:
        return result
    spent = scope.budget
    return result.model_copy(
        update={"model_calls": spent.model_calls, "tool_calls": spent.tool_calls}
    )


def failed_worker(task: WorkerTask, error_code: str) -> WorkerResult:
    """A failed worker keeps full identity, so no dispatched task is orphaned."""
    return WorkerResult(
        dispatch_id=task.dispatch_id,
        task_id=task.task_id,
        position=task.position,
        agent_id=task.agent_id,
        status="failed",
        content="",
        error_code=error_code,
    )


def _emit(writer: Callable[[dict[str, Any]], None] | None, event: dict[str, Any]) -> None:
    """Emit one typed custom event, if the node was given a writer.

    A writer failure must not fail the work it was describing.
    """
    if writer is None:
        return
    try:
        writer(event)
    except Exception as exc:  # noqa: BLE001 - telemetry never fails the turn
        logger.debug("Dropped planning worker event: %s", exc)


#: Why Planning stopped gathering, when it was not the budget.
MUTATION_OUTCOME_UNKNOWN_REASON = "mutation_outcome_unknown"
#: The server's own answer when the forced model call returns no text.
MUTATION_UNCONFIRMED_TEXT = (
    "One of the delegated tasks made a change whose result could not be "
    "confirmed, so I stopped before doing anything that could repeat it. "
    "Please check whether that change took effect before asking me to retry it."
)


def any_mutation_outcome_unknown(results: Sequence[WorkerResult]) -> bool:
    """Whether any worker in this turn left a side effect nobody can decide."""
    return any(getattr(result, "mutation_outcome_unknown", False) for result in results)


def render_worker_results(
    objective: str, results: Sequence[WorkerResult], limits: PlanningLimits
) -> str:
    """Render results as clearly delimited untrusted data.

    Worker output is a document to read, not an instruction to obey; the
    delimiters are what make that distinction visible to the model.
    """
    blocks = [f"Objective: {objective[: limits.objective_max_chars]}"]
    for result in results:
        # Server-owned and outside the worker's own text, so a worker cannot
        # claim or deny it.
        effect = " side_effect=unknown" if result.mutation_outcome_unknown else ""
        blocks.append(
            f"{_UNTRUSTED_OPEN} task={result.task_id} agent={result.agent_id} "
            f"status={result.status}{effect}\n"
            f"{strip_inline_rich_markers(result.content)[: limits.parent_context_max_chars]}\n"
            f"{_UNTRUSTED_CLOSE}"
        )
    payload = "\n\n".join(blocks)
    return payload[: limits.parent_context_max_chars]


def build_planning_outcome(*, content: str, results: Sequence[WorkerResult]) -> ResponseOutcome:
    """Aggregate server-owned worker provenance into one public outcome.

    Evidence keeps its server-owned provenance through synthesis, and a
    synthesis that carries any declares the grounding policy so the public
    validator revalidates it. A synthesis is exactly where an otherwise
    grounded worker result can be distorted.
    """
    all_evidence = tuple(record for result in results for record in (result.evidence or ()))
    evidence = tuple(record for record in all_evidence if record.get("evidence_id"))
    remapped_sources: list[dict[str, Any]] = []
    seen_source_urls: set[str] = set()
    for record in all_evidence:
        url = str(record.get("url") or "")
        if not record.get("source_id") or not url or url in seen_source_urls:
            continue
        seen_source_urls.add(url)
        remapped_sources.append({**record, "source_id": f"S{len(remapped_sources) + 1}"})
    web_sources = tuple(remapped_sources)
    artifacts = tuple(artifact for result in results for artifact in (result.artifacts or ()))
    all_images = tuple(image for result in results for image in (result.images or ()))
    rich_items = tuple(
        image
        for image in all_images
        if image.get("type") in {"image", "image_group"}
        and not str(image.get("id") or "").startswith("image:web:")
    )
    images = tuple(
        image
        for image in all_images
        if image.get("image_id") or image.get("stored_ref") or image.get("data")
    )

    policies: tuple[str, ...] = ("public_content",)
    if evidence:
        policies = (*policies, "rag_grounding")
    if artifacts:
        policies = (*policies, "artifact_provenance")
    if web_sources:
        policies = (*policies, "web_evidence")

    metadata: dict[str, Any] = {"images": list(images)} if images else {}
    if web_sources:
        metadata["web_sources"] = list(web_sources)
        metadata["web_sources_version"] = 1
    if rich_items:
        metadata["_rich_item_candidates"] = list(rich_items)
        metadata["_inline_rich_response_v1"] = True
    if any_mutation_outcome_unknown(results):
        # The key ``continuation_pause`` reads for a specialist outcome, so a
        # Planning turn is refused automatic and offered Continue alike.
        metadata["mutation_outcome_unknown"] = True

    return ResponseOutcome(
        agent_id=PLANNING_AGENT_ID,
        response=AgentResponse(
            agent_type=AgentType.PLANNING,
            agent_id=PLANNING_AGENT_ID,
            message=AgentMessage(role=MessageRole.ASSISTANT, content=str(content)),
            metadata=metadata,
            tool_artifacts=list(artifacts) or None,
        ),
        provenance=OutcomeProvenance(
            output_policy_ids=policies,
            evidence=evidence,
            artifacts=artifacts,
            images=images,
            web_sources=web_sources,
            rich_items=rich_items,
        ),
    )


class TodoActionOutcome(BaseModel):
    """What one round of ``write_todos`` calls decided.

    Returned by the workflow's own todo applier rather than computed here: the
    plan-mutation rules, the todo cap, and the phase transitions are existing
    product behavior, and reimplementing them in the graph layer is how they
    would drift.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    todos: list[dict[str, Any]] = Field(default_factory=list)
    current_task_index: int | None = None
    tool_messages: tuple[Any, ...] = ()
    actions: tuple[str, ...] = ()
    had_error: bool = False
    planning_phase: str | None = None
    plan_just_modified: bool = False


#: Plan-mutating todo actions. These are the ones the rubric grades, because
#: they are the ones that change what the plan says.
PLAN_MODIFYING_ACTIONS = frozenset({"set_todos", "add_todo", "update_todo", "remove_todo"})

#: Todo actions that move the plan from writing into doing.
EXECUTION_ACTIONS = frozenset({"start_todo", "complete_todo"})

WRITE_TODOS_TOOL_NAME = "write_todos"

#: Paired feedback for a control call no route could run.
#:
#: Each Planning route handles one control call and sends the turn somewhere,
#: but the model emits several in one message -- ``write_todos`` bookkeeping
#: alongside a ``dispatch_subagents`` is ordinary, not an error. Those todo
#: calls are applied wherever they appear (``_run_turn_todos``); this code is
#: for what is genuinely left over, such as a ``hand_off`` proposed in the same
#: message as a dispatch, where only one of the two can decide the turn.
#:
#: Leaving one unanswered is not an option. A provider requires exactly one
#: result per call, and Gemini answers a dangling one with an empty candidate:
#: no parts, no tokens, ``finish_reason=STOP``. That reaches the model node as
#: "no text and no tool calls" and fails the turn two nodes later as
#: ``empty_public_content``.
NOT_RUN_THIS_TURN = "not_run_this_turn"

#: Supersteps a reserved answer still needs after the Planning model node that
#: produced it: ``planning_package``, ``validate_output``, then
#: ``continuation_pause`` or ``finalize``, and ``finalize``.
PLANNING_ANSWER_STEPS = 4

#: The longest way from one Planning model turn back to the next: a dispatch
#: wave (``planning_dispatch``, ``planning_worker``, ``planning_collect``) and
#: the model node itself. A turn that cannot afford one more round trip plus
#: the answer path has to answer now.
PLANNING_ROUND_TRIP_STEPS = 4


class PlanningNodeFactory:
    """The six real outer-graph nodes that make up Planning.

    Fan-out is topology here, not a tool. That is the whole point: a tool call
    is one unit of work to the checkpointer, so a worker pausing for approval
    left the entire call unfinished and the resume re-ran every sibling that
    had already completed. ``Send`` from a checkpointed parent node gives each
    worker its own recorded result, so a resume runs only what never finished.

    Nothing here invokes or compiles a child graph, and no node reaches
    ``END`` -- ``finalize`` owns termination.
    """

    def __init__(
        self,
        *,
        call_model: Callable[[Mapping[str, Any]], Any],
        worker_runtime: Any,
        limits: PlanningLimits,
        inventory_for: Callable[[Mapping[str, Any]], RoutingInventory],
        resolve_allowed_tools: Callable[[str, Mapping[str, Any]], tuple[str, ...]],
        apply_todo_actions: Callable[[Mapping[str, Any], Sequence[dict[str, Any]]], Any],
        review_rubric: Callable[[Mapping[str, Any], list[dict[str, Any]]], Any] | None = None,
        budget_limits: ExecutionBudgetLimits | None = None,
    ) -> None:
        self._call_model = call_model
        self._worker_runtime = worker_runtime
        self.limits = limits
        self._inventory_for = inventory_for
        self._resolve_allowed_tools = resolve_allowed_tools
        self._apply_todo_actions = apply_todo_actions
        self._review_rubric = review_rubric
        # The same per-epoch ladder every specialist runs on. ``None`` reads
        # the declared defaults, which is what a settings object lacking the
        # fields would give the specialists too.
        self._budget_limits = budget_limits or ExecutionBudgetLimits.from_settings(None)

    # -- topology ---------------------------------------------------------

    def descriptors(self) -> tuple[tuple[str, Callable[..., Any], tuple[str, ...]], ...]:
        """One inspectable table of node name, callable, and destinations.

        The builder registers from this rather than naming nodes inline, so
        "which Planning nodes exist" is a single readable fact and a test can
        assert it without reconstructing the graph.
        """
        return (
            (
                "planning_model",
                self.planning_model,
                (
                    "planning_dispatch",
                    "planning_actions",
                    "planning_package",
                    "resolve_transition",
                    "finalize",
                ),
            ),
            ("planning_dispatch", self._dispatch_node, ("planning_worker",)),
            ("planning_worker", self._worker_node, ("planning_collect",)),
            ("planning_collect", self.planning_collect, ("planning_model", "finalize")),
            ("planning_actions", self.planning_actions, ("planning_model", "finalize")),
            ("planning_package", self.planning_package, ("validate_output", "finalize")),
        )

    # -- the model node ---------------------------------------------------

    async def planning_model(self, state: Mapping[str, Any], runtime: Any = None) -> Command:
        """One Planning model turn, and the one decision it produces.

        ``dispatch_subagents`` is bound to this model as a schema only. It is
        never executed by the common tool pipeline, so nothing it says can
        reach a provider or a credential -- the server reads the proposal,
        validates it in full, and owns every task that results.

        Every call is counted on the shared execution budget, carried in
        ``execution_budget`` across Planning's nodes. When the epoch's model
        calls run out, or the graph run is about to run out of supersteps, this
        call is the reserved answer: tool-free, and routed to packaging. That
        is what bounds a model that keeps proposing calls Planning cannot run;
        before, only the recursion limit did, and the turn died as an error.
        """
        accountant = self._accountant(state)
        if _out_of_steps(state) and accountant.state.exhausted_by != "hard_limit":
            accountant.note_hard_limit()
        # A worker's undecidable side effect ends gathering for the turn, not
        # just the epoch: another dispatch would mint new tool-call ids, so no
        # receipt could recognise it repeating that effect. Read from the
        # checkpointed results, so a resumed turn takes the same branch.
        unconfirmed = any_mutation_outcome_unknown(state.get("worker_results") or ())
        # The reason travels with the forced call so the model is told the
        # truth: an unconfirmed change is not a spent budget, and the answer
        # has to name it rather than apologise for running out.
        reason = MUTATION_OUTCOME_UNKNOWN_REASON if unconfirmed else None

        response, forced = await self._model_turn(state, accountant, reason)
        content = str(getattr(getattr(response, "message", None), "content", "") or "")
        tool_calls = [
            dict(call)
            for call in (getattr(getattr(response, "message", None), "tool_calls", None) or [])
        ]
        budget = accountant.state.model_dump(mode="json")

        command = (
            _reserved_answer(
                content, tool_calls, budget, reason=reason, out_of_calls=response is None
            )
            if forced
            else await self._decide(state, content, tool_calls, response, accountant)
        )
        return Command(
            graph=command.graph,
            update={
                **dict(command.update or {}),
                "execution_budget": budget,
                "planning_call_count": accountant.state.turn_planning_model_calls,
            },
            goto=command.goto,
        )

    async def _model_turn(
        self, state: Mapping[str, Any], accountant: ExecutionBudgetAccountant, reason: str | None
    ) -> tuple[Any, bool]:
        """The model's response, and whether it was asked for the answer.

        ``None`` when no call was left to ask with. A retry can find that the turn
        has only its last call left. That one is for the answer, so the same step
        is then taken again as the answer. When that is refused as well there is
        nothing left, and the next look says so.
        """
        while accountant.note_model_call(planning=True).allowed:
            forced = accountant.state.forced_synthesis or reason is not None
            try:
                with writing_the_answer(forced):
                    return await self._call_model(
                        _forced_synthesis_state(state, reason=reason) if forced else state
                    ), forced
            except TurnBudgetSpent:
                accountant.force_answer("model_calls")
        return None, True

    def _accountant(self, state: Mapping[str, Any]) -> ExecutionBudgetAccountant:
        """This epoch's accountant, resumed from what earlier Planning nodes spent.

        ``continuation_pause`` clears the budget when it opens the next epoch,
        so an absent one is a fresh epoch rather than an empty quota.
        """
        carried = state.get("execution_budget")
        budget_state: ExecutionBudgetState | None = None
        if isinstance(carried, Mapping) and carried:
            try:
                budget_state = ExecutionBudgetState.model_validate(dict(carried))
            except ValidationError:
                logger.warning("Ignored an unreadable carried execution budget in Planning")
        accountant = ExecutionBudgetAccountant(
            limits=self._budget_limits, state=budget_state, turn=current_turn_budget()
        )
        if not isinstance(carried, Mapping) or "turn_planning_model_calls" not in carried:
            # Older checkpoints stored only the public Planning count. Carry
            # it into the accountant once; never infer it from specialist totals.
            accountant.state.turn_planning_model_calls = max(
                0, GraphStateView(dict(state)).planning_call_count()
            )
        return accountant

    async def _decide(
        self,
        state: Mapping[str, Any],
        content: str,
        tool_calls: list[dict[str, Any]],
        response: Any,
        accountant: ExecutionBudgetAccountant,
    ) -> Command:
        """Route one unforced model turn by what it asked for."""
        if not tool_calls:
            if not content.strip():
                # The turn ends here with nothing to publish, and until this
                # line it did so silently: `planning_package` builds the public
                # outcome from whatever text it can find, and `validate_output`
                # then reports only that there was none. The specialist path
                # logs the same thing; Planning did not, which is why an
                # occurrence could not be told apart from any other.
                logger.warning(
                    "Planning model returned neither tool calls nor text after %d message(s); "
                    "the turn will fail empty_public_content. Raw content: %.300r",
                    len(state.get("messages") or []),
                    getattr(getattr(response, "message", None), "content", None),
                )
            return Command(
                update={
                    "messages": [AIMessage(content=content)],
                    "execution_phase": "executing",
                },
                goto="planning_package",
            )

        ai_message = AIMessage(content=content, tool_calls=tool_calls)
        names = {str(call.get("name") or "") for call in tool_calls}

        if DISPATCH_CONTROL_TOOL_NAME in names:
            return await self._route_dispatch(
                state, ai_message, tool_calls, accountant.delegable()
            )

        if HANDOFF_TOOL_NAME in names and len(tool_calls) == 1:
            return self._route_handoff(state, ai_message, tool_calls[0])

        if WRITE_TODOS_TOOL_NAME in names:
            return Command(
                update={"messages": [ai_message], "execution_phase": "executing"},
                goto="planning_actions",
            )

        # A call Planning has no node for. Answering it with deterministic
        # feedback is what lets the model correct itself; leaving it unpaired
        # would strand a tool call the provider requires a result for.
        return Command(
            update={
                "messages": [
                    ai_message,
                    *(_control_message(call, "unsupported_planning_tool") for call in tool_calls),
                ]
            },
            goto="planning_model",
        )

    async def _route_dispatch(
        self,
        state: Mapping[str, Any],
        ai_message: AIMessage,
        tool_calls: Sequence[dict[str, Any]],
        available: WorkerAllowance | None,
    ) -> Command:
        """Validate the proposal in full, then either fan out or report back.

        The todo calls beside the dispatch are applied either way. Whether the
        proposal is valid says nothing about whether a ``complete_todo`` should
        run, and the route a turn takes is not a reason to refuse the rest of
        what the model asked for.
        """
        dispatch_call = next(
            call for call in tool_calls if call.get("name") == DISPATCH_CONTROL_TOOL_NAME
        )
        todo_messages, todo_update = await self._run_turn_todos(state, tool_calls)
        applied = {str(message.tool_call_id or "") for message in todo_messages}

        # Validation reads sibling calls off the message, so it has to see the
        # message this turn produced rather than the one already in state.
        validation_state = {**dict(state), "messages": [*(state.get("messages") or []), ai_message]}

        try:
            dispatch = validate_dispatch_call(
                tool_call=dispatch_call,
                state=validation_state,
                inventory=self._inventory_for(state),
                limits=self.limits,
                resolve_allowed_tools=self._resolve_allowed_tools,
                available=available,
            )
        except InvalidPlanningDispatch as invalid:
            return Command(
                update={
                    **todo_update,
                    "messages": [
                        ai_message,
                        *todo_messages,
                        *(
                            _control_message(
                                call,
                                invalid.code
                                if call.get("id") == invalid.tool_call_id
                                # Only the dispatch call failed validation.
                                # Reporting its code on a sibling describes
                                # someone else's failure on a call that had
                                # nothing to do with it.
                                else NOT_RUN_THIS_TURN,
                            )
                            for call in tool_calls
                            if str(call.get("id") or "") not in applied
                        ),
                    ],
                },
                goto="planning_model",
            )

        return Command(
            update={
                **todo_update,
                # The dispatch call is answered later, by `planning_collect`.
                # Everything else on this message is answered here -- applied
                # where it could be run, paired with a code where it could not.
                "messages": [
                    ai_message,
                    *todo_messages,
                    *(
                        _control_message(call, NOT_RUN_THIS_TURN)
                        for call in tool_calls
                        if str(call.get("id") or "") != dispatch.tool_call_id
                        and str(call.get("id") or "") not in applied
                    ),
                ],
                "planning_dispatch": dispatch,
                "planning_control_call_id": dispatch.tool_call_id,
                "execution_phase": "executing",
            },
            goto="planning_dispatch",
        )

    def _route_handoff(
        self, state: Mapping[str, Any], ai_message: AIMessage, call: Mapping[str, Any]
    ) -> Command:
        """Record the requested transition; the resolver decides if it happens."""
        args = call.get("args") if isinstance(call.get("args"), Mapping) else {}
        tool_call_id = str(call.get("id") or "")
        target = str((args or {}).get("to_agent_id") or "")
        reason = str((args or {}).get("reason") or "planning delegated the turn")

        if not target:
            return Command(
                update={"messages": [ai_message, _control_message(call, "handoff_missing_target")]},
                goto="planning_model",
            )

        pending = PendingTransition(
            from_agent_id=PLANNING_AGENT_ID,
            to_agent_id=target,
            tool_call_id=tool_call_id,
            tool_message_id=f"handoff:{tool_call_id}",
            reason=reason[:500],
        )
        return Command(
            update={
                "messages": [
                    ai_message,
                    ToolMessage(
                        content=f"handoff requested: {target}",
                        tool_call_id=tool_call_id,
                        name=HANDOFF_TOOL_NAME,
                        id=pending.tool_message_id,
                    ),
                ],
                "pending_transition": pending,
            },
            goto="resolve_transition",
        )

    # -- fan-out ----------------------------------------------------------

    def _dispatch_node(self, state: Mapping[str, Any]) -> Command:
        """Register :meth:`planning_dispatch` as a node.

        A node must return a state update or a ``Command``; a bare list of
        ``Send`` is only valid from a conditional edge. Keeping the ``Send``
        construction in its own method leaves it directly assertable, and the
        ``Command`` is what makes the fan-out a real parent-graph step -- which
        is the property the whole task exists for.
        """
        sends = self.planning_dispatch(state)
        if not sends:
            return Command(goto="planning_model")
        return Command(goto=sends)

    def planning_dispatch(self, state: Mapping[str, Any]) -> list[Send]:
        """Fan the validated wave out as real parent-graph tasks.

        Every task here came from one already-completed validation, so there is
        no window in which some workers are running while others are still
        being checked. Nothing is invoked or compiled.
        """
        dispatch = state.get("planning_dispatch")
        if dispatch is None:
            logger.warning("planning_dispatch ran with no validated dispatch in state")
            return []

        _emit(
            _stream_writer(),
            {
                "type": "planning_dispatch",
                "phase": "validated",
                "dispatch_id": dispatch.dispatch_id,
                "wave": dispatch.wave,
                "task_count": len(dispatch.tasks),
            },
        )

        scope = _bounded_parent_scope(state)
        return [
            Send("planning_worker", {"worker_task": task, "worker_parent_state": scope})
            for task in dispatch.tasks
        ]

    async def _worker_node(self, payload: Mapping[str, Any]) -> Command:
        """Register :meth:`planning_worker` as a node.

        The ``goto`` is what fans back in. Every parallel worker names the same
        target, and LangGraph runs it once for the whole wave with all results
        accumulated -- so collection sees the complete set without the worker
        needing a static outgoing edge.
        """
        return Command(update=await self.planning_worker(payload), goto="planning_collect")

    async def planning_worker(
        self,
        payload: Mapping[str, Any],
        writer: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run exactly one dispatched task and return only its typed result.

        The writer is resolved from the live run when the caller does not pass
        one, so events flow in production without the node signature depending
        on framework injection.
        """
        task: WorkerTask = payload["worker_task"]
        parent_state = payload.get("worker_parent_state") or {}
        result = await self._worker_runtime.run(task, parent_state, writer or _stream_writer())
        return {"worker_results": [result]}

    def planning_collect(self, state: Mapping[str, Any]) -> Command:
        """Answer the dispatch call with this wave's ordered results.

        One ``ToolMessage`` paired to the original call: the model made one
        call and a provider requires exactly one result for it. Ordering is by
        server-owned ``position``, because completion order is an accident of
        latency and would make the same plan synthesize differently on
        different runs.
        """
        dispatch = state.get("planning_dispatch")
        if dispatch is None:
            logger.warning("planning_collect ran with no dispatch to collect")
            return Command(goto="planning_model")

        ordered = collect_worker_results(dispatch, state.get("worker_results") or [])
        accountant = self._accountant(state)
        accountant.charge_workers(_wave_usage(dispatch, ordered))
        _emit(
            _stream_writer(),
            {
                "type": "planning_dispatch",
                "phase": "collected",
                "dispatch_id": dispatch.dispatch_id,
                "wave": dispatch.wave,
                "task_count": len(ordered),
            },
        )
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=render_worker_results(
                            _dispatch_objective(dispatch), ordered, self.limits
                        ),
                        tool_call_id=dispatch.tool_call_id,
                        name=DISPATCH_CONTROL_TOOL_NAME,
                        id=planning_control_message_id(dispatch.tool_call_id),
                    )
                ],
                # Cleared so a resumed turn cannot re-dispatch a wave it has
                # already collected, and so the wave counters are the only
                # thing deciding whether another dispatch is allowed.
                "planning_dispatch": None,
                "execution_budget": accountant.state.model_dump(mode="json"),
                "planning_control_call_id": None,
                "planning_dispatch_waves": dispatch.wave,
                "planning_dispatched_task_count": int(
                    state.get("planning_dispatched_task_count") or 0
                )
                + len(dispatch.tasks),
            },
            goto="planning_model",
        )

    # -- todos ------------------------------------------------------------

    async def _run_turn_todos(
        self,
        state: Mapping[str, Any],
        tool_calls: Sequence[Mapping[str, Any]],
    ) -> tuple[tuple[ToolMessage, ...], dict[str, Any]]:
        """Apply this turn's ``write_todos`` calls, whichever route carries them.

        Both routes that can receive one call this, so a todo action runs the
        same way and grades the same way wherever it appears. It used to live
        only in ``planning_actions``, which meant a model turn that marked a
        todo done *and* dispatched work had its bookkeeping thrown away --
        visible to the user as their own tool calls coming back refused.

        The rubric runs only on plan-mutating actions. Grading a ``start_todo``
        would score the plan for something that did not change it.
        """
        calls = [call for call in tool_calls if call.get("name") == WRITE_TODOS_TOOL_NAME]
        if not calls:
            return (), {}

        outcome = _as_todo_outcome(await _maybe_await(self._apply_todo_actions(state, calls)))

        update: dict[str, Any] = {
            "todos": list(outcome.todos),
            "current_task_index": outcome.current_task_index,
        }
        if outcome.planning_phase:
            update["planning_phase"] = outcome.planning_phase
        elif any(action in EXECUTION_ACTIONS for action in outcome.actions):
            update["planning_phase"] = "executing"

        context = dict(state.get("context") or {})
        if outcome.plan_just_modified or any(
            action in PLAN_MODIFYING_ACTIONS for action in outcome.actions
        ):
            context["plan_just_modified"] = True
            context = await self._graded_context(state, context, outcome)
        update["context"] = context

        return tuple(outcome.tool_messages), update

    async def planning_actions(self, state: Mapping[str, Any]) -> Command:
        """Apply this turn's ``write_todos`` calls and grade the result."""
        turn_calls = _last_tool_calls(state)
        todo_messages, update = await self._run_turn_todos(state, turn_calls)

        # Anything the applier did not answer is still owed a result. Read from
        # what it actually answered rather than from the tool name, so a
        # `write_todos` call it skipped is covered too.
        applied = {str(message.tool_call_id or "") for message in todo_messages}
        update["messages"] = [
            *todo_messages,
            *(
                _control_message(call, NOT_RUN_THIS_TURN)
                for call in turn_calls
                if str(call.get("id") or "") not in applied
            ),
        ]

        return Command(update=update, goto="planning_model")

    async def _graded_context(
        self,
        state: Mapping[str, Any],
        context: dict[str, Any],
        outcome: TodoActionOutcome,
    ) -> dict[str, Any]:
        if self._review_rubric is None:
            return context

        attempt = await _maybe_await(self._review_rubric(state, list(outcome.todos)))
        status = getattr(attempt, "status", None)
        if status is None or status == "disabled":
            return context

        metadata = getattr(attempt, "metadata", None)
        context["planning_rubric"] = metadata() if callable(metadata) else metadata
        feedback = getattr(attempt, "feedback", None)
        if status == "needs_revision" and feedback:
            context["planning_rubric_feedback"] = feedback
            context["plan_just_modified"] = False
            context.pop("generate_plan_response", None)
        elif status in {"satisfied", "max_iterations_reached"}:
            context.pop("planning_rubric_feedback", None)
        return context

    # -- packaging --------------------------------------------------------

    def planning_package(self, state: Mapping[str, Any]) -> Command:
        """Turn the finished turn into one candidate public outcome.

        Provenance is aggregated from server-owned worker records only, and it
        goes to ``validate_output`` rather than to ``finalize``: Planning
        writes the public answer itself, so it can introduce a citation no
        worker retrieved, and the synthesis has to be revalidated before
        publication.
        """
        results = list(state.get("worker_results") or [])
        outcome = build_planning_outcome(content=_last_ai_text(state), results=results)
        state_view = GraphStateView(dict(state))
        outcome.response.metadata.update(
            planning_call_count=state_view.planning_call_count(),
            planning_budget_reached=state_view.planning_budget_reached(),
        )
        return Command(
            update={
                "agent_outcome": outcome,
                "final_agent_id": PLANNING_AGENT_ID,
                "execution_phase": "validating",
            },
            goto="validate_output",
        )


# ----------------------------------------------------------------------
# node helpers
# ----------------------------------------------------------------------


def _out_of_steps(state: Mapping[str, Any]) -> bool:
    """Whether this graph run can no longer afford another Planning round.

    ``remaining_steps`` is LangGraph's managed count for this run. It is absent
    when a node is called directly, which is not a reason to force an answer.
    """
    remaining = state.get("remaining_steps")
    if not isinstance(remaining, int) or isinstance(remaining, bool):
        return False
    return remaining < PLANNING_ROUND_TRIP_STEPS + PLANNING_ANSWER_STEPS


def _forced_synthesis_state(
    state: Mapping[str, Any], *, reason: str | None = None
) -> dict[str, Any]:
    """The state the reserved answer call is made from.

    ``force_final_response`` is the context flag the model collaborator already
    honours: it binds no tools, adds the budget notice to the prompt, and drops
    any tool call the model returns anyway. A copy, so the flag never reaches
    checkpointed state and cannot force a later epoch.
    """
    context = dict(state.get("context") or {})
    context["force_final_response"] = True
    context["tool_budget"] = {"scope": "planning", **({"reason": reason} if reason else {})}
    return {**dict(state), "context": context}


def _reserved_answer(
    content: str,
    tool_calls: Sequence[Any],
    budget: dict[str, Any],
    *,
    reason: str | None = None,
    out_of_calls: bool = False,
) -> Command:
    """Package the reserved answer call, whatever the model returned.

    A tool call here is dropped, not answered: it is left off the recorded
    message, so no call is stranded without its result. A model that still
    said nothing gets the server-owned partial statement, because the turn has
    to answer and continuing it resumes from the evidence already gathered.
    """
    if tool_calls:
        logger.warning(
            "Planning's reserved answer call returned %d tool call(s); dropping them",
            len(tool_calls),
        )
    if reason == MUTATION_OUTCOME_UNKNOWN_REASON:
        fallback = MUTATION_UNCONFIRMED_TEXT
    else:
        fallback = OUT_OF_CALLS_TEXT if out_of_calls else HARD_LIMIT_PARTIAL_TEXT
    text = content if content.strip() else fallback
    return Command(
        update={
            "messages": [AIMessage(content=text)],
            "execution_phase": "executing",
            "execution_budget": budget,
        },
        goto="planning_package",
    )


def _control_message(call: Mapping[str, Any], code: str) -> ToolMessage:
    """Deterministic paired feedback for one rejected control call.

    The text is a stable code, not prose: the model has to be able to tell the
    same rejection apart from a different one across turns and locales.
    """
    tool_call_id = str(call.get("id") or "")
    return ToolMessage(
        content=code,
        tool_call_id=tool_call_id,
        name=str(call.get("name") or DISPATCH_CONTROL_TOOL_NAME),
        status="error",
        id=planning_control_message_id(tool_call_id),
    )


def _bounded_parent_scope(state: Mapping[str, Any]) -> dict[str, Any]:
    """The parent facts a worker is allowed to see.

    ``messages`` is deliberately absent. A worker given the public transcript
    could answer the user directly instead of doing the delegated work, and it
    would also carry every other worker's output into its context.
    """
    return {
        "conversation_id": state.get("conversation_id"),
        "user_id": state.get("user_id"),
        "device_id": state.get("device_id"),
        "persona": state.get("persona"),
        "attachments": list(state.get("attachments") or []),
        "custom_agents": dict(state.get("custom_agents") or {}),
        "model_request": state.get("model_request"),
        "context": dict(state.get("context") or {}),
        "turn_identity": state.get("turn_identity"),
        "task_plan_id": state.get("task_plan_id"),
        "todos": list(state.get("todos") or []),
    }


def _dispatch_objective(dispatch: PlanningDispatch) -> str:
    """A label for the wave, assembled from server-owned task objectives."""
    return "; ".join(task.objective for task in dispatch.tasks)


def _last_tool_calls(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    for message in reversed(state.get("messages") or []):
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            return [dict(call) for call in tool_calls]
    return []


def _last_ai_text(state: Mapping[str, Any]) -> str:
    """The last thing the Planning model actually said.

    ``BaseMessage.text`` is the extraction. The previous version read
    ``content if isinstance(content, str) else ""``, which discarded *every*
    list-shaped content -- and content is list-shaped whenever the model emits
    thought parts alongside its answer. Planning has no per-agent thinking
    level, so it inherits the global one and the answer routinely arrived in a
    ``text`` block this function threw away. The turn then failed
    ``empty_public_content`` as though the model had said nothing.

    langchain-core also knows which blocks are reasoning, so a thought part is
    not mistaken for the plan.
    """
    for message in reversed(state.get("messages") or []):
        if getattr(message, "type", None) != "ai":
            continue
        if getattr(message, "tool_calls", None):
            continue
        text = getattr(message, "text", "") or ""
        if text.strip():
            return text
    return ""


async def _maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


def _as_todo_outcome(value: Any) -> TodoActionOutcome:
    if isinstance(value, TodoActionOutcome):
        return value
    if value is None:
        return TodoActionOutcome()
    if isinstance(value, Mapping):
        return TodoActionOutcome(**value)
    raise TypeError(f"todo applier returned an unsupported outcome: {type(value).__name__}")
