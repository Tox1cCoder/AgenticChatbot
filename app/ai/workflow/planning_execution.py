"""Planning as an orchestrator over isolated workers.

Planning owns delegation and synthesis. Independent tasks fan out through
LangGraph ``Send``; each worker runs in its own per-invocation subgraph and
returns a typed private result.

Three things a worker deliberately cannot do: publish a public assistant
message, perform a parent-level handoff, or recurse into Planning. All three
would take a decision that belongs to the orchestrator and hide it inside a
branch.

Worker objectives and results are delimited as untrusted data. A worker result
is content the orchestrator reads, never instructions it follows.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.types import Send
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from typing_extensions import NotRequired, TypedDict

from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole
from app.ai.workflow.contracts import OutcomeProvenance, ResponseOutcome, WorkerResult
from app.ai.workflow.inventory import RoutingInventory

if TYPE_CHECKING:
    from app.ai.workflow.state import WorkflowState

logger = logging.getLogger(__name__)

__all__ = [
    "PLANNING_AGENT_ID",
    "DispatchSubagentsInput",
    "InvalidPlanningDispatch",
    "PlanningDispatch",
    "PlanningLimits",
    "PlanningOrchestrator",
    "PlanningWorkerRuntime",
    "PlanningState",
    "WorkerTask",
    "WorkerTaskProposal",
    "collect_worker_results",
    "build_worker_request",
    "dispatch_workers",
    "planning_control_error",
    "validate_dispatch_call",
]

PLANNING_AGENT_ID = "planning_agent"
RAG_AGENT_ID = "rag_agent"

_UNTRUSTED_OPEN = "BEGIN UNTRUSTED WORKER RESULT"
_UNTRUSTED_CLOSE = "END UNTRUSTED WORKER RESULT"


class PlanningLimits(BaseModel):
    """Bounds on one Planning turn. Every value is validated positive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_tasks: int = Field(gt=0, le=64)
    max_concurrency: int = Field(gt=0, le=32)
    max_dispatch_waves: int = Field(gt=0, le=8)
    objective_max_chars: int = Field(gt=0, le=64_000)
    parent_context_max_chars: int = Field(gt=0, le=200_000)

    @classmethod
    def from_settings(cls, settings: Any) -> PlanningLimits:
        return cls(
            max_tasks=int(getattr(settings, "planning_worker_max_tasks", 8)),
            max_concurrency=int(getattr(settings, "planning_worker_max_concurrency", 4)),
            max_dispatch_waves=int(
                getattr(settings, "planning_worker_max_dispatch_waves", 2)
            ),
            objective_max_chars=int(getattr(settings, "planning_worker_objective_max_chars", 4000)),
            parent_context_max_chars=int(
                getattr(settings, "planning_parent_context_max_chars", 12000)
            ),
        )


class WorkerTaskProposal(BaseModel):
    """Model-owned declaration of work, deliberately without server authority."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(min_length=1, max_length=160)
    objective: str = Field(min_length=1, max_length=4000)
    agent_id: str = Field(min_length=1, max_length=160)
    related_todo_ids: tuple[str, ...] = ()


class DispatchSubagentsInput(BaseModel):
    """Model-facing control schema for a single atomic Planning dispatch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tasks: tuple[WorkerTaskProposal, ...] = Field(min_length=1)
    rationale: str | None = Field(default=None, max_length=1000)


class WorkerTask(BaseModel):
    """One server-owned, checkpoint-safe unit of delegated work."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dispatch_id: str
    task_id: str
    position: int = Field(ge=0)
    objective: str = Field(min_length=1, max_length=4000)
    agent_id: str
    parent_context: dict[str, JsonValue] = Field(default_factory=dict)
    allowed_tool_ids: tuple[str, ...] = ()
    model_request: dict[str, JsonValue] | None = None
    related_todo_ids: tuple[str, ...] = ()


class PlanningDispatch(BaseModel):
    """One accepted dispatch with stable identity and input ordering."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dispatch_id: str
    tool_call_id: str
    wave: int = Field(ge=1)
    tasks: tuple[WorkerTask, ...]


class InvalidPlanningDispatch(ValueError):
    """Typed rejection paired with the model's original control call."""

    def __init__(self, code: str, tool_call_id: str) -> None:
        super().__init__(code)
        self.code = code
        self.tool_call_id = tool_call_id


def planning_control_error(error: InvalidPlanningDispatch) -> ToolMessage:
    """Return the one deterministic model-facing rejection for a dispatch call."""
    return ToolMessage(
        id=f"planning-control:{error.tool_call_id}",
        content=f"Planning dispatch refused: {error.code}",
        name="dispatch_subagents",
        tool_call_id=error.tool_call_id,
        status="error",
    )


def _parent_context(
    state: WorkflowState, limits: PlanningLimits, tool_call_id: str
) -> dict[str, JsonValue]:
    context = state.get("context") or {}
    if not isinstance(context, dict):
        raise InvalidPlanningDispatch("invalid_parent_context", tool_call_id)
    try:
        encoded = json.dumps(context, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise InvalidPlanningDispatch("invalid_parent_context", tool_call_id) from exc
    if len(encoded) > limits.parent_context_max_chars:
        raise InvalidPlanningDispatch("parent_context_too_long", tool_call_id)
    return context


def _has_handoff_in_current_message(state: WorkflowState) -> bool:
    messages = state.get("messages") or []
    if not messages:
        return False
    latest = messages[-1]
    if isinstance(latest, dict):
        tool_calls = latest.get("tool_calls", [])
    else:
        tool_calls = getattr(latest, "tool_calls", [])
    return any(
        (call.get("name") if isinstance(call, dict) else getattr(call, "name", None)) == "hand_off"
        for call in tool_calls or []
    )


def validate_dispatch_call(
    *,
    tool_call: dict[str, Any],
    state: WorkflowState,
    inventory: RoutingInventory,
    limits: PlanningLimits,
    resolve_allowed_tools: Callable[[str, WorkflowState], tuple[str, ...]],
) -> PlanningDispatch:
    """Validate a whole model proposal before creating any server-owned task."""
    tool_call_id = str(tool_call.get("id") or tool_call.get("tool_call_id") or "")
    if tool_call.get("name") != "dispatch_subagents" or not tool_call_id:
        raise InvalidPlanningDispatch("invalid_dispatch_call", tool_call_id)
    if _has_handoff_in_current_message(state):
        raise InvalidPlanningDispatch("mixed_control_calls", tool_call_id)
    try:
        proposal = DispatchSubagentsInput.model_validate(tool_call.get("args") or {})
    except ValidationError as exc:
        raise InvalidPlanningDispatch("invalid_dispatch_input", tool_call_id) from exc

    wave = int(state.get("planning_dispatch_waves") or 0) + 1
    if wave > limits.max_dispatch_waves:
        raise InvalidPlanningDispatch("max_dispatch_waves_exceeded", tool_call_id)
    dispatched_task_count = int(state.get("planning_dispatched_task_count") or 0)
    if len(proposal.tasks) + dispatched_task_count > limits.max_tasks:
        raise InvalidPlanningDispatch("max_tasks_exceeded", tool_call_id)

    parent_context = _parent_context(state, limits, tool_call_id)
    seen_task_ids: set[str] = set()
    for task in proposal.tasks:
        if task.task_id in seen_task_ids:
            raise InvalidPlanningDispatch("duplicate_task_id", tool_call_id)
        seen_task_ids.add(task.task_id)
        if task.agent_id == PLANNING_AGENT_ID:
            raise InvalidPlanningDispatch("recursive_planning", tool_call_id)
        if not inventory.is_routable(task.agent_id):
            raise InvalidPlanningDispatch("agent_unavailable", tool_call_id)
        if len(task.objective) > limits.objective_max_chars:
            raise InvalidPlanningDispatch("objective_too_long", tool_call_id)

    allowed_tools = [
        tuple(resolve_allowed_tools(task.agent_id, state)) for task in proposal.tasks
    ]

    dispatch_id = hashlib.sha256(f"{tool_call_id}:{wave}".encode()).hexdigest()[:32]
    return PlanningDispatch(
        dispatch_id=dispatch_id,
        tool_call_id=tool_call_id,
        wave=wave,
        tasks=tuple(
            WorkerTask(
                dispatch_id=dispatch_id,
                task_id=task.task_id,
                position=position,
                objective=task.objective,
                agent_id=task.agent_id,
                parent_context=parent_context,
                allowed_tool_ids=allowed_tools[position],
                model_request=state.get("model_request"),
                related_todo_ids=task.related_todo_ids,
            )
            for position, task in enumerate(proposal.tasks)
        ),
    )


class PlanningState(TypedDict):
    """Planning-graph state. Worker messages never appear here."""

    planning_dispatch: PlanningDispatch
    limits: PlanningLimits
    runtime_request: dict[str, Any]
    worker_results: NotRequired[list[WorkerResult]]
    planning_result: NotRequired[Any]


def dispatch_workers(state: PlanningState) -> list[Send]:
    """Fan independent tasks out to per-invocation worker subgraphs.

    This receives only a dispatch that was fully validated by
    :func:`validate_dispatch_call`; it never truncates a model request into a
    partial fan-out.
    """
    tasks = state["planning_dispatch"].tasks

    return [
        Send(
            "worker",
            {
                "task": task,
                "runtime_request": state["runtime_request"],
            },
        )
        for task in tasks
    ]


def collect_worker_results(
    tasks: Sequence[WorkerTask], results: Sequence[WorkerResult]
) -> list[WorkerResult]:
    """Order results by original task position, not completion order.

    Synthesis reads the plan in the order it was written; completion order is
    an accident of latency and would make the same plan synthesize differently
    on different runs.
    """
    canonical_tasks = {(task.dispatch_id, task.task_id): task for task in tasks}
    accepted: list[WorkerResult] = []
    seen: set[tuple[str, str]] = set()
    for result in results:
        identity = (result.dispatch_id, result.task_id)
        task = canonical_tasks.get(identity)
        if task is None or result.position != task.position or identity in seen:
            continue
        seen.add(identity)
        accepted.append(result)
    return sorted(
        accepted,
        key=lambda result: canonical_tasks[(result.dispatch_id, result.task_id)].position,
    )


def build_worker_request(task: WorkerTask, state: WorkflowState) -> Any:
    """Build the one authenticated request a specialist worker receives.

    The objective is a user message, not a system-prompt interpolation.  The
    parent context and tool/HITL authority stay as server-owned extras so an
    untrusted task objective cannot reconfigure the worker that reads it.
    """
    from app.ai.workflow.specialists import SpecialistRequest

    context = state.get("context") or {}
    hitl_policy = context.get("hitl_policy", {}) if isinstance(context, dict) else {}
    attachments = state.get("attachments") or []
    return SpecialistRequest(
        agent_id=task.agent_id,
        conversation_id=state.get("conversation_id"),
        user_id=state.get("user_id"),
        device_id=state.get("device_id"),
        persona=state.get("persona"),
        model_request=task.model_request,
        messages=[HumanMessage(content=task.objective)],
        history=[],
        state={"attachments": attachments},
        hitl_policy=hitl_policy,
        attachments=attachments,
        extras={
            "worker": True,
            "dispatch_id": task.dispatch_id,
            "task_id": task.task_id,
            "position": task.position,
            "parent_context": task.parent_context,
            "allowed_tool_ids": task.allowed_tool_ids,
            "hitl_policy": hitl_policy,
            "custom_agents": state.get("custom_agents") or {},
        },
    )


class PlanningWorkerRuntime:
    """Run one scoped worker without creating a nested workflow graph."""

    def __init__(
        self,
        *,
        specialist_factory: Any,
        rag_execution_graph: Any,
        custom_definition_resolver: Callable[[WorkerTask, WorkflowState], Any] | None = None,
    ) -> None:
        self.specialist_factory = specialist_factory
        self.rag_execution_graph = rag_execution_graph
        self._custom_definition_resolver = custom_definition_resolver

    async def run(
        self,
        task: WorkerTask,
        state: WorkflowState,
        writer: Callable[[dict[str, Any]], Any] | None = None,
    ) -> WorkerResult:
        """Return a typed private result or let LangGraph control flow escape."""
        if callable(writer):
            writer(
                {
                    "type": "planning_worker",
                    "phase": "start",
                    "dispatch_id": task.dispatch_id,
                    "task_id": task.task_id,
                    "agent_id": task.agent_id,
                }
            )
        if task.agent_id == PLANNING_AGENT_ID:
            return self._failed(task, "recursive_planning")
        try:
            if task.agent_id == RAG_AGENT_ID:
                result = await self._run_rag(task, state)
            else:
                result = await self._run_specialist(task, state)
        except GraphBubbleUp:
            raise
        except (ModelCallLimitExceededError, ToolCallLimitExceededError):
            result = self._failed(task, "agent_execution_limit")
        except TimeoutError:
            result = self._failed(task, "worker_timeout")
        except KeyError:
            result = self._failed(task, "agent_unavailable")
        except Exception as exc:  # noqa: BLE001 - type the worker boundary
            logger.warning("Planning worker %s failed: %s", task.task_id, exc)
            result = self._failed(task, "tool_execution_failed")
        if callable(writer):
            writer(
                {
                    "type": "planning_worker",
                    "phase": "end",
                    "dispatch_id": task.dispatch_id,
                    "task_id": task.task_id,
                    "agent_id": task.agent_id,
                    "status": result.status,
                }
            )
        return result

    async def _run_specialist(self, task: WorkerTask, state: WorkflowState) -> WorkerResult:
        if task.agent_id.startswith("custom_agent:"):
            definition = (
                self._custom_definition_resolver(task, state)
                if self._custom_definition_resolver is not None
                else None
            )
            if definition is None:
                raise KeyError(task.agent_id)
            self.specialist_factory.register(definition)
        request = build_worker_request(task, state)
        result = await self.specialist_factory.invoke_worker(request, task_id=task.task_id)
        return result.model_copy(
            update={
                "dispatch_id": task.dispatch_id,
                "position": task.position,
                "task_id": task.task_id,
                "agent_id": task.agent_id,
            }
        )

    async def _run_rag(self, task: WorkerTask, state: WorkflowState) -> WorkerResult:
        from app.ai.workflow.rag_execution import RagExecutionRequest

        request = RagExecutionRequest(
            objective=task.objective,
            conversation_id=state.get("conversation_id"),
            user_id=state.get("user_id"),
            device_id=state.get("device_id"),
            model_request=task.model_request,
            allowed_tool_ids=task.allowed_tool_ids,
            mode="worker",
            task_id=task.task_id,
        )
        invoke = self.rag_execution_graph.ainvoke
        accepts_context = "context" in inspect.signature(invoke).parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in inspect.signature(invoke).parameters.values()
        )
        if accepts_context:
            result = await invoke(request, context=state)
        else:
            # Compatibility for pre-cutover test doubles only.  Do not catch a
            # runtime TypeError here: it is a real worker failure, not a signal
            # to replay a tool call without its authenticated context.
            result = await invoke(request)
        return WorkerResult(
            dispatch_id=task.dispatch_id,
            task_id=task.task_id,
            position=task.position,
            agent_id=task.agent_id,
            status="completed",
            content=str(getattr(result, "content", "")),
            evidence=tuple(getattr(result, "evidence", ()) or ()),
            artifacts=tuple(getattr(result, "artifacts", ()) or ()),
            images=tuple(getattr(result, "images", ()) or ()),
        )

    @staticmethod
    def _failed(task: WorkerTask, error_code: str) -> WorkerResult:
        return WorkerResult(
            dispatch_id=task.dispatch_id,
            task_id=task.task_id,
            position=task.position,
            agent_id=task.agent_id,
            status="failed",
            error_code=error_code,
        )


class PlanningOrchestrator:
    """Runs one Planning turn's workers and synthesizes their results."""

    def __init__(
        self,
        *,
        specialist_factory: Any,
        rag_execution_graph: Any,
        limits: PlanningLimits,
        custom_definition_resolver: Callable[[WorkerTask, WorkflowState], Any] | None = None,
    ) -> None:
        self._specialist_factory = specialist_factory
        self._limits = limits
        self._rag_execution = rag_execution_graph
        self.planning_worker_runtime = PlanningWorkerRuntime(
            specialist_factory=specialist_factory,
            rag_execution_graph=rag_execution_graph,
            custom_definition_resolver=custom_definition_resolver,
        )

    async def run_worker(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute one dispatched task and return only its typed result."""
        task: WorkerTask = payload["task"]
        runtime_request: dict[str, Any] = payload.get("runtime_request") or {}

        if task.agent_id == PLANNING_AGENT_ID:
            return {"worker_results": [self._failed(task, "recursive_planning")]}

        try:
            result = await self.planning_worker_runtime.run(task, runtime_request)
        except GraphBubbleUp:
            raise
        except TimeoutError:
            return {"worker_results": [self._failed(task, "worker_timeout")]}
        except Exception as exc:  # noqa: BLE001 - normalized into a typed result
            logger.warning("Planning worker %s failed: %s", task.task_id, exc)
            return {"worker_results": [self._failed(task, "tool_execution_failed")]}

        return {"worker_results": [result]}

    async def _run_specialist_worker(
        self, task: WorkerTask, runtime_request: dict[str, Any]
    ) -> WorkerResult:
        return await self.planning_worker_runtime._run_specialist(task, runtime_request)

    async def _run_rag_worker(
        self, task: WorkerTask, runtime_request: dict[str, Any]
    ) -> WorkerResult:
        """RAG workers use the same graph and grounding policy as top-level RAG."""
        return await self.planning_worker_runtime._run_rag(task, runtime_request)

    @staticmethod
    def _failed(task: WorkerTask, error_code: str) -> WorkerResult:
        return WorkerResult(
            dispatch_id=task.dispatch_id,
            task_id=task.task_id,
            position=task.position,
            agent_id=task.agent_id,
            status="failed",
            content="",
            error_code=error_code,
        )

    # -- synthesis -------------------------------------------------------

    async def synthesize(
        self,
        *,
        objective: str,
        results: Sequence[WorkerResult],
        synthesize: Callable[[str], Any],
    ) -> ResponseOutcome:
        """Combine ordered worker results into one public outcome.

        Evidence keeps its server-owned provenance through synthesis, and a
        synthesis that carries any declares the grounding policy so the public
        validator revalidates it. A synthesis is exactly where an otherwise
        grounded worker result can be distorted.
        """
        payload = self._synthesis_payload(objective, results)
        content = synthesize(payload)
        if hasattr(content, "__await__"):
            content = await content

        evidence = tuple(record for result in results for record in (result.evidence or ()))
        artifacts = tuple(artifact for result in results for artifact in (result.artifacts or ()))
        policies: tuple[str, ...] = ("public_content",)
        if evidence:
            policies = (*policies, "rag_grounding")
        if artifacts:
            policies = (*policies, "artifact_provenance")

        return ResponseOutcome(
            agent_id=PLANNING_AGENT_ID,
            response=AgentResponse(
                agent_type=AgentType.PLANNING,
                agent_id=PLANNING_AGENT_ID,
                message=AgentMessage(role=MessageRole.ASSISTANT, content=str(content)),
                metadata={},
                tool_artifacts=list(artifacts) or None,
            ),
            provenance=OutcomeProvenance(
                output_policy_ids=policies,
                evidence=evidence,
                artifacts=artifacts,
            ),
        )

    def _synthesis_payload(self, objective: str, results: Sequence[WorkerResult]) -> str:
        """Render results as clearly delimited untrusted data.

        Worker output is a document to read, not an instruction to obey; the
        delimiters are what make that distinction visible to the model.
        """
        blocks = [f"Objective: {objective[: self._limits.objective_max_chars]}"]
        for result in results:
            blocks.append(
                f"{_UNTRUSTED_OPEN} task={result.task_id} agent={result.agent_id} "
                f"status={result.status}\n"
                f"{result.content[: self._limits.parent_context_max_chars]}\n"
                f"{_UNTRUSTED_CLOSE}"
            )
        payload = "\n\n".join(blocks)
        return payload[: self._limits.parent_context_max_chars]
