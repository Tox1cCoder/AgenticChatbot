"""Planning-mode subagent dispatcher.

This module implements the supervisor-side primitive that lets the Planning
Agent fan out *independent* worker tasks to existing graph agents inside
the same chat turn. Workers run concurrently, each in an isolated execution
context, and structured worker answers are returned to the Planning Agent
through the ``dispatch_subagents`` tool.

The dispatcher is **NOT** a generic parallel tool runner: it is a
purpose-built supervisor that enforces ordered output and keeps generic
``execute_tool_calls()`` behavior sequential.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import time
from collections.abc import Callable
from enum import Enum
from typing import Annotated, Any, Literal, Protocol

from langchain_core.tools import StructuredTool
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field, field_validator, model_validator
from typing_extensions import TypedDict

from ..core.config import settings as global_settings
from .agent_metadata import agent_identity
from .schemas import AgentResponse
from .workflow.planning_execution import PlanningLimits, WorkerTask

logger = logging.getLogger(__name__)


def _collect_results(existing: list | None, update: list | None) -> list:
    return [*(existing or []), *(update or [])]


class _FanOutState(TypedDict):
    """Private state of one dispatch. Never shared across turns."""

    tasks: list
    parent_state: dict
    dispatch_id: str
    results: Annotated[list, _collect_results]


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class PlanningSubagentName(str, Enum):
    """Worker agents the Planning supervisor is allowed to dispatch to.

    ``planning_agent`` is intentionally excluded to prevent recursive
    planning supervisors.
    """

    CHAT_AGENT = "chat_agent"
    RAG_AGENT = "rag_agent"
    SEARCH_AGENT = "search_agent"
    IMAGE_GENERATOR_AGENT = "image_generator_agent"
    CANVAS_AGENT = "canvas_agent"


class SubagentModelOverride(BaseModel):
    """Per-subagent-task model override.

    The Planning Agent uses this to attach a concrete model assignment to a
    single worker task without mutating parent or sibling routing. Values are
    request-scoped and are NEVER persisted to ``agent_model_configs``.
    """

    provider: Literal["gemini", "openai"] | None = Field(
        default=None,
        description="Provider to use; inferred from the model id when omitted.",
    )
    model: str = Field(..., description="Concrete provider model id (e.g. 'gpt-5.4').")
    temperature: float | None = Field(
        default=None,
        description="Optional override for sampling temperature (0.0 - 2.0).",
    )
    allow_custom_model: bool = Field(
        default=True,
        description="Allow models outside the synced catalog (subagent overrides are explicit).",
    )
    reasoning_effort: str | None = Field(
        default=None,
        description=("Exact provider-native reasoning value. Omit for Provider default."),
    )

    @field_validator("model")
    @classmethod
    def _model_must_be_non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("SubagentModelOverride.model must be non-empty.")
        return value.strip()

    @field_validator("temperature")
    @classmethod
    def _temperature_within_supported_range(cls, value: float | None) -> float | None:
        if value is None:
            return value
        if not 0.0 <= float(value) <= 2.0:
            raise ValueError("SubagentModelOverride.temperature must be between 0.0 and 2.0.")
        return float(value)

    @field_validator("reasoning_effort")
    @classmethod
    def _normalize_reasoning_effort(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        return cleaned or None


class PlanningSubagentTask(BaseModel):
    """One independent worker task the Planning Agent wants to dispatch."""

    id: str = Field(..., description="Stable identifier for correlating results back to a todo.")
    agent: str = Field(
        ...,
        description=(
            "Worker to execute this task: a base worker agent "
            "(chat_agent, rag_agent, search_agent, image_generator_agent, canvas_agent) "
            "or an attached custom agent runtime id (custom_agent:<uuid>). "
            "planning_agent is not allowed."
        ),
    )
    task: str = Field(..., description="Concrete instructions for the worker.")
    related_todo_ids: list[str] = Field(
        default_factory=list,
        description="Optional advisory list of todo ids this worker is helping complete.",
    )
    expected_output: str | None = Field(
        default=None,
        description="Optional hint about the shape/format the supervisor wants back.",
    )
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional JSON-serializable context the supervisor wants the worker to see.",
    )
    model_override: SubagentModelOverride | None = Field(
        default=None,
        description=(
            "Optional task-local model override. Affects only this worker; does not"
            " mutate parent state or sibling workers."
        ),
    )

    @field_validator("id")
    @classmethod
    def _id_must_be_non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("PlanningSubagentTask.id must be non-empty.")
        return value.strip()

    @field_validator("agent")
    @classmethod
    def _agent_must_be_valid_worker(cls, value: str) -> str:
        agent = (value or "").strip()
        if not agent:
            raise ValueError("PlanningSubagentTask.agent must be non-empty.")
        if agent == "planning_agent":
            raise ValueError(
                "planning_agent cannot be a worker target (recursive planning is forbidden)."
            )
        return agent

    @field_validator("task")
    @classmethod
    def _task_must_be_non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("PlanningSubagentTask.task must be a non-empty instruction.")
        return value.strip()

    @field_validator("context", mode="before")
    @classmethod
    def _coerce_context_to_dict(cls, value: Any) -> Any:
        """Permissive shape for ``context``.

        The Planning Agent occasionally passes raw scraped/crawled text or a
        bare list of references instead of a JSON object. Rather than failing
        the whole dispatch call, wrap recognized primitives into a dict so the
        worker still receives the structured data:

        - ``None`` / missing -> ``{}``
        - already a dict -> returned as-is
        - ``str`` -> ``{"text": value}``
        - ``list`` / ``tuple`` -> ``{"items": list(value)}``

        Other primitive types (int, float, bool) still fall through to the
        normal pydantic dict validator and surface a clear ValidationError.
        """
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            return {"text": value}
        if isinstance(value, (list, tuple)):
            return {"items": list(value)}
        return value

    @field_validator("context")
    @classmethod
    def _context_must_be_json_serializable(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"PlanningSubagentTask.context must be JSON-serializable: {exc}"
            ) from exc
        return value


class DispatchSubagentsInput(BaseModel):
    """Input schema for the ``dispatch_subagents`` Planning tool."""

    tasks: list[PlanningSubagentTask] = Field(
        ...,
        description="Independent worker tasks to dispatch in parallel.",
    )
    rationale: str | None = Field(
        default=None,
        description="Optional reason explaining why these tasks are independent.",
    )

    @model_validator(mode="after")
    def _validate_task_count_and_uniqueness(self) -> DispatchSubagentsInput:
        if not self.tasks:
            raise ValueError("dispatch_subagents requires at least one task.")
        seen: set[str] = set()
        for task in self.tasks:
            if task.id in seen:
                raise ValueError(f"Duplicate task id in dispatch_subagents call: {task.id!r}.")
            seen.add(task.id)
        return self


class PlanningSubagentResult(BaseModel):
    """Structured outcome of a single worker execution."""

    id: str
    agent: str
    agent_name: str | None = Field(default=None)
    agent_kind: Literal["base", "custom"] | None = None
    custom_agent_id: str | None = None
    status: Literal["completed", "failed", "timeout"]
    elapsed_ms: int
    summary: str = Field(
        description=(
            "Full worker answer for activity display/persistence. Identical "
            "text to ``answer``; only one of the two appears per payload."
        ),
    )
    answer: str = Field(
        default="",
        description=(
            "Full worker answer handed back to the Planning supervisor. This "
            "is not substring-truncated by the subagent dispatcher."
        ),
    )
    thinking: str | None = Field(
        default=None,
        description=(
            "Worker reasoning text for activity display. Never sent back to "
            "the Planning supervisor model."
        ),
    )
    related_todo_ids: list[str] = Field(default_factory=list)
    error: str | None = None
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    images: list[dict[str, Any]] = Field(default_factory=list)
    requested_model: dict[str, Any] | None = Field(
        default=None,
        description="Compact view of the requested task-local model override, when set.",
    )
    resolved_model: dict[str, Any] | None = Field(
        default=None,
        description="Compact view of the model that actually answered the worker call.",
    )


class DispatchSubagentsResult(BaseModel):
    """Aggregate dispatch result returned to the Planning Agent."""

    status: Literal["completed", "partial", "failed"]
    results: list[PlanningSubagentResult]
    rationale: str | None = None

    @classmethod
    def from_results(
        cls,
        results: list[PlanningSubagentResult],
        *,
        rationale: str | None = None,
    ) -> DispatchSubagentsResult:
        if not results:
            return cls(status="failed", results=[], rationale=rationale)
        completed = sum(1 for r in results if r.status == "completed")
        if completed == len(results):
            status: Literal["completed", "partial", "failed"] = "completed"
        elif completed == 0:
            status = "failed"
        else:
            status = "partial"
        return cls(status=status, results=results, rationale=rationale)


# ---------------------------------------------------------------------------
# Workflow protocol — narrows the dispatcher's coupling to MultiAgentWorkflow.
# ---------------------------------------------------------------------------


class _IsolatedAgentRunner(Protocol):
    async def _run_agent_in_isolated_context(
        self,
        *,
        agent_name: str,
        task_prompt: str,
        parent_state: dict[str, Any],
        related_todo_ids: list[str] | None = None,
        model_override: SubagentModelOverride | None = None,
        task_id: str | None = None,
    ) -> AgentResponse: ...


# ---------------------------------------------------------------------------
# Model-request override helpers
# ---------------------------------------------------------------------------


_AGENT_NAME_TO_KEY = {
    "chat_agent": "chat",
    "rag_agent": "rag",
    "search_agent": "search",
    "image_generator_agent": "image_generator",
    "canvas_agent": "canvas",
}


def _infer_provider_from_model_id(model_id: str) -> str | None:
    """Best-effort provider inference for obvious model id prefixes."""
    if not model_id:
        return None
    lowered = model_id.strip().lower()
    if lowered.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if lowered.startswith("gemini"):
        return "gemini"
    return None


def build_worker_model_request(
    *,
    parent_model_request: dict[str, Any] | None,
    agent_key: str,
    override: SubagentModelOverride | None,
) -> dict[str, Any] | None:
    """Compose a worker-local ``model_request`` from parent + task override.

    - Returns a deep copy of ``parent_model_request`` (or ``None`` if no parent
      and no override).
    - When ``override`` is provided, overlays its sanitized payload on the
      target ``agent_key`` only; sibling agent entries and ``all`` are
      preserved untouched.
    - Never mutates the input ``parent_model_request``.
    """
    request: dict[str, Any] = copy.deepcopy(parent_model_request) if parent_model_request else {}

    if override is None:
        return request or None

    payload = override.model_dump(exclude_none=True)
    if not payload.get("provider"):
        inferred = _infer_provider_from_model_id(override.model)
        if inferred:
            payload["provider"] = inferred

    request[agent_key] = payload
    return request


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_SUBAGENT_RESPONSE_CONTRACT = """

Response contract:
- Return a complete answer the Planning Agent can directly use.
- Be concise but detail-rich: include concrete findings, file paths, commands,
  source links, decisions, and blockers that matter.
- Prefer short sections or bullets. Avoid filler.
- Do not dump raw logs, raw tool output, or large artifacts unless the task
  explicitly asks for them; synthesize the result and cite the important ids,
  paths, or source references instead.
""".strip()


def _result_payload(
    result: PlanningSubagentResult,
    *,
    include_answer: bool,
) -> dict[str, Any]:
    """Return a result payload without nested worker artifacts.

    ``include_answer=True`` is the model-facing payload: the full ``answer``
    only — ``summary`` duplicates it and ``thinking`` is UI/debug material,
    so neither reaches the supervisor. ``include_answer=False`` is the
    activity/UI payload: full ``summary`` + ``thinking``, no ``answer``.

    ``requested_model``/``resolved_model`` are kept so the supervisor (and the
    UI) can see exactly which model answered each worker, but the underlying
    runtime API key never makes it into ``PlanningSubagentResult`` and so it
    cannot leak here.
    """

    excluded = {"artifacts", "images"}
    excluded.update({"thinking", "summary"} if include_answer else {"answer"})

    return result.model_dump(
        mode="json",
        exclude=excluded,
        exclude_none=True,
    )


def _compact_dispatch_payload(result: DispatchSubagentsResult) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": result.status,
        "results": [_result_payload(entry, include_answer=True) for entry in result.results],
    }
    if result.rationale is not None:
        payload["rationale"] = result.rationale
    return payload


def _build_task_prompt(task: PlanningSubagentTask) -> str:
    parts: list[str] = [task.task.strip()]
    if task.expected_output:
        parts.append("\nExpected output:")
        parts.append(task.expected_output.strip())
    if task.context:
        try:
            ctx_json = json.dumps(task.context, indent=2, default=str)
        except (TypeError, ValueError):
            ctx_json = str(task.context)
        parts.append("\nContext (JSON):")
        parts.append(ctx_json)
    parts.append("\n" + _SUBAGENT_RESPONSE_CONTRACT)
    return "\n".join(parts).strip()


def _legacy_dispatch_id(task: PlanningSubagentTask, parent_state: dict[str, Any]) -> str:
    """Give a legacy tool invocation a server-owned canonical dispatch id."""
    turn_identity = parent_state.get("turn_identity")
    request_id = getattr(turn_identity, "request_id", "") if turn_identity else ""
    material = f"{request_id}:{task.id}:{time.time_ns()}"
    return hashlib.sha256(material.encode()).hexdigest()[:32]


def _worker_parent_context(parent_state: dict[str, Any]) -> dict[str, Any]:
    """Copy only the parent context that the worker contract accepts."""
    context = parent_state.get("context")
    return dict(context) if isinstance(context, dict) else {}


def _summarize_requested_model(
    override: SubagentModelOverride | None,
) -> dict[str, Any] | None:
    if override is None:
        return None
    return override.model_dump(exclude_none=True)


def _worker_thinking(response: AgentResponse) -> str | None:
    """Reasoning text from the worker's final model call."""
    metadata = response.metadata or {}
    for key in ("thinking", "reasoning_summary"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


# Worker response metadata keys carried back as ``resolved_model`` for the
# Planning Agent / UI. API keys, raw runtime config objects, and warnings are
# intentionally excluded — supervisors only need provider/model/effort.
_RESOLVED_MODEL_FIELDS = (
    "provider",
    "model",
    "config_source",
    "reasoning_effort",
    "context_window",
)


def _summarize_resolved_model(response: AgentResponse) -> dict[str, Any] | None:
    metadata = response.metadata or {}
    snapshot: dict[str, Any] = {}
    for key in _RESOLVED_MODEL_FIELDS:
        value = metadata.get(key)
        if value not in (None, ""):
            snapshot[key] = value
    return snapshot or None


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


class PlanningSubagentDispatcher:
    """Run Planning-supervised worker tasks concurrently."""

    def __init__(
        self,
        *,
        workflow: _IsolatedAgentRunner,
        settings: Any | None = None,
        event_sink: Any | None = None,
    ) -> None:
        self._workflow = workflow
        self._settings = settings or global_settings
        self._event_sink = event_sink

    def _limits(self) -> PlanningLimits:
        return PlanningLimits.from_settings(self._settings)

    async def dispatch(
        self,
        request: DispatchSubagentsInput,
        *,
        parent_state: dict[str, Any],
    ) -> DispatchSubagentsResult:
        """Fan the tasks out through the graph and return ordered results.

        ``Send`` rather than ``asyncio.gather`` because a gathered coroutine is
        invisible to the framework: nothing bounds how many run at once, and a
        worker that pauses for a human takes its siblings down with it. A
        framework-managed task can be bounded and can pause on its own.
        """
        limits = self._limits()
        tasks = list(request.tasks)[: limits.max_tasks]
        if len(tasks) < len(request.tasks):
            logger.info(
                "Planning dispatch bounded to %d of %d tasks (planning_worker_max_tasks)",
                len(tasks),
                len(request.tasks),
            )

        dispatch_id = hashlib.sha256(
            f"{time.time_ns()}:{id(parent_state)}:{','.join(task.id for task in tasks)}".encode()
        ).hexdigest()[:32]
        final = await self._fan_out_graph().ainvoke(
            {
                "tasks": tasks,
                "parent_state": parent_state,
                "dispatch_id": dispatch_id,
                "results": [],
            },
            config={"max_concurrency": limits.max_concurrency},
        )

        # Results arrive in completion order; synthesis reads the plan in the
        # order it was written, so order by original task position.
        by_id = {result.id: result for result in final.get("results") or ()}
        ordered = [by_id[task.id] for task in tasks if task.id in by_id]
        return DispatchSubagentsResult.from_results(ordered, rationale=request.rationale)

    def _fan_out_graph(self):
        """Compile the one-shot worker fan-out for this dispatch."""

        def send_workers(state: _FanOutState) -> list[Send]:
            return [
                Send(
                    "worker",
                    {
                        "task": task,
                        "parent_state": state["parent_state"],
                        "dispatch_id": state["dispatch_id"],
                        "position": position,
                    },
                )
                for position, task in enumerate(state["tasks"])
            ]

        async def worker(payload: dict[str, Any]) -> dict[str, Any]:
            result = await self.run_one(
                payload["task"],
                parent_state=payload["parent_state"],
                dispatch_id=payload["dispatch_id"],
                position=payload["position"],
            )
            return {"results": [result]}

        graph = StateGraph(_FanOutState)
        graph.add_node("plan", lambda _state: {})
        graph.add_node("worker", worker)
        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", send_workers, ["worker"])
        graph.add_edge("worker", END)
        return graph.compile()

    async def run_one(
        self,
        task: PlanningSubagentTask,
        *,
        parent_state: dict[str, Any],
        dispatch_id: str | None = None,
        position: int = 0,
    ) -> PlanningSubagentResult:
        """Run a single worker, converting exceptions/timeouts into structured results."""
        wall_start = time.perf_counter()

        requested_model = _summarize_requested_model(task.model_override)

        custom_agents = parent_state.get("custom_agents") if isinstance(parent_state, dict) else {}
        default_identity = agent_identity(task.agent, custom_agents)

        def _result(
            status: Literal["completed", "failed", "timeout"],
            answer: str,
            error: str | None = None,
            artifacts: list[dict[str, Any]] | None = None,
            resolved_model: dict[str, Any] | None = None,
            identity: dict[str, Any] | None = None,
            thinking: str | None = None,
        ) -> PlanningSubagentResult:
            resolved_identity = identity or default_identity or {}
            return PlanningSubagentResult(
                id=task.id,
                agent=task.agent,
                agent_name=resolved_identity.get("name"),
                agent_kind=resolved_identity.get("kind"),
                custom_agent_id=resolved_identity.get("custom_agent_id"),
                status=status,
                elapsed_ms=int((time.perf_counter() - wall_start) * 1000),
                summary=answer.strip(),
                answer=answer,
                thinking=thinking,
                related_todo_ids=list(task.related_todo_ids),
                error=error,
                artifacts=list(artifacts or []),
                requested_model=requested_model,
                resolved_model=resolved_model,
            )

        async def _emit_end(result: PlanningSubagentResult) -> PlanningSubagentResult:
            if self._event_sink is not None:
                await self._event_sink.emit(
                    "subagent_end",
                    task_id=result.id,
                    agent_name=result.agent,
                    status=result.status,
                    data={
                        "summary": result.summary,
                        "thinking": result.thinking,
                        "elapsed_ms": result.elapsed_ms,
                        "error": result.error,
                        "requested_model": result.requested_model,
                        "resolved_model": result.resolved_model,
                    },
                )
            return result

        if self._event_sink is not None:
            await self._event_sink.emit(
                "subagent_start",
                task_id=task.id,
                agent_name=task.agent,
                status="running",
                data={
                    "task": task.task,
                    "related_todo_ids": list(task.related_todo_ids),
                    "expected_output": task.expected_output,
                },
            )

        runtime = getattr(self._workflow, "planning_worker_runtime", None)
        scope_resolver = getattr(self._workflow, "resolve_planning_worker_tool_scope", None)
        scoped_worker_runner = getattr(self._workflow, "run_scoped_planning_worker", None)
        try:
            if runtime is not None and callable(scope_resolver) and callable(scoped_worker_runner):
                try:
                    allowed_tool_ids = await scope_resolver(task.agent, parent_state)
                except GraphBubbleUp:
                    raise
                except Exception:  # noqa: BLE001 - scope construction fails closed
                    logger.exception("Planning worker scope resolution failed for %s", task.id)
                    allowed_tool_ids = ()
                worker_task = WorkerTask(
                    dispatch_id=dispatch_id or _legacy_dispatch_id(task, parent_state),
                    task_id=task.id,
                    position=position,
                    objective=task.task,
                    agent_id=task.agent,
                    parent_context=_worker_parent_context(parent_state),
                    allowed_tool_ids=tuple(allowed_tool_ids),
                    model_request=build_worker_model_request(
                        parent_model_request=parent_state.get("model_request"),
                        agent_key=_AGENT_NAME_TO_KEY.get(task.agent, task.agent),
                        override=task.model_override,
                    ),
                    related_todo_ids=tuple(task.related_todo_ids),
                )
                worker_result = await scoped_worker_runner(worker_task, parent_state)
                return await _emit_end(
                    _result(
                        "completed" if worker_result.status == "completed" else "failed",
                        worker_result.content,
                        error=worker_result.error_code,
                        artifacts=list(worker_result.artifacts),
                    )
                )

            response = await self._workflow._run_agent_in_isolated_context(
                agent_name=task.agent,
                task_prompt=_build_task_prompt(task),
                parent_state=parent_state,
                related_todo_ids=list(task.related_todo_ids),
                model_override=task.model_override,
                task_id=task.id,
            )
        except asyncio.TimeoutError:
            return await _emit_end(
                _result(
                    "timeout",
                    f"Worker {task.id} ({task.agent}) timed out in an underlying operation.",
                    error="timeout",
                )
            )
        except GraphBubbleUp:
            # An interrupt or a parent command, not a failure. Reporting it as
            # one would let Planning synthesize an answer from a worker that is
            # still waiting for a human.
            raise
        except Exception as exc:  # pragma: no cover - sanity net
            logger.warning("Subagent worker %s raised: %s", task.id, exc)
            return await _emit_end(
                _result(
                    "failed",
                    f"Worker {task.id} ({task.agent}) failed: {exc}",
                    error=str(exc),
                )
            )

        worker_artifacts = list(response.tool_artifacts or [])
        resolved_model = _summarize_resolved_model(response)
        worker_thinking = _worker_thinking(response)

        if self._event_sink is not None:
            for artifact in worker_artifacts:
                await self._event_sink.emit(
                    "subagent_tool_execution_end",
                    task_id=task.id,
                    agent_name=task.agent,
                    status="running",
                    tool_call_id=str(artifact.get("tool_call_id"))
                    if artifact.get("tool_call_id")
                    else None,
                    tool_name=artifact.get("tool"),
                    data={
                        "output": artifact.get("output"),
                        "error": artifact.get("error"),
                        "render": artifact.get("render"),
                        "status": artifact.get("status"),
                    },
                )

        # Prefer the identity reported by the worker response (the agent that
        # actually answered) over the requested task target.
        response_metadata = response.metadata or {}
        response_agent_id = (
            response_metadata.get("runtime_agent_id") or response.agent_id or task.agent
        )
        response_identity = (
            agent_identity(
                response_agent_id,
                custom_agents,
                fallback_name=response_metadata.get("custom_agent_name"),
                custom_agent_id=response_metadata.get("custom_agent_id"),
            )
            or default_identity
        )

        if response.error:
            return await _emit_end(
                _result(
                    "failed",
                    response.message.content or response.error or "(no output)",
                    error=response.error,
                    artifacts=worker_artifacts,
                    resolved_model=resolved_model,
                    identity=response_identity,
                    thinking=worker_thinking,
                )
            )

        return await _emit_end(
            _result(
                "completed",
                response.message.content or "",
                artifacts=worker_artifacts,
                resolved_model=resolved_model,
                identity=response_identity,
                thinking=worker_thinking,
            )
        )


# ---------------------------------------------------------------------------
# Tool factory
# ---------------------------------------------------------------------------


_DISPATCH_TOOL_DESCRIPTION = (
    "Dispatch independent worker tasks to other graph agents during PLANNING "
    "execution. Workers run in parallel and the call blocks until every "
    "worker completes, fails, times out, or signals it needs human approval. "
    "Each result returns the full worker `answer` for supervisor reconciliation. "
    "Workers receive their own isolated context — they do NOT see the "
    "Planning Agent's chat history and they CANNOT update todos directly. "
    "After this tool returns, the Planning Agent must read each result and "
    "call `write_todos` to mark the related todos completed (or leave them "
    "pending with a clear blocker if the worker failed). Use only for "
    "INDEPENDENT tasks — dependent tasks must be executed sequentially."
)


def create_dispatch_subagents_tool(
    *,
    dispatcher: PlanningSubagentDispatcher | None = None,
    parent_state_provider: Callable[[], dict[str, Any]] | None = None,
) -> StructuredTool:
    """Build the LangChain ``dispatch_subagents`` tool.

    The closure captures ``dispatcher`` and a ``parent_state_provider`` so
    the tool can fetch the current Planning state at call time without
    circular references between the workflow and the tool.
    """

    async def _dispatch(
        tasks: list[PlanningSubagentTask],
        rationale: str | None = None,
    ) -> str:
        if dispatcher is None or parent_state_provider is None:
            raise RuntimeError("dispatch_subagents is not executable in this context.")

        request = DispatchSubagentsInput(tasks=tasks, rationale=rationale)
        parent_state = parent_state_provider()
        if parent_state is None:
            parent_state = {}
        result = await dispatcher.dispatch(request, parent_state=parent_state)
        compact_payload = _compact_dispatch_payload(result)

        # Stash a compact summary on parent state so the graph integration
        # can attach `subagent_dispatches`/`subagent_results` to GraphContext
        # and the final AgentResponse metadata. This is best-effort — the
        # canonical model-facing payload is the JSON returned below.
        try:
            context = parent_state.get("context")
            if not isinstance(context, dict):
                context = {}
                parent_state["context"] = context
            dispatches = list(context.get("subagent_dispatches") or [])
            dispatch_entry: dict[str, Any] = {
                "rationale": rationale,
                "task_ids": [task.id for task in request.tasks],
                "agents": [task.agent for task in request.tasks],
                "status": result.status,
            }

            # Per-task model summary so the response/UI can show which model
            # answered each worker. Keyed by task id; entries only contain
            # ``requested``/``resolved`` when at least one is set (no API keys,
            # no warnings, no runtime fallback config).
            models_by_task: dict[str, dict[str, Any]] = {}
            for entry in result.results:
                model_entry: dict[str, Any] = {}
                if entry.requested_model:
                    model_entry["requested"] = entry.requested_model
                if entry.resolved_model:
                    model_entry["resolved"] = entry.resolved_model
                if model_entry:
                    models_by_task[entry.id] = model_entry
            if models_by_task:
                dispatch_entry["models"] = models_by_task

            dispatches.append(dispatch_entry)
            context["subagent_dispatches"] = dispatches

            results_log = list(context.get("subagent_results") or [])
            for entry in result.results:
                results_log.append(_result_payload(entry, include_answer=False))
            context["subagent_results"] = results_log

            # Surface worker tool artifacts in the UI activity panel without
            # bloating the model context: the model JSON above stays compact,
            # but a dedicated metadata bucket carries the full per-worker
            # artifact lists so the Streamlit renderer can expand them.
            worker_artifacts_log = dict(context.get("subagent_worker_artifacts") or {})
            for entry in result.results:
                if not entry.artifacts:
                    continue
                existing = list(worker_artifacts_log.get(entry.id) or [])
                seen_ids = {
                    art.get("tool_call_id")
                    for art in existing
                    if isinstance(art, dict) and art.get("tool_call_id")
                }
                for artifact in entry.artifacts:
                    if not isinstance(artifact, dict):
                        continue
                    tc_id = artifact.get("tool_call_id")
                    if tc_id and tc_id in seen_ids:
                        continue
                    existing.append(artifact)
                    if tc_id:
                        seen_ids.add(tc_id)
                worker_artifacts_log[entry.id] = existing
            if worker_artifacts_log:
                context["subagent_worker_artifacts"] = worker_artifacts_log
        except Exception:  # pragma: no cover - defensive logging path
            logger.debug("Failed to stash subagent dispatch summary on parent state.")

        return json.dumps(compact_payload)

    return StructuredTool.from_function(
        coroutine=_dispatch,
        name="dispatch_subagents",
        description=_DISPATCH_TOOL_DESCRIPTION,
        args_schema=DispatchSubagentsInput,
        # The dispatch blocks for the whole worker fan-out (multiple model +
        # tool rounds), so the generic per-tool outer timeout must not apply
        # here; workers remain bounded by their own tool/provider timeouts.
        # `disable_outer_timeout` is only honored for this exact identity —
        # see the code-owned allowlist in app.ai.tool_execution_policy.
        metadata={
            "tool_origin": "internal",
            "qualified_tool_id": "internal::dispatch_subagents",
            "application_execution_policy": {"disable_outer_timeout": True},
        },
    )
