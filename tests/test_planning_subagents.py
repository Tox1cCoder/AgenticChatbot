"""Tests for the Planning-mode subagent dispatcher and schemas.

These tests cover:
- Pydantic schema validation (allowed/disallowed agents, blank ids/tasks,
  duplicate ids, max-tasks bound).
- Dispatcher concurrency (workers actually overlap).
- Result ordering (results match input order even when timing varies).
- Failure / timeout / requires_approval propagation.
- Tool contract: ``dispatch_subagents`` returns a JSON string with the
  expected aggregate ``status`` and an ordered ``results`` list.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest
from pydantic import ValidationError

from app.ai.planning_subagents import (
    DispatchSubagentsInput,
    DispatchSubagentsResult,
    PlanningSubagentDispatcher,
    PlanningSubagentName,
    PlanningSubagentResult,
    PlanningSubagentTask,
    SubagentModelOverride,
    build_worker_model_request,
    create_dispatch_subagents_tool,
)
from app.ai.schemas import (
    AgentMessage,
    AgentResponse,
    AgentType,
    MessageRole,
)
from app.ai.tool_execution_policy import resolve_tool_execution_policy
from app.ai.workflow.contracts import WorkerResult
from app.core.config import settings

# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


def _valid_task(task_id: str = "w1", agent: str = "search_agent") -> dict[str, Any]:
    return {
        "id": task_id,
        "agent": agent,
        "task": "Investigate the API migration constraints in detail",
    }


def test_planning_subagent_name_excludes_planning_agent():
    assert "planning_agent" not in [member.value for member in PlanningSubagentName]
    assert {member.value for member in PlanningSubagentName} == {
        "chat_agent",
        "rag_agent",
        "search_agent",
        "image_generator_agent",
        "canvas_agent",
    }


def test_dispatch_input_accepts_known_worker_agents():
    payload = {
        "tasks": [
            _valid_task("worker-1", "chat_agent"),
            _valid_task("worker-2", "rag_agent"),
            _valid_task("worker-3", "search_agent"),
            _valid_task("worker-4", "image_generator_agent"),
            _valid_task("worker-5", "canvas_agent"),
        ],
    }
    parsed = DispatchSubagentsInput.model_validate(payload)
    assert len(parsed.tasks) == 5


def test_dispatch_input_rejects_planning_agent_target():
    payload = {"tasks": [_valid_task("worker-1", "planning_agent")]}
    with pytest.raises(ValidationError):
        DispatchSubagentsInput.model_validate(payload)


def test_dispatch_input_rejects_empty_tasks_list():
    with pytest.raises(ValidationError):
        DispatchSubagentsInput.model_validate({"tasks": []})


def test_dispatch_input_accepts_more_than_legacy_task_limit():
    payload = {
        "tasks": [
            _valid_task("worker-1"),
            _valid_task("worker-2"),
            _valid_task("worker-3"),
        ]
    }
    parsed = DispatchSubagentsInput.model_validate(payload)

    assert [task.id for task in parsed.tasks] == ["worker-1", "worker-2", "worker-3"]


def test_dispatch_input_rejects_duplicate_task_ids():
    payload = {
        "tasks": [
            _valid_task("dup"),
            _valid_task("dup"),
        ]
    }
    with pytest.raises(ValidationError):
        DispatchSubagentsInput.model_validate(payload)


def test_dispatch_input_rejects_blank_task_description():
    payload = {
        "tasks": [
            {"id": "w1", "agent": "chat_agent", "task": "   "},
        ]
    }
    with pytest.raises(ValidationError):
        DispatchSubagentsInput.model_validate(payload)


def test_dispatch_input_rejects_blank_task_id():
    payload = {
        "tasks": [
            {"id": "  ", "agent": "chat_agent", "task": "Investigate something concrete"},
        ]
    }
    with pytest.raises(ValidationError):
        DispatchSubagentsInput.model_validate(payload)


def test_planning_subagent_task_context_must_be_serializable():
    # set object containing set is not JSON-serializable
    with pytest.raises(ValidationError):
        PlanningSubagentTask.model_validate(
            {
                "id": "w1",
                "agent": "chat_agent",
                "task": "do something concrete enough",
                "context": {"weird": {1, 2, 3}},
            }
        )


def test_planning_subagent_task_coerces_string_context_to_dict():
    """The Planning Agent sometimes passes a raw text blob (crawled page,
    document excerpt) as ``context``. Accept it by wrapping in
    ``{"text": value}`` instead of failing the whole dispatch call.
    """
    task = PlanningSubagentTask.model_validate(
        {
            "id": "w1",
            "agent": "chat_agent",
            "task": "Summarize the article below",
            "context": "Here is the crawled data ...\n\nLine 2\nLine 3",
        }
    )
    assert isinstance(task.context, dict)
    assert task.context["text"] == "Here is the crawled data ...\n\nLine 2\nLine 3"


def test_planning_subagent_task_coerces_list_context_to_dict():
    """List context (e.g. a JSON array of references) should be wrapped under
    ``items`` so the worker still receives the structured data.
    """
    task = PlanningSubagentTask.model_validate(
        {
            "id": "w1",
            "agent": "search_agent",
            "task": "Cross-check the citations",
            "context": [{"url": "https://example.com"}, {"url": "https://example.org"}],
        }
    )
    assert isinstance(task.context, dict)
    assert task.context["items"] == [
        {"url": "https://example.com"},
        {"url": "https://example.org"},
    ]


def test_planning_subagent_task_treats_none_context_as_empty_dict():
    task = PlanningSubagentTask.model_validate(
        {
            "id": "w1",
            "agent": "chat_agent",
            "task": "Run a self-contained task with no extra context",
            "context": None,
        }
    )
    assert task.context == {}


def test_planning_subagent_task_rejects_obviously_bad_context_type():
    """Coercion is permissive but not infinite — a primitive that isn't text,
    list, or dict (e.g. a raw int) must still surface as a validation error so
    callers don't silently lose data.
    """
    with pytest.raises(ValidationError):
        PlanningSubagentTask.model_validate(
            {
                "id": "w1",
                "agent": "chat_agent",
                "task": "do something concrete enough",
                "context": 42,
            }
        )


def test_dispatch_subagents_output_is_not_offloaded_before_supervisor_reads_answer():
    from app.ai.tool_execution import _apply_offload_to_outputs_and_artifacts

    class _FakeOffloadService:
        threshold_chars = 10

        def offload_if_large(self, **kwargs):
            return {
                "blob_id": "blob-1",
                "size_bytes": len(kwargs["output_text"].encode("utf-8")),
                "output": "preview only\n\n[Output offloaded]",
            }

    full_handoff = '{"results":[{"id":"w1","answer":"' + ("detail " * 50) + '"}]}'
    outputs = [
        {
            "tool_call_id": "dispatch-1",
            "name": "dispatch_subagents",
            "content": full_handoff,
        }
    ]
    artifacts = [
        {
            "tool_call_id": "dispatch-1",
            "tool": "dispatch_subagents",
            "output": full_handoff[:1000],
        }
    ]

    _apply_offload_to_outputs_and_artifacts(
        outputs=outputs,
        artifacts=artifacts,
        conversation_id="00000000-0000-0000-0000-000000000001",
        user_id="00000000-0000-0000-0000-000000000002",
        offload_service=_FakeOffloadService(),
    )

    assert outputs[0]["content"] == full_handoff
    assert "blob_id" not in artifacts[0]


# ---------------------------------------------------------------------------
# Aggregate status logic
# ---------------------------------------------------------------------------


def test_dispatch_result_status_completed_when_all_workers_completed():
    results = [
        PlanningSubagentResult(
            id="w1",
            agent=PlanningSubagentName.CHAT_AGENT,
            status="completed",
            elapsed_ms=10,
            summary="ok",
        ),
        PlanningSubagentResult(
            id="w2",
            agent=PlanningSubagentName.SEARCH_AGENT,
            status="completed",
            elapsed_ms=12,
            summary="ok",
        ),
    ]
    aggregated = DispatchSubagentsResult.from_results(results)
    assert aggregated.status == "completed"


def test_dispatch_result_status_partial_with_mixed_outcomes():
    results = [
        PlanningSubagentResult(
            id="w1",
            agent=PlanningSubagentName.CHAT_AGENT,
            status="completed",
            elapsed_ms=10,
            summary="ok",
        ),
        PlanningSubagentResult(
            id="w2",
            agent=PlanningSubagentName.SEARCH_AGENT,
            status="failed",
            elapsed_ms=12,
            summary="boom",
            error="boom",
        ),
    ]
    aggregated = DispatchSubagentsResult.from_results(results)
    assert aggregated.status == "partial"


def test_dispatch_result_status_failed_when_no_worker_completed():
    results = [
        PlanningSubagentResult(
            id="w1",
            agent=PlanningSubagentName.CHAT_AGENT,
            status="failed",
            elapsed_ms=10,
            summary="boom",
            error="boom",
        ),
        PlanningSubagentResult(
            id="w2",
            agent=PlanningSubagentName.SEARCH_AGENT,
            status="timeout",
            elapsed_ms=12,
            summary="timed out",
        ),
    ]
    aggregated = DispatchSubagentsResult.from_results(results)
    assert aggregated.status == "failed"


# ---------------------------------------------------------------------------
# Dispatcher concurrency / runtime semantics
# ---------------------------------------------------------------------------


class _StubWorkflow:
    """Minimal MultiAgentWorkflow surface used by the dispatcher."""

    def __init__(self, runner):
        self._runner = runner

    async def _run_agent_in_isolated_context(
        self,
        *,
        agent_name: str,
        task_prompt: str,
        parent_state: dict[str, Any],
        related_todo_ids: list[str] | None = None,
        model_override: Any = None,
        task_id: str | None = None,
    ) -> AgentResponse:
        return await self._runner(
            agent_name=agent_name,
            task_prompt=task_prompt,
            parent_state=parent_state,
            related_todo_ids=related_todo_ids,
            model_override=model_override,
            task_id=task_id,
        )


@pytest.mark.asyncio
async def test_dispatcher_uses_scoped_worker_runtime_when_the_workflow_provides_it():
    class ScopedWorkflow(_StubWorkflow):
        planning_worker_runtime = object()

        async def resolve_planning_worker_tool_scope(self, agent_id, state):
            assert agent_id == "search_agent"
            assert state["user_id"] == "user-1"
            return ("server::search",)

        async def run_scoped_planning_worker(self, task, parent_state):
            self.task = task
            self.parent_state = parent_state
            return WorkerResult(
                dispatch_id=task.dispatch_id,
                task_id=task.task_id,
                position=task.position,
                agent_id=task.agent_id,
                status="completed",
                content="scoped result",
            )

    workflow = ScopedWorkflow(lambda **_kwargs: _ok_response("legacy result"))
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)
    result = await dispatcher.dispatch(
        DispatchSubagentsInput(tasks=[PlanningSubagentTask(**_valid_task("w1", "search_agent"))]),
        parent_state={"user_id": "user-1", "context": {"hitl_policy": {"enabled": True}}},
    )

    assert result.results[0].answer == "scoped result"
    assert workflow.task.objective == _valid_task("w1", "search_agent")["task"]
    assert workflow.task.allowed_tool_ids == ("server::search",)
    assert workflow.task.position == 0


def _ok_response(content: str) -> AgentResponse:
    return AgentResponse(
        agent_type=AgentType.CHAT,
        agent_id="chat_agent",
        message=AgentMessage(role=MessageRole.ASSISTANT, content=content),
        metadata={},
    )


@pytest.mark.asyncio
async def test_dispatcher_runs_workers_concurrently(monkeypatch):
    monkeypatch.setattr(settings, "tool_result_max_chars", 6000)

    sleep_seconds = 0.3

    async def runner(**kwargs):
        await asyncio.sleep(sleep_seconds)
        return _ok_response(f"done {kwargs['agent_name']}")

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)

    request = DispatchSubagentsInput(
        tasks=[
            PlanningSubagentTask(
                id="w1", agent=PlanningSubagentName.CHAT_AGENT, task="task one is long enough"
            ),
            PlanningSubagentTask(
                id="w2", agent=PlanningSubagentName.SEARCH_AGENT, task="task two is long enough"
            ),
            PlanningSubagentTask(
                id="w3", agent=PlanningSubagentName.RAG_AGENT, task="task three is long enough"
            ),
        ]
    )

    start = time.perf_counter()
    result = await dispatcher.dispatch(request, parent_state={})
    elapsed = time.perf_counter() - start

    # Three workers, each sleeping 0.3s, should overlap. Wall clock must be
    # well under the sequential 0.9s. Allow generous slack for CI noise.
    assert elapsed < 0.7, f"workers did not run concurrently: {elapsed:.2f}s"
    assert result.status == "completed"
    assert [r.id for r in result.results] == ["w1", "w2", "w3"]


@pytest.mark.asyncio
async def test_dispatcher_preserves_input_order_despite_finish_order(monkeypatch):
    monkeypatch.setattr(settings, "tool_result_max_chars", 6000)

    delays = {"w1": 0.3, "w2": 0.05, "w3": 0.15}

    async def runner(**kwargs):
        # Invert finish order vs. input order.
        await asyncio.sleep(delays.get(_strip_id(kwargs["task_prompt"]), 0.05))
        return _ok_response(f"done {kwargs['agent_name']}")

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)

    request = DispatchSubagentsInput(
        tasks=[
            PlanningSubagentTask(
                id="w1",
                agent=PlanningSubagentName.CHAT_AGENT,
                task="[w1] fairly long task description",
            ),
            PlanningSubagentTask(
                id="w2",
                agent=PlanningSubagentName.SEARCH_AGENT,
                task="[w2] fairly long task description",
            ),
            PlanningSubagentTask(
                id="w3",
                agent=PlanningSubagentName.RAG_AGENT,
                task="[w3] fairly long task description",
            ),
        ]
    )

    result = await dispatcher.dispatch(request, parent_state={})
    assert [r.id for r in result.results] == ["w1", "w2", "w3"]


def _strip_id(prompt: str) -> str:
    # Helper for test runner: extracts "w<n>" id wrapped in [] if present.
    if "[" in prompt and "]" in prompt:
        return prompt.split("[", 1)[1].split("]", 1)[0]
    return ""


@pytest.mark.asyncio
async def test_dispatcher_failure_does_not_cancel_siblings(monkeypatch):
    monkeypatch.setattr(settings, "tool_result_max_chars", 6000)

    async def runner(**kwargs):
        if kwargs["agent_name"] == "search_agent":
            raise RuntimeError("boom")
        return _ok_response("ok")

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)

    request = DispatchSubagentsInput(
        tasks=[
            PlanningSubagentTask(
                id="w1",
                agent=PlanningSubagentName.CHAT_AGENT,
                task="this is a long task description",
            ),
            PlanningSubagentTask(
                id="w2",
                agent=PlanningSubagentName.SEARCH_AGENT,
                task="this is a long task description",
            ),
            PlanningSubagentTask(
                id="w3",
                agent=PlanningSubagentName.RAG_AGENT,
                task="this is a long task description",
            ),
        ]
    )

    result = await dispatcher.dispatch(request, parent_state={})

    statuses = {r.id: r.status for r in result.results}
    assert statuses == {"w1": "completed", "w2": "failed", "w3": "completed"}
    assert result.status == "partial"
    failed = next(r for r in result.results if r.id == "w2")
    assert failed.error and "boom" in failed.error


@pytest.mark.asyncio
async def test_dispatcher_does_not_apply_subagent_specific_timeout(monkeypatch):
    monkeypatch.setattr(settings, "tool_result_max_chars", 6000)

    async def runner(**kwargs):
        if kwargs["agent_name"] == "rag_agent":
            await asyncio.sleep(0.05)
        return _ok_response("ok")

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)

    request = DispatchSubagentsInput(
        tasks=[
            PlanningSubagentTask(
                id="w-fast",
                agent=PlanningSubagentName.CHAT_AGENT,
                task="this is a long task description",
            ),
            PlanningSubagentTask(
                id="w-slow",
                agent=PlanningSubagentName.RAG_AGENT,
                task="this is a long task description",
            ),
        ]
    )

    result = await dispatcher.dispatch(request, parent_state={})
    statuses = {r.id: r.status for r in result.results}
    assert statuses["w-fast"] == "completed"
    assert statuses["w-slow"] == "completed"


@pytest.mark.asyncio
async def test_dispatcher_returns_full_answer_despite_tool_result_budget(monkeypatch):
    monkeypatch.setattr(settings, "tool_result_max_chars", 100)

    long_answer = "x" * 10_000

    async def runner(**kwargs):
        return _ok_response(long_answer)

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)

    request = DispatchSubagentsInput(
        tasks=[
            PlanningSubagentTask(
                id="w1",
                agent=PlanningSubagentName.CHAT_AGENT,
                task="this is a long enough task description",
            )
        ]
    )

    result = await dispatcher.dispatch(request, parent_state={})
    assert result.results[0].answer == long_answer
    # No subagent-specific truncation: the activity summary is the full answer.
    assert result.results[0].summary == long_answer


@pytest.mark.asyncio
async def test_dispatch_tool_returns_full_answer_and_stashes_full_activity(monkeypatch):
    monkeypatch.setattr(settings, "tool_result_max_chars", 100)

    long_answer = "full worker answer " + ("detail " * 2000)

    async def runner(**kwargs):
        return _ok_response(long_answer)

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)
    parent_state: dict[str, Any] = {}
    tool = create_dispatch_subagents_tool(
        dispatcher=dispatcher,
        parent_state_provider=lambda: parent_state,
    )

    result_json = await tool.ainvoke({"tasks": [_valid_task("w1", "chat_agent")]})
    parsed = json.loads(result_json)

    # Model payload carries the answer once — no duplicate summary field.
    assert parsed["results"][0]["answer"] == long_answer
    assert "summary" not in parsed["results"][0]

    # Activity payload carries the same full text as summary, no answer.
    activity_result = parent_state["context"]["subagent_results"][0]
    assert "answer" not in activity_result
    assert activity_result["summary"] == long_answer.strip()


def test_dispatch_tool_declares_internal_identity_and_disables_outer_timeout():
    tool = create_dispatch_subagents_tool(dispatcher=None, parent_state_provider=None)
    assert tool.metadata == {
        "tool_origin": "internal",
        "qualified_tool_id": "internal::dispatch_subagents",
        "application_execution_policy": {"disable_outer_timeout": True},
    }


def test_dispatch_tool_policy_resolves_outer_timeout_disabled():
    """The metadata shape above is only useful if the resolver actually
    accepts it: this is the one identity on the code-owned allowlist."""
    tool = create_dispatch_subagents_tool(dispatcher=None, parent_state_provider=None)

    policy = resolve_tool_execution_policy(
        tool, exposed_tool_name="dispatch_subagents", invocation_kind="native_async"
    )

    assert policy.identity.tool_origin == "internal"
    assert policy.identity.qualified_tool_id == "internal::dispatch_subagents"
    assert policy.outer_timeout_disabled is True
    assert policy.metadata_trusted is True


@pytest.mark.asyncio
async def test_worker_thinking_is_kept_for_activity_but_not_for_supervisor():
    """Worker reasoning goes to activity metadata/UI, never back to the model."""

    async def runner(**kwargs):
        return AgentResponse(
            agent_type=AgentType.CHAT,
            agent_id="chat_agent",
            message=AgentMessage(role=MessageRole.ASSISTANT, content="worker answer"),
            metadata={"thinking": "I should check the sources first."},
        )

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)
    parent_state: dict[str, Any] = {}
    tool = create_dispatch_subagents_tool(
        dispatcher=dispatcher,
        parent_state_provider=lambda: parent_state,
    )

    result_json = await tool.ainvoke({"tasks": [_valid_task("w1", "chat_agent")]})
    parsed = json.loads(result_json)

    # Model-facing payload: full answer, no worker reasoning.
    assert parsed["results"][0]["answer"] == "worker answer"
    assert "thinking" not in parsed["results"][0]

    # Activity payload: reasoning kept, answer dropped.
    activity_result = parent_state["context"]["subagent_results"][0]
    assert activity_result["thinking"] == "I should check the sources first."
    assert "answer" not in activity_result


@pytest.mark.asyncio
async def test_worker_thinking_falls_back_to_reasoning_summary_and_reaches_end_event():
    async def runner(**kwargs):
        return AgentResponse(
            agent_type=AgentType.CHAT,
            agent_id="chat_agent",
            message=AgentMessage(role=MessageRole.ASSISTANT, content="ok"),
            metadata={"reasoning_summary": "Compared both options."},
        )

    class _SinkSpy:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, Any]]] = []

        async def emit(self, event_type, **kwargs):
            self.events.append((event_type, kwargs))

    sink = _SinkSpy()
    dispatcher = PlanningSubagentDispatcher(
        workflow=_StubWorkflow(runner), settings=settings, event_sink=sink
    )

    result = await dispatcher.run_one(
        PlanningSubagentTask(id="w1", agent=PlanningSubagentName.CHAT_AGENT, task="do the thing"),
        parent_state={},
    )

    assert result.thinking == "Compared both options."
    end_events = [kwargs for etype, kwargs in sink.events if etype == "subagent_end"]
    assert end_events and end_events[0]["data"]["thinking"] == "Compared both options."


@pytest.mark.asyncio
async def test_dispatcher_adds_concise_detail_rich_worker_prompt_contract(monkeypatch):
    monkeypatch.setattr(settings, "tool_result_max_chars", 6000)

    captured: dict[str, str] = {}

    async def runner(**kwargs):
        captured["task_prompt"] = kwargs["task_prompt"]
        return _ok_response("done")

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)

    await dispatcher.dispatch(
        DispatchSubagentsInput(
            tasks=[
                PlanningSubagentTask(
                    id="w1",
                    agent=PlanningSubagentName.CHAT_AGENT,
                    task="Inspect the implementation and report the best fix",
                )
            ]
        ),
        parent_state={},
    )

    prompt = captured["task_prompt"].lower()
    assert "concise but detail-rich" in prompt
    assert "complete answer" in prompt
    assert "raw logs" in prompt


@pytest.mark.asyncio
async def test_dispatcher_keeps_worker_artifacts_for_ui_but_not_in_model_json(monkeypatch):
    """Worker artifacts must reach the UI without bloating the model context.

    The dispatcher captures every worker's tool_artifacts on the
    ``PlanningSubagentResult`` so the Streamlit UI can expand them per worker.
    The model-facing JSON must still omit nested artifacts/images, while
    ``subagent_results`` context entries keep only the compact activity fields.
    """
    monkeypatch.setattr(settings, "tool_result_max_chars", 6000)

    huge_artifact = {
        "tool_call_id": "worker-tool-1",
        "tool": "search_documents",
        "output": "x" * 1000,
        "render": {
            "type": "json",
            "structured_content": {"chunks": ["y" * 20_000]},
        },
    }

    async def runner(**kwargs):
        response = _ok_response("worker summary")
        response.tool_artifacts = [huge_artifact]
        return response

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)
    parent_state: dict[str, Any] = {}
    tool = create_dispatch_subagents_tool(
        dispatcher=dispatcher,
        parent_state_provider=lambda: parent_state,
    )

    payload = {
        "tasks": [
            _valid_task("w1", "chat_agent"),
        ]
    }

    model_json = await tool.ainvoke(payload)
    parsed = json.loads(model_json)

    # Model context: full answer is handed off, no artifacts/images leaked.
    assert parsed["results"][0]["answer"] == "worker summary"
    assert "artifacts" not in parsed["results"][0]
    assert "images" not in parsed["results"][0]

    # subagent_results in context stays compact for final metadata/UI activity.
    activity_result = parent_state["context"]["subagent_results"][0]
    assert "answer" not in activity_result
    assert activity_result.get("artifacts") in (None, [])

    # subagent_worker_artifacts in context carries the full artifact list so
    # the UI activity panel can render them under each worker.
    worker_artifacts = parent_state["context"]["subagent_worker_artifacts"]
    assert "w1" in worker_artifacts
    assert worker_artifacts["w1"][0]["tool_call_id"] == "worker-tool-1"


# ---------------------------------------------------------------------------
# Tool contract: dispatch_subagents returns valid JSON
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_subagents_tool_returns_valid_json_string(monkeypatch):
    monkeypatch.setattr(settings, "tool_result_max_chars", 6000)

    async def runner(**kwargs):
        return _ok_response("done")

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)
    parent_state: dict[str, Any] = {}

    tool = create_dispatch_subagents_tool(
        dispatcher=dispatcher,
        parent_state_provider=lambda: parent_state,
    )

    payload = {
        "tasks": [
            _valid_task("w1", "chat_agent"),
            _valid_task("w2", "search_agent"),
        ],
        "rationale": "independent research tasks",
    }

    result_json = await tool.ainvoke(payload)
    parsed = json.loads(result_json)
    assert parsed["status"] in ("completed", "partial", "failed")
    assert isinstance(parsed["results"], list)
    assert [r["id"] for r in parsed["results"]] == ["w1", "w2"]
    for entry in parsed["results"]:
        assert entry["status"] in ("completed", "failed", "timeout", "requires_approval")
        assert "elapsed_ms" in entry
        assert "answer" in entry
        assert "agent" in entry
        # summary duplicates answer and is activity-only — not model-facing.
        assert "summary" not in entry


@pytest.mark.asyncio
async def test_dispatch_subagents_tool_stashes_compact_results_without_artifacts(monkeypatch):
    monkeypatch.setattr(settings, "tool_result_max_chars", 6000)

    async def runner(**kwargs):
        response = _ok_response("done")
        response.tool_artifacts = [
            {
                "tool_call_id": "worker-tool-1",
                "tool": "rag_search",
                "output": "x" * 1000,
                "render": {
                    "type": "json",
                    "structured_content": {"chunks": ["y" * 20_000]},
                },
            }
        ]
        return response

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)
    parent_state: dict[str, Any] = {}
    tool = create_dispatch_subagents_tool(
        dispatcher=dispatcher,
        parent_state_provider=lambda: parent_state,
    )

    result_json = await tool.ainvoke(
        {
            "tasks": [_valid_task("w1", "chat_agent")],
            "rationale": "independent research task",
        }
    )

    parsed = json.loads(result_json)
    assert parsed["results"][0]["answer"] == "done"
    assert "artifacts" not in parsed["results"][0]
    assert "images" not in parsed["results"][0]

    context_results = parent_state["context"]["subagent_results"]
    assert context_results[0]["summary"] == "done"
    assert "answer" not in context_results[0]
    assert "artifacts" not in context_results[0]
    assert "images" not in context_results[0]


# ---------------------------------------------------------------------------
# PlanningAgent prompt invariants
# ---------------------------------------------------------------------------


def _make_planning_agent_for_prompt():
    from app.ai.agents.planning_agent import PlanningAgent

    agent = PlanningAgent.__new__(PlanningAgent)
    agent.agent_config_key = "planning"
    agent.model_name = "test-model"
    agent.runtime_model_resolver = None
    agent.gemini_client = None
    agent.langchain_model = None
    agent.mcp_manager = None
    agent.tools = []
    agent._tools_generation_seen = 0
    return agent


def test_planning_prompt_executing_phase_mentions_dispatch_subagents():
    agent = _make_planning_agent_for_prompt()
    prompt = agent._build_system_prompt(
        persona=None,
        has_tool_context=False,
        todos=[],
        current_task_index=0,
        planning_phase="executing",
        include_hand_off=True,
        handoff_target_descriptions={"search_agent": "Current events and web research."},
    )
    assert "dispatch_subagents" in prompt
    assert "INDEPENDENT" in prompt or "independent" in prompt
    assert "write_todos" in prompt


def test_planning_prompt_advertises_hand_off_with_clear_disambiguation():
    """Planning agent now owns BOTH dispatch_subagents and hand_off.

    The executing-phase prompt must mention both and clearly distinguish
    parallel fan-out (``dispatch_subagents``) from full-conversation
    delegation (``hand_off``), so the supervisor picks the right primitive.
    """
    agent = _make_planning_agent_for_prompt()
    prompt = agent._build_system_prompt(
        persona=None,
        has_tool_context=False,
        todos=[],
        current_task_index=0,
        planning_phase="executing",
        include_hand_off=True,
        handoff_target_descriptions={"search_agent": "Current events and web research."},
    )
    assert "dispatch_subagents" in prompt
    assert "hand_off" in prompt


def test_planning_agent_binding_includes_graph_injected_hand_off(monkeypatch):
    """Planning binds the graph-scoped hand_off alongside write_todos."""
    from app.ai.agents.planning_agent import PlanningAgent
    from app.ai.hand_off_tool import create_hand_off_tool

    monkeypatch.setattr(
        "app.ai.agents.base_agent.should_use_deferred_loading",
        lambda _agent_key: True,
    )
    monkeypatch.setattr(
        "app.ai.agents.base_agent.get_available_skill_summaries",
        lambda **kwargs: [],
    )

    agent = PlanningAgent.__new__(PlanningAgent)
    agent.agent_config_key = "planning"
    agent.mcp_manager = None
    agent.tools = []

    dynamic_handoff = create_hand_off_tool(
        source_agent_id="chat_agent", allowed_targets=["search_agent"]
    )
    tools = agent._get_tools_for_binding(
        conversation_id="conversation-1",
        internal_tools=[dynamic_handoff],
    )
    tool_names = [tool.name for tool in tools]

    assert "write_todos" in tool_names
    assert "hand_off" in tool_names


def test_planning_agent_binding_honors_excluded_tool_names(monkeypatch):
    from app.ai.agents.planning_agent import PlanningAgent
    from app.ai.hand_off_tool import create_hand_off_tool

    monkeypatch.setattr(
        "app.ai.agents.base_agent.should_use_deferred_loading",
        lambda _agent_key: True,
    )
    monkeypatch.setattr(
        "app.ai.agents.base_agent.get_available_skill_summaries",
        lambda **kwargs: [],
    )

    agent = PlanningAgent.__new__(PlanningAgent)
    agent.agent_config_key = "planning"
    agent.mcp_manager = None
    agent.tools = []

    tools = agent._get_tools_for_binding(
        conversation_id="conversation-1",
        internal_tools=[
            create_hand_off_tool(source_agent_id="chat_agent", allowed_targets=["search_agent"])
        ],
        excluded_tool_names={"hand_off"},
    )
    tool_names = {tool.name for tool in tools}

    assert "write_todos" in tool_names
    assert "hand_off" not in tool_names


def test_planning_llm_binding_forwards_excluded_tool_names(monkeypatch):
    from app.ai.agents.base_agent import BaseAgent
    from app.ai.agents.planning_agent import PlanningAgent

    captured = {}

    def fake_get_llm_with_tools(self, **kwargs):
        captured.update(kwargs)
        return "bound-model"

    monkeypatch.setattr(BaseAgent, "_get_llm_with_tools", fake_get_llm_with_tools)
    agent = PlanningAgent.__new__(PlanningAgent)

    result = agent._get_llm_with_tools(
        model=object(),
        excluded_tool_names={"blocked_tool"},
    )

    assert result == "bound-model"
    assert captured["excluded_tool_names"] == {"blocked_tool"}
    assert "write_todos" in {tool.name for tool in captured["internal_tools"]}


def test_planning_agent_binding_has_no_static_hand_off_fallback(monkeypatch):
    """Only graph injection can bind hand_off for Planning."""
    from app.ai.agents.planning_agent import PlanningAgent

    monkeypatch.setattr(
        "app.ai.agents.base_agent.should_use_deferred_loading",
        lambda _agent_key: True,
    )
    monkeypatch.setattr(
        "app.ai.agents.base_agent.get_available_skill_summaries",
        lambda **kwargs: [],
    )

    agent = PlanningAgent.__new__(PlanningAgent)
    agent.agent_config_key = "planning"
    agent.mcp_manager = None
    agent.tools = []

    tools = agent._get_tools_for_binding(conversation_id="conversation-1")
    tool_names = [tool.name for tool in tools]

    assert "write_todos" in tool_names
    assert "hand_off" not in tool_names


def test_planning_prompt_planning_phase_exposes_dispatch_with_explicit_trigger():
    agent = _make_planning_agent_for_prompt()
    prompt = agent._build_system_prompt(
        persona=None,
        has_tool_context=False,
        todos=[],
        current_task_index=0,
        planning_phase="planning",
    )
    prompt_lower = prompt.lower()
    assert "dispatch_subagents" in prompt
    # Planning-phase prompt must instruct the model to actually CALL the tool
    # when the user explicitly asks (no more "do not use it" framing that
    # made the model narrate instead of dispatching).
    assert "call `dispatch_subagents`" in prompt_lower or "call dispatch_subagents" in prompt_lower
    assert "delegate" in prompt_lower or "subagent" in prompt_lower


def test_planning_prompt_states_workers_cannot_mutate_todos():
    agent = _make_planning_agent_for_prompt()
    prompt = agent._build_system_prompt(
        persona=None,
        has_tool_context=False,
        todos=[],
        current_task_index=0,
        planning_phase="executing",
    )
    lowered = prompt.lower()
    assert "cannot mutate todos" in lowered or "cannot update todos" in lowered


def test_planning_prompt_says_supervisor_must_reconcile_with_write_todos():
    agent = _make_planning_agent_for_prompt()
    prompt = agent._build_system_prompt(
        persona=None,
        has_tool_context=False,
        todos=[],
        current_task_index=0,
        planning_phase="executing",
    )
    # Either "supervisor" framing OR the equivalent "you are the only actor
    # allowed to call write_todos" reconciliation guidance.
    lowered = prompt.lower()
    assert "supervisor" in lowered or "only actor allowed to call" in lowered
    assert "write_todos" in prompt


def test_planning_prompt_reads_full_subagent_answer_not_summary_only():
    agent = _make_planning_agent_for_prompt()
    prompt = agent._build_system_prompt(
        persona=None,
        has_tool_context=False,
        todos=[],
        current_task_index=0,
        planning_phase="executing",
    )
    lowered = prompt.lower()
    normalized = " ".join(lowered.split())
    assert "read each `answer`" in normalized or "read each answer" in normalized
    assert "full worker answer" in normalized


def test_planning_prompt_clarifies_context_shape():
    """Supervisor was dumping raw text into ``context`` and tripping a Pydantic
    dict-type error. The prompt must call out the expected JSON-object shape.
    """
    agent = _make_planning_agent_for_prompt()
    prompt = agent._build_system_prompt(
        persona=None,
        has_tool_context=False,
        todos=[],
        current_task_index=0,
        planning_phase="executing",
    )
    lowered = prompt.lower()
    assert "context" in lowered
    # Either explicit instruction to use a JSON object or naming the wrapper
    # keys the validator coerces into.
    assert "json object" in lowered or '{"text"' in prompt or '{"items"' in prompt


def test_planning_prompt_lists_official_subagent_model_ids():
    """The supervisor was hallucinating ``gpt-5.5-medium`` (model+effort smush)
    and ``gemini-3-flash`` (missing ``-preview``). The executing-phase prompt
    must list the exact official model ids and the separate reasoning_effort
    values so the model picks valid combinations.
    """
    agent = _make_planning_agent_for_prompt()
    prompt = agent._build_system_prompt(
        persona=None,
        has_tool_context=False,
        todos=[],
        current_task_index=0,
        planning_phase="executing",
    )

    # OpenAI catalog
    assert "gpt-5.5" in prompt
    assert "gpt-5.4" in prompt
    assert "gpt-5.4-mini" in prompt

    # Gemini catalog — full ``-preview`` suffix is required.
    assert "gemini-3.1-pro-preview" in prompt
    assert "gemini-3-flash-preview" in prompt

    # The supervisor must defer to the exact selected model instead of using a
    # universal list that contains invalid provider/model combinations.
    assert "provider-native" in prompt
    assert "exact model" in prompt
    assert "Provider default" in prompt

    # The exact failure modes must be explicitly called out (as "wrong"
    # examples). Showing both the right and wrong shapes is what stops the
    # supervisor from re-hallucinating them.
    lowered = prompt.lower()
    assert "wrong" in lowered or "invalid" in lowered or "never" in lowered
    # Concrete guard text: reasoning_effort is its own field, NOT a model suffix.
    assert "reasoning_effort" in prompt
    assert "separate field" in lowered or "never append" in lowered or "do not append" in lowered


# ---------------------------------------------------------------------------
# Phase 10 — Per-subagent model assignment
# ---------------------------------------------------------------------------


def test_subagent_model_override_accepts_openai_with_reasoning_effort():
    override = SubagentModelOverride.model_validate(
        {"provider": "openai", "model": "gpt-5.4", "reasoning_effort": "high"}
    )
    assert override.provider == "openai"
    assert override.model == "gpt-5.4"
    assert override.reasoning_effort == "high"
    assert override.allow_custom_model is True


def test_subagent_model_override_accepts_gemini_models():
    override = SubagentModelOverride.model_validate(
        {"provider": "gemini", "model": "gemini-3.1-pro-preview", "reasoning_effort": "low"}
    )
    assert override.provider == "gemini"
    assert override.model == "gemini-3.1-pro-preview"
    assert override.reasoning_effort == "low"


def test_subagent_model_override_normalizes_provider_native_value_for_runtime_validation():
    for level in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        override = SubagentModelOverride.model_validate(
            {"model": "gpt-5.4", "reasoning_effort": level}
        )
        assert override.reasoning_effort == level


def test_subagent_model_override_rejects_blank_model():
    with pytest.raises(ValidationError):
        SubagentModelOverride.model_validate({"model": "  "})


def test_subagent_model_override_rejects_unknown_provider():
    with pytest.raises(ValidationError):
        SubagentModelOverride.model_validate({"provider": "anthropic", "model": "claude-3"})


def test_subagent_model_override_rejects_invalid_temperature():
    with pytest.raises(ValidationError):
        SubagentModelOverride.model_validate({"model": "gpt-5.4", "temperature": "hot"})


def test_subagent_model_override_defers_model_specific_reasoning_validation():
    override = SubagentModelOverride.model_validate(
        {"model": "gpt-5.4", "reasoning_effort": " EXTREME "}
    )
    assert override.reasoning_effort == "extreme"


def test_subagent_task_accepts_model_override():
    task = PlanningSubagentTask.model_validate(
        {
            "id": "w1",
            "agent": "search_agent",
            "task": "Research migration risk in depth",
            "model_override": {
                "provider": "openai",
                "model": "gpt-5.4",
                "reasoning_effort": "high",
            },
        }
    )
    assert task.model_override is not None
    assert task.model_override.model == "gpt-5.4"
    assert task.model_override.reasoning_effort == "high"


def test_subagent_task_without_model_override_still_validates():
    task = PlanningSubagentTask.model_validate(
        {
            "id": "w1",
            "agent": "search_agent",
            "task": "Research migration risk in depth",
        }
    )
    assert task.model_override is None


def test_dispatch_input_round_trips_model_override():
    payload = {
        "tasks": [
            {
                "id": "w1",
                "agent": "search_agent",
                "task": "Research migration risk in depth",
                "model_override": {
                    "provider": "gemini",
                    "model": "gemini-3-flash-preview",
                    "reasoning_effort": "minimal",
                    "temperature": 0.5,
                },
            }
        ]
    }
    parsed = DispatchSubagentsInput.model_validate(payload)
    assert parsed.tasks[0].model_override is not None
    assert parsed.tasks[0].model_override.provider == "gemini"
    assert parsed.tasks[0].model_override.temperature == 0.5


# ---------------------------------------------------------------------------
# Phase 10 — build_worker_model_request
# ---------------------------------------------------------------------------


def test_build_worker_model_request_returns_none_when_no_override_and_no_parent():
    assert (
        build_worker_model_request(
            parent_model_request=None,
            agent_key="search",
            override=None,
        )
        is None
    )


def test_build_worker_model_request_returns_copy_of_parent_when_no_override():
    parent = {"chat": {"model": "x"}, "all": {"temperature": 0.5}}
    result = build_worker_model_request(
        parent_model_request=parent,
        agent_key="search",
        override=None,
    )
    assert result == parent
    assert result is not parent
    # Mutating result must not mutate parent.
    result["chat"]["model"] = "MUTATED"
    assert parent["chat"]["model"] == "x"


def test_build_worker_model_request_overlays_only_target_agent_key():
    parent = {
        "chat": {"model": "gemini-3-flash-preview"},
        "all": {"temperature": 0.7},
    }
    override = SubagentModelOverride.model_validate(
        {"provider": "openai", "model": "gpt-5.4", "reasoning_effort": "high"}
    )
    result = build_worker_model_request(
        parent_model_request=parent,
        agent_key="search",
        override=override,
    )
    assert result is not None
    # parent siblings preserved
    assert result["chat"] == {"model": "gemini-3-flash-preview"}
    assert result["all"] == {"temperature": 0.7}
    # target overlaid
    assert result["search"]["provider"] == "openai"
    assert result["search"]["model"] == "gpt-5.4"
    assert result["search"]["reasoning_effort"] == "high"
    # parent itself untouched
    assert "search" not in parent


def test_build_worker_model_request_does_not_mutate_parent_input():
    parent = {"chat": {"model": "x"}}
    override = SubagentModelOverride.model_validate({"provider": "openai", "model": "gpt-5.4"})
    build_worker_model_request(
        parent_model_request=parent,
        agent_key="search",
        override=override,
    )
    assert parent == {"chat": {"model": "x"}}


def test_build_worker_model_request_infers_provider_for_openai_gpt_models():
    override = SubagentModelOverride.model_validate({"model": "gpt-5.4"})
    result = build_worker_model_request(
        parent_model_request=None,
        agent_key="search",
        override=override,
    )
    assert result is not None
    assert result["search"]["provider"] == "openai"


def test_build_worker_model_request_infers_provider_for_openai_o_models():
    override = SubagentModelOverride.model_validate({"model": "o3-mini"})
    result = build_worker_model_request(
        parent_model_request=None,
        agent_key="search",
        override=override,
    )
    assert result is not None
    assert result["search"]["provider"] == "openai"


def test_build_worker_model_request_infers_provider_for_gemini_models():
    override = SubagentModelOverride.model_validate({"model": "gemini-3.1-pro-preview"})
    result = build_worker_model_request(
        parent_model_request=None,
        agent_key="search",
        override=override,
    )
    assert result is not None
    assert result["search"]["provider"] == "gemini"


def test_build_worker_model_request_infers_provider_for_gemini_flash_preview():
    override = SubagentModelOverride.model_validate({"model": "gemini-3-flash-preview"})
    result = build_worker_model_request(
        parent_model_request=None,
        agent_key="search",
        override=override,
    )
    assert result is not None
    assert result["search"]["provider"] == "gemini"


def test_build_worker_model_request_preserves_explicit_provider():
    """If the override carries an explicit provider, do not re-infer."""
    override = SubagentModelOverride.model_validate(
        {"provider": "openai", "model": "custom-private-name"}
    )
    result = build_worker_model_request(
        parent_model_request=None,
        agent_key="search",
        override=override,
    )
    assert result is not None
    assert result["search"]["provider"] == "openai"


@pytest.mark.asyncio
async def test_dispatch_tool_stashes_per_task_model_summaries(monkeypatch):
    """The compact dispatch summary on parent context should include per-task
    model information so the response/UI can show which model each worker used.
    """
    monkeypatch.setattr(settings, "tool_result_max_chars", 6000)

    async def runner(**kwargs):
        response = _ok_response(f"done {kwargs['agent_name']}")
        response.metadata = {
            "provider": "openai",
            "model": "gpt-5.4",
            "config_source": "request",
            "reasoning_effort": "high",
        }
        return response

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)
    parent_state: dict[str, Any] = {}

    tool = create_dispatch_subagents_tool(
        dispatcher=dispatcher,
        parent_state_provider=lambda: parent_state,
    )

    payload = {
        "tasks": [
            {
                "id": "w1",
                "agent": "search_agent",
                "task": "research migration risk in depth",
                "model_override": {
                    "provider": "openai",
                    "model": "gpt-5.4",
                    "reasoning_effort": "high",
                },
            }
        ],
        "rationale": "explicit assignment",
    }

    result_json = await tool.ainvoke(payload)
    parsed = json.loads(result_json)

    # Model-facing JSON for the supervisor must include requested/resolved.
    entry = parsed["results"][0]
    assert entry["requested_model"]["model"] == "gpt-5.4"
    assert entry["resolved_model"]["model"] == "gpt-5.4"

    # The compact dispatch-level summary stashed on the parent context for UI
    # rendering must include per-task requested model info too.
    dispatches = parent_state["context"]["subagent_dispatches"]
    assert len(dispatches) == 1
    assert "models" in dispatches[0]
    # Per-task model summary keyed by task id.
    assert dispatches[0]["models"]["w1"]["requested"]["model"] == "gpt-5.4"
    assert dispatches[0]["models"]["w1"]["resolved"]["model"] == "gpt-5.4"


@pytest.mark.asyncio
async def test_dispatch_tool_dispatches_summary_omits_models_when_no_override(monkeypatch):
    """When no override is set and the worker has no resolved metadata, the
    dispatch summary should not include a stray empty ``models`` block.
    """
    monkeypatch.setattr(settings, "tool_result_max_chars", 6000)

    async def runner(**kwargs):
        # No model metadata; default-path worker.
        return _ok_response("done")

    workflow = _StubWorkflow(runner)
    dispatcher = PlanningSubagentDispatcher(workflow=workflow, settings=settings)
    parent_state: dict[str, Any] = {}

    tool = create_dispatch_subagents_tool(
        dispatcher=dispatcher,
        parent_state_provider=lambda: parent_state,
    )

    await tool.ainvoke(
        {
            "tasks": [{"id": "w1", "agent": "chat_agent", "task": "outline files to touch"}],
            "rationale": "default routing",
        }
    )

    dispatches = parent_state["context"]["subagent_dispatches"]
    assert "models" not in dispatches[0]
