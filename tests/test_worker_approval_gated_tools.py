"""Approval-gated Planning RAG workers pause in the outer production graph."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from typing_extensions import NotRequired, TypedDict

from app.ai.workflow.planning_execution import WorkerTask
from app.ai.workflow.rag_execution import RagExecutionGraph
from app.services.rag_grounding import GroundedAnswer, GroundedAnswerGate


def _task(*, allowed_tool_ids: tuple[str, ...]) -> WorkerTask:
    return WorkerTask(
        dispatch_id="dispatch-1",
        task_id="worker-1",
        position=0,
        objective="Send the report",
        agent_id="rag_agent",
        allowed_tool_ids=allowed_tool_ids,
    )


async def test_gated_rag_worker_interrupts_before_any_batch_mutation():
    executed: list[str] = []

    class Runtime:
        tool = SimpleNamespace(
            name="send_email",
            metadata={"qualified_tool_id": "internal::send_email", "tool_origin": "internal"},
        )

        def __init__(self) -> None:
            self.calls = 0

        async def model(self, _request, _messages, _evidence):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "send-1", "name": "send_email", "args": {}}],
                )
            return GroundedAnswer(claims=[], raw_text="Which recipient should receive it?")

        async def authorize_tool_calls(self, _request, calls):
            return list(calls), [], {"send_email": self.tool}

        async def execute_authorized_tools(self, _request, calls, _state):
            executed.extend(str(call["name"]) for call in calls)
            return [], [], []

    rag = RagExecutionGraph(
        runtime=Runtime(),
        grounded_answer_gate=GroundedAnswerGate(min_coverage=0.5),
        settings=SimpleNamespace(agentic_max_iterations=2),
    )

    class OuterState(TypedDict):
        planning_worker_task: NotRequired[Any]
        conversation_id: NotRequired[str]
        user_id: NotRequired[str]
        device_id: NotRequired[str]
        context: NotRequired[dict[str, Any]]
        worker_results: NotRequired[list[Any]]

    parent = StateGraph(OuterState)
    parent.add_node("worker", rag.worker_subgraph)
    parent.add_edge(START, "worker")
    parent.add_edge("worker", END)
    graph = parent.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "gated-rag-worker"}}
    initial = {
        "planning_worker_task": _task(allowed_tool_ids=("internal::send_email",)),
        "conversation_id": "conversation-1",
        "user_id": "user-1",
        "device_id": "device-1",
        "context": {"hitl_policy": {"master_enabled": True, "global_tools": ["send_email"]}},
        "worker_results": [],
    }

    await graph.ainvoke(initial, config=config)
    paused = await graph.aget_state(config)
    assert paused.interrupts
    assert executed == []

    await graph.ainvoke(
        Command(resume=[{"type": "approve", "tool_call_id": "send-1", "task_id": "send-1"}]),
        config=config,
    )
    assert executed == ["send_email"]


async def test_unscoped_rag_worker_call_cannot_reach_approval_or_execution():
    approved: list[str] = []
    executed: list[str] = []

    class Runtime:
        tool = SimpleNamespace(
            name="send_email",
            metadata={"qualified_tool_id": "internal::send_email", "tool_origin": "internal"},
        )

        def __init__(self) -> None:
            self.calls = 0

        async def model(self, _request, _messages, _evidence):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "send-1", "name": "send_email", "args": {}}],
                )
            return GroundedAnswer(claims=[], raw_text="Which recipient should receive it?")

        async def authorize_tool_calls(self, _request, calls):
            return [], list(calls), {"send_email": self.tool}

        async def execute_authorized_tools(self, _request, calls, _state):
            approved.extend(str(call["name"]) for call in calls)
            executed.extend(str(call["name"]) for call in calls)
            return [], [], []

    rag = RagExecutionGraph(
        runtime=Runtime(),
        grounded_answer_gate=GroundedAnswerGate(min_coverage=0.5),
        settings=SimpleNamespace(agentic_max_iterations=2),
    )

    class OuterState(TypedDict):
        planning_worker_task: NotRequired[Any]
        context: NotRequired[dict[str, Any]]
        worker_results: NotRequired[list[Any]]

    parent = StateGraph(OuterState)
    parent.add_node("worker", rag.worker_subgraph)
    parent.add_edge(START, "worker")
    parent.add_edge("worker", END)
    result = await parent.compile(checkpointer=InMemorySaver()).ainvoke(
        {
            "planning_worker_task": _task(allowed_tool_ids=()),
            "context": {"hitl_policy": {"master_enabled": True, "global_tools": ["send_email"]}},
            "worker_results": [],
        },
        config={"configurable": {"thread_id": "unscoped-rag-worker"}},
    )

    assert result["worker_results"][0].status == "completed"
    assert approved == []
    assert executed == []


def test_production_worker_path_has_no_refusal_only_approval_fallback():
    from pathlib import Path

    planning = Path("app/ai/workflow/planning_execution.py").read_text(encoding="utf-8")
    graph = Path("app/ai/workflow/graph_builder.py").read_text(encoding="utf-8")

    assert "rag_worker_requires_nested_parent_graph" in planning
    assert '"planning_rag_worker", workflow.rag_execution_graph.worker_subgraph' in graph
    assert "_run_rag(" not in planning
