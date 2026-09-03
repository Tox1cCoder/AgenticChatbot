"""Production RAG workers use the nested shared graph, never a second loop."""

from __future__ import annotations

import operator
from types import SimpleNamespace
from typing import Annotated, Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from typing_extensions import NotRequired, TypedDict

from app.ai.workflow.planning_execution import WorkerTask
from app.ai.workflow.rag_execution import RagExecutionGraph
from app.services.rag_grounding import GroundedAnswer, GroundedAnswerGate, GroundedClaim


class _Runtime:
    def __init__(self, answer: GroundedAnswer, evidence: dict[str, Any]) -> None:
        self.answer_value = answer
        self.evidence = evidence

    async def answer(self, _request, _evidence):
        return self.answer_value

    async def retrieve(self, _request):
        return self.evidence


def _rag(answer: GroundedAnswer, evidence: dict[str, Any]) -> RagExecutionGraph:
    return RagExecutionGraph(
        runtime=_Runtime(answer, evidence),
        grounded_answer_gate=GroundedAnswerGate(min_coverage=0.5),
        settings=SimpleNamespace(agentic_max_iterations=2),
    )


def _task(task_id: str = "worker-1") -> WorkerTask:
    return WorkerTask(
        dispatch_id="dispatch-1",
        task_id=task_id,
        position=0,
        objective="What was revenue?",
        agent_id="rag_agent",
        allowed_tool_ids=(),
    )


async def test_rag_worker_grounding_runs_inside_the_shared_nested_graph():
    rag = _rag(
        GroundedAnswer(
            claims=[GroundedClaim(text="Revenue rose.", evidence_ids=["E1"])],
            raw_text="Revenue rose.",
        ),
        {
            "records": [
                {
                    "evidence_id": "E1",
                    "document_id": "11111111-1111-1111-1111-111111111111",
                    "filename": "report.pdf",
                    "text": "Revenue rose.",
                }
            ]
        },
    )

    class OuterState(TypedDict):
        planning_worker_task: NotRequired[Any]
        conversation_id: NotRequired[str]
        user_id: NotRequired[str]
        context: NotRequired[dict[str, Any]]
        worker_results: Annotated[list[Any], operator.add]

    parent = StateGraph(OuterState)
    parent.add_node("worker", rag.worker_subgraph)
    parent.add_edge(START, "worker")
    parent.add_edge("worker", END)
    result = await parent.compile(checkpointer=InMemorySaver()).ainvoke(
        {
            "planning_worker_task": _task(),
            "conversation_id": "conversation-1",
            "user_id": "user-1",
            "context": {},
            "worker_results": [],
        },
        config={"configurable": {"thread_id": "worker-grounding"}},
    )

    worker = result["worker_results"][0]
    assert worker.status == "completed"
    assert "Revenue rose." in worker.content
    assert "[E1] \"report.pdf\"" in worker.content
    assert worker.evidence[0]["evidence_id"] == "E1"
    assert worker.evidence[0]["filename"] == "report.pdf"
    assert rag.compile_count == 1


async def test_worker_citation_outside_its_retrieved_evidence_is_not_published():
    rag = _rag(
        GroundedAnswer(
            claims=[GroundedClaim(text="Revenue rose.", evidence_ids=["E9"])],
            raw_text="Revenue rose.",
        ),
        {
            "records": [
                {
                    "evidence_id": "E1",
                    "document_id": "11111111-1111-1111-1111-111111111111",
                    "filename": "report.pdf",
                    "text": "Revenue rose.",
                }
            ]
        },
    )

    class OuterState(TypedDict):
        planning_worker_task: NotRequired[Any]
        worker_results: Annotated[list[Any], operator.add]

    parent = StateGraph(OuterState)
    parent.add_node("worker", rag.worker_subgraph)
    parent.add_edge(START, "worker")
    parent.add_edge("worker", END)
    result = await parent.compile(checkpointer=InMemorySaver()).ainvoke(
        {"planning_worker_task": _task(), "worker_results": []},
        config={"configurable": {"thread_id": "unknown-worker-evidence"}},
    )

    worker = result["worker_results"][0]
    assert "E9" not in worker.content
    assert worker.evidence[0]["evidence_id"] == "E1"


async def test_outer_send_passes_authenticated_scope_to_each_rag_worker():
    seen: list[tuple[str | None, str | None, str]] = []

    class ScopeRuntime(_Runtime):
        async def answer(self, request, _evidence):
            seen.append((request.conversation_id, request.user_id, request.persona or ""))
            return GroundedAnswer(claims=[], raw_text="Which report should I inspect?")

    rag = RagExecutionGraph(
        runtime=ScopeRuntime(GroundedAnswer(), {}),
        grounded_answer_gate=GroundedAnswerGate(min_coverage=0.5),
        settings=SimpleNamespace(agentic_max_iterations=2),
    )

    class OuterState(TypedDict):
        tasks: list[WorkerTask]
        planning_worker_task: NotRequired[Any]
        conversation_id: str
        user_id: str
        persona: str
        context: dict[str, Any]
        worker_results: Annotated[list[Any], operator.add]

    parent = StateGraph(OuterState)
    parent.add_node("fan_out", lambda _state: {})
    parent.add_node("worker", rag.worker_subgraph)
    parent.add_edge(START, "fan_out")
    parent.add_conditional_edges(
        "fan_out",
        lambda state: [
            Send(
                "worker",
                {
                    "planning_worker_task": task,
                    "conversation_id": state["conversation_id"],
                    "user_id": state["user_id"],
                    "persona": state["persona"],
                    "context": state["context"],
                },
            )
            for task in state["tasks"]
        ],
        ["worker"],
    )
    parent.add_edge("worker", END)
    await parent.compile(checkpointer=InMemorySaver()).ainvoke(
        {
            "tasks": [_task("worker-1"), _task("worker-2")],
            "conversation_id": "conversation-1",
            "user_id": "user-1",
            "persona": "analyst",
            "context": {"hitl_policy": {"master_enabled": True}},
            "worker_results": [],
        },
        config={"configurable": {"thread_id": "worker-scope"}},
    )

    assert seen == [
        ("conversation-1", "user-1", "analyst"),
        ("conversation-1", "user-1", "analyst"),
    ]


def test_worker_grounding_has_no_isolated_rag_execution_fallback():
    from pathlib import Path

    graph_source = Path("app/ai/graph.py").read_text(encoding="utf-8")
    planning_source = Path("app/ai/workflow/planning_execution.py").read_text(encoding="utf-8")

    assert "rag_worker_requires_nested_parent_graph" in planning_source
    worker_region = graph_source[graph_source.index("async def _planning_worker_node") :]
    assert "invoke_rag_execution" not in worker_region
