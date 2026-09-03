"""One shared RAG execution graph, with grounding that is never optional.

Top-level RAG and Planning RAG workers must be the *same* graph: two
implementations were how one path could quietly skip validation. Grounding runs
for every result, including a retrieval that found nothing — an answer with no
evidence may ask for clarification, but it may not claim a source.
"""

from __future__ import annotations

import operator
from types import SimpleNamespace
from typing import Annotated, Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send
from typing_extensions import NotRequired, TypedDict

from app.ai.workflow.contracts import ResponseOutcome
from app.ai.workflow.planning_execution import WorkerTask
from app.ai.workflow.rag_execution import (
    EvidenceIdAllocator,
    RagAgentExecutionRuntime,
    RagExecutionGraph,
    RagExecutionRequest,
    RagExecutionResult,
    RagExecutionState,
    RagGroundingReport,
    merge_turn_evidence,
)
from app.services.rag_grounding import GroundedAnswer, GroundedAnswerGate, GroundedClaim


def _gate(min_coverage: float = 0.5) -> GroundedAnswerGate:
    return GroundedAnswerGate(min_coverage=min_coverage)


def _evidence_payload(*evidence_ids: str) -> dict:
    return {
        "records": [
            {
                "evidence_id": evidence_id,
                "document_id": "11111111-1111-1111-1111-111111111111",
                "filename": "manual.pdf",
                "text": f"content for {evidence_id}",
            }
            for evidence_id in evidence_ids
        ]
    }


def _answer(*evidence_ids: str, text: str = "The answer is 42.") -> GroundedAnswer:
    return GroundedAnswer(
        claims=[GroundedClaim(text=text, evidence_ids=list(evidence_ids))],
        raw_text=text,
    )


def _request(**overrides) -> RagExecutionRequest:
    payload = {
        "objective": "what does the manual say?",
        "conversation_id": "conversation-1",
        "user_id": "user-1",
        "device_id": "device-1",
        "model_request": None,
        "history": [],
        "mode": "public",
    }
    payload.update(overrides)
    return RagExecutionRequest(**payload)


class ScriptedRagRuntime:
    """Deterministic stand-in for the model/tool half of the RAG graph."""

    def __init__(self, *, answers, evidence=None, regenerations=None):
        self._answers = list(answers)
        self._regenerations = list(regenerations or [])
        self.evidence = evidence or {}
        self.final_answer_calls = 0
        self.regeneration_calls = 0

    async def answer(self, request, evidence):
        self.final_answer_calls += 1
        return self._answers[min(self.final_answer_calls, len(self._answers)) - 1]

    async def regenerate(self, *, reason_codes):
        self.regeneration_calls += 1
        if not self._regenerations:
            return None
        return self._regenerations[min(self.regeneration_calls, len(self._regenerations)) - 1]

    async def retrieve(self, request):
        return self.evidence


def _graph(runtime, gate=None, **overrides):
    payload = {
        "runtime": runtime,
        "grounded_answer_gate": gate or _gate(),
        "settings": SimpleNamespace(
            rag_evidence_max_tokens=0,
            enable_citation_verification=True,
        ),
    }
    payload.update(overrides)
    return RagExecutionGraph(**payload)


async def _invoke_nested(
    graph: RagExecutionGraph,
    request: RagExecutionRequest,
    *,
    context: dict[str, Any] | None = None,
    thread_id: str = "rag-execution-test",
) -> RagExecutionResult:
    """Test-only parent harness: RAG is never invoked as a root graph."""
    messages = [message for message in request.history if isinstance(message, BaseMessage)]
    messages.append(HumanMessage(content=request.objective))
    parent = StateGraph(RagExecutionState)
    parent.add_node("rag_execution", graph.compiled)
    parent.add_edge(START, "rag_execution")
    parent.add_edge("rag_execution", END)
    state = await parent.compile(checkpointer=InMemorySaver()).ainvoke(
        {
            "rag_request": request.model_dump(mode="python"),
            "rag_messages": messages,
            "rag_runtime_context": {"context": dict(context or {})},
            "rag_regeneration_count": 0,
            "rag_retrieved": False,
            "rag_tool_rounds": 0,
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    result = state.get("rag_result")
    assert isinstance(result, RagExecutionResult)
    return result


# ----------------------------------------------------------------------
# one shared compiled graph
# ----------------------------------------------------------------------


async def test_public_and_worker_reuse_one_compiled_graph():
    runtime = ScriptedRagRuntime(answers=[_answer("E1")], evidence=_evidence_payload("E1"))
    graph = _graph(runtime)

    public = await _invoke_nested(graph, _request(mode="public"))
    worker = await _invoke_nested(graph, _request(mode="worker"), thread_id="worker")

    assert isinstance(public, RagExecutionResult)
    assert isinstance(worker, RagExecutionResult)
    assert graph.compile_count == 1


async def test_worker_and_public_enforce_the_same_evidence_budget():
    runtime = ScriptedRagRuntime(answers=[_answer("E1")], evidence=_evidence_payload("E1"))
    graph = _graph(runtime)

    public = await _invoke_nested(graph, _request(mode="public"))
    worker = await _invoke_nested(graph, _request(mode="worker"), thread_id="worker")

    assert public.grounding.validated is worker.grounding.validated is True
    assert public.evidence_ids == worker.evidence_ids == ("E1",)


# ----------------------------------------------------------------------
# grounding is mandatory
# ----------------------------------------------------------------------


async def test_a_grounded_answer_is_accepted():
    runtime = ScriptedRagRuntime(answers=[_answer("E1")], evidence=_evidence_payload("E1"))
    result = await _invoke_nested(_graph(runtime), _request())

    assert result.abstained is False
    assert result.grounding.outcome == "accepted"
    assert result.grounding.validated is True
    assert result.grounding.regeneration_count == 0


async def test_invalid_grounding_regenerates_once_then_abstains():
    """A second invalid draft is never published as an unsupported answer."""
    runtime = ScriptedRagRuntime(
        answers=[_answer("E99")],
        regenerations=[_answer("E404")],
        evidence=_evidence_payload("E1"),
    )
    result = await _invoke_nested(_graph(runtime), _request())

    assert result.abstained is True
    assert result.grounding.regeneration_count == 1
    assert runtime.regeneration_calls == 1
    assert result.grounding.outcome == "abstained"
    assert "unknown_evidence_id" in result.grounding.reason_codes


async def test_unknown_evidence_id_never_reaches_the_public_result():
    runtime = ScriptedRagRuntime(answers=[_answer("E404")], evidence=_evidence_payload("E1"))
    result = await _invoke_nested(_graph(runtime), _request())

    assert "E404" not in result.content
    assert "E404" not in result.evidence_ids


async def test_no_evidence_still_runs_grounding_and_cannot_claim_sources():
    """With nothing retrieved, every citation is unresolvable — so none render.

    The invariant is unchanged; only its enforcement moved. It is no longer
    "replace the answer", it is "a citation to nothing is not a citation".
    """
    runtime = ScriptedRagRuntime(answers=[_answer("E1")], evidence={})
    result = await _invoke_nested(_graph(runtime), _request())

    assert result.grounding.validated is True
    assert result.evidence_ids == ()
    assert "[E1]" not in result.content
    assert "E1" not in result.content


async def test_a_zero_evidence_clarification_is_allowed_through():
    clarification = GroundedAnswer(claims=[], raw_text="Which document should I look in?")
    runtime = ScriptedRagRuntime(answers=[clarification], evidence={})
    result = await _invoke_nested(_graph(runtime), _request())

    assert result.abstained is False
    assert result.grounding.outcome == "clarification"
    assert result.grounding.validated is True
    assert "Which document" in result.content


async def test_grounding_never_reports_a_shadow_outcome():
    runtime = ScriptedRagRuntime(answers=[_answer("E1")], evidence=_evidence_payload("E1"))
    result = await _invoke_nested(_graph(runtime), _request())

    assert result.grounding.outcome in {
        "accepted",
        "regenerated",
        "clarification",
        "abstained",
    }
    assert "shadow" not in result.grounding.outcome


def test_no_shadow_only_rollout_branch_remains():
    import pathlib

    source = pathlib.Path("app/ai/workflow/rag_execution.py").read_text(encoding="utf-8")
    assert "rag_grounded_answer_gate_enabled" not in source
    assert '"shadow"' not in source


def test_production_rag_exposes_only_checkpointed_child_graphs():
    """Root invocation and generic ToolNode execution are forbidden cutovers."""
    import pathlib

    source = pathlib.Path("app/ai/workflow/rag_execution.py").read_text(encoding="utf-8")
    assert "RagExecutionGraphFactory" not in source
    assert "ToolNode(" not in source
    assert "async def ainvoke(" not in source
    assert "graph.compile(checkpointer=True)" in source


# ----------------------------------------------------------------------
# server-owned evidence identity
# ----------------------------------------------------------------------


def test_evidence_ids_come_from_one_per_run_allocator():
    allocator = EvidenceIdAllocator()
    assert [allocator.allocate() for _ in range(3)] == ["E1", "E2", "E3"]

    fresh = EvidenceIdAllocator()
    assert fresh.allocate() == "E1"


def test_allocator_refuses_to_reissue_an_id():
    allocator = EvidenceIdAllocator()
    allocator.allocate()
    with pytest.raises(ValueError):
        allocator.claim("E1")


def test_duplicate_evidence_ids_are_dropped_not_silently_first_wins():
    """An ambiguous id cannot be validated, so neither record survives.

    Keeping the first would make a citation mean whichever record happened to
    merge first — exactly the silent wrong-source failure grounding exists to
    prevent.
    """
    merged, ambiguous = merge_turn_evidence(
        [
            {
                "records": [
                    {
                        "evidence_id": "E1",
                        "document_id": "11111111-1111-1111-1111-111111111111",
                        "filename": "a.pdf",
                        "text": "first",
                    }
                ]
            },
            {
                "records": [
                    {
                        "evidence_id": "E1",
                        "document_id": "22222222-2222-2222-2222-222222222222",
                        "filename": "b.pdf",
                        "text": "second",
                    }
                ]
            },
        ]
    )
    assert ambiguous >= 1
    assert "E1" not in merged.evidence_ids


async def test_ambiguous_evidence_fails_validation_rather_than_picking_one():
    runtime = ScriptedRagRuntime(
        answers=[_answer("E1")],
        evidence={
            "records": [
                {
                    "evidence_id": "E1",
                    "document_id": "11111111-1111-1111-1111-111111111111",
                    "filename": "a.pdf",
                    "text": "first",
                },
                {
                    "evidence_id": "E1",
                    "document_id": "22222222-2222-2222-2222-222222222222",
                    "filename": "b.pdf",
                    "text": "second",
                },
            ]
        },
    )
    result = await _invoke_nested(_graph(runtime), _request())
    assert result.grounding.ambiguous_evidence_id_count >= 1


# ----------------------------------------------------------------------
# result shape
# ----------------------------------------------------------------------


async def test_result_carries_server_owned_provenance():
    runtime = ScriptedRagRuntime(answers=[_answer("E1")], evidence=_evidence_payload("E1"))
    result = await _invoke_nested(_graph(runtime), _request())

    assert result.evidence_ids == ("E1",)
    assert result.grounding.claim_count == 1
    assert result.grounding.cited_claim_count == 1


async def test_result_packages_server_produced_artifacts_and_images():
    payload = _evidence_payload("E1")
    payload["artifacts"] = [{"tool_call_id": "search-1", "tool": "search_documents"}]
    payload["images"] = [{"image_id": "image-1", "mime_type": "image/png"}]
    runtime = ScriptedRagRuntime(answers=[_answer("E1")], evidence=payload)

    result = await _invoke_nested(_graph(runtime), _request())

    assert result.evidence[0]["evidence_id"] == "E1"
    assert result.evidence[0]["filename"] == "manual.pdf"
    assert result.artifacts == ({"tool_call_id": "search-1", "tool": "search_documents"},)
    assert result.images == ({"image_id": "image-1", "mime_type": "image/png"},)


async def test_worker_rejects_rag_tool_calls_outside_its_scope():
    executed: list[str] = []

    class ToolCallingRuntime:
        tools = [
            SimpleNamespace(
                name="delete_records",
                metadata={"qualified_tool_id": "records::delete_records"},
            )
        ]

        def __init__(self) -> None:
            self.model_calls = 0

        async def model(self, request, messages, evidence):
            self.model_calls += 1
            if self.model_calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "call-1", "name": "delete_records", "args": {}}],
                )
            return GroundedAnswer(claims=[], raw_text="Which record should I inspect?")

        async def execute_tools(self, request, tool_calls, state):
            executed.extend(call["name"] for call in tool_calls)
            return [], [], []

        async def authorize_tool_calls(self, request, tool_calls):
            return [], list(tool_calls), {"delete_records": self.tools[0]}

        async def execute_authorized_tools(self, request, tool_calls, state):
            return await self.execute_tools(request, tool_calls, state)

    result = await _invoke_nested(_graph(ToolCallingRuntime()),
        _request(mode="worker", allowed_tool_ids=())
    )

    assert result.grounding.outcome == "clarification"
    assert executed == []


async def test_gated_rag_tool_interrupts_before_the_batch_executes():
    """The nested child must use the same approval payload/resume flow as tools."""
    executed: list[str] = []

    class GatedRuntime:
        tools = [SimpleNamespace(name="mutate_records", metadata={})]

        def __init__(self) -> None:
            self.calls = 0

        async def model(self, request, messages, evidence):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "mutate-1", "name": "mutate_records", "args": {}}],
                )
            return GroundedAnswer(claims=[], raw_text="Which record should I inspect?")

        async def execute_tools(self, request, tool_calls, state):
            executed.extend(call["name"] for call in tool_calls)
            return [], [], []

        async def authorize_tool_calls(self, request, tool_calls):
            return list(tool_calls), [], {"mutate_records": self.tools[0]}

        async def execute_authorized_tools(self, request, tool_calls, state):
            return await self.execute_tools(request, tool_calls, state)

    rag = _graph(GatedRuntime())
    parent = StateGraph(RagExecutionState)
    parent.add_node("rag_execution", rag.compiled)
    parent.add_edge(START, "rag_execution")
    parent.add_edge("rag_execution", END)
    graph = parent.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "gated-rag"}}
    initial = {
        "rag_request": _request().model_dump(mode="python"),
        "rag_messages": [],
        "rag_runtime_context": {
            "context": {"hitl_policy": {"master_enabled": True, "global_tools": ["mutate_records"]}}
        },
        "rag_regeneration_count": 0,
        "rag_retrieved": False,
        "rag_tool_rounds": 0,
    }

    await graph.ainvoke(initial, config=config)
    paused = await graph.aget_state(config)
    assert paused.interrupts
    assert executed == []

    await graph.ainvoke(
        Command(resume=[{"type": "approve", "tool_call_id": "mutate-1", "task_id": "mutate-1"}]),
        config=config,
    )
    assert executed == ["mutate_records"]


async def test_parallel_rag_workers_return_only_private_worker_results_to_the_outer_graph():
    class Runtime:
        async def answer(self, request, evidence):
            return GroundedAnswer(claims=[], raw_text=f"done: {request.objective}")

    class OuterState(TypedDict):
        tasks: list[Any]
        planning_worker_task: NotRequired[Any]
        conversation_id: NotRequired[str]
        user_id: NotRequired[str]
        context: NotRequired[dict]
        worker_results: Annotated[list[Any], operator.add]

    rag = _graph(Runtime())
    first = WorkerTask(
        dispatch_id="dispatch-1",
        task_id="one",
        position=0,
        objective="one",
        agent_id="rag_agent",
        model_request=None,
        allowed_tool_ids=(),
    )
    second = WorkerTask(
        dispatch_id="dispatch-1",
        task_id="two",
        position=1,
        objective="two",
        agent_id="rag_agent",
        model_request=None,
        allowed_tool_ids=(),
    )
    outer = StateGraph(OuterState)
    outer.add_node("fan_out", lambda _state: {})
    outer.add_node("rag_worker", rag.worker_subgraph)
    outer.add_edge(START, "fan_out")
    outer.add_conditional_edges(
        "fan_out",
        lambda state: [
            Send(
                "rag_worker",
                {
                    "planning_worker_task": task,
                    "conversation_id": state["conversation_id"],
                    "user_id": state["user_id"],
                    "context": state["context"],
                },
            )
            for task in state["tasks"]
        ],
        ["rag_worker"],
    )
    outer.add_edge("rag_worker", END)

    result = await outer.compile(checkpointer=InMemorySaver()).ainvoke(
        {
            "tasks": [first, second],
            "conversation_id": "conversation-1",
            "user_id": "user-1",
            "context": {},
            "worker_results": [],
        },
        config={"configurable": {"thread_id": "parallel-rag-workers"}},
    )

    assert [worker.task_id for worker in result["worker_results"]] == ["one", "two"]


async def test_rag_adapter_resolves_lazily_loaded_tools_for_the_shared_graph():
    """Construction precedes RAG tool discovery, but execution must not fail closed."""
    executed: list[str] = []

    @tool
    def inspect_record() -> str:
        """Inspect a record."""
        executed.append("inspect_record")
        return "inspected"

    class LazyRagAgent:
        def __init__(self) -> None:
            self.tools = []
            self.settings = SimpleNamespace(agentic_rag_max_images=6)
            self.calls = 0

        async def _init_tools(self) -> None:
            self.tools = [inspect_record]

        async def process_message(self, _message, _conversation_id):
            self.calls += 1
            if self.calls == 1:
                from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole

                return AgentResponse(
                    agent_type=AgentType.RAG,
                    agent_id="rag_agent",
                    message=AgentMessage(
                        role=MessageRole.ASSISTANT,
                        content="",
                        tool_calls=[{"id": "call-1", "name": "inspect_record", "args": {}}],
                    ),
                )
            from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole

            return AgentResponse(
                agent_type=AgentType.RAG,
                agent_id="rag_agent",
                message=AgentMessage(
                    role=MessageRole.ASSISTANT,
                    content="Which record should I inspect?",
                ),
            )

    graph = _graph(RagAgentExecutionRuntime(LazyRagAgent()))
    result = await _invoke_nested(
        graph,
        _request(mode="worker", allowed_tool_ids=("internal::inspect_record",))
    )

    assert graph.compile_count == 1
    assert executed == ["inspect_record"]
    assert result.grounding.outcome == "clarification"


async def test_rag_tool_loop_stops_at_its_server_owned_round_limit():
    class EndlessToolRuntime:
        tools = [SimpleNamespace(name="inspect", metadata={})]

        async def model(self, request, messages, evidence):
            return AIMessage(
                content="",
                tool_calls=[{"id": f"call-{len(messages)}", "name": "inspect", "args": {}}],
            )

        async def execute_tools(self, request, tool_calls, state):
            return [], [], []

        async def authorize_tool_calls(self, request, tool_calls):
            return list(tool_calls), [], {"inspect": self.tools[0]}

        async def execute_authorized_tools(self, request, tool_calls, state):
            return await self.execute_tools(request, tool_calls, state)

    graph = _graph(
        EndlessToolRuntime(),
        settings=SimpleNamespace(
            rag_evidence_max_tokens=0,
            enable_citation_verification=True,
            agentic_max_iterations=2,
        ),
    )
    result = await _invoke_nested(
        graph, _request(mode="worker", allowed_tool_ids=("internal::inspect",))
    )

    assert result.grounding.validated is True


async def test_top_level_rag_prepares_then_publishes_the_nested_graph_result():
    from langchain_core.messages import HumanMessage

    from app.ai.graph import MultiAgentWorkflow

    workflow = MultiAgentWorkflow.__new__(MultiAgentWorkflow)
    state = {
        "messages": [HumanMessage(content="What does the manual say?")],
        "conversation_id": "conversation-1",
        "user_id": "user-1",
        "device_id": "device-1",
        "model_request": {"provider": "test"},
        "attachments": [{"attachment_id": "attachment-1"}],
    }

    prepared = await workflow._prepare_rag_execution(state)
    state.update(prepared)
    state["rag_result"] = RagExecutionResult(
        content="Grounded answer [E1].",
        abstained=False,
        grounding=RagGroundingReport(validated=True, outcome="accepted"),
        evidence_ids=("E1",),
        evidence=({"evidence_id": "E1"},),
        artifacts=({"tool_call_id": "search-1", "tool": "search_documents"},),
        images=({"image_id": "image-1"},),
    )
    outcome = await workflow._publish_rag_execution(state)

    assert isinstance(outcome, ResponseOutcome)
    assert outcome.response.message.content == "Grounded answer [E1]."
    assert outcome.provenance.evidence == ({"evidence_id": "E1"},)
    assert outcome.provenance.artifacts == (
        {"tool_call_id": "search-1", "tool": "search_documents"},
    )
    assert outcome.provenance.images == ({"image_id": "image-1"},)
    assert prepared["rag_request"]["objective"] == "What does the manual say?"
    assert prepared["rag_runtime_context"]["conversation_id"] == "conversation-1"


async def test_worker_mode_result_is_private():
    runtime = ScriptedRagRuntime(answers=[_answer("E1")], evidence=_evidence_payload("E1"))
    result = await _invoke_nested(_graph(runtime), _request(mode="worker"))

    assert result.mode == "worker"
    assert "public_messages" not in RagExecutionResult.model_fields
