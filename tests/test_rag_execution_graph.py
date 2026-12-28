"""One shared RAG execution graph, with grounding that is never optional.

Top-level RAG and Planning RAG workers must be the *same* compiled graph: two
implementations were how one path could quietly skip validation. The model
drives retrieval — it calls the document tools, reads the results, and calls
again until it is ready to answer — so evidence arrives through the tool loop
rather than from a single retrieval the graph performs up front.

Grounding runs for every result, including a retrieval that found nothing. An
answer with no evidence may ask for clarification, but it may not claim a
source. Validation records findings and never regenerates or abstains: a draft
that can be replaced wholesale cannot be streamed.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import NotRequired, TypedDict

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import START, StateGraph

from app.ai.checkpoint import _build_checkpoint_serializer
from app.ai.workflow.execution_budget import OUT_OF_CALLS_TEXT, WorkerAllowance
from app.ai.workflow.rag_execution import (
    EvidenceIdAllocator,
    ProductionRagRuntime,
    RagExecutionGraph,
    RagExecutionRequest,
    RagExecutionResult,
    RagInvocationScope,
    RagModelTurn,
    RagToolOutcome,
    merge_turn_evidence,
)
from app.core.turn_budget import charge_model_attempt, spending
from app.services.rag_grounding import GroundedAnswer, GroundedAnswerGate, GroundedClaim
from tests.turn_budget_support import Account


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


def _search_call(call_id: str = "call-1") -> dict:
    return {
        "name": "search_documents",
        "id": call_id,
        "args": {"action": "search_chunks", "query": "what does the manual say?"},
    }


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
    """Deterministic stand-in for the model/tool half of the RAG graph.

    ``turns`` is the script the model follows. A turn carrying tool calls sends
    the graph through ``rag_tools``; a turn carrying an answer sends it to
    validation.
    """

    def __init__(self, *, turns, evidence=None, tool_error=None, artifacts=(), images=()):
        self._turns = list(turns)
        self.evidence = evidence or {}
        self._tool_error = tool_error
        self._artifacts = tuple(artifacts)
        self._images = tuple(images)
        self.model_calls = 0
        self.tool_calls_executed: list[dict] = []
        self.seen_evidence_ids: list[tuple[str, ...]] = []
        self.seen_scopes: list[object] = []
        self.regeneration_calls = 0
        self.force_final_flags: list[bool] = []

    async def model_turn(self, request, *, messages, evidence, scope=None, force_final=False):
        self.model_calls += 1
        self.seen_scopes.append(scope)
        self.force_final_flags.append(bool(force_final))
        records = getattr(evidence, "records", ()) or ()
        self.seen_evidence_ids.append(tuple(record.evidence_id for record in records))
        # Index by this run's own turn count, not a cumulative counter, so the
        # script replays identically for every invocation of a shared graph.
        turn = sum(1 for message in messages if getattr(message, "type", None) == "ai")
        return self._turns[min(turn, len(self._turns) - 1)]

    async def execute_tools(self, request, *, tool_calls, iteration, scope=None):
        if self._tool_error is not None:
            raise self._tool_error
        self.tool_calls_executed.extend(tool_calls)
        return RagToolOutcome(
            tool_messages=tuple(
                ToolMessage(content="retrieved", tool_call_id=str(call.get("id") or ""))
                for call in tool_calls
            ),
            evidence_payloads=(self.evidence,) if self.evidence else (),
            artifacts=self._artifacts,
            images=self._images,
        )


def _graph(runtime, gate=None, **overrides) -> RagExecutionGraph:
    payload = {
        "runtime": runtime,
        "grounded_answer_gate": gate or _gate(),
        "settings": SimpleNamespace(
            rag_evidence_max_tokens=0,
            rag_max_tool_iterations=8,
        ),
    }
    payload.update(overrides)
    return RagExecutionGraph(**payload)


def _retrieve_then_answer(*evidence_ids: str, text: str = "The answer is 42.") -> list:
    """The ordinary shape: one retrieval round, then a grounded answer."""
    return [
        RagModelTurn(tool_calls=(_search_call(),)),
        RagModelTurn(text=text, answer=_answer(*evidence_ids, text=text)),
    ]


async def test_production_rag_worker_tags_its_model_run_for_stream_attribution():
    captured = {}

    class CapturingRagAgent:
        async def process_message(self, message, conversation_id):
            captured["message"] = message
            captured["conversation_id"] = conversation_id
            return SimpleNamespace(
                message=SimpleNamespace(tool_calls=[_search_call()], content=""),
                metadata={},
            )

    runtime = ProductionRagRuntime(
        rag_agent=CapturingRagAgent(),
        agent_lookup=lambda _name: None,
        settings=SimpleNamespace(),
    )

    await runtime.model_turn(
        _request(mode="worker", dispatch_id="dispatch-1", task_id="task-1"),
        messages=(),
        evidence=None,
    )

    run_config = captured["message"].metadata["run_config"]
    assert run_config["tags"] == ["specialist:rag_agent", "internal", "planning_subagent"]
    assert run_config["metadata"] == {
        "purpose": "planning_subagent",
        "subagent_dispatch_id": "dispatch-1",
        "subagent_task_id": "task-1",
        "subagent_agent": "rag_agent",
    }


async def test_rag_parent_context_reaches_model_question_as_untrusted_input():
    from langchain_core.messages import HumanMessage

    from app.ai.agents.rag_agent import RAGAgent
    from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole

    captured = {}
    agent = object.__new__(RAGAgent)
    agent.tools = []
    agent._build_skills_suffix = lambda **_kwargs: ""
    agent._get_tools_for_binding = lambda **_kwargs: []

    async def init_tools():
        pass

    agent._init_tools = init_tools
    agent._resolve_runtime_model_config = lambda *_args, **_kwargs: SimpleNamespace(
        provider="gemini", capabilities={"supports_vision": True},
        fallback_config=None, warnings=[],
    )

    async def model_boundary(**kwargs):
        captured["messages"] = kwargs["messages"]
        return AgentResponse(
            agent_type=AgentType.RAG, agent_id="rag_agent",
            message=AgentMessage(
                role=MessageRole.ASSISTANT, content="", tool_calls=[_search_call()],
            ),
            metadata={},
        )

    agent._invoke_agentic_rag_model = model_boundary

    runtime = ProductionRagRuntime(
        rag_agent=agent, agent_lookup=lambda _name: None, settings=SimpleNamespace(),
    )
    prior_result = ToolMessage(content="Found the handbook", tool_call_id="earlier-call")
    await runtime.model_turn(
        _request(mode="worker", parent_context={"todos": [{"content": "Review widget docs"}]}),
        messages=(prior_result,), evidence=None,
    )

    model_inputs = captured["messages"]
    context_inputs = [
        message for message in model_inputs if "Review widget docs" in message.content
    ]
    assert len(context_inputs) == 1
    assert isinstance(context_inputs[0], HumanMessage)
    assert "BEGIN UNTRUSTED PARENT CONTEXT" in context_inputs[0].content
    assert "END UNTRUSTED PARENT CONTEXT" in context_inputs[0].content
    assert "what does the manual say?" in context_inputs[0].content
    assert model_inputs[-1] == prior_result


# ----------------------------------------------------------------------
# one compiled graph
# ----------------------------------------------------------------------


def test_the_topology_is_compiled_exactly_once():
    graph = _graph(ScriptedRagRuntime(turns=_retrieve_then_answer("E1")))
    assert graph.compile_count == 1


async def test_repeated_invocations_do_not_recompile():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime)

    await graph.ainvoke(_request(mode="public"))
    await graph.ainvoke(_request(mode="worker"))

    assert graph.compile_count == 1


async def test_top_level_and_worker_share_one_graph_object():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime)

    public = await graph.ainvoke(_request(mode="public"))
    worker = await graph.ainvoke(_request(mode="worker", dispatch_id="d1", task_id="t1"))

    assert isinstance(public, RagExecutionResult)
    assert isinstance(worker, RagExecutionResult)
    assert worker.dispatch_id == "d1"
    assert worker.task_id == "t1"


async def test_worker_and_public_enforce_the_same_evidence_budget():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime)

    public = await graph.ainvoke(_request(mode="public"))
    worker = await graph.ainvoke(_request(mode="worker"))

    assert public.grounding.validated is worker.grounding.validated is True
    assert public.evidence_ids == worker.evidence_ids == ("E1",)


async def test_each_invocation_gets_its_own_evidence_allocator():
    """A shared allocator would let one caller's ``E1`` resolve to another's."""
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime)

    await graph.ainvoke(_request())
    await graph.ainvoke(_request())

    allocators = {id(scope.allocator) for scope in runtime.seen_scopes if scope is not None}
    assert len(allocators) == 2


# ----------------------------------------------------------------------
# the model drives retrieval
# ----------------------------------------------------------------------


async def test_the_model_calls_the_document_tools_itself():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    result = await _graph(runtime).ainvoke(_request())

    assert [call["name"] for call in runtime.tool_calls_executed] == ["search_documents"]
    assert runtime.model_calls == 2
    assert result.evidence_ids == ("E1",)


async def test_the_second_model_turn_sees_what_the_first_retrieved():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    await _graph(runtime).ainvoke(_request())

    assert runtime.seen_evidence_ids == [(), ("E1",)]


async def test_a_turn_with_tool_calls_is_never_grounded_as_an_answer():
    """Grounding a tool-calling turn would validate a message with no answer."""
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    result = await _graph(runtime).ainvoke(_request())

    assert result.grounding.tool_iterations == 1
    assert result.content


async def test_an_answer_without_any_tool_call_still_reaches_validation():
    runtime = ScriptedRagRuntime(turns=[RagModelTurn(text="No documents.", answer=_answer())])
    result = await _graph(runtime).ainvoke(_request())

    assert runtime.tool_calls_executed == []
    assert result.grounding.validated is True
    assert result.grounding.tool_iterations == 0


async def test_the_tool_loop_has_a_backstop_ceiling():
    """An always-retrieving model is forced to validation rather than looping."""
    runtime = ScriptedRagRuntime(
        turns=[RagModelTurn(tool_calls=(_search_call(),))], evidence=_evidence_payload("E1")
    )
    graph = _graph(
        runtime,
        settings=SimpleNamespace(
            rag_evidence_max_tokens=0,
            rag_max_tool_iterations=2,
        ),
    )

    result = await graph.ainvoke(_request())

    assert result.grounding.tool_iterations == 2
    assert result.grounding.validated is True


async def test_control_flow_exceptions_cross_the_tool_node_unchanged():
    """An approval pause is not a tool error, so nothing normalizes it."""
    runtime = ScriptedRagRuntime(
        turns=[RagModelTurn(tool_calls=(_search_call(),))],
        tool_error=GraphBubbleUp("paused for approval"),
    )
    with pytest.raises(GraphBubbleUp):
        await _graph(runtime).ainvoke(_request())


# ----------------------------------------------------------------------
# grounding is mandatory
# ----------------------------------------------------------------------


async def test_a_grounded_answer_is_accepted():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    result = await _graph(runtime).ainvoke(_request())

    assert result.abstained is False
    assert result.grounding.outcome == "accepted"
    assert result.grounding.validated is True
    assert result.grounding.regeneration_count == 0


async def test_invalid_citations_are_recorded_without_a_second_generation():
    """An unresolvable id is a finding, not grounds for regenerating the turn.

    The reader is protected where the citation renders, so there is no second
    model call and no draft to discard.
    """
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E99"), evidence=_evidence_payload("E1")
    )
    result = await _graph(runtime).ainvoke(_request())

    assert result.abstained is False
    assert result.grounding.regeneration_count == 0
    assert runtime.regeneration_calls == 0
    assert result.grounding.outcome == "accepted_with_findings"
    assert "unknown_evidence_id" in result.grounding.reason_codes


async def test_unknown_evidence_id_never_reaches_the_public_result():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E404"), evidence=_evidence_payload("E1")
    )
    result = await _graph(runtime).ainvoke(_request())

    assert "E404" not in result.content
    assert "E404" not in result.evidence_ids


async def test_no_evidence_still_runs_grounding_and_cannot_claim_sources():
    """With nothing retrieved, every citation is unresolvable — so none render.

    The invariant is unchanged; only its enforcement moved. It is no longer
    "replace the answer", it is "a citation to nothing is not a citation".
    """
    runtime = ScriptedRagRuntime(turns=_retrieve_then_answer("E1"), evidence={})
    result = await _graph(runtime).ainvoke(_request())

    assert result.grounding.validated is True
    assert result.evidence_ids == ()
    assert "[E1]" not in result.content
    assert "E1" not in result.content


async def test_a_zero_evidence_clarification_is_allowed_through():
    clarification = GroundedAnswer(claims=[], raw_text="Which document should I look in?")
    runtime = ScriptedRagRuntime(
        turns=[RagModelTurn(text=clarification.raw_text, answer=clarification)], evidence={}
    )
    result = await _graph(runtime).ainvoke(_request())

    assert result.abstained is False
    assert result.grounding.outcome == "clarification"
    assert result.grounding.validated is True
    assert "Which document" in result.content


async def test_grounding_never_reports_a_shadow_outcome():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    result = await _graph(runtime).ainvoke(_request())

    assert result.grounding.outcome in {"accepted", "accepted_with_findings", "clarification"}
    assert "shadow" not in result.grounding.outcome


def test_no_rollout_branch_or_regeneration_node_remains():
    import pathlib

    source = pathlib.Path("app/ai/workflow/rag_execution.py").read_text(encoding="utf-8")
    assert "rag_grounded_answer_gate_enabled" not in source
    assert '"shadow"' not in source
    assert "regenerate_grounded" not in source
    assert 'add_node("regenerate' not in source


def test_the_required_nodes_and_only_those_are_registered():
    graph = _graph(ScriptedRagRuntime(turns=_retrieve_then_answer("E1")))
    nodes = set(graph._compiled.get_graph().nodes) - {"__start__", "__end__"}

    assert nodes == {
        "rag_model",
        "rag_tools",
        "collect_rag_outputs",
        "validate_grounding",
        "package_rag_result",
    }


# ----------------------------------------------------------------------
# server-owned evidence identity
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reads_and_searches_share_citable_evidence_across_tool_rounds():
    from unittest.mock import AsyncMock
    from uuid import uuid4

    first, second = str(uuid4()), str(uuid4())
    chunk = {"chunk_index": 0, "content": "The gate opens at noon.", "filename": "hours.txt"}
    agent = SimpleNamespace(
        get_document_chunk_window=AsyncMock(return_value={"chunks": [chunk]}),
        _search=AsyncMock(
            return_value=[
                {"document_id": second, "content": "Bring a permit.", "filename": "rules.txt"}
            ]
        ),
        _fetch_images_for_chunks=AsyncMock(return_value=[]),
    )
    runtime = ProductionRagRuntime(rag_agent=agent, agent_lookup=None, settings=None)
    request = _request()
    scope = RagInvocationScope(
        request, turn_metadata={"request_budget": {"evidence_token_allowance": 4096}}
    )
    read = _search_call("read")
    read["args"] = {"action": "read_document", "document_id": first}
    payloads = []
    for index, call in enumerate([read, _search_call("search")], start=1):
        outcome = await runtime.execute_tools(
            request, tool_calls=[call], iteration=index, scope=scope
        )
        assert f"BEGIN UNTRUSTED EVIDENCE E{index}" in outcome.tool_messages[0].content
        payloads.extend(outcome.evidence_payloads)
    pack, collisions = merge_turn_evidence(payloads)
    assert collisions == 0
    assert [(record.evidence_id, record.filename) for record in pack.records] == [
        ("E1", "hours.txt"),
        ("E2", "rules.txt"),
    ]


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
        turns=_retrieve_then_answer("E1"),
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
    result = await _graph(runtime).ainvoke(_request())
    assert result.grounding.ambiguous_evidence_id_count >= 1


# ----------------------------------------------------------------------
# result shape
# ----------------------------------------------------------------------


async def test_result_carries_server_owned_provenance():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"),
        evidence=_evidence_payload("E1"),
        artifacts=({"tool_call_id": "call-1", "kind": "rag_search"},),
        images=({"image_id": "img-1"},),
    )
    result = await _graph(runtime).ainvoke(_request())

    assert result.evidence_ids == ("E1",)
    assert result.grounding.claim_count == 1
    assert result.grounding.cited_claim_count == 1
    assert result.artifacts == ({"tool_call_id": "call-1", "kind": "rag_search"},)
    assert result.images == ({"image_id": "img-1"},)
    assert [record["evidence_id"] for record in result.evidence] == ["E1"]


async def test_worker_mode_result_is_private():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    result = await _graph(runtime).ainvoke(_request(mode="worker"))

    assert result.mode == "worker"
    assert "public_messages" not in RagExecutionResult.model_fields


# ----------------------------------------------------------------------
# execution budget
# ----------------------------------------------------------------------


def _budget_settings(**overrides) -> SimpleNamespace:
    values = {
        "rag_evidence_max_tokens": 0,
        "rag_max_tool_iterations": 8,
        "generation_soft_tool_calls_per_epoch": 1,
        "generation_hard_tool_calls_per_epoch": 4,
        "generation_soft_model_calls_per_epoch": 6,
        "generation_hard_model_calls_per_epoch": 8,
        "generation_total_epochs_per_turn": 3,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _two_retrievals_then_answer() -> list:
    """The model asks twice; the budget only pays for one."""
    return [
        RagModelTurn(tool_calls=(_search_call("call-1"),)),
        RagModelTurn(tool_calls=(_search_call("call-2"),)),
        RagModelTurn(text="partial", answer=_answer("E1", text="partial")),
    ]


async def test_the_rag_loop_refuses_a_tool_call_past_the_soft_budget():
    """R1. RAG bypasses create_agent, so no middleware could do this."""
    runtime = ScriptedRagRuntime(
        turns=_two_retrievals_then_answer(), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime, settings=_budget_settings())

    await graph.ainvoke(_request())

    assert [call["id"] for call in runtime.tool_calls_executed] == ["call-1"]


async def test_the_refused_rag_call_is_still_answered():
    """An unanswered tool call is a provider error on the next request."""
    runtime = ScriptedRagRuntime(
        turns=_two_retrievals_then_answer(), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime, settings=_budget_settings())

    result = await graph.ainvoke(_request())

    assert isinstance(result, RagExecutionResult)
    assert result.execution_budget["exhausted_by"] == "tool_calls"


async def test_the_rag_answer_call_is_told_that_gathering_has_ended():
    """Suppression rides the agent's existing rag_force_final_response seam."""
    runtime = ScriptedRagRuntime(
        turns=_two_retrievals_then_answer(), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime, settings=_budget_settings())

    await graph.ainvoke(_request())

    assert runtime.force_final_flags[-1] is True
    assert runtime.force_final_flags[0] is False


async def test_a_rag_run_within_budget_is_never_forced():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime, settings=_budget_settings(
            generation_soft_tool_calls_per_epoch=4,
            generation_hard_tool_calls_per_epoch=6,
        ))

    result = await graph.ainvoke(_request())

    assert result.execution_budget["exhausted_by"] is None
    assert result.execution_budget["forced_synthesis"] is False
    assert runtime.force_final_flags == [False, False]


async def test_the_rag_budget_counts_what_the_run_actually_spent():
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime, settings=_budget_settings(
            generation_soft_tool_calls_per_epoch=4,
            generation_hard_tool_calls_per_epoch=6,
        ))

    result = await graph.ainvoke(_request())

    assert result.execution_budget["tool_calls"] == 1
    assert result.execution_budget["model_calls"] == 2


async def test_a_carried_budget_resumes_rather_than_restarting():
    """R4. A Continue served here must not be handed a fresh quota."""
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime, settings=_budget_settings(
            generation_soft_tool_calls_per_epoch=4,
            generation_hard_tool_calls_per_epoch=6,
        ))

    result = await graph.ainvoke(
        _request(
            execution_budget={
                "execution_epoch": 1,
                "turn_tool_calls": 5,
                "turn_model_calls": 4,
                "epochs_used": 2,
            }
        )
    )

    assert result.execution_budget["execution_epoch"] == 1
    assert result.execution_budget["turn_tool_calls"] == 6
    assert result.execution_budget["turn_model_calls"] == 6


# ----------------------------------------------------------------------
# approval policy
# ----------------------------------------------------------------------


async def test_rag_never_runs_a_tool_the_approval_policy_gates(monkeypatch):
    """RAG has no approval interrupt, so a gated call is answered, not run.

    It used to execute every non-search call directly, which ran mutations and
    Require-rule client tools without the human the policy demands.
    """
    import app.ai.tool_execution as tool_execution
    import app.ai.workflow.middleware as middleware
    from app.ai.workflow.rag_execution import RAG_APPROVAL_REFUSAL_TEXT

    tool_map = {
        "delete_file": SimpleNamespace(name="delete_file", metadata={"mutation": True}),
        "read_file": SimpleNamespace(name="read_file", metadata={}),
    }
    executed: list[str] = []

    async def _tool_map(*_args, **_kwargs):
        return tool_map

    async def _execute(*, tool_calls, **_kwargs):
        executed.extend(call["name"] for call in tool_calls)
        outputs = [
            {"tool_call_id": call["id"], "name": call["name"], "content": "ok"}
            for call in tool_calls
        ]
        return outputs, [], []

    async def _no_manager():
        return None

    monkeypatch.setattr(tool_execution, "ensure_agent_tool_map", _tool_map)
    monkeypatch.setattr(tool_execution, "execute_tool_calls", _execute)
    monkeypatch.setattr(middleware, "_mcp_manager", _no_manager)
    runtime = ProductionRagRuntime(
        rag_agent=SimpleNamespace(),
        agent_lookup=lambda _request: SimpleNamespace(tool_state_key="rag"),
        settings=SimpleNamespace(),
    )

    outcome = await runtime.execute_tools(
        _request(hitl_policy={"master_enabled": True}),
        tool_calls=[
            {"name": "delete_file", "id": "call-1", "args": {"path": "a.txt"}},
            {"name": "read_file", "id": "call-2", "args": {"path": "b.txt"}},
        ],
        iteration=0,
    )

    assert executed == ["read_file"]
    by_id = {message.tool_call_id: message for message in outcome.tool_messages}
    assert by_id["call-1"].content == RAG_APPROVAL_REFUSAL_TEXT
    assert by_id["call-1"].status == "error"
    assert by_id["call-2"].status == "success"


# ----------------------------------------------------------------------
# dispatch tool scope
# ----------------------------------------------------------------------


def _out_of_scope_then_answer() -> list:
    return [
        RagModelTurn(
            tool_calls=(
                _search_call("call-1"),
                {"name": "delete_file", "id": "call-2", "args": {"path": "a.txt"}},
            )
        ),
        RagModelTurn(text="The answer is 42.", answer=_answer("E1")),
    ]


async def test_a_rag_worker_never_runs_a_tool_outside_its_dispatch_scope():
    """``allowed_tool_ids`` was carried on the request and never read.

    The refusal is paired rather than dropped, for the same reason the budget
    refusal is: an unanswered tool call is a provider error on the next call.
    """
    runtime = ScriptedRagRuntime(
        turns=_out_of_scope_then_answer(), evidence=_evidence_payload("E1")
    )
    graph = _graph(runtime)
    captured: dict = {}
    original = runtime.model_turn

    async def _capture(request, *, messages, **kwargs):
        captured["messages"] = list(messages)
        return await original(request, messages=messages, **kwargs)

    runtime.model_turn = _capture

    await graph.ainvoke(
        _request(mode="worker", allowed_tool_ids=("search_documents",), task_id="t1")
    )

    assert [call["id"] for call in runtime.tool_calls_executed] == ["call-1"]
    refusals = [
        message
        for message in captured["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "call-2"
    ]
    assert len(refusals) == 1
    assert refusals[0].status == "error"
    assert refusals[0].content == "tool_not_authorized_for_this_worker"


async def test_an_empty_scope_means_the_agents_own_scope_not_no_tools():
    """Same reading as the specialist workers: empty is not a narrowing."""
    runtime = ScriptedRagRuntime(
        turns=_out_of_scope_then_answer(), evidence=_evidence_payload("E1")
    )

    await _graph(runtime).ainvoke(_request(mode="worker"))

    assert [call["id"] for call in runtime.tool_calls_executed] == ["call-1", "call-2"]


async def test_a_rag_worker_without_tools_answers_at_once_and_runs_none():
    runtime = ScriptedRagRuntime(turns=_out_of_scope_then_answer())

    await _graph(runtime).ainvoke(_request(mode="worker", scope_mode="none"))

    assert runtime.tool_calls_executed == []
    assert all(runtime.force_final_flags)


async def test_a_rag_worker_ends_within_its_share():
    runtime = ScriptedRagRuntime(turns=[RagModelTurn(tool_calls=(_search_call(),))])
    share = WorkerAllowance(model_calls=2, tool_calls=5)

    result = await _graph(runtime).ainvoke(_request(mode="worker", allowance=share))

    assert runtime.force_final_flags == [False, True]
    assert result.execution_budget["model_calls"] == 2


async def test_a_rag_worker_runs_no_more_tools_than_its_share():
    round_of_two = RagModelTurn(tool_calls=(_search_call("a"), _search_call("b")))
    runtime = ScriptedRagRuntime(turns=[round_of_two, RagModelTurn(text="done")])
    share = WorkerAllowance(model_calls=9, tool_calls=1)

    result = await _graph(runtime).ainvoke(_request(mode="worker", allowance=share))

    assert [call["id"] for call in runtime.tool_calls_executed] == ["a"]
    assert result.execution_budget["tool_calls"] == 1
    assert runtime.force_final_flags == [False, True]


def _charging(runtime, *, attempts):
    """The runtime, making this many provider attempts at each step."""
    answer = runtime.model_turn

    async def model_turn(*args, **kwargs):
        for _ in range(attempts.pop(0)):
            await charge_model_attempt()
        return await answer(*args, **kwargs)

    runtime.model_turn = model_turn
    return runtime


async def test_a_rag_turn_answers_with_the_last_call_of_the_turn():
    account = Account(model_calls=2)
    turn = RagModelTurn(text="An answer.", answer=_answer(text="An answer."))
    runtime = ScriptedRagRuntime(turns=[turn])
    with spending(account.budget):
        result = await _graph(_charging(runtime, attempts=[3, 1])).ainvoke(_request())
    assert result.content == "An answer."
    assert runtime.force_final_flags == [True]
    assert account.usage.model_calls == 2


async def test_a_rag_turn_with_no_call_left_says_so():
    account = Account(model_calls=2)
    runtime = ScriptedRagRuntime(turns=[RagModelTurn(text="An answer.")])
    with spending(account.budget):
        result = await _graph(_charging(runtime, attempts=[3, 2])).ainvoke(_request())
    assert result.content == OUT_OF_CALLS_TEXT
    assert runtime.model_calls == 0


async def test_a_rag_worker_does_not_take_the_call_kept_for_its_parent():
    account = Account(model_calls=2)
    runtime = ScriptedRagRuntime(turns=[RagModelTurn(text="An answer.")])
    request = _request(mode="worker", allowance=WorkerAllowance(model_calls=1, tool_calls=1))
    with spending(account.budget):
        result = await _graph(_charging(runtime, attempts=[2])).ainvoke(request)
    assert result.content == OUT_OF_CALLS_TEXT
    assert account.usage.model_calls == 1


async def test_the_tools_of_a_rag_run_are_charged_to_the_turn():
    account = Account(model_calls=9, tool_calls=1)
    round_of_two = RagModelTurn(tool_calls=(_search_call("a"), _search_call("b")))
    runtime = ScriptedRagRuntime(turns=[round_of_two, RagModelTurn(text="done")])
    with spending(account.budget):
        await _graph(runtime).ainvoke(_request())
    assert [call["id"] for call in runtime.tool_calls_executed] == ["a"]
    assert account.usage.tool_calls == 1


async def test_a_rag_run_that_fails_leaves_what_it_used_behind():
    runtime = ScriptedRagRuntime(
        turns=[RagModelTurn(tool_calls=(_search_call(),))], tool_error=RuntimeError("down")
    )
    request = _request()
    scope = RagInvocationScope(request=request)
    with pytest.raises(RuntimeError):
        await _graph(runtime).ainvoke(request, scope=scope)
    assert (scope.budget.model_calls, scope.budget.tool_calls) == (1, 1)


async def test_the_rag_model_is_only_offered_tools_inside_the_scope():
    """The second layer: the model is told the scope, not only refused past it."""
    captured = {}

    class CapturingRagAgent:
        async def process_message(self, message, conversation_id):
            captured["message"] = message
            return SimpleNamespace(
                message=SimpleNamespace(tool_calls=[], content="done"), metadata={}
            )

    runtime = ProductionRagRuntime(
        rag_agent=CapturingRagAgent(),
        agent_lookup=lambda _name: None,
        settings=SimpleNamespace(),
    )

    await runtime.model_turn(
        _request(mode="worker", allowed_tool_ids=("search_documents",)),
        messages=(),
        evidence=None,
    )

    assert captured["message"].metadata["allowed_tool_ids"] == ("search_documents",)


# ----------------------------------------------------------------------
# Checkpointing: the graph runs inside a parent that persists its state
# ----------------------------------------------------------------------


class _ParentState(TypedDict):
    evidence_ids: NotRequired[tuple[str, ...]]


async def test_the_rag_state_can_be_persisted_by_the_parents_checkpointer():
    """A compiled graph with no checkpointer inherits the caller's, so every
    retrieved ``EvidencePack`` is serialized by the production serializer."""
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    rag = _graph(runtime)

    async def rag_agent(state: _ParentState) -> dict:
        result = await rag.ainvoke(_request())
        return {"evidence_ids": result.evidence_ids}

    parent = StateGraph(_ParentState)
    parent.add_node("rag_agent", rag_agent)
    parent.add_edge(START, "rag_agent")
    compiled = parent.compile(
        checkpointer=InMemorySaver(serde=_build_checkpoint_serializer())
    )

    final = await compiled.ainvoke({}, config={"configurable": {"thread_id": "rag-ckpt"}})

    assert final["evidence_ids"] == ("E1",)


class _Died(BaseException):
    """The process running the turn is gone."""


def _dies_once(target, name: str, *, after: int = 0):
    """Let ``target.name`` work ``after`` times, then die once, then work again."""
    original, calls = getattr(target, name), []

    async def method(*args, **kwargs):
        calls.append(name)
        if len(calls) == after + 1:
            raise _Died
        return await original(*args, **kwargs)

    setattr(target, name, method)


@pytest.mark.parametrize("step", ["second model call", "tools", "validation", "after the end"])
async def test_a_rag_run_goes_on_where_a_dead_process_left_it(step):
    runtime = ScriptedRagRuntime(
        turns=_retrieve_then_answer("E1"), evidence=_evidence_payload("E1")
    )
    gate = _gate()
    if step == "second model call":
        _dies_once(runtime, "model_turn", after=1)
    elif step == "tools":
        _dies_once(runtime, "execute_tools")
    elif step == "validation":
        _dies_once(gate, "finalize_answer")
    saver, died = InMemorySaver(serde=_build_checkpoint_serializer()), []

    async def rag_agent(state: _ParentState) -> dict:
        request = _request(history=[HumanMessage(content="Earlier question")])
        result = await _graph(runtime, gate).ainvoke(request)
        if step == "after the end" and not died:
            died.append(True)
            raise _Died
        return {"evidence_ids": result.evidence_ids}

    parent = StateGraph(_ParentState)
    parent.add_node("rag_agent", rag_agent)
    parent.add_edge(START, "rag_agent")
    compiled = parent.compile(checkpointer=saver)
    config = {"configurable": {"thread_id": "rag-recovery"}}
    with pytest.raises(_Died):
        await compiled.ainvoke({}, config=config, durability="sync")

    final = await compiled.ainvoke(None, config=config, durability="sync")

    assert final["evidence_ids"] == ("E1",)
    assert len(runtime.tool_calls_executed) == 1, "a finished retrieval ran again"
    assert runtime.model_calls == 2


def test_evidence_ids_are_not_reused_after_a_takeover():
    allocator = EvidenceIdAllocator()

    allocator.resume_after([_evidence_payload("E1", "E2"), {}])

    assert allocator.allocate() == "E3"


def _writing_request() -> RagExecutionRequest:
    from uuid import uuid4

    return _request(
        user_id=str(uuid4()),
        conversation_id=str(uuid4()),
        device_id=None,
        thread_id="thread-1",
        logical_turn_id="turn-1",
        hitl_policy={"master_enabled": False},
    )


@pytest.mark.asyncio
async def test_a_write_in_a_rag_turn_is_recorded_and_its_uncertainty_reported():
    """RAG runs its own graph, so it does not get the specialists' path for free."""
    from app.ai.workflow.rag_execution import ProductionRagRuntime
    from app.services.tool_execution_receipt_service import ToolExecutionReceiptService
    from tests.receipt_doubles import InMemoryReceipts

    sent = []

    class Mail:
        name = "send_mail"
        metadata = {"tool_origin": "server_mcp", "server_name": "mail", "mutation": True}

        async def ainvoke(self, args):
            sent.append(args)
            raise ConnectionError("closed")

    receipts = InMemoryReceipts()
    agent = SimpleNamespace(tools=[Mail()], agent_config_key="rag")
    runtime = ProductionRagRuntime(
        rag_agent=agent,
        agent_lookup=lambda _request: agent,
        settings=None,
        receipt_service=ToolExecutionReceiptService(repository=receipts),
    )
    request = _writing_request()
    call = {"name": "send_mail", "args": {"to": "team"}, "id": "call-1"}

    first = await runtime.execute_tools(request, tool_calls=[call], iteration=1)
    again = await runtime.execute_tools(
        request, tool_calls=[{**call, "id": "call-2"}], iteration=2
    )

    assert sent == [{"to": "team"}]
    assert receipts.statuses == ["outcome_unknown"]
    assert first.mutation_outcome_unknown
    assert again.mutation_outcome_unknown


@pytest.mark.asyncio
async def test_a_background_rag_turn_reads_the_answer_a_dead_worker_recorded():
    from uuid import uuid4

    from app.ai.workflow.rag_execution import ProductionRagRuntime
    from app.core.background_context import acting_under
    from app.schemas.generation import BackgroundLease
    from app.services.tool_execution_receipt_service import ToolExecutionReceiptService
    from tests.receipt_doubles import InMemoryReceipts

    sent = []

    class Note:
        name = "add_note"
        metadata = {"tool_origin": "server_mcp", "server_name": "notes"}

        async def ainvoke(self, args):
            sent.append(args)
            return "Added."

    receipts, request = InMemoryReceipts(), _writing_request()
    call = {"name": "add_note", "args": {"text": "hi"}, "id": "call-1"}
    outcomes = []
    for _process in range(2):
        agent = SimpleNamespace(tools=[Note()], agent_config_key="rag")
        runtime = ProductionRagRuntime(
            rag_agent=agent,
            agent_lookup=lambda _request, agent=agent: agent,
            settings=None,
            receipt_service=ToolExecutionReceiptService(repository=receipts),
        )
        with acting_under(BackgroundLease(generation_id=uuid4(), token=uuid4(), epoch=0)):
            outcomes.append(await runtime.execute_tools(request, tool_calls=[call], iteration=1))

    assert sent == [{"text": "hi"}]
    first, second = outcomes
    assert first.tool_messages[0].content == second.tool_messages[0].content == "Added."
    assert [card["tool"] for card in second.artifacts] == ["add_note"]
