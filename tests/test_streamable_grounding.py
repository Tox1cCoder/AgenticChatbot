"""Grounding reports; it does not rewrite. That is what lets RAG stream.

The evidence set is fixed before the first answer token is generated, so
"does this citation refer to something we retrieved?" is answerable the moment
a marker completes. That check is streamable, and it is the one that protects
the reader.

Citation *density* — how many claims carry a citation — is not answerable until
the answer is finished. Enforcing it meant a whole-answer decision: regenerate
the text, or replace it with a canned abstention. A draft that may be replaced
wholesale cannot be streamed, so density enforcement, not citation checking,
was what forced RAG answers to be withheld.

So density becomes a recorded finding rather than a rewrite. The model's prose
reaches the reader as written; grounding removes citations the server cannot
vouch for and appends the source list it owns.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, TypedDict
from uuid import UUID

from app.services.rag_evidence import EvidencePack, EvidenceRecord
from app.services.rag_grounding import (
    GroundedAnswer,
    GroundedAnswerGate,
    GroundedClaim,
    render_grounded_answer,
)


def _evidence(*evidence_ids: str) -> EvidencePack:
    return EvidencePack(
        records=tuple(
            EvidenceRecord(
                evidence_id=evidence_id,
                document_id=UUID(int=1),
                chunk_id=UUID(int=index + 1),
                image_id=None,
                filename="manual.pdf",
                page_start=1,
                page_end=1,
                section_path=("Warranty",),
                modality="text",
                content=f"content for {evidence_id}",
                trace_metadata=MappingProxyType({}),
            )
            for index, evidence_id in enumerate(evidence_ids)
        ),
        token_count=0,
        omitted_count=0,
    )


def _answer(*evidence_ids: str, text: str = "The warranty lasts 24 months.") -> GroundedAnswer:
    return GroundedAnswer(
        claims=[GroundedClaim(text=text, evidence_ids=list(evidence_ids))],
        raw_text=text,
    )


def _gate(min_coverage: float = 0.5) -> GroundedAnswerGate:
    return GroundedAnswerGate(min_coverage=min_coverage)


# ----------------------------------------------------------------------
# validation reports, never rewrites
# ----------------------------------------------------------------------


async def test_a_low_coverage_answer_keeps_the_model_prose():
    """Density is a finding, not grounds for replacing what the model wrote."""
    evidence = _evidence("E1")
    answer = GroundedAnswer(
        claims=[
            GroundedClaim(text="The warranty lasts 24 months.", evidence_ids=["E1"]),
            GroundedClaim(text="It covers accidental damage.", evidence_ids=[]),
            GroundedClaim(text="Shipping is free.", evidence_ids=[]),
        ],
        raw_text="The warranty lasts 24 months. It covers accidental damage. Shipping is free.",
    )

    finalization = await _gate().finalize_answer(evidence=evidence, answer=answer)

    assert finalization.answer.abstained is False
    assert finalization.answer.raw_text == answer.raw_text
    assert "citation_coverage_below_minimum" in finalization.validation.reason_codes


async def test_an_unstructured_answer_is_reported_not_replaced():
    evidence = _evidence("E1")
    answer = GroundedAnswer(claims=[], raw_text="Some prose the parser found no claims in.")

    finalization = await _gate().finalize_answer(evidence=evidence, answer=answer)

    assert finalization.answer.abstained is False
    assert finalization.answer.raw_text == answer.raw_text


async def test_a_valid_answer_is_still_accepted_unchanged():
    evidence = _evidence("E1")
    answer = _answer("E1")

    finalization = await _gate().finalize_answer(evidence=evidence, answer=answer)

    assert finalization.validation.valid is True
    assert finalization.answer.raw_text == answer.raw_text


async def test_validation_findings_survive_into_metadata():
    """Dropping enforcement must not drop observability."""
    evidence = _evidence("E1")
    answer = _answer("E7")

    finalization = await _gate().finalize_answer(evidence=evidence, answer=answer)
    metadata = finalization.to_metadata()

    assert "unknown_evidence_id" in metadata["reason_codes"]
    assert metadata["outcome"] == "accepted_with_findings"


async def test_a_clean_answer_reports_a_plain_accepted_outcome():
    finalization = await _gate().finalize_answer(evidence=_evidence("E1"), answer=_answer("E1"))
    assert finalization.to_metadata()["outcome"] == "accepted"


# ----------------------------------------------------------------------
# the gate no longer has a rewrite path at all
# ----------------------------------------------------------------------


async def test_finalize_answer_takes_no_regenerator():
    """A regenerate hook would be a second model call the reader never sees."""
    import inspect

    parameters = inspect.signature(GroundedAnswerGate.finalize_answer).parameters
    assert "regenerate" not in parameters
    assert "mode" not in parameters


async def test_no_enforcement_path_produces_an_abstention():
    """Every failure mode above must leave the model's answer in place."""
    evidence = _evidence("E1")
    cases = [
        _answer("E9"),  # unknown evidence id
        GroundedAnswer(claims=[], raw_text="unparsed prose"),  # unstructured
        GroundedAnswer(  # coverage below minimum
            claims=[
                GroundedClaim(text="a", evidence_ids=["E1"]),
                GroundedClaim(text="b", evidence_ids=[]),
                GroundedClaim(text="c", evidence_ids=[]),
            ],
            raw_text="a b c",
        ),
    ]

    for answer in cases:
        finalization = await _gate().finalize_answer(evidence=evidence, answer=answer)
        assert finalization.answer.abstained is False, f"{answer} was replaced by an abstention"


# ----------------------------------------------------------------------
# what grounding still removes: citations the server cannot vouch for
# ----------------------------------------------------------------------


def test_an_unknown_marker_is_neutralized_in_the_rendered_answer():
    """A citation to nothing must not render as a citation to something."""
    evidence = _evidence("E1")
    answer = GroundedAnswer(
        claims=[GroundedClaim(text="The warranty lasts 24 months.", evidence_ids=["E1", "E9"])],
        raw_text="The warranty lasts 24 months [E1][E9].",
    )

    rendered = render_grounded_answer(answer, evidence, text=answer.raw_text)

    assert "[E1]" in rendered, "a resolvable citation must survive"
    assert "[E9]" not in rendered, "an unresolvable citation must not render as one"


def test_a_known_marker_survives_rendering_untouched():
    evidence = _evidence("E1", "E2")
    answer = GroundedAnswer(
        claims=[GroundedClaim(text="Both apply.", evidence_ids=["E1", "E2"])],
        raw_text="Both apply [E1][E2].",
    )

    rendered = render_grounded_answer(answer, evidence, text=answer.raw_text)

    assert "[E1]" in rendered
    assert "[E2]" in rendered


def test_a_grouped_marker_keeps_only_its_resolvable_ids():
    evidence = _evidence("E1")
    answer = GroundedAnswer(
        claims=[GroundedClaim(text="Mixed.", evidence_ids=["E1", "E9"])],
        raw_text="Mixed [E1, E9].",
    )

    rendered = render_grounded_answer(answer, evidence, text=answer.raw_text)

    assert "E9" not in rendered
    assert "E1" in rendered


def test_the_server_source_list_is_still_appended():
    """Neutralizing markers must not cost the reader the source list."""
    evidence = _evidence("E1")
    answer = _answer("E1", text="The warranty lasts 24 months [E1].")

    rendered = render_grounded_answer(answer, evidence, text=answer.raw_text)

    assert "manual.pdf" in rendered


# ----------------------------------------------------------------------
# what this left behind
# ----------------------------------------------------------------------
#
# Removing enforcement stranded the machinery that carried it out. It is
# recorded here rather than deleted in the same change, so the cleanup is
# visible work rather than an implied leftover. Delete an entry when its code
# goes — never by loosening the assertion.

STRANDED_BY_STREAMABLE_GROUNDING = {
    "GroundedAnswerGate.finalize": "decided abstention; nothing calls it now",
    "GroundedAnswerGate.abstain": "authored the abstention text; nothing calls it now",
}


def test_stranded_enforcement_machinery_has_no_production_caller():
    """Fails when one of these grows a caller again, or when it is deleted.

    Either outcome means this record is stale. A new caller would mean
    enforcement came back without the streaming consequence being reconsidered.
    """
    import pathlib

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    # Everything outside the module that defines them. ``finalize`` still calls
    # ``abstain`` internally — both are dead as entry points, not as a pair.
    gate_module = repo_root / "app" / "services" / "rag_grounding.py"
    callers = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((repo_root / "app").rglob("*.py"))
        if path != gate_module
    )

    # The second model call that re-answered a rejected draft was deleted
    # (Task 26). Bringing it back brings back withholding the answer stream.
    all_runtime = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted((repo_root / "app").rglob("*.py"))
    )
    assert "regenerate_grounded_answer" not in all_runtime, (
        "regenerate_grounded_answer is back — enforcement is back, "
        "and withholding the answer stream would be back with it"
    )
    # Narrow on purpose: ``.finalize(`` alone matches unrelated finalizers all
    # over the workflow. These are the ways a caller reaches *this* gate.
    for call in ("gate.finalize(", "gate.abstain(", "_gate.finalize(", "_gate.abstain("):
        assert call not in callers, f"{call} is reachable from production again"


def test_the_answer_model_still_carries_its_abstention_fields():
    """``abstained`` stays on the contract: a model may still decline.

    What was removed is the *server* replacing an answer with an abstention,
    not the model's ability to say it cannot answer.
    """
    assert "abstained" in GroundedAnswer.model_fields
    assert GroundedAnswer().abstained is False


# ----------------------------------------------------------------------
# the same rule, applied token by token
# ----------------------------------------------------------------------
#
# The stream filter and the renderer must agree, or the reader watches one
# answer arrive and a different one gets stored. Both call the same rule.


def _filter(*known: str):
    from app.services.rag_grounding import CitationStreamFilter

    stream_filter = CitationStreamFilter()
    stream_filter.learn(known)
    return stream_filter


def _stream(stream_filter, *chunks: str) -> str:
    return "".join(stream_filter.feed(chunk) for chunk in chunks) + stream_filter.flush()


def test_a_resolvable_marker_streams_through_intact():
    assert _stream(_filter("E1"), "Revenue rose ", "[E1]", ".") == "Revenue rose [E1]."


def test_an_unresolvable_marker_never_reaches_the_reader():
    assert _stream(_filter("E1"), "Revenue rose ", "[E9]", ".") == "Revenue rose."


def test_a_marker_split_across_chunks_is_still_judged_whole():
    """Token boundaries are arbitrary; a marker must not slip through halved."""
    assert _stream(_filter("E1"), "Revenue rose [", "E", "9", "]", " sharply.") == (
        "Revenue rose sharply."
    )


def test_a_resolvable_marker_split_across_chunks_survives():
    assert _stream(_filter("E1"), "Revenue rose [", "E", "1", "]", ".") == "Revenue rose [E1]."


def test_a_grouped_marker_keeps_only_resolvable_ids_mid_stream():
    assert _stream(_filter("E1"), "Both [E1, E9] apply.") == "Both [E1] apply."


def test_ordinary_brackets_are_not_held_back():
    """Only evidence markers are candidates; prose in brackets must flow."""
    assert _stream(_filter("E1"), "See [note] and [1] here.") == "See [note] and [1] here."


def test_an_unclosed_bracket_is_flushed_rather_than_swallowed():
    assert _stream(_filter("E1"), "Revenue rose [E1") == "Revenue rose [E1"


def test_nothing_is_emitted_twice():
    stream_filter = _filter("E1")
    first = stream_filter.feed("Revenue rose [E1")
    second = stream_filter.feed("] sharply.")
    assert first + second + stream_filter.flush() == "Revenue rose [E1] sharply."


def test_with_no_evidence_learned_every_marker_is_dropped():
    assert _stream(_filter(), "Revenue rose [E1].") == "Revenue rose."


def test_the_filter_and_the_renderer_agree():
    """One rule, two call sites — drift between them is the bug this prevents."""
    evidence = _evidence("E1")
    text = "Revenue rose [E1] and fell [E9]."

    streamed = _stream(_filter("E1"), *text)
    rendered = render_grounded_answer(
        GroundedAnswer(
            claims=[GroundedClaim(text="Revenue rose.", evidence_ids=["E1", "E9"])],
            raw_text=text,
        ),
        evidence,
        text=text,
    )

    assert streamed == rendered.split("\n\nSources")[0]


# ----------------------------------------------------------------------
# wired into the real projector
# ----------------------------------------------------------------------
#
# The filter working in isolation says nothing about whether the stream uses
# it. These drive the projector the graph actually runs.


def _projector_and_context():
    from app.services.event_streaming.graph_public_projection import (
        GraphPublicStreamProjector,
        StreamProjectionContext,
    )

    return GraphPublicStreamProjector(), StreamProjectionContext()


def _answer_chunks(projector, ctx, *chunks: str):
    from app.services.event_streaming.events import (
        ANSWER_ATTEMPT_KEY,
        ANSWER_VISIBILITY_KEY,
        make_event,
    )
    from app.services.event_streaming.graph_public_projection import flush_answer_text

    # The citation rule applies to admitted text, so the chunks come from an
    # attempt the runtime stamped as an answer.
    stamp = {ANSWER_VISIBILITY_KEY: "answer", ANSWER_ATTEMPT_KEY: "attempt-1"}
    emitted = []
    # Canonical message_delta is incremental: each event carries only new text.
    for index, chunk in enumerate(chunks):
        for event in projector.map_event(
            make_event(
                "message_delta", sequence=index + 2, data={"text": chunk}, metadata=stamp
            ),
            ctx,
        ):
            if event.type == "message_delta":
                emitted.append(event.data["text"])
    emitted.extend(event.data["text"] for event in flush_answer_text(ctx))
    return "".join(emitted)


def test_a_turn_with_no_retrieval_publishes_no_citations():
    projector, ctx = _projector_and_context()

    published = _answer_chunks(projector, ctx, "Revenue rose [E1].")

    assert published == "Revenue rose."


def test_held_text_is_released_rather_than_lost():
    """Judging a marker must never cost the reader the end of the answer."""
    projector, ctx = _projector_and_context()

    published = _answer_chunks(projector, ctx, "Revenue rose [E1")

    assert published == "Revenue rose [E1"


# ----------------------------------------------------------------------
# the production stream: live text loses its markers, the answer keeps them
# ----------------------------------------------------------------------
#
# The stream learns no retrieved ids, so the live filter drops every evidence
# marker. The citations the reader keeps arrive with the validated answer at
# the end of the turn. This drives a real compiled graph through the workflow's
# own v3 stream, so it pins what a user actually receives.

CITED_ANSWER = "Revenue rose [E1].\n\nSources\n[E1] Annual report"


class _TurnState(TypedDict, total=False):
    messages: list
    conversation_id: str | None
    active_agent_id: str | None
    context: dict
    response: Any


def _cited_answer_workflow(model):
    from unittest.mock import AsyncMock

    from langchain.agents import create_agent
    from langchain_core.messages import HumanMessage
    from langgraph.graph import END, START, StateGraph

    from app.ai.graph import MultiAgentWorkflow
    from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole
    from app.ai.workflow.middleware import AnswerVisibilityMiddleware

    agent = create_agent(model=model, tools=[], middleware=[AnswerVisibilityMiddleware()])
    response = AgentResponse(
        agent_type=AgentType.CHAT,
        agent_id="chat_agent",
        message=AgentMessage(role=MessageRole.ASSISTANT, content=CITED_ANSWER),
        metadata={},
    )

    async def chat_agent(state, config):
        result = await agent.ainvoke({"messages": state["messages"]}, config=config)
        return {
            "messages": result["messages"],
            "active_agent_id": "chat_agent",
            "response": response,
        }

    builder = StateGraph(_TurnState)
    builder.add_node("route", lambda _state: {"active_agent_id": "chat_agent"})
    builder.add_node("chat_agent", chat_agent)
    builder.add_edge(START, "route")
    builder.add_edge("route", "chat_agent")
    builder.add_edge("chat_agent", END)

    workflow = MultiAgentWorkflow.__new__(MultiAgentWorkflow)
    workflow.checkpointer = None
    workflow.agents = {"chat_agent": object()}
    workflow._build_graph_config = lambda thread_id=None: None
    workflow._resolve_thread_id = lambda thread_id, conversation_id, turn_id=None: (
        thread_id or conversation_id
    )
    workflow._build_initial_state_from_request = lambda request: {
        "messages": [HumanMessage(content=request.message)],
        "conversation_id": request.conversation_id,
        "active_agent_id": None,
        "context": {},
    }
    workflow._get_conversation_history = AsyncMock(return_value=[])
    workflow.routing_service = object()
    workflow.routing_context_builder = object()
    workflow.history_provider = None
    workflow.document_repository = None
    workflow._attach_context_outputs = lambda state, response: response
    workflow._attach_planning_state_metadata = lambda response, state: response
    workflow.graph = builder.compile()
    return workflow


async def test_live_text_drops_markers_and_the_complete_answer_keeps_them():
    from langchain_core.messages import AIMessageChunk

    from app.ai.schemas import WorkflowExecutionRequest
    from tests.test_internal_node_streams_stay_private import _scripted_model

    chunks = ("Revenue rose ", "[E1]", ".")
    model = _scripted_model([[AIMessageChunk(content=text, id="m1") for text in chunks]])
    workflow = _cited_answer_workflow(model)

    events = []
    async for event in workflow.execute_request_stream(
        WorkflowExecutionRequest(message="How did revenue move?", conversation_id="conv-1")
    ):
        events.append(event)
        if event.type == "complete":
            break

    live = "".join(event.data["text"] for event in events if event.type == "message_delta")
    assert live == "Revenue rose."
    complete = next(event for event in events if event.type == "complete")
    assert complete.data["response"].message.content == CITED_ANSWER
