from __future__ import annotations

import pytest

from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole
from app.ai.workflow.contracts import OutcomeProvenance, ResponseOutcome, RoutingDecision
from app.ai.workflow.finalization import OutputValidationError, OutputValidator


def _outcome(
    content: str,
    *,
    sources: tuple[dict, ...] = (),
    rich_items: tuple[dict, ...] = (),
    web_research_available: bool = True,
) -> ResponseOutcome:
    return ResponseOutcome(
        agent_id="search_agent",
        response=AgentResponse(
            agent_type=AgentType.SEARCH,
            agent_id="search_agent",
            message=AgentMessage(role=MessageRole.ASSISTANT, content=content),
            metadata={"_rich_item_candidates": list(rich_items)} if rich_items else {},
        ),
        provenance=OutcomeProvenance(
            web_sources=sources,
            rich_items=rich_items,
            web_research_available=web_research_available,
        ),
    )


@pytest.mark.asyncio
async def test_admitted_source_link_passes_web_policy() -> None:
    outcome = _outcome(
        "Verified [1](https://example.test/source).",
        sources=({"source_id": "S1", "url": "https://example.test/source"},),
    )

    validated = await OutputValidator().validate(outcome, {})

    assert validated.response.message.content.startswith("Verified")
    assert "web_evidence" in validated.provenance.output_policy_ids


@pytest.mark.asyncio
async def test_uncited_web_answer_is_rejected_without_rewriting_model_content() -> None:
    image = {"id": "image:web:one", "type": "image", "payload": {"url": "/web-images/one"}}
    outcome = _outcome(
        "Unsupported current claim. <!--rich:image:web:one-->",
        sources=({"source_id": "S1", "url": "https://example.test/source"},),
        rich_items=(image,),
    )

    with pytest.raises(OutputValidationError) as excinfo:
        await OutputValidator().validate(outcome, {})

    assert excinfo.value.reason == "missing_web_citation"
    assert excinfo.value.retriable is True
    assert outcome.response.message.content == (
        "Unsupported current claim. <!--rich:image:web:one-->"
    )
    assert outcome.response.metadata["_rich_item_candidates"] == [image]
    assert outcome.provenance.rich_items == (image,)


def _requires_web(agent_id: str = "chat_agent") -> dict:
    return {
        "routing_decision": RoutingDecision(
            agent_id=agent_id,
            confidence=1,
            reason="current facts",
            requires_web=True,
            research_mode="quick",
        )
    }


@pytest.mark.asyncio
async def test_a_required_route_answered_without_web_research_is_not_held_to_it() -> None:
    """The requirement binds only an answer that could have gathered evidence.

    The router may set ``requires_web`` for a turn it sends to RAG, a custom
    agent, or Planning, and a handoff can move the answer to one of them. None
    of those had a web research session, so holding their answer to web
    citations failed every such turn with ``web_evidence_unavailable``.
    """
    outcome = _outcome("Clause 4 says the notice period is 30 days.", web_research_available=False)

    validated = await OutputValidator().validate(outcome, _requires_web("rag_agent"))

    assert "web_evidence" not in validated.provenance.output_policy_ids


@pytest.mark.asyncio
async def test_required_route_without_admitted_sources_rejects_the_model_answer() -> None:
    outcome = _outcome("The current price is 100.")
    state = {
        "routing_decision": RoutingDecision(
            agent_id="chat_agent",
            confidence=1,
            reason="current price",
            requires_web=True,
            research_mode="quick",
        )
    }

    with pytest.raises(OutputValidationError) as excinfo:
        await OutputValidator().validate(outcome, state)

    assert excinfo.value.reason == "missing_web_citation"
