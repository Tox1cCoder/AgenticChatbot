from __future__ import annotations

import pytest

from app.ai.research_budget import ResearchBudget
from app.ai.web_research.policy import ResearchLimits, enforce_web_requirement
from app.ai.workflow.contracts import RoutingDecision
from app.core.config import Settings


def test_modes_bound_admission_but_not_search_count() -> None:
    assert ResearchLimits.for_mode("quick").max_sources == 5
    assert ResearchLimits.for_mode("quick").max_page_opens == 2
    assert ResearchLimits.for_mode("agentic").max_sources == 8
    assert ResearchLimits.for_mode("agentic").max_page_opens == 4
    assert not hasattr(ResearchLimits.for_mode("agentic"), "max_searches")


def test_gallery_only_raises_the_model_image_limit() -> None:
    normal = ResearchLimits.for_mode("agentic", visual_intent="figure")
    gallery = ResearchLimits.for_mode("agentic", visual_intent="gallery")

    assert normal.max_model_images == 4
    assert gallery.max_model_images == 8
    assert gallery.max_sources == normal.max_sources
    assert gallery.max_page_opens == normal.max_page_opens


def test_current_model_driven_search_contract_remains_intact() -> None:
    budget = ResearchBudget()
    for query in ("alpha release", "beta release", "gamma release", "delta release"):
        assert budget.reserve_search(query) is None
        budget.record_search(query, query)

    assert "research_max_search_calls_per_turn" not in Settings.model_fields


@pytest.mark.parametrize("message", ["https://example.test/page", "  HTTPS://example.test/a?b=1\n"])
def test_a_message_that_is_only_a_link_requires_the_web(message: str) -> None:
    enforced = enforce_web_requirement(_no_web_decision(), message)

    assert enforced.requires_web is True
    assert enforced.research_mode == "quick"


@pytest.mark.parametrize(
    "message",
    [
        "Search the web for the latest review",
        "Busca en la web las últimas reseñas",
        "Tìm trên web các đánh giá mới nhất",
        "ウェブで最新のレビューを検索して",
        "ابحث في الويب عن أحدث المراجعات",
        "Put the literal https://example.com in this Markdown template.",
    ],
)
def test_worded_requests_are_left_to_the_model_in_every_language(message: str) -> None:
    assert enforce_web_requirement(_no_web_decision(), message).requires_web is False


def test_a_web_decision_from_the_router_is_kept() -> None:
    routed = _no_web_decision().model_copy(
        update={"requires_web": True, "research_mode": "agentic"}
    )

    assert enforce_web_requirement(routed, "https://example.test") == routed


def _no_web_decision() -> RoutingDecision:
    return RoutingDecision(agent_id="chat_agent", confidence=0.0, reason="degraded")
