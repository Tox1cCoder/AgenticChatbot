from __future__ import annotations

from types import SimpleNamespace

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


def test_explicit_url_and_current_fact_cannot_be_downgraded() -> None:
    decision = SimpleNamespace(
        requires_web=False,
        research_mode="none",
        model_copy=lambda *, update: SimpleNamespace(**update),
    )

    for message in (
        "Review https://example.test/page",
        "What is the current price?",
        "What is the weather in Bangkok?",
        "Who is the current prime minister of Thailand?",
        "ค้นหาเว็บเกี่ยวกับสภาพอากาศวันนี้",
        "Tìm kiếm giá vàng",
    ):
        enforced = enforce_web_requirement(decision, message)
        assert enforced.requires_web is True
        assert enforced.research_mode == "quick"


@pytest.mark.parametrize(
    "message",
    [
        "Explain standard deviation.",
        "How does a price ceiling work?",
        "Explain Ohm's law.",
        "Explain how to browse local folders.",
        "Put the literal https://example.com in this Markdown template.",
    ],
)
def test_stable_explanations_do_not_force_web_research(message):
    direct = RoutingDecision(agent_id="chat_agent", confidence=1.0, reason="explanation")

    assert enforce_web_requirement(direct, message).requires_web is False
