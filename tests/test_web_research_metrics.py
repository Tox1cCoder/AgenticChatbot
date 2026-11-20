import pytest
from prometheus_client import CollectorRegistry

from app.ai.research_budget import ResearchBudget
from app.ai.web_research.contracts import ResearchRequest, ResearchScope
from app.ai.web_research.service import WebResearchService
from app.observability.web_research import WebResearchMetrics


def test_metric_labels_collapse_untrusted_values() -> None:
    metrics = WebResearchMetrics(CollectorRegistry())
    metrics.record(
        operation="https://secret.example/query?q=user",
        mode="tenant-123",
        outcome="raw exception text",
        visual_intent="private title",
    )

    rendered = metrics.render().decode()

    assert 'operation="other"' in rendered
    assert 'mode="other"' in rendered
    assert "secret.example" not in rendered
    assert "tenant-123" not in rendered


@pytest.mark.asyncio
async def test_session_records_real_operation_outcome() -> None:
    metrics = WebResearchMetrics(CollectorRegistry())
    session = WebResearchService(metrics=metrics).new_session(
        ResearchScope(conversation_id="c", user_id="u", logical_turn_id="t"),
        ResearchBudget(),
        mode="quick",
    )

    await session.search(ResearchRequest(query="release notes", objective="verify release"))

    rendered = metrics.render().decode()
    assert 'operation="search"' in rendered
    assert 'outcome="error"' in rendered


def test_failure_codes_are_counted_with_bounded_labels() -> None:
    metrics = WebResearchMetrics(CollectorRegistry())
    metrics.record_failure(operation="image_search", code="image_target_deadline")
    metrics.record_failure(operation="image_search", code="raw exception text for user 42")

    rendered = metrics.render().decode()

    assert (
        'web_research_failures_total{code="image_target_deadline",operation="image_search"} 1.0'
        in rendered
    )
    assert 'code="other"' in rendered
    assert "user 42" not in rendered


@pytest.mark.asyncio
async def test_a_batch_that_stops_early_reports_its_failure_codes() -> None:
    from app.ai.web_research.providers import ProviderFailure, ProviderResolver

    class _Clock:
        now = 0.0

        def __call__(self) -> float:
            return self.now

        async def sleep(self, seconds: float) -> None:
            self.now += seconds

    class RateLimited:
        name = "brave"
        health_key = "brave:metrics"

        async def search(self, _request):
            raise ProviderFailure("rate_limit", provider="brave", retryable=True)

    clock = _Clock()
    metrics = WebResearchMetrics(CollectorRegistry())
    session = WebResearchService(
        resolver=ProviderResolver(images=(RateLimited(),)),
        metrics=metrics,
        clock=clock,
        sleep=clock.sleep,
    ).new_session(
        ResearchScope(conversation_id="c", user_id="u", logical_turn_id="t"),
        ResearchBudget(),
        mode="quick",
    )

    await session.search(
        ResearchRequest(
            query="iconic characters",
            objective="show each character",
            image_targets=[
                {"label": "Leon", "query": "Leon portrait"},
                {"label": "Jill", "query": "Jill portrait"},
            ],
        )
    )

    rendered = metrics.render().decode()
    assert 'web_research_failures_total{code="rate_limit",operation="image_search"} 1.0' in rendered
