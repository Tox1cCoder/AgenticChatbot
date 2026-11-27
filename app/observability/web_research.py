"""Low-cardinality telemetry for canonical web research."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, generate_latest

from app.observability.labels import bounded_label as _bounded

_OPERATIONS = {"search", "open", "image_search", "image_fetch", "finish"}
_MODES = {"quick", "agentic"}
_OUTCOMES = {"success", "partial", "error", "reused", "selected", "released"}
_VISUAL_INTENTS = {"none", "figure", "comparison", "gallery"}
#: Failure codes worth a series of their own; anything else collapses to "other".
_FAILURE_CODES = {
    "circuit_open",
    "duplicate_query",
    "image_source_capacity",
    "image_target_deadline",
    "image_target_limit",
    "invalid_response",
    "rate_limit",
    "rate_limited",
    "source_quota_exhausted",
    "timeout",
    "transport_error",
}


class WebResearchMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry(auto_describe=True)
        self.operations = Counter(
            "web_research_operations_total",
            "Canonical web research outcomes.",
            ("operation", "mode", "outcome", "visual_intent"),
            registry=self.registry,
        )
        self.failures = Counter(
            "web_research_failures_total",
            "Bounded failure codes reported by canonical web research operations.",
            ("operation", "code"),
            registry=self.registry,
        )

    def record_failure(self, *, operation: str, code: str) -> None:
        self.failures.labels(
            operation=_bounded(operation, _OPERATIONS),
            code=_bounded(code, _FAILURE_CODES),
        ).inc()

    def record(
        self,
        *,
        operation: str,
        mode: str,
        outcome: str,
        visual_intent: str = "none",
    ) -> None:
        self.operations.labels(
            operation=_bounded(operation, _OPERATIONS),
            mode=_bounded(mode, _MODES),
            outcome=_bounded(outcome, _OUTCOMES),
            visual_intent=_bounded(visual_intent, _VISUAL_INTENTS),
        ).inc()

    def render(self) -> bytes:
        return generate_latest(self.registry)


web_research_metrics = WebResearchMetrics()
