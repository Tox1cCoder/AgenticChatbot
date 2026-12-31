from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from app.ai.research_budget import ResearchBudget
from app.ai.web_research.contracts import (
    PageOpenResult,
    ProviderImageCandidate,
    ProviderSource,
    ResearchRequest,
    ResearchScope,
)
from app.ai.web_research.providers import ProviderFailure, ProviderResolver
from app.ai.web_research.service import ProviderHealthRegistry, WebResearchService
from tests.test_web_image_capacity_and_resolution import RecordingImageService

SCOPE = ResearchScope(conversation_id="c", user_id="u", logical_turn_id="t")
REQUEST = ResearchRequest(query="release notes", objective="find current release", mode="quick")


class SequenceTextProvider:
    name = "primary"
    health_key = "primary:key-a"

    def __init__(self, values: list[object]) -> None:
        self.values = list(values)
        self.calls = 0

    async def search(self, _request, *, query_index: int):
        self.calls += 1
        value = self.values.pop(0)
        if isinstance(value, BaseException):
            raise value
        return tuple(value)


class ImageFailure:
    name = "brave"
    health_key = "brave:key-a"

    async def search(self, _request):
        raise ProviderFailure("timeout", provider=self.name, retryable=True)


@pytest.mark.asyncio
async def test_retry_then_fallback_preserves_one_source_registry() -> None:
    failures = [
        ProviderFailure("rate_limited", provider="primary", retryable=True),
        ProviderFailure("rate_limited", provider="primary", retryable=True),
    ]
    primary = SequenceTextProvider(failures)
    fallback = SequenceTextProvider(
        [[ProviderSource(provider="fallback", url="https://docs.test/a", rank=1, query_index=1)]]
    )
    fallback.name = "fallback"
    fallback.health_key = "fallback:key-b"
    service = WebResearchService(
        resolver=ProviderResolver(text=(primary, fallback)),
        now=lambda: datetime(2026, 9, 15, tzinfo=UTC),
        retry_backoff=lambda _attempt: None,
    )

    bundle = await service.new_session(SCOPE, ResearchBudget(), mode="quick").search(REQUEST)

    assert [source.source_id for source in bundle.sources] == ["S1"]
    assert [failure.code for failure in bundle.failures] == ["rate_limited", "rate_limited"]
    assert bundle.providers_used == ("primary", "fallback")


@pytest.mark.asyncio
async def test_image_failure_does_not_discard_text_success() -> None:
    text = SequenceTextProvider(
        [[ProviderSource(provider="primary", url="https://docs.test/a", rank=1, query_index=1)]]
    )
    service = WebResearchService(
        resolver=ProviderResolver(text=(text,), images=(ImageFailure(),)),
        now=lambda: datetime(2026, 9, 15, tzinfo=UTC),
        retry_backoff=lambda _attempt: None,
    )
    request = REQUEST.model_copy(
        update={"visual_intent": "figure", "image_query": "release interface"}
    )

    bundle = await service.new_session(SCOPE, ResearchBudget(), mode="quick").search(request)

    assert bundle.sources
    assert not bundle.images
    assert any(failure.operation == "image_search" for failure in bundle.failures)


def test_health_is_partitioned_by_provider_configuration() -> None:
    now = datetime(2026, 9, 15, tzinfo=UTC)
    health = ProviderHealthRegistry(
        failure_threshold=1,
        cooldown=timedelta(minutes=1),
        now=lambda: now,
    )

    health.record_failure("tavily:key-a")

    assert health.is_open("tavily:key-a")
    assert not health.is_open("tavily:key-b")


def test_an_expired_breaker_leaves_no_per_partition_state_behind() -> None:
    """Health keys are per user and device; the singleton must not accumulate them."""

    clock = [datetime(2026, 9, 15, tzinfo=UTC)]
    health = ProviderHealthRegistry(
        failure_threshold=1,
        cooldown=timedelta(minutes=1),
        now=lambda: clock[0],
    )
    health.record_failure("tavily:user-a")
    assert health.is_open("tavily:user-a")

    clock[0] += timedelta(minutes=2)

    assert not health.is_open("tavily:user-a")
    assert health._failures == {}
    assert health._opened_at == {}
    health.record_failure("tavily:user-a")
    assert health.is_open("tavily:user-a")


@pytest.mark.asyncio
async def test_valid_image_sources_are_admitted_before_text_sources() -> None:
    class ImageProvider:
        name = "brave"
        health_key = "brave:key"

        async def search(self, _request):
            return (
                ProviderImageCandidate(
                    provider="brave",
                    image_url="https://images.test/a.jpg",
                    source_url="https://image-source.test/a",
                    rank=1,
                ),
            )

    text = SequenceTextProvider(
        [
            [
                ProviderSource(
                    provider="primary",
                    url="https://text-source.test/a",
                    rank=1,
                    query_index=1,
                )
            ]
        ]
    )
    service = WebResearchService(
        resolver=ProviderResolver(text=(text,), images=(ImageProvider(),)),
        image_service=RecordingImageService(),
        now=lambda: datetime(2026, 9, 15, tzinfo=UTC),
    )
    request = REQUEST.model_copy(update={"visual_intent": "figure", "image_query": "a"})

    scope = SCOPE.model_copy(update={"conversation_id": str(uuid4()), "user_id": str(uuid4())})
    bundle = await service.new_session(scope, ResearchBudget(), mode="quick").search(request)

    # Image pages first, each class against its own quota. Text used to be
    # admitted first and return its full budget, which left the image cohort
    # nothing and discarded every candidate before the model saw one.
    assert [str(source.url) for source in bundle.sources] == [
        "https://image-source.test/a",
        "https://text-source.test/a",
    ]


@pytest.mark.asyncio
async def test_open_resolves_source_ids_in_the_same_registry() -> None:
    class Opener:
        name = "extract"
        health_key = "extract:key"

        def __init__(self) -> None:
            self.urls: list[str] = []

        async def open(self, urls, _question, *, query_index: int):
            self.urls = list(urls)
            source = ProviderSource(
                provider="extract",
                url=urls[0],
                snippet="Focused release evidence.",
                rank=1,
                query_index=query_index,
            )
            return PageOpenResult(sources=(source,))

    text = SequenceTextProvider(
        [[ProviderSource(provider="primary", url="https://docs.test/a", rank=1, query_index=1)]]
    )
    opener = Opener()
    service = WebResearchService(
        resolver=ProviderResolver(text=(text,), openers=(opener,)),
        now=lambda: datetime(2026, 9, 15, tzinfo=UTC),
    )
    session = service.new_session(SCOPE, ResearchBudget(), mode="quick")
    await session.search(REQUEST)

    bundle = await session.open(["S1"], "What changed?")

    assert opener.urls == ["https://docs.test/a"]
    assert bundle.sources[0].source_id == "S1"
    assert bundle.sources[0].status == "opened"
    assert bundle.sources[0].snippet == "Focused release evidence."


@pytest.mark.asyncio
async def test_parallel_search_calls_are_serialized_per_session() -> None:
    class ConcurrentProvider:
        name = "primary"
        health_key = "primary:key"

        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0

        async def search(self, request, *, query_index: int):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0)
            self.active -= 1
            return (
                ProviderSource(
                    provider=self.name,
                    url=f"https://docs.test/{query_index}",
                    rank=1,
                    query_index=query_index,
                ),
            )

    provider = ConcurrentProvider()
    session = WebResearchService(resolver=ProviderResolver(text=(provider,))).new_session(
        SCOPE, ResearchBudget(), mode="quick"
    )

    first, second = await asyncio.gather(
        session.search(REQUEST),
        session.search(REQUEST.model_copy(update={"query": "security notes"})),
    )

    assert provider.max_active == 1
    assert (first.operation_index, second.operation_index) == (1, 2)


@pytest.mark.asyncio
async def test_later_text_search_does_not_invalidate_visual_evidence() -> None:
    text = SequenceTextProvider(
        [
            [ProviderSource(provider="primary", url="https://docs.test/a", rank=1, query_index=1)],
            [ProviderSource(provider="primary", url="https://docs.test/b", rank=1, query_index=2)],
        ]
    )
    service = WebResearchService(resolver=ProviderResolver(text=(text,)))
    session = service.new_session(SCOPE, ResearchBudget(), mode="quick")

    await session.search(
        REQUEST.model_copy(update={"visual_intent": "figure", "image_query": "release"})
    )
    bundle = await session.search(
        REQUEST.model_copy(update={"query": "security notes", "visual_intent": "none"})
    )

    assert bundle.visual_intent == "figure"


@pytest.mark.asyncio
async def test_open_rejects_private_urls_before_provider_call() -> None:
    class Opener:
        name = "extract"
        health_key = "extract:key"

        def __init__(self) -> None:
            self.calls = 0

        async def open(self, urls, question, *, query_index: int):
            self.calls += 1
            return PageOpenResult()

    opener = Opener()
    session = WebResearchService(resolver=ProviderResolver(openers=(opener,))).new_session(
        SCOPE, ResearchBudget(), mode="quick"
    )

    bundle = await session.open(["https://127.0.0.1/private"], "Inspect")

    assert opener.calls == 0
    assert bundle.failures[0].code == "invalid_source"


class FreshTextProvider:
    """Five brand-new, on-topic results every search, as Tavily really behaves."""

    name = "tavily"
    health_key = "tavily:key"

    def __init__(self) -> None:
        self.calls = 0

    async def search(self, _request, *, query_index: int):
        self.calls += 1
        return tuple(
            ProviderSource(
                provider="tavily",
                url=f"https://search{self.calls}-{rank}.test/article",
                title=f"Result {self.calls}.{rank}",
                snippet="relevant evidence",
                rank=rank,
                query_index=query_index,
            )
            for rank in range(1, 6)
        )


def _text_request(query: str) -> ResearchRequest:
    return ResearchRequest(query=query, objective="identify the current roster", mode="quick")


@pytest.mark.asyncio
async def test_an_exhausted_text_quota_is_named_not_reported_as_an_empty_result() -> None:
    """An empty delta must not read as "the provider found nothing".

    The text quota is per turn. Once it is full every later search admits
    nothing, and reporting that as ``status=success, sources=[], failures=[]``
    is indistinguishable from a search that genuinely found nothing -- so the
    model rewords and searches again, and again, and finally answers with no
    citation because it believes it has no evidence.
    """

    text = FreshTextProvider()
    service = WebResearchService(
        resolver=ProviderResolver(text=(text,)),
        now=lambda: datetime(2026, 9, 22, tzinfo=UTC),
    )
    session = service.new_session(SCOPE, ResearchBudget(), mode="quick")

    first = await session.search(_text_request("current T1 League of Legends roster"))
    for index in range(13):
        await session.search(_text_request(f"distinct subject {index}"))
    second = await session.search(_text_request("T1 2026 starting lineup announcement"))

    assert len(first.operation_source_ids) == 5
    assert first.failures == ()
    assert [failure.code for failure in second.failures] == ["source_quota_exhausted"]
    assert second.operation_source_ids == ()
    # The wasted provider round trip is the other half of the cost: a search
    # that cannot admit anything must not spend one.
    assert len(session.source_registry.records) == 64
    assert text.calls == 13


@pytest.mark.asyncio
async def test_a_saturated_text_quota_still_lets_an_image_search_run() -> None:
    """Only the text half is exhausted; a visual search can still contribute."""

    text = FreshTextProvider()

    class OneImage:
        name = "brave"
        health_key = "brave:key"

        async def search(self, _request):
            return (
                ProviderImageCandidate(
                    provider="brave",
                    image_url="https://cdn.test/photo.png",
                    source_url="https://gallery.test/page",
                    rank=1,
                    width=1920,
                    height=1080,
                    confidence="high",
                    source_domain="gallery.test",
                ),
            )

    service = WebResearchService(
        resolver=ProviderResolver(text=(text,), images=(OneImage(),)),
        image_service=RecordingImageService(),
        now=lambda: datetime(2026, 9, 22, tzinfo=UTC),
    )
    scope = SCOPE.model_copy(update={"conversation_id": str(uuid4()), "user_id": str(uuid4())})
    session = service.new_session(scope, ResearchBudget(), mode="quick")

    for index in range(13):
        await session.search(_text_request(f"distinct subject {index}"))
    visual = await session.search(
        ResearchRequest(
            query="T1 official team photograph",
            objective="show the team",
            mode="quick",
            visual_intent="figure",
            image_query="T1 official team photo",
        )
    )

    assert "source_quota_exhausted" in [failure.code for failure in visual.failures]
    assert visual.operation_source_ids == ("S65",), "the image page still gets admitted"
    assert text.calls == 13, "a saturated text store must not make another text-provider call"


# -- batched image targets ---------------------------------------------------


class FakeClock:
    """Monotonic seconds that only move when a test or a sleep moves them."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class RecordingTargetImages:
    """One candidate per query; a behaviour per query stages failures and hangs."""

    name = "brave"
    health_key = "brave:targets"

    def __init__(self, clock: FakeClock, behaviours: dict | None = None) -> None:
        self.clock = clock
        self.behaviours = behaviours or {}
        self.requests: list[ResearchRequest] = []
        self.starts: list[float] = []
        self.cancelled = 0

    async def search(self, request):
        self.requests.append(request)
        self.starts.append(self.clock.now)
        behaviour = self.behaviours.get(request.image_query, 0.2)
        if isinstance(behaviour, BaseException):
            raise behaviour
        if behaviour == "hang":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        self.clock.now += behaviour
        slug = request.image_query.replace(" ", "-")
        return (
            ProviderImageCandidate(
                provider="brave",
                image_url=f"https://cdn.test/{slug}.png",
                source_url=f"https://pages.test/{slug}",
                rank=1,
            ),
        )


def _target_request(*queries: str) -> ResearchRequest:
    return ResearchRequest(
        query="Resident Evil iconic characters",
        objective="illustrate distinct character profiles",
        visual_intent="gallery",
        include_domains=("pages.test",),
        locale="vi-VN",
        image_targets=[
            {"label": f"Subject {query}", "query": query} for query in queries
        ],
    )


def _target_session(provider: RecordingTargetImages, clock: FakeClock):
    service = WebResearchService(
        resolver=ProviderResolver(images=(provider,)),
        now=lambda: datetime(2026, 11, 20, tzinfo=UTC),
        retry_backoff=lambda _attempt: None,
        clock=clock,
        sleep=clock.sleep,
    )
    return service.new_session(SCOPE, ResearchBudget(), mode="quick")


QUERIES = tuple(f"character {index} portrait" for index in range(1, 7))


@pytest.mark.asyncio
async def test_six_targets_make_six_spaced_single_attempts_in_order() -> None:
    clock = FakeClock()
    provider = RecordingTargetImages(clock)
    session = _target_session(provider, clock)

    cohorts, failures, providers = await session._search_image_targets(
        _target_request(*QUERIES)
    )

    assert [request.image_query for request in provider.requests] == list(QUERIES)
    assert all(request.image_targets == () for request in provider.requests)
    assert not any(request.allow_image_domain_probe for request in provider.requests)
    assert all(request.include_domains == ("pages.test",) for request in provider.requests)
    assert all(request.locale == "vi-VN" for request in provider.requests)
    assert [target.query for target, _candidates in cohorts] == list(QUERIES)
    assert all(len(candidates) == 1 for _target, candidates in cohorts)
    assert failures == ()
    assert providers == ("brave",)
    gaps = [
        later - earlier
        for earlier, later in zip(provider.starts, provider.starts[1:], strict=False)
    ]
    assert all(gap >= 1.0 for gap in gaps), gaps


@pytest.mark.asyncio
async def test_a_second_batch_only_uses_the_remaining_attempt_slots() -> None:
    clock = FakeClock()
    failing = QUERIES[1]
    provider = RecordingTargetImages(
        clock,
        {failing: ProviderFailure("invalid_response", provider="brave", retryable=False)},
    )
    session = _target_session(provider, clock)

    await session._search_image_targets(_target_request(*QUERIES[:4]))
    cohorts, failures, _providers = await session._search_image_targets(
        _target_request(QUERIES[0], "fresh one portrait", "fresh two portrait", "fresh three")
    )

    # Four attempts, the failed one included, then two more: six in total.
    assert [request.image_query for request in provider.requests] == [
        *QUERIES[:4],
        "fresh one portrait",
        "fresh two portrait",
    ]
    assert [target.query for target, _candidates in cohorts] == [
        QUERIES[0],
        "fresh one portrait",
        "fresh two portrait",
    ]
    assert cohorts[0][1][0].image_url.endswith("character-1-portrait.png"), (
        "an already-attempted query reuses its held result"
    )
    assert [failure.code for failure in failures] == ["image_target_limit"]


@pytest.mark.asyncio
async def test_rate_limit_stops_the_batch_and_keeps_completed_cohorts() -> None:
    clock = FakeClock()
    provider = RecordingTargetImages(
        clock,
        {QUERIES[1]: ProviderFailure("rate_limit", provider="brave", retryable=True)},
    )
    session = _target_session(provider, clock)

    cohorts, failures, _providers = await session._search_image_targets(
        _target_request(*QUERIES[:4])
    )

    assert len(provider.requests) == 2, "one attempt per target, then stop"
    assert [target.query for target, _candidates in cohorts] == [QUERIES[0]]
    assert [failure.code for failure in failures] == ["rate_limit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reset_seconds", [1, 3600])
async def test_target_batch_recovers_only_when_the_provider_reset_fits(reset_seconds) -> None:
    import json

    from app.ai.web_research.providers import BraveImageSearchProvider

    class Tool:
        def __init__(self):
            self.queries = []

        async def ainvoke(self, args):
            query = args["query"]
            self.queries.append(query)
            if self.queries == [QUERIES[0], QUERIES[1]]:
                return json.dumps(
                    {
                        "error": "rate limited",
                        "error_type": "rate_limit",
                        "retryable": True,
                        "retry_after_seconds": reset_seconds,
                    }
                )
            return json.dumps(
                {
                    "images": [
                        {
                            "url": "https://pages.test/art.png",
                            "source_url": "https://pages.test/source",
                        }
                    ]
                }
            )

    clock = FakeClock()
    tool = Tool()
    session = _target_session(BraveImageSearchProvider(tool), clock)

    cohorts, failures, _providers = await session._search_image_targets(
        _target_request(*QUERIES[:3])
    )

    if reset_seconds == 1:
        assert tool.queries == [QUERIES[0], QUERIES[1], QUERIES[1], QUERIES[2]]
        assert [target.query for target, _candidates in cohorts] == list(QUERIES[:3])
        assert len(clock.sleeps) == 3
        assert failures == ()
    else:
        assert tool.queries == list(QUERIES[:2])
        assert [target.query for target, _candidates in cohorts] == [QUERIES[0]]
        assert len(clock.sleeps) == 1
        assert [failure.code for failure in failures] == ["rate_limit"]


@pytest.mark.asyncio
async def test_the_deadline_stops_new_starts_and_keeps_completed_cohorts() -> None:
    clock = FakeClock()
    provider = RecordingTargetImages(clock, {query: 5.0 for query in QUERIES})
    session = _target_session(provider, clock)

    cohorts, failures, _providers = await session._search_image_targets(
        _target_request(*QUERIES)
    )

    assert len(provider.requests) == 3
    assert [target.query for target, _candidates in cohorts] == list(QUERIES[:3])
    assert [failure.code for failure in failures] == ["image_target_deadline"]


@pytest.mark.asyncio
async def test_the_deadline_cuts_an_in_flight_call_short() -> None:
    clock = FakeClock()
    provider = RecordingTargetImages(clock, {QUERIES[0]: 11.95, QUERIES[1]: "hang"})
    session = _target_session(provider, clock)

    cohorts, failures, _providers = await asyncio.wait_for(
        session._search_image_targets(_target_request(*QUERIES[:3])), timeout=5
    )

    assert [target.query for target, _candidates in cohorts] == [QUERIES[0]]
    assert [failure.code for failure in failures] == ["image_target_deadline"]
    assert provider.cancelled == 1
    assert len(provider.requests) == 2


@pytest.mark.asyncio
async def test_cancellation_propagates_out_of_a_target_batch() -> None:
    clock = FakeClock()
    provider = RecordingTargetImages(clock, {QUERIES[0]: "hang"})
    session = _target_session(provider, clock)

    task = asyncio.create_task(session._search_image_targets(_target_request(*QUERIES[:2])))
    while not provider.requests:
        await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.cancelled == 1
    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_a_target_cut_off_by_the_deadline_can_be_asked_again() -> None:
    """A deadline is not the provider's answer; a silent skip would lose the subject."""

    clock = FakeClock()
    provider = RecordingTargetImages(clock, {QUERIES[0]: 11.95, QUERIES[1]: "hang"})
    session = _target_session(provider, clock)
    await asyncio.wait_for(
        session._search_image_targets(_target_request(*QUERIES[:2])), timeout=5
    )
    provider.behaviours[QUERIES[1]] = 0.2

    cohorts, failures, _providers = await session._search_image_targets(
        _target_request(QUERIES[0], QUERIES[1])
    )

    assert [request.image_query for request in provider.requests] == [
        QUERIES[0],
        QUERIES[1],
        QUERIES[1],
    ]
    assert [target.query for target, _candidates in cohorts] == [QUERIES[0], QUERIES[1]]
    assert failures == ()
    assert session._image_target_attempts == 3, "the cut-off attempt stays charged"


@pytest.mark.asyncio
async def test_a_rate_limited_target_can_be_asked_again() -> None:
    clock = FakeClock()
    provider = RecordingTargetImages(
        clock,
        {QUERIES[1]: ProviderFailure("rate_limit", provider="brave", retryable=True)},
    )
    session = _target_session(provider, clock)
    await session._search_image_targets(_target_request(*QUERIES[:3]))
    del provider.behaviours[QUERIES[1]]

    cohorts, _failures, _providers = await session._search_image_targets(
        _target_request(QUERIES[1], QUERIES[2])
    )

    assert [target.query for target, _candidates in cohorts] == [QUERIES[1], QUERIES[2]]


@pytest.mark.asyncio
async def test_a_cancelled_target_can_be_asked_again() -> None:
    clock = FakeClock()
    provider = RecordingTargetImages(clock, {QUERIES[0]: "hang"})
    session = _target_session(provider, clock)
    task = asyncio.create_task(session._search_image_targets(_target_request(*QUERIES[:2])))
    while not provider.requests:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    provider.behaviours[QUERIES[0]] = 0.2

    cohorts, _failures, _providers = await session._search_image_targets(
        _target_request(*QUERIES[:2])
    )

    assert [target.query for target, _candidates in cohorts] == list(QUERIES[:2])


@pytest.mark.asyncio
async def test_a_target_the_provider_answered_is_not_asked_again() -> None:
    """A definitive answer -- empty or a non-retryable error -- stays settled."""

    clock = FakeClock()
    provider = RecordingTargetImages(
        clock,
        {QUERIES[1]: ProviderFailure("invalid_response", provider="brave", retryable=False)},
    )
    session = _target_session(provider, clock)
    await session._search_image_targets(_target_request(*QUERIES[:2]))

    await session._search_image_targets(_target_request(*QUERIES[:2]))

    assert len(provider.requests) == 2
