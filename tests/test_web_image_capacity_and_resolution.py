"""Image candidates must survive a full text search, and publish at full size.

These three properties were all silently false: a text search that filled the
source budget starved every image page out of the registry, the adapter chose
the provider's 500px proxy over the original, and neither loss was reported.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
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
from app.ai.web_research.grounding import GroundingParser
from app.ai.web_research.providers import BraveImageSearchProvider, ProviderResolver
from app.ai.web_research.service import WebResearchService
from app.services.web_image_service import FetchedWebImage, WebImageRejected

FIXTURES = Path(__file__).parent / "fixtures" / "web_research"


def _brave(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class _Tool:
    def __init__(self, payload: object) -> None:
        self.payload = payload

    async def ainvoke(self, _args: dict) -> str:
        return json.dumps(self.payload)


class SaturatingText:
    """Returns exactly the source budget, as Tavily does for max_results."""

    name = "tavily"
    health_key = "tavily:test"

    def __init__(self, count: int) -> None:
        self.count = count

    async def search(self, _request, *, query_index: int):
        return tuple(
            ProviderSource(
                provider="tavily",
                url=f"https://news{index}.test/article",
                title=f"Article {index}",
                snippet="text evidence",
                rank=index,
                query_index=query_index,
            )
            for index in range(1, self.count + 1)
        )


class UnrelatedImages:
    """Image pages that share no host with the text results, as in production."""

    name = "brave"
    health_key = "brave:test"

    def __init__(self, count: int = 6) -> None:
        self.count = count

    async def search(self, _request):
        return tuple(
            ProviderImageCandidate(
                provider="brave",
                image_url=f"https://cdn{index}.test/original.png",
                preview_url=f"https://proxy.test/thumb{index}.png",
                source_url=f"https://gallery{index}.test/page",
                title=f"Image {index}",
                rank=index,
            )
            for index in range(1, self.count + 1)
        )


class ScriptedImages:
    """Serves one cohort per search, so a session can be searched twice."""

    name = "brave"
    health_key = "brave:test"

    def __init__(self, *cohorts: tuple[ProviderImageCandidate, ...]) -> None:
        self.cohorts = list(cohorts)
        self.calls = 0

    async def search(self, _request):
        cohort = self.cohorts[min(self.calls, len(self.cohorts) - 1)]
        self.calls += 1
        return cohort


def _candidate(
    name: str,
    *,
    width: int,
    height: int,
    rank: int = 1,
    confidence: str | None = None,
    host: str = "gallery.test",
) -> ProviderImageCandidate:
    """A candidate whose declared size is encoded in its image URL.

    The published record's dimensions come from the fetched bytes, not from
    these declared ones, so the fake image service reads them back out of the
    URL to keep the two halves honest.
    """

    return ProviderImageCandidate(
        provider="brave",
        image_url=f"https://cdn.test/{name}-{width}x{height}.png",
        source_url=f"https://{host}/{name}",
        title=name,
        width=width,
        height=height,
        rank=rank,
        confidence=confidence,
        source_domain=host,
    )


def _declared_size(url: str) -> tuple[int, int]:
    width, _, height = url.rsplit("-", 1)[-1].removesuffix(".png").partition("x")
    return int(width), int(height)


class RecordingImageService:
    max_bytes = 5_000_000

    def __init__(self, *, failing: set[str] | None = None) -> None:
        self.failing = failing or set()
        self.fetched: list[str] = []
        self.registered: list[str] = []
        self.released: list[object] = []

    async def fetch_url(self, url: str, *, provider: str, max_bytes: int | None = None):
        self.fetched.append(url)
        if url in self.failing:
            raise WebImageRejected("upstream_status")
        if "-" in url and url.endswith(".png"):
            try:
                width, height = _declared_size(url)
            except ValueError:
                width, height = 1600, 900
        else:
            width, height = 1600, 900
        return _png(url, width=width, height=height)

    async def register(self, **kwargs):
        self.registered.append(str(kwargs.get("upstream_url")))
        return SimpleNamespace(id=uuid4(), **kwargs)

    async def release_references(self, ids, **_scope):
        self.released.extend(ids)


def _png(seed: str, *, width: int, height: int) -> FetchedWebImage:
    """Distinct bytes per URL, so the digest de-duplication does not collapse them."""

    from hashlib import sha256
    from io import BytesIO

    from PIL import Image

    tint = sha256(seed.encode()).digest()
    image = Image.new("RGB", (width, height), color=(tint[0], tint[1], tint[2]))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return FetchedWebImage(
        content=buffer.getvalue(), media_type="image/png", width=width, height=height
    )


def _scope() -> ResearchScope:
    return ResearchScope(
        conversation_id=str(uuid4()), user_id=str(uuid4()), logical_turn_id=str(uuid4())
    )


async def _run(
    *,
    text_count: int,
    mode: str = "quick",
    visual_intent: str = "figure",
    image_query: str | None = "the subject",
    image_service: RecordingImageService | None = None,
    image_count: int = 6,
):
    service = WebResearchService(
        resolver=ProviderResolver(
            text=(SaturatingText(text_count),), images=(UnrelatedImages(image_count),)
        ),
        image_service=image_service or RecordingImageService(),
        now=lambda: datetime(2026, 9, 16, tzinfo=UTC),
    )
    session = service.new_session(_scope(), ResearchBudget(), mode=mode)
    bundle = await session.search(
        ResearchRequest(
            query="a concrete subject",
            objective="show the subject",
            mode=mode,
            visual_intent=visual_intent,
            image_query=image_query,
        )
    )
    return session, bundle


def _scripted_session(
    *cohorts: tuple[ProviderImageCandidate, ...],
    text_count: int = 1,
    visual_intent: str = "figure",
    image_service: RecordingImageService | None = None,
):
    service = WebResearchService(
        resolver=ProviderResolver(
            text=(SaturatingText(text_count),), images=(ScriptedImages(*cohorts),)
        ),
        image_service=image_service or RecordingImageService(),
        now=lambda: datetime(2026, 9, 16, tzinfo=UTC),
    )
    session = service.new_session(_scope(), ResearchBudget(), mode="quick")
    return session, visual_intent


async def _search(session, visual_intent: str, *, query: str, domains: tuple[str, ...] = ()):
    """One search. A distinct scope keeps the budget from refusing a rerun.

    ``ResearchBudget.reserve_search`` refuses a near-duplicate query unless the
    scope tuple differs, so a second search that only rewords the first is
    refused with ``duplicate_query`` for reasons that have nothing to do with
    the catalog.
    """

    return await session.search(
        ResearchRequest(
            query=query,
            objective="show the subject",
            mode="quick",
            visual_intent=visual_intent,
            image_query=query,
            include_domains=domains,
        )
    )


def _cards_and_photo() -> tuple[ProviderImageCandidate, ...]:
    """The reported T1 shape: small roster cards ahead of the real photo.

    Every candidate carries a confidence because Brave grades every result.
    A cohort that mixes graded and ungraded candidates is not a shape the
    provider produces, and ordering one against the other proves nothing.
    """

    return (
        _candidate("card-one", width=140, height=140, rank=1, confidence="medium"),
        _candidate("card-two", width=140, height=140, rank=2, confidence="medium"),
        _candidate("card-three", width=140, height=140, rank=3, confidence="medium"),
        _candidate("team-photo", width=1200, height=675, rank=4, confidence="high"),
    )


@pytest.mark.asyncio
async def test_a_full_text_search_does_not_starve_image_candidates() -> None:
    """The regression: five Tavily results used to consume all five slots."""

    session, bundle = await _run(text_count=5)
    urls = {str(source.url) for source in bundle.sources}

    assert all(f"https://news{index}.test/article" in urls for index in range(1, 6))
    assert all(f"https://gallery{index}.test/page" in urls for index in range(1, 5))
    assert len(session.source_registry.records) == 5 + 4
    assert [image.candidate_id for image in bundle.images] == ["I1", "I2", "I3", "I4"]


@pytest.mark.asyncio
async def test_a_larger_photo_outranks_small_cards_that_arrived_first() -> None:
    """Provider rank is the last tie-breaker, not the first signal."""

    session, intent = _scripted_session(_cards_and_photo())

    bundle = await _search(session, intent, query="the subject")

    assert (bundle.images[0].width, bundle.images[0].height) == (1200, 675)
    assert list(session.prepared_images) == ["I1", "I2", "I3", "I4"]


@pytest.mark.asyncio
async def test_latest_results_lead_but_older_images_fill_spare_window_slots() -> None:
    session, intent = _scripted_session(
        _cards_and_photo(),
        (
            _candidate("thumb-one", width=100, height=100, rank=1, confidence="low"),
            _candidate("thumb-two", width=100, height=100, rank=2, confidence="low"),
        ),
    )

    await _search(session, intent, query="the subject")
    photo_id = next(
        candidate_id
        for candidate_id, prepared in session.prepared_images.items()
        if prepared.record.width == 1200
    )
    bundle = await _search(session, intent, query="a different subject", domains=("gallery.test",))

    assert photo_id in session.prepared_images
    assert [image.width for image in bundle.images[:2]] == [100, 100]
    assert len(bundle.images) == 4


@pytest.mark.asyncio
async def test_targeted_images_enter_a_window_full_of_larger_older_images() -> None:
    session, intent = _scripted_session(
        tuple(_candidate(f"doric-{n}", width=1600, height=900) for n in range(4)),
        tuple(_candidate(f"ionic-{n}", width=640, height=480) for n in range(4)),
    )
    await _search(session, intent, query="Doric capital photographs")
    session.model_evidence_blocks()

    bundle = await _search(session, intent, query="Ionic capitals with volutes")

    assert len(bundle.images) == 4
    assert all(image.title.startswith("ionic-") for image in bundle.images)


@pytest.mark.asyncio
async def test_uninspected_results_do_not_exhaust_followup_source_capacity() -> None:
    cohorts = [
        tuple(_candidate(f"{subject}-{n}", width=800, height=600) for n in range(8))
        for subject in ("doric", "ionic", "corinthian", "composite")
    ]
    session, intent = _scripted_session(*cohorts)
    for subject in ("doric", "ionic", "corinthian", "composite"):
        bundle = await _search(session, intent, query=f"{subject} capital photographs")
        assert all(image.title.startswith(subject) for image in bundle.images)
        assert bundle.failures == ()
        session.model_evidence_blocks()

    assert len(session.source_registry.records) == 1 + 4 * 4


@pytest.mark.asyncio
async def test_revisited_inspected_photo_reuses_its_reference_and_budget() -> None:
    ionic = _candidate("ionic", width=500, height=345)
    images = RecordingImageService()
    session, intent = _scripted_session(
        (ionic,),
        tuple(_candidate(f"doric-{n}", width=1600, height=900) for n in range(4)),
        (ionic,),
        image_service=images,
    )
    await _search(session, intent, query="Ionic capital photograph")
    session.model_evidence_blocks()
    reference = session.prepared_images["I1"].reference_id
    await _search(session, intent, query="Doric capitals comparison")
    session.model_evidence_blocks()
    held_bytes = session._model_image_bytes

    bundle = await _search(session, intent, query="Greek volutes", domains=("gallery.test",))

    assert bundle.images[0].candidate_id == "I1"
    assert session.prepared_images["I1"].reference_id == reference
    assert images.fetched.count(ionic.image_url) == 1
    assert session._model_image_bytes == held_bytes
    assert held_bytes == sum(len(image.preview) for image in session._held_images().values())


@pytest.mark.asyncio
async def test_an_inspected_image_can_still_be_selected_after_a_later_search() -> None:
    session, intent = _scripted_session(
        (_candidate("ionic", width=500, height=345),),
        tuple(_candidate(f"doric-{n}", width=1600, height=900) for n in range(4)),
    )
    await _search(session, intent, query="Ionic capital photograph")
    session.model_evidence_blocks()
    source_id = session.prepared_images["I1"].record.source_id
    await _search(session, intent, query="Doric capitals comparison")

    resolution = GroundingParser(session).resolve(f"Ionic [[image:I1]] [[source:{source_id}]]")

    assert resolution.selected_image_ids == ("I1",)
    assert resolution.warnings == ()


@pytest.mark.asyncio
async def test_a_better_later_cohort_enters_a_full_window_and_evicts_the_weakest() -> None:
    image_service = RecordingImageService()
    session, intent = _scripted_session(
        _cards_and_photo(),
        (_candidate("official", width=1920, height=1080, rank=1, confidence="high", host="t1.gg"),),
        image_service=image_service,
    )

    await _search(session, intent, query="the subject")
    before = dict(session.prepared_images)
    evicted_id = "I4"
    evicted_reference = before[evicted_id].reference_id

    # Unrestricted: a restricted search shows only its own domain, so it would
    # drop the older previews instead of rotating them.
    bundle = await _search(session, intent, query="the official subject")

    assert (bundle.images[0].width, bundle.images[0].height) == (1920, 1080)
    # Retained candidates keep the IDs the model was already shown.
    assert list(session.prepared_images) == ["I5", "I1", "I2", "I3"]
    assert evicted_id not in session.prepared_images
    assert image_service.released == [evicted_reference]


@pytest.mark.asyncio
async def test_an_evicted_candidate_id_is_never_rebound_to_different_bytes() -> None:
    session, intent = _scripted_session(
        _cards_and_photo(),
        (_candidate("official", width=1920, height=1080, rank=1, confidence="high", host="t1.gg"),),
    )

    await _search(session, intent, query="the subject")
    retired = session.prepared_images["I4"].record.digest
    await _search(session, intent, query="the official subject", domains=("t1.gg",))

    assert "I4" not in session.prepared_images
    assert all(prepared.record.digest != retired for prepared in session.prepared_images.values())


@pytest.mark.asyncio
async def test_an_evicted_candidate_cannot_be_selected_through_grounding() -> None:
    session, intent = _scripted_session(
        _cards_and_photo(),
        (_candidate("official", width=1920, height=1080, rank=1, confidence="high", host="t1.gg"),),
    )

    await _search(session, intent, query="the subject")
    await _search(session, intent, query="the official subject", domains=("t1.gg",))

    resolution = GroundingParser(session).resolve("Look [[image:I4]] [[source:S1]]")

    assert resolution.selected_image_ids == ()
    assert resolution.rich_items == ()
    assert [warning["code"] for warning in resolution.warnings] == ["unknown_image_id"]


@pytest.mark.asyncio
async def test_agentic_mode_also_reserves_image_capacity() -> None:
    _session, bundle = await _run(text_count=8, mode="agentic")

    assert len(bundle.images) == 4


@pytest.mark.asyncio
async def test_gallery_intent_admits_eight_image_pages() -> None:
    _session, bundle = await _run(text_count=5, visual_intent="gallery", image_count=8)

    assert len(bundle.images) == 8


@pytest.mark.asyncio
async def test_over_supply_is_counted_but_is_not_a_failure() -> None:
    """Providers always return more than the intent's slots; that is not an alarm.

    Twelve exceeds ``max_candidate_pool`` (8), so four are omitted at the
    catalog boundary. The four that sit in the catalog outside the active
    window are *retained for a later window*, not omitted.
    """

    _session, bundle = await _run(text_count=5, image_count=12)

    assert bundle.omitted_image_count == 4
    assert bundle.failures == ()
    assert bundle.status == "success"


@pytest.mark.asyncio
async def test_losing_every_candidate_is_reported() -> None:
    class UnusablePages(UnrelatedImages):
        async def search(self, _request):
            return tuple(
                candidate.model_copy(update={"source_url": "https://localhost/page"})
                for candidate in await super().search(_request)
            )

    service = WebResearchService(
        resolver=ProviderResolver(text=(SaturatingText(5),), images=(UnusablePages(6),)),
        image_service=RecordingImageService(),
        now=lambda: datetime(2026, 9, 16, tzinfo=UTC),
    )
    session = service.new_session(_scope(), ResearchBudget(), mode="quick")

    bundle = await session.search(
        ResearchRequest(
            query="a concrete subject",
            objective="show the subject",
            mode="quick",
            visual_intent="figure",
            image_query="the subject",
        )
    )

    assert bundle.images == ()
    assert bundle.omitted_image_count == 6
    assert [failure.code for failure in bundle.failures] == ["image_source_capacity"]


@pytest.mark.asyncio
async def test_visual_intent_without_an_image_query_searches_for_the_subject() -> None:
    _session, bundle = await _run(text_count=5, image_query=None)

    assert len(bundle.images) == 4
    assert bundle.failures == ()


async def test_image_query_without_visual_intent_searches_for_images() -> None:
    _session, bundle = await _run(
        text_count=5,
        visual_intent="none",
        image_query="Yamaha Mio M3 motorcycle photo",
    )

    assert len(bundle.images) == 4
    assert bundle.visual_intent == "figure"


async def test_visual_followup_can_reuse_the_text_query_once() -> None:
    service = WebResearchService(
        resolver=ProviderResolver(
            text=(SaturatingText(5),), images=(UnrelatedImages(2),)
        ),
        image_service=RecordingImageService(),
        now=lambda: datetime(2026, 9, 16, tzinfo=UTC),
    )
    session = service.new_session(_scope(), ResearchBudget(), mode="quick")
    first = await session.search(
        ResearchRequest(query="Yamaha Mio M3", objective="identify the model")
    )
    second = await session.search(
        ResearchRequest(
            query="Yamaha Mio M3",
            objective="show the motorcycle",
            visual_intent="figure",
            image_query="Yamaha Mio M3 motorcycle photo",
        )
    )
    repeated = await session.search(
        ResearchRequest(
            query="Yamaha Mio M3",
            objective="show the motorcycle",
            visual_intent="figure",
            image_query="Yamaha Mio M3 motorcycle photo",
        )
    )

    assert first.images == ()
    assert len(second.images) == 2
    assert [failure.code for failure in repeated.failures] == ["duplicate_query"]


@pytest.mark.asyncio
async def test_publication_fetches_the_original_not_the_proxy_thumbnail() -> None:
    image_service = RecordingImageService()

    _session, _bundle = await _run(text_count=5, image_service=image_service)

    assert all(url.startswith("https://cdn") for url in image_service.registered)
    assert not any(url.startswith("https://proxy.test") for url in image_service.registered)


@pytest.mark.asyncio
async def test_an_unfetchable_original_falls_back_to_the_provider_preview() -> None:
    image_service = RecordingImageService(failing={"https://cdn1.test/original.png"})

    _session, bundle = await _run(text_count=5, image_service=image_service, image_count=1)

    assert "https://proxy.test/thumb1.png" in image_service.registered
    assert len(bundle.images) == 1


@pytest.mark.asyncio
async def test_model_sees_a_downscaled_preview_not_the_full_publication_bytes() -> None:
    session, _bundle = await _run(text_count=5, image_count=1)

    blocks = session.model_evidence_blocks()
    prepared = session.prepared_images["I1"]

    assert len(prepared.preview) < len(prepared.content)
    assert prepared.record.width == 1600, "the published record keeps full resolution"
    assert blocks[1]["image_url"]["url"].startswith(f"data:{prepared.preview_mime};base64,")


@pytest.mark.asyncio
async def test_brave_adapter_prefers_the_original_over_the_proxy() -> None:
    request = ResearchRequest(
        query="graphics card",
        objective="show the card",
        visual_intent="figure",
        image_query="graphics card photo",
    )

    images = await BraveImageSearchProvider(_Tool(_brave("brave_images_success.json"))).search(
        request
    )

    assert images[0].image_url.startswith("https://")
    assert "imgs.search.brave.com" not in images[0].image_url
    assert images[0].preview_url is not None
    assert "imgs.search.brave.com" in images[0].preview_url


@pytest.mark.asyncio
async def test_brave_adapter_keeps_the_proxy_when_the_original_is_smaller() -> None:
    """Wikipedia hands Brave a 250px thumb; the 500px proxy is the better image."""

    request = ResearchRequest(
        query="release interface",
        objective="show the interface",
        visual_intent="figure",
        image_query="release interface screenshot",
    )

    images = await BraveImageSearchProvider(
        _Tool(_brave("brave_images_small_original.json"))
    ).search(request)

    assert "imgs.search.brave.com" in images[0].image_url


@pytest.mark.asyncio
async def test_a_candidate_label_names_its_dimensions_and_domain() -> None:
    """Only server-normalized facts. Retrieved titles stay untrusted evidence."""

    session, intent = _scripted_session(
        (_candidate("official", width=1920, height=1080, rank=1, confidence="high", host="t1.gg"),)
    )

    await _search(session, intent, query="the subject")
    blocks = session.model_evidence_blocks()

    assert blocks[0]["text"].startswith(
        "Image candidate I1; source S1; 1920x1080; domain t1.gg."
    )


@pytest.mark.asyncio
async def test_a_failed_reference_release_does_not_lose_the_search() -> None:
    """Eviction cleanup is best effort; the TTL sweep is the real backstop.

    The release is a database write in the middle of a successful search. If
    it can throw the search away, a turn loses evidence it already paid the
    budget for -- and the references leak anyway, because the state was
    mutated before the await.
    """

    class HostileRelease(RecordingImageService):
        async def release_references(self, ids, **_scope):
            raise RuntimeError("database unavailable")

    session, intent = _scripted_session(
        _cards_and_photo(),
        (_candidate("official", width=1920, height=1080, rank=1, confidence="high", host="t1.gg"),),
        image_service=HostileRelease(),
    )

    await _search(session, intent, query="the subject")
    bundle = await _search(session, intent, query="the official subject", domains=("t1.gg",))

    assert (bundle.images[0].width, bundle.images[0].height) == (1920, 1080)
    assert "I4" not in session.prepared_images


@pytest.mark.asyncio
async def test_a_candidate_that_cannot_be_fetched_is_not_retried_every_search() -> None:
    """Omitted means "never offered", so it is counted once, not per search."""

    dead = _candidate("dead", width=1920, height=1080, rank=1, confidence="high")
    image_service = RecordingImageService(failing={dead.image_url})
    session, intent = _scripted_session(
        (dead, *_cards_and_photo()),
        (_candidate("late", width=800, height=600, rank=1, confidence="medium"),),
        image_service=image_service,
    )

    first = await _search(session, intent, query="the subject")
    second = await _search(session, intent, query="a later subject", domains=("gallery.test",))

    assert image_service.fetched.count(dead.image_url) == 1
    assert second.omitted_image_count == first.omitted_image_count
    assert [failure.code for failure in second.failures] == []


@pytest.mark.asyncio
async def test_only_prepared_candidates_take_image_source_capacity() -> None:
    """Unused raw results leave citation capacity for targeted follow-ups."""

    _session, bundle = await _run(text_count=5, image_count=12)
    image_pages = [
        source for source in bundle.sources if "gallery" in str(source.url)
    ]

    assert len(image_pages) == 4, "only usable images consume image-source quota"


@pytest.mark.asyncio
async def test_a_deliberate_open_still_fits_once_the_catalog_is_full() -> None:
    """Registry capacity reserves headroom for the opens the mode allows.

    Without it a saturated catalog silently swallowed a fresh ``web_open``:
    admit dropped the URL, resolve returned None, and the deliberate read
    never reached the model or the transcript.
    """

    class Opener:
        name = "tavily"
        health_key = "tavily:test"

        async def open(self, urls, question, *, query_index: int):
            return PageOpenResult(sources=tuple(
                ProviderSource(
                    provider="tavily",
                    url=url,
                    title="Opened",
                    snippet="the deliberate read",
                    rank=rank,
                    query_index=query_index,
                )
                for rank, url in enumerate(urls, start=1)
            ))

    service = WebResearchService(
        resolver=ProviderResolver(
            text=(SaturatingText(5),),
            images=(
                ScriptedImages(
                    tuple(_candidate(f"first-{n}", width=800, height=600) for n in range(4)),
                    tuple(_candidate(f"second-{n}", width=800, height=600) for n in range(4)),
                ),
            ),
            openers=(Opener(),),
        ),
        image_service=RecordingImageService(),
        max_candidate_catalog=8,
        now=lambda: datetime(2026, 9, 16, tzinfo=UTC),
    )
    session = service.new_session(_scope(), ResearchBudget(), mode="quick")
    await session.search(
        ResearchRequest(
            query="a concrete subject",
            objective="show the subject",
            mode="quick",
            visual_intent="figure",
            image_query="the subject",
        )
    )
    await _search(session, "figure", query="another detail", domains=("gallery.test",))
    assert len(session.source_registry.records) == 5 + 8

    bundle = await session.open(["https://fresh-page.test/article"], "What does it say?")

    assert [item.source_id for item in bundle.sources if item.status == "opened"] == ["S14"]
    assert bundle.operation_source_ids == ("S14",)


# -- batched image targets: one slot per subject before any extras -----------


class _NoWaitClock:
    """Monotonic seconds that advance only through the session's own sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


class TargetImages:
    """Serves a cohort per requested query, and records the queries asked."""

    name = "brave"
    health_key = "brave:targets"

    def __init__(self, cohorts: dict[str, tuple[ProviderImageCandidate, ...]]) -> None:
        self.cohorts = cohorts
        self.queries: list[str] = []

    async def search(self, request):
        self.queries.append(request.image_query)
        return self.cohorts.get(request.image_query, ())


class ConcurrencyImageService(RecordingImageService):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.active = 0
        self.max_active = 0

    async def fetch_url(self, url: str, *, provider: str, max_bytes: int | None = None):
        import asyncio

        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0)
            return await super().fetch_url(url, provider=provider, max_bytes=max_bytes)
        finally:
            self.active -= 1


SUBJECTS = ("A", "B", "C", "D", "E", "F")


def _subject_query(subject: str) -> str:
    return f"subject {subject} in-game portrait"


def _subject_candidate(subject: str, index: int, *, width: int, height: int):
    return _candidate(f"{subject}-{index}", width=width, height=height, rank=index + 1)


def _batch_request(*subjects: str, query: str = "six iconic characters") -> ResearchRequest:
    return ResearchRequest(
        query=query,
        objective="illustrate each character profile",
        mode="quick",
        visual_intent="gallery",
        image_targets=[
            {"label": f"Subject {subject}", "query": _subject_query(subject)}
            for subject in subjects
        ],
    )


def _batch_session(
    cohorts: dict[str, tuple[ProviderImageCandidate, ...]],
    *,
    image_service: RecordingImageService | None = None,
    text: object | None = None,
    images_class: type[TargetImages] = TargetImages,
    **service_options,
):
    clock = _NoWaitClock()
    images = images_class(
        {_subject_query(subject): cohort for subject, cohort in cohorts.items()}
    )
    service = WebResearchService(
        resolver=ProviderResolver(text=(text or SaturatingText(1),), images=(images,)),
        image_service=image_service or RecordingImageService(),
        now=lambda: datetime(2026, 11, 20, tzinfo=UTC),
        clock=clock,
        sleep=clock.sleep,
        **service_options,
    )
    return service.new_session(_scope(), ResearchBudget(), mode="quick"), images


def _six_subject_cohorts() -> dict[str, tuple[ProviderImageCandidate, ...]]:
    cohorts = {"A": tuple(_subject_candidate("A", n, width=1600, height=900) for n in range(8))}
    cohorts.update(
        {
            subject: (_subject_candidate(subject, 0, width=700, height=500),)
            for subject in SUBJECTS[1:]
        }
    )
    return cohorts


def _titles(bundle) -> list[str]:
    return [image.title for image in bundle.images]


@pytest.mark.asyncio
async def test_two_visual_subjects_can_offer_the_fourth_usable_result_without_another_search():
    cohorts = {
        subject: (
            _subject_candidate(subject, 0, width=120, height=80),
            *(_subject_candidate(subject, n, width=1280, height=720) for n in range(1, 5)),
        )
        for subject in ("A", "B")
    }
    session, images = _batch_session(cohorts)

    bundle = await session.search(_batch_request("A", "B"))

    assert images.queries == [_subject_query("A"), _subject_query("B")]
    assert len(bundle.images) == 8
    assert {"A-4", "B-4"} <= set(_titles(bundle))
    assert len(session.service.image_service.fetched) <= session.service.max_candidate_pool


@pytest.mark.asyncio
async def test_six_targets_each_get_the_first_six_preview_slots_in_order() -> None:
    """The coverage defect: eight large A images used to take every slot."""

    image_service = ConcurrencyImageService()
    session, images = _batch_session(_six_subject_cohorts(), image_service=image_service)

    bundle = await session.search(_batch_request(*SUBJECTS))

    assert images.queries == [_subject_query(subject) for subject in SUBJECTS]
    assert _titles(bundle)[:6] == [f"{subject}-0" for subject in SUBJECTS]
    assert bundle.visual_intent == "gallery"
    assert bundle.failures == ()
    # The existing bounds still hold.
    assert len(session._candidate_catalog) <= session._image_catalog_capacity
    assert len(image_service.fetched) <= session.service.max_candidate_pool
    assert image_service.max_active <= session.service.max_image_concurrency
    assert session._model_image_bytes <= session.service.max_model_bytes
    assert session._downloaded_image_bytes <= session.service.max_download_bytes
    assert session._admitted_image_sources <= session._image_catalog_capacity


@pytest.mark.asyncio
async def test_each_target_prefers_relevant_results_and_varied_sources_at_usable_resolution():
    cohorts = {
        "A": (
            _candidate("scene", width=900, height=600, rank=1, host="studio.test"),
            _candidate("studio-copy", width=1000, height=800, rank=2, host="www.studio.test"),
            _candidate("independent", width=800, height=500, rank=3, host="museum.test"),
            _candidate("large-repost", width=1800, height=1200, rank=7, host="studio.test"),
        ),
        "B": (_subject_candidate("B", 0, width=900, height=500),),
    }
    session, _images = _batch_session(cohorts)

    bundle = await session.search(_batch_request("A", "B"))

    assert _titles(bundle)[:4] == ["scene", "B-0", "independent", "studio-copy"]


@pytest.mark.asyncio
async def test_a_target_whose_first_url_fails_is_filled_by_its_next_candidate() -> None:
    cohorts = _six_subject_cohorts()
    dead = _subject_candidate("B", 0, width=1200, height=900)
    cohorts["B"] = (dead, _subject_candidate("B", 1, width=700, height=500))
    session, _images = _batch_session(
        cohorts, image_service=RecordingImageService(failing={dead.image_url})
    )

    bundle = await session.search(_batch_request(*SUBJECTS))

    assert _titles(bundle)[:6] == ["A-0", "B-1", "C-0", "D-0", "E-0", "F-0"]
    assert [failure.code for failure in bundle.failures] == ["upstream_status"]


@pytest.mark.asyncio
async def test_a_target_without_a_valid_candidate_cedes_its_slot_to_an_alternative() -> None:
    cohorts = _six_subject_cohorts()
    dead = _subject_candidate("B", 0, width=1200, height=900)
    cohorts["B"] = (dead,)
    session, _images = _batch_session(
        cohorts, image_service=RecordingImageService(failing={dead.image_url})
    )

    bundle = await session.search(_batch_request(*SUBJECTS))

    assert _titles(bundle)[:6] == ["A-0", "C-0", "D-0", "E-0", "F-0", "A-1"]


@pytest.mark.asyncio
async def test_identical_bytes_from_two_targets_register_one_reference() -> None:
    cohorts = _six_subject_cohorts()
    shared_image = "https://cdn.test/shared-700x500.png"
    cohorts["C"] = (
        _subject_candidate("C", 0, width=700, height=500).model_copy(
            update={"image_url": shared_image}
        ),
    )
    cohorts["D"] = (
        _subject_candidate("D", 0, width=700, height=500).model_copy(
            update={"image_url": shared_image}
        ),
        _subject_candidate("D", 1, width=700, height=500),
    )
    image_service = RecordingImageService()
    session, _images = _batch_session(cohorts, image_service=image_service)

    bundle = await session.search(_batch_request(*SUBJECTS))

    assert image_service.registered.count(shared_image) == 1
    assert _titles(bundle)[:6] == ["A-0", "B-0", "C-0", "D-1", "E-0", "F-0"]
    assert len({image.digest for image in bundle.images}) == len(bundle.images)


@pytest.mark.asyncio
async def test_a_candidate_shared_by_two_targets_is_allocated_once() -> None:
    cohorts = _six_subject_cohorts()
    shared = _subject_candidate("C", 0, width=700, height=500)
    cohorts["D"] = (shared, _subject_candidate("D", 1, width=700, height=500))
    session, _images = _batch_session(cohorts)

    bundle = await session.search(_batch_request(*SUBJECTS))

    assert _titles(bundle)[:6] == ["A-0", "B-0", "C-0", "D-1", "E-0", "F-0"]
    blocks = session.model_evidence_blocks()
    labels = [block["text"] for block in blocks if block["type"] == "text"]
    assert "Requested subject: Subject C." in labels[2]
    assert "Requested subject: Subject D." in labels[3]


@pytest.mark.asyncio
async def test_each_label_names_the_target_of_the_pixels_that_follow_it() -> None:
    session, _images = _batch_session(_six_subject_cohorts())
    await session.search(_batch_request(*SUBJECTS))

    blocks = session.model_evidence_blocks()

    pairs = list(zip(blocks[::2], blocks[1::2], strict=True))
    assert len(pairs) == 8
    for (label, pixels), (candidate_id, prepared), subject in zip(
        pairs, session.prepared_images.items(), (*SUBJECTS, "A", "A"), strict=True
    ):
        assert pixels["type"] == "image_url"
        assert label["text"].startswith(f"Image candidate {candidate_id}; source ")
        assert (
            f"Requested subject: Subject {subject}. "
            f"Requested visual: {_subject_query(subject)}." in label["text"]
        )
        assert prepared.record.title.startswith(f"{subject}-")


@pytest.mark.asyncio
async def test_an_inspected_target_image_keeps_its_id_and_target_after_a_later_search() -> None:
    cohorts = _six_subject_cohorts()
    cohorts["Z"] = tuple(_subject_candidate("Z", n, width=1600, height=900) for n in range(4))
    session, _images = _batch_session(cohorts)
    await session.search(_batch_request(*SUBJECTS))
    session.model_evidence_blocks()
    first_ids = list(session.prepared_images)

    later = await session.search(
        ResearchRequest(
            query="a wholly different follow-up",
            objective="answer the follow-up",
            mode="quick",
            visual_intent="figure",
            image_query=_subject_query("Z"),
        )
    )
    blocks = session.model_evidence_blocks()
    texts = [block["text"] for block in blocks if block["type"] == "text"]

    assert first_ids == [f"I{index}" for index in range(1, 9)]
    assert later.visual_intent == "gallery"
    held = {
        candidate_id: text
        for text in texts
        for candidate_id in first_ids
        if f" {candidate_id};" in text
    }
    assert set(held) == set(first_ids)
    assert sum(text.startswith("Previously inspected image") for text in held.values()) == 4
    for candidate_id, subject in zip(first_ids, (*SUBJECTS, "A", "A"), strict=True):
        assert f"Requested subject: Subject {subject}." in held[candidate_id]


@pytest.mark.asyncio
async def test_a_batch_makes_one_text_call_and_keeps_text_when_images_are_partial() -> None:
    from app.ai.web_research.providers import ProviderFailure

    class CountingText(SaturatingText):
        def __init__(self) -> None:
            super().__init__(3)
            self.calls = 0

        async def search(self, request, *, query_index: int):
            self.calls += 1
            return await super().search(request, query_index=query_index)

    class RateLimitedAfterTwo(TargetImages):
        async def search(self, request):
            if len(self.queries) == 2:
                self.queries.append(request.image_query)
                raise ProviderFailure("rate_limit", provider="brave", retryable=True)
            return await super().search(request)

    text = CountingText()
    session, _images = _batch_session(_six_subject_cohorts(), text=text)
    limited = RateLimitedAfterTwo(
        {_subject_query(subject): cohort for subject, cohort in _six_subject_cohorts().items()}
    )
    session.resolver.images = (limited,)

    bundle = await session.search(_batch_request(*SUBJECTS))

    assert text.calls == 1
    assert len(limited.queries) == 3
    assert _titles(bundle)[:2] == ["A-0", "B-0"]
    assert sum("news" in str(source.url) for source in bundle.sources) == 3
    assert bundle.status == "partial"
    assert [failure.code for failure in bundle.failures] == ["rate_limit"]


@pytest.mark.asyncio
async def test_target_queries_are_part_of_the_search_deduplication_scope() -> None:
    session, _images = _batch_session(_six_subject_cohorts())

    await session.search(_batch_request("A", "B"))
    repeated = await session.search(_batch_request("A", "B"))
    different = await session.search(_batch_request("C", "D"))

    assert [failure.code for failure in repeated.failures] == ["duplicate_query"]
    assert "duplicate_query" not in [failure.code for failure in different.failures]
    assert all(isinstance(value, (str, type(None))) for value in session.budget._searches[0][1])


@pytest.mark.asyncio
async def test_a_cancelled_image_branch_releases_the_search_reservation() -> None:
    import asyncio

    class Hanging(TargetImages):
        async def search(self, request):
            self.queries.append(request.image_query)
            await asyncio.Event().wait()

    session, _images = _batch_session(_six_subject_cohorts())
    hanging = Hanging({})
    session.resolver.images = (hanging,)

    task = asyncio.create_task(session.search(_batch_request(*SUBJECTS)))
    while not hanging.queries:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert session.budget._in_flight == []


class DomainFilteringTargets(TargetImages):
    """Honours ``include_domains`` and ``locale`` the way the Brave adapter does."""

    def __init__(self, cohorts) -> None:
        super().__init__(cohorts)
        self.requests: list[tuple[str, tuple[str, ...], str | None]] = []

    async def search(self, request):
        self.queries.append(request.image_query)
        self.requests.append((request.image_query, request.include_domains, request.locale))
        cohort = self.cohorts.get(request.image_query, ())
        if request.include_domains:
            cohort = tuple(
                candidate
                for candidate in cohort
                if candidate.source_domain in request.include_domains
            )
        return cohort


def _mixed_host_cohorts() -> dict[str, tuple[ProviderImageCandidate, ...]]:
    return {
        subject: (
            _candidate(f"{subject}-broad", width=1600, height=900, host="broad.test"),
            _candidate(f"{subject}-official", width=700, height=500, host="official.test"),
        )
        for subject in ("A", "B")
    }


def _restricted(request: ResearchRequest, **update) -> ResearchRequest:
    return ResearchRequest.model_validate({**request.model_dump(), **update})


@pytest.mark.asyncio
async def test_a_domain_restricted_follow_up_does_not_reuse_unrestricted_target_results() -> None:
    session, images = _batch_session(_mixed_host_cohorts(), images_class=DomainFilteringTargets)
    await session.search(_batch_request("A", "B"))

    restricted = await session.search(
        _restricted(_batch_request("A", "B"), include_domains=("official.test",))
    )

    assert images.requests[2:] == [
        (_subject_query("A"), ("official.test",), None),
        (_subject_query("B"), ("official.test",), None),
    ]
    latest = [session._candidate_catalog[key] for key in session._latest_candidate_slots]
    assert {candidate.source_domain for candidate in latest} == {"official.test"}
    # Nothing from the unrestricted batch fills a spare restricted slot.
    assert _titles(restricted) == ["A-official", "B-official"]


@pytest.mark.asyncio
async def test_an_unrestricted_empty_image_search_keeps_the_batch_window() -> None:
    """Only a restriction retires the previous search's slots.

    Ranked as older, the batch would lose its per-target order: A's larger
    extras would push B-F out of the window and cost fresh downloads.
    """

    cohorts = _six_subject_cohorts()
    cohorts.update(
        {subject: (_subject_candidate(subject, 0, width=600, height=400),) for subject in "BCDEF"}
    )
    images = RecordingImageService()
    session, _provider = _batch_session(cohorts, image_service=images)
    batch = await session.search(_batch_request(*SUBJECTS))
    fetched = len(images.fetched)

    empty = await session.search(
        ResearchRequest(
            query="an unrelated subject",
            objective="show it",
            mode="quick",
            visual_intent="figure",
            image_query="nothing matches this",
        )
    )

    assert _titles(empty) == _titles(batch)
    assert len(images.fetched) == fetched
    assert images.released == []


@pytest.mark.asyncio
async def test_a_different_locale_searches_the_targets_again() -> None:
    session, images = _batch_session(_mixed_host_cohorts(), images_class=DomainFilteringTargets)
    await session.search(_batch_request("A", "B"))

    await session.search(_restricted(_batch_request("A", "B"), locale="vi-VN"))

    assert [locale for _query, _domains, locale in images.requests] == [
        None,
        None,
        "vi-VN",
        "vi-VN",
    ]


@pytest.mark.asyncio
async def test_an_unchanged_rate_limited_batch_retries_only_its_unfinished_targets() -> None:
    from app.ai.web_research.providers import ProviderFailure

    class CountingText(SaturatingText):
        def __init__(self) -> None:
            super().__init__(3)
            self.calls = 0

        async def search(self, request, *, query_index: int):
            self.calls += 1
            return await super().search(request, query_index=query_index)

    class RateLimitedOnce(TargetImages):
        limited = True

        async def search(self, request):
            if self.limited and len(self.queries) == 2:
                self.queries.append(request.image_query)
                raise ProviderFailure("rate_limit", provider="brave", retryable=True)
            return await super().search(request)

    text = CountingText()
    session, images = _batch_session(
        _six_subject_cohorts(), text=text, images_class=RateLimitedOnce
    )

    # Five, not six: the rate-limited attempt is charged, and the retry must
    # fit the session's six attempts.
    subjects = SUBJECTS[:5]
    first = await session.search(_batch_request(*subjects))
    images.limited = False
    retried = await session.search(_batch_request(*subjects))
    repeated = await session.search(_batch_request(*subjects))

    assert [failure.code for failure in first.failures] == ["rate_limit"]
    assert retried.failures == ()
    assert images.queries == [
        *(_subject_query(subject) for subject in subjects[:3]),
        *(_subject_query(subject) for subject in subjects[2:]),
    ]
    assert text.calls == 1
    assert _titles(retried)[:5] == [f"{subject}-0" for subject in subjects]
    assert [failure.code for failure in repeated.failures] == ["duplicate_query"]
    assert session.budget.search_calls == 2


@pytest.mark.asyncio
async def test_a_shared_top_result_does_not_cost_a_target_its_first_catalog_slot() -> None:
    cohorts = _six_subject_cohorts()
    cohorts["A"] = (
        _subject_candidate("A", 0, width=1600, height=900),
        _subject_candidate("A", 1, width=1600, height=900),
    )
    cohorts["B"] = (
        _subject_candidate("A", 0, width=1600, height=900),
        _subject_candidate("B", 1, width=700, height=500),
    )
    session, _images = _batch_session(cohorts, max_candidate_catalog=6)

    bundle = await session.search(_batch_request(*SUBJECTS))

    assert _titles(bundle) == ["A-0", "B-1", "C-0", "D-0", "E-0", "F-0"]


@pytest.mark.asyncio
async def test_an_image_retained_under_another_subject_does_not_take_a_new_targets_slot() -> None:
    shared = _subject_candidate("A", 0, width=1600, height=900)
    cohorts = {
        "A": (shared,),
        "B": (_subject_candidate("B", 0, width=700, height=500),),
        "C": (shared, _subject_candidate("C", 1, width=700, height=500)),
        "D": (_subject_candidate("D", 0, width=700, height=500),),
    }
    session, _images = _batch_session(cohorts)
    await session.search(_batch_request("A", "B"))
    session.model_evidence_blocks()

    later = await session.search(_batch_request("C", "D"))
    texts = [
        block["text"] for block in session.model_evidence_blocks() if block["type"] == "text"
    ]

    assert _titles(later)[:2] == ["C-1", "D-0"]
    shared_label = next(text for text in texts if " I1;" in text)
    assert "Requested subject: Subject A." in shared_label
