from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.ai.research_budget import ResearchBudget
from app.ai.tool_context import get_tool_context, tool_execution_context
from app.ai.web_research.contracts import (
    PageOpenResult,
    ProviderImageCandidate,
    ProviderSource,
    ResearchRequest,
    ResearchScope,
)
from app.ai.web_research.grounding import GroundingParser
from app.ai.web_research.providers import ProviderResolver
from app.ai.web_research.service import WebResearchService
from app.ai.web_tools import create_web_open_tool, create_web_search_tool
from tests.test_web_image_capacity_and_resolution import (
    RecordingImageService,
    ScriptedImages,
    UnrelatedImages,
    _candidate,
)


class _Session:
    mode = "quick"
    page_opens_remaining = 2

    def __init__(self, bundle) -> None:
        self.bundle = bundle
        self.budget = SimpleNamespace(search_calls=1)
        self.requests: list[ResearchRequest] = []
        self.opens: list[tuple[list[str], str]] = []

    async def search(self, request: ResearchRequest):
        self.requests.append(request)
        return self.bundle

    async def open(self, urls, question):
        self.opens.append((list(urls), question))
        return self.bundle


class _SequenceText:
    """Returns a different result set per search, with a deliberate overlap."""

    name = "tavily"
    health_key = "tavily:test"

    def __init__(self, *cohorts: tuple[str, ...]) -> None:
        self.cohorts = list(cohorts)
        self.calls = 0

    async def search(self, _request, *, query_index: int):
        cohort = self.cohorts[min(self.calls, len(self.cohorts) - 1)]
        self.calls += 1
        return tuple(
            ProviderSource(
                provider="tavily",
                url=url,
                title=f"Page {rank}",
                snippet="evidence " * 200,
                rank=rank,
                query_index=query_index,
            )
            for rank, url in enumerate(cohort, start=1)
        )


class _Opener:
    name = "tavily"
    health_key = "tavily:test"

    async def open(self, urls, question, *, query_index: int):
        return PageOpenResult(sources=tuple(
            ProviderSource(
                provider="tavily",
                url=url,
                title="Opened page",
                snippet="deep read " * 400,
                rank=rank,
                query_index=query_index,
            )
            for rank, url in enumerate(urls, start=1)
        ))


def _real_session():
    service = WebResearchService(
        resolver=ProviderResolver(
            text=(
                _SequenceText(
                    ("https://a.test/one", "https://b.test/two"),
                    ("https://b.test/two", "https://c.test/three"),
                ),
            ),
            openers=(_Opener(),),
        ),
        now=lambda: datetime(2026, 9, 16, tzinfo=UTC),
    )
    scope = ResearchScope(
        conversation_id=str(uuid4()), user_id=str(uuid4()), logical_turn_id=str(uuid4())
    )
    return service.new_session(scope, ResearchBudget(), mode="quick")


def _search_args(query: str) -> dict:
    return {"query": query, "objective": "find the evidence", "max_results": 5}


@pytest.mark.asyncio
async def test_image_only_web_search_preserves_image_sources_and_skips_text_retrieval() -> None:
    text = _SequenceText(("https://docs.test/plot",))
    service = WebResearchService(
        resolver=ProviderResolver(text=(text,), images=(UnrelatedImages(count=1),)),
        image_service=RecordingImageService(),
    )
    scope = ResearchScope(
        conversation_id=str(uuid4()), user_id=str(uuid4()), logical_turn_id=str(uuid4())
    )
    session = service.new_session(scope, ResearchBudget(), mode="quick")
    args = {**_search_args("Alrest setting"), "image_query": "Alrest Cloud Sea screenshot"}

    with tool_execution_context(web_research_session=session):
        tool = create_web_search_tool()
        visual = json.loads(await tool.ainvoke({**args, "search_text": False}))
        assert text.calls == 0
        assert visual["image_candidate_count"] == 1
        assert [source["url"] for source in visual["sources"]] == ["https://gallery1.test/page"]
        assert visual["failures"] == []

        combined = json.loads(await tool.ainvoke(args))

    assert text.calls == 1
    assert [source["url"] for source in combined["sources"]] == ["https://docs.test/plot"]


@pytest.mark.asyncio
async def test_unused_illustrations_do_not_require_citations() -> None:
    service = WebResearchService(
        resolver=ProviderResolver(images=(UnrelatedImages(count=1),)),
        image_service=RecordingImageService(),
    )
    scope = ResearchScope(
        conversation_id=str(uuid4()), user_id=str(uuid4()), logical_turn_id=str(uuid4())
    )
    session = service.new_session(scope, ResearchBudget(), mode="quick")

    await session.search(
        ResearchRequest(
            query="Alrest setting",
            objective="illustrate the Cloud Sea",
            search_text=False,
            image_query="Alrest Cloud Sea screenshot",
        )
    )

    assert session.source_registry.resolve("S1") is not None
    assert session.answer_sources == ()
    assert session.published_sources(("S1",)) == (session.source_registry.resolve("S1"),)

    session.model_evidence_blocks()
    selected = GroundingParser(session).resolve("A known explanation. [[image:I1]]")
    assert selected.selected_image_ids == ("I1",)
    assert selected.rich_items[0]["payload"]["source_url"] == str(
        session.source_registry.resolve("S1").url
    )
    assert selected.source_ids == ()
    assert session.published_sources(selected.source_ids) == ()


@pytest.mark.asyncio
async def test_independent_factual_queries_share_one_search_round_and_source_window():
    import asyncio

    from app.ai.web_research.providers import ProviderFailure

    class Text:
        name = "tavily"
        health_key = "tavily:batch"

        def __init__(self):
            self.queries = []
            self.ready = asyncio.Event()

        async def search(self, request, *, query_index):
            self.queries.append(request.query)
            if len(self.queries) == 3:
                self.ready.set()
            await asyncio.wait_for(self.ready.wait(), timeout=2)
            if request.query == "missing detail":
                raise ProviderFailure("not_found", provider="tavily", retryable=False)
            return tuple(
                ProviderSource(
                    provider="tavily",
                    url=f"https://docs.test/{request.query.replace(' ', '-')}/{index}",
                    rank=index + 1,
                    query_index=query_index,
                )
                for index in range(4)
            )

    text = Text()
    service = WebResearchService(resolver=ProviderResolver(text=(text,)))
    scope = ResearchScope(
        conversation_id=str(uuid4()), user_id=str(uuid4()), logical_turn_id=str(uuid4())
    )
    session = service.new_session(scope, ResearchBudget(), mode="quick")
    with tool_execution_context(web_research_session=session):
        result = json.loads(
            await create_web_search_tool().ainvoke(
                {
                    **_search_args("two related stories"),
                    "text_queries": ["first story", "second story", "missing detail"],
                }
            )
        )

    assert set(text.queries) == {"first story", "second story", "missing detail"}
    assert result["searches_used"] == 1
    assert [source["url"] for source in result["sources"][:4]] == [
        "https://docs.test/first-story/0",
        "https://docs.test/second-story/0",
        "https://docs.test/first-story/1",
        "https://docs.test/second-story/1",
    ]
    assert [failure["code"] for failure in result["failures"]] == ["not_found"]


@pytest.mark.asyncio
@pytest.mark.parametrize("combined", [True, False])
@pytest.mark.parametrize("page", ["https://gallery1.test/page", "https://gallery1.test/wiki/กรุงเทพ"])
async def test_text_evidence_replaces_an_image_page_description_and_reaches_the_model(
    combined, page
):
    service = WebResearchService(
        resolver=ProviderResolver(
            text=(_SequenceText((page,)),),
            images=(ScriptedImages((ProviderImageCandidate(
                provider="brave", image_url="https://cdn.test/picture.png",
                source_url=page, rank=1,
            ),)),),
        ),
        image_service=RecordingImageService(),
    )
    scope = ResearchScope(
        conversation_id=str(uuid4()), user_id=str(uuid4()), logical_turn_id=str(uuid4())
    )
    session = service.new_session(scope, ResearchBudget(), mode="quick")
    with tool_execution_context(web_research_session=session):
        tool = create_web_search_tool()
        result = json.loads(await tool.ainvoke({
            **_search_args("a visual subject"), "search_text": combined,
            "image_query": "a subject picture", "visual_intent": "figure",
        }))
        if not combined:
            result = json.loads(await tool.ainvoke(_search_args("the central factual question")))

    assert result["sources"][0]["source_id"] == "S1"
    assert result["sources"][0]["snippet"] == "evidence " * 200
    assert session.source_registry.resolve("S1").snippet == "evidence " * 200
    assert session.source_registry.resolve("S1").status == "search_result"
    assert session.prepared_images["I1"].record.source_id == "S1"


@pytest.mark.asyncio
async def test_skipping_text_requires_a_visual_request() -> None:
    session = _real_session()

    with tool_execution_context(web_research_session=session), pytest.raises(ValueError):
        await create_web_search_tool().ainvoke(
            {**_search_args("Alrest setting"), "search_text": False}
        )


@pytest.mark.asyncio
async def test_each_search_returns_only_the_sources_it_newly_admitted() -> None:
    """A tool result used to repeat the whole accumulated registry."""

    session = _real_session()

    with tool_execution_context(web_research_session=session):
        tool = create_web_search_tool()
        first = json.loads(await tool.ainvoke(_search_args("first distinct subject")))
        second = json.loads(await tool.ainvoke(_search_args("wholly unrelated matter")))

    assert {item["source_id"] for item in first["sources"]} == {"S1", "S2"}
    assert {item["source_id"] for item in second["sources"]} == {"S3"}
    assert second["new_source_count"] == 1
    assert second["total_source_count"] == 3


@pytest.mark.asyncio
async def test_open_reports_the_page_it_opened_even_though_it_was_already_known() -> None:
    """The delta is explicit, not inferred from ``query_index``."""

    session = _real_session()

    with tool_execution_context(web_research_session=session):
        await create_web_search_tool().ainvoke(_search_args("first distinct subject"))
        opened = json.loads(
            await create_web_open_tool().ainvoke(
                {"urls": ["S1"], "question": "What does the page say?"}
            )
        )

    assert [item["source_id"] for item in opened["sources"]] == ["S1"]
    assert opened["sources"][0]["status"] == "opened"


@pytest.mark.asyncio
async def test_web_tools_report_remaining_page_opens_before_another_model_call() -> None:
    session = _real_session()

    with tool_execution_context(web_research_session=session):
        searched = json.loads(
            await create_web_search_tool().ainvoke(_search_args("first distinct subject"))
        )
        opened = json.loads(
            await create_web_open_tool().ainvoke(
                {"urls": ["S1", "S2"], "question": "What do the pages say?"}
            )
        )

    assert searched["page_opens_remaining"] == 2
    assert opened["page_opens_remaining"] == 0


@pytest.mark.asyncio
async def test_snippets_are_bounded_by_status_so_a_deep_read_survives() -> None:
    session = _real_session()

    with tool_execution_context(web_research_session=session):
        searched = json.loads(
            await create_web_search_tool().ainvoke(_search_args("first distinct subject"))
        )
        opened = json.loads(
            await create_web_open_tool().ainvoke(
                {"urls": ["S1"], "question": "What does the page say?"}
            )
        )

    assert len(searched["sources"][0]["snippet"]) == 1800
    assert len(opened["sources"][0]["snippet"]) == 3000


@pytest.mark.asyncio
async def test_long_search_excerpts_share_the_existing_inline_payload_budget() -> None:
    service = WebResearchService(resolver=ProviderResolver(text=(
        _SequenceText(tuple(f"https://evidence.test/{index}" for index in range(8))),
    )))
    scope = ResearchScope(
        conversation_id=str(uuid4()), user_id=str(uuid4()), logical_turn_id=str(uuid4())
    )
    session = service.new_session(scope, ResearchBudget(), mode="agentic")
    with tool_execution_context(web_research_session=session):
        raw = await create_web_search_tool().ainvoke({
            **_search_args("eight supporting sources"), "max_results": 8,
        })

    sources = json.loads(raw)["sources"]
    assert len(sources) == 8
    assert sum(len(source["snippet"]) for source in sources) == 12000
    assert len(raw) < 16000


@pytest.mark.asyncio
async def test_web_search_uses_the_exact_session_from_tool_context() -> None:
    bundle = SimpleNamespace(
        status="success",
        mode="quick",
        operation_index=1,
        sources=(
            SimpleNamespace(
                source_id="S1",
                title="Release notes",
                url="https://example.test/release",
                snippet="Released today.",
                published_at=None,
                status="search_result",
            ),
        ),
        images=(SimpleNamespace(candidate_id="I1", delivery_url="/web-images/private"),),
        failures=(),
        pages=(),
        reused=False,
        omitted_source_count=0,
        omitted_image_count=0,
        operation_source_ids=("S1",),
    )
    session = _Session(bundle)

    with tool_execution_context(
        conversation_id="conversation",
        user_id="user",
        agent_key="search",
        web_research_session=session,
    ):
        assert get_tool_context().web_research_session is session
        raw = await create_web_search_tool().ainvoke(
            {
                "query": "Aurora release",
                "objective": "Find the release date",
                "freshness": "recent",
                "visual_intent": "figure",
                "image_query": "Aurora interface",
            }
        )

    assert session.requests[0].visual_intent == "figure"
    assert session.requests[0].image_query == "Aurora interface"
    public = json.loads(raw)
    assert public["sources"][0]["source_id"] == "S1"
    assert public["image_candidate_count"] == 1
    assert "images" not in public
    assert "I1" not in raw
    assert "/web-images/" not in raw


def test_nested_tool_contexts_restore_their_own_research_session() -> None:
    first = object()
    second = object()

    with tool_execution_context(web_research_session=first):
        assert get_tool_context().web_research_session is first
        with tool_execution_context(web_research_session=second):
            assert get_tool_context().web_research_session is second
        assert get_tool_context().web_research_session is first


@pytest.mark.asyncio
async def test_web_open_uses_the_same_turn_session() -> None:
    bundle = SimpleNamespace(
        status="success",
        mode="quick",
        operation_index=2,
        sources=(),
        images=(),
        failures=(),
        pages=(),
        reused=False,
        omitted_source_count=0,
        omitted_image_count=0,
        operation_source_ids=(),
    )
    session = _Session(bundle)

    with tool_execution_context(web_research_session=session):
        await create_web_open_tool().ainvoke(
            {"urls": ["https://example.test/release"], "question": "When was it released?"}
        )

    assert session.opens == [(["https://example.test/release"], "When was it released?")]


#: The named-target call the guidance review uses.
RESIDENT_EVIL_CALL = {
    "query": "Resident Evil iconic characters and how Code Veronica relates to Resident Evil 1",
    "objective": "Explain the relationship and illustrate distinct character profiles",
    "visual_intent": "gallery",
    "image_targets": [
        {
            "label": "Leon S. Kennedy",
            "query": "Resident Evil 4 remake Leon S. Kennedy in-game portrait",
        },
        {
            "label": "Jill Valentine",
            "query": "Resident Evil 3 remake Jill Valentine in-game portrait",
        },
        {
            "label": "Claire Redfield",
            "query": "Resident Evil 2 remake Claire Redfield in-game portrait",
        },
    ],
}


def _bundle_with_image():
    return SimpleNamespace(
        status="success",
        mode="quick",
        operation_index=1,
        sources=(),
        images=(SimpleNamespace(candidate_id="I1", delivery_url="/web-images/private"),),
        failures=(),
        pages=(),
        reused=False,
        omitted_source_count=0,
        omitted_image_count=0,
        operation_source_ids=(),
    )


@pytest.mark.asyncio
async def test_named_targets_are_forwarded_in_order_and_kept_out_of_the_result() -> None:
    session = _Session(_bundle_with_image())

    with tool_execution_context(web_research_session=session):
        raw = await create_web_search_tool().ainvoke(RESIDENT_EVIL_CALL)

    request = session.requests[0]
    assert [target.label for target in request.image_targets] == [
        "Leon S. Kennedy",
        "Jill Valentine",
        "Claire Redfield",
    ]
    assert request.image_targets[0].query == RESIDENT_EVIL_CALL["image_targets"][0]["query"]
    assert request.allow_image_domain_probe is True, "the server flag is not model-settable"
    public = json.loads(raw)
    assert public["image_candidate_count"] == 1
    for private in ("Leon", "Jill Valentine", "in-game portrait", "I1", "/web-images/"):
        assert private not in raw


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"image_targets": RESIDENT_EVIL_CALL["image_targets"][:1]},
        {"image_targets": [{"label": f"C{n}", "query": f"character {n}"} for n in range(7)]},
        {"image_query": "Resident Evil characters"},
        {
            "image_targets": [
                {"label": "Jill", "query": "RE3 Jill portrait"},
                {"label": "JILL ", "query": "RE1 Jill portrait"},
            ]
        },
        {"image_targets": [{"label": "Leon"}, {"label": "Jill", "query": "RE3 Jill"}]},
        {"image_targets": [{"label": "Leon", "query": "RE4 Leon", "domain_probe": False}] * 2},
    ],
)
async def test_invalid_targets_are_rejected_before_any_provider_work(overrides: dict) -> None:
    session = _Session(_bundle_with_image())

    with (
        tool_execution_context(web_research_session=session),
        pytest.raises(ValueError),
    ):
        await create_web_search_tool().ainvoke({**RESIDENT_EVIL_CALL, **overrides})

    assert session.requests == []


def test_the_tool_schema_offers_targets_but_not_the_internal_probe_flag() -> None:
    schema = create_web_search_tool().args_schema.model_json_schema()

    assert "image_targets" in schema["properties"]
    assert "allow_image_domain_probe" not in json.dumps(schema)


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", ["", "  "])
async def test_a_blank_image_query_beside_targets_is_treated_as_absent(blank: str) -> None:
    """Models that fill every optional string must not lose a tool round for it."""

    session = _Session(_bundle_with_image())

    with tool_execution_context(web_research_session=session):
        await create_web_search_tool().ainvoke({**RESIDENT_EVIL_CALL, "image_query": blank})

    assert session.requests[0].image_query is None
    assert len(session.requests[0].image_targets) == 3
    assert "Omit" in create_web_search_tool().args_schema.model_fields["image_query"].description


# -- a domain-restricted follow-up after an unrestricted image search --------

_FAN_PAGES = tuple(
    _candidate(f"fan-{rank}", width=1600, height=900, rank=rank, host="fan.test")
    for rank in range(1, 5)
)
_OFFICIAL_PAGES = (_candidate("official-1", width=1000, height=700, host="official.test"),)


def _image_session(*cohorts, text=None):
    images = RecordingImageService()
    service = WebResearchService(
        resolver=ProviderResolver(
            text=(text,) if text is not None else (), images=(ScriptedImages(*cohorts),)
        ),
        image_service=images,
        now=lambda: datetime(2026, 9, 16, tzinfo=UTC),
    )
    scope = ResearchScope(
        conversation_id=str(uuid4()), user_id=str(uuid4()), logical_turn_id=str(uuid4())
    )
    return service.new_session(scope, ResearchBudget(), mode="quick"), images


def _image_search(query: str, *domains: str) -> dict:
    return {
        "query": query,
        "objective": "show the subject",
        "search_text": False,
        "image_query": query,
        "include_domains": list(domains),
    }


def _active_preview_ids(session) -> list[str]:
    return [
        block["text"].split(";")[0].removeprefix("Image candidate ")
        for block in session.model_evidence_blocks()
        if block["type"] == "text" and block["text"].startswith("Image candidate ")
    ]


def _image_domains(session) -> set[str]:
    return {prepared.record.source_domain for prepared in session.prepared_images.values()}


@pytest.mark.asyncio
async def test_a_restricted_follow_up_previews_only_images_from_the_named_domain() -> None:
    session, _images = _image_session(_FAN_PAGES, _OFFICIAL_PAGES)

    with tool_execution_context(web_research_session=session):
        tool = create_web_search_tool()
        await tool.ainvoke(_image_search("Leon Kennedy portrait"))
        assert _active_preview_ids(session) == ["I1", "I2", "I3", "I4"]

        restricted = json.loads(
            await tool.ainvoke(_image_search("Leon Kennedy official art", "official.test"))
        )

    assert restricted["image_candidate_count"] == 1
    assert _image_domains(session) == {"official.test"}
    assert _active_preview_ids(session) == ["I5"]
    # The earlier inspection still holds, under the IDs the model was shown.
    assert [session.known_image(f"I{n}").record.source_domain for n in range(1, 5)] == [
        "fan.test"
    ] * 4


@pytest.mark.asyncio
async def test_a_restricted_follow_up_with_no_eligible_image_offers_no_older_preview() -> None:
    session, images = _image_session(_FAN_PAGES, ())

    with tool_execution_context(web_research_session=session):
        tool = create_web_search_tool()
        await tool.ainvoke(_image_search("Leon Kennedy portrait"))
        uninspected = [session.known_image(f"I{n}").reference_id for n in range(1, 5)]

        restricted = json.loads(
            await tool.ainvoke(_image_search("Leon Kennedy official art", "official.test"))
        )

    assert restricted["image_candidate_count"] == 0
    assert session.prepared_images == {}
    assert _active_preview_ids(session) == []
    # Never shown to the model, so nothing can place them: released now.
    assert images.released == uninspected
    assert session.known_image("I1") is None


@pytest.mark.asyncio
async def test_older_inspected_off_domain_images_stay_held_but_are_not_restricted_previews():
    session, images = _image_session(_FAN_PAGES, ())

    with tool_execution_context(web_research_session=session):
        tool = create_web_search_tool()
        await tool.ainvoke(_image_search("Leon Kennedy portrait"))
        session.model_evidence_blocks()
        await tool.ainvoke(_image_search("Leon Kennedy official art", "official.test"))

    blocks = session.model_evidence_blocks()
    assert _active_preview_ids(session) == []
    assert not any(block["type"] == "image_url" for block in blocks)
    retained = [block["text"] for block in blocks if block["type"] == "text"]
    assert [text.split(";")[0] for text in retained] == [
        f"Previously inspected image I{n}" for n in range(1, 5)
    ]
    assert images.released == []


@pytest.mark.asyncio
async def test_selection_after_a_restricted_follow_up_publishes_the_named_domain_image() -> None:
    text = _SequenceText(("https://wiki.test/leon",), ("https://official.test/leon-profile",))
    session, images = _image_session(_FAN_PAGES, _OFFICIAL_PAGES, text=text)

    with tool_execution_context(web_research_session=session):
        tool = create_web_search_tool()
        await tool.ainvoke({**_image_search("Leon Kennedy portrait"), "search_text": True})
        await tool.ainvoke(
            {**_image_search("Leon Kennedy official art", "official.test"), "search_text": True}
        )
    # The uninspected fan images left with the restricted search.
    assert len(images.released) == 4

    session.model_evidence_blocks()
    official = session.known_image("I5")
    resolved = GroundingParser(session).resolve("Leon in his official art. [[image:I5]]")

    assert resolved.selected_image_ids == ("I5",)
    assert resolved.rich_items[0]["payload"]["source_url"] == "https://official.test/official-1"
    published = {str(source.url) for source in session.published_sources(resolved.source_ids)}
    assert not any("fan.test" in url for url in published)

    closeout = await session.finish(resolved.selected_image_ids)

    assert closeout.selected_candidate_ids == ("I5",)
    assert official.reference_id not in images.released
    # Nothing else is held, so closeout has nothing more to release.
    assert len(images.released) == 4
