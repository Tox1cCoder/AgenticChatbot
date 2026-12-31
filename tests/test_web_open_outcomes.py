"""One open operation says what became of every page it was asked for."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from app.ai.research_budget import ResearchBudget
from app.ai.tool_context import tool_execution_context
from app.ai.web_research.contracts import (
    PageOpenFailure,
    PageOpenResult,
    ProviderSource,
    ResearchRequest,
    ResearchScope,
)
from app.ai.web_research.model_context import inject_latest_web_evidence
from app.ai.web_research.providers import (
    ProviderFailure,
    ProviderResolver,
    TavilyPageOpenProvider,
)
from app.ai.web_research.service import WebResearchService
from app.ai.web_research.source_registry import SourceRegistry
from app.ai.web_tools import (
    ProductWebSearchInput,
    WebOpenInput,
    create_web_open_tool,
    create_web_search_tool,
)

PARTIAL = Path(__file__).parent / "fixtures/web_research/tavily_extract_partial.json"
QUESTION = "What does it say?"


def _source(url: str, text: str = "Passage", index: int = 1) -> ProviderSource:
    return ProviderSource(provider="tavily", url=url, snippet=text, rank=1, query_index=index)


class Opener:
    """Opens every page, except those a test gives another answer for."""

    name = "tavily"
    health_key = "tavily:test"

    def __init__(self, **failing: tuple[str, bool]) -> None:
        self.failing = {f"https://docs.test/{name}": how for name, how in failing.items()}
        self.calls: list[tuple[list[str], str]] = []

    async def open(self, urls, question, *, query_index):
        self.calls.append((list(urls), question))
        return PageOpenResult(
            sources=tuple(
                _source(url, f"Answer to {question}") for url in urls if url not in self.failing
            ),
            failed=tuple(
                PageOpenFailure(url=url, code=self.failing[url][0], retryable=self.failing[url][1])
                for url in urls
                if url in self.failing
            ),
        )


class Search:
    name = "tavily"
    health_key = "tavily:test"

    def __init__(self, *urls: str) -> None:
        self.urls = urls

    async def search(self, _request, *, query_index):
        return tuple(_source(url, "found", query_index) for url in self.urls)


def _session(opener=None, *searches: str, mode="quick"):
    service = WebResearchService(
        resolver=ProviderResolver(
            text=(Search(*searches),), openers=(opener,) if opener is not None else ()
        )
    )
    scope = ResearchScope(
        conversation_id=str(uuid4()), user_id=str(uuid4()), logical_turn_id=str(uuid4())
    )
    return service.new_session(scope, ResearchBudget(), mode=mode)


def _told(bundle) -> list[tuple[str, str, str | None]]:
    return [(page.requested_url, page.status, page.error_code) for page in bundle.pages]


async def test_a_page_the_provider_could_not_read_is_reported_beside_the_one_it_did():
    class Client:
        async def extract(self, _urls, **_options):
            return json.loads(PARTIAL.read_text(encoding="utf-8"))

    session = _session(TavilyPageOpenProvider(Client()))
    urls = ["https://docs.example.test/release", "https://docs.example.test/missing"]

    bundle = await session.open(urls, QUESTION)

    assert bundle.status == "partial"
    assert _told(bundle) == [(urls[0], "opened", None), (urls[1], "failed", "timeout")]
    assert [page.source_id for page in bundle.pages] == ["S1", None]
    assert bundle.pages[1].retryable is True


async def test_a_failed_open_is_not_hidden_by_what_a_search_found_before():
    session = _session(Opener(gone=("fetch_failed", False)), "https://docs.test/found")
    await session.search(ResearchRequest(query="release", objective="find it"))

    bundle = await session.open(["https://docs.test/gone"], QUESTION)

    assert bundle.sources, "the search's evidence is still there"
    assert bundle.status == "failed"
    assert _told(bundle) == [("https://docs.test/gone", "failed", "fetch_failed")]


async def test_a_batch_the_provider_refused_gives_its_reason_to_every_page():
    class Down(Opener):
        async def open(self, urls, question, *, query_index):
            raise ProviderFailure("timeout", provider="tavily", retryable=True)

    urls = ["https://docs.test/a", "https://docs.test/b"]
    bundle = await _session(Down()).open(urls, QUESTION)

    assert bundle.status == "failed"
    assert _told(bundle) == [(url, "failed", "timeout") for url in urls]
    assert all(page.retryable for page in bundle.pages)


async def test_a_page_missing_from_the_answer_is_a_failure():
    class Silent(Opener):
        async def open(self, urls, question, *, query_index):
            return PageOpenResult(sources=(_source(urls[0]),))

    bundle = await _session(Silent()).open(["https://docs.test/a", "https://docs.test/b"], QUESTION)

    assert _told(bundle)[1] == ("https://docs.test/b", "failed", "not_returned")


async def test_a_page_without_content_was_not_read():
    class Empty(Opener):
        async def open(self, urls, question, *, query_index):
            return PageOpenResult(sources=(_source(urls[0]).model_copy(update={"snippet": None}),))

    bundle = await _session(Empty()).open(["https://docs.test/a"], QUESTION)

    assert bundle.status == "failed"
    assert _told(bundle) == [("https://docs.test/a", "failed", "no_content")]


async def test_a_redirected_page_keeps_the_address_that_was_asked_for():
    class Redirected(Opener):
        async def open(self, urls, question, *, query_index):
            return PageOpenResult(sources=(_source("https://www.docs.test/new-home"),))

    bundle = await _session(Redirected()).open(["https://docs.test/a"], QUESTION)

    (page,) = bundle.pages
    assert (page.requested_url, page.status) == ("https://docs.test/a", "opened")
    assert page.resolved_url == "https://www.docs.test/new-home"
    assert str(bundle.sources[0].url) == "https://docs.test/a"


async def test_addresses_that_differ_by_a_meaningful_parameter_are_two_pages():
    opener = Opener()
    urls = ["https://docs.test/thread?id=1", "https://docs.test/thread?id=2"]

    bundle = await _session(opener).open([*urls, f"{urls[0]}&utm_source=mail"], QUESTION)

    assert opener.calls[0][0] == urls
    assert [page.source_id for page in bundle.pages] == ["S1", "S2"]


async def test_the_same_question_about_a_page_is_answered_from_what_is_known():
    opener = Opener()
    session = _session(opener)
    await session.open(["https://docs.test/a"], QUESTION)

    again = await session.open(["S1"], f"  {QUESTION.upper()} ")

    assert len(opener.calls) == 1
    assert session.page_opens_remaining == 1
    assert again.status == "success"
    assert _told(again) == [("https://docs.test/a", "reused", None)]
    assert again.operation_source_ids == ("S1",)


async def test_another_question_about_a_page_is_asked_without_a_second_charge():
    opener = Opener()
    session = _session(opener)
    await session.open(["https://docs.test/a"], QUESTION)

    await session.open(["https://docs.test/a"], "Who wrote it?")

    assert len(opener.calls) == 2
    assert session.page_opens_remaining == 1
    snippet = session.source_registry.resolve("S1").snippet
    assert "Who wrote it?" in snippet
    assert QUESTION in snippet, "what was read before is still evidence"


async def test_a_page_that_cannot_be_read_is_not_asked_for_again():
    opener = Opener(gone=("fetch_failed", False))
    session = _session(opener)
    await session.open(["https://docs.test/gone"], QUESTION)

    again = await session.open(["https://docs.test/gone"], "Another question?")

    assert len(opener.calls) == 1
    assert _told(again) == [("https://docs.test/gone", "failed", "fetch_failed")]


async def test_a_page_that_timed_out_may_be_tried_once_more():
    opener = Opener(slow=("timeout", True))
    session = _session(opener)
    for _ in range(3):
        bundle = await session.open(["https://docs.test/slow"], QUESTION)

    assert len(opener.calls) == 2
    assert session.page_opens_remaining == 1
    assert _told(bundle) == [("https://docs.test/slow", "failed", "timeout")]
    assert bundle.pages[0].retryable is False


async def test_pages_beyond_the_budget_are_named():
    opener = Opener()
    urls = [f"https://docs.test/{name}" for name in "abc"]

    bundle = await _session(opener).open(urls, QUESTION)

    assert opener.calls[0][0] == urls[:2]
    assert bundle.status == "partial"
    assert _told(bundle)[2] == (urls[2], "failed", "page_open_limit")


async def test_a_page_with_a_non_latin_address_is_one_source():
    session = _session(Opener(), "https://docs.test/wiki/กรุงเทพ")
    await session.search(ResearchRequest(query="bangkok", objective="find it"))

    bundle = await session.open(["S1"], QUESTION)

    assert [source.source_id for source in bundle.sources] == ["S1"]
    assert bundle.sources[0].status == "opened"


async def test_a_search_that_finds_nothing_is_empty_and_a_repeat_is_not_a_success():
    session = _session()
    request = ResearchRequest(query="release", objective="find it")

    assert (await session.search(request)).status == "empty"
    await _session(None, "https://docs.test/a").search(request)
    assert (await session.search(request)).status == "failed"


async def test_the_model_is_told_about_every_page():
    session = _session(Opener(gone=("fetch_failed", False)))
    urls = ["https://docs.test/a", "https://docs.test/gone", "S9"]
    with tool_execution_context(web_research_session=session):
        told = json.loads(
            await create_web_open_tool().ainvoke({"urls": urls, "question": QUESTION})
        )

    assert told["result_status"] == "partial"
    assert told["pages"] == [
        {"requested_url": urls[0], "status": "opened", "source_id": "S1"},
        {
            "requested_url": urls[1],
            "status": "failed",
            "error_code": "fetch_failed",
            "retryable": False,
        },
        {
            "requested_url": "S9",
            "status": "failed",
            "error_code": "invalid_source",
            "retryable": False,
        },
    ]


@pytest.mark.parametrize(
    ("found", "expected"), [((), "no_results"), (("https://docs.test/a",), "success")]
)
async def test_a_search_declares_its_result(found, expected):
    with tool_execution_context(web_research_session=_session(None, *found)):
        told = json.loads(
            await create_web_search_tool().ainvoke({"query": "release", "objective": "find it"})
        )

    assert told["result_status"] == expected


# --- what survives a new process ----------------------------------------------------------


async def test_a_restored_session_knows_its_pages_and_its_budget():
    opener = Opener(gone=("fetch_failed", False))
    first = _session(opener, "https://docs.test/found")
    await first.search(ResearchRequest(query="release", objective="find it"))
    await first.open(["https://docs.test/a", "https://docs.test/gone"], QUESTION)
    saved = json.loads(json.dumps(first.snapshot()))

    later = _session(opener)
    later.restore(saved)

    assert later.source_registry.records == first.source_registry.records
    assert later.page_opens_remaining == 0
    again = await later.open(["https://docs.test/a", "https://docs.test/gone"], QUESTION)
    assert _told(again) == [
        ("https://docs.test/a", "reused", None),
        ("https://docs.test/gone", "failed", "fetch_failed"),
    ]
    assert len(opener.calls) == 1
    assert later.snapshot()["pages"] == saved["pages"]


async def test_carried_records_keep_that_a_page_was_read():
    session = _session(Opener())
    await session.open(["https://docs.test/a"], QUESTION)
    registry = SourceRegistry(max_sources=4)

    registry.import_records(session.source_registry.records)

    assert registry.resolve("S1").status == "opened"


# --- what the model may ask ---------------------------------------------------------------


@pytest.mark.parametrize("bad", ["s1", "S0", "S1 S2", "docs.test/a", "file:///etc/passwd"])
def test_an_address_is_a_source_id_or_a_web_page(bad):
    with pytest.raises(ValidationError, match="S#"):
        WebOpenInput(urls=["https://docs.test/a", bad], question=QUESTION)


def test_the_schema_of_an_open_lists_plain_strings():
    items = WebOpenInput.model_json_schema()["properties"]["urls"]["items"]
    assert items["type"] == "string"


def test_the_depth_of_research_is_not_the_models_to_choose():
    assert "mode" not in ProductWebSearchInput.model_json_schema()["properties"]


@pytest.mark.parametrize(
    "asked",
    [
        {"query": "release notes"},
        {"text_queries": ["first fact", "second fact"]},
        {"search_text": False, "image_query": "a red panda"},
        {
            "search_text": False,
            "image_targets": [
                {"label": "Panda", "query": "red panda"},
                {"label": "Fox", "query": "red fox"},
            ],
        },
    ],
)
async def test_a_search_needs_only_what_it_searches_for(asked):
    with tool_execution_context(web_research_session=_session(None, "https://docs.test/a")):
        told = json.loads(await create_web_search_tool().ainvoke({"objective": "find it", **asked}))

    assert "error" not in told["result_status"]


@pytest.mark.parametrize(
    "asked",
    [
        {},
        {"query": "  "},
        {"text_queries": ["same fact", "Same  Fact"]},
        {"search_text": False},
        {"search_text": False, "text_queries": ["first fact"], "image_query": "a red panda"},
        {
            "query": "animals",
            "image_query": "a red panda",
            "image_targets": [
                {"label": "Panda", "query": "red panda"},
                {"label": "Fox", "query": "red fox"},
            ],
        },
    ],
)
def test_a_search_with_no_subject_or_two_is_refused(asked):
    with pytest.raises(ValidationError):
        ProductWebSearchInput(objective="find it", **asked)


# --- the page a message consists of, and pages that do not answer --------------------------


class Hangs(Opener):
    """Answers nothing until ``answers`` is set."""

    answers = False

    async def open(self, urls, question, *, query_index):
        result = await super().open(urls, question, query_index=query_index)
        if not self.answers:
            await asyncio.sleep(60)
        return result


async def test_a_requested_page_read_at_the_second_try_is_no_longer_unread():
    page = "https://docs.test/slow"
    opener = Opener(slow=("timeout", True))
    session = _session(opener)
    await session.open_requested_page(page, timeout=5)
    assert session.requested_page.status == "failed"

    opener.failing.clear()
    await session.open([page], QUESTION)

    assert (session.requested_page.status, session.requested_page.source_id) == ("opened", "S1")
    shown = inject_latest_web_evidence([HumanMessage(content=page)], session)[-1].content
    assert "Answer to" in str(shown)
    assert "could not open" not in str(shown)


async def test_a_requested_page_stays_read_when_a_later_question_fails():
    page = "https://docs.test/slow"
    opener = Opener()
    session = _session(opener)
    await session.open_requested_page(page, timeout=5)

    opener.failing[page] = ("timeout", True)
    await session.open([page], QUESTION)

    assert session.requested_page.status == "opened"


async def test_a_page_that_hangs_is_asked_for_twice_and_then_reported():
    page = "https://docs.test/hangs"
    opener = Hangs()
    session = _session(opener)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await session.open([page], QUESTION)

    bundle = await session.open([page], QUESTION)

    assert _told(bundle) == [(page, "failed", "timeout")]
    assert len(opener.calls) == 2


async def test_a_timeout_is_reported_before_it_is_tried_again():
    """A second wait inside one call would outlast the time a tool call is given."""

    class TimesOut(Opener):
        async def open(self, urls, question, *, query_index):
            await super().open(urls, question, query_index=query_index)
            raise ProviderFailure("timeout", provider="tavily", retryable=True)

    opener = TimesOut()
    bundle = await _session(opener).open(["https://docs.test/a"], QUESTION)

    assert len(opener.calls) == 1
    assert _told(bundle) == [("https://docs.test/a", "failed", "timeout")]
    assert bundle.pages[0].retryable is True
