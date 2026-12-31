"""The Tavily SDK behind ``web_search`` and ``web_open``: what is asked, what comes back.

The network is the only thing replaced. The SDK builds the request and reads the
answer, so an SDK that changes its parameters or its errors fails here.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from tavily import AsyncTavilyClient

from app.ai.research_budget import ResearchBudget
from app.ai.tool_context import tool_execution_context
from app.ai.web_query_contract import WebSearchRequest, normalize_web_search
from app.ai.web_research.contracts import ResearchScope
from app.ai.web_research.providers import (
    ProviderFailure,
    ProviderResolver,
    TavilyPageOpenProvider,
    TavilyTextSearchProvider,
    tavily_providers,
)
from app.ai.web_research.service import WebResearchService
from app.ai.web_tools import create_web_open_tool, create_web_search_tool

FIXTURES = Path(__file__).parent / "fixtures" / "web_research"
SECRET = "tvly-secret-from-the-provider"


class Tavily:
    """The provider's HTTP side. Answers with ``reply`` and keeps what was asked."""

    def __init__(self, reply: object = None, *, status: int = 200) -> None:
        self.reply = {"results": []} if reply is None else reply
        self.status = status
        self.asked: list[tuple[str, dict]] = []
        self.client = AsyncTavilyClient(api_key="test-key")
        self.client._client_creator = lambda: httpx.AsyncClient(
            base_url="https://tavily.test", transport=httpx.MockTransport(self._answer)
        )

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.asked.append((request.url.path, json.loads(request.content)))
        if isinstance(self.reply, Exception):
            raise self.reply
        return httpx.Response(self.status, json=self.reply)


def _wanted(**overrides):
    values = {"query": "release notes", "objective": "find the release", **overrides}
    return normalize_web_search(
        WebSearchRequest(**values),
        now=datetime(2026, 9, 15, tzinfo=UTC),
        configured_max_results=10,
    )


async def _search(tavily: Tavily, **overrides):
    return await TavilyTextSearchProvider(tavily.client).search(_wanted(**overrides), query_index=2)


def _session(*, text=(), openers=()):
    return WebResearchService(
        resolver=ProviderResolver(text=text, openers=openers), retry_backoff=lambda _attempt: None
    ).new_session(
        ResearchScope(conversation_id="tavily", user_id="user", logical_turn_id="turn"),
        ResearchBudget(),
        mode="quick",
    )


# --- search ---------------------------------------------------------------------------


async def test_a_search_sends_its_dates_domains_and_limits():
    tavily = Tavily()

    await _search(
        tavily,
        topic="news",
        start_date=date(2026, 8, 1),
        end_date=date(2026, 8, 31),
        include_domains=["https://Docs.example.test/", "news.example.test"],
        max_results=7,
    )

    ((path, sent),) = tavily.asked
    assert path == "/search"
    assert sent == {
        "query": "release notes",
        "topic": "news",
        "start_date": "2026-08-01",
        "end_date": "2026-08-31",
        "include_domains": ["docs.example.test", "news.example.test"],
        "max_results": 7,
        "search_depth": "advanced",
        "auto_parameters": False,
        "include_answer": False,
        "include_raw_content": False,
    }


async def test_a_deployment_can_lower_the_number_of_results():
    tavily = Tavily()

    await TavilyTextSearchProvider(tavily.client, max_results=3).search(
        _wanted(max_results=9), query_index=1
    )

    assert tavily.asked[0][1]["max_results"] == 3


async def test_results_become_sources_without_the_page_body():
    reply = json.loads((FIXTURES / "tavily_search_success.json").read_text("utf-8"))

    (source,) = await _search(Tavily(reply))

    assert (source.provider, source.query_index, source.rank) == ("tavily", 2, 1)
    assert source.snippet == "Version 9.2 was released."
    assert source.published_at == datetime(2026, 9, 14, tzinfo=UTC)
    assert "must not survive" not in source.model_dump_json()


async def test_passages_of_one_page_returned_twice_are_joined():
    twice = [
        {"url": "https://EXAMPLE.test/team/?utm_source=x#roster", "content": "A [...] B"},
        {"url": "https://example.test/team", "content": "B [...] C"},
        {"url": "https://example.test/team?season=2", "content": "D"},
    ]

    sources = await _search(Tavily({"results": twice}))

    assert [source.snippet for source in sources] == ["A [...] B [...] C", "D"]


async def test_a_broken_result_does_not_cost_the_others():
    odd = [
        "not a result",
        {"title": "No address"},
        {"url": "https://[broken.test/path", "content": "x"},
        {"url": "https://news.test/a", "title": "T" * 900, "content": "Kept."},
    ]

    (source,) = await _search(Tavily({"results": odd}))

    assert (source.url, source.snippet) == ("https://news.test/a", "Kept.")


# --- what went wrong ------------------------------------------------------------------

FAILURES = [
    pytest.param(httpx.ReadTimeout("slow"), 200, "timeout", True, id="timeout"),
    pytest.param(httpx.ConnectError(SECRET), 200, "transport_error", True, id="no connection"),
    pytest.param(None, 429, "rate_limit", True, id="rate limit"),
    pytest.param(None, 401, "authentication", False, id="wrong key"),
    pytest.param(None, 432, "subscription", False, id="plan limit"),
    pytest.param(None, 400, "invalid_request", False, id="bad request"),
    pytest.param(None, 503, "upstream", True, id="provider down"),
    pytest.param(None, 404, "provider_error", False, id="another refusal"),
    pytest.param(["no object"], 200, "invalid_response", False, id="not an object"),
]


@pytest.mark.parametrize(("reply", "status", "code", "retryable"), FAILURES)
@pytest.mark.parametrize("operation", ["search", "open"])
async def test_a_refusal_keeps_its_kind_and_not_its_words(
    operation, reply, status, code, retryable
):
    reply = {"detail": {"error": SECRET}} if reply is None else reply
    tavily = Tavily(reply, status=status)

    with pytest.raises(ProviderFailure) as refused:
        if operation == "search":
            await _search(tavily)
        else:
            await TavilyPageOpenProvider(tavily.client).open(
                ["https://a.test/"], "", query_index=1
            )

    assert (refused.value.code, refused.value.retryable) == (code, retryable)
    assert refused.value.provider == "tavily"
    assert SECRET not in str(refused.value)


async def test_the_model_reads_the_kind_of_failure_and_none_of_the_providers_words():
    tavily = Tavily({"detail": {"error": SECRET}}, status=401)
    session = _session(
        text=(TavilyTextSearchProvider(tavily.client),),
        openers=(TavilyPageOpenProvider(tavily.client),),
    )

    with tool_execution_context(web_research_session=session):
        searched = await create_web_search_tool().ainvoke(
            {"query": "release notes", "objective": "find the release"}
        )
        opened = await create_web_open_tool().ainvoke(
            {"urls": ["https://a.test/"], "question": "What changed?"}
        )

    assert json.loads(searched)["failures"][0]["code"] == "authentication"
    assert json.loads(opened)["pages"][0]["error_code"] == "authentication"
    assert SECRET not in searched + opened


# --- pages ----------------------------------------------------------------------------


async def test_opening_pages_asks_for_the_passages_that_answer_the_question():
    tavily = Tavily()

    await TavilyPageOpenProvider(
        tavily.client, depth="advanced", text_format="text", timeout=12.0
    ).open(["https://a.test/", "https://b.test/"], "What changed?", query_index=1)

    assert tavily.asked == [
        (
            "/extract",
            {
                "urls": ["https://a.test/", "https://b.test/"],
                "query": "What changed?",
                "chunks_per_source": 3,
                "extract_depth": "advanced",
                "format": "text",
                "timeout": 12.0,
                "include_images": False,
            },
        )
    ]


async def test_opening_a_page_without_a_question_asks_for_the_page():
    tavily = Tavily()

    await TavilyPageOpenProvider(tavily.client).open(["https://a.test/"], "", query_index=1)

    sent = tavily.asked[0][1]
    assert "query" not in sent
    assert "chunks_per_source" not in sent


async def test_a_page_that_failed_is_named_beside_the_ones_that_opened():
    reply = json.loads((FIXTURES / "tavily_extract_partial.json").read_text("utf-8"))

    result = await TavilyPageOpenProvider(Tavily(reply).client).open(
        ["https://docs.example.test/release", "https://docs.example.test/missing"],
        "",
        query_index=1,
    )

    assert [source.url for source in result.sources] == ["https://docs.example.test/release"]
    assert [(page.url, page.code) for page in result.failed] == [
        ("https://docs.example.test/missing", "timeout")
    ]


async def test_pages_beyond_the_deployments_limit_are_reported_and_not_requested():
    tavily = Tavily()

    result = await TavilyPageOpenProvider(tavily.client, max_urls=1).open(
        ["https://a.test/", "https://b.test/"], "", query_index=1
    )

    assert tavily.asked[0][1]["urls"] == ["https://a.test/"]
    assert [(page.url, page.code) for page in result.failed] == [
        ("https://b.test/", "page_open_limit")
    ]


# --- when it is on --------------------------------------------------------------------


def _settings(**overrides) -> SimpleNamespace:
    return SimpleNamespace(
        **{"tavily_api_key": "test-key", "web_research_tavily_enabled": True, **overrides}
    )


def _offered(settings, allowlist=()) -> tuple[int, int]:
    text, openers = tavily_providers(settings, health_key="tavily:x", allowlist=allowlist)
    return len(text), len(openers)


def test_a_key_and_the_setting_turn_it_on():
    assert _offered(_settings()) == (1, 1)


def test_a_key_does_not_turn_on_what_the_setting_turned_off():
    assert _offered(_settings(web_research_tavily_enabled=False)) == (0, 0)


def test_without_a_key_it_is_off():
    assert _offered(_settings(tavily_api_key="")) == (0, 0)


@pytest.mark.parametrize(
    ("allowlist", "offered"),
    [
        (["tavily"], (1, 1)),
        (["time", "tavily_search"], (1, 0)),
        (["tavily_extract"], (0, 1)),
        (["time"], (0, 0)),
    ],
)
def test_an_agents_allowlist_still_decides(allowlist, offered):
    assert _offered(_settings(), allowlist) == offered
