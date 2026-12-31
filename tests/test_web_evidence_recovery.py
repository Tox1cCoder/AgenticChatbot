"""Web results found in parallel outlive the worker that found them, under their own IDs."""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.ai.research_budget import ResearchBudget
from app.ai.tool_context import tool_execution_context
from app.ai.web_research.contracts import (
    PageOpenResult,
    ProviderSource,
    ResearchRequest,
    ResearchScope,
)
from app.ai.web_research.providers import ProviderResolver
from app.ai.web_research.service import WebResearchService
from app.ai.web_tools import create_web_open_tool, create_web_search_tool
from app.ai.workflow.middleware import WebEvidenceMiddleware, _latest_evidence

CONFIG = {"configurable": {"thread_id": "turn-1"}}


class _Web:
    """The provider. It outlives workers, and remembers what it was asked for."""

    name = "tavily"
    health_key = "tavily:test"

    def __init__(self, *hanging: str) -> None:
        self.hanging = set(hanging)
        self.asked: list[str] = []
        self.reached = asyncio.Event()
        self.answers_now = asyncio.Event()

    async def _answer(self, subject: str) -> None:
        self.asked.append(subject)
        if subject in self.hanging:
            self.reached.set()
            await self.answers_now.wait()

    async def search(self, request, *, query_index):
        await self._answer(request.query)
        return (self._page(f"https://{request.query}.test/found", query_index),)

    async def open(self, urls, question, *, query_index):
        for url in urls:
            await self._answer(url)
        return PageOpenResult(sources=tuple(self._page(url, query_index) for url in urls))

    @staticmethod
    def _page(url: str, query_index: int) -> ProviderSource:
        return ProviderSource(
            provider="tavily", url=url, snippet=f"Read {url}", rank=1, query_index=query_index
        )


def _session(web: _Web):
    service = WebResearchService(resolver=ProviderResolver(text=(web,), openers=(web,)))
    scope = ResearchScope(
        conversation_id=str(uuid4()), user_id=str(uuid4()), logical_turn_id=str(uuid4())
    )
    return service.new_session(scope, ResearchBudget(), mode="quick")


class _Model(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def _search(subject: str) -> dict:
    return {
        "name": "web_search",
        "args": {"query": subject, "objective": f"Find {subject}"},
        "id": f"call-{subject}",
        "type": "tool_call",
    }


def _open(url: str) -> dict:
    return {
        "name": "web_open",
        "args": {"urls": [url], "question": "What does it say?"},
        "id": f"call-{url}",
        "type": "tool_call",
    }


async def _work(web: _Web, saver, replies: list[AIMessage], given) -> tuple[dict, object]:
    """One worker process: its own session, its own graph, the shared checkpoints."""
    session = _session(web)
    agent = create_agent(
        _Model(messages=iter(replies)),
        tools=[create_web_search_tool(), create_web_open_tool()],
        middleware=[WebEvidenceMiddleware(session=session)],
        checkpointer=saver,
    )
    with tool_execution_context(web_research_session=session):
        return await agent.ainvoke(given, CONFIG, durability="sync"), session


async def _lose_the_worker(web: _Web, saver, replies, given, *, finished: int) -> None:
    """Stop a worker while one call hangs and ``finished`` others are saved."""
    worker = asyncio.create_task(_work(web, saver, replies, given))
    async with asyncio.timeout(10):
        await web.reached.wait()
        while True:
            saved = (await saver.aget_tuple(CONFIG)).pending_writes or []
            if len({task for task, channel, _ in saved if channel == "messages"}) == finished:
                break
            await asyncio.sleep(0.01)
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)
    web.hanging.clear()
    web.reached.clear()


def _cited(state: dict) -> dict[str, str]:
    """Every source ID the model was told, with the address it stands for."""
    told: dict[str, str] = {}
    for message in state["messages"]:
        if isinstance(message, ToolMessage):
            for source in json.loads(message.content)["sources"]:
                assert told.setdefault(source["source_id"], source["url"]) == source["url"]
    return told


@pytest.mark.parametrize(
    ("calls", "lost"),
    [
        ([_search("alpha"), _search("bravo")], "bravo"),
        ([_open("https://page.test/a"), _search("bravo")], "bravo"),
        ([_search("alpha"), _open("https://page.test/a")], "https://page.test/a"),
    ],
    ids=["two_searches", "page_kept", "page_lost"],
)
async def test_a_finished_web_result_keeps_its_source_id_when_the_other_call_is_repeated(
    calls, lost
):
    web, saver = _Web(lost), InMemorySaver()
    asks = AIMessage(content="", tool_calls=calls)
    await _lose_the_worker(
        web, saver, [asks], {"messages": [HumanMessage(content="Compare them")]}, finished=1
    )

    state, session = await _work(web, saver, [AIMessage(content="Done")], None)

    # Only the call that was lost is made again.
    assert sorted(web.asked) == sorted([*{*web.asked}, lost])
    cited = _cited(state)
    assert set(cited) == {"S1", "S2"} and len(set(cited.values())) == 2
    known = {r.source_id: str(r.url) for r in session.source_registry.records}
    assert known == cited
    saved = {s["source_id"]: s["url"] for s in state["web_evidence"]["sources"]}
    assert saved == cited


async def test_results_survive_a_second_lost_worker():
    web, saver = _Web("charlie"), InMemorySaver()
    asks = AIMessage(content="", tool_calls=[_search(s) for s in ("alpha", "bravo", "charlie")])
    await _lose_the_worker(
        web, saver, [asks], {"messages": [HumanMessage(content="Compare")]}, finished=2
    )
    web.hanging.add("charlie")
    await _lose_the_worker(web, saver, [], None, finished=2)

    state, session = await _work(web, saver, [AIMessage(content="Done")], None)

    assert sorted(web.asked) == ["alpha", "bravo", "charlie", "charlie", "charlie"]
    assert set(_cited(state)) == {"S1", "S2", "S3"}
    assert len(session.source_registry.records) == 3


async def test_the_snapshot_taken_last_wins_whichever_is_applied_last():
    """Parallel calls write one each, in the order the model asked, not the order they ended."""
    web = _Web("bravo")
    session = _session(web)
    await session.search(ResearchRequest(query="alpha", objective="Find alpha"))
    second = asyncio.create_task(
        session.search(ResearchRequest(query="bravo", objective="Find bravo"))
    )
    await web.reached.wait()
    earlier = session.snapshot()  # The first call ends while the second is under way.
    web.answers_now.set()
    await second
    later = session.snapshot()

    assert len(later["sources"]) == 2
    assert _latest_evidence(earlier, later) == later
    assert _latest_evidence(later, earlier) == later
