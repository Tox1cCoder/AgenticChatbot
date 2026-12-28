"""A provider failure after answer text has streamed ends the turn; it is never replayed.

Retrying or falling back once the user has seen ``Hel`` would show them a
second, different answer glued to the first. Before any answer text, the
middleware still retries and falls back. These tests drive a real compiled
``chat_agent`` subgraph through the production stream translator and
projector, with a provider double that yields chunks through LangChain's own
streaming protocol and never calls a callback itself -- so the guard must
observe what the framework delivers, not what the double announces.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import Field

from app.ai import provider_resilience
from app.ai.graph import _stream_failure_event
from app.ai.workflow.middleware import AnswerVisibilityMiddleware, RuntimeModelMiddleware
from app.core.runtime_modeling import ResolvedRuntimeModelConfig, RuntimeFallbackConfig
from app.services.event_streaming.graph_public_projection import (
    GraphPublicStreamProjector,
    StreamProjectionContext,
)
from app.services.event_streaming.langchain_v3 import iter_v3_events_from_graph

_REQUEST = httpx.Request("POST", "https://provider.example.test/v1/generate")


def _dropped() -> Exception:
    return httpx.RemoteProtocolError("peer closed connection", request=_REQUEST)


def _tool_call_chunk() -> AIMessageChunk:
    return AIMessageChunk(
        content="",
        tool_call_chunks=[
            {"name": "web_search", "args": '{"query": "news"}', "id": "call-1", "index": 0}
        ],
    )


def _reasoning_chunk() -> AIMessageChunk:
    return AIMessageChunk(content=[{"type": "reasoning", "reasoning": "thinking it over"}])


class ScriptedProvider(BaseChatModel):
    """Each call plays the next script: chunks, then optionally an exception."""

    label: str
    scripts: list[list[Any]] = Field(default_factory=list)
    calls: int = 0
    #: Pass ``streaming=True`` to stream on a plain ``ainvoke`` (legacy callers),
    #: as the production clients are built; LangChain honours it only when set.
    streaming: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("the scripted provider only streams")

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        script = self.scripts[min(self.calls, len(self.scripts) - 1)]
        self.calls += 1
        for step in script:
            if isinstance(step, BaseException):
                raise step
            chunk = step if isinstance(step, AIMessageChunk) else AIMessageChunk(content=step)
            yield ChatGenerationChunk(message=chunk)


def _config(*, with_fallback: bool) -> ResolvedRuntimeModelConfig:
    fallback = None
    if with_fallback:
        fallback = RuntimeFallbackConfig(
            provider="openai",
            model="fallback-model",
            temperature=1.0,
            api_key="k2",
            key_source="env",
        )
    return ResolvedRuntimeModelConfig(
        agent_key="chat",
        provider="gemini",
        model="primary-model",
        temperature=1.0,
        api_key="k1",
        key_source="user",
        source="default",
        capabilities={"supports_tool_calling": True},
        fallback_config=fallback,
    )


class _Resolver:
    def __init__(self, config: ResolvedRuntimeModelConfig) -> None:
        self.config = config

    def resolve_runtime_config(self, user_id, agent_key, request_override=None, **kwargs):
        return self.config


class _Factory:
    def __init__(self, primary: ScriptedProvider, fallback: ScriptedProvider) -> None:
        self.models = {"gemini": primary, "openai": fallback}

    def create_model_from_runtime(self, config, **kwargs):
        return self.models[config.provider]


@tool
def web_search(query: str) -> str:
    """Search the web."""
    return f"results for {query}"


def _graph(
    primary: ScriptedProvider,
    fallback: ScriptedProvider,
    *,
    with_fallback: bool = True,
    web: bool = False,
):
    middleware = RuntimeModelMiddleware(
        runtime_model_resolver=_Resolver(_config(with_fallback=with_fallback)),
        model_factory=_Factory(primary, fallback),
        agent_key="chat",
        user_id="user-1",
        model_request=None,
    )
    visibility = AnswerVisibilityMiddleware(
        evidence=lambda: "admitted" if web and primary.calls else "not_required"
    )
    agent = create_agent(
        model=primary, tools=[web_search] if web else [], middleware=[middleware, visibility]
    )
    outer = StateGraph(MessagesState)
    outer.add_node("chat_agent", agent)
    outer.add_edge(START, "chat_agent")
    outer.add_edge("chat_agent", END)
    return outer.compile()


async def _run(graph) -> list:
    projector = GraphPublicStreamProjector()
    ctx = StreamProjectionContext()
    public: list = []
    try:
        async for event in iter_v3_events_from_graph(
            graph, {"messages": [HumanMessage(content="hi")]}
        ):
            public.extend(projector.map_event(event, ctx))
    except Exception as exc:  # noqa: BLE001 - the graph surface under test
        public.append(_stream_failure_event(exc, operation="turn execution"))
    return public


def _text(events: list) -> str:
    return "".join(
        str((event.data or {}).get("text") or "")
        for event in events
        if event.type in {"message_delta", "content_delta"}
    )


def _errors(events: list) -> list:
    return [event for event in events if event.type == "error"]


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    async def _skip(_delay: float) -> None:
        return None

    monkeypatch.setattr(provider_resilience, "_sleep", _skip)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


def _assert_interrupted(events: list) -> None:
    errors = _errors(events)
    assert len(errors) == 1, events
    assert errors[0].data["status_code"] == 503
    assert errors[0].data["error_code"] == "provider_stream_interrupted"
    assert errors[0].data["error"] == "The provider connection was interrupted. Retry the answer."


@pytest.mark.parametrize("overflow", [False, True])
async def test_failure_after_answer_text_is_neither_retried_nor_replayed(overflow):
    failure = RuntimeError("maximum context length exceeded") if overflow else _dropped()
    primary = ScriptedProvider(label="primary", scripts=[["Hel", failure]])
    fallback = ScriptedProvider(label="fallback", scripts=[["Recovered"]])
    graph = _graph(primary, fallback)

    events = await _run(graph)

    assert primary.calls == 1
    assert fallback.calls == 0
    assert _text(events) == "Hel"
    _assert_interrupted(events)


async def test_private_tool_round_can_retry_without_publishing_partial_text():
    primary = ScriptedProvider(label="primary", scripts=[["Private", _dropped()], ["Done"]])
    fallback = ScriptedProvider(label="fallback", scripts=[["Recovered"]])
    events = await _run(_graph(primary, fallback, web=True))
    assert primary.calls == 2
    assert fallback.calls == 0
    assert all("Private" not in str(event.data) for event in events)
    assert not _errors(events)


async def test_answer_after_a_successful_web_tool_is_still_guarded():
    primary = ScriptedProvider(
        label="primary",
        scripts=[[_tool_call_chunk()], ["Based on the results, Hel", _dropped()]],
    )
    fallback = ScriptedProvider(label="fallback", scripts=[["Recovered"]])

    events = await _run(_graph(primary, fallback, web=True))

    assert primary.calls == 2
    assert fallback.calls == 0
    assert "Recovered" not in _text(events)
    _assert_interrupted(events)


@pytest.mark.parametrize(
    "prefix",
    [[], [_reasoning_chunk()], [_tool_call_chunk()], [""]],
    ids=["nothing", "reasoning-only", "tool-fragment", "empty-chunk"],
)
async def test_failure_before_answer_text_retries_the_same_provider(prefix):
    primary = ScriptedProvider(label="primary", scripts=[[*prefix, _dropped()], ["Hello"]])
    fallback = ScriptedProvider(label="fallback", scripts=[["Recovered"]])

    events = await _run(_graph(primary, fallback))

    assert primary.calls == 2
    assert fallback.calls == 0
    assert _text(events) == "Hello"
    assert _errors(events) == []


async def test_exhausted_primary_falls_back_with_its_own_attempts():
    primary = ScriptedProvider(label="primary", scripts=[[_dropped()]])
    fallback = ScriptedProvider(label="fallback", scripts=[[_dropped()], ["Recovered"]])

    events = await _run(_graph(primary, fallback))

    assert primary.calls == 3  # one attempt plus llm_max_retries=2
    assert fallback.calls == 2
    assert _text(events) == "Recovered"
    assert _errors(events) == []


async def test_fallback_failing_after_its_own_text_ends_the_turn():
    primary = ScriptedProvider(label="primary", scripts=[[_dropped()]])
    fallback = ScriptedProvider(label="fallback", scripts=[["Reco", _dropped()]])

    events = await _run(_graph(primary, fallback))

    assert primary.calls == 3
    assert fallback.calls == 1
    assert _text(events) == "Reco"
    _assert_interrupted(events)


def _retries(events: list) -> list[dict]:
    return [dict(event.data) for event in events if event.type == "provider_retry"]


async def test_a_scheduled_retry_is_announced_on_the_stream():
    primary = ScriptedProvider(label="primary", scripts=[[_dropped()], ["Hello"]])
    fallback = ScriptedProvider(label="fallback", scripts=[["Recovered"]])

    events = await _run(_graph(primary, fallback))

    assert _retries(events) == [
        {"attempt": 2, "max_attempts": 3, "delay_seconds": pytest.approx(0.5, abs=0.13)}
    ]
    assert _text(events) == "Hello"


async def test_retries_that_end_after_text_still_end_with_the_typed_error():
    primary = ScriptedProvider(label="primary", scripts=[[_dropped()], ["Hel", _dropped()]])
    fallback = ScriptedProvider(label="fallback", scripts=[["Recovered"]])

    events = await _run(_graph(primary, fallback))

    assert [notice["attempt"] for notice in _retries(events)] == [2]
    assert fallback.calls == 0
    _assert_interrupted(events)
