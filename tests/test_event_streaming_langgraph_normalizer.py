from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.services.event_streaming.langchain_v3 import (
    V3ProtocolTranslator,
    iter_v3_events_from_graph,
)

# ---------------------------------------------------------------------------
# Experimental v3 protocol translator — the active production path.
# ---------------------------------------------------------------------------


def _v3(method, data, *, seq, namespace=None, interrupts=None):
    params = {"namespace": namespace or [], "timestamp": 0, "data": data}
    if interrupts is not None:
        params["interrupts"] = interrupts
    return {"type": "event", "method": method, "params": params, "seq": seq}


def _messages_event(message_event, *, node="chat_agent", seq=1, namespace=None):
    # LangGraph emits messages-channel data as a tuple at runtime, not a list.
    return _v3(
        "messages",
        (message_event, {"langgraph_node": node, "run_id": "r1"}),
        seq=seq,
        namespace=namespace,
    )


def test_translator_text_delta_becomes_message_delta():
    t = V3ProtocolTranslator()
    events = list(
        t.translate(
            _messages_event(
                {
                    "event": "content-block-delta",
                    "index": 0,
                    "delta": {"type": "text-delta", "text": "hi"},
                }
            )
        )
    )
    assert [e.type for e in events] == ["message_delta"]
    assert events[0].data["text"] == "hi"
    assert events[0].node == "chat_agent"


def test_translator_reasoning_delta_becomes_reasoning_delta():
    t = V3ProtocolTranslator()
    events = list(
        t.translate(
            _messages_event(
                {
                    "event": "content-block-delta",
                    "index": 0,
                    "delta": {"type": "reasoning-delta", "reasoning": "plan"},
                }
            )
        )
    )
    assert [e.type for e in events] == ["reasoning_delta"]
    assert events[0].data["text"] == "plan"


def test_translator_block_delta_tool_call_chunk_becomes_tool_call_delta():
    t = V3ProtocolTranslator()
    events = list(
        t.translate(
            _messages_event(
                {
                    "event": "content-block-delta",
                    "index": 0,
                    "delta": {
                        "type": "block-delta",
                        "fields": {
                            "type": "tool_call_chunk",
                            "id": "call-1",
                            "name": "search_documents",
                            "args": '{"query"',
                        },
                    },
                }
            )
        )
    )
    assert [e.type for e in events] == ["tool_call_delta"]
    assert events[0].tool_call_id == "call-1"
    assert events[0].tool_name == "search_documents"
    assert events[0].data["args_delta"] == '{"query"'


def _worker_messages_event(
    message_event,
    *,
    seq=1,
    dispatch_id="d1",
    task_id="w1",
    agent="search_agent",
):
    return _v3(
        "messages",
        (
            message_event,
            {
                "langgraph_node": "planning_agent",
                "run_id": "r1",
                "internal": True,
                "purpose": "planning_subagent",
                "subagent": True,
                "subagent_agent": agent,
                "subagent_dispatch_id": dispatch_id,
                "subagent_task_id": task_id,
                "tags": ["internal", "planning_subagent"],
            },
        ),
        seq=seq,
    )


def test_translator_routes_worker_reasoning_delta_to_subagent_message_delta():
    t = V3ProtocolTranslator()
    events = list(
        t.translate(
            _worker_messages_event(
                {
                    "event": "content-block-delta",
                    "index": 0,
                    "delta": {"type": "reasoning-delta", "reasoning": "worker plan"},
                }
            )
        )
    )
    assert [e.type for e in events] == ["subagent_message_delta"]
    assert events[0].data == {"text": "worker plan", "channel": "reasoning"}
    assert events[0].subagent is not None
    assert events[0].subagent.id == "d1:w1"
    assert events[0].subagent.name == "search_agent"
    assert events[0].subagent.path == ["d1", "w1"]
    assert events[0].subagent.status == "running"


def test_translator_routes_worker_text_delta_to_subagent_message_delta():
    t = V3ProtocolTranslator()
    events = list(
        t.translate(
            _worker_messages_event(
                {
                    "event": "content-block-delta",
                    "index": 0,
                    "delta": {"type": "text-delta", "text": "worker answer"},
                }
            )
        )
    )
    assert [e.type for e in events] == ["subagent_message_delta"]
    assert events[0].data == {"text": "worker answer", "channel": "text"}


def test_translator_distinguishes_same_task_id_across_dispatches():
    message_event = {
        "event": "content-block-delta",
        "index": 0,
        "delta": {"type": "text-delta", "text": "worker answer"},
    }
    translator = V3ProtocolTranslator()

    refs = [
        list(
            translator.translate(
                _worker_messages_event(message_event, dispatch_id=dispatch_id)
            )
        )[0].subagent
        for dispatch_id in ("d1", "d2")
    ]

    assert [ref.id for ref in refs] == ["d1:w1", "d2:w1"]
    assert [ref.path for ref in refs] == [["d1", "w1"], ["d2", "w1"]]


def test_translator_suppresses_worker_message_lifecycle_and_tool_chunks():
    t = V3ProtocolTranslator()
    for message_event in (
        {"event": "message-start", "id": "m1", "role": "assistant"},
        {"event": "message-finish", "usage": {}},
        {
            "event": "content-block-delta",
            "index": 0,
            "delta": {
                "type": "block-delta",
                "fields": {"type": "tool_call_chunk", "id": "c1", "name": "t", "args": "{"},
            },
        },
    ):
        assert list(t.translate(_worker_messages_event(message_event))) == []


def test_translator_drops_internal_non_subagent_run_deltas():
    t = V3ProtocolTranslator()
    event = _v3(
        "messages",
        (
            {
                "event": "content-block-delta",
                "index": 0,
                "delta": {"type": "text-delta", "text": "summary text"},
            },
            {"langgraph_node": "chat_agent", "internal": True, "tags": ["internal"]},
        ),
        seq=1,
    )
    assert list(t.translate(event)) == []


def test_translator_content_block_finish_tool_call_becomes_tool_call_available():
    t = V3ProtocolTranslator()
    events = list(
        t.translate(
            _messages_event(
                {
                    "event": "content-block-finish",
                    "index": 0,
                    "content": {
                        "type": "tool_call",
                        "id": "call-1",
                        "name": "search_documents",
                        "args": {"query": "x"},
                    },
                },
                node="rag_agent",
            )
        )
    )
    assert [e.type for e in events] == ["tool_call_available"]
    assert events[0].tool_call_id == "call-1"
    assert events[0].tool_name == "search_documents"
    assert events[0].data["args"] == {"query": "x"}


def test_translator_new_tool_message_in_values_becomes_tool_execution_end():
    t = V3ProtocolTranslator()
    ai = AIMessage(
        content="", tool_calls=[{"id": "call-1", "name": "search_documents", "args": {}}]
    )
    tool_msg = ToolMessage(content="results", tool_call_id="call-1", name="search_documents")
    # First snapshot: just the AI message (tool call available).
    list(t.translate(_v3("values", {"messages": [ai]}, seq=1)))
    # Second snapshot: the tool result arrives.
    events = list(t.translate(_v3("values", {"messages": [ai, tool_msg]}, seq=2)))
    end = [e for e in events if e.type == "tool_execution_end"]
    assert len(end) == 1
    assert end[0].tool_call_id == "call-1"
    assert end[0].tool_name == "search_documents"
    assert end[0].data["output"] == "results"


def test_translator_lifecycle_started_and_completed_become_subagent_events():
    t = V3ProtocolTranslator()
    ns = ["subflow:abc"]
    started = list(
        t.translate(
            _v3(
                "lifecycle",
                {"event": "started", "namespace": ns, "graph_name": "subflow"},
                seq=1,
                namespace=[],
            )
        )
    )
    completed = list(
        t.translate(_v3("lifecycle", {"event": "completed", "namespace": ns}, seq=2, namespace=[]))
    )
    assert [e.type for e in started] == ["subagent_start"]
    assert started[0].subagent is not None
    assert started[0].subagent.status == "running"
    assert [e.type for e in completed] == ["subagent_end"]
    assert completed[0].subagent.status == "completed"


# ---------------------------------------------------------------------------
# iter_v3_events_from_graph: the one v3 path.
# ---------------------------------------------------------------------------


class _FakeV3Graph:
    """A graph that implements the experimental v3 contract (await then iterate)."""

    def __init__(self, raw_events):
        self._raw_events = raw_events

    async def astream_events(self, _input, *, config=None, version="v2", **kwargs):
        events = self._raw_events

        async def _gen():
            for event in events:
                yield event

        return _gen()


@pytest.mark.asyncio
async def test_iter_v3_uses_protocol_path_for_v3_graph():
    graph = _FakeV3Graph(
        [
            _messages_event(
                {
                    "event": "content-block-delta",
                    "index": 0,
                    "delta": {"type": "text-delta", "text": "hi"},
                }
            ),
        ]
    )
    events = [e async for e in iter_v3_events_from_graph(graph, {"messages": []}, config={})]
    assert any(e.type == "message_delta" and e.data["text"] == "hi" for e in events)


class _StartupFailingGraph:
    """A supported v3 graph whose run raises on its first event.

    ``astream`` is the retired tuple protocol; it counts every entry.
    """

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc
        self.tuple_invocations = 0

    async def astream_events(self, _input, *, config=None, version="v2", **kwargs):
        exc = self._exc

        async def _run():
            raise exc
            yield  # pragma: no cover - makes this an async generator

        return _run()

    async def astream(self, _input, *, config=None, stream_mode=None, **kwargs):
        self.tuple_invocations += 1
        return
        yield  # pragma: no cover - makes this an async generator


@pytest.mark.asyncio
@pytest.mark.parametrize("exc_type", [NotImplementedError, AttributeError, TypeError, ValueError])
async def test_a_startup_error_is_raised_and_never_restarts_the_graph_on_tuples(exc_type):
    """These four used to mean "no v3 here, try tuples". On a supported stack
    v3 always exists, so each is a real failure of this run."""
    graph = _StartupFailingGraph(exc_type("startup failed"))

    with pytest.raises(exc_type, match="startup failed"):
        _ = [e async for e in iter_v3_events_from_graph(graph, {"messages": []}, config={})]

    assert graph.tuple_invocations == 0


@pytest.mark.asyncio
async def test_a_graph_without_the_v3_protocol_is_an_error_not_a_fallback():
    class _TupleOnlyGraph:
        async def astream(self, *_args, **_kwargs):
            raise AssertionError("the tuple protocol is retired")
            yield  # pragma: no cover - makes this an async generator

    with pytest.raises(AttributeError, match="astream_events"):
        _ = [e async for e in iter_v3_events_from_graph(_TupleOnlyGraph(), {}, config={})]


def test_translator_drops_an_empty_reasoning_delta():
    t = V3ProtocolTranslator()
    event = _messages_event(
        {"event": "content-block-delta", "index": 0, "delta": {"type": "reasoning-delta"}}
    )
    assert list(t.translate(event)) == []
