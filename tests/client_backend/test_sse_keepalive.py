"""
Tests for SSE keepalive / heartbeat behaviour added to fix the sidecar
HITL resume flow (model not generating response after approval).

Covers:
- Server AI SDK endpoint emits keepalive comments during long-running operations
- Sidecar stream_sse filters heartbeat events from the upstream
- Sidecar stream_sse gives up on a server that went silent, but only for the
  AI SDK streams, whose server sends a comment every 15 seconds
"""

import asyncio
import contextlib
import json

import httpx
import pytest
from pydantic import ValidationError

from client_backend.core.config import ClientSettings, client_settings
from client_backend.services.server_api import ServerAPIClient

# Server-side AI SDK tests require qdrant_client and other heavy deps
# that may not be installed in the client-only test environment.
_server_deps_available = True
try:
    from app.api.ai_sdk import (
        StreamState,
        _build_ui_message_stream_response,
    )
    from app.services.event_streaming.events import make_event
except Exception:
    _server_deps_available = False

_skip_server = pytest.mark.skipif(
    not _server_deps_available,
    reason="Server dependencies (qdrant_client, etc.) not installed",
)


# ── Server-side AI SDK heartbeat tests ──────────────────────────────────


@_skip_server
@pytest.mark.asyncio
async def test_ai_sdk_stream_emits_heartbeats_during_slow_source():
    """The server AI SDK SSE wrapper sends keepalive comments, never a
    ``heartbeat`` data frame (the SDK's strict schema rejects it), when the
    upstream event source is slow to produce events."""
    slow_event_emitted = asyncio.Event()

    async def slow_event_source():
        await asyncio.sleep(0.05)
        slow_event_emitted.set()
        yield make_event("message_delta", sequence=1, data={"text": "hello"})
        yield make_event("complete", sequence=2)

    state = StreamState(message_id="msg-1", text_id="txt-1", reasoning_id="rsn-1")

    import app.services.event_streaming.ai_sdk_v6 as ai_sdk_v6_module

    original_interval = ai_sdk_v6_module._AI_SDK_HEARTBEAT_INTERVAL_SECONDS
    ai_sdk_v6_module._AI_SDK_HEARTBEAT_INTERVAL_SECONDS = 0.01

    try:
        response = _build_ui_message_stream_response(slow_event_source, state)
        collected: list[str] = []
        async for chunk in response.body_iterator:
            collected.append(chunk)
    finally:
        ai_sdk_v6_module._AI_SDK_HEARTBEAT_INTERVAL_SECONDS = original_interval

    all_text = "".join(collected)
    events = [line[6:] for line in all_text.split("\n") if line.startswith("data: ")]

    assert ": keepalive" in all_text.split("\n"), f"Expected a keepalive comment: {all_text}"
    assert not any('"heartbeat"' in e for e in events), events
    assert any('"text-delta"' in e for e in events), (
        f"Expected text-delta event in stream, got: {events}"
    )


@_skip_server
@pytest.mark.asyncio
async def test_ai_sdk_stream_completes_normally_without_heartbeat_when_fast():
    """When the source is fast, the stream should complete with no heartbeats."""

    async def fast_event_source():
        yield make_event("message_delta", sequence=1, data={"text": "fast"})
        yield make_event("complete", sequence=2)

    state = StreamState(message_id="msg-2", text_id="txt-2", reasoning_id="rsn-2")

    response = _build_ui_message_stream_response(fast_event_source, state)
    collected: list[str] = []
    async for chunk in response.body_iterator:
        collected.append(chunk)

    all_text = "".join(collected)
    events = [line[6:] for line in all_text.split("\n") if line.startswith("data: ")]

    assert ": keepalive" not in all_text.split("\n"), all_text
    assert events[-1] == "[DONE]"


@_skip_server
@pytest.mark.asyncio
async def test_ai_sdk_stream_handles_interrupt_event_with_heartbeat_enabled():
    """Interrupt events should still terminate the stream correctly."""

    async def interrupt_source():
        yield make_event(
            "interrupt",
            sequence=1,
            data={
                "thread_id": "t1",
                "next": ["approval"],
                "pending_tool_calls": [],
                "interrupt": {"interrupt_id": "int-1"},
                "message": "Approval needed",
            },
        )
        yield make_event("complete", sequence=2, data={"message": {"content": "unreachable"}})

    state = StreamState(message_id="msg-3", text_id="txt-3", reasoning_id="rsn-3")

    response = _build_ui_message_stream_response(interrupt_source, state)
    collected: list[str] = []
    async for chunk in response.body_iterator:
        collected.append(chunk)

    all_text = "".join(collected)
    events = [line[6:] for line in all_text.split("\n") if line.startswith("data: ")]

    assert any('"data-interrupt"' in e for e in events), (
        f"Expected data-interrupt event, got: {events}"
    )
    assert events[-1] == "[DONE]"
    assert not any('"unreachable"' in e for e in events)


# ── Sidecar stream_sse heartbeat filtering tests ───────────────────────


@pytest.mark.asyncio
async def test_stream_sse_filters_heartbeat_events(monkeypatch):
    """The sidecar's stream_sse should silently drop heartbeat events
    so they don't get forwarded to the desktop client."""

    sse_lines = [
        'data: {"type":"start","messageId":"m1"}',
        "",
        'data: {"type":"heartbeat"}',
        "",
        'data: {"type":"text-delta","delta":"hi"}',
        "",
        'data: {"type":"heartbeat"}',
        "",
        'data: {"type":"finish"}',
        "",
        "data: [DONE]",
        "",
    ]

    class FakeResponse:
        status_code = 200

        async def aiter_bytes(self):
            for line in sse_lines:
                yield f"{line}\n".encode()

        async def aread(self):
            pass

        async def aclose(self):
            pass

    class FakeStream:
        def __init__(self, *a, **kw):
            self.response = FakeResponse()

        async def __aenter__(self):
            return self.response

        async def __aexit__(self, *a):
            pass

    client = ServerAPIClient(base_url="http://test.local", timeout=5)
    client._tokens = type(
        "T",
        (),
        {
            "access_token": "fake",
        },
    )()

    real_client = await client._get_client()
    monkeypatch.setattr(real_client, "stream", lambda *a, **kw: FakeStream())

    events = [event async for event in client.stream_sse("/test")]

    event_types = [e.get("type") for e in events]
    assert "heartbeat" not in event_types, (
        f"Heartbeat events should be filtered, got: {event_types}"
    )
    assert "start" in event_types
    assert "text-delta" in event_types
    assert "finish" in event_types


# ── Sidecar stream_sse timeout configuration tests ─────────────────────


_STREAMS = pytest.mark.parametrize(
    ("method", "args", "read"),
    [
        ("stream_ai_sdk_chat", ("c-1", {}), 60),
        ("continue_ai_sdk_generation", ({},), 60),
        ("resume_ai_sdk_interrupt", ({},), 60),
        ("stream_internal_message", ({},), None),
        ("resume_interrupt", ({},), None),
        ("continue_generation", ({},), None),
    ],
)


@pytest.mark.asyncio
@_STREAMS
async def test_only_ai_sdk_streams_limit_the_silence_between_bytes(method, args, read):
    seen: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, content=b"data: [DONE]\n\n")

    client = ServerAPIClient(base_url="http://test.local", timeout=45)
    client._client = httpx.AsyncClient(
        base_url="http://test.local", transport=httpx.MockTransport(answer)
    )
    [event async for event in getattr(client, method)(*args)]
    await client.close()

    assert seen == [{"connect": 30, "read": read, "write": 30, "pool": 30}]


@pytest.mark.parametrize("seconds", [0, -1, float("inf"), float("nan")])
def test_the_silence_limit_is_a_positive_number_of_seconds(seconds):
    with pytest.raises(ValidationError):
        ClientSettings(ai_sdk_idle_seconds=seconds)


class _Upstream:
    """A server on a real socket. MockTransport enforces no timeout."""

    HEAD = (
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
    )

    def __init__(self, serve) -> None:
        self._serve = serve
        self.requests = 0
        self.hung_up = asyncio.Event()

    async def _accept(self, reader, writer) -> None:
        await reader.readuntil(b"\r\n\r\n")
        self.requests += 1
        serving = asyncio.ensure_future(self._serve(self, writer))
        # Answers end of file, or a reset, once the proxy closed its side.
        with contextlib.suppress(ConnectionError):
            while await reader.read(1024):
                pass
        self.hung_up.set()
        serving.cancel()
        await asyncio.gather(serving, return_exceptions=True)
        writer.close()

    @staticmethod
    async def send(writer, *lines: str) -> None:
        data = "".join(f"{line}\n" for line in lines).encode()
        writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        await writer.drain()

    @contextlib.asynccontextmanager
    async def running(self):
        server = await asyncio.start_server(self._accept, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        client = ServerAPIClient(base_url=f"http://127.0.0.1:{port}", timeout=5)
        try:
            yield client
        finally:
            await client.close()
            server.close()


async def _proxied(client: ServerAPIClient) -> str:
    from client_backend.api import messages as messages_api

    response = messages_api._build_sse_response(client.stream_ai_sdk_chat("c-1", {}), ai_sdk=True)
    async with asyncio.timeout(10):
        return "".join([chunk async for chunk in response.body_iterator])


def _errors(body: str) -> list[str]:
    frames = [frame for frame in _frames(body) if frame != "[DONE]"]
    return [f["data"]["errorCode"] for f in frames if f["type"] == "data-stream-error"]


@pytest.fixture
def quick(monkeypatch):
    """Half a second of silence is too much, and the client hears from us often."""
    monkeypatch.setattr(client_settings, "ai_sdk_idle_seconds", 0.5)
    monkeypatch.setattr("client_backend.api.messages._SSE_KEEPALIVE_INTERVAL_SECONDS", 0.05)


@pytest.mark.asyncio
async def test_a_server_that_never_answers_ends_the_stream(quick):
    async def silent(upstream, writer):
        await asyncio.Event().wait()

    upstream = _Upstream(silent)
    async with upstream.running() as client:
        body = await _proxied(client)
        await asyncio.wait_for(upstream.hung_up.wait(), 5)

    # Our own comments went out all the while. They say nothing about the server.
    assert ": keepalive" in body
    assert _errors(body) == ["stream_incomplete"]
    assert _frames(body)[-1] == "[DONE]"
    assert _frames(body).count("[DONE]") == 1
    assert upstream.requests == 1


@pytest.mark.asyncio
async def test_a_server_that_goes_silent_mid_answer_ends_the_stream_once(quick):
    async def partial(upstream, writer):
        writer.write(upstream.HEAD)
        await upstream.send(writer, *_PARTIAL_UPSTREAM)
        await asyncio.Event().wait()

    upstream = _Upstream(partial)
    async with upstream.running() as client:
        body = await _proxied(client)

    wire = [frame for frame in _frames(body) if frame != "[DONE]"]
    assert [frame["type"] for frame in wire][-6:] == [
        "text-delta",
        "data-stream-error",
        "error",
        "text-end",
        "finish-step",
        "finish",
    ]
    assert _errors(body) == ["stream_incomplete"]
    assert _frames(body).count("[DONE]") == 1
    # The send may have been answered and saved. A second one would be a new message.
    assert upstream.requests == 1


@pytest.mark.asyncio
async def test_comments_from_the_server_keep_a_long_call_alive(quick):
    async def working(upstream, writer):
        writer.write(upstream.HEAD)
        await upstream.send(writer, *_PARTIAL_UPSTREAM)
        for _ in range(8):
            await asyncio.sleep(0.2)
            await upstream.send(writer, ": keepalive", "")
        await upstream.send(
            writer,
            'data: {"type":"text-end","id":"t1"}',
            'data: {"type":"finish-step"}',
            'data: {"type":"finish"}',
            "data: [DONE]",
            "",
        )

    async with _Upstream(working).running() as client:
        body = await _proxied(client)

    assert _errors(body) == []
    assert [f["type"] for f in _frames(body) if f != "[DONE]"][-1] == "finish"
    assert _frames(body).count("[DONE]") == 1


@pytest.mark.asyncio
async def test_silence_after_the_finish_is_not_an_error(quick):
    async def unterminated(upstream, writer):
        writer.write(upstream.HEAD)
        await upstream.send(
            writer,
            *_PARTIAL_UPSTREAM,
            'data: {"type":"text-end","id":"t1"}',
            'data: {"type":"finish-step"}',
            'data: {"type":"finish"}',
        )
        await asyncio.Event().wait()

    async with _Upstream(unterminated).running() as client:
        body = await _proxied(client)

    assert not any(f != "[DONE]" and f["type"] == "error" for f in _frames(body))
    assert _frames(body).count("[DONE]") == 1


@pytest.mark.asyncio
async def test_a_client_that_leaves_a_silent_stream_closes_the_connection(quick, monkeypatch):
    from client_backend.api import messages as messages_api

    monkeypatch.setattr(client_settings, "ai_sdk_idle_seconds", 60)

    async def partial(upstream, writer):
        writer.write(upstream.HEAD)
        await upstream.send(writer, *_PARTIAL_UPSTREAM)
        await asyncio.Event().wait()

    upstream = _Upstream(partial)
    async with upstream.running() as client:
        response = messages_api._build_sse_response(
            client.stream_ai_sdk_chat("c-1", {}), ai_sdk=True
        )
        # Heartbeats may come first, while the connection is still being opened.
        while '"start"' not in await asyncio.wait_for(anext(response.body_iterator), 5):
            pass

        await response.body_iterator.aclose()

        await asyncio.wait_for(upstream.hung_up.wait(), 5)


@_skip_server
@pytest.mark.asyncio
async def test_ai_sdk_tool_output_event_preserves_render_payload():
    async def tool_event_source():
        yield make_event(
            "tool_call_available",
            sequence=1,
            tool_call_id="tool-call-1",
            tool_name="canva_create_presentation",
            data={"args": {"prompt": "roadmap"}},
        )
        yield make_event(
            "tool_execution_end",
            sequence=2,
            tool_call_id="tool-call-1",
            tool_name="canva_create_presentation",
            data={
                "output": "Created presentation",
                "render": {
                    "version": 1,
                    "type": "mcp_app",
                    "template_uri": "ui://canva/presentation-viewer.html",
                },
            },
        )
        yield make_event("complete", sequence=3)

    state = StreamState(message_id="msg-render", text_id="txt-render", reasoning_id="rsn-render")

    response = _build_ui_message_stream_response(tool_event_source, state)
    collected: list[str] = []
    async for chunk in response.body_iterator:
        collected.append(chunk)

    events = [
        line[6:]
        for line in "".join(collected).split("\n")
        if line.startswith("data: ") and line[6:] != "[DONE]"
    ]

    tool_output_events = [
        json.loads(event) for event in events if '"tool-output-available"' in event
    ]
    render_events = [json.loads(event) for event in events if '"data-tool-render"' in event]

    assert len(tool_output_events) == 1
    assert tool_output_events[0]["output"] == "Created presentation"
    assert "render" not in tool_output_events[0]
    assert len(render_events) == 1
    assert render_events[0]["data"]["toolCallId"] == "tool-call-1"
    assert render_events[0]["data"]["render"]["type"] == "mcp_app"
    assert render_events[0]["data"]["render"]["template_uri"] == (
        "ui://canva/presentation-viewer.html"
    )


@_skip_server
@pytest.mark.asyncio
async def test_ai_sdk_render_payload_preserves_structure_and_text_type():
    """Render must survive the SSE wrapper without being collapsed by output cleaning:
    text-typed render stays a dict; content arrays stay arrays."""

    async def tool_event_source():
        yield make_event(
            "tool_execution_end",
            sequence=1,
            tool_call_id="tool-call-text",
            tool_name="answer_tool",
            data={
                "output": "The answer is 42.",
                "render": {
                    "version": 1,
                    "type": "text",
                    "text": "The answer is 42.",
                    "model_content": "The answer is 42.",
                    "content": [{"type": "text", "text": "The answer is 42."}],
                },
            },
        )
        yield make_event("complete", sequence=2)

    state = StreamState(message_id="msg-x", text_id="txt-x", reasoning_id="rsn-x")

    response = _build_ui_message_stream_response(tool_event_source, state)
    collected: list[str] = []
    async for chunk in response.body_iterator:
        collected.append(chunk)

    events = [
        line[6:]
        for line in "".join(collected).split("\n")
        if line.startswith("data: ") and line[6:] != "[DONE]"
    ]
    render_events = [json.loads(event) for event in events if '"data-tool-render"' in event]

    assert len(render_events) == 1
    render = render_events[0]["data"]["render"]
    assert isinstance(render, dict), "render must remain a dict, not be collapsed to a string"
    assert render["type"] == "text"
    assert render["text"] == "The answer is 42."
    assert isinstance(render["content"], list)
    assert render["content"][0]["type"] == "text"
    assert render["content"][0]["text"] == "The answer is 42."


# ── Sidecar terminal classification (AI SDK proxy) ──────────────────────


def _fake_upstream(monkeypatch, client, lines):
    class _Response:
        status_code = 200

        async def aiter_bytes(self):
            for line in lines:
                yield f"{line}\n".encode()

        async def aread(self):
            return b""

    class _Stream:
        async def __aenter__(self):
            return _Response()

        async def __aexit__(self, *exc_info):
            return False

    async def _install():
        real_client = await client._get_client()
        monkeypatch.setattr(real_client, "stream", lambda *a, **kw: _Stream())

    return _install()


def _client() -> ServerAPIClient:
    client = ServerAPIClient(base_url="http://test.local", timeout=5)
    client._tokens = type("T", (), {"access_token": "fake"})()
    return client


_PARTIAL_UPSTREAM = [
    'data: {"type":"start","messageId":"m1"}',
    "",
    'data: {"type":"start-step"}',
    "",
    'data: {"type":"text-start","id":"t1"}',
    "",
    'data: {"type":"text-delta","id":"t1","delta":"partial"}',
    "",
]


@pytest.mark.asyncio
async def test_stream_sse_requires_done_only_when_asked(monkeypatch):
    from client_backend.services.server_api import ServerStreamIncompleteError

    client = _client()
    await _fake_upstream(monkeypatch, client, _PARTIAL_UPSTREAM)

    lenient = [event async for event in client.stream_sse("/test")]
    assert [event["type"] for event in lenient] == [
        "start",
        "start-step",
        "text-start",
        "text-delta",
    ]

    received = []
    with pytest.raises(ServerStreamIncompleteError):
        async for event in client.stream_sse("/test", require_done=True):
            received.append(event)
    assert len(received) == 4


@pytest.mark.asyncio
async def test_stream_sse_ignores_bytes_after_the_first_done(monkeypatch):
    client = _client()
    lines = [*_PARTIAL_UPSTREAM, "data: [DONE]", "", 'data: {"type":"junk"}', ""]
    await _fake_upstream(monkeypatch, client, lines)

    events = [event async for event in client.stream_sse("/test", require_done=True)]

    assert "junk" not in [event["type"] for event in events]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args", "required"),
    [
        ("stream_ai_sdk_chat", ("c-1", {}), True),
        ("continue_ai_sdk_generation", ({},), True),
        ("resume_ai_sdk_interrupt", ({},), True),
        ("stream_internal_message", ({},), False),
        ("resume_interrupt", ({},), False),
        ("continue_generation", ({},), False),
    ],
)
async def test_only_ai_sdk_streams_require_the_terminator(monkeypatch, method, args, required):
    client = _client()
    seen: list[bool] = []

    async def fake_stream_sse(path, method="POST", *, require_done=False, **kwargs):
        seen.append(require_done)
        yield {"type": "start"}

    monkeypatch.setattr(client, "stream_sse", fake_stream_sse)
    [event async for event in getattr(client, method)(*args)]

    assert seen == [required]


async def _proxy_body(monkeypatch, lines) -> str:
    from client_backend.api import messages as messages_api

    client = _client()
    await _fake_upstream(monkeypatch, client, lines)
    response = messages_api._build_sse_response(
        client.stream_sse("/api/chat/c-1", require_done=True), ai_sdk=True
    )
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
    return "".join(chunks)


def _frames(body: str) -> list:
    return [
        line[6:] if line[6:] == "[DONE]" else json.loads(line[6:])
        for line in body.split("\n")
        if line.startswith("data: ")
    ]


@pytest.mark.asyncio
async def test_ai_sdk_proxy_reports_upstream_eof_as_incomplete(monkeypatch):
    frames = _frames(await _proxy_body(monkeypatch, _PARTIAL_UPSTREAM))
    wire = [frame for frame in frames if frame != "[DONE]"]

    assert [frame["type"] for frame in wire] == [
        "start",
        "start-step",
        "text-start",
        "text-delta",
        "data-stream-error",
        "error",
        "text-end",
        "finish-step",
        "finish",
    ]
    assert wire[4]["data"] == {"errorCode": "stream_incomplete"}
    assert wire[6] == {"type": "text-end", "id": "t1"}
    assert wire[-1] == {"type": "finish", "finishReason": "error"}
    assert frames.count("[DONE]") == 1
    assert frames[-1] == "[DONE]"


@pytest.mark.asyncio
async def test_ai_sdk_proxy_reports_a_malformed_upstream_frame_explicitly(monkeypatch):
    lines = [
        *_PARTIAL_UPSTREAM,
        "data: {not json",
        "",
        'data: {"type":"finish"}',
        "",
        "data: [DONE]",
    ]
    body = await _proxy_body(monkeypatch, lines)
    frames = _frames(body)
    wire = [frame for frame in frames if frame != "[DONE]"]

    assert "{not json" not in body, "an invalid frame must never reach the SDK parser"
    assert [frame["type"] for frame in wire][-5:] == [
        "data-stream-error",
        "error",
        "text-end",
        "finish-step",
        "finish",
    ]
    assert wire[-5]["data"] == {"errorCode": "stream_malformed"}
    assert wire[-1] == {"type": "finish", "finishReason": "error"}
    assert frames.count("[DONE]") == 1


@pytest.mark.asyncio
async def test_internal_proxy_still_passes_a_non_json_frame_through(monkeypatch):
    from client_backend.api import messages as messages_api

    async def upstream():
        yield {"raw": "not-json"}

    response = messages_api._build_sse_response(upstream(), ai_sdk=False)
    body = "".join([chunk async for chunk in response.body_iterator])

    assert body == "data: not-json\n\n"


async def _proxy_body_with_drop(monkeypatch, lines) -> str:
    """The upstream sends ``lines`` then the connection drops mid-response."""
    import httpx

    from client_backend.api import messages as messages_api

    class _Response:
        status_code = 200

        async def aiter_bytes(self):
            for line in lines:
                yield f"{line}\n".encode()
            raise httpx.RemoteProtocolError("peer closed connection without sending complete body")

        async def aread(self):
            return b""

    class _Stream:
        async def __aenter__(self):
            return _Response()

        async def __aexit__(self, *exc_info):
            return False

    client = _client()
    real_client = await client._get_client()
    monkeypatch.setattr(real_client, "stream", lambda *a, **kw: _Stream())
    response = messages_api._build_sse_response(client.stream_ai_sdk_chat("c-1", {}), ai_sdk=True)
    return "".join([chunk async for chunk in response.body_iterator])


@pytest.mark.asyncio
async def test_an_upstream_connection_drop_is_reported_as_incomplete(monkeypatch):
    body = await _proxy_body_with_drop(monkeypatch, _PARTIAL_UPSTREAM)
    wire = [frame for frame in _frames(body) if frame != "[DONE]"]

    assert "peer closed" not in body
    codes = [f["data"].get("errorCode") for f in wire if f["type"] == "data-stream-error"]
    assert codes == ["stream_incomplete"]
    assert wire[-1] == {"type": "finish", "finishReason": "error"}


@pytest.mark.asyncio
async def test_an_upstream_connection_drop_after_finish_is_not_an_error(monkeypatch):
    lines = [
        *_PARTIAL_UPSTREAM,
        'data: {"type":"text-end","id":"t1"}',
        'data: {"type":"finish-step"}',
        'data: {"type":"finish"}',
    ]
    frames = _frames(await _proxy_body_with_drop(monkeypatch, lines))

    assert not any(f != "[DONE]" and f["type"] == "error" for f in frames)
    assert frames.count("[DONE]") == 1


@pytest.mark.asyncio
async def test_ai_sdk_proxy_tolerates_a_missing_done_after_finish(monkeypatch):
    lines = [
        *_PARTIAL_UPSTREAM,
        'data: {"type":"text-end","id":"t1"}',
        'data: {"type":"finish-step"}',
        'data: {"type":"finish"}',
    ]
    frames = _frames(await _proxy_body(monkeypatch, lines))

    assert [frame["type"] for frame in frames if frame != "[DONE]"][-1] == "finish"
    assert not any(frame != "[DONE]" and frame["type"] == "error" for frame in frames)
    assert frames.count("[DONE]") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("ai_sdk", [True, False])
async def test_proxy_close_mid_stream_sends_nothing_and_closes_upstream(ai_sdk):
    from client_backend.api import messages as messages_api

    closed = asyncio.Event()

    async def upstream():
        try:
            yield {"type": "start", "messageId": "m1"}
            await asyncio.Event().wait()
        finally:
            closed.set()

    response = messages_api._build_sse_response(upstream(), ai_sdk=ai_sdk)
    body = response.body_iterator
    first = await anext(body)

    await body.aclose()  # must not raise "async generator ignored GeneratorExit"

    assert '"start"' in first
    assert closed.is_set()
