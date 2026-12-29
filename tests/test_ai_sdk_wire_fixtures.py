"""Generate AI SDK wire fixtures from the real adapter and the real sidecar proxy.

Python assertions here pin the frame shapes the pinned ``ai`` package accepts.
When ``AI_SDK_FIXTURE_DIR`` is set, every complete stream is also written there
with a ``manifest.json`` so ``tests/ai_sdk_wire/wire.test.mjs`` can parse each
one with the real SDK parser -- the compatibility oracle, since the SDK
validates every frame against strict schemas before application code sees it.

Run both halves together (see docs/superpowers/plans/
2026-10-14-production-answer-streaming.md, Task 1).
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

from app.api.ai_sdk import _build_ui_message_stream_response
from app.core.exceptions import CustomHTTPException
from app.services.event_streaming.ai_sdk_v6 import AISDKV6StreamAdapter, AISDKV6StreamState
from app.services.event_streaming.events import make_event
from client_backend.api import messages as messages_api
from client_backend.services.server_api import ServerAPIClient, ServerAPIError

_FIXTURE_DIR_ENV = "AI_SDK_FIXTURE_DIR"
_MANIFEST = "manifest.json"
_V1_HEADER = "x-vercel-ai-ui-message-stream"


# -- fixture recording ------------------------------------------------------


def _fixture_dir() -> Path | None:
    raw = os.environ.get(_FIXTURE_DIR_ENV)
    if not raw:
        return None
    path = Path(raw)
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="module", autouse=True)
def _fresh_manifest():
    directory = _fixture_dir()
    if directory is not None:
        (directory / _MANIFEST).write_text("[]", encoding="utf-8")
    yield


def record_fixture(
    name: str,
    wire: str,
    *,
    expect: str = "accept",
    requires: list[str] | None = None,
    sdk_text: str | None = None,
) -> None:
    """Write one complete SSE stream and its expected SDK outcome.

    ``sdk_text`` is the text a vanilla ``readUIMessageStream`` consumer ends
    with -- the SDK appends text deltas and never applies the custom
    reconcile part, so for a web draft this is the draft, not the answer.
    """
    directory = _fixture_dir()
    if directory is None:
        return
    filename = f"{name}.sse"
    (directory / filename).write_text(wire, encoding="utf-8", newline="")
    manifest_path = directory / _MANIFEST
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [entry for entry in entries if entry["file"] != filename]
    entry: dict[str, Any] = {"file": filename, "expect": expect, "requires": requires or []}
    if sdk_text is not None:
        entry["sdkText"] = sdk_text
    entries.append(entry)
    manifest_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


# -- wire helpers -------------------------------------------------------------


def _state(**kwargs: Any) -> AISDKV6StreamState:
    return AISDKV6StreamState(message_id="m-1", text_id="t-1", reasoning_id="r-1", **kwargs)


async def direct_wire(
    source: Callable[[], AsyncIterator[Any]],
    *,
    state: AISDKV6StreamState | None = None,
    heartbeat_interval_seconds: float | None = None,
) -> str:
    adapter = AISDKV6StreamAdapter(
        source,
        state or _state(),
        heartbeat_interval_seconds=heartbeat_interval_seconds,
    )
    return "".join([chunk async for chunk in adapter.iter_sse()])


class _FakeUpstreamResponse:
    status_code = 200

    def __init__(self, wire: str) -> None:
        self._wire = wire

    async def aiter_bytes(self):
        # Odd-sized chunks: lines and UTF-8 sequences straddle chunk boundaries.
        data = self._wire.encode("utf-8")
        for start in range(0, len(data), 37):
            yield data[start : start + 37]

    async def aread(self):
        return b""


class _FakeUpstreamStream:
    def __init__(self, wire: str) -> None:
        self._response = _FakeUpstreamResponse(wire)

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *exc_info):
        return False


async def _server_client_for(wire: str, monkeypatch) -> ServerAPIClient:
    client = ServerAPIClient(base_url="http://upstream.test", timeout=5)
    client._tokens = type("Tokens", (), {"access_token": "fixture-token"})()
    http_client = await client._get_client()
    monkeypatch.setattr(http_client, "stream", lambda *a, **kw: _FakeUpstreamStream(wire))
    return client


async def _drain(response) -> str:
    chunks: list[str] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk)
    return "".join(chunks)


async def proxy_wire(upstream_wire: str, monkeypatch) -> str:
    """Pass a direct server stream through the sidecar's real AI SDK proxy."""
    client = await _server_client_for(upstream_wire, monkeypatch)
    response = messages_api._build_sse_response(client.stream_ai_sdk_chat("c-1", {}), ai_sdk=True)
    assert response.headers[_V1_HEADER] == "v1"
    return await _drain(response)


def data_frames(wire: str) -> list[Any]:
    frames: list[Any] = []
    for line in wire.split("\n"):
        if not line.startswith("data: "):
            continue
        raw = line[len("data: ") :]
        frames.append(raw if raw == "[DONE]" else json.loads(raw))
    return frames


def payloads(wire: str) -> list[dict[str, Any]]:
    return [frame for frame in data_frames(wire) if frame != "[DONE]"]


def types(wire: str) -> list[str]:
    return [frame["type"] for frame in payloads(wire)]


def assert_standard_frames_are_strict(wire: str) -> None:
    """The SDK's strict schemas reject unknown keys on these standard frames."""
    allowed = {
        "error": {"type", "errorText"},
        "tool-output-available": {
            "type",
            "toolCallId",
            "output",
            "providerExecuted",
            "dynamic",
            "preliminary",
        },
    }
    for frame in payloads(wire):
        assert frame["type"] != "heartbeat", "raw heartbeat frames are not SDK chunks"
        keys = allowed.get(frame["type"])
        if keys is not None:
            assert set(frame) <= keys, frame


# -- scenarios ----------------------------------------------------------------


async def _text_source():
    yield make_event("message_delta", sequence=1, data={"text": "Hello "})
    yield make_event("message_delta", sequence=2, data={"text": "world"})
    yield make_event("complete", sequence=3, data={"message": {"id": "m-1", "content": "x"}})


async def _tool_render_source():
    yield make_event(
        "tool_call_available",
        sequence=1,
        tool_call_id="c-1",
        tool_name="lookup",
        data={"args": {"q": "x"}},
    )
    yield make_event(
        "tool_execution_end",
        sequence=2,
        tool_call_id="c-1",
        tool_name="lookup",
        data={"output": {"text": "Result"}, "render": {"type": "text", "text": "Result"}},
    )
    yield make_event("complete", sequence=3, data={"message": {"id": "m-1"}})


async def _structured_error_event_source():
    yield make_event("message_delta", sequence=1, data={"text": "partial"})
    yield make_event(
        "error",
        sequence=2,
        data={
            "error": "This interrupt has already been resolved.",
            "status_code": 409,
            "error_code": "INTERRUPT_ALREADY_RESOLVED",
            "message": {"id": "e-1", "content": "Failed", "sender": 2},
        },
    )


async def _structured_exception_source():
    raise CustomHTTPException(409, "Already resolved", "INTERRUPT_ALREADY_RESOLVED")
    yield  # pragma: no cover


async def _unexpected_exception_source():
    raise RuntimeError("postgresql://app:hunter2@db/chat")
    yield  # pragma: no cover


# -- tests --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_text_stream_fixture_direct_and_proxied(monkeypatch):
    direct = await direct_wire(_text_source)
    proxied = await proxy_wire(direct, monkeypatch)
    record_fixture("text-direct", direct)
    record_fixture("text-proxied", proxied)

    assert_standard_frames_are_strict(direct)
    assert payloads(proxied) == payloads(direct)
    assert data_frames(direct).count("[DONE]") == 1
    assert data_frames(proxied).count("[DONE]") == 1


@pytest.mark.asyncio
async def test_unicode_line_separators_stay_inside_their_frame(monkeypatch):
    """Only CR and LF end an SSE line; ``str.splitlines`` splits at these too."""
    text = "one\u2028two\u2029three\u0085four\x0bfive\x0csix"

    async def source():
        yield make_event("message_delta", sequence=1, data={"text": text})
        yield make_event("complete", sequence=2, data={"message": {"id": "m-1", "content": text}})

    direct = await direct_wire(source)
    proxied = await proxy_wire(direct, monkeypatch)
    record_fixture("line-separators-direct", direct)
    record_fixture("line-separators-proxied", proxied)

    for wire in (direct, proxied):
        deltas = [frame["delta"] for frame in payloads(wire) if frame["type"] == "text-delta"]
        assert "".join(deltas) == text


@pytest.mark.asyncio
async def test_direct_response_declares_the_v1_ui_message_stream_header():
    response = _build_ui_message_stream_response(_text_source, _state())
    body = await _drain(response)

    assert response.headers[_V1_HEADER] == "v1"
    assert data_frames(body)[-1] == "[DONE]"


@pytest.mark.asyncio
async def test_quiet_tool_wait_sends_keepalive_comments_not_heartbeat_frames(monkeypatch):
    release = asyncio.Event()

    async def quiet_source():
        yield make_event(
            "tool_call_available",
            sequence=1,
            tool_call_id="c-1",
            tool_name="slow_tool",
            data={"args": {}},
        )
        await release.wait()
        yield make_event(
            "tool_execution_end",
            sequence=2,
            tool_call_id="c-1",
            tool_name="slow_tool",
            data={"output": "done"},
        )
        yield make_event("complete", sequence=3, data={"message": {"id": "m-1"}})

    adapter = AISDKV6StreamAdapter(quiet_source, _state(), heartbeat_interval_seconds=0.01)
    chunks: list[str] = []
    async for chunk in adapter.iter_sse():
        chunks.append(chunk)
        if chunk.startswith(":") or '"heartbeat"' in chunk:
            release.set()
    direct = "".join(chunks)
    proxied = await proxy_wire(direct, monkeypatch)
    record_fixture("quiet-tool-direct", direct, requires=["tool-output-available"])
    record_fixture("quiet-tool-proxied", proxied, requires=["tool-output-available"])

    assert ": keepalive\n\n" in direct
    assert_standard_frames_are_strict(direct)
    assert payloads(proxied) == payloads(direct)


@pytest.mark.asyncio
async def test_tool_render_moves_to_a_custom_data_part(monkeypatch):
    direct = await direct_wire(_tool_render_source)
    proxied = await proxy_wire(direct, monkeypatch)
    record_fixture("tool-render-direct", direct, requires=["data-tool-render"])
    record_fixture("tool-render-proxied", proxied, requires=["data-tool-render"])
    frames = payloads(direct)

    assert_standard_frames_are_strict(direct)
    render_parts = [frame for frame in frames if frame["type"] == "data-tool-render"]
    assert render_parts == [
        {
            "type": "data-tool-render",
            "data": {"toolCallId": "c-1", "render": {"type": "text", "text": "Result"}},
            "transient": True,
        }
    ]
    output = next(frame for frame in frames if frame["type"] == "tool-output-available")
    assert output == {
        "type": "tool-output-available",
        "toolCallId": "c-1",
        "output": {"text": "Result"},
    }
    order = types(direct)
    assert order.index("data-tool-render") < order.index("tool-output-available")

    assert payloads(proxied) == frames


@pytest.mark.asyncio
async def test_structured_error_event_moves_metadata_before_the_error(monkeypatch):
    direct = await direct_wire(_structured_error_event_source)
    proxied = await proxy_wire(direct, monkeypatch)
    requires = ["data-stream-error", "data-error-message"]
    record_fixture("structured-error-direct", direct, requires=requires)
    record_fixture("structured-error-proxied", proxied, requires=requires)
    frames = payloads(direct)
    order = types(direct)

    assert_standard_frames_are_strict(direct)
    assert {"type": "error", "errorText": "This interrupt has already been resolved."} in frames
    metadata = next(frame for frame in frames if frame["type"] == "data-stream-error")
    assert metadata == {
        "type": "data-stream-error",
        "data": {"statusCode": 409, "errorCode": "INTERRUPT_ALREADY_RESOLVED"},
        "transient": True,
    }
    assert order.index("data-stream-error") < order.index("error")
    assert order.index("data-error-message") < order.index("error")

    assert payloads(proxied) == frames


@pytest.mark.asyncio
async def test_structured_exception_keeps_status_and_code_in_custom_metadata():
    direct = await direct_wire(_structured_exception_source)
    record_fixture("structured-exception-direct", direct, requires=["data-stream-error"])
    frames = payloads(direct)

    assert_standard_frames_are_strict(direct)
    assert {"type": "error", "errorText": "Already resolved"} in frames
    assert {
        "type": "data-stream-error",
        "data": {"statusCode": 409, "errorCode": "INTERRUPT_ALREADY_RESOLVED"},
        "transient": True,
    } in frames
    assert types(direct).index("data-stream-error") < types(direct).index("error")


@pytest.mark.asyncio
async def test_unexpected_exception_sends_only_sanitized_error_text():
    direct = await direct_wire(_unexpected_exception_source)
    record_fixture("unexpected-exception-direct", direct)

    assert_standard_frames_are_strict(direct)
    assert "hunter2" not in direct
    assert {"type": "error", "errorText": "Response generation failed (RuntimeError)."} in (
        payloads(direct)
    )


@pytest.mark.asyncio
async def test_proxy_structured_upstream_failure_uses_custom_metadata():
    async def failing_upstream():
        raise ServerAPIError(
            "Server error: 409",
            status_code=409,
            detail={"code": "INTERRUPT_CONFLICT", "message": "Interrupt was claimed."},
        )
        yield  # pragma: no cover

    body = await _drain(messages_api._build_sse_response(failing_upstream(), ai_sdk=True))
    record_fixture("proxy-structured-failure", body, requires=["data-stream-error"])

    assert_standard_frames_are_strict(body)
    assert payloads(body) == [
        {
            "type": "data-stream-error",
            "data": {"statusCode": 409, "errorCode": "INTERRUPT_CONFLICT"},
            "transient": True,
        },
        {"type": "error", "errorText": "Interrupt was claimed."},
        {"type": "finish", "finishReason": "error"},
    ]
    assert data_frames(body).count("[DONE]") == 1


@pytest.mark.asyncio
async def test_proxy_unexpected_upstream_failure_is_sanitized():
    secret = "https://upstream.internal:8443/api?token=hunter2"

    async def failing_upstream():
        raise RuntimeError(f"connection reset by {secret}")
        yield  # pragma: no cover

    body = await _drain(messages_api._build_sse_response(failing_upstream(), ai_sdk=True))
    record_fixture("proxy-unexpected-failure", body)

    assert_standard_frames_are_strict(body)
    assert "hunter2" not in body
    assert payloads(body) == [
        {"type": "error", "errorText": "The request could not be completed."},
        {"type": "finish", "finishReason": "error"},
    ]


async def _web_repair_source():
    yield make_event("answer_preview", sequence=1, data={"operation": "replace", "text": "Draft"})
    yield make_event("answer_preview", sequence=2, data={"operation": "append", "text": " one"})
    yield make_event(
        "answer_preview", sequence=3, data={"operation": "replace", "text": "Repaired answer"}
    )
    yield make_event("message_delta", sequence=4, data={"text": "Final cited answer"})
    yield make_event(
        "complete",
        sequence=5,
        data={"message": {"id": "m-1", "content": "Final cited answer"}},
    )


@pytest.mark.asyncio
async def test_web_repair_fixture_keeps_the_draft_for_a_vanilla_sdk_consumer(monkeypatch):
    """Replacement is application behavior: the SDK alone keeps the draft."""
    direct = await direct_wire(_web_repair_source, state=_state(stream_web_answer_v1=True))
    proxied = await proxy_wire(direct, monkeypatch)
    requires = ["data-answer-preview", "data-answer-reconcile"]
    record_fixture("web-repair-direct", direct, requires=requires, sdk_text="Draft one")
    record_fixture("web-repair-proxied", proxied, requires=requires, sdk_text="Draft one")

    assert_standard_frames_are_strict(direct)
    assert payloads(proxied) == payloads(direct)
    reconcile = [p for p in payloads(direct) if p["type"] == "data-answer-reconcile"]
    assert [p["data"]["content"] for p in reconcile] == ["Final cited answer"]


_VISUAL_FALLBACK = "**Reset**\n\n1. Unplug it\n2. Wait"


async def _withheld_visual_source():
    yield make_event("message_delta", sequence=1, data={"text": "Do this.\n\n<!--rich:vis"})
    yield make_event("message_delta", sequence=2, data={"text": "ual:v1-->\n\nDone."})
    message = {
        "id": "m-1",
        "content": "Do this.\n\n<!--rich:visual:v1-->\n\nDone.",
        "metadata": {
            "rich_items_version": 1,
            "rich_items": [
                {
                    "id": "visual:v1",
                    "type": "answer_visual",
                    "display_policy": "inline_only",
                    "payload": {"fallback_markdown": _VISUAL_FALLBACK},
                }
            ],
        },
    }
    yield make_event("complete", sequence=3, data={"message": message})


@pytest.mark.asyncio
async def test_withheld_visual_marker_fixture_reconciles_to_the_fallback(monkeypatch):
    """A client without answer visuals never parses a visual marker as text."""
    direct = await direct_wire(
        _withheld_visual_source, state=_state(inline_rich_response_v1=True)
    )
    proxied = await proxy_wire(direct, monkeypatch)
    requires = ["data-answer-reconcile"]
    sdk_text = "Do this.\n\n\n\nDone."
    record_fixture("visual-withheld-direct", direct, requires=requires, sdk_text=sdk_text)
    record_fixture("visual-withheld-proxied", proxied, requires=requires, sdk_text=sdk_text)

    assert_standard_frames_are_strict(direct)
    assert payloads(proxied) == payloads(direct)
    assert "<!--rich:" not in "".join(
        p["delta"] for p in payloads(direct) if p["type"] == "text-delta"
    )
    [reconcile] = [p for p in payloads(direct) if p["type"] == "data-answer-reconcile"]
    assert reconcile["data"]["content"] == f"Do this.\n\n{_VISUAL_FALLBACK}\n\nDone."


@pytest.mark.asyncio
async def test_web_failure_fixture_discards_the_draft_before_the_error():
    async def source():
        yield make_event("answer_preview", sequence=1, data={"operation": "replace", "text": "D"})
        raise RuntimeError("provider failure")

    direct = await direct_wire(source, state=_state(stream_web_answer_v1=True))
    record_fixture("web-failure-direct", direct, requires=["data-answer-reconcile"])

    order = types(direct)
    assert order.index("data-answer-reconcile") < order.index("error")


@pytest.mark.asyncio
async def test_partial_eof_fixture_is_an_explicit_incomplete_error(monkeypatch):
    async def source():
        yield make_event("message_delta", sequence=1, data={"text": "partial"})

    direct = await direct_wire(source)
    # Drop the server's [DONE]: the upstream connection ended early.
    truncated = direct.replace("data: [DONE]\n\n", "").split('data: {"type":"data-stream')[0]
    proxied = await proxy_wire(truncated, monkeypatch)
    record_fixture("partial-eof-direct", direct, requires=["data-stream-error", "error"])
    record_fixture("partial-eof-proxied", proxied, requires=["data-stream-error", "error"])

    for wire in (direct, proxied):
        frames = payloads(wire)
        assert {"type": "finish", "finishReason": "error"} in frames
        incomplete = [f for f in frames if f["type"] == "data-stream-error"]
        assert [f["data"]["errorCode"] for f in incomplete] == ["stream_incomplete"]
        assert data_frames(wire).count("[DONE]") == 1


_TRICKY_CHUNKS = ["ha", "ha", "!", " héllo ", "🙂", "🙂", "\n```py\n", "    ", "    ", "x = 1\n```"]


@pytest.mark.asyncio
async def test_ordinary_text_survives_projector_adapter_proxy_and_sdk(monkeypatch):
    """Repeated tokens, Unicode and code indentation arrive exactly, in order."""
    from app.services.event_streaming.graph_public_projection import (
        GraphPublicStreamProjector,
        StreamProjectionContext,
    )

    expected = "".join(_TRICKY_CHUNKS)
    projector = GraphPublicStreamProjector()
    ctx = StreamProjectionContext()
    public = [
        public_event
        for index, text in enumerate(_TRICKY_CHUNKS)
        for public_event in projector.map_event(
            make_event("message_delta", sequence=index, run_id="run-1", data={"text": text}), ctx
        )
    ]

    async def source():
        for event in public:
            yield event
        final = {"id": "m-1", "content": expected}
        yield make_event("complete", sequence=99, data={"message": final})

    direct = await direct_wire(source)
    proxied = await proxy_wire(direct, monkeypatch)
    record_fixture("exact-text-direct", direct, sdk_text=expected)
    record_fixture("exact-text-proxied", proxied, sdk_text=expected)

    for wire in (direct, proxied):
        streamed = "".join(p["delta"] for p in payloads(wire) if p["type"] == "text-delta")
        assert streamed == expected


@pytest.mark.asyncio
async def test_first_text_reaches_the_client_before_the_source_completes():
    """Progressive delivery, proven with a barrier instead of timing."""
    release = asyncio.Event()

    async def source():
        yield make_event("message_delta", sequence=1, data={"text": "first"})
        await release.wait()
        yield make_event("message_delta", sequence=2, data={"text": " second"})
        yield make_event("complete", sequence=3, data={"message": {"id": "m-1"}})

    adapter = AISDKV6StreamAdapter(source, _state(), heartbeat_interval_seconds=30)
    received_before_release: list[str] = []
    async for frame in adapter.iter_sse():
        if not release.is_set():
            received_before_release.append(frame)
            if '"text-delta"' in frame:
                release.set()

    assert any('"delta":"first"' in frame for frame in received_before_release)
    assert not any('"delta":" second"' in frame for frame in received_before_release)


@pytest.mark.asyncio
async def test_provisional_reply_is_reconciled_with_the_saved_answer(monkeypatch):
    async def source():
        yield make_event(
            "message_delta", sequence=1, data={"text": "An interrupted", "provisional": True}
        )
        yield make_event(
            "complete", sequence=2, data={"message": {"id": "m-1", "content": "The final answer."}}
        )

    direct = await direct_wire(source)
    proxied = await proxy_wire(direct, monkeypatch)
    record_fixture("reply-reconciled-direct", direct, requires=["data-answer-reconcile"])
    record_fixture("reply-reconciled-proxied", proxied, requires=["data-answer-reconcile"])

    for wire in (direct, proxied):
        frames = payloads(wire)
        reconciliations = [f["data"] for f in frames if f["type"] == "data-answer-reconcile"]
        assert reconciliations == [{"messageId": "m-1", "content": "The final answer."}]
        assert data_frames(wire).count("[DONE]") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("draft_enabled", [False, True])
async def test_web_progress_precedes_search_and_is_replaced_on_the_wire(monkeypatch, draft_enabled):
    from app.services.event_streaming.graph_public_projection import (
        GraphPublicStreamProjector,
        StreamProjectionContext,
    )

    question = "Tìm kiếm giá vàng"
    progress = "Tôi sẽ tìm giá vàng và so sánh thông tin từ các nguồn."
    answer = "Đây là thông tin đã đối chiếu từ các nguồn."

    async def source():
        projector = GraphPublicStreamProjector()
        context = StreamProjectionContext(user_text=question)
        tool = make_event(
            "tool_call_available", sequence=1, tool_call_id="w1", tool_name="web_search",
            data={"args": {"query": question, "progress_message": progress}},
        )
        for event in projector.map_event(tool, context):
            yield event
        yield make_event(
            "tool_execution_end", sequence=2, tool_call_id="w1", tool_name="web_search",
            data={"output": {"results": []}},
        )
        yield make_event(
            "complete", sequence=3, data={"message": {"id": "m-1", "content": answer}}
        )

    direct = await direct_wire(source, state=_state(stream_web_answer_v1=draft_enabled))
    proxied = await proxy_wire(direct, monkeypatch)
    for origin, wire in (("direct", direct), ("proxied", proxied)):
        frames = payloads(wire)
        previews = [frame for frame in frames if frame["type"] == "data-answer-preview"]
        assert [frame["data"] for frame in previews] == [
            {"operation": "replace", "text": progress}, {"operation": "clear"},
        ]
        assert all(frame["transient"] for frame in previews)
        tool = next(frame for frame in frames if frame["type"] == "tool-input-available")
        final = next(frame for frame in frames if frame["type"] == "text-delta")
        assert tool["input"] == {"query": question}
        assert final["delta"] == answer
        assert frames.index(previews[0]) < frames.index(tool) < frames.index(previews[1])
        assert frames.index(previews[1]) < frames.index(final)
        record_fixture(
            f"research-progress-{origin}-draft-{draft_enabled}", wire,
            requires=["data-answer-preview", "tool-input-available"], sdk_text=answer,
        )


@pytest.mark.asyncio
async def test_malformed_upstream_frame_fixture_is_an_explicit_error(monkeypatch):
    upstream = (
        'data: {"type":"start","messageId":"m-1"}\n\n'
        'data: {"type":"text-start","id":"t-1"}\n\n'
        "data: {not json\n\n"
        "data: [DONE]\n\n"
    )
    proxied = await proxy_wire(upstream, monkeypatch)
    record_fixture("malformed-upstream-proxied", proxied, requires=["data-stream-error", "error"])

    assert "{not json" not in proxied
    codes = [p["data"]["errorCode"] for p in payloads(proxied) if p["type"] == "data-stream-error"]
    assert codes == ["stream_malformed"]


def test_legacy_invalid_frames_are_recorded_as_rejected_fixtures():
    """The SDK must keep rejecting the frames this backend used to send."""
    legacy = {
        "legacy-heartbeat": 'data: {"type":"heartbeat"}\n\ndata: [DONE]\n\n',
        "legacy-tool-render": (
            'data: {"type":"tool-output-available","toolCallId":"c-1",'
            '"output":"Result","render":{"type":"text","text":"Result"}}\n\n'
            "data: [DONE]\n\n"
        ),
        "legacy-structured-error": (
            'data: {"type":"error","errorText":"Conflict","statusCode":409,'
            '"errorCode":"conflict"}\n\ndata: [DONE]\n\n'
        ),
    }
    for name, wire in legacy.items():
        record_fixture(name, wire, expect="reject")
    assert all(wire.endswith("data: [DONE]\n\n") for wire in legacy.values())


# -- first response: Reply only, Automatic, and interrupted streams -------------


def _gated_model(first: str, rest: str, gate: dict[str, Any]):
    """A provider that streams ``first``, then holds its call open until released."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class GatedModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "gated"

        def bind_tools(self, tools, **kwargs):
            gate["bound_tools"] = list(tools)
            return self

        def _generate(self, messages, **kwargs):  # pragma: no cover - streamed only
            raise AssertionError("the answering call must stream")

        async def _astream(self, messages, **kwargs):
            gate["calls"] = gate.get("calls", 0) + 1
            gate["open"] = True
            yield ChatGenerationChunk(message=AIMessageChunk(content=first, id="answer"))
            await gate["release"].wait()
            yield ChatGenerationChunk(message=AIMessageChunk(content=rest, id="answer"))
            gate["open"] = False

    return GatedModel()


def _reply_only_source(gate: dict[str, Any], saved: dict[str, Any]):
    """The Reply only path from the real specialist build to the public projector.

    The Chat specialist runs with ``disable_tools`` -- what a Reply only turn
    sets -- inside a real graph, streamed on the v3 path and projected by the
    real projector, so the text that reaches the adapter is only text the
    runtime stamped as an answer.
    """
    from langchain_core.messages import HumanMessage
    from langgraph.graph import END, START, MessagesState, StateGraph

    from app.services.event_streaming.graph_public_projection import (
        GraphPublicStreamProjector,
        StreamProjectionContext,
    )
    from app.services.event_streaming.langchain_v3 import iter_v3_events_from_graph
    from tests.test_specialist_subgraph_execution import _factory, _request

    factory = _factory(_gated_model("Reply only ", "answers at once.", gate))

    async def chat_agent(state):
        await factory.invoke(_request(extras={"disable_tools": True}))
        return {"messages": []}

    builder = StateGraph(MessagesState)
    builder.add_node("chat_agent", chat_agent)
    builder.add_edge(START, "chat_agent")
    builder.add_edge("chat_agent", END)
    graph = builder.compile()

    async def source():
        projector = GraphPublicStreamProjector()
        ctx = StreamProjectionContext()
        yield make_event("run_start", sequence=0, data={"generation_id": "g-1", "version": 1})
        async for event in iter_v3_events_from_graph(
            graph, {"messages": [HumanMessage(content="go")]}, config=None
        ):
            for public in projector.map_event(event, ctx):
                yield public
        yield make_event("complete", sequence=99, data={"message": saved})

    return source


@pytest.mark.asyncio
# The app silences this at import, but pytest resets filters per test.
@pytest.mark.filterwarnings("ignore:.*v3 streaming protocol on Pregel is experimental")
async def test_reply_only_text_reaches_the_client_while_the_model_call_is_open(
    monkeypatch,
):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    gate: dict[str, Any] = {"release": asyncio.Event()}
    saved = {"id": "m-1", "content": "Reply only answers at once."}
    # A keepalive means the stream went quiet with the call still open: no text
    # arrived. Releasing then turns a regression into a failure, not a hang.
    adapter = AISDKV6StreamAdapter(
        _reply_only_source(gate, saved), _state(), heartbeat_interval_seconds=2
    )

    frames: list[str] = []
    open_at_first_text = None
    async for frame in adapter.iter_sse():
        frames.append(frame)
        if '"text-delta"' in frame and open_at_first_text is None:
            open_at_first_text = gate.get("open")
            gate["release"].set()
        elif frame.startswith(":"):
            gate["release"].set()
    direct = "".join(frames)
    proxied = await proxy_wire(direct, monkeypatch)
    record_fixture("reply-only-direct", direct, sdk_text=saved["content"])
    record_fixture("reply-only-proxied", proxied, sdk_text=saved["content"])

    assert open_at_first_text is True, "the first text must arrive before the call ends"
    assert gate["calls"] == 1
    assert gate.get("bound_tools", []) == []
    for wire in (direct, proxied):
        assert_standard_frames_are_strict(wire)
        frames_ = payloads(wire)
        assert "".join(p["delta"] for p in frames_ if p["type"] == "text-delta") == (
            saved["content"]
        )
        assert [p for p in frames_ if p["type"] == "data-answer-reconcile"] == []
        assert types(wire).count("finish") == 1
    assert payloads(proxied) == payloads(direct)


def _visible_text(wire: str) -> str:
    """What an AI SDK client that applies data-answer-reconcile shows."""
    frames = payloads(wire)
    reconciled = [p["data"]["content"] for p in frames if p["type"] == "data-answer-reconcile"]
    if reconciled:
        return reconciled[-1]
    return "".join(p["delta"] for p in frames if p["type"] == "text-delta")


@pytest.mark.asyncio
async def test_automatic_shows_activity_before_a_delayed_tool_result(monkeypatch):
    release = asyncio.Event()
    saved = {"id": "m-1", "content": "Paris is the capital of France."}

    async def source():
        yield make_event("run_start", sequence=1, data={"generation_id": "g-1", "version": 1})
        yield make_event(
            "tool_call_available",
            sequence=2,
            tool_call_id="c-1",
            tool_name="web_search",
            data={"args": {"query": "capital of France"}},
        )
        await release.wait()
        yield make_event(
            "tool_execution_end",
            sequence=3,
            tool_call_id="c-1",
            tool_name="web_search",
            data={"output": {"results": 1}},
        )
        # A tool-capable round's text is withheld; the validated answer is
        # published whole at the terminal, then saved.
        yield make_event("message_delta", sequence=4, data={"text": saved["content"]})
        yield make_event("complete", sequence=5, data={"message": saved})

    adapter = AISDKV6StreamAdapter(source, _state(), heartbeat_interval_seconds=30)
    before_release: list[str] = []
    frames: list[str] = []
    async for frame in adapter.iter_sse():
        frames.append(frame)
        if not release.is_set():
            before_release.append(frame)
            if '"tool-input-available"' in frame:
                release.set()
    direct = "".join(frames)
    proxied = await proxy_wire(direct, monkeypatch)
    requires = ["data-generation", "tool-input-available", "tool-output-available"]
    record_fixture("automatic-tool-direct", direct, requires=requires, sdk_text=saved["content"])
    record_fixture("automatic-tool-proxied", proxied, requires=requires, sdk_text=saved["content"])

    early = types("".join(before_release))
    assert "data-generation" in early and "tool-input-start" in early
    assert "tool-output-available" not in early and "text-delta" not in early
    for wire in (direct, proxied):
        assert_standard_frames_are_strict(wire)
        assert _visible_text(wire) == saved["content"]
    assert payloads(proxied) == payloads(direct)


async def _retry_source():
    yield make_event("message_delta", sequence=1, data={"text": "The first attempt was cut "})
    # The projector withholds the retry's text; the saved answer is the retry's.
    yield make_event(
        "complete", sequence=2, data={"message": {"id": "m-1", "content": "The retried answer."}}
    )


async def _stop_source():
    yield make_event("message_delta", sequence=1, data={"text": "Stopped mid"})
    yield make_event(
        "generation_status",
        sequence=2,
        data={"generation_id": "g-1", "status": "stopped", "version": 3},
    )


async def _approval_source():
    yield make_event("message_delta", sequence=1, data={"text": "Let me check that."})
    yield make_event(
        "interrupt",
        sequence=2,
        data={
            "thread_id": "thread-1",
            "interrupt": {"interrupt_id": "i-1"},
            "message": {"id": "m-1", "content": "Let me check that."},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "source", "visible", "finish_reason"),
    [
        ("provider-retry", _retry_source, "The retried answer.", None),
        ("stop", _stop_source, "", None),
        ("approval-pause", _approval_source, "Let me check that.", None),
    ],
)
async def test_an_interrupted_answer_ends_once_under_one_message_id(
    monkeypatch, name, source, visible, finish_reason
):
    direct = await direct_wire(source)
    proxied = await proxy_wire(direct, monkeypatch)
    sdk_text = "".join(p["delta"] for p in payloads(direct) if p["type"] == "text-delta")
    record_fixture(f"{name}-direct", direct, sdk_text=sdk_text)
    record_fixture(f"{name}-proxied", proxied, sdk_text=sdk_text)

    for wire in (direct, proxied):
        assert_standard_frames_are_strict(wire)
        frames = payloads(wire)
        order = types(wire)
        assert order.count("start") == 1
        assert order.count("finish") == 1
        assert data_frames(wire).count("[DONE]") == 1
        [finish] = [p for p in frames if p["type"] == "finish"]
        assert finish.get("finishReason") == finish_reason
        message_ids = {p["messageId"] for p in frames if p["type"] == "start"}
        message_ids |= {
            p["data"]["messageId"] for p in frames if p["type"] == "data-answer-reconcile"
        }
        interrupt = [p for p in frames if p["type"] == "data-interrupt"]
        message_ids |= {p["data"]["message"]["id"] for p in interrupt}
        assert message_ids == {"m-1"}
        assert _visible_text(wire) == visible
    assert payloads(proxied) == payloads(direct)


def _auto_continue_source(saved: dict[str, Any]):
    """An auto-continued turn as the real projector publishes it.

    The second epoch's answer is a new attempt; before the fix it was taken for
    a retry of the first epoch's and withheld, so the first epoch's partial was
    all the client showed until the turn ended.
    """
    from app.services.event_streaming.events import ANSWER_ATTEMPT_KEY, ANSWER_VISIBILITY_KEY
    from app.services.event_streaming.graph_public_projection import (
        GraphPublicStreamProjector,
        StreamProjectionContext,
    )

    def epoch(number: int):
        return make_event(
            "state_snapshot",
            sequence=0,
            data={"kind": "values", "values": {"execution_epoch": number}, "new_messages": []},
        )

    def answer(text: str, attempt: str):
        return make_event(
            "message_delta",
            sequence=0,
            run_id=attempt,
            data={"text": text},
            metadata={ANSWER_VISIBILITY_KEY: "answer", ANSWER_ATTEMPT_KEY: attempt},
        )

    upstream = [
        epoch(0),
        answer("Partial so far. ", "epoch-0"),
        epoch(1),
        answer("The continued answer.", "epoch-1"),
    ]

    async def source():
        projector = GraphPublicStreamProjector()
        ctx = StreamProjectionContext()
        yield make_event("run_start", sequence=0, data={"generation_id": "g-1", "version": 1})
        for event in upstream:
            for public in projector.map_event(event, ctx):
                yield public
        yield make_event("complete", sequence=99, data={"message": saved})

    return source


@pytest.mark.asyncio
async def test_an_auto_continued_epoch_streams_and_is_reconciled(monkeypatch):
    saved = {"id": "m-1", "content": "The continued answer."}
    shown = "Partial so far. The continued answer."

    direct = await direct_wire(_auto_continue_source(saved))
    proxied = await proxy_wire(direct, monkeypatch)
    record_fixture("auto-continue-rollover-direct", direct, sdk_text=shown)
    record_fixture("auto-continue-rollover-proxied", proxied, sdk_text=shown)

    for wire in (direct, proxied):
        assert_standard_frames_are_strict(wire)
        frames = payloads(wire)
        assert "".join(p["delta"] for p in frames if p["type"] == "text-delta") == shown
        assert _visible_text(wire) == saved["content"]
        assert types(wire).count("finish") == 1
    assert payloads(proxied) == payloads(direct)
