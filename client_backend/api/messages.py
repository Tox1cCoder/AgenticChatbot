"""
Message and streaming proxy endpoints for the local client backend.
"""

import asyncio
import contextlib
import json
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, Response, StreamingResponse

from client_backend.api.common import add_device_context, raise_server_error
from client_backend.core.auth import require_local_session
from client_backend.core.config import client_settings
from client_backend.core.logging import get_logger
from client_backend.core.security import LocalSessionPayload
from client_backend.services.runtime_bridge import get_runtime_bridge
from client_backend.services.server_api import (
    ServerAPIError,
    ServerStreamEventTooLargeError,
    ServerStreamIncompleteError,
    ServerStreamMalformedError,
    get_server_client,
)
from client_backend.services.upstream_auth import get_upstream_auth_service

router = APIRouter(tags=["messages"])
ai_sdk_router = APIRouter(tags=["messages"])
logger = get_logger(__name__)

# Keepalive interval for SSE proxy responses. The server's own comments stop at
# the sidecar, which only reads them as a sign of life, and come too rarely to
# tell the frontend that its connection to the sidecar is alive.
_SSE_KEEPALIVE_INTERVAL_SECONDS = 2.0


_AI_SDK_GENERIC_ERROR_TEXT = "The request could not be completed."


def _upstream_stream_error_event(exc: Exception) -> dict[str, Any]:
    """Project an upstream failure for the internal SSE wire."""
    event: dict[str, Any] = {"type": "error", "error": str(exc)}
    if isinstance(exc, ServerAPIError):
        if exc.status_code is not None:
            event["status_code"] = exc.status_code
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        event["error"] = str(detail.get("message") or str(exc))
        code = detail.get("code")
        if code:
            event["error_code"] = str(code)
    return event


def _upstream_ai_sdk_error_events(exc: Exception) -> list[dict[str, Any]]:
    """Project an upstream failure as AI SDK frames without arbitrary detail.

    The SDK's ``error`` chunk is strict (``errorText`` only), so status and code
    travel first in a transient ``data-stream-error`` part. Only the server's
    structured ``message`` is shown; exception text (URLs, socket errors) never
    reaches the client.
    """
    error_text = _AI_SDK_GENERIC_ERROR_TEXT
    metadata: dict[str, Any] = {}
    if isinstance(exc, ServerAPIError):
        if exc.status_code is not None:
            metadata["statusCode"] = exc.status_code
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        if detail.get("message"):
            error_text = str(detail["message"])
        if detail.get("code"):
            metadata["errorCode"] = str(detail["code"])
    else:
        logger.warning("AI SDK upstream stream failed: %s", type(exc).__name__, exc_info=exc)
    events: list[dict[str, Any]] = []
    if metadata:
        events.append({"type": "data-stream-error", "data": metadata, "transient": True})
    events.append({"type": "error", "errorText": error_text})
    return events


_KEEPALIVE = object()


async def _drain_one_at_a_time(
    queue: asyncio.Queue[Any],
    producer: asyncio.Task[None],
    interval: float,
) -> AsyncGenerator[Any, None]:
    """Yield queued items in order, or ``_KEEPALIVE`` after ``interval`` of silence.

    Ends once the producer has finished and everything it queued is delivered.
    Completion is read from the task, never from a sentinel the producer would
    have to enqueue -- into a full queue, from ``finally``, while cancelled.
    """
    getter: asyncio.Future[Any] | None = None
    try:
        while True:
            if getter is None:
                if not queue.empty():
                    yield queue.get_nowait()
                    continue
                if producer.done():
                    return
                getter = asyncio.ensure_future(queue.get())
            waiting = {getter} if producer.done() else {getter, producer}
            await asyncio.wait(waiting, timeout=interval, return_when=asyncio.FIRST_COMPLETED)
            if getter.done():
                item = getter.result()
                getter = None
                yield item
            elif producer.done():
                if queue.empty():
                    return
            else:
                yield _KEEPALIVE
    finally:
        if getter is not None:
            getter.cancel()
            # Let it finish unwinding, so no task outlives the stream.
            with contextlib.suppress(asyncio.CancelledError):
                await getter


def _frame_exceeds_ceiling(frame: str) -> bool:
    limit = client_settings.stream_max_event_bytes
    return len(frame) * 4 > limit and len(frame.encode("utf-8")) > limit


class _AISDKFrameTracker:
    """What the forwarded AI SDK stream has opened and not yet closed.

    After an upstream failure the proxy closes exactly what is open, so the
    client sees one well-formed error ending instead of a dangling text block.
    """

    def __init__(self) -> None:
        self.open_text: list[str] = []
        self.open_reasoning: list[str] = []
        self.step_open = False
        self.finished = False

    def observe(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        block_id = event.get("id")
        if kind == "text-start":
            self.open_text.append(block_id)
        elif kind == "text-end" and block_id in self.open_text:
            self.open_text.remove(block_id)
        elif kind == "reasoning-start":
            self.open_reasoning.append(block_id)
        elif kind == "reasoning-end" and block_id in self.open_reasoning:
            self.open_reasoning.remove(block_id)
        elif kind == "start-step":
            self.step_open = True
        elif kind == "finish-step":
            self.step_open = False
        elif kind == "finish":
            self.finished = True

    def closing_events(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = [{"type": "text-end", "id": i} for i in self.open_text]
        events += [{"type": "reasoning-end", "id": i} for i in self.open_reasoning]
        if self.step_open:
            events.append({"type": "finish-step"})
        if not self.finished:
            events.append({"type": "finish", "finishReason": "error"})
        self.open_text, self.open_reasoning = [], []
        self.step_open, self.finished = False, True
        return events


def _sse_frame(event: dict[str, Any]) -> str:
    if "raw" in event and len(event) == 1:
        return f"data: {event['raw']}\n\n"
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _build_sse_response(
    event_source: AsyncGenerator[dict[str, Any], None],
    *,
    ai_sdk: bool = False,
) -> StreamingResponse:
    """Build an SSE StreamingResponse with keepalive heartbeats.

    The upstream is read in its own task so keepalive comments still go out
    while it is blocked on the server (e.g. during tool execution over the
    device-runtime WebSocket). The queue between them holds one event: a slow
    client makes the reader wait instead of buffering the answer.
    """

    async def event_generator():
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1)
        tracker = _AISDKFrameTracker()

        async def _upstream_reader():
            # aclosing: a cancelled reader still closes the upstream stream and
            # with it the server connection.
            async with contextlib.aclosing(event_source) as events:
                async for event in events:
                    await queue.put(event)

        def _failure_frames(exc: Exception) -> list[str]:
            if not ai_sdk:
                return [_sse_frame(_upstream_stream_error_event(exc))]
            if isinstance(exc, ServerStreamIncompleteError) and tracker.finished:
                # The answer's outcome already arrived; only the terminator was lost.
                logger.warning("AI SDK upstream finished without [DONE]; closing normally")
                return []
            events = [*_upstream_ai_sdk_error_events(exc), *tracker.closing_events()]
            return [_sse_frame(event) for event in events]

        reader_task = asyncio.create_task(_upstream_reader())
        proxied = 0
        try:
            failure: Exception | None = None
            drained = _drain_one_at_a_time(queue, reader_task, _SSE_KEEPALIVE_INTERVAL_SECONDS)
            async with contextlib.aclosing(drained) as items:
                async for event in items:
                    if event is _KEEPALIVE:
                        # SSE comment line keeps the connection alive without
                        # appearing as a data event to the client.
                        yield ": keepalive\n\n"
                        continue
                    if ai_sdk and "raw" in event and len(event) == 1:
                        # Not JSON: the SDK would reject it with no context.
                        failure = ServerStreamMalformedError()
                        break
                    frame = _sse_frame(event)
                    if _frame_exceeds_ceiling(frame):
                        failure = ServerStreamEventTooLargeError()
                        break
                    proxied += 1
                    if ai_sdk:
                        tracker.observe(event)
                    yield frame
            if failure is None and reader_task.done() and not reader_task.cancelled():
                # Raised by the upstream after the events it delivered.
                failure = reader_task.exception()
            if failure is not None:
                for frame in _failure_frames(failure):
                    yield frame
        except asyncio.CancelledError:
            # Consumer (desktop client) disconnected mid-stream: no more frames.
            logger.debug("SSE consumer disconnected after %d proxied events", proxied)
            raise
        finally:
            # No yield here: on a disconnect or aclose() the generator may not
            # yield again, and the upstream must be closed before we return.
            reader_task.cancel()
            # Its failure, if any, was already reported as frames above.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await reader_task
            logger.debug("SSE proxy forwarded %d events to consumer", proxied)

        # Exactly one trailing [DONE] for the AI SDK wire, on a drained stream
        # only: stream_sse never yields the upstream [DONE], so this is the one
        # the consumer sees even if the upstream sent junk after its own.
        if ai_sdk:
            yield "data: [DONE]\n\n"

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    if ai_sdk:
        headers["x-vercel-ai-ui-message-stream"] = "v1"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=headers,
    )


async def _ensure_runtime_bridge_for_message_flow() -> None:
    """
    Best-effort runtime reconnection for message/HITL flows.

    The UI can keep using a restored access token after the client backend
    restarts, so message routes must re-establish the device runtime before
    forwarding chat or resume requests when possible.
    """
    auth_service = get_upstream_auth_service()
    if not auth_service.is_authenticated():
        logger.debug("Skipping runtime bridge: upstream not authenticated")
        return

    bridge = get_runtime_bridge()
    if bridge.is_connected():
        return

    try:
        await bridge.start(
            wait_for_connection=True,
            timeout_seconds=min(
                client_settings.runtime_connect_timeout_seconds,
                client_settings.server_api_timeout_seconds,
            ),
        )
        if bridge.is_connected():
            logger.info(
                "Runtime bridge connected for message flow (device_id=%s)",
                bridge.get_registered_device_id(),
            )
        else:
            logger.warning(
                "Runtime bridge started but not connected after timeout; "
                "message will proceed without device context"
            )
    except Exception as exc:
        logger.warning("Failed to pre-connect runtime bridge for message flow: %s", exc)


async def _build_upstream_json_response(
    *,
    method: str,
    path: str,
    **kwargs: Any,
) -> Response:
    response = await get_server_client().request_response(method, path, **kwargs)
    content_type = response.headers.get("content-type", "").lower()
    if content_type.startswith("application/json"):
        return JSONResponse(status_code=response.status_code, content=response.json())

    return Response(
        content=response.content,
        status_code=response.status_code,
        media_type=response.headers.get("content-type"),
    )


@router.post("/messages")
async def create_message(
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
) -> Response:
    """Create a non-streaming message."""
    try:
        await _ensure_runtime_bridge_for_message_flow()
        normalized_payload = add_device_context(payload)
        return await _build_upstream_json_response(
            method="POST",
            path="/messages/",
            json=normalized_payload,
        )
    except Exception as exc:
        raise_server_error(exc)


@router.post("/messages/stream")
async def create_message_stream(
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
):
    """Proxy the server's internal message SSE stream."""
    await _ensure_runtime_bridge_for_message_flow()
    normalized_payload = add_device_context(payload)
    return _build_sse_response(get_server_client().stream_internal_message(normalized_payload))


@router.post("/messages/resume-interrupt")
async def resume_interrupt(
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
):
    """Resume an interrupted internal message stream."""
    await _ensure_runtime_bridge_for_message_flow()
    normalized_payload = add_device_context(payload)
    return _build_sse_response(get_server_client().resume_interrupt(normalized_payload))


@router.post("/messages/stop")
async def stop_generation(
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
) -> Response:
    """Proxy a stop-generation request, status code included.

    Returns the upstream ``Response`` rather than its parsed body: the server
    answers ``202`` for a stop it has accepted but not confirmed, and flattening
    that to ``200`` would tell the client the turn had ended when nothing has
    said so.
    """
    try:
        normalized_payload = add_device_context(payload)
        return await _build_upstream_json_response(
            method="POST",
            path="/messages/stop",
            json=normalized_payload,
        )
    except Exception as exc:
        raise_server_error(exc)


@router.post("/messages/continue")
async def continue_generation(
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
):
    """Proxy the server's continued-generation SSE stream.

    The runtime bridge is ensured first, exactly as for a new turn: a continued
    epoch runs the same specialist with the same client tools, so a continuation
    that skipped this would silently lose them mid-answer.
    """
    await _ensure_runtime_bridge_for_message_flow()
    normalized_payload = add_device_context(payload)
    return _build_sse_response(get_server_client().continue_generation(normalized_payload))


async def _forward_background_command(path: str, payload: dict[str, Any]) -> Response:
    """Forward a command that sets a background job going, once, ``202`` included.

    The runtime bridge is ensured first, as for an interactive turn: the job may
    need this device after the request that started it is gone.
    """
    try:
        await _ensure_runtime_bridge_for_message_flow()
        return await _build_upstream_json_response(
            method="POST", path=path, json=add_device_context(payload)
        )
    except Exception as exc:
        raise_server_error(exc)


@router.post("/messages/background")
async def submit_background_message(
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
) -> Response:
    """Proxy a background send."""
    return await _forward_background_command("/messages/background", payload)


@router.post("/messages/background/{generation_id}/resume")
async def resume_background_message(
    generation_id: str,
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
) -> Response:
    """Proxy the answer to an approval request, or word that this device is back."""
    return await _forward_background_command(
        f"/messages/background/{generation_id}/resume", payload
    )


@router.post("/messages/background/{generation_id}/continue")
async def continue_background_message(
    generation_id: str,
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
) -> Response:
    """Proxy a Continue for a background answer that ran out of budget."""
    return await _forward_background_command(
        f"/messages/background/{generation_id}/continue", payload
    )


@router.get("/messages/background/capabilities")
async def get_background_capabilities(
    _session: LocalSessionPayload = Depends(require_local_session),
) -> Response:
    """Proxy whether the server takes new background work."""
    try:
        return await _build_upstream_json_response(
            method="GET", path="/messages/background/capabilities"
        )
    except Exception as exc:
        raise_server_error(exc)


@router.get("/messages/background")
async def list_background_messages(
    conversation_id: str,
    limit: int | None = None,
    before: str | None = None,
    _session: LocalSessionPayload = Depends(require_local_session),
) -> Response:
    """Proxy the recent background jobs of one conversation."""
    params = {"conversation_id": conversation_id, "limit": limit, "before": before}
    try:
        return await _build_upstream_json_response(
            method="GET",
            path="/messages/background",
            params={key: value for key, value in params.items() if value is not None},
        )
    except Exception as exc:
        raise_server_error(exc)


# Declared before ``/messages/{message_id}``: FastAPI matches in order, so the
# parameterized route would otherwise capture "generations" as a message id and
# this endpoint would be unreachable.
@router.get("/messages/generations/{generation_id}")
async def get_generation(
    generation_id: str,
    conversation_id: str,
    _session: LocalSessionPayload = Depends(require_local_session),
) -> Response:
    """Proxy the authoritative lifecycle state of one generation.

    What a client polls after a ``202`` stop, and what it reads on reconnect to
    find out whether the turn it lost is running, finished, or continuable.
    """
    try:
        return await _build_upstream_json_response(
            method="GET",
            path=f"/messages/generations/{generation_id}",
            params={"conversation_id": conversation_id},
        )
    except Exception as exc:
        raise_server_error(exc)


@router.get("/messages/{message_id}")
async def get_message(
    message_id: str,
    _session: LocalSessionPayload = Depends(require_local_session),
) -> dict[str, Any]:
    """Fetch a specific message."""
    try:
        return await get_server_client().get_message(message_id)
    except Exception as exc:
        raise_server_error(exc)


@router.get("/messages")
async def list_messages(
    page: int = 1,
    limit: int = 50,
    include: list[str] = Query(default=[]),  # noqa: B008
    _session: LocalSessionPayload = Depends(require_local_session),
) -> dict[str, Any]:
    """List user messages."""
    try:
        return await get_server_client().get(
            "/messages/",
            params={"page": page, "limit": limit, "include": include},
        )
    except Exception as exc:
        raise_server_error(exc)


@ai_sdk_router.post("/api/chat/{conversation_id}")
async def ai_sdk_chat(
    conversation_id: str,
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
):
    """Proxy the AI SDK UI message stream."""
    await _ensure_runtime_bridge_for_message_flow()
    normalized_payload = add_device_context(payload)
    return _build_sse_response(
        get_server_client().stream_ai_sdk_chat(conversation_id, normalized_payload),
        ai_sdk=True,
    )


@ai_sdk_router.post("/ai/chat/{conversation_id}", include_in_schema=False)
async def ai_sdk_chat_alias(
    conversation_id: str,
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
):
    """Alias of the AI SDK UI message stream endpoint."""
    await _ensure_runtime_bridge_for_message_flow()
    normalized_payload = add_device_context(payload)
    return _build_sse_response(
        get_server_client().stream_ai_sdk_chat(conversation_id, normalized_payload),
        ai_sdk=True,
    )


@ai_sdk_router.post("/ai/resume-interrupt")
async def ai_sdk_resume_interrupt(
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
):
    """Resume an interrupted AI SDK stream."""
    await _ensure_runtime_bridge_for_message_flow()
    normalized_payload = add_device_context(payload)
    return _build_sse_response(
        get_server_client().resume_ai_sdk_interrupt(normalized_payload),
        ai_sdk=True,
    )


@ai_sdk_router.post("/ai/continue")
async def ai_sdk_continue_generation(
    payload: dict[str, Any],
    _session: LocalSessionPayload = Depends(require_local_session),
):
    """Continue a paused generation over the AI SDK UI message stream.

    Deliberately separate from ``resumeStream``: that recovers a dropped
    socket, while this spends another execution epoch because a user asked for
    one. The runtime bridge is ensured for the same reason a new turn does it —
    the continued epoch binds the same client tools.
    """
    await _ensure_runtime_bridge_for_message_flow()
    normalized_payload = add_device_context(payload)
    return _build_sse_response(
        get_server_client().continue_ai_sdk_generation(normalized_payload),
        ai_sdk=True,
    )
