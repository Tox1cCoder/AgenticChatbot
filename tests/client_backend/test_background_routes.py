"""The sidecar's background routes, against an upstream that records each request.

A background client acts on status and error codes, so the proxy may not soften
one. It may not repeat a send either: a lost reply is the client's to resolve,
with the key it holds.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from client_backend.api import common as common_module
from client_backend.api import messages as messages_module
from client_backend.core.auth import require_local_session
from client_backend.services import server_api
from client_backend.services.server_api import ServerAPIClient

DEVICE_ID = "00000000-0000-4000-8000-0000000000d1"
JOB = "/messages/background/33333333-3333-4333-8333-333333333333"
SUBMIT = {
    "conversationId": "00000000-0000-4000-8000-000000000001",
    "content": "Review the uploaded report",
    "idempotencyKey": "send-intent-0001",
}
RESUME = {
    "conversationId": SUBMIT["conversationId"],
    "interruptId": "interrupt-1",
    "expectedVersion": 4,
    "idempotencyKey": "answer-intent-0001",
    "decisions": [{"type": "approve", "toolCallId": "call-1"}],
}
CONTINUE = {
    "conversationId": SUBMIT["conversationId"],
    "continuationId": "44444444-4444-4444-8444-444444444444",
    "expectedVersion": 4,
    "idempotencyKey": "continue-intent-0001",
}
COMMANDS = pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/messages/background", SUBMIT),
        (f"{JOB}/resume", RESUME),
        (f"{JOB}/continue", CONTINUE),
    ],
)


class _Bridge:
    """The local device runtime, away until something asks for it."""

    def __init__(self) -> None:
        self.connected = False

    def is_connected(self) -> bool:
        return self.connected

    async def start(self, **_kwargs: Any) -> bool:
        self.connected = True
        return True

    def get_registered_device_id(self) -> str | None:
        return DEVICE_ID if self.connected else None


class _SignedIn:
    def is_authenticated(self) -> bool:
        return True


class _Server:
    """The canonical server at the HTTP boundary."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.answer: Callable[[httpx.Request], httpx.Response] = lambda _request: _json(
            202, {"success": True, "data": {"phase": "queued"}}
        )

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.answer(request)


def _json(status: int, body: dict[str, Any]) -> httpx.Response:
    return httpx.Response(status, json=body)


@pytest.fixture
def server() -> _Server:
    return _Server()


@pytest.fixture
async def sidecar(server, monkeypatch):
    upstream = ServerAPIClient(base_url="https://canonical.example.test")
    upstream._client = httpx.AsyncClient(  # noqa: SLF001 - exercises the HTTP boundary
        base_url=upstream.base_url, transport=httpx.MockTransport(server)
    )
    bridge = _Bridge()
    monkeypatch.setattr(server_api, "_server_client", upstream)
    monkeypatch.setattr(common_module, "get_runtime_bridge", lambda: bridge)
    monkeypatch.setattr(messages_module, "get_runtime_bridge", lambda: bridge)
    monkeypatch.setattr(messages_module, "get_upstream_auth_service", _SignedIn)
    app = FastAPI()
    app.include_router(messages_module.router)
    app.dependency_overrides[require_local_session] = lambda: object()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://sidecar.test") as client:
        yield client
    await upstream.close()


@COMMANDS
async def test_a_command_arrives_as_it_was_sent(sidecar, server, path, body):
    response = await sidecar.post(path, json=body)

    assert response.status_code == 202
    assert response.json()["data"] == {"phase": "queued"}
    (request,) = server.requests
    assert (request.method, request.url.path) == ("POST", path)
    sent = json.loads(request.content)
    assert {key: sent[key] for key in body} == body


@COMMANDS
async def test_the_device_is_connected_before_a_command_that_may_need_it(
    sidecar, server, path, body
):
    """The job runs on after this request, so a device absent now is absent for it."""
    await sidecar.post(path, json={**body, "deviceId": "another-device"})

    sent = json.loads(server.requests[0].content)
    assert sent["device_id"] == DEVICE_ID
    assert "deviceId" not in sent


@COMMANDS
@pytest.mark.parametrize(
    ("status", "code"),
    [
        (404, "GENERATION_NOT_FOUND"),
        (409, "conversation_turn_conflict"),
        (409, "idempotency_key_conflict"),
        (410, "INTERRUPT_EXPIRED"),
        (422, "INTERRUPT_UNKNOWN_DECISION"),
        (503, "background_unavailable"),
    ],
)
async def test_a_refusal_keeps_its_status_and_code(sidecar, server, path, body, status, code):
    refusal = {"success": False, "code": code, "message": "No."}
    server.answer = lambda _request: _json(status, refusal)

    response = await sidecar.post(path, json=body)

    assert (response.status_code, response.json()) == (status, refusal)


@COMMANDS
@pytest.mark.parametrize("failure", [httpx.ReadTimeout, httpx.ConnectError])
async def test_a_lost_reply_is_reported_and_never_repeated(sidecar, server, path, body, failure):
    """No ``code``: the caller has to tell "refused" from "nobody knows"."""

    def lose(request: httpx.Request) -> httpx.Response:
        raise failure("gone", request=request)

    server.answer = lose

    response = await sidecar.post(path, json=body)

    assert response.status_code == 503
    assert "code" not in response.json()
    assert len(server.requests) == 1


@pytest.mark.parametrize("path", ["/messages/stream", "/messages"])
async def test_an_interactive_send_has_no_key_so_it_is_never_repeated(sidecar, server, path):
    def lose(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("gone", request=request)

    server.answer = lose

    await sidecar.post(path, json={"content": "hi", "conversationId": SUBMIT["conversationId"]})

    assert len(server.requests) == 1


async def test_reading_jobs_and_support_needs_no_device(sidecar, server):
    server.answer = lambda _request: _json(200, {"success": True, "data": {}})

    await sidecar.get("/messages/background", params={"conversation_id": "c1", "limit": 5})
    supported = await sidecar.get("/messages/background/capabilities")

    assert supported.status_code == 200
    listed, asked = server.requests
    assert (listed.url.path, dict(listed.url.params)) == (
        "/messages/background",
        {"conversation_id": "c1", "limit": "5"},
    )
    assert asked.url.path == "/messages/background/capabilities"


@pytest.mark.parametrize("action", ["resume", "continue"])
async def test_a_job_id_stays_one_path_segment(sidecar, server, action):
    response = await sidecar.post(f"/messages/background/%2E%2E/{action}", json=RESUME)

    assert response.status_code == 404
    assert server.requests == []
