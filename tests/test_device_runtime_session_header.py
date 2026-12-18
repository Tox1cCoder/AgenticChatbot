"""The device runtime socket reads its session id from a header, not the logged URL."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.api import device_runtime
from app.core.config import settings
from app.schemas.runtime_protocol import RUNTIME_SESSION_HEADER
from client_backend.main import should_reload
from client_backend.services.server_api import ServerAPIClient


@pytest.fixture
def connect(monkeypatch):
    """Open the endpoint and report which session id ``start_session`` received."""
    started: list[str] = []
    fake_db = object()

    class _StubClientDeviceService:
        def __init__(self, db):
            self.repository = SimpleNamespace(
                get_by_id=lambda _id: SimpleNamespace(id=_id, user_id=uuid4())
            )

        async def start_session(self, device_id, session_id):
            started.append(session_id)
            if session_id == "stale":
                raise ValueError("Invalid or expired runtime session ID")
            return SimpleNamespace(device_id=device_id, session_id=session_id, user_id=uuid4())

    class _NoInterrupts:
        def __init__(self, _factory):
            pass

        def expire_stale_client_tool_interrupts(self, **_kwargs):
            return 0

    async def _ack_and_close(self):
        await self.websocket.send_json({"type": "ack"})
        await self.websocket.close()

    monkeypatch.setattr(device_runtime, "ClientDeviceService", _StubClientDeviceService)
    monkeypatch.setattr("app.repositories.hitl_interrupt.HITLInterruptRepository", _NoInterrupts)
    monkeypatch.setattr(device_runtime.DeviceRuntimeGateway, "handle_connection", _ack_and_close)
    monkeypatch.setattr(settings, "enable_client_runtime_bridge", True)

    app = FastAPI()
    app.include_router(device_runtime.router)
    app.dependency_overrides[device_runtime.get_db] = lambda: fake_db

    def _connect(*, query: str = "", headers: dict[str, str] | None = None):
        path = f"/device-runtime/{uuid4()}/connect{query}"
        with (
            TestClient(app) as client,
            client.websocket_connect(path, headers=headers or {}) as websocket,
        ):
            return websocket.receive_json()

    _connect.started = started
    return _connect


def test_session_id_is_read_from_the_header(connect):
    assert connect(headers={RUNTIME_SESSION_HEADER: "session-a"}) == {"type": "ack"}
    assert connect.started == ["session-a"]


def test_legacy_query_session_is_still_accepted(connect):
    assert connect(query="?session_id=session-old-sidecar") == {"type": "ack"}
    assert connect.started == ["session-old-sidecar"]


def test_header_wins_over_query(connect):
    connect(query="?session_id=from-query", headers={RUNTIME_SESSION_HEADER: "from-header"})
    assert connect.started == ["from-header"]


@pytest.mark.parametrize("headers", [None, {RUNTIME_SESSION_HEADER: "   "}])
def test_missing_session_is_refused_before_any_session_starts(connect, headers):
    with pytest.raises(WebSocketDisconnect) as refused:
        connect(headers=headers)
    assert refused.value.code == 1008
    assert connect.started == []


def test_stale_session_is_refused(connect):
    with pytest.raises(WebSocketDisconnect) as refused:
        connect(headers={RUNTIME_SESSION_HEADER: "stale"})
    assert refused.value.code == 1008


def test_sidecar_url_carries_no_session_id():
    client = ServerAPIClient.__new__(ServerAPIClient)
    client.base_url = "https://chat.example.test"

    url = client.build_runtime_websocket_url(device_id="device-1")

    assert url == "wss://chat.example.test/device-runtime/device-1/connect"


@pytest.mark.parametrize(
    ("environment", "platform", "expected"),
    [
        ("development", "linux", True),
        ("development", "win32", False),
        ("production", "linux", False),
    ],
)
def test_sidecar_reload_is_off_on_windows(monkeypatch, environment, platform, expected):
    from client_backend import main as sidecar_main

    monkeypatch.setattr(sidecar_main.client_settings, "environment", environment)
    monkeypatch.setattr(sidecar_main.sys, "platform", platform)

    assert should_reload() is expected
