from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, ErrorData

from app.core.mcp_adapter_utils import FailedToolContent
from client_backend.api import mcp as mcp_api
from client_backend.schemas.mcp_config import MCPToolExecuteRequest

_INSPECT_SCHEMA = {"type": "object", "properties": {"value": {"type": "integer"}}}


class _ManagerStub:
    def __init__(self) -> None:
        self.answer: Any = None
        self.calls: list[tuple[str, dict[str, Any]]] = []
        # Mirrors LocalMCPManager.servers: the enabled servers for this device
        # scope. The scoped routes 404 any name absent from it.
        self.servers = {"alpha": SimpleNamespace(), "beta": SimpleNamespace()}
        self.tools = [
            SimpleNamespace(
                name="inspect",
                description="Alpha inspector",
                input_schema=_INSPECT_SCHEMA,
                server_name="alpha",
                qualified_id="alpha::inspect",
                read_only=True,
            ),
            SimpleNamespace(
                name="inspect",
                description="Beta inspector",
                input_schema=_INSPECT_SCHEMA,
                server_name="beta",
                qualified_id="beta::inspect",
                read_only=True,
            ),
        ]

    async def initialize(self) -> None:
        return None

    def get_all_tools(self) -> list[Any]:
        return self.tools

    def get_tools_by_server(self, server_name: str) -> list[Any]:
        return [t for t in self.tools if t.server_name == server_name]

    async def call_tool(
        self,
        qualified_tool_id: str,
        arguments: dict[str, Any],
        timeout: float = 30.0,
    ) -> Any:
        self.calls.append((qualified_tool_id, arguments))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer or {"selected": qualified_tool_id}


def _session():
    return SimpleNamespace(user_id="user-1", device_identifier="device-a")


@pytest.mark.asyncio
async def test_execute_duplicate_name_tool_uses_requested_qualified_identity(monkeypatch):
    manager = _ManagerStub()
    monkeypatch.setattr(mcp_api, "get_mcp_manager", lambda _scope: manager)

    response = await mcp_api.execute_mcp_tool(
        "inspect",
        MCPToolExecuteRequest(
            arguments={"value": 7}, serverName="beta", qualifiedToolId="beta::inspect"
        ),
        _session(),
    )
    body = json.loads(response.body)

    assert manager.calls == [("beta::inspect", {"value": 7})]
    assert body["data"]["serverName"] == "beta"
    assert body["data"]["qualifiedId"] == "beta::inspect"


@pytest.mark.asyncio
async def test_ambiguous_bare_name_execution_is_rejected(monkeypatch):
    """Two servers expose ``inspect``; an unqualified execute must not silently
    pick whichever was indexed first.

    Parity with the canonical ``MCPManager.get_tool_by_name`` contract
    (409 AMBIGUOUS_TOOL_NAME). The Streamlit tester always sends
    ``serverName``/``qualifiedToolId``, so only an unqualified caller is
    affected — and for that caller "first wins" was a silent wrong-server
    execution.
    """
    manager = _ManagerStub()
    monkeypatch.setattr(mcp_api, "get_mcp_manager", lambda _scope: manager)

    with pytest.raises(HTTPException) as excinfo:
        await mcp_api.execute_mcp_tool("inspect", MCPToolExecuteRequest(), _session())

    assert excinfo.value.status_code == 409
    assert "alpha" in excinfo.value.detail and "beta" in excinfo.value.detail
    assert manager.calls == [], "no tool may run for an ambiguous request"


@pytest.mark.asyncio
async def test_unambiguous_bare_name_execution_still_runs(monkeypatch):
    """A name owned by exactly one server needs no qualification."""
    manager = _ManagerStub()
    manager.tools = [t for t in manager.tools if t.server_name == "beta"]
    monkeypatch.setattr(mcp_api, "get_mcp_manager", lambda _scope: manager)

    await mcp_api.execute_mcp_tool("inspect", MCPToolExecuteRequest(), _session())

    assert manager.calls == [("beta::inspect", {})]


@pytest.fixture
def tester(monkeypatch):
    """POST to the tester; also gives the manager that would run the tool."""
    manager = _ManagerStub()
    monkeypatch.setattr(mcp_api, "get_mcp_manager", lambda _scope: manager)
    app = FastAPI()
    app.include_router(mcp_api.router)
    app.dependency_overrides[mcp_api.require_local_session] = _session

    def execute(**body):
        body.setdefault("serverName", "beta")
        with TestClient(app) as client:
            return client.post("/mcp/tools/inspect/execute", json=body)

    return manager, execute


@pytest.mark.parametrize(
    "body",
    [
        {"arguments": {"value": "sk-live-SECRET"}},
        {"arguments": "sk-live-SECRET"},
        {"arguments": {"value": 1}, "timeout": 900},
    ],
    ids=["wrong_type", "not_an_object", "unknown_field"],
)
def test_a_malformed_request_never_reaches_the_tool(tester, body):
    manager, execute = tester

    response = execute(**body)

    assert response.status_code == 422
    assert manager.calls == []


def test_a_refusal_names_the_field_but_not_the_value(tester):
    _, execute = tester

    detail = execute(arguments={"value": "sk-live-SECRET"}).json()["detail"]

    assert "value: must be of type integer" in detail
    assert "SECRET" not in detail


def test_a_tool_that_may_write_is_not_run_by_the_tester(tester):
    manager, execute = tester
    manager.tools[1].read_only = False

    response = execute(arguments={"value": 1})

    assert response.status_code == 403
    assert manager.calls == []


@pytest.mark.parametrize(
    ("raised", "category"),
    [
        (RuntimeError("password=sk-live-SECRET"), "RuntimeError"),
        (TimeoutError("password=sk-live-SECRET"), "TimeoutError"),
        (
            McpError(ErrorData(code=CONNECTION_CLOSED, message="password=sk-live-SECRET")),
            "TOOL_CONNECTION_LOST",
        ),
    ],
)
def test_a_call_that_broke_says_how_but_not_with_what_text(tester, raised, category):
    manager, execute = tester
    manager.answer = raised

    response = execute(arguments={"value": 1})

    data = response.json()["data"]
    assert (data["success"], data["errorCategory"]) == (False, category)
    assert "SECRET" not in response.text


def test_a_failure_the_tool_reported_is_told_apart_from_a_broken_call(tester):
    manager, execute = tester
    manager.answer = FailedToolContent([{"type": "text", "text": "no such record"}])

    data = execute(arguments={"value": 1}).json()["data"]

    assert (data["success"], data["errorCategory"]) == (False, "tool_failure")
    assert data["result"] == [{"type": "text", "text": "no such record"}]


def test_the_testers_answer_is_bounded(tester):
    manager, execute = tester
    manager.answer = "x" * (3 * 1024 * 1024)

    response = execute(arguments={"value": 1})

    assert response.json()["data"]["success"] is True
    assert len(response.content) < 1024 * 1024 + 2000


def _tools_client(monkeypatch) -> TestClient:
    manager = _ManagerStub()
    monkeypatch.setattr(mcp_api, "get_mcp_manager", lambda _scope: manager)
    app = FastAPI()
    app.include_router(mcp_api.router)
    app.dependency_overrides[mcp_api.require_local_session] = _session
    return TestClient(app)


def test_list_tools_filters_by_camelcase_server_name(monkeypatch):
    """GET /mcp/tools?serverName=beta must return only that server's tools.

    Regression: the query param was declared as ``server_name`` with no alias, so
    the camelCase key the client sends never bound and the filter returned every
    server's tools.
    """
    client = _tools_client(monkeypatch)

    resp = client.get("/mcp/tools", params={"serverName": "beta"})

    assert resp.status_code == 200
    tools = resp.json()["data"]["tools"]
    assert {tool["serverName"] for tool in tools} == {"beta"}


def test_list_tools_without_filter_returns_all(monkeypatch):
    client = _tools_client(monkeypatch)

    resp = client.get("/mcp/tools")

    assert resp.status_code == 200
    tools = resp.json()["data"]["tools"]
    assert {tool["serverName"] for tool in tools} == {"alpha", "beta"}


@pytest.mark.asyncio
async def test_execute_rejects_mismatched_server_and_qualified_identity(monkeypatch):
    manager = _ManagerStub()
    monkeypatch.setattr(mcp_api, "get_mcp_manager", lambda _scope: manager)

    with pytest.raises(HTTPException) as exc_info:
        await mcp_api.execute_mcp_tool(
            "inspect",
            MCPToolExecuteRequest(serverName="alpha", qualifiedToolId="beta::inspect"),
            _session(),
        )

    assert exc_info.value.status_code == 404
    assert manager.calls == []


def _server(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        source="builtin",
        transport="stdio",
        enabled=True,
        description="",
        command="npx",
        args=[],
        cwd=None,
        env={},
    )


def test_server_info_surfaces_why_an_enabled_server_has_no_tools():
    """A sandbox that could not be prepared holds its reason in error_message;
    the status payload must carry it, or the client shows 'enabled, 0 tools'
    with no explanation."""
    runtime = SimpleNamespace(
        tools=[],
        error_message="Sandbox mode is on but the account is not set up",
        is_running=lambda: False,
    )
    manager = SimpleNamespace(servers={"desktop-commander": runtime})

    info = mcp_api._server_info(_server("desktop-commander"), manager)

    assert info["running"] is False
    assert info["toolCount"] == 0
    assert "not set up" in info["error"]


def test_server_info_running_server_reports_no_error():
    runtime = SimpleNamespace(
        tools=[SimpleNamespace()],
        error_message=None,
        is_running=lambda: True,
    )
    manager = SimpleNamespace(servers={"alpha": runtime})

    info = mcp_api._server_info(_server("alpha"), manager)

    assert info["running"] is True
    assert info["error"] is None
    assert info["toolCount"] == 1


async def _noop_async(sink, *args):
    sink.append(args)


@pytest.fixture
def sandbox_profile(tmp_path, monkeypatch):
    from client_backend.core.config import client_settings

    monkeypatch.setattr(client_settings, "profile_root", str(tmp_path))
    return tmp_path


@pytest.mark.asyncio
async def test_get_sandbox_reports_mode_and_account_readiness(monkeypatch, sandbox_profile):
    from client_backend.core.config import client_settings

    monkeypatch.setattr(client_settings, "sandbox_mode", "off")
    monkeypatch.setattr(mcp_api.sandbox_launch, "sandbox_is_set_up", lambda: True)

    response = await mcp_api.get_sandbox_mode_endpoint(_session())
    body = json.loads(response.body)

    assert body["data"] == {"mode": "off", "accountReady": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("selected_mode", ["workspace", "off"])
async def test_put_sandbox_persists_the_mode_and_restarts(
    monkeypatch, sandbox_profile, selected_mode
):
    from client_backend.services.sandbox.mode import read_sandbox_mode

    reloaded = []
    monkeypatch.setattr(mcp_api, "_reload_manager", lambda scope: _noop_async(reloaded, scope))
    monkeypatch.setattr(
        mcp_api,
        "_refresh_runtime_bridge_catalogs_if_connected",
        lambda scope: _noop_async([], scope),
    )
    monkeypatch.setattr(mcp_api.sandbox_launch, "sandbox_is_set_up", lambda: True)

    response = await mcp_api.set_sandbox_mode_endpoint({"mode": selected_mode}, _session())
    body = json.loads(response.body)

    assert read_sandbox_mode() == selected_mode
    assert body["data"]["mode"] == selected_mode
    assert reloaded, "Desktop Commander must be restarted so the new mode takes effect"


@pytest.mark.asyncio
async def test_put_sandbox_rejects_an_unknown_mode(monkeypatch, sandbox_profile):
    with pytest.raises(HTTPException) as excinfo:
        await mcp_api.set_sandbox_mode_endpoint({"mode": "banana"}, _session())

    assert excinfo.value.status_code == 422


@pytest.mark.asyncio
async def test_put_sandbox_reconnects_when_server_forgot_runtime_session(
    monkeypatch, sandbox_profile
):
    from client_backend.services.server_api import AuthenticationError

    events = []

    class Bridge:
        def is_connected(self):
            return True

        def get_registered_device_id(self):
            return "device-a-id"

        def get_device_identifier(self):
            return "device-a"

        _mcp_scope = mcp_api._scope(_session())

        async def refresh_catalogs(self):
            events.append("refresh")
            raise AuthenticationError("Access forbidden", status_code=403)

        async def stop(self):
            events.append("stop")

        async def start(self, *, wait_for_connection, timeout_seconds=None):
            events.append("start")
            return True

    monkeypatch.setattr(mcp_api, "get_runtime_bridge", lambda: Bridge())
    monkeypatch.setattr(mcp_api, "_reload_manager", lambda scope: _noop_async(events, scope))
    monkeypatch.setattr(mcp_api.sandbox_launch, "sandbox_is_set_up", lambda: False)

    response = await mcp_api.set_sandbox_mode_endpoint({"mode": "workspace"}, _session())

    assert json.loads(response.body)["data"]["mode"] == "workspace"
    assert events[1:] == ["refresh", "stop", "start"]
