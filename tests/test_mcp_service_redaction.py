"""Server listings go to every signed-in user, so credentials must not.

Nor may the tester, which answers over the same API, repeat what a tool raised.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from dependency_injector import providers
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.tools import StructuredTool, ToolException

from app.ai.mcp_integration import MCPManager
from app.api.mcp import router
from app.core.auth import get_current_admin_user, get_current_user
from app.core.config import (
    ToolExecutionPolicyMatch,
    ToolExecutionPolicyOverride,
    settings,
)
from app.core.container import Container, setup_auto_injection
from app.core.mcp_adapter_utils import clone_mcp_tool
from app.services.mcp_service import MCPService
from app.utils.exception_handler import register_exception_handlers

_CONFIG = {
    "transport": "stdio",
    "command": "npx",
    "env": {"API_TOKEN": "sk-live-secret"},
    "headers": {"Authorization": "Bearer secret-token"},
}


class _Manager:
    config = {"servers": {"tools": _CONFIG}}

    def get_servers_status(self):
        return {"tools": {"enabled": True, "tool_count": 2, "transport": "stdio"}}

    def get_server_info(self, server_name):
        return {
            "name": server_name,
            "enabled": True,
            "tool_count": 2,
            "config": _CONFIG,
            "description": "",
        }


@pytest.mark.asyncio
async def test_listing_masks_env_and_header_values_but_keeps_their_names():
    result = await MCPService(_Manager()).list_servers()

    config = result["servers"][0]["config"]
    assert config["env"] == {"API_TOKEN": "***"}
    assert config["headers"] == {"Authorization": "***"}
    assert config["command"] == "npx"
    assert "secret" not in str(result)


@pytest.mark.asyncio
async def test_server_details_mask_credentials_without_touching_the_live_config():
    details = await MCPService(_Manager()).get_server_details("tools")

    assert "secret" not in str(details)
    assert _CONFIG["env"] == {"API_TOKEN": "sk-live-secret"}


_HTTP_URL = "https://mcp.example.com/v1/mcp?api_key=sk-live-secret&region=eu&flag"


class _HttpManager(_Manager):
    config = {"servers": {"search": {"transport": "http", "url": _HTTP_URL}}}

    def get_servers_status(self):
        return {"search": {"enabled": True, "tool_count": 1, "transport": "http"}}

    def get_server_info(self, server_name):
        config = dict(self.config["servers"]["search"])
        return {**super().get_server_info(server_name), "config": config}


@pytest.mark.asyncio
async def test_an_http_server_url_masks_query_values_but_keeps_their_names():
    service = MCPService(_HttpManager())

    listed = (await service.list_servers())["servers"][0]["config"]["url"]
    detailed = (await service.get_server_details("search"))["config"]["url"]

    expected = "https://mcp.example.com/v1/mcp?api_key=***&region=***&***"
    assert listed == expected
    assert detailed == expected
    assert _HttpManager.config["servers"]["search"]["url"] == _HTTP_URL


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://mcp.example.com/mcp", "https://mcp.example.com/mcp"),
        ("https://user:hunter2@mcp.example.com/mcp", "https://user:***@mcp.example.com/mcp"),
        ("https://mcp.example.com/mcp?token=abc#frag", "https://mcp.example.com/mcp?token=***#frag"),
        ("https://[::1/mcp?token=abc", "***"),
    ],
    ids=["no_query", "userinfo_password", "fragment_kept", "unparseable"],
)
def test_url_redaction_edges(url, expected):
    from app.services.mcp_service import redact_server_config

    assert redact_server_config({"url": url})["url"] == expected


# --- the tester ---------------------------------------------------------------


def _manager(tools) -> MCPManager:
    """The real manager, holding tools no server had to be started for."""
    manager = MCPManager.__new__(MCPManager)
    manager._server_tools, manager._tool_index = {}, {}
    for tool in tools:
        manager._index_server_tools(tool.metadata["server_name"], [tool])

    async def loaded():
        return list(tools)

    manager.get_tools = loaded
    return manager


def _mcp_tool(body, *, name="look_up", server="tools", read_only=True, schema=None):
    async def run(**arguments):
        return await body(**arguments), None

    tool = StructuredTool.from_function(
        coroutine=run,
        name=name,
        description="",
        args_schema=schema
        or {
            "type": "object",
            "properties": {"count": {"type": "integer"}, "note": {"type": "string"}},
            "required": ["count"],
        },
        infer_schema=False,
        metadata={"readOnlyHint": read_only},
        # As the MCP adapter builds its tools.
        response_format="content_and_artifact",
        handle_tool_error=lambda error: [{"type": "text", "text": str(error)}],
    )
    return clone_mcp_tool(tool, server_name=server)


@pytest.fixture
def trusted(monkeypatch):
    """Trust what ``tools::look_up`` says about itself."""
    rule = ToolExecutionPolicyOverride(
        match=ToolExecutionPolicyMatch(
            tool_origin="server_mcp", qualified_tool_id="tools::look_up"
        ),
        trust_mcp_metadata=True,
    )
    monkeypatch.setattr(settings, "tool_execution_policies", {"look_up": rule})


@contextmanager
def _tester(*tools):
    app = FastAPI()
    app.include_router(router)
    for user in (get_current_user, get_current_admin_user):
        app.dependency_overrides[user] = lambda: SimpleNamespace(id="admin")
    register_exception_handlers(app)
    setup_auto_injection(Container)
    service = MCPService(_manager(tools))
    with Container.mcp_service.override(providers.Object(service)), TestClient(app) as client:
        yield lambda name="look_up", **body: client.post(f"/mcp/tools/{name}/execute", json=body)
    setup_auto_injection(Container)


def _recording(answer="found"):
    ran = []

    async def body(**arguments):
        ran.append(arguments)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return ran, body


def test_the_tester_runs_a_trusted_read(trusted):
    ran, body = _recording()

    with _tester(_mcp_tool(body)) as execute:
        response = execute(arguments={"count": 2})

    data = response.json()["data"]
    assert (response.status_code, data["success"], data["result"]) == (200, True, "found")
    assert data["serverName"] == "tools"
    assert ran == [{"count": 2}]


def test_the_tester_does_not_call_a_tool_with_arguments_it_refuses(trusted):
    ran, body = _recording()

    with _tester(_mcp_tool(body)) as execute:
        response = execute(arguments={"note": "sk-live-SECRET " * 500})

    assert response.status_code == 422
    assert response.json()["code"] == "INVALID_TOOL_ARGUMENTS"
    assert "count: is required" in response.text
    assert "SECRET" not in response.text
    assert len(response.text) < 1000
    assert ran == []


def test_the_tester_does_not_guess_between_two_servers(trusted):
    ran, body = _recording()

    with _tester(_mcp_tool(body), _mcp_tool(body, server="other")) as execute:
        response = execute(arguments={"count": 1})

    assert (response.status_code, response.json()["code"]) == (409, "AMBIGUOUS_TOOL_NAME")
    assert ran == []


@pytest.mark.parametrize(
    "tool",
    [{"read_only": False}, {"name": "send_mail"}],
    ids=["a_write", "a_claim_no_rule_trusts"],
)
def test_the_tester_refuses_a_tool_that_may_write(trusted, tool):
    ran, body = _recording()

    with _tester(_mcp_tool(body, **tool)) as execute:
        response = execute(tool.get("name", "look_up"), arguments={"count": 1})

    assert (response.status_code, response.json()["code"]) == (403, "TOOL_MAY_WRITE")
    assert ran == []


@pytest.mark.parametrize("kind", [RuntimeError, ValueError, LookupError])
def test_a_failure_reaches_the_public_without_its_text(trusted, kind):
    ran, body = _recording(kind("host=db.internal password=sk-live-SECRET not found"))

    with _tester(_mcp_tool(body)) as execute:
        response = execute(arguments={"count": 1})

    data = response.json()["data"]
    assert (response.json()["success"], data["success"]) == (False, False)
    assert data["errorCategory"]
    assert "SECRET" not in response.text
    assert "db.internal" not in response.text
    assert len(ran) == 1


def test_a_failure_the_tool_reported_keeps_the_tools_own_answer(trusted):
    _, body = _recording(ToolException("no such record"))

    with _tester(_mcp_tool(body)) as execute:
        data = execute(arguments={"count": 1}).json()["data"]

    assert data["success"] is False
    assert data["errorCategory"] == "tool_failure"
    assert "no such record" in str(data["result"])


def test_the_testers_answer_is_bounded(trusted, monkeypatch):
    monkeypatch.setattr(settings, "client_runtime_max_tool_result_size_bytes", 2000)
    _, body = _recording("x" * 50_000)

    with _tester(_mcp_tool(body)) as execute:
        response = execute(arguments={"count": 1})

    assert response.json()["data"]["success"] is True
    assert len(response.text) < 4000
