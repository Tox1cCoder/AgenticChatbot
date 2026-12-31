"""What an MCP tool answers with, beside its text, reaches a chat from any server."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.server.lowlevel import Server
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import (
    CallToolRequest,
    CallToolResult,
    ImageContent,
    TextContent,
    Tool,
    ToolAnnotations,
)

from app.ai import client_runtime_tools
from app.ai.client_runtime_tools import ClientRuntimeToolSpec, _build_tool
from app.ai.tool_context import tool_execution_context
from app.core.mcp_adapter_utils import clone_mcp_tool, preserve_mcp_error_details
from app.schemas.runtime_protocol import ToolDispatchRequest
from client_backend.services.local_mcp_manager import LocalMCPManager
from client_backend.services.runtime_bridge import RuntimeBridgeService
from tests.tool_call_support import acall_tool

PARTIAL = {"result_status": "partial", "rows": [{"mail": 1}], "unread": ["archive"]}
SCHEMA = {
    "type": "object",
    "properties": {"result_status": {"type": "string"}, "rows": {"type": "array"}},
    "required": ["rows"],
}
TEXT = [TextContent(type="text", text="One mail; the archive could not be read.")]


@asynccontextmanager
async def _office(answer: CallToolResult, *, output_schema=None):
    """The one tool of a real MCP server that gives ``answer``, and how often it ran."""
    server, ran = Server("office"), []

    @server.list_tools()
    async def list_tools():
        return [
            Tool(
                name="read_mail",
                inputSchema={"type": "object", "properties": {}},
                outputSchema=output_schema,
                annotations=ToolAnnotations(readOnlyHint=True),
            )
        ]

    async def call(_request):
        ran.append(1)
        return answer

    # Not ``@server.call_tool()``, which would check the answer before it is sent.
    server.request_handlers[CallToolRequest] = call
    async with create_connected_server_and_client_session(server) as session:
        (loaded,) = await load_mcp_tools(session, tool_interceptors=[preserve_mcp_error_details])
        yield loaded, ran


async def _through_the_server(loaded):
    return await acall_tool(clone_mcp_tool(loaded, server_name="office"), {})


async def _through_a_device(loaded, monkeypatch, **budgets):
    """The same tool behind a sidecar: its manager, its bridge, and the server's client."""
    session = SimpleNamespace(tools={"read_mail": loaded}, alive=True)
    manager = SimpleNamespace(
        call_tool=lambda qualified_tool_id, arguments, timeout: LocalMCPManager._invoke(
            session, qualified_tool_id, "read_mail", arguments, timeout
        )
    )
    bridge = RuntimeBridgeService(server_client=None)
    bridge._current_tool_catalog = {
        "office::read_mail": {"qualified_id": "office::read_mail", "name": "read_mail"}
    }
    sent = []

    async def send(payload):
        sent.append(payload.model_dump_json())

    async def dispatch(**call):
        await bridge._handle_tool_request(
            ToolDispatchRequest(
                request_id="one",
                tool_name=call["tool_name"],
                qualified_tool_id=call["qualified_tool_id"],
                arguments=call["arguments"],
                **budgets,
            )
        )
        return json.loads(sent[-1])

    monkeypatch.setattr(bridge, "_get_mcp_manager", lambda: manager)
    monkeypatch.setattr(bridge, "_send_runtime_message", send)
    user, device = str(uuid4()), str(uuid4())
    connected = SimpleNamespace(user_id=user, session_id="session-1")
    service = client_runtime_tools.ClientDeviceService
    monkeypatch.setattr(service, "lookup_active_session", lambda _device: connected)
    monkeypatch.setattr(service, "dispatch_tool_call", dispatch)
    tool = _build_tool(
        spec=ClientRuntimeToolSpec(
            name="read_mail",
            description="",
            origin="mcp",
            server_name="office",
            qualified_tool_id="office::read_mail",
            input_schema={"type": "object", "properties": {}},
            exposed_name="client__office__read_mail",
        ),
        bound_user_id=user,
        bound_device_id=device,
        bound_session_id="session-1",
        bound_catalog_version=1,
    )
    with tool_execution_context(user_id=user, device_id=device):
        return await acall_tool(tool, {}, user_id=user, device_id=device)


@pytest.fixture(params=["server", "device"])
def through(request, monkeypatch):
    if request.param == "server":
        return _through_the_server
    return lambda loaded: _through_a_device(loaded, monkeypatch)


async def test_a_typed_partial_result_is_partial_and_keeps_its_fields(through):
    answer = CallToolResult(content=TEXT, structuredContent=PARTIAL)
    async with _office(answer, output_schema=SCHEMA) as (loaded, _ran):
        text, artifact = await through(loaded)

    summary, typed_text = text.split("\n\n", 1)
    assert summary == TEXT[0].text
    assert json.loads(typed_text) == PARTIAL
    assert artifact["result_status"] == "partial"
    assert artifact["render"]["structured_content"] == PARTIAL


async def test_a_typed_result_without_text_is_what_the_model_reads(through):
    async with _office(CallToolResult(content=[], structuredContent=PARTIAL)) as (loaded, _ran):
        text, artifact = await through(loaded)

    assert json.loads(text) == PARTIAL
    assert artifact["result_status"] == "partial"


async def test_a_json_text_copy_is_not_sent_to_the_model_twice(through):
    summary = json.dumps(PARTIAL, indent=2)
    answer = CallToolResult(
        content=[TextContent(type="text", text=summary)], structuredContent=PARTIAL
    )
    async with _office(answer) as (loaded, _ran):
        text, artifact = await through(loaded)

    assert text == summary
    assert artifact["render"]["structured_content"] == PARTIAL


async def test_a_result_that_breaks_its_own_schema_is_not_passed_on(through):
    """The MCP SDK compares them. The tool ran, so it is neither repeated nor cleared."""
    answer = CallToolResult(
        content=TEXT, structuredContent={"rows": "connection reset; password=SECRET"}
    )
    async with _office(answer, output_schema=SCHEMA) as (loaded, ran):
        text, artifact = await through(loaded)

    assert ran == [1]
    assert artifact["result_status"] == "error"
    assert artifact["failure_retryable"] is False
    assert artifact["outcome_unknown"] is True
    assert "does not match the output schema" in artifact["diagnostic"]
    assert "SECRET" not in text + json.dumps(artifact)


async def test_a_declared_result_that_is_missing_is_an_error(through):
    async with _office(CallToolResult(content=TEXT), output_schema=SCHEMA) as (loaded, _ran):
        _, artifact = await through(loaded)

    assert artifact["result_status"] == "error"
    assert "does not match the output schema" in artifact["diagnostic"]


async def test_a_failure_the_server_flags_stays_one(through):
    answer = CallToolResult(content=[TextContent(type="text", text="mailbox full")], isError=True)
    async with _office(answer, output_schema=SCHEMA) as (loaded, _ran):
        text, artifact = await through(loaded)

    assert (text, artifact["result_status"]) == ("mailbox full", "error")
    assert artifact["reported_failure"] is True


async def test_a_protocol_error_keeps_typed_details_even_without_text(through):
    details = {"result_status": "partial", "reason": "mailbox_full"}
    answer = CallToolResult(content=[], structuredContent=details, isError=True)
    async with _office(answer, output_schema=SCHEMA) as (loaded, ran):
        text, artifact = await through(loaded)

    assert ran == [1]
    assert "mailbox_full" in text
    assert artifact["result_status"] == "error"
    assert artifact["render"]["structured_content"] == details


async def test_plain_text_wrapped_by_its_server_is_not_shown_twice(through):
    """FastMCP sends a tool's plain text once more as ``{"result": text}``."""
    wrapped = CallToolResult(content=TEXT, structuredContent={"result": TEXT[0].text})
    async with _office(wrapped) as (loaded, _ran):
        _, artifact = await through(loaded)

    assert artifact["render"]["type"] == "text"
    assert "structured_content" not in artifact["render"]


async def test_a_picture_crosses_the_bridge_whole_beside_typed_data(monkeypatch):
    """A picture has its own budget; cut like text it would be no picture."""
    picture = ImageContent(type="image", data="A" * 4000, mimeType="image/png")
    answer = CallToolResult(content=[*TEXT, picture], structuredContent=PARTIAL)
    async with _office(answer) as (loaded, _ran):
        _, artifact = await _through_a_device(
            loaded, monkeypatch, max_result_text_bytes=1000, max_result_media_bytes=4000
        )

    assert artifact["render"]["content"][1]["base64"] == picture.data
    assert artifact["render"]["structured_content"] == PARTIAL


async def test_typed_data_over_the_budget_has_a_preview_and_its_status(monkeypatch):
    big = {**PARTIAL, "rows": ["first-row", "x" * 5000, "last-row"]}
    answer = CallToolResult(content=TEXT, structuredContent=big)
    async with _office(answer) as (loaded, _ran):
        text, artifact = await _through_a_device(loaded, monkeypatch, max_result_text_bytes=1000)

    assert TEXT[0].text in text
    assert "first-row" in text and "last-row" in text
    assert artifact["result_status"] == "partial"
    assert artifact["render"]["structured_content"]["_truncated"] is True
