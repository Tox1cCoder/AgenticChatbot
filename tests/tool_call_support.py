"""Run one of the application's tools the way a chat does."""

from __future__ import annotations

import asyncio
from typing import Any

from mcp.shared.memory import create_connected_server_and_client_session

from app.ai.tool_execution import execute_tool_calls


async def acall_tool(
    tool: Any, args: dict[str, Any], **context: Any
) -> tuple[str, dict[str, Any]]:
    """What the model reads, and the artifact that is stored."""
    outputs, artifacts, _ = await execute_tool_calls(
        tool_calls=[{"id": "call-1", "name": tool.name, "args": args}],
        tool_map={tool.name: tool},
        **context,
    )
    return outputs[0]["content"], artifacts[0]


class KeepsEveryResult:
    """A result store that keeps every output, however short, and remembers it."""

    threshold_chars = 1

    def __init__(self) -> None:
        self.stored: list[str] = []

    def offload_if_large(self, *, output_text: str, **_: object) -> dict[str, object]:
        self.stored.append(output_text)
        return {"blob_id": "blob-1", "output": "cut", "size_bytes": len(output_text)}


class ShownTool:
    """A tool whose ``invoke`` answers with what the model reads."""

    def __init__(self, tool: Any) -> None:
        self.tool = tool
        self.artifact: dict[str, Any] = {}

    def invoke(self, args: dict[str, Any]) -> str:
        text, self.artifact = asyncio.run(acall_tool(self.tool, args))
        return text


async def call_bundled_tool(server: Any, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
    """Call a bundled MCP server's tool over the protocol: whether it failed, and its text."""
    async with create_connected_server_and_client_session(server) as session:
        result = await session.call_tool(name, arguments)
    return bool(result.isError), "".join(getattr(block, "text", "") for block in result.content)
