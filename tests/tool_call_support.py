"""Run one of the application's tools the way a chat does."""

from __future__ import annotations

import asyncio
from typing import Any

from app.ai.tool_execution import execute_tool_calls


async def acall_tool(tool: Any, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """What the model reads, and the artifact that is stored."""
    outputs, artifacts, _ = await execute_tool_calls(
        tool_calls=[{"id": "call-1", "name": tool.name, "args": args}],
        tool_map={tool.name: tool},
    )
    return outputs[0]["content"], artifacts[0]


class ShownTool:
    """A tool whose ``invoke`` answers with what the model reads."""

    def __init__(self, tool: Any) -> None:
        self.tool = tool
        self.artifact: dict[str, Any] = {}

    def invoke(self, args: dict[str, Any]) -> str:
        text, self.artifact = asyncio.run(acall_tool(self.tool, args))
        return text
