"""The clock answers for the zone that was asked for, never for another one."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from app.ai.mcp_integration import MCPManager
from app.ai.mcp_servers import time_server
from app.core.config import settings
from tests.tool_call_support import call_bundled_tool

ZONE = "RUNTIME_TIME_CONTEXT_TIMEZONE"


async def _clock(arguments: dict[str, str]) -> dict[str, object]:
    failed, text = await call_bundled_tool(time_server.mcp, "get_current_time", arguments)
    assert not failed, text
    return json.loads(text)


@pytest.mark.asyncio
async def test_a_requested_zone_is_used(monkeypatch):
    monkeypatch.setenv(ZONE, "Europe/London")

    reading = await _clock({"timezone": "Asia/Tokyo", "format": "%Y"})

    now = datetime.fromisoformat(str(reading["iso"]))
    assert reading["timezone"] == "Asia/Tokyo"
    assert now.utcoffset() == timedelta(hours=9)
    assert reading["human_readable"] == str(now.year)
    assert reading["epoch_seconds"] == pytest.approx(now.timestamp())


@pytest.mark.parametrize("zone", ["Mars/Olympus", "America", "../etc/passwd", "UTC\0", "GMT+25"])
@pytest.mark.asyncio
async def test_an_unknown_zone_is_refused_instead_of_answered_in_utc(zone):
    failed, text = await call_bundled_tool(
        time_server.mcp, "get_current_time", {"timezone": zone}
    )

    assert failed
    assert "IANA" in text
    assert "iso" not in text


@pytest.mark.parametrize("arguments", [{}, {"timezone": ""}, {"timezone": "  "}])
@pytest.mark.asyncio
async def test_without_a_zone_the_configured_one_is_used(monkeypatch, arguments):
    monkeypatch.setenv(ZONE, "Asia/Ho_Chi_Minh")

    assert (await _clock(arguments))["timezone"] == "Asia/Ho_Chi_Minh"


@pytest.mark.parametrize("configured", [None, "", "Not/AZone"])
@pytest.mark.asyncio
async def test_without_a_usable_configured_zone_the_clock_is_utc(monkeypatch, configured):
    if configured is None:
        monkeypatch.delenv(ZONE, raising=False)
    else:
        monkeypatch.setenv(ZONE, configured)

    reading = await _clock({})

    assert reading["timezone"] == "UTC"
    assert str(reading["iso"]).endswith("+00:00")


@pytest.mark.asyncio
async def test_a_format_is_bounded():
    failed, _ = await call_bundled_tool(
        time_server.mcp, "get_current_time", {"timezone": "UTC", "format": "%A" * 200}
    )

    assert failed


@pytest.mark.asyncio
async def test_the_clock_says_it_only_reads():
    (tool,) = await time_server.mcp.list_tools()

    assert tool.annotations is not None and tool.annotations.readOnlyHint is True


@pytest.mark.asyncio
async def test_the_bundled_clock_runs_in_the_application_s_zone(monkeypatch):
    """A stdio server gets only the variables named for it, not the process's own."""
    monkeypatch.setattr(settings, "runtime_time_context_timezone", "Asia/Ho_Chi_Minh")
    manager = MCPManager()
    try:
        tool = await manager.get_tool_by_name("get_current_time", server_name="time")
        assert tool is not None
        assert "Asia/Ho_Chi_Minh" in str(await tool.ainvoke({}))
    finally:
        await manager.cleanup()
