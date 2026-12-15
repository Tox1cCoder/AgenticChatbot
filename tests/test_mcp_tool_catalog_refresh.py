from __future__ import annotations

import asyncio

import pytest

import app.ai.mcp_tool_catalog as catalog_module
from app.ai.mcp_tool_catalog import McpToolCatalog


class _Manager:
    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.release.set()
        self.tools = [
            {
                "name": "tavily_search",
                "server_name": "tavily",
                "description": "Search the web",
                "args_schema": {"properties": {"query": {}}, "required": ["query"]},
            }
        ]

    async def get_all_tools_info(self) -> list[dict]:
        await self.release.wait()
        await asyncio.sleep(0)
        return list(self.tools)

    def get_servers_status(self) -> dict:
        return {}


@pytest.mark.asyncio
async def test_overlapping_rebuilds_do_not_duplicate_descriptors(monkeypatch) -> None:
    monkeypatch.setattr(catalog_module, "get_mcp_tools_generation", lambda: 1)
    catalog = McpToolCatalog(_Manager())

    await asyncio.gather(catalog.refresh_if_needed(), catalog.refresh_if_needed())

    assert [tool.tool_name for tool in catalog.list_all()] == ["tavily_search"]


@pytest.mark.asyncio
async def test_a_search_during_a_rebuild_sees_the_previous_catalog(monkeypatch) -> None:
    generation = [1]
    monkeypatch.setattr(catalog_module, "get_mcp_tools_generation", lambda: generation[0])
    manager = _Manager()
    catalog = McpToolCatalog(manager)
    await catalog.refresh_if_needed()

    generation[0] = 2
    manager.release.clear()
    rebuild = asyncio.create_task(catalog.refresh_if_needed())
    await asyncio.sleep(0)

    assert [tool.tool_name for tool in catalog.list_all()] == ["tavily_search"]

    manager.release.set()
    assert await rebuild is True
    assert catalog.tool_count == 1


@pytest.mark.asyncio
async def test_failed_refresh_preserves_snapshot_and_can_retry_same_generation(monkeypatch) -> None:
    generation = [1]
    monkeypatch.setattr(catalog_module, "get_mcp_tools_generation", lambda: generation[0])
    manager = _Manager()
    catalog = McpToolCatalog(manager)
    await catalog.refresh_if_needed()
    fetch_tools = manager.get_all_tools_info

    async def unavailable():
        raise RuntimeError("MCP transport unavailable")

    generation[0] = 2
    monkeypatch.setattr(manager, "get_all_tools_info", unavailable)

    with pytest.raises(RuntimeError, match="MCP transport unavailable"):
        await catalog.refresh_if_needed()
    assert [tool.tool_name for tool in catalog.list_all()] == ["tavily_search"]

    monkeypatch.setattr(manager, "get_all_tools_info", fetch_tools)
    manager.tools = [{**manager.tools[0], "name": "recovered_search"}]
    assert await catalog.refresh_if_needed() is True
    assert [tool.tool_name for tool in catalog.list_all()] == ["recovered_search"]
class _StaticManager:
    def __init__(self, tools: list[tuple[str, str]]) -> None:
        self.tools = [
            {"name": name, "server_name": server, "description": f"{server} {name}"}
            for server, name in tools
        ]

    async def get_all_tools_info(self) -> list[dict]:
        return list(self.tools)

    def get_servers_status(self) -> dict:
        return {}


async def _call_names(monkeypatch, tools: list[tuple[str, str]]) -> dict[str, str]:
    monkeypatch.setattr(catalog_module, "get_mcp_tools_generation", lambda: 1)
    catalog = McpToolCatalog(_StaticManager(tools))
    await catalog.refresh_if_needed()
    return {
        f"{tool.server_name}::{tool.tool_name}": tool.get_call_name()
        for tool in catalog.list_all()
    }


@pytest.mark.asyncio
async def test_sanitized_server_collision_gets_unique_aliases(monkeypatch) -> None:
    names = await _call_names(monkeypatch, [("a-b", "search"), ("a_b", "search")])

    assert len(set(names.values())) == 2
    assert all(len(name) <= 64 for name in names.values())
    assert "search" not in names.values()


@pytest.mark.asyncio
async def test_alias_never_shadows_another_raw_tool_name(monkeypatch) -> None:
    names = await _call_names(
        monkeypatch,
        [("brave", "search"), ("tavily", "search"), ("other", "brave__search")],
    )

    assert names["other::brave__search"] == "brave__search"
    assert names["brave::search"] != "brave__search"
    assert names["tavily::search"] == "tavily__search"
    assert len(set(names.values())) == 3


@pytest.mark.asyncio
async def test_aliases_do_not_depend_on_input_order(monkeypatch) -> None:
    tools = [("a-b", "search"), ("a_b", "search"), ("other", "a_b__search")]

    forward = await _call_names(monkeypatch, tools)
    reverse = await _call_names(monkeypatch, list(reversed(tools)))

    assert forward == reverse


@pytest.mark.asyncio
async def test_noncolliding_names_are_preserved(monkeypatch) -> None:
    names = await _call_names(monkeypatch, [("files", "read_file"), ("brave", "search")])

    assert names == {"files::read_file": "read_file", "brave::search": "search"}


@pytest.mark.asyncio
async def test_long_alias_keeps_identity_suffix_within_64_chars(monkeypatch) -> None:
    long_server = "s" * 70
    names = await _call_names(monkeypatch, [(long_server, "search"), ("other", "search")])

    alias = names[f"{long_server}::search"]
    assert len(alias) <= 64
    assert alias != names["other::search"]


@pytest.mark.asyncio
async def test_duplicate_qualified_ids_are_rejected(monkeypatch) -> None:
    monkeypatch.setattr(catalog_module, "get_mcp_tools_generation", lambda: 1)
    catalog = McpToolCatalog(
        _StaticManager([("files", "read_file"), ("files", "read_file"), ("brave", "search")])
    )
    await catalog.refresh_if_needed()

    assert [tool.tool_name for tool in catalog.list_all()] == ["search"]
    assert catalog.catalog_errors
    assert catalog.get_by_call_name("read_file") is None


@pytest.mark.asyncio
async def test_get_by_call_name_resolves_public_names_only(monkeypatch) -> None:
    monkeypatch.setattr(catalog_module, "get_mcp_tools_generation", lambda: 1)
    catalog = McpToolCatalog(
        _StaticManager([("brave", "search"), ("tavily", "search"), ("files", "read_file")])
    )
    await catalog.refresh_if_needed()

    assert catalog.get_by_call_name("brave__search").server_name == "brave"
    assert catalog.get_by_call_name("read_file").server_name == "files"
    assert catalog.get_by_call_name("search") is None
