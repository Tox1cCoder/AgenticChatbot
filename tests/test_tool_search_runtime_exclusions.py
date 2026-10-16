"""Raw web providers are unreachable through ordinary tool discovery.

The product tools own the turn budget, the date anchoring, and the bounds on
what reaches context. A model that can find ``tavily_search`` through
``tool_search`` bypasses all three, so discovery has to refuse to name it.

Exclusion is by tool name, which is what ``excluded_tool_names`` compares. The
qualified catalog id assertions are the second half of the same claim: a raw
tool must not reach the model under either identity.
"""

from __future__ import annotations

import json

import pytest

from app.ai.deferred_tool_binding import RAW_WEB_TOOL_NAMES
from app.ai.mcp_tool_catalog import ToolDescriptor
from app.ai.tool_search_tool import _execute_tool_search
from tests.tool_search_fakes import FakeServerCatalog, install_search_world, loaded_names

_CATALOG = [
    ToolDescriptor(
        "tavily_search", "tavily", "Search the web for current facts.", ["query"], ["query"], "f1"
    ),
    ToolDescriptor(
        "tavily_extract", "tavily", "Extract page content from URLs.", ["urls"], ["urls"], "f2"
    ),
    ToolDescriptor(
        "brave_image_search",
        "brave",
        "Search the web for images of a subject.",
        ["query"],
        ["query"],
        "f3",
    ),
    ToolDescriptor(
        "tavily_map", "tavily", "Discover URLs on a website.", ["url"], ["url"], "f4"
    ),
]


@pytest.fixture(autouse=True)
def world(monkeypatch):
    return install_search_world(monkeypatch, server=FakeServerCatalog(_CATALOG))


def test_the_policy_set_uses_unqualified_names():
    """``excluded_tool_names`` compares bare names, so a qualified spec in this
    set would silently match nothing and hide none of them."""
    assert set(RAW_WEB_TOOL_NAMES) == {"tavily_search", "tavily_extract", "brave_image_search"}
    assert not any("::" in name for name in RAW_WEB_TOOL_NAMES)


@pytest.mark.asyncio
async def test_ordinary_discovery_cannot_return_a_raw_web_tool():
    result = await _execute_tool_search(
        query="search the web for current news",
        excluded_tool_names=RAW_WEB_TOOL_NAMES,
    )

    returned = {item["tool_name"] for item in result.get("results", [])}
    assert returned.isdisjoint(RAW_WEB_TOOL_NAMES)


@pytest.mark.asyncio
async def test_the_qualified_catalog_ids_are_absent_from_the_result_too():
    result = await _execute_tool_search(
        query="extract the content of a page",
        excluded_tool_names=RAW_WEB_TOOL_NAMES,
    )
    serialized = json.dumps(result, default=str)

    for qualified in (
        "tavily::tavily_search",
        "tavily::tavily_extract",
        "brave::brave_image_search",
    ):
        assert qualified not in serialized


@pytest.mark.asyncio
async def test_a_raw_web_tool_is_never_autoloaded_by_an_excluded_search(world):
    await _execute_tool_search(
        query="search the web for images of a subject",
        excluded_tool_names=RAW_WEB_TOOL_NAMES,
    )

    assert set(loaded_names(world)).isdisjoint(RAW_WEB_TOOL_NAMES)


@pytest.mark.asyncio
async def test_a_search_without_exclusions_still_hides_raw_web_tools(world):
    """The loading policy adds the raw-provider denylist itself, so a caller
    that forgets to pass exclusions does not expose the raw tools."""
    result = await _execute_tool_search(query="search the web for current news")

    returned = {item["tool_name"] for item in result.get("results", [])}
    assert returned.isdisjoint(RAW_WEB_TOOL_NAMES)
    assert set(loaded_names(world)).isdisjoint(RAW_WEB_TOOL_NAMES)


@pytest.mark.asyncio
async def test_filtered_web_discovery_explains_the_bound_replacements():
    result = await _execute_tool_search(
        query="image search", excluded_tool_names=RAW_WEB_TOOL_NAMES,
    )

    assert "web_search" in result.get("guidance", "")
    assert "web_open" in result["guidance"]
    assert "refining" in result["guidance"]


@pytest.mark.asyncio
async def test_unexcluded_web_tools_still_reach_discovery():
    """Only the three product tools replace are hidden. ``tavily_map`` has no
    product equivalent, so hiding it would remove a capability rather than
    route it."""
    result = await _execute_tool_search(
        query="discover the URLs on a website",
        excluded_tool_names=RAW_WEB_TOOL_NAMES,
    )

    returned = {item["tool_name"] for item in result.get("results", [])}
    assert "tavily_map" in returned


@pytest.mark.asyncio
async def test_an_authorized_diagnostic_scope_can_still_reach_the_raw_tools():
    """Operators debugging a provider need the real thing. ``allow_raw_web_tools``
    is the explicit opt-in, and only server code can set it."""
    result = await _execute_tool_search(
        query="search the web for current news", allow_raw_web_tools=True
    )

    returned = {item["tool_name"] for item in result.get("results", [])}
    assert "tavily_search" in returned
