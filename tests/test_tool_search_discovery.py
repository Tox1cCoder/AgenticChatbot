"""Discovery loads ranked results through the shared loader, without gates."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import app.ai.tool_selection as selection_module
from app.ai.client_tool_catalog import ClientToolDescriptor
from app.ai.mcp_tool_catalog import ToolDescriptor
from app.ai.tool_context import ToolContext
from app.ai.tool_search_tool import _execute_tool_search
from app.core.config import Settings, settings
from tests.tool_search_fakes import (
    FakeClientCatalog,
    FakeServerCatalog,
    install_search_world,
    loaded_names,
)


def _tool(name, server, description, args=("path",)):
    return ToolDescriptor(name, server, description, list(args), list(args), f"fp-{name}")


FILE_TOOLS = [
    _tool("read_file", "files", "Read a file from disk."),
    _tool("read_text", "files", "Read text from a file."),
    _tool("read_lines", "files", "Read some lines of a file."),
    _tool("delete_folder", "files", "Remove a directory tree."),
]

OPENERS = [
    _tool("open_url", "remote_runtime", "Open a URL in the default browser.", ("url",)),
    _tool(
        "start_process",
        "remote_runtime",
        "Start a shell command or local process.",
        ("command",),
    ),
]

CLIENT_PROCESS = ClientToolDescriptor(
    tool_name="client__desktop_commander__start_process",
    server_name="desktop_commander",
    description="Start a shell command or local process.",
    arg_names=["command"],
    required_arg_names=["command"],
    qualified_tool_id="desktop_commander::start_process",
    origin="client_mcp",
    device_id="device-123",
    session_id="session-7",
    catalog_version=7,
    tool_instance_id="instance-7",
)

DEVICE_CTX = ToolContext(
    conversation_id="conversation-1", user_id="user-1", agent_key="chat", device_id="device-123"
)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.setattr(settings, "mcp_tool_search_autoload_top_k", 3)
    monkeypatch.setattr(settings, "mcp_tool_search_max_loaded_tools_per_conversation", 8)
    monkeypatch.setattr(settings, "mcp_tool_search_min_relevance_score", 0.5)


def test_autoload_defaults_to_three_and_capacity_stays_eight():
    fields = Settings.model_fields
    assert fields["mcp_tool_search_autoload_top_k"].default == 3
    assert fields["mcp_tool_search_max_loaded_tools_per_conversation"].default == 8
    assert "mcp_tool_search_autoload_min_relevance_score" not in fields


MEDIUM_TOOLS = [
    _tool("read_file_lines", "files", "Read some lines of a file."),
    _tool("read_file_text", "files", "Read text from a file."),
    _tool("read_file_bytes", "files", "Read raw bytes of a file."),
    _tool("delete_folder", "files", "Remove a directory tree."),
]


@pytest.mark.asyncio
async def test_three_medium_confidence_results_all_load(monkeypatch):
    monkeypatch.setattr("app.ai.tool_search_tool.settings.mcp_tool_search_debug_scores", True)
    world = install_search_world(monkeypatch, server=FakeServerCatalog(MEDIUM_TOOLS))

    result = await _execute_tool_search(query="read file")

    loaded = [r["tool_name"] for r in result["results"] if r["is_loaded"]]
    assert len(loaded) == 3
    scores = result["debug_scores"]
    assert {r["confidence"] for r in scores if r["tool_name"] in loaded} == {"medium"}
    assert sum(item["is_loaded"] for item in result["results"]) == 3
    assert result["next_action"] == "call_a_loaded_tool"
    assert loaded_names(world) == sorted(loaded)


@pytest.mark.asyncio
async def test_the_response_has_no_recommendation_contract(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(FILE_TOOLS))

    result = await _execute_tool_search(query="read file")

    for key in ("recommended_tool", "requires_refinement"):
        assert key not in result
    assert "call_recommended_tool" not in str(result)


@pytest.mark.asyncio
async def test_blocked_server_openers_do_not_consume_load_slots(monkeypatch):
    world = install_search_world(
        monkeypatch,
        server=FakeServerCatalog(OPENERS),
        client=FakeClientCatalog([CLIENT_PROCESS]),
        ctx=DEVICE_CTX,
    )

    result = await _execute_tool_search(query="open url in browser")

    by_name = {r["tool_name"]: r for r in result["results"]}
    assert by_name["client__desktop_commander__start_process"]["is_loaded"] is True
    assert by_name["open_url"]["is_loaded"] is False
    assert by_name["start_process"]["is_loaded"] is False
    assert loaded_names(world) == ["client__desktop_commander__start_process"]
    assert "server" in result["guidance"].lower()


@pytest.mark.asyncio
async def test_a_tool_loaded_before_a_reconnect_is_not_reported_loaded(monkeypatch):
    world = install_search_world(
        monkeypatch,
        server=FakeServerCatalog(OPENERS),
        client=FakeClientCatalog([CLIENT_PROCESS]),
        ctx=DEVICE_CTX,
    )
    await _execute_tool_search(query="open url in browser")
    assert loaded_names(world) == ["client__desktop_commander__start_process"]

    # The device reconnected after the catalog was read: the old session's
    # reference is rejected, and its earlier load must not stand in for it.
    monkeypatch.setattr(
        selection_module,
        "get_active_client_runtime_session",
        lambda **_kwargs: SimpleNamespace(session_id="session-8", tool_catalog_version=1),
    )
    result = await _execute_tool_search(query="open url in browser")

    by_name = {r["tool_name"]: r for r in result["results"]}
    assert by_name["client__desktop_commander__start_process"]["is_loaded"] is False
    assert sum(item["is_loaded"] for item in result["results"]) == 0


@pytest.mark.asyncio
async def test_blocked_server_openers_stay_unloaded_without_a_client_action(monkeypatch):
    world = install_search_world(monkeypatch, server=FakeServerCatalog(OPENERS))

    result = await _execute_tool_search(query="open url in browser")

    assert result["results"]
    assert not any(r["is_loaded"] for r in result["results"])
    assert loaded_names(world) == []
    assert "forbidden" not in result["guidance"].lower()


@pytest.mark.asyncio
async def test_a_deliberate_selection_loads_a_discovery_blocked_opener(monkeypatch):
    world = install_search_world(monkeypatch, server=FakeServerCatalog(OPENERS))

    result = await _execute_tool_search(select=["open_url"])

    assert sum(item["is_loaded"] for item in result["results"]) == 1
    assert loaded_names(world) == ["open_url"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_kwargs",
    [{"query": None}, {"server_name": "files"}, {"query": "files"}],
    ids=["global", "per_server", "inferred_integration"],
)
async def test_inventory_modes_make_no_mutations(monkeypatch, request_kwargs):
    world = install_search_world(monkeypatch, server=FakeServerCatalog(FILE_TOOLS))

    result = await _execute_tool_search(**request_kwargs)

    assert result["next_action"] == "inspect_inventory"
    assert result["mode"] in {"inventory", "per_server_inventory"}
    assert loaded_names(world) == []


@pytest.mark.asyncio
async def test_inventory_reports_previously_loaded_tools_truthfully(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(FILE_TOOLS))
    await _execute_tool_search(select=["read_lines"])

    result = await _execute_tool_search(server_name="files")

    loaded = {r["tool_name"] for r in result["results"] if r["is_loaded"]}
    assert loaded == {"read_lines"}
    assert result["mode"] == "per_server_inventory"
    assert result["next_action"] == "inspect_inventory"


@pytest.mark.asyncio
async def test_global_inventory_counts_only_visible_tools(monkeypatch):
    tools = [*FILE_TOOLS, _tool("tavily_search", "tavily", "Search the web.", ("query",))]
    install_search_world(monkeypatch, server=FakeServerCatalog(tools))

    result = await _execute_tool_search(query=None)

    assert {entry["server_name"]: entry["tool_count"] for entry in result["inventory"]} == {
        "files": 4
    }


@pytest.mark.asyncio
async def test_a_search_with_no_match_loads_and_scores_nothing(monkeypatch):
    world = install_search_world(monkeypatch, server=FakeServerCatalog(FILE_TOOLS))

    result = await _execute_tool_search(query="zebra quantum violin")

    assert result["results"] == []
    assert sum(item["is_loaded"] for item in result["results"]) == 0
    assert result["next_action"] == "refine_search"
    assert loaded_names(world) == []


@pytest.mark.asyncio
async def test_a_previously_loaded_result_is_reported_loaded(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(FILE_TOOLS))
    await _execute_tool_search(select=["read_lines"])
    monkeypatch.setattr(settings, "mcp_tool_search_autoload_top_k", 0)

    result = await _execute_tool_search(query="read file")

    loaded = {r["tool_name"] for r in result["results"] if r["is_loaded"]}
    assert loaded == {"read_lines"}
    assert sum(item["is_loaded"] for item in result["results"]) == 1


@pytest.mark.asyncio
async def test_capacity_below_the_autoload_count_is_respected(monkeypatch):
    world = install_search_world(monkeypatch, server=FakeServerCatalog(FILE_TOOLS))
    monkeypatch.setattr(settings, "mcp_tool_search_max_loaded_tools_per_conversation", 2)

    result = await _execute_tool_search(query="read file")

    assert sum(item["is_loaded"] for item in result["results"]) == 2
    assert len(loaded_names(world)) == 2
    assert "error" not in result


@pytest.mark.asyncio
async def test_empty_explicit_allowlists_hide_every_tool(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(FILE_TOOLS))

    discovery = await _execute_tool_search(
        query="read file", server_allowlist=[], client_allowlist=[]
    )
    inventory = await _execute_tool_search(query=None, server_allowlist=[], client_allowlist=[])

    assert discovery["results"] == []
    assert inventory["inventory"] == []
