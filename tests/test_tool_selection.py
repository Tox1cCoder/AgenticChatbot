"""Authorized catalog snapshots, exact resolution and the shared deferred loader."""

from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

import app.ai.mcp_tool_catalog as catalog_module
import app.ai.tool_selection as selection_module
from app.ai.client_tool_catalog import ClientToolDescriptor
from app.ai.deferred_tool_state import get_deferred_tool_state, reset_deferred_tool_state
from app.ai.mcp_tool_catalog import ToolDescriptor
from app.ai.tool_context import ToolContext
from app.ai.tool_selection import (
    ToolCatalogSnapshot,
    ToolLoadingPolicy,
    acquire_tool_catalog_snapshot,
    load_selection,
    resolve_selection,
)
from app.core.config import settings

GENERATION = 5


def _server(name, server, call_name=None):
    tool = ToolDescriptor(name, server, f"{server} {name} tool", ["q"], ["q"], "fp")
    tool.call_name = call_name
    return tool


def _client(name, source, *, server="files", instance=None, session="sess-1", version=3):
    return ClientToolDescriptor(
        tool_name=name,
        server_name=server,
        description=f"client {source} tool",
        arg_names=[],
        required_arg_names=[],
        qualified_tool_id=f"{server}::{source}",
        origin="client_mcp",
        device_id="dev-1",
        session_id=session,
        catalog_version=version,
        tool_instance_id=instance or f"inst-{name}",
        source_tool_name=source,
    )


SERVER_TOOLS = (
    _server("read_file", "files"),
    _server("search", "brave", "brave__search"),
    _server("search", "tavily", "tavily__search"),
    _server("tavily_search", "tavily"),
    _server("write_file", "files"),
)
CLIENT_TOOLS = (
    _client("client__files__read_text", "read_text"),
    _client("client__web__tavily_search", "tavily_search", server="web"),
)


def _snapshot(server=SERVER_TOOLS, client=CLIENT_TOOLS):
    return ToolCatalogSnapshot(tuple(server), tuple(client), GENERATION, "sess-1", 3)


def _resolve(names, **policy):
    return resolve_selection(names, snapshot=_snapshot(), policy=ToolLoadingPolicy(**policy))


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def test_empty_server_allowlist_cannot_resolve_a_tool():
    tool = ToolDescriptor("read_file", "files", "Read a file", [], [], "fp")
    snapshot = ToolCatalogSnapshot((tool,), (), 0, None, None)
    selection = resolve_selection(
        ["read_file"],
        snapshot=snapshot,
        policy=ToolLoadingPolicy(server_allowlist=()),
    )
    assert selection.not_found == ["read_file"]
    assert selection.results == []
    assert selection.server_refs == []


def test_empty_client_allowlist_cannot_resolve_a_client_tool():
    selection = _resolve(["client__files__read_text"], client_allowlist=())

    assert selection.not_found == ["client__files__read_text"]
    assert selection.client_refs == []


def test_unrestricted_policy_resolves_both_origins():
    selection = _resolve(["read_file", "client__files__read_text"])

    assert [ref.get_call_name() for ref in selection.server_refs] == ["read_file"]
    assert [ref.tool_name for ref in selection.client_refs] == ["client__files__read_text"]
    assert [result["tool_name"] for result in selection.results] == [
        "read_file",
        "client__files__read_text",
    ]
    assert all(result["is_loaded"] is False for result in selection.results)


def test_nonempty_allowlist_hides_everything_outside_it():
    selection = _resolve(["brave__search", "read_file"], server_allowlist=("files",))

    assert selection.not_found == ["brave__search"]
    assert [result["tool_name"] for result in selection.results] == ["read_file"]


def test_raw_name_with_two_visible_matches_is_ambiguous_and_resolves_nothing():
    selection = _resolve(["search"])

    assert selection.ambiguous == {"search": ["brave__search", "tavily__search"]}
    assert selection.server_refs == []
    assert selection.results == []


def test_raw_name_with_one_visible_match_resolves_it():
    selection = _resolve(["search"], server_allowlist=("brave",))

    assert [ref.get_call_name() for ref in selection.server_refs] == ["brave__search"]
    assert selection.ambiguous == {}


def test_forbidden_names_and_aliases_never_reach_the_output():
    selection = _resolve(["search", "tavily__search"], server_allowlist=("files",))

    assert selection.not_found == ["search", "tavily__search"]
    payload = json.dumps(asdict(selection), default=str)
    assert "brave" not in payload
    assert "tavily__search tool" not in payload


def test_raw_web_tools_are_excluded_by_raw_public_and_client_source_name():
    aliased = _server("tavily_search", "tavily2", "tavily2__tavily_search")
    snapshot = _snapshot(server=(*SERVER_TOOLS, aliased))

    selection = resolve_selection(
        ["tavily_search", "tavily2__tavily_search", "client__web__tavily_search"],
        snapshot=snapshot,
        policy=ToolLoadingPolicy(),
    )

    assert selection.excluded == [
        "tavily_search",
        "tavily2__tavily_search",
        "client__web__tavily_search",
    ]
    assert selection.server_refs == []
    assert selection.client_refs == []


def test_caller_exclusions_apply_to_public_client_names():
    selection = _resolve(
        ["client__files__read_text"], excluded_tool_names=frozenset({"client__files__read_text"})
    )

    assert selection.excluded == ["client__files__read_text"]


def test_diagnostic_opt_in_makes_raw_web_tools_selectable():
    selection = _resolve(["tavily_search"], allow_raw_web_tools=True)

    assert [ref.tool_name for ref in selection.server_refs] == ["tavily_search"]
    assert selection.excluded == []


def test_a_forbidden_excluded_name_is_not_found_rather_than_excluded():
    selection = _resolve(["tavily_search"], server_allowlist=("files",))

    assert selection.not_found == ["tavily_search"]
    assert selection.excluded == []


def test_duplicate_names_resolve_once():
    selection = _resolve(["read_file", "read_file"])

    assert len(selection.server_refs) == 1
    assert len(selection.results) == 1


def test_exact_public_name_beats_raw_shorthand():
    other = _server("brave__search", "other")
    brave = _server("search", "brave", "brave__search__1a2b3c4d")
    snapshot = _snapshot(server=(other, brave, _server("search", "tavily", "tavily__search")))

    selection = resolve_selection(["brave__search"], snapshot=snapshot, policy=ToolLoadingPolicy())

    assert [(ref.server_name, ref.get_call_name()) for ref in selection.server_refs] == [
        ("other", "brave__search")
    ]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


class _RuntimeTool:
    def __init__(self, name, metadata):
        self.name = name
        self.metadata = metadata


class _Manager:
    def __init__(self, tools):
        self._tool_index = {}
        self._server_tools = {}
        for server, tool in tools:
            tool.metadata = {"server_name": server, "tool_origin": "server_mcp"}
            self._tool_index.setdefault(tool.name, []).append(tool)
            self._server_tools.setdefault(server, []).append(tool)

    def get_server_for_tool(self, tool):
        return tool.metadata["server_name"]


def _client_runtime(name, *, session="sess-1", instance=None):
    return _RuntimeTool(
        name,
        {
            "is_client_tool": True,
            "device_id": "dev-1",
            "user_id": "user-1",
            "session_id": session,
            "catalog_version": 3,
            "tool_instance_id": instance or f"inst-{name}",
        },
    )


@pytest.fixture
def live(monkeypatch):
    """A live server manager and client session matching ``_snapshot``."""
    reset_deferred_tool_state()
    world = SimpleNamespace(
        generation=GENERATION,
        sessions=["sess-1"],
        client_tools=[_client_runtime("client__files__read_text")],
        manager=_Manager(
            [
                ("files", _RuntimeTool("read_file", {})),
                ("files", _RuntimeTool("write_file", {})),
                ("brave", _RuntimeTool("search", {})),
            ]
        ),
    )

    def _session(**_kwargs):
        session_id = world.sessions[0] if len(world.sessions) == 1 else world.sessions.pop(0)
        return SimpleNamespace(session_id=session_id, tool_catalog_version=3)

    async def _manager():
        return world.manager

    monkeypatch.setattr(selection_module, "get_mcp_tools_generation", lambda: world.generation)
    monkeypatch.setattr(selection_module, "get_global_mcp_manager", _manager)
    monkeypatch.setattr(selection_module, "get_active_client_runtime_session", _session)
    monkeypatch.setattr(
        selection_module, "get_client_runtime_tools", lambda **_kwargs: world.client_tools
    )
    monkeypatch.setattr(
        "app.ai.deferred_tool_state.get_mcp_tools_generation", lambda: world.generation
    )
    yield world
    reset_deferred_tool_state()


CTX = ToolContext(conversation_id="conv", user_id="user-1", agent_key="chat", device_id="dev-1")


def _loaded_names():
    state = get_deferred_tool_state()
    servers = [ref.get_call_name() for ref in state.get_loaded("conv", "chat")]
    clients = [
        tool.tool_name
        for tool in state.get_loaded_client_tools(
            "conv", "chat", device_id="dev-1", session_id="sess-1"
        )
    ]
    return sorted([*servers, *clients])


async def _load(names, ctx=CTX, policy=None):
    policy = policy or ToolLoadingPolicy()
    snapshot = _snapshot()
    selection = resolve_selection(names, snapshot=snapshot, policy=policy)
    loaded = await load_selection(selection, snapshot=snapshot, ctx=ctx, policy=policy)
    return selection, loaded


def _result(selection, name):
    return next(result for result in selection.results if result["tool_name"] == name)


@pytest.mark.asyncio
async def test_load_selection_loads_both_origins_and_reports_retained_names(live):
    selection, loaded = await _load(["read_file", "client__files__read_text"])

    assert loaded == {"read_file", "client__files__read_text"}
    assert all(result["is_loaded"] for result in selection.results)
    assert _loaded_names() == ["client__files__read_text", "read_file"]


@pytest.mark.asyncio
async def test_an_aliased_server_tool_loads_under_its_public_name(live):
    selection, loaded = await _load(["brave__search"])

    assert loaded == {"brave__search"}
    assert _loaded_names() == ["brave__search"]


@pytest.mark.asyncio
async def test_missing_conversation_loads_nothing(live):
    ctx = ToolContext(user_id="user-1", agent_key="chat", device_id="dev-1")

    selection, loaded = await _load(["read_file"], ctx=ctx)

    assert loaded == set()
    assert _result(selection, "read_file")["is_loaded"] is False
    assert _result(selection, "read_file")["unavailable_reason"]
    assert _loaded_names() == []


@pytest.mark.asyncio
async def test_capacity_is_checked_for_each_origin_before_either_pool_changes(
    live, monkeypatch
):
    await _load(["write_file"])
    monkeypatch.setattr(settings, "mcp_tool_search_max_loaded_tools_per_conversation", 1)

    with pytest.raises(ValueError):
        await _load(["read_file", "brave__search", "client__files__read_text"])

    assert _loaded_names() == ["write_file"]


@pytest.mark.asyncio
async def test_a_republished_server_catalog_leaves_server_results_unloaded(live):
    live.generation = GENERATION + 1

    selection, loaded = await _load(["read_file", "client__files__read_text"])

    assert loaded == {"client__files__read_text"}
    assert _result(selection, "read_file")["unavailable_reason"]


@pytest.mark.asyncio
async def test_a_reconnected_client_leaves_client_results_unloaded(live):
    live.sessions[:] = ["sess-2"]

    selection, loaded = await _load(["read_file", "client__files__read_text"])

    assert loaded == {"read_file"}
    assert _result(selection, "client__files__read_text")["unavailable_reason"]


@pytest.mark.asyncio
async def test_a_wrong_runtime_instance_is_not_loaded(live):
    live.client_tools[:] = [_client_runtime("client__files__read_text", instance="inst-new")]

    selection, loaded = await _load(["client__files__read_text"])

    assert loaded == set()
    assert _result(selection, "client__files__read_text")["unavailable_reason"]
    assert _loaded_names() == []


@pytest.mark.asyncio
async def test_a_session_change_during_loading_reports_the_client_tool_unloaded(live):
    live.sessions[:] = ["sess-1", "sess-2"]

    selection, loaded = await _load(["client__files__read_text"])

    assert loaded == set()
    assert _result(selection, "client__files__read_text")["is_loaded"] is False


@pytest.mark.asyncio
async def test_a_server_tool_without_a_runtime_counterpart_is_not_loaded(live):
    live.manager = _Manager([("files", _RuntimeTool("read_file", {}))])

    selection, loaded = await _load(["brave__search", "read_file"])

    assert loaded == {"read_file"}
    assert _result(selection, "brave__search")["unavailable_reason"]


@pytest.mark.asyncio
async def test_no_device_leaves_client_tools_unavailable_but_loads_server_tools(live):
    ctx = ToolContext(conversation_id="conv", user_id="user-1", agent_key="chat")

    selection, loaded = await _load(["read_file", "client__files__read_text"], ctx=ctx)

    assert loaded == {"read_file"}
    assert _result(selection, "client__files__read_text")["unavailable_reason"]


# ---------------------------------------------------------------------------
# Snapshot acquisition
# ---------------------------------------------------------------------------


class _InfoManager:
    def __init__(self, tools):
        self.tools = [
            {"name": name, "server_name": server, "description": f"{server} {name}"}
            for server, name in tools
        ]

    async def get_all_tools_info(self):
        return list(self.tools)

    def get_servers_status(self):
        return {}


@pytest.fixture
def server_catalog(monkeypatch):
    manager = _InfoManager([("files", "read_file"), ("brave", "search")])

    async def _manager():
        return manager

    monkeypatch.setattr(catalog_module, "_catalog_instance", None)
    monkeypatch.setattr(catalog_module, "get_mcp_tools_generation", lambda: GENERATION)
    monkeypatch.setattr(selection_module, "get_global_mcp_manager", _manager)
    return manager


@pytest.mark.asyncio
async def test_acquire_applies_none_empty_and_nonempty_server_allowlists(server_catalog):
    ctx = ToolContext(conversation_id="conv", agent_key="chat")

    unrestricted = await acquire_tool_catalog_snapshot(ctx=ctx, policy=ToolLoadingPolicy())
    empty = await acquire_tool_catalog_snapshot(
        ctx=ctx, policy=ToolLoadingPolicy(server_allowlist=())
    )
    scoped = await acquire_tool_catalog_snapshot(
        ctx=ctx, policy=ToolLoadingPolicy(server_allowlist=("brave",))
    )

    assert sorted(tool.tool_name for tool in unrestricted.server_tools) == ["read_file", "search"]
    assert unrestricted.server_generation == GENERATION
    assert empty.server_tools == ()
    assert [tool.server_name for tool in scoped.server_tools] == ["brave"]


@pytest.mark.asyncio
async def test_acquire_respects_client_only_scope_without_a_device(server_catalog):
    ctx = ToolContext(conversation_id="conv", agent_key="chat", tool_scope="client_only")

    snapshot = await acquire_tool_catalog_snapshot(ctx=ctx, policy=ToolLoadingPolicy())

    assert snapshot.server_tools == ()
    assert snapshot.client_tools == ()


@pytest.mark.asyncio
async def test_a_catalog_failure_yields_an_empty_origin(monkeypatch):
    async def _broken():
        raise RuntimeError("manager down")

    monkeypatch.setattr(selection_module, "get_global_mcp_manager", _broken)
    ctx = ToolContext(conversation_id="conv", agent_key="chat")

    snapshot = await acquire_tool_catalog_snapshot(ctx=ctx, policy=ToolLoadingPolicy())

    assert snapshot.server_tools == ()
