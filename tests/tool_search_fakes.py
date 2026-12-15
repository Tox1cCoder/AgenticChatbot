"""Fake catalogs and a live runtime for exercising tool_search end to end.

Discovery reads catalogs through ``tool_search_tool`` and loads through
``tool_selection``; :func:`install_search_world` patches both seams so a test
supplies only descriptors and gets real ranking, real deferred state, and the
real shared loader.
"""

from __future__ import annotations

from types import SimpleNamespace

import app.ai.tool_search_tool as search_module
import app.ai.tool_selection as selection_module
from app.ai.deferred_tool_state import get_deferred_tool_state, reset_deferred_tool_state
from app.ai.tool_context import ToolContext

GENERATION = 7


class FakeServerCatalog:
    def __init__(self, tools=(), *, descriptions=None, aliases=None):
        self.tools = list(tools)
        self.descriptions = dict(descriptions or {})
        self.aliases = dict(aliases or {})
        self.generation = GENERATION

    def list_all(self):
        return list(self.tools)

    def resolve_server_name(self, name):
        if name in self.aliases:
            return self.aliases[name]
        return {tool.server_name.lower(): tool.server_name for tool in self.tools}.get(
            str(name).lower()
        )

    def server_description(self, name):
        return self.descriptions.get(name, "")


class FakeClientCatalog:
    def __init__(self, tools=(), *, session_id="session-7", catalog_version=7):
        self.tools = list(tools)
        self.session_id = session_id
        self.catalog_version = catalog_version

    @property
    def tool_count(self):
        return len(self.tools)

    def list_all(self):
        return list(self.tools)

    def resolve_server_name(self, name):
        return {tool.server_name.lower(): tool.server_name for tool in self.tools}.get(
            str(name).lower()
        )


class _RuntimeTool:
    def __init__(self, name, metadata):
        self.name = name
        self.metadata = metadata


class _Manager:
    def __init__(self, server_tools):
        self._tool_index = {}
        self._server_tools = {}
        for descriptor in server_tools:
            tool = _RuntimeTool(
                descriptor.tool_name,
                {"server_name": descriptor.server_name, "tool_origin": "server_mcp"},
            )
            self._tool_index.setdefault(tool.name, []).append(tool)
            self._server_tools.setdefault(descriptor.server_name, []).append(tool)

    def get_server_for_tool(self, tool):
        return tool.metadata["server_name"]


def install_search_world(
    monkeypatch,
    *,
    server=None,
    client=None,
    ctx=None,
):
    """Serve ``server``/``client`` catalogs to tool_search and its loader.

    Every catalog tool has a live runtime counterpart, so loading succeeds
    unless a test removes one. Returns a namespace with the deferred state.
    """
    reset_deferred_tool_state()
    server = server or FakeServerCatalog()
    ctx = ctx or ToolContext(conversation_id="conversation-1", user_id="user-1", agent_key="chat")
    manager = _Manager(server.list_all())

    async def _manager():
        return manager

    async def _server_catalog(_manager):
        return server

    def _client_catalog(_device_id, _user_id):
        return client if client is not None else FakeClientCatalog()

    def _session(**_kwargs):
        if client is None:
            return None
        return SimpleNamespace(
            session_id=client.session_id, tool_catalog_version=client.catalog_version
        )

    def _client_runtime(**_kwargs):
        return [
            _RuntimeTool(
                tool.tool_name,
                {"session_id": tool.session_id, "tool_instance_id": tool.tool_instance_id},
            )
            for tool in (client.list_all() if client is not None else [])
        ]

    for module in (search_module, selection_module):
        monkeypatch.setattr(module, "get_global_mcp_manager", _manager)
        monkeypatch.setattr(module, "get_tool_catalog", _server_catalog)
        monkeypatch.setattr(module, "get_client_tool_catalog", _client_catalog)
    monkeypatch.setattr(search_module, "get_tool_context", lambda: ctx)
    monkeypatch.setattr(selection_module, "get_mcp_tools_generation", lambda: GENERATION)
    monkeypatch.setattr("app.ai.deferred_tool_state.get_mcp_tools_generation", lambda: GENERATION)
    monkeypatch.setattr(selection_module, "get_active_client_runtime_session", _session)
    monkeypatch.setattr(selection_module, "get_client_runtime_tools", _client_runtime)
    return SimpleNamespace(state=get_deferred_tool_state(), ctx=ctx, manager=manager)


def loaded_names(world):
    ctx = world.ctx
    return sorted(
        world.state.get_all_loaded_tool_names(
            ctx.conversation_id,
            ctx.agent_key,
            device_id=ctx.device_id,
            session_id="session-7" if ctx.device_id else None,
            user_id=ctx.user_id,
        )
    )
