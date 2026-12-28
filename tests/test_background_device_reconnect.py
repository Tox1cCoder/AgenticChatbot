"""Tools a background turn found on a device, after the device connects again.

A reconnect gives every tool of the device a new capability id. The turn asked for
the tool by its server and name, and that is what it is looked up by.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.ai.client_tool_catalog import get_client_tool_catalog, reset_all_client_catalogs
from app.ai.deferred_tool_state import get_deferred_tool_state, reset_deferred_tool_state
from app.ai.workflow.background_tools import BackgroundToolGate, LoadedToolsMiddleware
from app.ai.workflow.middleware import SpecialistToolScope
from app.core.config import settings
from app.services import client_runtime_store
from tests.background_effects_support import NO_APPROVAL, Device, device_tool

SAVE = "client__files__save_file"


async def _nothing():
    return None


@pytest.fixture
async def device(monkeypatch):
    opened = Device(uuid4(), device_tool("save_file"), device_tool("delete_all"))
    monkeypatch.setattr(settings, "enable_client_runtime_bridge", True)
    monkeypatch.setattr(client_runtime_store, "_store", opened.store)
    monkeypatch.setattr("app.ai.mcp_registry.get_global_mcp_manager", _nothing)
    reset_all_client_catalogs()
    reset_deferred_tool_state()
    await opened.connect()
    yield opened
    reset_all_client_catalogs()
    reset_deferred_tool_state()


def _scope(device: Device, **values) -> SpecialistToolScope:
    defaults = {
        "agent": None,
        "agent_key": "chat",
        "conversation_id": "conversation",
        "user_id": str(device.owner_id),
        "device_id": str(device.id),
    }
    return SpecialistToolScope(**{**defaults, **values})


def _search(scope: SpecialistToolScope, *names: str) -> None:
    """What ``tool_search`` does when the model asks for these tools."""
    catalog = get_client_tool_catalog(scope.device_id, scope.user_id)
    session = scope.device_session()
    get_deferred_tool_state().autoload_client_tools(
        conversation_id=scope.conversation_id,
        agent_key=scope.agent_key,
        references=[catalog.get_tool(name) for name in names],
        device_id=scope.device_id,
        session_id=session.session_id,
        user_id=scope.user_id,
    )


def _loaded(scope: SpecialistToolScope) -> list[tuple[str, str]]:
    entries = scope.loaded_tools()["client_tools"]
    return [(entry["tool_name"], entry["session_id"]) for entry in entries]


def _gate(scope: SpecialistToolScope) -> BackgroundToolGate:
    async def bound():
        return []

    return BackgroundToolGate(
        scope=scope, tool_factory=bound, hitl_policy=NO_APPROVAL, mcp_manager=_nothing
    )


async def _step(scope: SpecialistToolScope, state: dict) -> dict:
    return await LoadedToolsMiddleware(scope=scope).abefore_model(state)


async def test_a_found_tool_follows_its_device_to_the_new_connection(device):
    first = _scope(device)
    _search(first, SAVE)
    state = await _step(first, {})
    await device.connect()

    later = _scope(device)
    later.restore_loaded_tools(state)

    assert _loaded(later) == [(SAVE, "session-2")]


async def test_it_follows_within_the_same_process_too(device):
    scope = _scope(device)
    _search(scope, SAVE)
    state = await _step(scope, {})
    scope.restore_loaded_tools(state)
    await device.connect()

    scope.restore_loaded_tools(state)

    assert _loaded(scope) == [(SAVE, "session-2")]


async def test_a_tool_of_another_server_does_not_take_its_name(device):
    scope = _scope(device)
    _search(scope, SAVE)
    state = await _step(scope, {})
    state["loaded_tools"]["client_tools"][0]["server_name"] = "elsewhere"
    await device.connect()

    later = _scope(device)
    later.restore_loaded_tools(state)

    assert _loaded(later) == []


async def test_a_tool_the_device_no_longer_has_is_not_made_up(device):
    scope = _scope(device)
    _search(scope, SAVE)
    state = await _step(scope, {})
    device.catalog = {"tools": [device_tool("delete_all")]}
    await device.connect()

    later = _scope(device)
    later.restore_loaded_tools(state)

    assert _loaded(later) == []


async def test_a_tool_found_on_one_device_is_not_loaded_on_another(device):
    scope = _scope(device)
    _search(scope, SAVE)
    state = await _step(scope, {})
    state["loaded_tools"]["client_tools"][0]["device_id"] = str(uuid4())
    await device.connect()

    later = _scope(device)
    later.restore_loaded_tools(state)

    assert _loaded(later) == []


async def test_what_was_found_is_remembered_while_the_device_is_away(device):
    scope = _scope(device)
    _search(scope, SAVE)
    state = await _step(scope, {})
    await device.disconnect()
    state = await _step(scope, state)
    await device.connect()

    later = _scope(device)
    later.restore_loaded_tools(state)

    assert _loaded(later) == [(SAVE, "session-2")]


async def test_a_call_waits_for_the_tools_of_a_device_that_just_connected(device, monkeypatch):
    """The socket opens before the sidecar has reported what it can do."""
    scope = _scope(device)
    _search(scope, SAVE)
    state = await _step(scope, {})
    await device.disconnect()
    device.catalog = None
    await device.connect()
    waits: list[float] = []

    async def reported(seconds: float) -> None:
        waits.append(seconds)
        await device.report(device_tool("save_file"))

    monkeypatch.setattr("app.ai.workflow.background_tools.asyncio.sleep", reported)

    assert await _gate(scope).prepare(state, {"name": SAVE, "args": {}, "id": "call-1"}) is None

    assert len(waits) == 1
    assert _loaded(scope) == [(SAVE, "session-2")]


async def test_a_device_that_never_reports_its_tools_does_not_pause_the_turn(device, monkeypatch):
    """Reconnecting is what a pause would ask for, and the device is connected."""
    device.catalog = None
    await device.connect()
    monkeypatch.setattr("app.ai.workflow.background_tools._DEVICE_GRACE_SECONDS", 0)

    assert await _gate(_scope(device)).prepare({}, {"name": SAVE, "args": {}, "id": "1"}) is None


async def test_tools_reported_after_the_connection_was_seen_are_still_followed(device):
    scope = _scope(device)
    _search(scope, SAVE)
    state = await _step(scope, {})
    device.catalog = None
    await device.connect()
    scope.restore_loaded_tools(state)
    await device.report(device_tool("save_file"))

    scope.restore_loaded_tools(state)

    assert _loaded(scope) == [(SAVE, "session-2")]


async def test_the_execution_map_is_made_anew_once_for_a_connection(device):
    """Calls of one connection share a map, into which a search puts what it finds."""
    scope = _scope(device)
    _search(scope, SAVE)
    state = await _step(scope, {})
    before = await scope.tool_map()
    await device.connect()

    scope.restore_loaded_tools(state)
    after = await scope.tool_map()
    scope.restore_loaded_tools(state)

    assert after is not before
    assert await scope.tool_map() is after
