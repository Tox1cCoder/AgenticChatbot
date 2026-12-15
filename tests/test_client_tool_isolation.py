from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from app.ai.agents.base_agent import BaseAgent
from app.ai.client_runtime_tools import _CLIENT_TOOL_CACHE, get_client_runtime_tools
from app.ai.client_tool_catalog import get_client_tool_catalog, reset_all_client_catalogs
from app.ai.deferred_tool_state import get_deferred_tool_state, reset_deferred_tool_state
from app.ai.graph import MultiAgentWorkflow
from app.ai.mcp_tool_catalog import ToolReference
from app.ai.schemas import AgentType
from app.core.config import settings
from app.core.exceptions.http import CustomHTTPException
from app.models.hitl_interrupt import HITLInterruptStatus
from app.schemas.runtime_protocol import ToolDispatchRequest
from app.services import client_runtime_store as runtime_store_module
from app.services.client_device_service import ClientDeviceService
from app.services.client_runtime_store import (
    DeviceSessionRecord,
    InMemoryClientRuntimeStore,
    reset_client_runtime_store,
)
from app.services.message_service import MessageService


class _BindingTestAgent(BaseAgent):
    def _init_gemini(self) -> None:
        self.gemini_client = None
        self.langchain_model = None

    @property
    def agent_type(self) -> AgentType:
        return AgentType.CHAT

    @property
    def agent_id(self) -> str:
        return "binding-test"

    def _get_base_system_prompt(self) -> str:
        return "binding-test"


@pytest.mark.asyncio
async def test_client_runtime_tools_are_scoped_per_user_and_device():
    reset_client_runtime_store()
    _CLIENT_TOOL_CACHE.clear()
    reset_all_client_catalogs()

    store = InMemoryClientRuntimeStore()
    runtime_store_module._store = store

    user_a = uuid4()
    user_b = uuid4()
    device_a = uuid4()
    device_b = uuid4()

    await store.put_session(
        DeviceSessionRecord(
            device_id=device_a,
            session_id="session-a",
            user_id=user_a,
            tool_catalog={
                "tools": [
                    {
                        "name": "start_process",
                        "origin": "mcp",
                        "server_name": "desktop_commander",
                        "qualified_id": "desktop_commander::start_process",
                        "input_schema": {"type": "object", "properties": {}},
                    }
                ]
            },
            tool_catalog_version=1,
        )
    )
    await store.put_session(
        DeviceSessionRecord(
            device_id=device_b,
            session_id="session-b",
            user_id=user_b,
            tool_catalog={
                "tools": [
                    {
                        "name": "get_current_time",
                        "origin": "mcp",
                        "server_name": "time_server",
                        "qualified_id": "time_server::get_current_time",
                        "input_schema": {"type": "object", "properties": {}},
                    }
                ]
            },
            tool_catalog_version=1,
        )
    )

    try:
        tools_a = get_client_runtime_tools(user_id=str(user_a), device_id=str(device_a))
        tools_b = get_client_runtime_tools(user_id=str(user_b), device_id=str(device_b))
        wrong_user_tools = get_client_runtime_tools(user_id=str(user_a), device_id=str(device_b))

        assert [tool.name for tool in tools_a] == ["client__desktop_commander__start_process"]
        assert [tool.name for tool in tools_b] == ["client__time_server__get_current_time"]
        assert wrong_user_tools == []
        assert tools_a[0].metadata["session_id"] == "session-a"
        assert tools_a[0].metadata["catalog_version"] == 1
        assert tools_a[0].metadata["tool_instance_id"]
    finally:
        _CLIENT_TOOL_CACHE.clear()
        reset_all_client_catalogs()
        reset_client_runtime_store()


def test_a_disconnected_device_leaves_no_cached_catalog(monkeypatch):
    """One entry per device that ever connected used to live until restart."""
    import app.ai.client_tool_catalog as catalog_module

    reset_all_client_catalogs()
    user_id, device_id = str(uuid4()), str(uuid4())
    session = SimpleNamespace(
        user_id=user_id,
        session_id="session-a",
        tool_catalog_version=1,
        tool_catalog={
            "tools": [
                {
                    "name": "start_process",
                    "origin": "mcp",
                    "server_name": "desktop_commander",
                    "qualified_id": "desktop_commander::start_process",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ]
        },
    )
    live = {"session": session}
    monkeypatch.setattr(
        ClientDeviceService, "lookup_active_session", lambda _device: live["session"]
    )
    try:
        connected = get_client_tool_catalog(device_id, user_id)
        assert connected.tool_count == 1
        assert len(catalog_module._client_catalogs) == 1

        live["session"] = None
        disconnected = get_client_tool_catalog(device_id, user_id)

        assert disconnected.tool_count == 0
        assert catalog_module._client_catalogs == {}
    finally:
        reset_all_client_catalogs()


@pytest.mark.asyncio
async def test_client_runtime_tools_ignore_non_mcp_catalog_entries():
    reset_client_runtime_store()
    _CLIENT_TOOL_CACHE.clear()
    reset_all_client_catalogs()

    store = InMemoryClientRuntimeStore()
    runtime_store_module._store = store

    user_id = uuid4()
    device_id = uuid4()

    await store.put_session(
        DeviceSessionRecord(
            device_id=device_id,
            session_id="session-mixed",
            user_id=user_id,
            tool_catalog={
                "tools": [
                    {
                        "name": "start_process",
                        "origin": "mcp",
                        "server_name": "desktop_commander",
                        "qualified_id": "desktop_commander::start_process",
                        "input_schema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "filesystem_read_text",
                        "origin": "native",
                        "qualified_id": "native::filesystem_read_text",
                        "input_schema": {"type": "object", "properties": {}},
                    },
                ]
            },
            tool_catalog_version=2,
        )
    )

    try:
        runtime_tools = get_client_runtime_tools(user_id=str(user_id), device_id=str(device_id))
        search_catalog = get_client_tool_catalog(str(device_id), str(user_id))

        assert [tool.name for tool in runtime_tools] == ["client__desktop_commander__start_process"]
        assert [tool.tool_name for tool in search_catalog.list_all()] == [
            "client__desktop_commander__start_process"
        ]
    finally:
        _CLIENT_TOOL_CACHE.clear()
        reset_all_client_catalogs()
        reset_client_runtime_store()


def test_deferred_binding_only_includes_loaded_client_tools(monkeypatch):
    agent = _BindingTestAgent(agent_config_key="chat")

    server_tool = SimpleNamespace(name="tool_search")
    loaded_client_tool = SimpleNamespace(
        name="client__time_server__get_current_time",
        metadata={"tool_instance_id": "inst-time", "catalog_version": 3},
    )
    unloaded_client_tool = SimpleNamespace(
        name="client__desktop_commander__start_process",
        metadata={"tool_instance_id": "inst-dc", "catalog_version": 3},
    )

    monkeypatch.setattr(
        "app.ai.agents.base_agent.should_use_deferred_loading",
        lambda _agent_key: True,
    )
    monkeypatch.setattr(
        "app.ai.agents.base_agent.build_deferred_tool_list",
        lambda **kwargs: [server_tool],
    )
    monkeypatch.setattr(
        agent,
        "_get_client_runtime_tools",
        lambda **kwargs: [loaded_client_tool, unloaded_client_tool],
    )
    monkeypatch.setattr(
        "app.ai.agents.base_agent.get_active_client_runtime_session",
        lambda **kwargs: SimpleNamespace(session_id="session-a"),
    )

    class _DeferredStateStub:
        def get_loaded_client_tools(
            self,
            conversation_id: str,
            agent_key: str,
            device_id=None,
            session_id=None,
            user_id=None,
        ):
            assert session_id == "session-a"
            assert user_id == "user-1"
            all_tools = [
                SimpleNamespace(
                    tool_name="client__time_server__get_current_time",
                    device_id="device-a",
                    tool_instance_id="inst-time",
                    catalog_version=3,
                ),
                SimpleNamespace(
                    tool_name="client__desktop_commander__start_process",
                    device_id="device-b",
                    tool_instance_id="inst-dc",
                    catalog_version=3,
                ),
            ]
            if device_id:
                return [t for t in all_tools if t.device_id == str(device_id)]
            return all_tools

    monkeypatch.setattr(
        "app.ai.deferred_tool_state.get_deferred_tool_state",
        lambda: _DeferredStateStub(),
    )

    tools = agent._get_tools_for_binding(
        conversation_id="conversation-1",
        user_id="user-1",
        device_id="device-a",
    )

    assert [tool.name for tool in tools] == [
        "tool_search",
        "client__time_server__get_current_time",
    ]


def test_interrupt_resume_rejects_device_mismatch():
    conversation_id = uuid4()
    user_id = uuid4()
    interrupt_device_id = uuid4()

    interrupt_record = SimpleNamespace(
        conversation_id=conversation_id,
        thread_id="thread-1",
        device_id=interrupt_device_id,
        status=HITLInterruptStatus.PENDING,
        expires_at=datetime.now(UTC) + timedelta(minutes=5),
    )

    service = MessageService(
        message_repository=SimpleNamespace(),
        conversation_validation_utils=SimpleNamespace(
            validate_conversation_access=lambda *_args, **_kwargs: None
        ),
        message_validation_utils=SimpleNamespace(),
        ai_service=SimpleNamespace(),
        hitl_interrupt_repository=SimpleNamespace(
            get_by_id=lambda _interrupt_id: interrupt_record,
            try_transition_to_resolving=lambda **_kwargs: True,
        ),
    )

    with pytest.raises(CustomHTTPException) as exc_info:
        service._validate_and_claim_interrupt_resume(
            thread_id="thread-1",
            conversation_id=conversation_id,
            user_id=user_id,
            interrupt_id="interrupt-1",
            device_id=uuid4(),
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.error_code == "INTERRUPT_DEVICE_MISMATCH"


def test_interrupt_resume_rejects_failed_continuation_before_resolved_branch():
    conversation_id = uuid4()
    user_id = uuid4()
    interrupt_record = SimpleNamespace(
        conversation_id=conversation_id,
        thread_id="thread-1",
        device_id=None,
        status=HITLInterruptStatus.FAILED,
        expires_at=datetime.now(UTC) + timedelta(minutes=5),
    )

    service = MessageService(
        message_repository=SimpleNamespace(),
        conversation_validation_utils=SimpleNamespace(
            validate_conversation_access=lambda *_args, **_kwargs: None
        ),
        message_validation_utils=SimpleNamespace(),
        ai_service=SimpleNamespace(),
        hitl_interrupt_repository=SimpleNamespace(
            get_by_id=lambda _interrupt_id: interrupt_record,
            try_transition_to_resolving=lambda **_kwargs: True,
        ),
    )

    with pytest.raises(CustomHTTPException) as exc_info:
        service._validate_and_claim_interrupt_resume(
            thread_id="thread-1",
            conversation_id=conversation_id,
            user_id=user_id,
            interrupt_id="interrupt-1",
            device_id=None,
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.error_code == "INTERRUPT_FAILED"


@pytest.mark.asyncio
async def test_refresh_tool_map_after_search_uses_active_session_scope(monkeypatch):
    from app.ai.tool_execution import _refresh_tool_map_after_search

    state_calls = []
    device_id = str(uuid4())

    class _DeferredStateStub:
        def get_loaded_client_tools(
            self,
            conversation_id,
            agent_key,
            device_id=None,
            session_id=None,
            user_id=None,
        ):
            state_calls.append(
                {
                    "conversation_id": conversation_id,
                    "agent_key": agent_key,
                    "device_id": device_id,
                    "session_id": session_id,
                    "user_id": user_id,
                }
            )
            return [
                SimpleNamespace(
                    tool_name="client__time_server__get_current_time",
                    tool_instance_id="inst-time",
                    catalog_version=3,
                )
            ]

    async def _get_global_mcp_manager():
        return None

    monkeypatch.setattr(
        "app.ai.mcp_registry.get_global_mcp_manager",
        _get_global_mcp_manager,
    )
    monkeypatch.setattr(
        "app.ai.deferred_tool_binding.get_deferred_tools_for_binding",
        lambda **kwargs: [],
    )
    monkeypatch.setattr(
        "app.ai.deferred_tool_state.get_deferred_tool_state",
        lambda: _DeferredStateStub(),
    )
    monkeypatch.setattr(
        "app.ai.tool_execution.get_active_client_runtime_session",
        lambda **kwargs: SimpleNamespace(session_id="session-a"),
    )
    monkeypatch.setattr(
        "app.ai.tool_execution.get_client_runtime_tools",
        lambda **kwargs: [
            SimpleNamespace(
                name="client__time_server__get_current_time",
                metadata={"tool_instance_id": "inst-time", "catalog_version": 3},
            )
        ],
    )

    tool_map = {}
    await _refresh_tool_map_after_search(
        tool_map=tool_map,
        agent=SimpleNamespace(agent_config_key="chat"),
        conversation_id="conversation-1",
        user_id="user-1",
        device_id=device_id,
    )

    assert state_calls == [
        {
            "conversation_id": "conversation-1",
            "agent_key": "chat",
            "device_id": device_id,
            "session_id": "session-a",
            "user_id": "user-1",
        }
    ]
    assert "client__time_server__get_current_time" in tool_map


@pytest.mark.asyncio
async def test_cleanup_stale_sessions_fails_pending_requests_without_waiting_for_timeout():
    store = InMemoryClientRuntimeStore()
    stale_session = DeviceSessionRecord(
        device_id=uuid4(),
        session_id="stale-session",
        user_id=uuid4(),
        last_heartbeat=datetime.now(UTC)
        - timedelta(seconds=settings.client_runtime_heartbeat_interval_seconds * 3),
    )
    await store.put_session(stale_session)

    dispatch_task = asyncio.create_task(
        store.dispatch_request(
            stale_session,
            ToolDispatchRequest(
                request_id="req-1",
                tool_name="start_process",
                qualified_tool_id="desktop_commander::start_process",
                arguments={"command": "echo hi"},
                timeout_seconds=5,
            ),
            timeout_seconds=5,
        )
    )

    await asyncio.sleep(0)
    cleaned_count = await store.cleanup_stale_sessions()
    result = await dispatch_task

    assert cleaned_count == 1
    assert result["success"] is False
    assert result["error_context"]["code"] == "DEVICE_DISCONNECTED"


@pytest.mark.asyncio
async def test_device_cleanup_still_updates_db_when_runtime_store_fails(monkeypatch):
    class _ExplodingStore:
        async def cleanup_stale_sessions(self) -> int:
            raise RuntimeError("MISCONF")

    monkeypatch.setattr(
        "app.services.client_device_service.get_client_runtime_store",
        lambda: _ExplodingStore(),
    )

    service = ClientDeviceService.__new__(ClientDeviceService)
    service.session = None
    service.repository = SimpleNamespace(mark_stale_devices_offline=lambda _timeout_seconds: 2)

    cleaned_count = await service.cleanup_stale_sessions()

    assert cleaned_count == 2


@pytest.mark.asyncio
async def test_deferred_tool_snapshot_round_trip_restores_aliases_and_client_scope():
    reset_client_runtime_store()
    reset_deferred_tool_state()
    _CLIENT_TOOL_CACHE.clear()
    reset_all_client_catalogs()

    store = InMemoryClientRuntimeStore()
    runtime_store_module._store = store

    user_id = uuid4()
    device_id = uuid4()

    await store.put_session(
        DeviceSessionRecord(
            device_id=device_id,
            session_id="session-a",
            user_id=user_id,
            tool_catalog={
                "tools": [
                    {
                        "name": "start_process",
                        "origin": "mcp",
                        "server_name": "desktop_commander",
                        "qualified_id": "desktop_commander::start_process",
                        "tool_instance_id": "instance-123",
                        "input_schema": {"type": "object", "properties": {}},
                    }
                ]
            },
            tool_catalog_version=2,
        )
    )

    try:
        deferred_state = get_deferred_tool_state()
        deferred_state.autoload(
            conversation_id="conversation-1",
            agent_key="chat",
            references=[
                ToolReference(
                    tool_name="search",
                    server_name="brave",
                    call_name="brave__search",
                )
            ],
        )
        deferred_state.autoload_client_tools(
            conversation_id="conversation-1",
            agent_key="chat",
            references=[
                SimpleNamespace(
                    tool_name="client__desktop_commander__start_process",
                    server_name="desktop_commander",
                    device_id=str(device_id),
                    session_id="session-a",
                    catalog_version=2,
                    tool_instance_id="instance-123",
                )
            ],
            device_id=str(device_id),
            session_id="session-a",
            user_id=str(user_id),
        )

        snapshot = deferred_state.snapshot(
            conversation_id="conversation-1",
            agent_key="chat",
            device_id=str(device_id),
            session_id="session-a",
        )

        reset_deferred_tool_state()

        restored = get_deferred_tool_state().restore(
            conversation_id="conversation-1",
            agent_key="chat",
            snapshot=snapshot,
            device_id=str(device_id),
            session_id="session-a",
            user_id=str(user_id),
        )

        assert restored == {"server_tools": 1, "client_tools": 1}
        loaded_server_refs = get_deferred_tool_state().get_loaded("conversation-1", "chat")
        assert [ref.call_name for ref in loaded_server_refs] == ["brave__search"]
        assert (
            get_deferred_tool_state().get_server_for_loaded_tool(
                "conversation-1",
                "chat",
                "brave__search",
            )
            == "brave"
        )
        assert get_deferred_tool_state().get_all_loaded_tool_names(
            "conversation-1",
            "chat",
            device_id=str(device_id),
            session_id="session-a",
        ) == ["brave__search", "client__desktop_commander__start_process"]
    finally:
        reset_deferred_tool_state()
        _CLIENT_TOOL_CACHE.clear()
        reset_all_client_catalogs()
        reset_client_runtime_store()


@pytest.mark.asyncio
async def test_deferred_snapshot_persists_to_state_context_and_rehydrates():
    reset_client_runtime_store()
    reset_deferred_tool_state()
    _CLIENT_TOOL_CACHE.clear()
    reset_all_client_catalogs()

    store = InMemoryClientRuntimeStore()
    runtime_store_module._store = store

    user_id = uuid4()
    device_id = uuid4()

    await store.put_session(
        DeviceSessionRecord(
            device_id=device_id,
            session_id="session-a",
            user_id=user_id,
            tool_catalog={
                "tools": [
                    {
                        "name": "start_process",
                        "origin": "mcp",
                        "server_name": "desktop_commander",
                        "qualified_id": "desktop_commander::start_process",
                        "tool_instance_id": "instance-123",
                        "input_schema": {"type": "object", "properties": {}},
                    }
                ]
            },
            tool_catalog_version=2,
        )
    )

    workflow = MultiAgentWorkflow.__new__(MultiAgentWorkflow)
    agent = SimpleNamespace(agent_config_key="chat", agent_id="chat_agent")
    state = {
        "conversation_id": "conversation-1",
        "user_id": str(user_id),
        "device_id": str(device_id),
        "context": {},
    }

    # What a tool_search call loads during the subgraph run.
    deferred_state = get_deferred_tool_state()
    deferred_state.autoload(
        conversation_id="conversation-1",
        agent_key="chat",
        references=[
            ToolReference(
                tool_name="search",
                server_name="brave",
                call_name="brave__search",
            )
        ],
    )
    deferred_state.autoload_client_tools(
        conversation_id="conversation-1",
        agent_key="chat",
        references=[
            SimpleNamespace(
                tool_name="client__desktop_commander__start_process",
                server_name="desktop_commander",
                device_id=str(device_id),
                session_id="session-a",
                catalog_version=2,
                tool_instance_id="instance-123",
            )
        ],
        device_id=str(device_id),
        session_id="session-a",
        user_id=str(user_id),
    )

    workflow._persist_deferred_tool_snapshot_to_state(state, agent=agent)

    snapshot = state["context"]["deferred_tool_snapshot"]
    assert [tool["call_name"] for tool in snapshot["server_tools"]] == ["brave__search"]
    assert [tool["tool_name"] for tool in snapshot["client_tools"]] == [
        "client__desktop_commander__start_process"
    ]

    reset_deferred_tool_state()

    restored = workflow._hydrate_deferred_tool_snapshot_from_state(
        state,
        agent=agent,
    )

    assert restored is True
    loaded_server_refs = get_deferred_tool_state().get_loaded("conversation-1", "chat")
    assert [ref.call_name for ref in loaded_server_refs] == ["brave__search"]
    assert get_deferred_tool_state().get_all_loaded_tool_names(
        "conversation-1",
        "chat",
        device_id=str(device_id),
        session_id="session-a",
    ) == ["brave__search", "client__desktop_commander__start_process"]


def test_deferred_binding_exposes_alias_name_for_ambiguous_server_tool(monkeypatch):
    from app.ai.deferred_tool_binding import get_deferred_tools_for_binding
    from app.ai.deferred_tool_state import get_deferred_tool_state, reset_deferred_tool_state
    from app.ai.mcp_tool_catalog import ToolReference

    reset_deferred_tool_state()

    brave_tool = SimpleNamespace(name="search", description="Brave search")
    tavily_tool = SimpleNamespace(name="search", description="Tavily search")

    class FakeManager:
        _tool_index = {"search": [tavily_tool, brave_tool]}
        _server_tools = {"tavily": [tavily_tool], "brave": [brave_tool]}

        def get_server_for_tool(self, tool):
            return "brave" if tool is brave_tool else "tavily"

    try:
        get_deferred_tool_state().autoload(
            "conv-1",
            "chat",
            [ToolReference(tool_name="search", server_name="brave", call_name="brave__search")],
        )

        tools = get_deferred_tools_for_binding("conv-1", "chat", FakeManager(), [])

        assert [tool.name for tool in tools] == ["brave__search"]
    finally:
        reset_deferred_tool_state()


@pytest.mark.asyncio
async def test_refresh_tool_map_uses_tool_state_key_for_custom_agent(monkeypatch):
    from types import SimpleNamespace

    from app.ai.deferred_tool_state import get_deferred_tool_state, reset_deferred_tool_state
    from app.ai.mcp_tool_catalog import ToolReference
    from app.ai.tool_execution import _refresh_tool_map_after_search

    reset_deferred_tool_state()
    brave_tool = SimpleNamespace(name="search", description="Brave search")

    class FakeManager:
        _tool_index = {"search": [brave_tool]}
        _server_tools = {"brave": [brave_tool]}

        async def get_tools(self):
            return [brave_tool]

        def get_server_for_tool(self, tool):
            return "brave"

    async def fake_get_global_mcp_manager():
        return FakeManager()

    try:
        get_deferred_tool_state().autoload(
            conversation_id="conv-1",
            agent_key="custom_agent:abc",
            references=[
                ToolReference(
                    tool_name="search",
                    server_name="brave",
                    call_name="brave__search",
                )
            ],
        )

        monkeypatch.setattr(
            "app.ai.mcp_registry.get_global_mcp_manager",
            fake_get_global_mcp_manager,
        )
        tool_map: dict[str, object] = {}

        await _refresh_tool_map_after_search(
            tool_map=tool_map,
            agent=SimpleNamespace(
                agent_config_key="custom",
                tool_state_key="custom_agent:abc",
            ),
            conversation_id="conv-1",
            user_id="user-1",
            device_id=None,
        )

        assert "brave__search" in tool_map
        assert "search" not in tool_map
    finally:
        reset_deferred_tool_state()


def test_client_name_map_uses_runtime_collision_suffix():
    from app.ai.client_runtime_tools import exposed_names_by_qualified_id

    catalog = {"tools": [
        {"name": "run_skill_command", "origin": "mcp",
         "server_name": "skill_take100", "qualified_id": "mcp::collision"},
        {"name": "run_skill_command", "origin": "skill",
         "server_name": "skill_take100",
         "qualified_id": "skill::take100::run_skill_command"},
    ]}
    names = exposed_names_by_qualified_id(catalog)
    assert names["skill::take100::run_skill_command"] == (
        "client__skill_take100__run_skill_command_2"
    )
    assert len(set(names.values())) == 2


_COLLISION_CATALOG = {
    "tools": [
        {
            "name": "run_skill_command",
            "origin": "mcp",
            "server_name": "skill_take100",
            "qualified_id": "mcp::collision",
        },
        {
            "name": "run_skill_command",
            "origin": "skill",
            "server_name": "skill_take100",
            "qualified_id": "skill::take100::run_skill_command",
        },
        {
            "name": "ReadFile",
            "origin": "mcp",
            "server_name": "Files",
            "qualified_id": "files::ReadFile",
        },
        {
            "name": "filesystem_read_text",
            "origin": "native",
            "server_name": "native",
            "qualified_id": "native::filesystem_read_text",
        },
        {"name": "orphan", "origin": "mcp", "qualified_id": "mcp::orphan"},
    ]
}


@pytest.mark.asyncio
async def test_client_catalog_names_match_runtime_tool_names():
    reset_client_runtime_store()
    _CLIENT_TOOL_CACHE.clear()
    reset_all_client_catalogs()
    store = InMemoryClientRuntimeStore()
    runtime_store_module._store = store
    user_id = uuid4()
    device_id = uuid4()
    await store.put_session(
        DeviceSessionRecord(
            device_id=device_id,
            session_id="session-collide",
            user_id=user_id,
            tool_catalog=_COLLISION_CATALOG,
            tool_catalog_version=1,
        )
    )
    try:
        runtime_tools = get_client_runtime_tools(user_id=str(user_id), device_id=str(device_id))
        catalog = get_client_tool_catalog(str(device_id), str(user_id))
        runtime_names = {tool.name for tool in runtime_tools}
        catalog_names = {tool.tool_name for tool in catalog.list_all()}

        assert catalog_names == runtime_names
        assert len(runtime_names) == 3
        runtime_instances = {
            tool.name: tool.metadata["tool_instance_id"] for tool in runtime_tools
        }
        assert {
            tool.tool_name: tool.tool_instance_id for tool in catalog.list_all()
        } == runtime_instances
        skill = catalog.get_tool("client__skill_take100__run_skill_command_2")
        assert skill is not None
        assert skill.qualified_tool_id == "skill::take100::run_skill_command"
        assert skill.source_tool_name == "run_skill_command"
        read_file = next(t for t in catalog.list_all() if t.qualified_tool_id == "files::ReadFile")
        assert read_file.source_tool_name == "ReadFile"
        assert not any("orphan" in name or "native" in name for name in catalog_names)
    finally:
        _CLIENT_TOOL_CACHE.clear()
        reset_all_client_catalogs()
        reset_client_runtime_store()


@pytest.mark.asyncio
async def test_a_republish_that_reassigns_a_loaded_name_binds_nothing_under_it(monkeypatch):
    from app.ai.tool_selection import _client_reference

    monkeypatch.setattr(settings, "enable_client_runtime_bridge", True)
    reset_client_runtime_store()
    _CLIENT_TOOL_CACHE.clear()
    reset_all_client_catalogs()
    reset_deferred_tool_state()
    store = InMemoryClientRuntimeStore()
    runtime_store_module._store = store
    user_id, device_id = str(uuid4()), uuid4()
    skill_name = "client__skill_take100__run_skill_command_2"

    async def publish(tools, version):
        await store.put_session(
            DeviceSessionRecord(
                device_id=device_id,
                session_id="session-collide",
                user_id=UUID(user_id),
                tool_catalog={"tools": tools},
                tool_catalog_version=version,
            )
        )

    def bound():
        agent = _BindingTestAgent(agent_config_key="chat")
        return agent._loaded_client_tools(
            get_client_runtime_tools(user_id=user_id, device_id=str(device_id)),
            conversation_id="conversation-1",
            user_id=user_id,
            device_id=str(device_id),
        )

    mcp_entry, skill_entry = _COLLISION_CATALOG["tools"][:2]
    try:
        await publish([mcp_entry, skill_entry], 1)
        skill = get_client_tool_catalog(str(device_id), user_id).get_tool(skill_name)
        assert skill.qualified_tool_id == "skill::take100::run_skill_command"
        get_deferred_tool_state().load_batch(
            conversation_id="conversation-1",
            agent_key="chat",
            server_refs=[],
            client_refs=[_client_reference(skill)],
            device_id=str(device_id),
            session_id="session-collide",
            user_id=user_id,
        )
        assert [tool.metadata["qualified_tool_id"] for tool in bound()] == [
            "skill::take100::run_skill_command"
        ]

        # Same session, reordered catalog: the MCP tool now owns the skill's
        # old exposed name. It was never selected, so it must not be bound.
        await publish([skill_entry, mcp_entry], 2)
        runtime = {
            tool.name: tool.metadata["qualified_tool_id"]
            for tool in get_client_runtime_tools(user_id=user_id, device_id=str(device_id))
        }
        assert runtime[skill_name] == "mcp::collision"

        assert bound() == []
    finally:
        _CLIENT_TOOL_CACHE.clear()
        reset_all_client_catalogs()
        reset_client_runtime_store()
        reset_deferred_tool_state()


def _server_mcp_tool(name):
    return SimpleNamespace(name=name, metadata={"tool_origin": "server_mcp"})


@pytest.mark.asyncio
async def test_refresh_rebuilds_external_tools_from_the_agents_binding(monkeypatch):
    from app.ai.tool_execution import _refresh_tool_map_after_search

    monkeypatch.setattr(settings, "mcp_tool_search_enabled", True)
    calls = []
    evicted, loaded = _server_mcp_tool("read_file"), _server_mcp_tool("write_file")
    internal = SimpleNamespace(name="write_todos", metadata={})

    class _OrdinaryAgent:
        agent_config_key = "chat"

        def _get_tools_for_binding(self, **kwargs):
            calls.append(kwargs)
            return [internal, loaded]

    tool_map = {"read_file": evicted, "write_todos": internal}
    await _refresh_tool_map_after_search(
        tool_map=tool_map,
        agent=_OrdinaryAgent(),
        conversation_id="conversation-1",
        user_id="user-1",
        device_id=None,
    )

    assert len(calls) == 1
    assert tool_map == {"write_todos": internal, "write_file": loaded}


@pytest.mark.asyncio
async def test_refresh_drops_a_tool_evicted_by_the_load(monkeypatch):
    from app.ai.tool_execution import _refresh_tool_map_after_search

    monkeypatch.setattr(settings, "mcp_tool_search_enabled", True)
    monkeypatch.setattr(settings, "mcp_tool_search_max_loaded_tools_per_conversation", 1)
    runtime = {"read_file": _server_mcp_tool("read_file")}
    runtime["write_file"] = _server_mcp_tool("write_file")

    class _Manager:
        _tool_index = {name: [tool] for name, tool in runtime.items()}
        _server_tools = {"files": list(runtime.values())}

        async def get_tools(self):
            return list(runtime.values())

        def get_server_for_tool(self, _tool):
            return "files"

    async def _manager():
        return _Manager()

    monkeypatch.setattr("app.ai.mcp_registry.get_global_mcp_manager", _manager)
    internal = SimpleNamespace(name="write_todos", metadata={})
    tool_map = {"write_todos": internal}
    reset_deferred_tool_state()
    state = get_deferred_tool_state()

    async def load_and_refresh(name):
        state.autoload("conversation-1", "chat", [ToolReference(name, "files")])
        await _refresh_tool_map_after_search(
            tool_map=tool_map,
            agent=SimpleNamespace(agent_config_key="chat"),
            conversation_id="conversation-1",
            user_id="user-1",
            device_id=None,
        )

    try:
        await load_and_refresh("read_file")
        assert set(tool_map) == {"write_todos", "read_file"}

        await load_and_refresh("write_file")

        assert [ref.tool_name for ref in state.get_loaded("conversation-1", "chat")] == [
            "write_file"
        ]
        assert set(tool_map) == {"write_todos", "write_file"}
    finally:
        reset_deferred_tool_state()
