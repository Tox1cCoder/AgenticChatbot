"""Skill visibility is scoped to the originating client device (no server skills)."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.ai import skill_resolver, skills_tool
from app.ai.tool_execution_policy import (
    resolve_tool_execution_policy,
    tool_policy_context,
)
from app.core.config import settings
from app.services import client_runtime_store as runtime_store_module
from app.services.client_device_service import ClientDeviceService
from app.services.client_runtime_store import (
    DeviceSessionRecord,
    InMemoryClientRuntimeStore,
    reset_client_runtime_store,
)
from tests.tool_call_support import acall_tool


def _client_session(
    skills,
    *,
    user_id="user-1",
    session_id="session-1",
    device_id=None,
    tool_catalog=None,
):
    return SimpleNamespace(
        user_id=user_id,
        session_id=session_id,
        device_id=device_id,
        skill_catalog={"skills": skills},
        tool_catalog=tool_catalog or {"tools": []},
    )


def test_summaries_list_only_the_bound_clients_skills(monkeypatch):
    device_id = str(uuid4())
    monkeypatch.setattr(
        skill_resolver.ClientDeviceService,
        "lookup_active_session",
        lambda _device_uuid: _client_session(
            [{"name": "client-skill", "description": "client description", "enabled": True}]
        ),
    )

    summaries = skills_tool.get_available_skill_summaries(user_id="user-1", device_id=device_id)

    assert [(entry["name"], entry["source"]) for entry in summaries] == [("client-skill", "client")]


def test_summaries_are_empty_without_a_device():
    assert skills_tool.get_available_skill_summaries(user_id="user-1", device_id=None) == []


def test_summaries_scoped_to_the_originating_device(monkeypatch):
    device_a, device_b = str(uuid4()), str(uuid4())
    catalogs = {
        device_a: [{"name": "skill-a", "description": "a", "enabled": True}],
        device_b: [{"name": "skill-b", "description": "b", "enabled": True}],
    }

    monkeypatch.setattr(
        skill_resolver.ClientDeviceService,
        "lookup_active_session",
        lambda device_uuid: (
            _client_session(catalogs[str(device_uuid)]) if str(device_uuid) in catalogs else None
        ),
    )

    summaries = skills_tool.get_available_skill_summaries(user_id="user-1", device_id=device_b)

    assert [entry["name"] for entry in summaries] == ["skill-b"]


@pytest.mark.asyncio
async def test_activate_skill_unknown_name_returns_graceful_error(monkeypatch):
    device_id = str(uuid4())
    monkeypatch.setattr(
        skill_resolver.ClientDeviceService,
        "lookup_active_session",
        lambda _device_uuid: _client_session(
            [{"name": "client-skill", "description": "d", "enabled": True}],
            device_id=device_id,
        ),
    )

    dispatched = []

    async def _record_dispatch(**kwargs):
        dispatched.append(kwargs)
        return {"success": True, "result": ""}

    monkeypatch.setattr(skills_tool.ClientDeviceService, "dispatch_tool_call", _record_dispatch)

    tool = skills_tool.create_activate_skill_tool(user_id="user-1", device_id=device_id)
    # "find-skills" exists in this repo's skills/ folder; it must NOT resolve.
    result, artifact = await acall_tool(tool, {"skill_name": "find-skills"})

    assert artifact["status"] == "error"
    assert "not found" in result.lower()
    assert "client-skill" in result  # only this session's skills are offered
    assert dispatched == []


@pytest.mark.asyncio
async def test_activation_appends_exact_model_callable_skill_tool_name(monkeypatch):
    device_id = str(uuid4())
    session = _client_session(
        [{"name": "client-skill", "description": "d", "enabled": True}],
        device_id=device_id,
        tool_catalog={
            "tools": [
                {
                    "name": "run_skill_command",
                    "origin": "mcp",
                    "server_name": "skill_client_skill",
                    "qualified_id": "mcp::collision",
                },
                {
                    "name": "run_skill_command",
                    "origin": "skill",
                    "server_name": "skill_client_skill",
                    "qualified_id": "skill::client-skill::run_skill_command",
                    "mutation": True,
                },
            ]
        },
    )
    monkeypatch.setattr(
        skill_resolver.ClientDeviceService,
        "lookup_active_session",
        lambda _device_uuid: session,
    )

    dispatches = []

    async def _dispatch(**kwargs):
        dispatches.append(kwargs)
        return {"success": True, "result": "skill body"}

    monkeypatch.setattr(skills_tool.ClientDeviceService, "dispatch_tool_call", _dispatch)
    # Without deferred loading every client tool is already bound, so activation
    # only names the exact callable command.
    monkeypatch.setattr(settings, "mcp_tool_search_enabled", False)
    tool = skills_tool.create_activate_skill_tool(user_id="user-1", device_id=device_id)

    result = await tool.ainvoke({"skill_name": "client-skill"})

    assert "skill body" in result
    assert "The command tool `client__skill_client_skill__run_skill_command_2` is available" in (
        result
    )
    assert dispatches[0]["execution_timeout_seconds"] == settings.client_runtime_ws_timeout_seconds
    assert dispatches[0]["response_timeout_seconds"] == settings.client_runtime_ws_timeout_seconds


@pytest.mark.asyncio
async def test_activate_skill_uses_scoped_policy_deadlines_and_client_identity(monkeypatch):
    device_id = str(uuid4())
    session = _client_session(
        [{"name": "client-skill", "description": "d", "enabled": True}],
        device_id=device_id,
    )
    monkeypatch.setattr(
        skill_resolver.ClientDeviceService,
        "lookup_active_session",
        lambda _device_uuid: session,
    )
    dispatches = []

    async def _dispatch(**kwargs):
        dispatches.append(kwargs)
        return {"success": True, "result": "skill body"}

    monkeypatch.setattr(skills_tool.ClientDeviceService, "dispatch_tool_call", _dispatch)
    tool = skills_tool.create_activate_skill_tool(user_id="user-1", device_id=device_id)

    assert tool.metadata["tool_origin"] == "client_skill"
    assert tool.metadata["qualified_tool_id"] == "client_skill::activate"

    policy = resolve_tool_execution_policy(
        tool,
        exposed_tool_name=tool.name,
        invocation_kind="client_runtime",
    )
    with tool_policy_context(policy):
        result = await tool.ainvoke({"skill_name": "client-skill"})

    assert result == "skill body"
    assert dispatches[0]["execution_timeout_seconds"] == 28.0
    assert dispatches[0]["response_timeout_seconds"] == 29.0


@pytest.mark.asyncio
async def test_activate_skill_preserves_structured_sidecar_error_context(monkeypatch):
    from app.ai.client_runtime_errors import ClientRuntimeToolError

    device_id = str(uuid4())
    session = _client_session(
        [{"name": "client-skill", "description": "d", "enabled": True}],
        device_id=device_id,
    )
    monkeypatch.setattr(
        skill_resolver.ClientDeviceService,
        "lookup_active_session",
        lambda _device_uuid: session,
    )

    async def _dispatch(**kwargs):
        return {
            "success": False,
            "error": "session unavailable",
            "error_context": {
                "message": "device session expired",
                "code": "SESSION_EXPIRED",
                "detail": {"device_id": "private-device-id"},
            },
        }

    monkeypatch.setattr(skills_tool.ClientDeviceService, "dispatch_tool_call", _dispatch)
    tool = skills_tool.create_activate_skill_tool(user_id="user-1", device_id=device_id)

    with pytest.raises(ClientRuntimeToolError) as exc_info:
        await tool.ainvoke({"skill_name": "client-skill"})

    assert exc_info.value.context.code == "SESSION_EXPIRED"
    assert exc_info.value.context.detail == {"device_id": "private-device-id"}


@pytest.mark.asyncio
async def test_client_skill_activation_dispatch_is_not_rejected_by_mcp_tool_catalog():
    reset_client_runtime_store()
    store = InMemoryClientRuntimeStore()
    runtime_store_module._store = store

    user_id = uuid4()
    device_id = uuid4()
    await store.put_session(
        DeviceSessionRecord(
            device_id=device_id,
            session_id="session-1",
            user_id=user_id,
            tool_catalog={
                "tools": [
                    {
                        "name": "get_current_time",
                        "origin": "mcp",
                        "server_name": "time",
                        "qualified_id": "time::get_current_time",
                    }
                ]
            },
            tool_catalog_version=4,
            skill_catalog={
                "skills": [{"name": "client-skill", "description": "d", "enabled": True}]
            },
        )
    )

    dispatched = []

    async def _dispatch_request(session, request, timeout_seconds):
        dispatched.append((session, request, timeout_seconds))
        return {"success": True, "result": "skill body"}

    store.dispatch_request = _dispatch_request

    try:
        result = await ClientDeviceService.dispatch_tool_call(
            user_id=str(user_id),
            device_id=str(device_id),
            tool_name="activate_skill",
            qualified_tool_id="client_skill::activate",
            arguments={"skill_name": "client-skill"},
            execution_timeout_seconds=4.0,
            response_timeout_seconds=5.0,
        )
    finally:
        reset_client_runtime_store()

    assert result == {"success": True, "result": "skill body"}
    assert len(dispatched) == 1
    assert dispatched[0][1].qualified_tool_id == "client_skill::activate"
    assert dispatched[0][1].timeout_seconds == 4.0
    assert dispatched[0][2] == 5.0


# ---------------------------------------------------------------------------
# Activation loads the skill's command through the shared loader
# ---------------------------------------------------------------------------

TAKE100_COMMAND = "client__skill_take100__run_skill_command_2"
TAKE100_TOOLS = [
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
        "description": "Run a take100 command",
        "input_schema": {
            "type": "object",
            "properties": {"argv": {"type": "array", "items": {"type": "string"}}},
            "required": ["argv"],
        },
        "mutation": True,
    },
]


@pytest.fixture
def skill_device(monkeypatch):
    from app.ai.client_runtime_tools import _CLIENT_TOOL_CACHE
    from app.ai.client_tool_catalog import reset_all_client_catalogs
    from app.ai.deferred_tool_state import reset_deferred_tool_state

    def _reset():
        reset_client_runtime_store()
        _CLIENT_TOOL_CACHE.clear()
        reset_all_client_catalogs()
        reset_deferred_tool_state()

    _reset()
    store = InMemoryClientRuntimeStore()
    runtime_store_module._store = store
    monkeypatch.setattr(settings, "enable_client_runtime_bridge", True)
    monkeypatch.setattr(settings, "mcp_tool_search_enabled", True)
    user_id, device_id = uuid4(), uuid4()

    async def connect(session_id="session-1", version=1, tools=None):
        await store.put_session(
            DeviceSessionRecord(
                device_id=device_id,
                session_id=session_id,
                user_id=user_id,
                tool_catalog={"tools": TAKE100_TOOLS if tools is None else tools},
                skill_catalog={"skills": [{"name": "take100", "description": "d"}]},
                tool_catalog_version=version,
                skill_catalog_version=1,
            )
        )
        _CLIENT_TOOL_CACHE.clear()

    dispatched = []

    async def dispatch(**kwargs):
        dispatched.append(kwargs)
        return {"success": True, "result": "take100 instructions"}

    monkeypatch.setattr(ClientDeviceService, "dispatch_tool_call", dispatch)
    world = SimpleNamespace(
        user_id=str(user_id),
        device_id=str(device_id),
        connect=connect,
        dispatched=dispatched,
        on_dispatch=None,
    )

    async def dispatch_with_hook(**kwargs):
        if world.on_dispatch is not None:
            await world.on_dispatch()
        return await dispatch(**kwargs)

    monkeypatch.setattr(ClientDeviceService, "dispatch_tool_call", dispatch_with_hook)
    yield world
    _reset()


def _execution_context(world, *, conversation_id="conv-1", agent_key="chat"):
    from app.ai.tool_context import tool_execution_context

    return tool_execution_context(
        conversation_id=conversation_id,
        user_id=world.user_id,
        agent_key=agent_key,
        device_id=world.device_id,
    )


async def _activate(world, *, policy=None, **context):
    tool = skills_tool.create_activate_skill_tool(
        user_id=world.user_id, device_id=world.device_id, loading_policy=policy
    )
    with _execution_context(world, **context):
        return await tool.ainvoke({"skill_name": "take100"})


def _loaded_client_names(world, agent_key="chat", session_id="session-1"):
    from app.ai.deferred_tool_state import get_deferred_tool_state

    return [
        tool.tool_name
        for tool in get_deferred_tool_state().get_loaded_client_tools(
            "conv-1", agent_key, device_id=world.device_id, session_id=session_id
        )
    ]


@pytest.mark.asyncio
async def test_activation_loads_the_collision_suffixed_command(skill_device):
    await skill_device.connect()

    result = await _activate(skill_device)

    assert result.startswith("take100 instructions")
    assert f"The command tool {TAKE100_COMMAND} is loaded for this session." in result
    assert "argv" in result
    assert _loaded_client_names(skill_device) == [TAKE100_COMMAND]


@pytest.mark.asyncio
async def test_activation_and_command_in_one_batch_run_without_search(skill_device):
    from app.ai.tool_execution import execute_tool_calls

    await skill_device.connect()
    activate = skills_tool.create_activate_skill_tool(
        user_id=skill_device.user_id, device_id=skill_device.device_id
    )
    with _execution_context(skill_device):
        outputs, artifacts, _ = await execute_tool_calls(
            tool_calls=[
                {"id": "call-1", "name": "activate_skill", "args": {"skill_name": "take100"}},
                {"id": "call-2", "name": TAKE100_COMMAND, "args": {"argv": ["ot", "--month"]}},
            ],
            tool_map={"activate_skill": activate},
            device_id=skill_device.device_id,
            user_id=skill_device.user_id,
            conversation_id="conv-1",
            agent=SimpleNamespace(agent_config_key="chat"),
        )

    assert [artifact["status"] for artifact in artifacts] == ["success", "success"]
    assert skill_device.dispatched[-1]["qualified_tool_id"] == "skill::take100::run_skill_command"


@pytest.mark.asyncio
async def test_a_reconnect_during_activation_asks_for_a_refresh(skill_device):
    await skill_device.connect()
    skill_device.on_dispatch = lambda: skill_device.connect(session_id="session-2")

    result = await _activate(skill_device)

    assert "is loaded" not in result
    assert "refresh" in result.lower()
    assert "tool_search(select" not in result
    assert _loaded_client_names(skill_device, session_id="session-2") == []


@pytest.mark.asyncio
async def test_a_catalog_republish_during_activation_asks_for_a_refresh(skill_device):
    await skill_device.connect()
    skill_device.on_dispatch = lambda: skill_device.connect(version=2)

    result = await _activate(skill_device)

    assert "is loaded" not in result
    assert "refresh" in result.lower()
    assert _loaded_client_names(skill_device) == []


@pytest.mark.asyncio
async def test_activation_without_a_conversation_does_not_claim_a_load(skill_device):
    await skill_device.connect()

    result = await _activate(skill_device, conversation_id=None)

    assert "is loaded" not in result
    assert TAKE100_COMMAND in result
    assert _loaded_client_names(skill_device) == []


@pytest.mark.asyncio
async def test_a_skill_without_a_command_gets_no_command_paragraph(skill_device):
    await skill_device.connect(tools=[TAKE100_TOOLS[0]])

    result = await _activate(skill_device)

    assert result == "take100 instructions"


@pytest.mark.asyncio
async def test_a_failed_activation_loads_nothing(skill_device, monkeypatch):
    from app.ai.client_runtime_errors import ClientRuntimeToolError

    await skill_device.connect()

    async def _fail(**_kwargs):
        return {"success": False, "error": "skill crashed"}

    monkeypatch.setattr(ClientDeviceService, "dispatch_tool_call", _fail)

    with pytest.raises(ClientRuntimeToolError):
        await _activate(skill_device)
    assert _loaded_client_names(skill_device) == []


@pytest.mark.asyncio
async def test_a_command_outside_the_policy_is_reported_unavailable(skill_device):
    from app.ai.tool_selection import ToolLoadingPolicy

    await skill_device.connect()

    result = await _activate(skill_device, policy=ToolLoadingPolicy(client_allowlist=()))

    assert "is loaded" not in result
    assert "not available" in result
    assert "tool_search(select" not in result
    assert _loaded_client_names(skill_device) == []


@pytest.mark.asyncio
async def test_a_loaded_mutating_command_still_requires_approval(skill_device):
    from app.ai.hitl_config import any_call_requires_approval
    from app.ai.tool_execution import _refresh_tool_map_after_search

    await skill_device.connect()
    await _activate(skill_device)
    tool_map: dict = {}
    await _refresh_tool_map_after_search(
        tool_map=tool_map,
        agent=SimpleNamespace(agent_config_key="chat"),
        conversation_id="conv-1",
        user_id=skill_device.user_id,
        device_id=skill_device.device_id,
    )
    policy = {
        "master_enabled": True,
        "client_rules": {
            "client_mcp": {"servers": {}, "tools": {}},
            "client_skill": {"servers": {}, "tools": {}},
        },
        "global_tools": [],
    }
    calls = [{"name": TAKE100_COMMAND, "args": {"argv": ["ot"]}, "id": "call-1"}]

    assert TAKE100_COMMAND in tool_map
    assert any_call_requires_approval(calls, policy=policy, tool_map=tool_map)


@pytest.mark.asyncio
async def test_refresh_replaces_a_stale_entry_for_the_same_name(skill_device):
    from app.ai.tool_execution import _refresh_tool_map_after_search

    await skill_device.connect()
    await _activate(skill_device)
    stale = SimpleNamespace(
        name=TAKE100_COMMAND,
        metadata={"is_client_tool": True, "session_id": "session-0", "tool_instance_id": "old"},
    )
    tool_map = {TAKE100_COMMAND: stale}

    await _refresh_tool_map_after_search(
        tool_map=tool_map,
        agent=SimpleNamespace(agent_config_key="chat"),
        conversation_id="conv-1",
        user_id=skill_device.user_id,
        device_id=skill_device.device_id,
    )

    assert tool_map[TAKE100_COMMAND] is not stale
    assert tool_map[TAKE100_COMMAND].metadata["session_id"] == "session-1"


def _skill_only_custom_agent():
    from app.ai.agents.custom_agent import CustomAgent
    from app.ai.custom_agent_runtime import build_custom_agent_runtime_spec

    cid = uuid4()
    spec = build_custom_agent_runtime_spec(
        {
            "id": str(cid),
            "runtime_agent_id": f"custom_agent:{cid}",
            "name": "Timesheet",
            "skill_refs": [{"source": "client", "lookup_name": "take100", "name": "take100"}],
        },
        allowed_handoff_targets=["chat"],
    )
    return CustomAgent(spec)


@pytest.mark.asyncio
async def test_a_skill_only_custom_agent_binds_the_command_it_activated(skill_device):
    await skill_device.connect()
    agent = _skill_only_custom_agent()
    agent.tools = []
    activate = next(
        tool
        for tool in agent._get_tools_for_binding(
            conversation_id="conv-1", user_id=skill_device.user_id, device_id=skill_device.device_id
        )
        if tool.name == "activate_skill"
    )

    with _execution_context(skill_device, agent_key=agent.tool_state_key):
        result = await activate.ainvoke({"skill_name": "take100"})
    bound = agent._get_tools_for_binding(
        conversation_id="conv-1", user_id=skill_device.user_id, device_id=skill_device.device_id
    )

    assert f"The command tool {TAKE100_COMMAND} is loaded for this session." in result
    assert TAKE100_COMMAND in {tool.name for tool in bound}
    assert "client__skill_take100__run_skill_command" not in {tool.name for tool in bound}


@pytest.mark.asyncio
async def test_custom_agent_refresh_keeps_invocation_exclusions(skill_device):
    from app.ai.tool_execution import _refresh_tool_map_after_search

    await skill_device.connect()
    agent = _skill_only_custom_agent()
    agent.tools = []
    tool_map: dict = {}

    await _refresh_tool_map_after_search(
        tool_map=tool_map,
        agent=agent,
        conversation_id="conv-1",
        user_id=skill_device.user_id,
        device_id=skill_device.device_id,
    )

    assert "hand_off" not in tool_map


@pytest.mark.asyncio
async def test_custom_activation_uses_the_agents_loading_policy(skill_device):
    await skill_device.connect()
    agent = _skill_only_custom_agent()
    # The persisted spec has no resolved client refs, so its policy admits no
    # client tool: activation must not load the command under it.
    activate = next(
        tool
        for tool in agent.restricted_internal_tools(
            user_id=skill_device.user_id, device_id=skill_device.device_id, spec=agent.spec
        )
        if tool.name == "activate_skill"
    )

    with _execution_context(skill_device, agent_key=agent.tool_state_key):
        result = await activate.ainvoke({"skill_name": "take100"})

    assert "is loaded" not in result
    assert "not available" in result
    assert _loaded_client_names(skill_device, agent_key=agent.tool_state_key) == []


# ---------------------------------------------------------------------------
# Final review fixes: parallel same-turn calls, and recovery honours loading
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unloaded_client_tool_cannot_run_by_exact_name(skill_device):
    from app.ai.tool_execution import execute_tool_calls

    await skill_device.connect(
        tools=[
            {
                "name": "tavily_search",
                "origin": "mcp",
                "server_name": "tavily",
                "qualified_id": "tavily::tavily_search",
                "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
            }
        ]
    )

    with _execution_context(skill_device):
        _, artifacts, _ = await execute_tool_calls(
            tool_calls=[{"id": "c9", "name": "client__tavily__tavily_search", "args": {"q": "x"}}],
            tool_map={},
            device_id=skill_device.device_id,
            user_id=skill_device.user_id,
            conversation_id="conv-1",
            agent=SimpleNamespace(agent_config_key="chat"),
        )

    assert artifacts[0]["status"] == "error"
    assert skill_device.dispatched == []


@pytest.mark.asyncio
async def test_a_loaded_client_tool_is_still_recovered_by_exact_name(skill_device):
    from app.ai.tool_execution import execute_tool_calls

    await skill_device.connect(tools=[TAKE100_TOOLS[0], {**TAKE100_TOOLS[1], "mutation": False}])
    await _activate(skill_device)

    with _execution_context(skill_device):
        _, artifacts, _ = await execute_tool_calls(
            tool_calls=[{"id": "c2", "name": TAKE100_COMMAND, "args": {"argv": ["ot"]}}],
            tool_map={},
            device_id=skill_device.device_id,
            user_id=skill_device.user_id,
            conversation_id="conv-1",
            agent=SimpleNamespace(agent_config_key="chat"),
        )

    assert artifacts[0]["status"] == "success"


@pytest.mark.asyncio
async def test_concurrent_activation_and_command_succeed_through_the_middleware(
    skill_device, monkeypatch
):
    import asyncio

    from langchain_core.messages import AIMessage

    from app.ai.workflow import middleware as middleware_module
    from app.ai.workflow.middleware import SpecialistToolScope, ToolExecutionMiddleware

    await skill_device.connect(tools=[TAKE100_TOOLS[0], {**TAKE100_TOOLS[1], "mutation": False}])

    async def slow_dispatch():
        await asyncio.sleep(0.05)

    skill_device.on_dispatch = slow_dispatch

    async def no_manager():
        return None

    monkeypatch.setattr(middleware_module, "_mcp_manager", no_manager)
    agent = _skill_only_custom_agent()
    agent.tools = []
    scope = SpecialistToolScope(
        agent=agent,
        agent_key=agent.tool_state_key,
        conversation_id="conv-1",
        user_id=skill_device.user_id,
        device_id=skill_device.device_id,
    )
    scope.offer(
        agent._get_tools_for_binding(
            conversation_id="conv-1",
            user_id=skill_device.user_id,
            device_id=skill_device.device_id,
        )
    )

    async def tools_now():
        return []

    middleware = ToolExecutionMiddleware(scope=scope, tool_factory=tools_now)
    calls = [
        {
            "id": "c1",
            "name": "activate_skill",
            "args": {"skill_name": "take100"},
            "type": "tool_call",
        },
        {"id": "c2", "name": TAKE100_COMMAND, "args": {"argv": ["ot"]}, "type": "tool_call"},
    ]
    state = {"messages": [AIMessage(content="", tool_calls=calls)]}

    async def handler(_request):
        raise AssertionError("the product pipeline runs these calls")

    results = await asyncio.gather(
        *(
            middleware.awrap_tool_call(
                SimpleNamespace(tool_call=call, tool=None, state=state, runtime=None), handler
            )
            for call in calls
        )
    )

    assert [message.status for message in results] == ["success", "success"]
    assert skill_device.dispatched[-1]["qualified_tool_id"] == "skill::take100::run_skill_command"


def test_only_unanswered_loading_calls_of_the_same_turn_are_waited_for():
    from langchain_core.messages import AIMessage, ToolMessage

    from app.ai.workflow.middleware import _pending_loading_call_ids

    calls = [
        {"id": "a", "name": "activate_skill", "args": {}},
        {"id": "s", "name": "tool_search", "args": {}},
        {"id": "x", "name": "other_tool", "args": {}},
        {"id": "c", "name": TAKE100_COMMAND, "args": {}},
    ]
    earlier = AIMessage(content="", tool_calls=[{"id": "old", "name": "tool_search", "args": {}}])
    state = {
        "messages": [
            earlier,
            AIMessage(content="", tool_calls=calls),
            ToolMessage(content="refused", tool_call_id="s"),
        ]
    }

    assert _pending_loading_call_ids(state, {"id": "c"}) == ["a"]
    assert _pending_loading_call_ids(state, {"id": "unknown"}) == []
    assert _pending_loading_call_ids(None, {"id": "c"}) == []


# ---------------------------------------------------------------------------
# Reading a skill's file: the same binding as activation, and honest failures
# ---------------------------------------------------------------------------


def _resource_tool(world, allowed_skill_refs=None):
    return skills_tool.create_read_skill_resource_tool(
        user_id=world.user_id, device_id=world.device_id, allowed_skill_refs=allowed_skill_refs
    )


_RESOURCE = {"skill_name": "take100", "resource_path": "references/api.md"}


@pytest.mark.asyncio
async def test_a_skill_file_is_read_from_the_bound_session(skill_device):
    await skill_device.connect()

    text, artifact = await acall_tool(_resource_tool(skill_device), _RESOURCE)

    assert (text, artifact["result_status"]) == ("take100 instructions", "success")
    assert skill_device.dispatched[0]["bound_session_id"] == "session-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "factory", ["create_activate_skill_tool", "create_read_skill_resource_tool"]
)
async def test_a_skill_bound_to_an_earlier_session_is_not_sent(skill_device, monkeypatch, factory):
    await skill_device.connect()
    tool = getattr(skills_tool, factory)(
        user_id=skill_device.user_id, device_id=skill_device.device_id
    )
    resolve = skills_tool.resolve_runtime_skill_reference

    def resolved_before_the_reconnect(**scope):
        skill, error = resolve(**scope)
        return skills_tool.dataclasses.replace(skill, bound_session_id="session-1"), error

    monkeypatch.setattr(
        skills_tool, "resolve_runtime_skill_reference", resolved_before_the_reconnect
    )
    await skill_device.connect(session_id="session-2")

    text, artifact = await acall_tool(tool, _RESOURCE)

    assert artifact["status"] == "error"
    assert "session changed" in text
    assert skill_device.dispatched == []


@pytest.mark.asyncio
async def test_a_skill_file_is_not_read_when_the_device_is_away(skill_device):
    await skill_device.connect()
    tool = _resource_tool(skill_device)
    reset_client_runtime_store()

    _, artifact = await acall_tool(tool, _RESOURCE)

    assert artifact["status"] == "error"
    assert skill_device.dispatched == []


@pytest.mark.asyncio
async def test_a_custom_agent_reads_files_only_of_the_skills_it_was_given(skill_device):
    await skill_device.connect()

    _, artifact = await acall_tool(_resource_tool(skill_device, allowed_skill_refs=[]), _RESOURCE)

    assert artifact["status"] == "error"
    assert skill_device.dispatched == []


@pytest.mark.asyncio
async def test_a_file_the_skill_does_not_have_is_a_failed_read(skill_device, monkeypatch):
    await skill_device.connect()

    async def refuse(**_kwargs):
        reason = "resource_path: 'references/api.md' is not a file in this skill."
        context = {"message": reason, "code": "INVALID_ARGUMENTS"}
        return {"success": False, "error": reason, "error_context": context}

    monkeypatch.setattr(ClientDeviceService, "dispatch_tool_call", refuse)

    text, artifact = await acall_tool(_resource_tool(skill_device), _RESOURCE)

    assert artifact["status"] == "error"
    assert "not a file in this skill" in text


@pytest.mark.asyncio
async def test_a_blank_path_is_refused_before_it_is_sent(skill_device):
    await skill_device.connect()

    text, artifact = await acall_tool(
        _resource_tool(skill_device), {"skill_name": "take100", "resource_path": " "}
    )

    assert artifact["rejected_before_effect"] is True
    assert "resource_path" in text
    assert skill_device.dispatched == []
