"""The deferred-tool inventory reaches exactly the prompts that can act on it."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

import app.ai.tool_selection as selection_module
from app.ai.agents.base_agent import BaseAgent
from app.ai.client_tool_catalog import ClientToolDescriptor
from app.ai.deferred_tool_inventory import INVENTORY_HEADER
from app.ai.mcp_tool_catalog import ToolDescriptor
from app.ai.schemas import AgentType
from app.core.config import Settings, settings
from tests.tool_search_fakes import FakeClientCatalog, FakeServerCatalog, install_search_world

SERVER_TOOLS = [
    ToolDescriptor("read_file", "files", "Read a file.", ["path"], ["path"], "fp-r"),
    ToolDescriptor("write_file", "files", "Write a file.", ["path"], ["path"], "fp-w"),
    ToolDescriptor("tavily_search", "tavily", "Search the web.", ["query"], ["query"], "fp-t"),
]


def _client_tool(name, device="device-1", session="session-7"):
    return ClientToolDescriptor(
        tool_name=name,
        server_name="dev",
        description=f"{name} on the device.",
        arg_names=[],
        required_arg_names=[],
        qualified_tool_id=f"dev::{name}",
        origin="client_mcp",
        device_id=device,
        session_id=session,
        catalog_version=7,
        tool_instance_id=f"inst-{name}",
    )


class _Agent(BaseAgent):
    def _init_gemini(self) -> None:
        self.gemini_client = None
        self.langchain_model = None

    @property
    def agent_type(self) -> AgentType:
        return AgentType.CHAT

    @property
    def agent_id(self) -> str:
        return "inventory-test"

    def _get_base_system_prompt(self) -> str:
        return "inventory-test prompt"


def _offered(*names):
    return [SimpleNamespace(name=name) for name in names]


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.setattr(settings, "mcp_tool_search_enabled", True)
    monkeypatch.setattr(settings, "mcp_tool_search_prompt_inventory_max_tools", 20)


def test_prompt_inventory_setting_defaults_to_twenty_and_rejects_negatives():
    from pydantic import ValidationError

    assert Settings.model_fields["mcp_tool_search_prompt_inventory_max_tools"].default == 20
    with pytest.raises(ValidationError):
        Settings(mcp_tool_search_prompt_inventory_max_tools=-1)


async def _prepare(agent, *, offered=("tool_search",), user_id="user-1", device_id=None, **kw):
    return await agent.prepare_deferred_tool_inventory(
        offered_tools=_offered(*offered),
        conversation_id="conversation-1",
        user_id=user_id,
        device_id=device_id,
        **kw,
    )


@pytest.mark.asyncio
async def test_an_agent_offered_tool_search_gets_visible_deferred_tools(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))

    text = await _prepare(_Agent(agent_config_key="chat"), offered=("tool_search", "write_file"))

    assert text.startswith(INVENTORY_HEADER)
    assert "read_file" in text
    assert "write_file" not in text
    assert "tavily_search" not in text


@pytest.mark.asyncio
async def test_no_inventory_without_tool_search_or_deferred_mode(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))
    agent = _Agent(agent_config_key="chat")

    assert await _prepare(agent, offered=("write_file",)) == ""
    monkeypatch.setattr(settings, "mcp_tool_search_enabled", False)
    assert await _prepare(agent) == ""


@pytest.mark.asyncio
async def test_a_zero_inventory_cap_disables_it(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))
    monkeypatch.setattr(settings, "mcp_tool_search_prompt_inventory_max_tools", 0)

    assert await _prepare(_Agent(agent_config_key="chat")) == ""


@pytest.mark.asyncio
async def test_client_only_scope_without_a_device_lists_nothing(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))

    text = await _prepare(_Agent(agent_config_key="chat"), tool_scope="client_only")

    assert text == ""


@pytest.mark.asyncio
async def test_a_catalog_failure_yields_no_inventory_rather_than_an_error(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))

    async def _broken():
        raise RuntimeError("catalog down")

    monkeypatch.setattr(selection_module, "get_global_mcp_manager", _broken)

    assert await _prepare(_Agent(agent_config_key="chat")) == ""


@pytest.mark.asyncio
async def test_concurrent_users_sharing_one_agent_see_only_their_devices(monkeypatch):
    install_search_world(monkeypatch)
    catalogs = {
        "device-a": FakeClientCatalog([_client_tool("client__dev__alpha", "device-a")]),
        "device-b": FakeClientCatalog([_client_tool("client__dev__beta", "device-b")]),
    }
    monkeypatch.setattr(
        selection_module,
        "get_client_tool_catalog",
        lambda device_id, _user_id: catalogs[device_id],
    )
    agent = _Agent(agent_config_key="chat")

    first, second = await asyncio.gather(
        _prepare(agent, user_id="user-a", device_id="device-a"),
        _prepare(agent, user_id="user-b", device_id="device-b"),
    )

    assert "client__dev__alpha" in first and "client__dev__beta" not in first
    assert "client__dev__beta" in second and "client__dev__alpha" not in second


def _custom_agent(tool_refs=()):
    from app.ai.agents.custom_agent import CustomAgent
    from app.ai.custom_agent_runtime import build_custom_agent_runtime_spec

    cid = uuid4()
    return CustomAgent(
        build_custom_agent_runtime_spec(
            {
                "id": str(cid),
                "runtime_agent_id": f"custom_agent:{cid}",
                "name": "Analyst",
                "tool_refs": list(tool_refs),
            }
        )
    )


def _live_session(monkeypatch, agent, live_tools):
    from app.ai.agents import custom_agent as custom_agent_module

    monkeypatch.setattr(custom_agent_module, "list_resolved_skills", lambda **kwargs: [])
    monkeypatch.setattr(
        custom_agent_module,
        "get_active_client_runtime_session",
        lambda **kwargs: SimpleNamespace(
            session_id="session-7", tool_catalog_version=7, skill_catalog_version=1
        ),
    )
    monkeypatch.setattr(agent, "_get_client_runtime_tools", lambda **kwargs: live_tools)


@pytest.mark.asyncio
async def test_a_custom_agent_with_no_client_refs_lists_no_client_tools(monkeypatch):
    client = FakeClientCatalog([_client_tool("client__dev__alpha")])
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS), client=client)
    agent = _custom_agent()
    _live_session(monkeypatch, agent, [])

    text = await _prepare(agent, device_id="device-1")

    assert "read_file" in text
    assert "client__dev__alpha" not in text


@pytest.mark.asyncio
async def test_a_custom_agent_lists_its_selected_tool_after_a_reconnect(monkeypatch):
    client = FakeClientCatalog([_client_tool("client__dev__alpha")])
    install_search_world(monkeypatch, server=FakeServerCatalog([]), client=client)
    saved_ref = {
        "type": "client",
        "device_id": "device-1",
        "session_id": "session-old",
        "catalog_version": "1",
        "tool_instance_id": "inst-old",
        "server_name": "dev",
        "qualified_tool_id": "dev::client__dev__alpha",
        "tool_name": "client__dev__alpha",
    }
    agent = _custom_agent([saved_ref])
    live = SimpleNamespace(
        name="client__dev__alpha",
        metadata={
            "tool_origin": "client_mcp",
            "is_client_tool": True,
            "device_id": "device-1",
            "session_id": "session-7",
            "catalog_version": 7,
            "tool_instance_id": "inst-client__dev__alpha",
            "server_name": "dev",
            "qualified_tool_id": "dev::client__dev__alpha",
            "source_tool_name": "client__dev__alpha",
        },
    )
    _live_session(monkeypatch, agent, [live])

    text = await _prepare(agent, device_id="device-1")

    assert "client__dev__alpha" in text


def test_the_base_prompt_carries_a_prepared_inventory_once():
    agent = _Agent(agent_config_key="chat")
    block = f"{INVENTORY_HEADER}\nhint\n- read_file — Read a file.\nEnd deferred tools"

    prompt = agent._build_system_prompt(None, False, deferred_tool_inventory=block)

    assert prompt.count(INVENTORY_HEADER) == 1
    assert agent._build_system_prompt(None, False).count(INVENTORY_HEADER) == 0


def test_planning_prompts_never_carry_an_inventory():
    from app.ai.agents.planning_agent import PlanningAgent

    agent = PlanningAgent.__new__(PlanningAgent)
    block = f"{INVENTORY_HEADER}\nhint\n- read_file — Read a file.\nEnd deferred tools"

    prompt = PlanningAgent._build_system_prompt(agent, None, False, deferred_tool_inventory=block)

    assert INVENTORY_HEADER not in prompt


# ---------------------------------------------------------------------------
# Specialist construction and live binding
# ---------------------------------------------------------------------------


def _specialist_factory(definition):
    from app.ai.workflow.specialists import SpecialistFactory

    built = []

    def build_agent(**kwargs):
        built.append(kwargs)
        return SimpleNamespace()

    factory = SpecialistFactory(
        definitions={definition.agent_id: definition},
        runtime_model_resolver=SimpleNamespace(),
        model_factory=SimpleNamespace(),
        agent_builder=build_agent,
        settings=SimpleNamespace(specialist_max_model_calls=8, specialist_max_tool_calls=16),
    )
    return factory, built


def _specialist(agent, tools):
    from app.ai.workflow.specialists import SpecialistDefinition

    def system_prompt_factory(request):
        return agent._build_system_prompt(
            None, False, **request.extras.get("system_prompt_kwargs", {})
        )

    return SpecialistDefinition(
        agent_id="chat_agent",
        agent_type=AgentType.CHAT,
        model_config_key="chat",
        system_prompt_factory=system_prompt_factory,
        tool_factory=lambda request: [] if request.extras.get("disable_tools") else list(tools),
        agent=agent,
        output_policy_ids=("public_content",),
    )


def _specialist_request(**extras):
    from app.ai.workflow.specialists import SpecialistRequest

    return SpecialistRequest(
        agent_id="chat_agent",
        conversation_id="conversation-1",
        user_id="user-1",
        device_id=None,
        persona=None,
        model_request=None,
        messages=[HumanMessage(content="hello")],
        extras=extras,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extras", "expected"),
    [
        ({}, 1),
        ({"disable_tools": True}, 0),
        ({"worker": True, "allowed_tool_ids": ["write_file"]}, 0),
    ],
    ids=["offered", "forced_final", "worker_without_tool_search"],
)
async def test_specialist_prompts_carry_the_block_only_when_tool_search_is_offered(
    monkeypatch, extras, expected
):
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))
    agent = _Agent(agent_config_key="chat")
    tools = [SimpleNamespace(name="tool_search", metadata={}), SimpleNamespace(name="write_file")]
    factory, built = _specialist_factory(_specialist(agent, tools))

    definition = factory.definition_for(_specialist_request())
    await factory._build(definition, _specialist_request(**extras))

    assert built[0]["system_prompt"].count(INVENTORY_HEADER) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed", "listed", "unlisted"),
    [
        (["tool_search"], [], ["read_file", "write_file"]),
        (["tool_search", "read_file"], ["read_file"], ["write_file"]),
    ],
    ids=["search_only", "one_deferred_tool"],
)
async def test_a_worker_inventory_lists_only_tools_its_scope_lets_it_call(
    monkeypatch, allowed, listed, unlisted
):
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))
    agent = _Agent(agent_config_key="chat")
    tools = [SimpleNamespace(name="tool_search", metadata={})]
    factory, built = _specialist_factory(_specialist(agent, tools))
    request = _specialist_request(worker=True, allowed_tool_ids=allowed)

    await factory._build(factory.definition_for(request), request)

    prompt = built[0]["system_prompt"]
    assert all(f"- {name}" in prompt for name in listed)
    assert not any(f"- {name}" in prompt for name in unlisted)
    assert (INVENTORY_HEADER in prompt) is bool(listed)


class _Request:
    def __init__(self, tools, system_message):
        self.tools = tools
        self.system_message = system_message

    def override(self, **kwargs):
        return _Request(
            kwargs.get("tools", self.tools), kwargs.get("system_message", self.system_message)
        )


@pytest.mark.asyncio
async def test_live_binding_drops_the_block_once_tool_search_is_gone():
    from app.ai.workflow.middleware import ToolExecutionMiddleware

    block = f"{INVENTORY_HEADER}\nhint\n- read_file — Read a file.\nEnd deferred tools"
    scope = SimpleNamespace(offer=lambda tools: None, turn_is_unresolved=AsyncMock())
    scope.turn_is_unresolved.return_value = False
    seen = []

    async def handler(request):
        seen.append(request)
        return "ok"

    async def no_tool_search():
        return [SimpleNamespace(name="write_file")]

    async def with_tool_search():
        return [SimpleNamespace(name="tool_search")]

    request = _Request([], SystemMessage(content=f"Prompt.\n\n{block}\n\nAfter."))
    await ToolExecutionMiddleware(scope=scope, tool_factory=no_tool_search).awrap_model_call(
        request, handler
    )
    await ToolExecutionMiddleware(scope=scope, tool_factory=with_tool_search).awrap_model_call(
        request, handler
    )

    assert seen[0].system_message.content == "Prompt.\n\nAfter."
    assert INVENTORY_HEADER in seen[1].system_message.content


@pytest.mark.asyncio
async def test_a_worker_restriction_that_removes_tool_search_drops_the_block():
    from app.ai.workflow.middleware import WorkerToolScopeMiddleware

    block = f"{INVENTORY_HEADER}\nhint\n- read_file — Read a file.\nEnd deferred tools"
    seen = []

    async def handler(request):
        seen.append(request)
        return "ok"

    tools = [SimpleNamespace(name="tool_search", metadata={}), SimpleNamespace(name="write_file")]
    middleware = WorkerToolScopeMiddleware(allowed_tool_ids=["write_file"])
    middleware.permits = lambda tool: tool.name == "write_file"

    await middleware.awrap_model_call(
        _Request(tools, SystemMessage(content=f"Prompt.\n\n{block}")), handler
    )

    assert INVENTORY_HEADER not in seen[0].system_message.content


# ---------------------------------------------------------------------------
# Agentic RAG and the direct BaseAgent invocation path
# ---------------------------------------------------------------------------


def _rag_agent(captured):
    from app.ai.agents.rag_agent import RAGAgent
    from app.ai.schemas import AgentMessage, AgentResponse, MessageRole
    from app.core.runtime_modeling import ResolvedRuntimeModelConfig

    agent = object.__new__(RAGAgent)
    agent.settings = type("S", (), {"agentic_preview_chars": 500})()
    agent.agentic_max_iterations = 5
    agent.tools = [SimpleNamespace(name="search_documents")]
    agent.mcp_manager = None
    agent._tools_generation_seen = -1
    agent.agent_config_key = "rag"

    async def fake_invoke(**kwargs):
        captured.update(kwargs)
        return AgentResponse(
            agent_type=AgentType.RAG,
            agent_id="rag_agent",
            message=AgentMessage(role=MessageRole.ASSISTANT, content="answer"),
            metadata={},
        )

    agent._invoke_agentic_rag_model = fake_invoke
    agent._resolve_runtime_model_config = lambda *a, **kw: ResolvedRuntimeModelConfig(
        agent_key="rag",
        provider="gemini",
        model="gemini-2.5-flash",
        temperature=0.7,
        api_key=None,
        key_source="settings",
        source="agent_default",
        capabilities={"supports_vision": False},
    )
    agent._create_fallback_runtime_config = lambda *a, **kw: None
    agent._build_skills_suffix = lambda **kw: ""
    agent._get_tools_for_binding = lambda **kw: [
        SimpleNamespace(name="search_documents", metadata={}),
        SimpleNamespace(name="tool_search", metadata={}),
    ]
    return agent


def _rag_message(**metadata):
    from app.ai.schemas import AgentMessage, MessageRole

    return AgentMessage(
        role=MessageRole.USER,
        content="What is revenue?",
        metadata={"original_query": "What is revenue?", "user_id": "user-1", **metadata},
    )


@pytest.mark.asyncio
async def test_agentic_rag_prompts_carry_the_block_once(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))
    captured: dict = {}

    await _rag_agent(captured)._process_message_agentic(_rag_message(), "conversation-1")

    assert captured["messages"][0].content.count(INVENTORY_HEADER) == 1


@pytest.mark.asyncio
async def test_a_rag_worker_inventory_lists_only_tools_its_scope_lets_it_call(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))
    captured: dict = {}

    await _rag_agent(captured)._process_message_agentic(
        _rag_message(allowed_tool_ids=["tool_search", "search_documents", "write_file"]),
        "conversation-1",
    )

    prompt = captured["messages"][0].content
    assert "- write_file" in prompt
    assert "- read_file" not in prompt


@pytest.mark.asyncio
async def test_a_forced_final_rag_answer_gets_no_block(monkeypatch):
    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))
    captured: dict = {}

    await _rag_agent(captured)._process_message_agentic(
        _rag_message(rag_force_final_response=True, rag_tool_budget_notice="Stop."),
        "conversation-1",
    )

    assert INVENTORY_HEADER not in captured["messages"][0].content


@pytest.mark.asyncio
@pytest.mark.parametrize(("bound", "expected"), [(("tool_search",), 1), (("write_file",), 0)])
async def test_direct_invocation_prepares_the_block_from_bound_tools(
    monkeypatch, bound, expected
):
    from unittest.mock import AsyncMock

    install_search_world(monkeypatch, server=FakeServerCatalog(SERVER_TOOLS))
    agent = _Agent(agent_config_key="chat")
    captured = {}

    class _Stop(Exception):
        pass

    def capture_prompt(persona, has_tool_context, **kwargs):
        captured["prompt"] = BaseAgent._build_system_prompt(
            agent, persona, has_tool_context, **kwargs
        )
        raise _Stop

    monkeypatch.setattr(agent, "_init_tools", AsyncMock())
    monkeypatch.setattr(agent, "_resolve_runtime_model_config", lambda *a, **k: object())
    monkeypatch.setattr(
        agent, "_create_langchain_model_from_runtime", lambda *a, **k: (object(), False)
    )
    monkeypatch.setattr(agent, "_bind_turn_tools", lambda llm, binding: (llm, _offered(*bound)))
    monkeypatch.setattr(agent, "_build_system_prompt", capture_prompt)

    await agent.invoke_model_with_history(
        messages=[HumanMessage(content="hi")],
        conversation_history=[],
        persona=None,
        conversation_id="conversation-1",
        user_id="user-1",
    )

    assert captured["prompt"].count(INVENTORY_HEADER) == expected
