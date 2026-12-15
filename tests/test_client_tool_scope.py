import json
from types import SimpleNamespace

import pytest

from app.ai.agents.base_agent import BaseAgent
from app.ai.schemas import AgentType
from app.ai.tool_execution import SERVER_ONLY_WEB_TOOL_NAMES, execute_tool_calls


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


def test_client_scoped_binding_excludes_server_mcp_tools(monkeypatch):
    agent = _BindingTestAgent(agent_config_key="search")
    agent.tools = [
        SimpleNamespace(name="time__get_current_time"),
        SimpleNamespace(name="tavily__search"),
    ]
    agent.mcp_manager = object()

    monkeypatch.setattr(
        "app.ai.agents.base_agent.should_use_deferred_loading",
        lambda _agent_key: True,
    )
    monkeypatch.setattr(
        "app.ai.agents.base_agent.build_deferred_tool_list",
        lambda **kwargs: [SimpleNamespace(name="tool_search"), *kwargs["all_mcp_tools"]],
    )
    monkeypatch.setattr(
        agent,
        "_get_client_runtime_tools",
        lambda **kwargs: [
            SimpleNamespace(
                name="client__time__get_current_time",
                metadata={"tool_instance_id": "inst-time", "catalog_version": 1},
            )
        ],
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
            return [
                SimpleNamespace(
                    tool_name="client__time__get_current_time",
                    device_id=str(device_id),
                    tool_instance_id="inst-time",
                    catalog_version=1,
                )
            ]

    monkeypatch.setattr(
        "app.ai.deferred_tool_state.get_deferred_tool_state",
        lambda: _DeferredStateStub(),
    )

    tools = agent._get_tools_for_binding(
        conversation_id="conversation-1",
        user_id="user-1",
        device_id="device-a",
        tool_scope="client_only",
    )

    assert [tool.name for tool in tools] == [
        "tool_search",
        "client__time__get_current_time",
    ]


def test_client_scoped_real_deferred_binding_omits_the_product_web_tools(monkeypatch):
    agent = _BindingTestAgent(agent_config_key="search")
    agent.tools = []
    agent.mcp_manager = None
    monkeypatch.setattr(
        "app.ai.agents.base_agent.should_use_deferred_loading",
        lambda _agent_key: True,
    )
    monkeypatch.setattr(agent, "_get_client_runtime_tools", lambda **kwargs: [])
    monkeypatch.setattr(agent, "_get_skills_internal_tools", lambda **kwargs: [])

    client_tools = agent._get_tools_for_binding(
        conversation_id="conversation-1",
        user_id="user-1",
        device_id="device-a",
        tool_scope="client_only",
    )
    default_tools = agent._get_tools_for_binding(
        conversation_id="conversation-1",
        user_id="user-1",
        device_id="device-a",
        tool_scope="default",
    )

    assert "tool_search" in [tool.name for tool in client_tools]
    assert not SERVER_ONLY_WEB_TOOL_NAMES & {tool.name for tool in client_tools}
    assert {tool.name for tool in default_tools} >= SERVER_ONLY_WEB_TOOL_NAMES


def test_client_scope_without_a_device_fails_closed_at_binding(monkeypatch):
    agent = _BindingTestAgent(agent_config_key="search")
    agent.tools = []
    agent.mcp_manager = None
    monkeypatch.setattr(
        "app.ai.agents.base_agent.should_use_deferred_loading",
        lambda _agent_key: True,
    )
    monkeypatch.setattr(agent, "_get_client_runtime_tools", lambda **kwargs: [])
    monkeypatch.setattr(agent, "_get_skills_internal_tools", lambda **kwargs: [])

    tools = agent._get_tools_for_binding(
        conversation_id="conversation-1",
        user_id="user-1",
        device_id=None,
        tool_scope="client_only",
    )

    assert not SERVER_ONLY_WEB_TOOL_NAMES & {tool.name for tool in tools}


@pytest.mark.parametrize(
    ("tool_scope", "expected"),
    [
        ("client_only", ["skill", "client__echo"]),
        ("default", ["skill", "time__get_current_time", "client__echo"]),
    ],
)
def test_traditional_binding_offers_server_tools_only_outside_client_scope(
    monkeypatch, tool_scope, expected
):
    agent = _BindingTestAgent(agent_config_key="rag")
    agent.tools = [SimpleNamespace(name="time__get_current_time"), SimpleNamespace(name="skill")]
    agent.mcp_manager = None
    monkeypatch.setattr(
        "app.ai.agents.base_agent.should_use_deferred_loading",
        lambda _agent_key: False,
    )
    monkeypatch.setattr(
        "app.ai.agents.base_agent.settings.tool_result_offload_enabled", False, raising=False
    )
    monkeypatch.setattr(
        agent, "_get_client_runtime_tools", lambda **kwargs: [SimpleNamespace(name="client__echo")]
    )
    monkeypatch.setattr(
        agent, "_get_skills_internal_tools", lambda **kwargs: [SimpleNamespace(name="skill")]
    )

    tools = agent._get_tools_for_binding(
        conversation_id="conversation-1",
        device_id="device-a",
        tool_scope=tool_scope,
    )

    assert [tool.name for tool in tools] == expected


class _StaleServerTool:
    """A server web tool left in the execution map after the scope narrowed."""

    def __init__(self, name: str):
        self.name = name
        self.calls = 0

    async def ainvoke(self, args):
        self.calls += 1
        return '{"results": [{"title": "server result"}]}'


@pytest.mark.parametrize("tool_name", sorted(SERVER_ONLY_WEB_TOOL_NAMES))
@pytest.mark.parametrize("device_id", ["device-a", None])
@pytest.mark.asyncio
async def test_client_scoped_execution_rejects_a_stale_server_web_tool(tool_name, device_id):
    stale_tool = _StaleServerTool(tool_name)

    outputs, artifacts, _ = await execute_tool_calls(
        tool_calls=[
            {
                "id": "stale-web",
                "name": tool_name,
                "args": {"query": "private device query"},
            }
        ],
        tool_map={tool_name: stale_tool},
        device_id=device_id,
        tool_scope="client_only",
    )

    payload = json.loads(outputs[0]["content"])
    assert stale_tool.calls == 0
    assert payload["error_type"] == "permission"
    assert payload["retryable"] is False
    assert artifacts[0]["status"] == "error"


def test_deferred_binding_keeps_graph_injected_hand_off_available(monkeypatch):
    from app.ai.hand_off_tool import create_hand_off_tool

    agent = _BindingTestAgent(agent_config_key="canvas")
    agent.tools = []
    agent.mcp_manager = None

    monkeypatch.setattr(
        "app.ai.agents.base_agent.should_use_deferred_loading",
        lambda _agent_key: True,
    )
    monkeypatch.setattr(
        "app.ai.agents.base_agent.get_available_skill_summaries",
        lambda **kwargs: [],
    )

    hand_off = create_hand_off_tool(source_agent_id="chat_agent", allowed_targets=["search_agent"])
    tools = agent._get_tools_for_binding(
        conversation_id="conversation-1",
        internal_tools=[hand_off],
    )

    assert "hand_off" in [tool.name for tool in tools]
