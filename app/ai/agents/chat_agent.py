from typing import TYPE_CHECKING

from ...interfaces.runtime_model_resolver_interface import IRuntimeModelResolver
from ..prompts import CHAT_ANSWER_ONLY_SYSTEM_PROMPT, CHAT_SYSTEM_PROMPT
from ..schemas import AgentType
from .base_agent import BaseAgent, has_tool_context

if TYPE_CHECKING:
    from ...usage.recorder import ModelUsageRecorder
    from ..workflow.specialists import SpecialistDefinition


class ChatAgent(BaseAgent):
    def __init__(
        self,
        runtime_model_resolver: IRuntimeModelResolver | None = None,
        recorder: "ModelUsageRecorder | None" = None,
    ):
        super().__init__(
            agent_config_key="chat",
            runtime_model_resolver=runtime_model_resolver,
            recorder=recorder,
        )

    @property
    def agent_type(self) -> AgentType:
        return AgentType.CHAT

    @property
    def agent_id(self) -> str:
        return "chat_agent"

    def _get_base_system_prompt(self) -> str:
        return CHAT_SYSTEM_PROMPT

    def _get_no_tools_system_prompt(self) -> str:
        return CHAT_ANSWER_ONLY_SYSTEM_PROMPT


def build_chat_specialist_definition(agent: "ChatAgent") -> "SpecialistDefinition":
    """Declare chat_agent as configuration for a ``create_agent`` subgraph.

    The prompt and tool set stay here because they are this agent's domain
    knowledge; the model/tool loop belongs to the framework.
    """
    from ..workflow.specialists import SpecialistDefinition

    async def system_prompt_factory(request) -> str:
        return agent._build_system_prompt(
            request.persona,
            has_tool_context(request.messages),
            user_id=request.user_id,
            device_id=request.device_id,
            **request.extras.get("system_prompt_kwargs", {}),
        )

    async def tool_factory(request) -> list:
        if request.extras.get("disable_tools"):
            # A forced final response must not be able to call another tool.
            return []
        await agent._init_tools()
        return agent._get_tools_for_binding(
            conversation_id=request.conversation_id,
            internal_tools=request.extras.get("internal_tools"),
            user_id=request.user_id,
            device_id=request.device_id,
            include_hand_off=request.extras.get("include_hand_off"),
            excluded_tool_names=request.extras.get("excluded_tool_names"),
        )

    return SpecialistDefinition(
        agent_id="chat_agent",
        agent_type=AgentType.CHAT,
        model_config_key="chat",
        system_prompt_factory=system_prompt_factory,
        tool_factory=tool_factory,
        agent=agent,
        output_policy_ids=("public_content", "artifact_provenance", "tool_message_pairing"),
    )
