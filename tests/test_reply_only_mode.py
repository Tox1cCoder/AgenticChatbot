"""Reply only: an explicit, checkpointed request for an answer-only Chat turn.

Automatic stays the default. Reply only is carried from the API boundary into
the turn's checkpointed ``WorkflowState`` and decided once, inside the existing
route node: Chat with an empty tool list, no router call, and a typed conflict
-- before any model call -- when server policy requires web grounding.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from app.ai.workflow.contracts import AgentTransition, RoutingDecision, TurnIdentity
from app.ai.workflow.graph_builder import make_route_node, reply_only_route
from app.ai.workflow.inventory import build_routing_inventory
from app.ai.workflow.state import build_checkpoint_thread_id
from app.schemas.message import (
    ContinueGenerationRequest,
    InterruptResumeRequest,
    MessageCreate,
)
from app.schemas.workflow import WorkflowExecutionRequest

CONVERSATION_ID = uuid4()


def _identity() -> TurnIdentity:
    return TurnIdentity(
        request_id="request-1",
        turn_id="message-1",
        checkpoint_thread_id=build_checkpoint_thread_id("conversation-1", "message-1"),
    )


def _inventory(*, chat_enabled: bool = True):
    inventory = build_routing_inventory(
        base_agent_ids=["chat_agent", "search_agent"], custom_agents={}
    )
    if chat_enabled:
        return inventory
    agents = tuple(
        agent.model_copy(update={"enabled": False}) if agent.agent_id == "chat_agent" else agent
        for agent in inventory.agents
    )
    return inventory.model_copy(update={"agents": agents})


class _Router:
    def __init__(self) -> None:
        self.route = AsyncMock(
            return_value=RoutingDecision(agent_id="search_agent", confidence=0.9, reason="web")
        )


def _runtime(router, inventory=None):
    async def build_routing_context(state, inv):
        return SimpleNamespace(message="hi", inventory_version=inv.version)

    return SimpleNamespace(
        context=SimpleNamespace(
            routing_service=router,
            inventory=inventory or _inventory(),
            build_routing_context=build_routing_context,
        )
    )


def _state(text: str = "Explain recursion simply.", **extra) -> dict:
    return {"turn_identity": _identity(), "messages": [HumanMessage(content=text)], **extra}


# ----------------------------------------------------------------------
# request types
# ----------------------------------------------------------------------


def test_the_user_message_defaults_to_automatic():
    message = MessageCreate(conversation_id=CONVERSATION_ID, content="hi")
    assert message.response_mode == "auto"


@pytest.mark.parametrize("key", ["response_mode", "responseMode"])
def test_the_user_message_accepts_reply_only_under_either_spelling(key):
    message = MessageCreate.model_validate(
        {"conversationId": str(CONVERSATION_ID), "content": "hi", key: "answer_only"}
    )
    assert message.response_mode == "answer_only"


def test_an_unknown_response_mode_is_rejected():
    with pytest.raises(ValidationError):
        MessageCreate.model_validate(
            {"conversationId": str(CONVERSATION_ID), "content": "hi", "responseMode": "fast"}
        )


@pytest.mark.parametrize("request_type", [InterruptResumeRequest, ContinueGenerationRequest])
def test_resume_and_continue_take_no_new_mode(request_type):
    """They run under the mode the turn's checkpoint recorded."""
    assert "response_mode" not in request_type.model_fields


def test_the_workflow_request_mode_survives_the_ai_layer_conversion():
    from app.services.ai_service import AIService

    request = WorkflowExecutionRequest(message="hi", response_mode="answer_only")

    assert AIService._to_ai_request(request).response_mode == "answer_only"
    assert AIService._to_ai_request(WorkflowExecutionRequest(message="hi")).response_mode == (
        "auto"
    )


@pytest.mark.parametrize("mode", ["auto", "answer_only"])
def test_the_initial_state_checkpoints_the_resolved_mode(mode):
    from app.ai.graph import MultiAgentWorkflow
    from app.ai.schemas import WorkflowExecutionRequest as AIRequest

    workflow = MultiAgentWorkflow.__new__(MultiAgentWorkflow)
    state = workflow._build_initial_state_from_request(
        AIRequest(message="hi", conversation_id="c1", response_mode=mode)
    )

    assert state["response_mode"] == mode


def test_the_response_mode_is_a_declared_workflow_state_channel():
    """Undeclared, LangGraph drops the key and a resumed turn reads Automatic."""
    from app.ai.workflow.state import WorkflowState

    assert "response_mode" in WorkflowState.__annotations__


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "answer_only"])
async def test_the_message_service_populates_the_requested_mode(mode):
    from app.services.message_service import MessageService

    service = MessageService(
        message_repository=SimpleNamespace(),
        conversation_validation_utils=SimpleNamespace(),
        message_validation_utils=SimpleNamespace(),
        ai_service=SimpleNamespace(),
    )
    message = MessageCreate(conversation_id=CONVERSATION_ID, content="hi", response_mode=mode)

    _, _, request = await service._build_user_message_workflow_request(
        message_create_data=message, user_id=uuid4(), conversation=None
    )

    assert request.response_mode == mode


# ----------------------------------------------------------------------
# the route node
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_omitted_mode_keeps_the_automatic_router():
    router = _Router()

    command = await make_route_node()(_state(), _runtime(router))

    router.route.assert_awaited_once()
    assert command.goto == "search_agent"


@pytest.mark.asyncio
async def test_reply_only_enters_chat_without_calling_the_router():
    router = _Router()

    command = await make_route_node()(_state(response_mode="answer_only"), _runtime(router))

    router.route.assert_not_awaited()
    assert command.goto == "chat_agent"
    decision = command.update["routing_decision"]
    assert decision.agent_id == "chat_agent"
    assert decision.requires_web is False
    assert decision.research_mode == "none"
    assert command.update["active_agent_id"] == "chat_agent"
    assert command.update["execution_phase"] == "executing"
    assert command.update["agent_history"] == [
        AgentTransition(from_agent_id=None, to_agent_id="chat_agent", source="router")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Search the web for the latest Python release",
        "What is the current price of gold?",
        "Summarize https://example.com/post",
    ],
)
async def test_reply_only_conflicts_with_mandatory_web_grounding(text):
    router = _Router()

    command = await make_route_node()(_state(text, response_mode="answer_only"), _runtime(router))

    router.route.assert_not_awaited()
    assert command.goto == "finalize"
    assert command.update["execution_phase"] == "failed"
    error = command.update["workflow_error"]
    assert error.code == "response_mode_conflict"
    assert error.retriable is False
    assert error.request_id == "request-1"
    assert error.details == {"reason": "web_grounding_required"}
    assert "routing_decision" not in command.update


@pytest.mark.asyncio
async def test_reply_only_never_substitutes_an_unavailable_chat_agent():
    router = _Router()

    command = await make_route_node()(
        _state(response_mode="answer_only"), _runtime(router, _inventory(chat_enabled=False))
    )

    router.route.assert_not_awaited()
    assert command.goto == "finalize"
    assert command.update["workflow_error"].code == "routing_target_unavailable"


@pytest.mark.asyncio
async def test_reply_only_still_requires_a_wired_runtime():
    command = await make_route_node()(
        _state(response_mode="answer_only"),
        SimpleNamespace(context=SimpleNamespace(routing_service=None, inventory=None)),
    )

    assert command.goto == "finalize"
    assert command.update["workflow_error"].code == "routing_provider_unavailable"


def test_the_helper_leaves_an_automatic_turn_to_the_router():
    assert reply_only_route(_state(), _inventory(), "request-1") is None
    assert reply_only_route(_state(response_mode="auto"), _inventory(), "request-1") is None


def test_the_helper_reads_the_last_user_message_only():
    """Earlier turns are history; only what was asked now decides grounding."""
    state = _state(response_mode="answer_only")
    state["messages"] = [
        HumanMessage(content="What is today's news?"),
        AIMessage(content="Here is the news."),
        HumanMessage(content="Thanks, now explain recursion."),
    ]

    assert reply_only_route(state, _inventory(), "request-1").goto == "chat_agent"


def test_the_conflict_is_typed_and_not_retriable_by_default():
    from app.ai.workflow.errors import RETRIABLE_BY_DEFAULT, workflow_error

    assert RETRIABLE_BY_DEFAULT["response_mode_conflict"] is False
    assert workflow_error("response_mode_conflict", request_id="r").code == (
        "response_mode_conflict"
    )


def test_the_conflict_tells_the_user_to_use_automatic():
    from app.core.response_constants import extract_response_content
    from app.schemas.workflow import WorkflowResponse

    response = WorkflowResponse(
        error={
            "code": "response_mode_conflict",
            "retriable": False,
            "request_id": "r",
            "details": {"reason": "web_grounding_required"},
        }
    )

    content = extract_response_content(response)

    assert "Automatic" in content
    assert "{" not in content


# ----------------------------------------------------------------------
# the specialist request and build
# ----------------------------------------------------------------------


def _request_workflow():
    from app.ai.graph import MultiAgentWorkflow

    workflow = MultiAgentWorkflow.__new__(MultiAgentWorkflow)
    workflow._get_conversation_history = AsyncMock(return_value=[])
    workflow.agents = {"chat_agent": object(), "search_agent": object()}
    workflow.chat_agent = SimpleNamespace(_convert_history_to_langchain_messages=lambda h: [])
    return workflow


@pytest.mark.asyncio
async def test_a_reply_only_chat_request_disables_tools():
    state = {
        "active_agent_id": "chat_agent",
        "messages": [HumanMessage(content="hi")],
        "response_mode": "answer_only",
    }

    request = await _request_workflow()._specialist_request_for("chat_agent", state)

    assert request.extras["disable_tools"] is True


@pytest.mark.asyncio
async def test_an_automatic_chat_request_keeps_its_tools():
    state = {"active_agent_id": "chat_agent", "messages": [HumanMessage(content="hi")]}

    request = await _request_workflow()._specialist_request_for("chat_agent", state)

    assert request.extras["disable_tools"] is False


@pytest.mark.asyncio
async def test_reply_only_only_applies_to_chat():
    state = {
        "active_agent_id": "search_agent",
        "messages": [HumanMessage(content="hi")],
        "response_mode": "answer_only",
    }

    request = await _request_workflow()._specialist_request_for("search_agent", state)

    assert request.extras["disable_tools"] is False


@pytest.mark.asyncio
async def test_reply_only_binds_no_tool_initially_or_on_refresh_and_calls_once(monkeypatch):
    """Rich authoring tools would otherwise be added to an empty tool list."""
    from langchain_core.tools import tool

    from app.ai.workflow import specialists
    from tests.test_specialist_subgraph_execution import _factory, _request, scripted_model

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        return "found"

    monkeypatch.setattr(specialists.app_settings, "inline_rich_response_enabled", True)
    seen_tools: list[list] = []

    def tool_factory(request):
        return [] if request.extras.get("disable_tools") else [lookup]

    model = scripted_model([AIMessage(content="Recursion is a function calling itself.")])
    compiled_with: list[list] = []

    def agent_builder(**kwargs):
        compiled_with.append(list(kwargs["tools"]))
        return specialists._default_agent_builder(**kwargs)

    factory = _factory(model, agent_builder=agent_builder)
    definition = factory._definitions["chat_agent"]
    factory._definitions["chat_agent"] = specialists.SpecialistDefinition(
        **{**definition.__dict__, "tool_factory": tool_factory}
    )
    original_visibility = specialists.AnswerVisibilityMiddleware.visibility_for

    def record_visibility(self, tools):
        seen_tools.append(list(tools))
        return original_visibility(self, tools)

    monkeypatch.setattr(specialists.AnswerVisibilityMiddleware, "visibility_for", record_visibility)
    context = {"inline_rich_response_v1": True, "answer_visuals_v1": True}
    request = _request(state={"context": context}, extras={"disable_tools": True})

    outcome = await factory.invoke(request)

    assert compiled_with == [[]]
    assert model.bound_tools == []
    assert seen_tools == [[]]
    assert model.call_count == 1
    assert outcome.response.message.content == "Recursion is a function calling itself."


@pytest.mark.asyncio
async def test_automatic_chat_still_offers_its_tools():
    """The control for the test above: the same factory binds tools without the flag."""
    from langchain_core.tools import tool

    from tests.test_specialist_subgraph_execution import _factory, _request, scripted_model

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        return "found"

    model = scripted_model([AIMessage(content="Answer.")])
    factory = _factory(model, tools=[lookup])

    await factory.invoke(_request())

    assert [tool.name for tool in model.bound_tools] == ["lookup"]


# ----------------------------------------------------------------------
# the Chat prompt for a turn with no tools
# ----------------------------------------------------------------------

_TOOL_ADVERTISING = (
    "web_search",
    "web_open",
    "tool_search",
    "Call tools proactively",
    "TOOLS AND ENVIRONMENT",
)


async def _chat_prompt_for(state: dict) -> str:
    from app.ai.agents.chat_agent import ChatAgent, build_chat_specialist_definition

    request = await _request_workflow()._specialist_request_for("chat_agent", state)
    definition = build_chat_specialist_definition(ChatAgent())
    return await definition.system_prompt_factory(request)


@pytest.mark.asyncio
async def test_a_reply_only_chat_prompt_advertises_no_tools_and_says_so():
    """An unbound tool the prompt names is a search the model promises and cannot run."""
    prompt = await _chat_prompt_for(
        {
            "active_agent_id": "chat_agent",
            "messages": [HumanMessage(content="hi")],
            "response_mode": "answer_only",
        }
    )

    assert "No tools are available this turn" in prompt
    for line in _TOOL_ADVERTISING:
        assert line not in prompt


@pytest.mark.asyncio
async def test_an_automatic_chat_prompt_still_advertises_its_tools():
    prompt = await _chat_prompt_for(
        {"active_agent_id": "chat_agent", "messages": [HumanMessage(content="hi")]}
    )

    assert "No tools are available this turn" not in prompt
    for line in _TOOL_ADVERTISING:
        assert line in prompt
