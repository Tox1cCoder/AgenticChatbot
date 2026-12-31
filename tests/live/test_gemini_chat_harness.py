"""Opt-in Gemini calls through the production router and chat workflow."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from app.ai.graph import create_workflow
from app.ai.mcp_servers.widgets_server import widget_create
from app.ai.model_factory import ModelFactory
from app.ai.schemas import WorkflowExecutionRequest
from app.ai.web_research import providers
from app.ai.web_research.service import WebResearchService
from app.ai.web_tools import create_web_search_tool
from app.ai.workflow.inventory import build_routing_inventory
from app.ai.workflow.routing import RoutingContextBuilder, RoutingContextRequest, RoutingService
from app.core.config import settings
from app.core.response_constants import build_bot_metadata
from app.core.rich_placement import finalize_article_content
from app.core.runtime_modeling import ResolvedRuntimeModelConfig
from app.services import widget_runtime

pytestmark = [pytest.mark.live_provider, pytest.mark.asyncio]


@pytest.fixture
def gemini_resolver(gemini_api_key, monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", gemini_api_key)
    # These tests exercise semantic routing and the graph against Gemini. The
    # HTTP release verifier measures latency with the deployed timeout settings.
    monkeypatch.setattr(settings, "routing_timeout_seconds", 30.0)
    monkeypatch.setattr(settings, "routing_attempt_timeout_seconds", 15.0)

    class GeminiResolver:
        def __init__(self):
            self.attempts = []

        def resolve_runtime_config(self, user_id, agent_key, model_request, **kwargs):
            self.attempts.append(agent_key)
            model, reasoning_effort = (
                (settings.router_model, settings.router_thinking_level)
                if agent_key == "router"
                else (settings.chat_agent_model, settings.chat_agent_thinking_level)
            )
            return ResolvedRuntimeModelConfig(
                agent_key=agent_key,
                provider="gemini",
                model=model,
                temperature=0.0,
                api_key=gemini_api_key,
                key_source="env",
                source="default",
                capabilities={"supports_structured_output": True, "supports_reasoning": True},
                reasoning_effort=reasoning_effort,
            )

    return GeminiResolver()


@pytest.mark.parametrize(
    ("mode", "prompt"),
    [
        pytest.param("auto", "What is two plus two? Reply with the digit only.", id="auto-en"),
        pytest.param("answer_only", "Hai cộng hai bằng mấy? Chỉ trả lời bằng chữ số.", id="vi"),
        pytest.param("answer_only", "2足す2はいくつですか。数字だけで答えてください。", id="ja"),
        pytest.param("answer_only", "สองบวกสองเท่ากับเท่าไร ตอบเป็นตัวเลขอย่างเดียว", id="th"),
    ],
)
async def test_gemini_streams_model_routed_direct_answers(gemini_resolver, mode, prompt):
    workflow = create_workflow(
        qdrant_client=MagicMock(),
        embedding_service=MagicMock(),
        checkpointer=InMemorySaver(),
        runtime_model_resolver=gemini_resolver,
    )
    request = WorkflowExecutionRequest(
        message=prompt,
        response_mode=mode,
        conversation_id=str(uuid4()),
        assistant_message_id=str(uuid4()),
        turn_id=str(uuid4()),
    )
    try:
        events = [event async for event in workflow.execute_request_stream(request)]
    finally:
        await workflow.cleanup()

    kinds = [event.type for event in events]
    assert "error" not in kinds
    assert "tool_call_available" not in kinds
    assert kinds.count("complete") == 1
    terminal = next(event.data["response"] for event in events if event.type == "complete")
    assert terminal.error is None
    assert kinds.index("message_delta") < kinds.index("complete")
    answer = "".join(event.data["text"] for event in events if event.type == "message_delta")
    assert int(answer.strip()) == 4
    assert int(terminal.message.content.strip()) == 4
    assert gemini_resolver.attempts == ["router", "chat"]


async def test_gemini_routes_uses_web_evidence_and_cites_it(gemini_resolver, monkeypatch):
    source_url = "https://example.test/status"
    search = AsyncMock(
        return_value={
            "results": [
                {
                    "url": source_url,
                    "title": "Polaris demo status",
                    "content": "The Polaris demo service is operational, with status GREEN.",
                }
            ]
        }
    )
    workflow = create_workflow(
        qdrant_client=MagicMock(),
        embedding_service=MagicMock(),
        checkpointer=InMemorySaver(),
        runtime_model_resolver=gemini_resolver,
        web_research_service=WebResearchService(),
    )
    # The model, graph, web tool, and citation validator are live code. Give
    # the search provider a fixed source so the test does not depend on rankings.
    monkeypatch.setattr(settings, "web_research_enabled", True)
    monkeypatch.setattr(settings, "tavily_api_key", "not-used")
    monkeypatch.setattr(providers, "tavily_client", lambda _key: SimpleNamespace(search=search))
    for agent in (workflow.chat_agent, workflow.search_agent):
        monkeypatch.setattr(agent, "tools", [])
        monkeypatch.setattr(agent, "_init_tools", AsyncMock())
        monkeypatch.setattr(agent, "_get_tools_for_binding", lambda **_: [create_web_search_tool()])

    request = WorkflowExecutionRequest(
        message="Polaris デモの現在の稼働状況をウェブで調べ、出典付きで短く答えてください。",
        conversation_id=str(uuid4()),
        user_id=str(uuid4()),
        assistant_message_id=str(uuid4()),
        turn_id=str(uuid4()),
    )
    try:
        events = [event async for event in workflow.execute_request_stream(request)]
    finally:
        await workflow.cleanup()

    terminal = next(event.data["response"] for event in events if event.type == "complete")
    assert terminal.error is None
    assert search.await_count > 0
    assert any(event.tool_name == "web_search" for event in events)
    assert source_url in terminal.message.content
    assert "web_evidence" in terminal.metadata["validation"]["policy_ids"]


async def test_gemini_authors_an_inline_timeline_without_tools_or_web(gemini_resolver, monkeypatch):
    monkeypatch.setattr(settings, "web_research_enabled", False)
    monkeypatch.setattr(settings, "inline_rich_response_enabled", True)
    workflow = create_workflow(
        qdrant_client=MagicMock(),
        embedding_service=MagicMock(),
        checkpointer=InMemorySaver(),
        runtime_model_resolver=gemini_resolver,
    )
    request = WorkflowExecutionRequest(
        message="Explain to a beginner how glass is recycled from a used bottle into a new one.",
        response_mode="answer_only",
        conversation_id=str(uuid4()),
        assistant_message_id=str(uuid4()),
        turn_id=str(uuid4()),
        inline_rich_response_v1=True,
        answer_visuals_v1=True,
    )
    try:
        events = [event async for event in workflow.execute_request_stream(request)]
    finally:
        await workflow.cleanup()

    terminal = next(event.data["response"] for event in events if event.type == "complete")
    assert terminal.error is None
    assert not any(event.type == "tool_call_available" for event in events)
    assert not any(
        "<!--rich:visual:{" in event.data["text"]
        for event in events
        if event.type == "message_delta"
    )
    visuals = [
        item for item in build_bot_metadata(terminal).get("rich_items", [])
        if item["type"] == "answer_visual"
    ]
    assert visuals, terminal.message.content
    [visual] = visuals
    assert visual["payload"]["variant"] == "steps"
    assert f"<!--rich:{visual['id']}-->" in terminal.message.content


async def test_gemini_creates_an_interactive_visual_in_chat(gemini_resolver, monkeypatch):
    store = widget_runtime.InMemoryWidgetStore()
    monkeypatch.setattr(widget_runtime, "_widget_store", store)
    monkeypatch.setattr(settings, "enable_human_in_the_loop", False)
    monkeypatch.setattr(settings, "inline_rich_response_enabled", True)
    workflow = create_workflow(
        qdrant_client=MagicMock(),
        embedding_service=MagicMock(),
        checkpointer=InMemorySaver(),
        runtime_model_resolver=gemini_resolver,
    )
    tool = StructuredTool.from_function(coroutine=widget_create)
    monkeypatch.setattr(workflow.chat_agent, "_get_tools_for_binding", lambda **_: [tool])
    monkeypatch.setattr(workflow.chat_agent, "_init_tools", AsyncMock())
    monkeypatch.setattr(
        workflow.routing_context_builder,
        "_tool_summary_provider",
        lambda **_: [{"name": tool.name, "description": "Create an interactive inline widget"}],
    )
    request = WorkflowExecutionRequest(
        message="Giải thích lãi kép và thêm một thanh trượt lãi suất trong câu trả lời để tôi thử.",
        conversation_id=str(uuid4()),
        assistant_message_id=str(uuid4()),
        turn_id=str(uuid4()),
        inline_rich_response_v1=True,
    )
    try:
        events = [event async for event in workflow.execute_request_stream(request)]
    finally:
        await workflow.cleanup()

    terminal = next(event.data["response"] for event in events if event.type == "complete")
    assert terminal.error is None
    assert terminal.agent_id == "chat_agent"
    assert any(event.tool_name == "widget_create" for event in events)
    [widget] = await store.list_by_session(request.conversation_id)
    finalize_article_content(terminal, terminal.message.content)
    [mount] = [
        item for item in build_bot_metadata(terminal).get("rich_items", [])
        if item["type"] == "live_widget"
    ]
    assert mount["payload"]["widget_id"] == widget.widget_id
    assert mount["display_policy"] == "inline_or_append"


@pytest.mark.parametrize(
    ("prompt", "expected_web"),
    [
        pytest.param("Giá vàng hôm nay là bao nhiêu?", True, id="vi"),
        pytest.param("今日の金価格はいくらですか？", True, id="ja"),
        pytest.param("ราคาทองวันนี้เท่าไร?", True, id="th"),
        pytest.param("Rewrite in standard English: 'We will be out today.'", False, id="editing"),
        pytest.param("Print https://example.test as a literal string.", False, id="literal-url"),
    ],
)
async def test_gemini_router_classifies_semantic_web_intent(gemini_resolver, prompt, expected_web):
    inventory = build_routing_inventory(
        base_agent_ids=["chat_agent", "search_agent"], custom_agents=None
    )
    builder = RoutingContextBuilder(
        history_provider=None, document_repository=None, settings=settings
    )
    router = RoutingService(
        runtime_model_resolver=gemini_resolver,
        model_factory=ModelFactory,
        settings=settings,
        context_builder=builder,
    )
    context = await builder.build(RoutingContextRequest(message=prompt, inventory=inventory))
    decision = await router.route(
        context, inventory, user_id=None, model_request=None, request_id="live-test"
    )

    assert decision.requires_web is expected_web
    assert (decision.research_mode != "none") is expected_web
    assert decision.requires_tools is expected_web
