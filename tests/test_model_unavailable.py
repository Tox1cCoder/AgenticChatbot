"""A missing or retired model ends the turn with one typed, non-retriable error.

2026-12-18: ``RAG_AGENT_MODEL=gemini-3-pro-preview`` was retired. The RAG agent
wrote ``Error during document exploration (...)`` as its answer, the RAG graph
read that text as the model's answer, and native ``POST /messages/`` returned
201 with an error saved as a successful reply.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.exceptions import ModelNotFoundError

from app.ai.agents.rag_agent import RAGAgent
from app.ai.graph import _stream_failure_event
from app.ai.provider_resilience import (
    MODEL_UNAVAILABLE,
    is_model_unavailable,
    is_model_unavailable_error,
    is_retryable,
    surface_provider_failure,
)
from app.ai.schemas import AgentMessage, MessageRole
from app.ai.workflow.middleware import RuntimeModelMiddleware


class _Http404(Exception):
    status_code = 404


class _Http503(Exception):
    status_code = 503


RETIRED = ModelNotFoundError("This model models/gemini-3-pro-preview is no longer available.")


@pytest.mark.parametrize("exc", [RETIRED, _Http404("not found")])
def test_a_missing_model_is_unavailable_and_never_retried(exc):
    assert is_model_unavailable(exc)
    assert not is_retryable(exc)
    surfaced = surface_provider_failure(exc)
    assert is_model_unavailable_error(surfaced)
    assert (surfaced.status_code, surfaced.error_code) == (503, MODEL_UNAVAILABLE)
    assert "gemini-3-pro-preview" not in surfaced.detail


def test_a_transient_failure_is_not_relabelled():
    exc = _Http503("busy")
    assert not is_model_unavailable(exc)
    assert surface_provider_failure(exc) is exc


def _rag_agent(failure: Exception) -> RAGAgent:
    agent = object.__new__(RAGAgent)
    agent.tools = []
    agent._build_skills_suffix = lambda **_kwargs: ""
    agent._init_tools = AsyncMock()
    agent._get_tools_for_binding = MagicMock(return_value=[])
    agent.prepare_deferred_tool_inventory = AsyncMock(return_value="")
    agent._resolve_runtime_model_config = MagicMock(
        return_value=SimpleNamespace(
            capabilities={"supports_vision": True},
            fallback_config=None,
            provider="gemini",
            model="gemini-3-pro-preview",
            warnings=[],
        )
    )
    agent._invoke_agentic_rag_model = AsyncMock(side_effect=failure)
    return agent


def test_rag_raises_model_unavailable_instead_of_answering():
    agent = _rag_agent(RETIRED)
    message = AgentMessage(role=MessageRole.USER, content="When does the cart leave?")

    with pytest.raises(Exception) as raised:
        asyncio.run(agent._process_message_agentic(message, "conv-1"))

    assert is_model_unavailable_error(raised.value)
    assert raised.value.__cause__ is RETIRED


def test_rag_reraises_other_provider_failures_unchanged():
    failure = _Http503("busy")
    agent = _rag_agent(failure)
    message = AgentMessage(role=MessageRole.USER, content="When does the cart leave?")

    with pytest.raises(_Http503):
        asyncio.run(agent._process_message_agentic(message, "conv-1"))


def test_a_specialist_without_fallback_surfaces_model_unavailable():
    config = SimpleNamespace(fallback_config=None, provider="gemini")
    middleware = RuntimeModelMiddleware(
        runtime_model_resolver=None,
        model_factory=None,
        agent_key="chat",
        user_id=None,
        model_request=None,
    )
    guard = SimpleNamespace(committed=False)

    with pytest.raises(Exception) as raised:
        asyncio.run(middleware._recover(None, None, None, config, guard, RETIRED))

    assert is_model_unavailable_error(raised.value)


def test_the_stream_reports_one_typed_error():
    event = _stream_failure_event(surface_provider_failure(RETIRED), operation="stream")

    assert event.data["status_code"] == 503
    assert event.data["error_code"] == MODEL_UNAVAILABLE
    assert "gemini-3-pro-preview" not in event.data["error"]
