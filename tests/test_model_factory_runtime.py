from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from app.ai.model_factory import ModelFactory
from app.core.runtime_modeling import ResolvedRuntimeModelConfig


def _runtime(
    *,
    provider: str = "openai",
    model: str = "gpt-5.6-luna",
    reasoning_effort: str | None = None,
) -> ResolvedRuntimeModelConfig:
    return ResolvedRuntimeModelConfig(
        agent_key="search",
        provider=provider,
        model=model,
        temperature=0.7,
        api_key="test-key",
        key_source="user",
        source="default",
        reasoning_effort=reasoning_effort,
    )


def test_gemini_4_extra_high_is_in_the_provider_request():
    model = ModelFactory.create_model_from_runtime(
        _runtime(provider="gemini", model="gemini-4-neon", reasoning_effort="xhigh")
    )
    request = model._prepare_request([HumanMessage(content="Say hello.")])
    assert request["config"].http_options.extra_body["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "XHIGH"
    }
    assert request["config"].thinking_config.include_thoughts is True


@pytest.fixture
def captured_openai(monkeypatch):
    captured = {}

    def constructor(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr("app.ai.model_factory.ChatOpenAI", constructor)
    return captured


def test_default_gpt_56_reasoning_uses_responses_api(captured_openai):
    ModelFactory.create_model_from_runtime(_runtime())

    assert captured_openai["use_responses_api"] is True
    # A summary is requested even with no explicit effort: the Responses API
    # returns reasoning text only when asked, and without it the turn shows no
    # thinking at all.
    assert captured_openai["reasoning"] == {"summary": "auto"}


@pytest.mark.parametrize(
    ("model_name", "effort", "expected_reasoning"),
    [
        ("gpt-6.1-sol", None, {"summary": "auto"}),
        ("gpt-6.2-sol", None, {"summary": "auto"}),
        ("gpt-6.2-sol", "high", {"summary": "auto", "effort": "high"}),
        ("gpt-6.2-astra", None, {"summary": "auto"}),
        ("gpt-4o", None, None),
        ("provider-new-model-123", None, None),
        ("gpt-5.6-luna", "none", {"effort": "none"}),
    ],
)
async def test_openai_tools_use_responses_on_the_wire(
    monkeypatch, model_name, effort, expected_reasoning
):
    """The real LangChain/OpenAI clients must not send tools to Chat Completions."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    requests = []

    def handle(request):
        requests.append(request)
        if request.url.path != "/v1/responses":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Function tools with reasoning_effort require /v1/responses",
                        "type": "invalid_request_error",
                        "param": "reasoning_effort",
                        "code": None,
                    }
                },
            )
        output = [
            {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Ready.", "annotations": []}],
            }
        ]
        if len(requests) == 1:
            output = [
                {"type": "reasoning", "id": "rs_test", "summary": []},
                {
                    "type": "function_call",
                    "id": "fc_test",
                    "call_id": "call_lookup",
                    "name": "lookup",
                    "arguments": '{"query":"test"}',
                    "status": "completed",
                },
            ]
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 1,
                "model": model_name,
                "status": "completed",
                "output": output,
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            },
        )

    @tool
    def lookup(query: str) -> str:
        """Look up information."""
        return query

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        model = ModelFactory.create_model_from_runtime(
            _runtime(model=model_name, reasoning_effort=effort),
            http_async_client=client,
        )
        bound = model.bind_tools([lookup])
        message = HumanMessage(content="Hello")
        tool_request = await bound.ainvoke([message])
        [call] = tool_request.tool_calls
        tool_result = await lookup.ainvoke(call)
        response = await bound.ainvoke([message, tool_request, tool_result])

    assert [request.url.path for request in requests] == ["/v1/responses", "/v1/responses"]
    payload = json.loads(requests[0].content)
    assert payload["tools"][0]["type"] == "function"
    assert payload["tools"][0]["name"] == "lookup"
    assert payload.get("reasoning") == expected_reasoning
    assert "temperature" not in payload
    followup = json.loads(requests[1].content)["input"]
    assert any(item.get("id") == "rs_test" for item in followup)
    assert {
        "type": "function_call_output", "call_id": "call_lookup", "output": "test"
    } in followup
    assert "Ready." in str(response.content)


def test_gpt_62_rejects_a_stale_none_effort_before_inference():
    from app.core.runtime_modeling import StrictRuntimeResolutionError

    with pytest.raises(StrictRuntimeResolutionError) as error:
        ModelFactory.create_model_from_runtime(
            _runtime(model="gpt-6.2-sol", reasoning_effort="none")
        )

    assert error.value.reason == "unsupported_reasoning_effort"


def test_explicit_openai_reasoning_uses_responses_api_and_preserves_effort(captured_openai):
    ModelFactory.create_model_from_runtime(_runtime(reasoning_effort="high"))

    assert captured_openai["use_responses_api"] is True
    assert captured_openai["reasoning"] == {"effort": "high", "summary": "auto"}


async def test_openai_gateway_can_select_chat_completions(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "openai_use_responses_api", False)
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_test",
                "object": "chat.completion",
                "created": 1,
                "model": "gateway-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Ready."},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        model = ModelFactory.create_model_from_runtime(
            _runtime(model="gateway-model", reasoning_effort="high"), http_async_client=client
        )
        response = await model.ainvoke([HumanMessage(content="Hello")])

    [request] = requests
    assert request.url.path == "/v1/chat/completions"
    payload = json.loads(request.content)
    assert payload["reasoning_effort"] == "high"
    assert payload["temperature"] == 0.7
    assert "reasoning" not in payload
    assert response.content == "Ready."


def test_non_reasoning_openai_model_uses_the_same_transport(captured_openai):
    ModelFactory.create_model_from_runtime(_runtime(model="gpt-4o"))

    assert captured_openai["use_responses_api"] is True
    assert "reasoning" not in captured_openai


def test_provider_default_none_keeps_reasoning_parameters_unset(captured_openai):
    ModelFactory.create_model_from_runtime(_runtime(model="gpt-5.4"))

    assert captured_openai["use_responses_api"] is True
    assert "reasoning" not in captured_openai


def test_image_specialist_requests_image_output_from_gemini():
    from dataclasses import replace

    runtime = _runtime(provider="gemini", model="gemini-3-pro-image")
    model = ModelFactory.create_model_from_runtime(replace(runtime, agent_key="image_generator"))
    request = model._prepare_request([HumanMessage(content="Draw an owl.")])
    assert "IMAGE" in (request["config"].response_modalities or [])
    assert ModelFactory.create_model_from_runtime(runtime).response_modalities is None


def test_gemini_fixed_sampling_applies_to_agent_defaults():
    from app.ai.agent_config import create_langchain_model

    model = create_langchain_model(
        "rag", api_key_override="test", model_override="gemini-3.5-flash-lite"
    )
    assert model.temperature is None


def test_gemini_flash_lite_uses_fixed_sampling():
    model = ModelFactory.create_model_from_runtime(
        _runtime(provider="gemini", model="gemini-3.5-flash-lite", reasoning_effort="low"),
    )
    assert model.temperature is None


async def test_unregistered_openai_model_can_return_a_structured_route():
    from app.ai.workflow.contracts import RoutingDecision

    decision = RoutingDecision(agent_id="chat_agent", confidence=1, reason="Direct answer")

    def handle(request):
        assert request.url.path == "/v1/responses"
        payload = json.loads(request.content)
        assert payload["text"]["format"]["type"] == "json_schema"
        assert "reasoning" not in payload
        return httpx.Response(
            200,
            json={
                "id": "resp_route",
                "object": "response",
                "created_at": 1,
                "model": "provider-new-model-123",
                "status": "completed",
                "text": payload["text"],
                "output": [
                    {
                        "id": "msg_route",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": decision.model_dump_json(),
                                "annotations": [],
                            }
                        ],
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        model = ModelFactory.create_model_from_runtime(
            _runtime(model="provider-new-model-123"), http_async_client=client
        )
        router = model.with_structured_output(RoutingDecision, include_raw=True)
        result = await router.ainvoke([HumanMessage(content="Hello")])

    assert result["parsed"] == decision
    assert result["parsing_error"] is None


def test_gemini_runtime_reasoning_reaches_provider_constructor(monkeypatch):
    captured = {}

    def constructor(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    # The subclass is what this path constructs; patching the plain class
    # would patch a name the factory no longer calls.
    monkeypatch.setattr(
        "app.ai.model_factory.GeminiChatModel", constructor
    )

    ModelFactory.create_model_from_runtime(
        _runtime(
            provider="gemini",
            model="gemini-3-flash-preview",
            reasoning_effort="high",
        )
    )

    assert captured["thinking_level"] == "high"


# --- network timeouts reach the SDK request -------------------------------

_OVERLOADED = {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}


def _recording_transport(requests: list[httpx.Request]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(503, json=_OVERLOADED)

    return httpx.MockTransport(handle)


@pytest.fixture
def no_tracing(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


async def test_openai_default_timeouts_reach_the_request_with_one_attempt(no_tracing):
    import openai

    requests: list[httpx.Request] = []
    async with httpx.AsyncClient(transport=_recording_transport(requests)) as client:
        model = ModelFactory.create_model_from_runtime(
            _runtime(model="gpt-4o-mini", reasoning_effort="none"), http_async_client=client
        )
        with pytest.raises(openai.InternalServerError):
            await model.ainvoke([HumanMessage(content="Hello")])

    assert len(requests) == 1
    assert requests[0].extensions["timeout"] == {
        "connect": 5.0,
        "read": 600.0,
        "write": 600.0,
        "pool": 600.0,
    }


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        (30, {"connect": 30.0, "read": 30.0, "write": 30.0, "pool": 30.0}),
        (
            httpx.Timeout(45.0, connect=2.0),
            {"connect": 2.0, "read": 45.0, "write": 45.0, "pool": 45.0},
        ),
    ],
)
async def test_openai_caller_timeout_override_reaches_the_request(no_tracing, override, expected):
    import openai

    requests: list[httpx.Request] = []
    async with httpx.AsyncClient(transport=_recording_transport(requests)) as client:
        model = ModelFactory.create_model(
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
            timeout=override,
            http_async_client=client,
        )
        with pytest.raises(openai.InternalServerError):
            await model.ainvoke([HumanMessage(content="Hello")])

    assert requests[0].extensions["timeout"] == expected


def test_gemini_default_timeout_reaches_the_request_with_one_attempt(no_tracing):
    requests: list[httpx.Request] = []
    model = ModelFactory.create_model_from_runtime(
        _runtime(provider="gemini", model="gemini-3-flash-preview"),
        client_args={"transport": _recording_transport(requests)},
    )
    with pytest.raises(Exception, match="overloaded"):
        model.invoke([HumanMessage(content="Hello")])

    assert len(requests) == 1
    # The adapter converts seconds to milliseconds; the SDK applies the value to
    # every HTTPX phase and forwards it to the server in seconds.
    assert requests[0].extensions["timeout"] == {
        "connect": 600.0,
        "read": 600.0,
        "write": 600.0,
        "pool": 600.0,
    }
    assert requests[0].headers["x-server-timeout"] == "600"


def test_gemini_caller_timeout_override_reaches_the_request(no_tracing):
    requests: list[httpx.Request] = []
    model = ModelFactory.create_model(
        provider="gemini",
        model="gemini-3-flash-preview",
        api_key="test-key",
        timeout=42,
        client_args={"transport": _recording_transport(requests)},
    )
    with pytest.raises(Exception, match="overloaded"):
        model.invoke([HumanMessage(content="Hello")])

    assert requests[0].extensions["timeout"]["read"] == 42.0
    assert requests[0].headers["x-server-timeout"] == "42"


async def test_legacy_gemini_factory_sends_the_default_timeout(monkeypatch, no_tracing):
    from google.genai import types

    from app.ai.agent_config import create_langchain_model

    model = create_langchain_model("chat", api_key_override="test-key")
    captured: dict = {}

    async def generate_content(**kwargs):
        captured.update(kwargs)
        part = types.Part(text="hi")
        content = types.Content(role="model", parts=[part])
        candidate = types.Candidate(content=content, finish_reason="STOP")
        return types.GenerateContentResponse(candidates=[candidate])

    monkeypatch.setattr(model.client.aio.models, "generate_content", generate_content)
    await model.ainvoke([HumanMessage(content="Hello")])

    http_options = captured["config"].http_options
    assert http_options.timeout == 600_000  # milliseconds on the SDK request
    assert http_options.retry_options.attempts == 0  # SDK retries stay off
