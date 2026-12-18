"""Task 7 — per-user attribution of model usage across the workflow.

These tests verify that every real provider attempt made by the workflow, the
router, title generation, and suggestion generation is recorded exactly once,
attributed to the correct user/conversation/request-message via the bound
``UsageContext``, and grouped under one ``operation_id`` per logical
invocation. A later tool-loop invocation (a new call to
``invoke_model_with_history``) must start a new operation, and deterministic
short-circuits that make no provider call must record zero events.

The tests wire a real :class:`ModelUsageRecorder` to an in-memory spy
repository so they can assert on the exact :class:`RecordEventCommand`s the
recorder would persist — the same seam the recorder's own tests use.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from prometheus_client import CollectorRegistry

from app.ai.agents.base_agent import BaseAgent
from app.ai.schemas import AgentType
from app.core.config import settings
from app.core.runtime_modeling import ResolvedRuntimeModelConfig, RuntimeFallbackConfig
from app.observability.model_usage import ModelUsageMetrics
from app.repositories.model_usage import RecordEventCommand, RecordResult
from app.services.event_streaming.events import make_event
from app.usage import (
    UsageContext,
    bind_usage_context,
    current_usage_context,
)
from app.usage.recorder import ModelUsageRecorder

# --------------------------------------------------------------------------
# Spies and doubles
# --------------------------------------------------------------------------


class SpyRepository:
    """In-memory double capturing every recorded command."""

    def __init__(self) -> None:
        self.commands: list[RecordEventCommand] = []

    def record_event(self, command: RecordEventCommand) -> RecordResult:
        self.commands.append(command)
        return RecordResult(inserted=True, event_id=uuid4())


def make_recorder() -> tuple[ModelUsageRecorder, SpyRepository]:
    repo = SpyRepository()
    recorder = ModelUsageRecorder(
        repository=repo,
        enqueue_failed_write=lambda payload: None,
        metrics=ModelUsageMetrics(registry=CollectorRegistry()),
    )
    return recorder, repo


class FakeLLM:
    """Async model double whose per-call behaviour is scripted."""

    def __init__(self, behaviors: list[tuple[str, object]]) -> None:
        self._behaviors = list(behaviors)
        self.calls = 0

    async def ainvoke(self, messages, config=None):
        self.calls += 1
        kind, payload = self._behaviors.pop(0)
        if kind == "raise":
            raise payload
        return payload


class _FakeGenResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModels:
    def __init__(self, response=None, raises: Exception | None = None) -> None:
        self._response = response
        self._raises = raises
        self.calls = 0

    def generate_content(self, **_kwargs):
        self.calls += 1
        if self._raises is not None:
            raise self._raises
        return self._response


class FakeGeminiClient:
    def __init__(self, response=None, raises: Exception | None = None) -> None:
        self.models = _FakeModels(response=response, raises=raises)


class StubAgent(BaseAgent):
    """Concrete BaseAgent whose provider setup is stubbed out per-test."""

    agent_type = AgentType.CHAT
    agent_id = "chat_agent"

    def _init_gemini(self) -> None:
        self.gemini_client = None
        self.langchain_model = None

    def _get_base_system_prompt(self) -> str:
        return "system"


def make_agent(
    *,
    recorder: ModelUsageRecorder | None,
    fake_llm: FakeLLM,
    runtime_config: ResolvedRuntimeModelConfig,
) -> StubAgent:
    agent = StubAgent(recorder=recorder)

    async def _init_tools() -> None:
        return None

    async def _preflight(*_args, **_kwargs):
        return None

    agent._init_tools = _init_tools  # type: ignore[method-assign]
    agent._resolve_runtime_model_config = (  # type: ignore[method-assign]
        lambda user_id, model_request=None: runtime_config
    )
    agent._create_langchain_model_from_runtime = (  # type: ignore[method-assign]
        lambda rc, **_kwargs: (fake_llm, False)
    )
    agent._get_llm_with_tools = lambda llm, **_kwargs: llm  # type: ignore[method-assign]
    agent._get_tools_for_binding = lambda **_kwargs: []  # type: ignore[method-assign]
    agent._preflight_model_request = _preflight  # type: ignore[method-assign]
    agent._build_system_prompt = lambda *a, **k: "system"  # type: ignore[method-assign]
    return agent


def gemini_runtime(*, with_fallback: bool = False) -> ResolvedRuntimeModelConfig:
    fallback = (
        RuntimeFallbackConfig(
            provider="openai",
            model="gpt-4o-mini",
            temperature=1.0,
            api_key="fallback-key",
            key_source="test",
        )
        if with_fallback
        else None
    )
    return ResolvedRuntimeModelConfig(
        agent_key="chat",
        provider="gemini",
        model="gemini-3-flash-preview",
        temperature=1.0,
        api_key="primary-key",
        key_source="test",
        source="test",
        fallback_config=fallback,
    )


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch):
    from app.ai import provider_resilience

    async def _skip(_delay):
        return None

    monkeypatch.setattr(provider_resilience, "_sleep", _skip)
    monkeypatch.setattr(settings, "llm_max_retries", 2)


# --------------------------------------------------------------------------
# Step 3 — provider-attempt wrapping in BaseAgent._ainvoke_with_retries
# --------------------------------------------------------------------------


async def test_generic_retries_record_one_attempt_each_under_one_operation():
    recorder, repo = make_recorder()
    fake_llm = FakeLLM(
        [
            ("raise", ConnectionError("boom-1")),
            ("raise", ConnectionError("boom-2")),
            ("ok", AIMessage(content="ok")),
        ]
    )
    agent = make_agent(recorder=recorder, fake_llm=fake_llm, runtime_config=gemini_runtime())

    from app.usage import begin_usage_operation

    with (
        bind_usage_context(UsageContext(user_id=uuid4(), operation="workflow")),
        begin_usage_operation() as op,
    ):
        response = await agent._ainvoke_with_retries(
            fake_llm,
            [HumanMessage(content="hi")],
            operation=op,
            provider="gemini",
            model="gemini-3-flash-preview",
        )

    assert isinstance(response, AIMessage)
    assert fake_llm.calls == 3
    assert len(repo.commands) == 3
    assert {c.operation_id for c in repo.commands} == {op.operation_id}
    assert [c.attempt for c in repo.commands] == [1, 2, 3]
    assert [c.status for c in repo.commands] == ["error", "error", "success"]
    assert all(c.provider == "gemini" for c in repo.commands)
    assert all(c.model == "gemini-3-flash-preview" for c in repo.commands)
    assert all(c.context.operation == "workflow" for c in repo.commands)


async def test_cancelled_provider_call_records_cancelled_attempt_and_reraises():
    recorder, repo = make_recorder()
    fake_llm = FakeLLM([("raise", asyncio.CancelledError())])
    agent = make_agent(recorder=recorder, fake_llm=fake_llm, runtime_config=gemini_runtime())

    from app.usage import begin_usage_operation

    with (
        bind_usage_context(UsageContext(user_id=uuid4(), operation="workflow")),
        begin_usage_operation() as op,
        pytest.raises(asyncio.CancelledError),
    ):
        await agent._ainvoke_with_retries(
            fake_llm,
            [HumanMessage(content="hi")],
            operation=op,
            provider="gemini",
            model="gemini-3-flash-preview",
        )

    assert len(repo.commands) == 1
    assert repo.commands[0].status == "cancelled"


async def test_recorder_absent_behaves_exactly_as_today():
    fake_llm = FakeLLM([("ok", AIMessage(content="ok"))])
    agent = make_agent(recorder=None, fake_llm=fake_llm, runtime_config=gemini_runtime())

    # No recorder and no operation: identical to the pre-instrumentation path.
    response = await agent._ainvoke_with_retries(fake_llm, [HumanMessage(content="hi")])

    assert isinstance(response, AIMessage)
    assert fake_llm.calls == 1


# --------------------------------------------------------------------------
# Step 3 — one operation spans context-overflow retry and provider fallback
# --------------------------------------------------------------------------


async def _run_invoke(agent: StubAgent, *, user_id: UUID, conversation_id: UUID, request_id: UUID):
    context = UsageContext(
        user_id=user_id,
        conversation_id=conversation_id,
        request_message_id=request_id,
        operation="workflow",
    )
    with bind_usage_context(context):
        return await agent.invoke_model_with_history(
            messages=[HumanMessage(content="hi")],
            conversation_history=[],
            persona=None,
            conversation_id=str(conversation_id),
            user_id=str(user_id),
        )


async def test_context_overflow_retry_shares_operation_with_first_attempt(monkeypatch):
    monkeypatch.setattr(settings, "context_overflow_retry_enabled", True)
    recorder, repo = make_recorder()
    fake_llm = FakeLLM(
        [
            ("raise", RuntimeError("maximum context length exceeded")),
            ("ok", AIMessage(content="ok")),
        ]
    )
    agent = make_agent(recorder=recorder, fake_llm=fake_llm, runtime_config=gemini_runtime())

    user_id, conversation_id, request_id = uuid4(), uuid4(), uuid4()
    await _run_invoke(
        agent, user_id=user_id, conversation_id=conversation_id, request_id=request_id
    )

    assert len(repo.commands) == 2
    assert len({c.operation_id for c in repo.commands}) == 1
    assert [c.attempt for c in repo.commands] == [1, 2]
    assert [c.status for c in repo.commands] == ["error", "success"]
    assert all(c.provider == "gemini" for c in repo.commands)
    # Attribution flows from the bound context, not from arguments to the recorder.
    for command in repo.commands:
        assert command.context.user_id == user_id
        assert command.context.conversation_id == conversation_id
        assert command.context.request_message_id == request_id
        assert command.context.operation == "workflow"
        assert command.context.agent_id == "chat_agent"


async def test_provider_fallback_records_under_shared_operation_with_new_provider(monkeypatch):
    monkeypatch.setattr(settings, "context_overflow_retry_enabled", True)
    recorder, repo = make_recorder()
    fake_llm = FakeLLM(
        [
            ("raise", ConnectionError("primary down 1")),
            ("raise", ConnectionError("primary down 2")),
            ("raise", ConnectionError("primary down 3")),
            ("ok", AIMessage(content="fallback ok")),
        ]
    )
    agent = make_agent(
        recorder=recorder,
        fake_llm=fake_llm,
        runtime_config=gemini_runtime(with_fallback=True),
    )

    await _run_invoke(agent, user_id=uuid4(), conversation_id=uuid4(), request_id=uuid4())

    assert len(repo.commands) == 4
    assert len({c.operation_id for c in repo.commands}) == 1
    assert [c.attempt for c in repo.commands] == [1, 2, 3, 4]
    assert [c.provider for c in repo.commands] == ["gemini", "gemini", "gemini", "openai"]
    assert [c.model for c in repo.commands] == [
        "gemini-3-flash-preview",
        "gemini-3-flash-preview",
        "gemini-3-flash-preview",
        "gpt-4o-mini",
    ]
    assert [c.status for c in repo.commands] == ["error", "error", "error", "success"]


async def test_a_legacy_turn_that_breaks_after_text_is_not_replayed_by_any_recovery(
    monkeypatch,
):
    """The reasoning-summary retry, compaction, and fallback all replay the answer."""
    from app.core.exceptions.http import CustomHTTPException
    from tests.test_answer_stream_guard import ScriptedProvider, _dropped

    monkeypatch.setattr(settings, "context_overflow_retry_enabled", True)
    provider = ScriptedProvider(
        label="legacy", scripts=[["Hel", _dropped()], ["Recovered"]], streaming=True
    )
    agent = make_agent(
        recorder=None,
        fake_llm=provider,
        runtime_config=gemini_runtime(with_fallback=True),
    )

    with pytest.raises(CustomHTTPException) as raised:
        await _run_invoke(agent, user_id=uuid4(), conversation_id=uuid4(), request_id=uuid4())

    assert raised.value.status_code == 503
    assert raised.value.error_code == "provider_stream_interrupted"
    assert provider.calls == 1


async def test_a_legacy_fallback_gets_its_own_retries_after_a_permanent_primary_error():
    """The primary's 401 must not decide whether the fallback's own failure is retried."""
    import httpx
    import openai

    response = httpx.Response(401, request=httpx.Request("POST", "https://x.test"))
    fake_llm = FakeLLM(
        [
            ("raise", openai.AuthenticationError("bad key", response=response, body=None)),
            ("raise", ConnectionError("fallback blip")),
            ("ok", AIMessage(content="fallback ok")),
        ]
    )
    agent = make_agent(
        recorder=None, fake_llm=fake_llm, runtime_config=gemini_runtime(with_fallback=True)
    )

    response_message = await _run_invoke(
        agent, user_id=uuid4(), conversation_id=uuid4(), request_id=uuid4()
    )

    assert fake_llm.calls == 3
    assert response_message.message.content == "fallback ok"


async def test_later_tool_loop_invocation_starts_a_new_operation():
    recorder, repo = make_recorder()
    fake_llm = FakeLLM([("ok", AIMessage(content="one")), ("ok", AIMessage(content="two"))])
    agent = make_agent(recorder=recorder, fake_llm=fake_llm, runtime_config=gemini_runtime())

    user_id, conversation_id, request_id = uuid4(), uuid4(), uuid4()
    await _run_invoke(
        agent, user_id=user_id, conversation_id=conversation_id, request_id=request_id
    )
    await _run_invoke(
        agent, user_id=user_id, conversation_id=conversation_id, request_id=request_id
    )

    assert len(repo.commands) == 2
    assert len({c.operation_id for c in repo.commands}) == 2
    # Each fresh invocation restarts attempt numbering at 1.
    assert [c.attempt for c in repo.commands] == [1, 1]


async def test_concurrent_users_keep_separate_attribution():
    recorder, repo = make_recorder()

    async def one_user() -> UUID:
        user_id = uuid4()
        fake_llm = FakeLLM([("ok", AIMessage(content="ok"))])
        agent = make_agent(recorder=recorder, fake_llm=fake_llm, runtime_config=gemini_runtime())
        await _run_invoke(agent, user_id=user_id, conversation_id=uuid4(), request_id=uuid4())
        return user_id

    user_ids = await asyncio.gather(*(one_user() for _ in range(6)))

    recorded_users = {c.context.user_id for c in repo.commands}
    assert recorded_users == set(user_ids)
    assert len(repo.commands) == 6


# --------------------------------------------------------------------------
# Step 5 — router instrumentation
# --------------------------------------------------------------------------


def _routing_service_for(recorder, *, decision=None, error=None):
    """Build a real RoutingService whose only fake is the provider transport."""
    from app.ai.workflow.routing import RoutingDecisionValidator, RoutingService

    class _Structured:
        def __init__(self, owner):
            self._owner = owner

        async def ainvoke(self, messages, config=None):
            self._owner.calls += 1
            if error is not None:
                raise error
            return {"raw": SimpleNamespace(content=""), "parsed": decision, "parsing_error": None}

    class _Model:
        def __init__(self):
            self.calls = 0

        def with_structured_output(self, schema, **kwargs):
            return _Structured(self)

    class _Resolver:
        def resolve_runtime_config(
            self,
            user_id,
            agent_key,
            request_override=None,
            *,
            require_capabilities=frozenset(),
            allow_provider_fallback=True,
        ):
            return ResolvedRuntimeModelConfig(
                agent_key="router",
                provider="gemini",
                model=settings.router_model,
                temperature=1.0,
                api_key="key",
                key_source="user",
                source="default",
                capabilities={"supports_structured_output": True},
            )

    model = _Model()

    class _Factory:
        @staticmethod
        def create_model_from_runtime(config, **kwargs):
            return model

    return RoutingService(
        runtime_model_resolver=_Resolver(),
        model_factory=_Factory(),
        settings=settings,
        validator=RoutingDecisionValidator(),
        usage_recorder=recorder,
    ), model


async def _route(service, content: str) -> str:
    """One routing call the way the graph makes it: bounded context, then route."""
    from app.ai.workflow.inventory import build_routing_inventory
    from app.ai.workflow.routing import RoutingContextBuilder, RoutingContextRequest

    inventory = build_routing_inventory(
        base_agent_ids=["chat_agent", "search_agent"], custom_agents={}
    )
    context = await RoutingContextBuilder(
        history_provider=None, document_repository=None, settings=settings
    ).build(RoutingContextRequest(message=content, inventory=inventory))
    decision = await service.route(
        context, inventory, user_id=None, model_request=None, request_id="request-1"
    )
    return decision.agent_id


async def test_router_records_one_success_attempt():
    from app.ai.workflow.contracts import RoutingDecision

    recorder, repo = make_recorder()
    service, _ = _routing_service_for(
        recorder,
        decision=RoutingDecision(agent_id="search_agent", confidence=0.9, reason="current news"),
    )

    with bind_usage_context(UsageContext(user_id=uuid4(), operation="workflow")):
        result = await _route(service, "find the news")

    assert result == "search_agent"
    assert len(repo.commands) == 1
    command = repo.commands[0]
    assert command.provider == "gemini"
    assert command.model == settings.router_model
    assert command.context.operation == "router"
    assert command.context.agent_id == "router"
    assert command.status == "success"


async def test_router_provider_error_records_every_attempt_and_never_defaults():
    """Both bounded attempts are recorded; neither substitutes chat_agent."""
    from app.ai.workflow.contracts import WorkflowRoutingException

    recorder, repo = make_recorder()
    service, model = _routing_service_for(recorder, error=ConnectionError("gemini down"))

    with (
        bind_usage_context(UsageContext(user_id=uuid4(), operation="workflow")),
        pytest.raises(WorkflowRoutingException) as exc,
    ):
        await _route(service, "find the news")

    assert exc.value.error.code == "routing_provider_unavailable"
    assert model.calls == 2
    assert len(repo.commands) == 2
    assert {command.status for command in repo.commands} == {"error"}
    assert {command.context.operation for command in repo.commands} == {"router"}


async def test_router_records_zero_events_when_no_provider_call_is_made():
    """A strict-resolution failure fails closed before any provider attempt."""
    from app.ai.workflow.contracts import WorkflowRoutingException
    from app.ai.workflow.routing import RoutingDecisionValidator, RoutingService
    from app.core.runtime_modeling import StrictRuntimeResolutionError

    recorder, repo = make_recorder()

    class _Resolver:
        def resolve_runtime_config(self, *args, **kwargs):
            raise StrictRuntimeResolutionError("missing_credentials", "no router key")

    service = RoutingService(
        runtime_model_resolver=_Resolver(),
        model_factory=SimpleNamespace(create_model_from_runtime=lambda config, **kw: None),
        settings=settings,
        validator=RoutingDecisionValidator(),
        usage_recorder=recorder,
    )

    with (
        bind_usage_context(UsageContext(user_id=uuid4(), operation="workflow")),
        pytest.raises(WorkflowRoutingException) as exc,
    ):
        await _route(service, "hi")

    assert exc.value.error.code == "routing_provider_unavailable"
    assert repo.commands == []


# --------------------------------------------------------------------------
# Step 4 — title generation instrumentation (AIService method)
# --------------------------------------------------------------------------


def _title_service(recorder):
    from app.services.ai_service import AIService

    service = AIService.__new__(AIService)
    service.workflow = SimpleNamespace(model_usage_recorder=recorder)
    return service


async def test_generate_title_records_one_attempt(monkeypatch):
    recorder, repo = make_recorder()
    service = _title_service(recorder)

    fake_llm = FakeLLM([("ok", AIMessage(content="A Concise Title"))])
    monkeypatch.setattr(
        "app.ai.agent_config.create_langchain_model",
        lambda **_kwargs: fake_llm,
    )

    user_id, conversation_id = uuid4(), uuid4()
    title = await service.generate_conversation_title(
        "Tell me about the history of Rome",
        user_id=user_id,
        conversation_id=conversation_id,
    )

    assert title == "A Concise Title"
    assert len(repo.commands) == 1
    command = repo.commands[0]
    assert command.provider == "gemini"
    assert command.context.operation == "title_generation"
    assert command.context.agent_id == "title_generator"
    assert command.context.user_id == user_id
    assert command.context.conversation_id == conversation_id
    assert command.status == "success"


async def test_generate_title_records_error_attempt_but_still_falls_back(monkeypatch):
    recorder, repo = make_recorder()
    service = _title_service(recorder)

    fake_llm = FakeLLM([("raise", RuntimeError("title model down"))])
    monkeypatch.setattr(
        "app.ai.agent_config.create_langchain_model",
        lambda **_kwargs: fake_llm,
    )

    long_message = "x" * 80
    title = await service.generate_conversation_title(long_message, user_id=uuid4())

    # Fallback to a truncated title still happens even though the call failed.
    assert title.endswith("...")
    assert len(repo.commands) == 1
    assert repo.commands[0].status == "error"
    assert repo.commands[0].context.operation == "title_generation"


async def test_generate_title_without_recorder_still_works(monkeypatch):
    service = _title_service(None)
    fake_llm = FakeLLM([("ok", AIMessage(content="No Recorder Title"))])
    monkeypatch.setattr(
        "app.ai.agent_config.create_langchain_model",
        lambda **_kwargs: fake_llm,
    )

    title = await service.generate_conversation_title("hello", user_id=uuid4())
    assert title == "No Recorder Title"


# --------------------------------------------------------------------------
# Step 4 — suggestion generation instrumentation
# --------------------------------------------------------------------------


async def test_suggestions_record_one_attempt_and_skip_on_cache_hit():
    from app.ai.suggestion_generator import SuggestionGenerator

    recorder, repo = make_recorder()
    generator = SuggestionGenerator.__new__(SuggestionGenerator)
    generator.model_name = "gemini-3-flash-preview"
    generator._suggestion_cache = {}
    generator.client = FakeGeminiClient(response=_FakeGenResponse('["What next?", "Why?"]'))

    usage_context = UsageContext(
        user_id=uuid4(),
        conversation_id=uuid4(),
        request_message_id=uuid4(),
        operation="suggestions",
        agent_id="suggestion_generator",
    )

    first = await generator.generate_suggestions(
        "user query",
        "assistant response",
        usage_context=usage_context,
        recorder=recorder,
    )
    assert first == ["What next?", "Why?"]
    assert len(repo.commands) == 1
    command = repo.commands[0]
    assert command.provider == "gemini"
    assert command.context.operation == "suggestions"
    assert command.context.agent_id == "suggestion_generator"

    # Identical inputs hit the in-memory cache: no second provider call recorded.
    second = await generator.generate_suggestions(
        "user query",
        "assistant response",
        usage_context=usage_context,
        recorder=recorder,
    )
    assert second == ["What next?", "Why?"]
    assert len(repo.commands) == 1


async def test_suggestions_without_recorder_behave_as_today():
    from app.ai.suggestion_generator import SuggestionGenerator

    generator = SuggestionGenerator.__new__(SuggestionGenerator)
    generator.model_name = "gemini-3-flash-preview"
    generator._suggestion_cache = {}
    generator.client = FakeGeminiClient(response=_FakeGenResponse("[]"))

    result = await generator.generate_suggestions("q", "r")
    assert result == []


# --------------------------------------------------------------------------
# Step 2 — AI service boundary binds attribution context
# --------------------------------------------------------------------------


class CtxCapturingWorkflow:
    def __init__(self) -> None:
        self.captured: UsageContext | None = None
        self.model_usage_recorder = None

    async def execute_request(self, _ai_request):
        self.captured = current_usage_context()
        return None

    async def execute_request_stream(self, _ai_request):
        self.captured = current_usage_context()
        yield make_event("complete", sequence=0, data={"response": None})

    async def resume_with_decisions_stream(self, **_kwargs):
        self.captured = current_usage_context()
        yield make_event("complete", sequence=0, data={"response": None})


def _ai_service(workflow, *, checkpointer=None):
    from app.services.ai_service import AIService

    service = AIService.__new__(AIService)
    service.workflow = workflow
    service.checkpointer = checkpointer
    service.conversation_repository = None
    service._prepare_request = lambda request: request
    service._to_ai_request = lambda request: request
    service._to_ai_decisions = lambda decisions: decisions
    return service


def _workflow_request(*, user_id, conversation_id, user_message_id, thread_id="thread-x"):
    from app.schemas.workflow import WorkflowExecutionRequest

    return WorkflowExecutionRequest(
        message="hello",
        conversation_id=str(conversation_id),
        user_id=str(user_id),
        user_message_id=str(user_message_id),
        thread_id=thread_id,
    )


async def test_execute_request_binds_workflow_usage_context():
    workflow = CtxCapturingWorkflow()
    service = _ai_service(workflow)
    user_id, conversation_id, user_message_id = uuid4(), uuid4(), uuid4()

    await service.execute_request(
        _workflow_request(
            user_id=user_id, conversation_id=conversation_id, user_message_id=user_message_id
        )
    )

    captured = workflow.captured
    assert captured is not None
    assert captured.user_id == user_id
    assert captured.conversation_id == conversation_id
    assert captured.request_message_id == user_message_id
    assert captured.correlation_id == "thread-x"
    assert captured.operation == "workflow"


async def test_execute_request_stream_binds_context_for_whole_body():
    workflow = CtxCapturingWorkflow()
    service = _ai_service(workflow)
    user_id, conversation_id, user_message_id = uuid4(), uuid4(), uuid4()

    events = [
        event
        async for event in service.execute_request_stream(
            _workflow_request(
                user_id=user_id,
                conversation_id=conversation_id,
                user_message_id=user_message_id,
            )
        )
    ]

    assert events  # stream produced at least the terminal complete event
    captured = workflow.captured
    assert captured.user_id == user_id
    assert captured.request_message_id == user_message_id
    assert captured.operation == "workflow"


async def test_execute_request_stream_can_close_from_another_task_context():
    closed = asyncio.Event()
    captured: list[UsageContext] = []

    async def source(_request):
        try:
            captured.append(current_usage_context())
            yield make_event("message_delta", sequence=1, data={"content": "hello"})
            await asyncio.Event().wait()
        finally:
            captured.append(current_usage_context())
            closed.set()

    workflow = SimpleNamespace(execute_request_stream=source, model_usage_recorder=None)
    service = _ai_service(workflow)
    user_id, conversation_id, user_message_id = uuid4(), uuid4(), uuid4()
    stream = service.execute_request_stream(
        _workflow_request(
            user_id=user_id,
            conversation_id=conversation_id,
            user_message_id=user_message_id,
        )
    )

    assert (await anext(stream)).type == "message_delta"
    await asyncio.create_task(stream.aclose())
    await asyncio.wait_for(closed.wait(), timeout=0.1)

    assert [context.operation for context in captured] == ["workflow", "workflow"]
    assert current_usage_context().operation == "unknown"


async def test_resume_interrupted_stream_binds_context_from_authenticated_args():
    workflow = CtxCapturingWorkflow()
    service = _ai_service(workflow, checkpointer=object())
    user_id, conversation_id = uuid4(), uuid4()

    events = [
        event
        async for event in service.resume_interrupted_execution_stream(
            thread_id=str(conversation_id),
            decisions=[],
            user_id=user_id,
            conversation_id=conversation_id,
        )
    ]

    assert events
    captured = workflow.captured
    assert captured.user_id == user_id
    assert captured.conversation_id == conversation_id
    assert captured.operation == "workflow"


async def test_resume_interrupted_stream_can_close_from_another_task_context():
    closed = asyncio.Event()
    captured: list[UsageContext] = []

    async def source(**_kwargs):
        try:
            captured.append(current_usage_context())
            yield make_event("message_delta", sequence=1, data={"content": "hello"})
            await asyncio.Event().wait()
        finally:
            captured.append(current_usage_context())
            closed.set()

    workflow = SimpleNamespace(resume_with_decisions_stream=source, model_usage_recorder=None)
    service = _ai_service(workflow, checkpointer=object())
    user_id, conversation_id = uuid4(), uuid4()
    stream = service.resume_interrupted_execution_stream(
        thread_id=str(conversation_id),
        decisions=[],
        user_id=user_id,
        conversation_id=conversation_id,
    )

    assert (await anext(stream)).type == "message_delta"
    await asyncio.create_task(stream.aclose())
    await asyncio.wait_for(closed.wait(), timeout=0.1)

    assert [context.operation for context in captured] == ["workflow", "workflow"]
    assert current_usage_context().operation == "unknown"


async def test_execute_request_survives_non_uuid_identifiers():
    workflow = CtxCapturingWorkflow()
    service = _ai_service(workflow)
    from app.schemas.workflow import WorkflowExecutionRequest

    # Non-UUID identifiers must not crash the boundary; they bind as None.
    request = WorkflowExecutionRequest(
        message="hello",
        conversation_id="not-a-uuid",
        user_id="also-not-a-uuid",
        thread_id="thread-y",
    )

    await service.execute_request(request)

    captured = workflow.captured
    assert captured is not None
    assert captured.user_id is None
    assert captured.conversation_id is None
    assert captured.operation == "workflow"


# --------------------------------------------------------------------------
# The live specialist path: UsageRecordingMiddleware over the real recorder
# --------------------------------------------------------------------------


async def test_a_specialist_attempt_is_recorded_for_the_bound_user_and_its_agent(
    monkeypatch,
):
    """Only the ledger is a double: the recorder, the bound context and the
    specialist's middleware stack are the production ones, so a dropped
    ``agent_id`` binding or a lost ``user_id`` fails here."""
    from tests.test_specialist_subgraph_execution import _factory, _request, scripted_model

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setattr(settings, "model_usage_tracking_enabled", True)
    recorder, repo = make_recorder()
    user_id, conversation_id = uuid4(), uuid4()
    model = scripted_model(
        [
            AIMessage(
                content="It is 4.",
                usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
            )
        ]
    )

    with bind_usage_context(
        UsageContext(user_id=user_id, conversation_id=conversation_id, operation="workflow")
    ):
        outcome = await _factory(model, usage_recorder=recorder).invoke(_request())

    assert outcome.response.message.content == "It is 4."
    [command] = repo.commands
    assert command.context.user_id == user_id
    assert command.context.conversation_id == conversation_id
    assert command.context.agent_id == "chat_agent"
    assert command.context.operation == "workflow"
    assert (command.provider, command.model, command.status) == (
        "gemini",
        "gemini-3-flash-preview",
        "success",
    )
    assert (
        command.usage.input_tokens,
        command.usage.output_tokens,
        command.usage.total_tokens,
    ) == (11, 7, 18)
    assert command.usage.source == "provider_reported"
    # The binding is the attempt's own: the caller's context is untouched.
    assert current_usage_context().agent_id is None


async def test_a_specialist_records_its_agents_usage_enrichment(monkeypatch):
    """The specialist stack must apply the agent's own usage transform.

    The image agent counts the images its reply delivers there; without the
    wiring every routing-v2 image turn persisted ``generated_images=0``.
    """
    from dataclasses import replace

    from app.ai.schemas import AgentType
    from app.ai.workflow.specialists import SpecialistDefinition
    from tests.test_specialist_subgraph_execution import _factory, _request, scripted_model

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setattr(settings, "model_usage_tracking_enabled", True)
    recorder, repo = make_recorder()
    seen_messages = []

    def _transform(message, usage):
        seen_messages.append(message)
        return replace(usage, generated_images=1)

    definition = SpecialistDefinition(
        agent_id="chat_agent",
        agent_type=AgentType.CHAT,
        model_config_key="chat",
        system_prompt_factory=lambda request: "You are a helpful assistant.",
        tool_factory=lambda request: [],
        output_policy_ids=("public_content",),
        agent=SimpleNamespace(_transform_recorded_usage=_transform),
    )
    model = scripted_model(
        [
            AIMessage(
                content="Here it is.",
                usage_metadata={"input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
            )
        ]
    )

    with bind_usage_context(UsageContext(operation="workflow")):
        await _factory(
            model, usage_recorder=recorder, definitions={"chat_agent": definition}
        ).invoke(_request())

    [command] = repo.commands
    assert command.usage.generated_images == 1
    assert command.usage.output_tokens == 5
    # The transform sees the provider's message, not the framework wrapper.
    assert [message.content for message in seen_messages] == ["Here it is."]
