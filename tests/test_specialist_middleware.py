"""Focused middleware contracts for routing-v2 specialists.

Each middleware here is small and single-purpose on purpose. What the stack
must guarantee, together, is the order: authorization decides before HITL asks,
HITL asks before the tool implementation runs, and usage is recorded once per
provider attempt whether or not that attempt succeeded.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.ai.request_budget import ContextBudgetExceededError
from app.ai.workflow.middleware import (
    RequestBudgetMiddleware,
    RuntimeModelMiddleware,
    SpecialistToolScope,
    ToolExecutionMiddleware,
    UsageRecordingMiddleware,
    WorkerToolScopeMiddleware,
    build_specialist_middleware,
)
from app.core.runtime_modeling import (
    ResolvedRuntimeModelConfig,
    RuntimeFallbackConfig,
)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    from app.ai import provider_resilience

    async def _skip(_delay):
        return None

    monkeypatch.setattr(provider_resilience, "_sleep", _skip)


def _runtime_config(provider="gemini", model="gemini-3-flash-preview", **overrides):
    payload = {
        "agent_key": "chat",
        "provider": provider,
        "model": model,
        "temperature": 1.0,
        "api_key": "key",
        "key_source": "user",
        "source": "default",
        "capabilities": {"supports_tool_calling": True},
    }
    payload.update(overrides)
    return ResolvedRuntimeModelConfig(**payload)


class FakeModel:
    def __init__(self, name="primary"):
        self.name = name

    def bind_tools(self, tools, **kwargs):
        return self


def _model_request(**overrides):
    payload = {
        "model": FakeModel(),
        "messages": [HumanMessage(content="hi")],
        "system_message": None,
        "tool_choice": None,
        "tools": [],
        "response_format": None,
        "state": {},
        "runtime": SimpleNamespace(context=None),
        "model_settings": {},
    }
    payload.update(overrides)
    return SimpleNamespace(**payload, override=lambda **kw: _model_request(**{**payload, **kw}))


# ----------------------------------------------------------------------
# runtime model resolution
# ----------------------------------------------------------------------


class FakeResolver:
    def __init__(self, resolved=None):
        self.resolved = resolved or _runtime_config()
        self.calls: list[tuple] = []

    def resolve_runtime_config(self, user_id, agent_key, request_override=None, **kwargs):
        self.calls.append((user_id, agent_key, request_override))
        return self.resolved


class FakeFactory:
    def __init__(self):
        self.built: list[str] = []

    def create_model_from_runtime(self, config, **kwargs):
        self.built.append(f"{config.provider}:{config.model}")
        return FakeModel(name=f"{config.provider}:{config.model}")


async def test_runtime_model_middleware_resolves_per_invocation():
    resolver = FakeResolver()
    factory = FakeFactory()
    middleware = RuntimeModelMiddleware(
        runtime_model_resolver=resolver,
        model_factory=factory,
        agent_key="chat",
        user_id="user-1",
        model_request={"provider": "gemini"},
    )

    seen: list[str] = []

    async def handler(request):
        seen.append(request.model.name)
        return AIMessage(content="ok")

    await middleware.awrap_model_call(_model_request(), handler)

    assert seen == ["gemini:gemini-3-flash-preview"]
    assert resolver.calls == [("user-1", "chat", {"provider": "gemini"})]


async def test_runtime_model_middleware_falls_back_after_a_provider_error(caplog):
    fallback_capabilities = {
        "supports_reasoning": True,
        "supports_streaming": True,
    }
    fallback_context = {"provider": "openai", "model": "gpt-5", "known": True}
    resolved = _runtime_config(
        fallback_config=RuntimeFallbackConfig(
            provider="openai",
            model="gpt-5",
            temperature=1.0,
            api_key="k2",
            key_source="env",
            capabilities=fallback_capabilities,
            context_window=fallback_context,
        )
    )
    factory = FakeFactory()
    middleware = RuntimeModelMiddleware(
        runtime_model_resolver=FakeResolver(resolved),
        model_factory=factory,
        agent_key="chat",
        user_id="user-1",
        model_request=None,
    )

    attempts: list[str] = []

    async def handler(request):
        attempts.append(request.model.name)
        if request.model.name.startswith("gemini"):
            raise ConnectionError("primary provider down")
        return AIMessage(content="recovered")

    result = await middleware.awrap_model_call(_model_request(), handler)

    assert result.content == "recovered"
    # The primary exhausts its own retries (1 + llm_max_retries) before the
    # fallback is tried.
    assert attempts == ["gemini:gemini-3-flash-preview"] * 3 + ["openai:gpt-5"]
    assert "ConnectionError: primary provider down" in caplog.text
    assert middleware.runtime_config.capabilities == fallback_capabilities
    assert middleware.runtime_config.context_window == fallback_context
    assert middleware.runtime_config.provider_fallback == {
        "from": "gemini",
        "to": "openai",
        "reason": "provider_error",
    }


async def test_openai_failure_uses_gemini_fallback_metadata():
    fallback_capabilities = {
        "supports_reasoning": True,
        "supports_vision": True,
    }
    resolved = _runtime_config(
        provider="openai",
        model="gpt-5.6-luna",
        fallback_config=RuntimeFallbackConfig(
            provider="gemini",
            model="gemini-3-flash-preview",
            temperature=0.8,
            api_key="k2",
            key_source="env",
            capabilities=fallback_capabilities,
            reasoning_effort="high",
        ),
    )
    middleware = RuntimeModelMiddleware(
        runtime_model_resolver=FakeResolver(resolved),
        model_factory=FakeFactory(),
        agent_key="search",
        user_id="user-1",
        model_request=None,
    )

    async def handler(request):
        if request.model.name.startswith("openai"):
            raise ConnectionError("openai unavailable")
        return AIMessage(
            content="recovered",
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )

    result = await middleware.awrap_model_call(_model_request(), handler)
    context = result.response_metadata["context_window"]
    assert (context["provider"], context["model"]) == ("gemini", "gemini-3-flash-preview")
    assert (context["input_tokens"], context["output_tokens"], context["total_tokens"]) == (
        10,
        5,
        15,
    )
    assert middleware.runtime_config.provider == "gemini"
    assert middleware.runtime_config.capabilities == fallback_capabilities
    assert middleware.runtime_config.reasoning_effort == "high"


async def test_runtime_model_middleware_reraises_without_a_fallback_candidate():
    middleware = RuntimeModelMiddleware(
        runtime_model_resolver=FakeResolver(_runtime_config(fallback_config=None)),
        model_factory=FakeFactory(),
        agent_key="chat",
        user_id="user-1",
        model_request=None,
    )

    async def handler(request):
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        await middleware.awrap_model_call(_model_request(), handler)


# ----------------------------------------------------------------------
# usage recording
# ----------------------------------------------------------------------


class SpyUsageRecorder:
    def __init__(self):
        self.attempts: list[tuple[str, str, str]] = []

    async def record_one_async_attempt(self, *, call, provider, model, operation, **_kwargs):
        try:
            result = await call()
        except BaseException:
            self.attempts.append((provider, model, "error"))
            raise
        self.attempts.append((provider, model, "success"))
        return result


async def test_usage_is_recorded_once_per_successful_provider_attempt():
    recorder = SpyUsageRecorder()
    middleware = UsageRecordingMiddleware(
        usage_recorder=recorder, agent_id="chat_agent", runtime_config_provider=_runtime_config
    )

    async def handler(request):
        return AIMessage(content="ok")

    await middleware.awrap_model_call(_model_request(), handler)

    assert recorder.attempts == [("gemini", "gemini-3-flash-preview", "success")]


async def test_usage_is_recorded_for_a_failed_provider_attempt():
    recorder = SpyUsageRecorder()
    middleware = UsageRecordingMiddleware(
        usage_recorder=recorder, agent_id="chat_agent", runtime_config_provider=_runtime_config
    )

    async def handler(request):
        raise ConnectionError("provider down")

    with pytest.raises(ConnectionError):
        await middleware.awrap_model_call(_model_request(), handler)

    assert recorder.attempts == [("gemini", "gemini-3-flash-preview", "error")]


def _fallback_config():
    return _runtime_config(
        fallback_config=RuntimeFallbackConfig(
            provider="openai",
            model="gpt-5",
            temperature=1.0,
            api_key="k2",
            key_source="env",
        )
    )


def _runtime_middleware(resolved=None, factory=None):
    return RuntimeModelMiddleware(
        runtime_model_resolver=FakeResolver(resolved or _fallback_config()),
        model_factory=factory or FakeFactory(),
        agent_key="chat",
        user_id="user-1",
        model_request=None,
    )


async def test_usage_is_recorded_for_every_retried_provider_attempt():
    recorder = SpyUsageRecorder()
    runtime = _runtime_middleware(resolved=_runtime_config())
    usage = UsageRecordingMiddleware(
        usage_recorder=recorder,
        agent_id="chat_agent",
        runtime_config_provider=lambda: runtime.runtime_config,
    )
    calls = 0

    async def provider(request):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ConnectionError("transient")
        return AIMessage(content="ok")

    result = await runtime.awrap_model_call(
        _model_request(), lambda request: usage.awrap_model_call(request, provider)
    )

    assert result.content == "ok"
    assert [outcome for *_, outcome in recorder.attempts] == ["error", "error", "success"]


async def test_a_permanent_error_skips_retries_and_goes_to_the_fallback():
    import httpx
    import openai

    response = httpx.Response(401, request=httpx.Request("POST", "https://x.test"))
    attempts: list[str] = []

    async def handler(request):
        attempts.append(request.model.name)
        if request.model.name.startswith("gemini"):
            raise openai.AuthenticationError("bad key", response=response, body=None)
        return AIMessage(content="recovered")

    result = await _runtime_middleware().awrap_model_call(_model_request(), handler)

    assert result.content == "recovered"
    assert attempts == ["gemini:gemini-3-flash-preview", "openai:gpt-5"]


async def test_stop_triggers_neither_retry_nor_fallback():
    import asyncio

    factory = FakeFactory()
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await _runtime_middleware(factory=factory).awrap_model_call(_model_request(), handler)

    assert calls == 1
    assert factory.built == ["gemini:gemini-3-flash-preview"]


async def test_an_interrupt_is_neither_retried_nor_recovered():
    from langgraph.errors import GraphInterrupt

    factory = FakeFactory()
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        raise GraphInterrupt(())

    with pytest.raises(GraphInterrupt):
        await _runtime_middleware(factory=factory).awrap_model_call(_model_request(), handler)

    assert calls == 1
    assert factory.built == ["gemini:gemini-3-flash-preview"]


async def test_usage_recording_is_a_noop_without_a_recorder():
    middleware = UsageRecordingMiddleware(
        usage_recorder=None, agent_id="chat_agent", runtime_config_provider=_runtime_config
    )

    async def handler(request):
        return AIMessage(content="ok")

    assert (await middleware.awrap_model_call(_model_request(), handler)).content == "ok"


# ----------------------------------------------------------------------
# tool authorization
# ----------------------------------------------------------------------


def _tool_request(name="do_thing", args=None, call_id="call-1"):
    return SimpleNamespace(
        tool_call={"id": call_id, "name": name, "args": args or {}},
        tool=SimpleNamespace(name=name, metadata={}),
        state={},
        runtime=SimpleNamespace(context=None),
    )


class FakeTool:
    def __init__(self, name: str):
        self.name = name


def _scope(agent=None, **overrides):
    payload = {
        "agent": agent,
        "agent_key": "chat",
        "conversation_id": "conversation-1",
        "user_id": "user-1",
        "device_id": "device-1",
    }
    payload.update(overrides)
    return SpecialistToolScope(**payload)


async def test_the_execution_map_contains_the_tools_the_model_was_offered():
    """Approval and execution must judge the objects the model actually saw."""
    scope = _scope()
    offered = FakeTool("do_thing")
    scope.offer([offered])

    assert (await scope.tool_map())["do_thing"] is offered


async def test_a_tool_loaded_mid_turn_joins_the_same_execution_map():
    scope = _scope()
    scope.offer([FakeTool("do_thing")])
    resolved = await scope.tool_map()
    resolved["late_arrival"] = FakeTool("late_arrival")

    assert "late_arrival" in await scope.tool_map(), "the map must not be rebuilt per call"


async def test_tool_execution_runs_inside_the_authenticated_scope(monkeypatch):
    from app.ai import tool_context
    from app.ai.workflow import middleware as middleware_module

    seen: dict = {}

    async def fake_execute(**kwargs):
        context = tool_context.get_tool_context()
        seen.update(
            conversation_id=context.conversation_id,
            user_id=context.user_id,
            device_id=context.device_id,
            agent_key=context.agent_key,
        )
        return (
            [{"tool_call_id": "call-1", "name": "do_thing", "content": "ran"}],
            [{"tool_call_id": "call-1", "tool": "do_thing", "status": "success"}],
            [],
        )

    monkeypatch.setattr(middleware_module, "execute_tool_calls", fake_execute)

    scope = _scope()
    scope.offer([FakeTool("do_thing")])
    middleware = ToolExecutionMiddleware(scope=scope, tool_factory=_no_tools)

    async def handler(request):
        raise AssertionError("the framework must not execute the tool itself")

    message = await middleware.awrap_tool_call(_tool_request(), handler)

    assert seen == {
        "conversation_id": "conversation-1",
        "user_id": "user-1",
        "device_id": "device-1",
        "agent_key": "chat",
    }
    assert message.content == "ran"
    assert middleware.artifacts == [
        {"tool_call_id": "call-1", "tool": "do_thing", "status": "success"}
    ]


async def test_a_failed_tool_call_is_reported_as_an_error_result(monkeypatch):
    from app.ai.workflow import middleware as middleware_module

    async def fake_execute(**kwargs):
        return (
            [{"tool_call_id": "call-1", "name": "do_thing", "content": "boom"}],
            [{"tool_call_id": "call-1", "tool": "do_thing", "status": "error"}],
            [],
        )

    monkeypatch.setattr(middleware_module, "execute_tool_calls", fake_execute)

    scope = _scope()
    scope.offer([FakeTool("do_thing")])
    middleware = ToolExecutionMiddleware(scope=scope, tool_factory=_no_tools)

    message = await middleware.awrap_tool_call(_tool_request(), _unused_handler)
    assert message.status == "error"


async def test_images_are_collected_separately_from_artifacts(monkeypatch):
    from app.ai.workflow import middleware as middleware_module

    async def fake_execute(**kwargs):
        return (
            [{"tool_call_id": "call-1", "name": "do_thing", "content": "ok"}],
            [{"tool_call_id": "call-1", "tool": "do_thing", "status": "success"}],
            [{"image_id": "img-1"}],
        )

    monkeypatch.setattr(middleware_module, "execute_tool_calls", fake_execute)

    scope = _scope()
    scope.offer([FakeTool("do_thing")])
    middleware = ToolExecutionMiddleware(scope=scope, tool_factory=_no_tools)

    await middleware.awrap_tool_call(_tool_request(), _unused_handler)
    assert middleware.images == [{"image_id": "img-1"}]


async def test_an_undecidable_mutation_is_recorded_on_the_middleware(monkeypatch):
    """The turn needs to know, not just the model.

    ``MutationOutcomeUnknown`` is answered in band as a ``ToolMessage`` the
    model can read, but the continuation decision is made outside this loop and
    cannot read prose. Without the flag, a turn whose side effect may or may not
    have happened would still be offered a Continue — and continuing it could
    perform that effect a second time.
    """
    from uuid import uuid4

    from app.ai.workflow import middleware as middleware_module
    from app.services.tool_execution_receipt_service import MutationOutcomeUnknown

    async def refuse_to_decide(scope, invoke):
        raise MutationOutcomeUnknown("execution-key-1")

    scope = _mutating_scope(refuse_to_decide, uuid4())
    monkeypatch.setattr(
        middleware_module, "resolve_call_identity", lambda call, **kwargs: _mutation_identity()
    )
    middleware = ToolExecutionMiddleware(scope=scope, tool_factory=_no_tools)
    assert middleware.mutation_outcome_unknown is False

    message = await middleware.awrap_tool_call(_tool_request(), _unused_handler)

    assert message.status == "error"
    assert middleware.mutation_outcome_unknown is True


async def test_a_decided_mutation_leaves_the_flag_alone(monkeypatch):
    """The flag must mean "undecidable", not merely "mutating"."""
    from uuid import uuid4

    from app.ai.workflow import middleware as middleware_module
    from app.services.tool_execution_receipt_service import NormalizedToolResult

    async def decide(scope, invoke):
        return NormalizedToolResult(content="done")

    scope = _mutating_scope(decide, uuid4())
    monkeypatch.setattr(
        middleware_module, "resolve_call_identity", lambda call, **kwargs: _mutation_identity()
    )
    middleware = ToolExecutionMiddleware(scope=scope, tool_factory=_no_tools)

    message = await middleware.awrap_tool_call(_tool_request(), _unused_handler)

    assert message.status == "success"
    assert middleware.mutation_outcome_unknown is False


class _ReceiptLedger:
    """Receipt repository that remembers the last state it was told."""

    def __init__(self) -> None:
        self.status: str | None = None

    async def areserve(self, *, scope, key):
        from app.models.tool_execution_receipt import ReceiptStatus
        from app.services.tool_execution_receipt_service import ReceiptRecord

        return ReceiptRecord(execution_key=key, status=ReceiptStatus.RESERVED, fresh=True)

    async def afail(self, *, key, scope, error_code, result=None):
        self.status = f"failed:{error_code}"
        return True

    async def amark_outcome_unknown(self, *, key, scope):
        self.status = "outcome_unknown"
        return True

    async def acomplete(self, *, key, scope, result, provider_receipt_id):
        self.status = "completed"
        return True

    async def aread(self, *, scope, key):
        return None


def _failing_execution(monkeypatch, artifact_detail: dict) -> None:
    from app.ai.workflow import middleware as middleware_module

    async def fake_execute(**kwargs):
        return (
            [{"tool_call_id": "call-1", "name": "do_thing", "content": "timed out"}],
            [{"tool_call_id": "call-1", "tool": "do_thing", "status": "error", **artifact_detail}],
            [],
        )

    monkeypatch.setattr(middleware_module, "execute_tool_calls", fake_execute)
    monkeypatch.setattr(
        middleware_module, "resolve_call_identity", lambda call, **kwargs: _mutation_identity()
    )


async def test_a_mutation_that_may_have_run_is_not_left_retryable(monkeypatch):
    """A timeout or lost connection after dispatch may hide a completed effect."""
    from uuid import uuid4

    from app.ai.workflow.middleware import MUTATION_OUTCOME_UNKNOWN_TEXT
    from app.services.tool_execution_receipt_service import ToolExecutionReceiptService

    ledger = _ReceiptLedger()
    _failing_execution(monkeypatch, {"outcome_unknown": True})
    service = ToolExecutionReceiptService(repository=ledger)
    middleware = ToolExecutionMiddleware(
        scope=_mutating_scope(service.execute_mutation, uuid4()), tool_factory=_no_tools
    )

    message = await middleware.awrap_tool_call(_tool_request(), _unused_handler)

    assert ledger.status == "outcome_unknown"
    assert message.content == MUTATION_OUTCOME_UNKNOWN_TEXT
    assert middleware.mutation_outcome_unknown is True


@pytest.mark.parametrize(
    ("marker", "recorded"),
    [
        ("rejected_before_effect", "failed:rejected_before_effect"),
        # The tool ran and said it failed: the answer is final, not retryable.
        ("reported_failure", "failed:reported_failure"),
    ],
)
async def test_a_decided_failure_keeps_the_tools_own_words(monkeypatch, marker, recorded):
    from uuid import uuid4

    from app.services.tool_execution_receipt_service import ToolExecutionReceiptService

    ledger = _ReceiptLedger()
    _failing_execution(monkeypatch, {marker: True})
    service = ToolExecutionReceiptService(repository=ledger)
    middleware = ToolExecutionMiddleware(
        scope=_mutating_scope(service.execute_mutation, uuid4()), tool_factory=_no_tools
    )

    message = await middleware.awrap_tool_call(_tool_request(), _unused_handler)

    assert ledger.status == recorded
    assert (message.content, message.status) == ("timed out", "error")
    assert middleware.mutation_outcome_unknown is False


async def test_an_unmarked_failure_of_a_write_is_undecided(monkeypatch):
    from uuid import uuid4

    from app.services.tool_execution_receipt_service import ToolExecutionReceiptService

    ledger = _ReceiptLedger()
    _failing_execution(monkeypatch, {})
    service = ToolExecutionReceiptService(repository=ledger)
    middleware = ToolExecutionMiddleware(
        scope=_mutating_scope(service.execute_mutation, uuid4()), tool_factory=_no_tools
    )

    await middleware.awrap_tool_call(_tool_request(), _unused_handler)

    assert ledger.status == "outcome_unknown"
    assert middleware.mutation_outcome_unknown is True


@pytest.mark.parametrize(
    "missing", ["receipt_service", "thread_id", "turn_id", "conversation_id", "user_id"]
)
async def test_a_write_without_a_full_receipt_identity_is_not_run(monkeypatch, missing):
    from uuid import uuid4

    from app.ai.workflow import middleware as middleware_module

    async def never(**kwargs):
        raise AssertionError("a write ran with no receipt")

    monkeypatch.setattr(middleware_module, "execute_tool_calls", never)
    monkeypatch.setattr(
        middleware_module, "resolve_call_identity", lambda call, **kwargs: _mutation_identity()
    )
    scope = _mutating_scope(never, uuid4())
    setattr(scope, missing, None)
    middleware = ToolExecutionMiddleware(scope=scope, tool_factory=_no_tools)

    message = await middleware.awrap_tool_call(_tool_request(), _unused_handler)

    assert message.status == "error"
    assert message.content == middleware_module.MUTATION_NOT_ADMITTED_TEXT
    # Nothing happened, so there is nothing to reconcile.
    assert middleware.mutation_outcome_unknown is False


async def test_one_turns_writes_run_in_the_order_they_were_proposed(monkeypatch):
    """The framework starts them together; the later one arrives first here."""
    import asyncio
    from uuid import uuid4

    from app.ai.workflow import middleware as middleware_module
    from app.services.tool_execution_receipt_service import ToolExecutionReceiptService

    order: list[str] = []

    async def execute(**kwargs):
        call_id = kwargs["tool_calls"][0]["id"]
        order.append(f"start {call_id}")
        await asyncio.sleep(0.01)
        order.append(f"end {call_id}")
        return (
            [{"tool_call_id": call_id, "name": "do_thing", "content": "ok"}],
            [{"tool_call_id": call_id, "tool": "do_thing", "status": "success"}],
            [],
        )

    monkeypatch.setattr(middleware_module, "execute_tool_calls", execute)
    monkeypatch.setattr(
        middleware_module, "resolve_call_identity", lambda call, **kwargs: _mutation_identity()
    )
    scope = _mutating_scope(None, uuid4())
    scope.receipt_service = ToolExecutionReceiptService(repository=_ReceiptLedger())
    middleware = ToolExecutionMiddleware(scope=scope, tool_factory=_no_tools)
    calls = [{"name": "do_thing", "args": {}, "id": f"w{n}"} for n in (1, 2, 3)]
    state = {"messages": [AIMessage(content="", tool_calls=calls)]}

    await asyncio.gather(
        *(
            middleware.awrap_tool_call(
                SimpleNamespace(tool_call=call, state=state), _unused_handler
            )
            for call in reversed(calls)
        )
    )

    assert order == [f"{edge} w{n}" for n in (1, 2, 3) for edge in ("start", "end")]


def _mutation_identity():
    """A call identity the receipt path accepts as a mutation."""
    return SimpleNamespace(
        name="do_thing",
        qualified_tool_id="server::do_thing",
        mutation=True,
        tool_origin="server",
    )


def _mutating_scope(execute_mutation, user_id):
    """A scope complete enough for ``mutation_scope`` to return a receipt.

    Every field here is load-bearing: a partial identity makes
    ``mutation_scope`` return ``None``, the mutation branch is skipped, and the
    test would pass for the wrong reason.
    """
    from uuid import uuid4

    scope = _scope(
        # Real UUIDs: ``MutationExecutionScope`` parses both, and the string
        # ids the other tests use make it log "ran without a receipt" and skip
        # the whole branch.
        user_id=str(user_id),
        conversation_id=str(uuid4()),
        thread_id="wf2:conv:turn-1",
        turn_id="turn-1",
        receipt_service=SimpleNamespace(execute_mutation=execute_mutation),
    )
    scope.offer([FakeTool("do_thing")])
    return scope


async def _no_tools():
    return []


async def _unused_handler(request):
    raise AssertionError("the framework must not execute the tool itself")


# ----------------------------------------------------------------------
# request budget
# ----------------------------------------------------------------------


async def test_request_budget_preflight_runs_before_every_model_attempt():
    preflights: list[int] = []

    async def preflight(request, runtime_config):
        preflights.append(len(request.messages))
        return None

    middleware = RequestBudgetMiddleware(
        preflight=preflight, runtime_config_provider=_runtime_config
    )

    async def handler(request):
        return AIMessage(content="ok")

    await middleware.awrap_model_call(_model_request(), handler)
    await middleware.awrap_model_call(_model_request(), handler)

    assert preflights == [1, 1]


async def test_request_budget_preflight_can_replace_the_messages():
    async def preflight(request, runtime_config):
        return [HumanMessage(content="compacted")]

    middleware = RequestBudgetMiddleware(
        preflight=preflight, runtime_config_provider=_runtime_config
    )

    seen: list[str] = []

    async def handler(request):
        seen.append(request.messages[0].content)
        return AIMessage(content="ok")

    await middleware.awrap_model_call(_model_request(), handler)
    assert seen == ["compacted"]


# ----------------------------------------------------------------------
# stack composition
# ----------------------------------------------------------------------


def test_specialist_stack_installs_the_approval_gate_when_a_policy_is_active():
    stack = _stack(hitl_policy={"master_enabled": True, "global_tools": ["do_thing"]})
    names = [type(item).__name__ for item in stack]

    assert "ToolApprovalMiddleware" in names
    assert "ToolExecutionMiddleware" in names


def test_a_disabled_policy_installs_no_approval_gate():
    """Master-off is the one way approval is skipped, and it is explicit."""
    stack = _stack(hitl_policy={"master_enabled": False})
    assert "ToolApprovalMiddleware" not in [type(item).__name__ for item in stack]


def test_a_turn_without_a_per_user_policy_is_still_gated(monkeypatch):
    """``None`` means "no per-user rules", not "approval off".

    The factory passed ``request.hitl_policy`` straight through, and a ``None``
    left the gate out entirely: no global tool list, no mutation floor.
    """
    from app.ai import hitl_config
    from app.ai.workflow import specialists

    monkeypatch.setattr(hitl_config.settings, "enable_human_in_the_loop", True)
    policy = specialists._effective_hitl_policy(None)

    assert policy.get("master_enabled") is True
    assert "global_tools" in policy
    names = [type(item).__name__ for item in _stack(hitl_policy=policy)]
    assert "ToolApprovalMiddleware" in names
    assert specialists._hitl_policy({})["master_enabled"] is True


def test_specialist_stack_enforces_framework_call_limits_with_error_exit():
    names = [type(item).__name__ for item in _stack(hitl_policy=None)]
    assert "ModelCallLimitMiddleware" in names
    assert "ToolCallLimitMiddleware" in names
    assert "ToolApprovalMiddleware" not in names


def test_specialist_stack_records_usage_inside_the_fallback_loop():
    """Each provider attempt must be recorded, including a fallback attempt."""
    names = [type(item).__name__ for item in _stack(usage_recorder=SpyUsageRecorder())]
    assert names.index("RuntimeModelMiddleware") < names.index("UsageRecordingMiddleware")


@pytest.mark.parametrize("reject_primary", [False, True])
async def test_specialist_preflights_the_tools_each_provider_will_receive(
    reject_primary, monkeypatch
):
    from app.core.config import settings

    monkeypatch.setattr(settings, "llm_max_retries", 1)
    recorder = SpyUsageRecorder()
    resolve = FakeResolver(
        _runtime_config(
            fallback_config=RuntimeFallbackConfig(
                provider="openai",
                model="gpt-5",
                temperature=1.0,
                api_key="fallback-key",
                key_source="env",
                capabilities={},
            )
        )
    )
    seen = []

    async def live_tools():
        return [FakeTool("discovered"), FakeTool("outside_worker_scope")]

    async def preflight(request, config):
        seen.append(("preflight", config.provider, [item.name for item in request.tools]))
        if reject_primary and config.provider == "gemini":
            raise ContextBudgetExceededError("context_budget_exceeded")

    async def infer(request):
        provider = request.model.name.split(":")[0]
        seen.append(("provider", provider, [item.name for item in request.tools]))
        if provider == "gemini":
            raise ConnectionError("primary provider down")
        return AIMessage(content="recovered")

    stack = _stack(
        runtime_model_resolver=resolve,
        usage_recorder=recorder,
        tool_execution=ToolExecutionMiddleware(scope=_scope(), tool_factory=live_tools),
        worker_tool_scope=WorkerToolScopeMiddleware(allowed_tool_ids=["discovered"]),
        preflight=preflight,
    )
    response = await _through(stack, infer)(_model_request(tools=[FakeTool("compile_time_tool")]))

    expected = [("preflight", "gemini", ["discovered"])]
    if not reject_primary:
        expected.append(("provider", "gemini", ["discovered"]))
        expected *= 2
    expected.extend(
        [("preflight", "openai", ["discovered"]), ("provider", "openai", ["discovered"])]
    )
    assert seen == expected
    assert response.content == "recovered"
    assert recorder.attempts == (
        ([] if reject_primary else [("gemini", "gemini-3-flash-preview", "error")] * 2)
        + [("openai", "gpt-5", "success")]
    )


@pytest.mark.parametrize("with_fallback", [True, False])
async def test_an_overflow_goes_to_the_fallback_with_a_preflight_of_its_own(with_fallback):
    """The same request would overflow again, so the first provider is asked once.

    Shortening the request is the preflight's work, for each provider's own window.
    """
    import httpx
    import openai

    # A status that is worth a retry when it says anything else.
    unavailable = httpx.Response(503, request=httpx.Request("POST", "https://x.test"))
    overflow = "This model's maximum context length is 128000 tokens"
    seen = []

    async def preflight(request, config):
        seen.append(("preflight", config.provider))
        return [HumanMessage(content="shortened")] if config.provider == "openai" else None

    async def infer(request):
        provider = request.model.name.split(":")[0]
        seen.append((provider, [message.content for message in request.messages]))
        if provider == "gemini":
            raise openai.InternalServerError(overflow, response=unavailable, body=None)
        return AIMessage(content="recovered")

    handler = _through(
        _stack(
            runtime_model_resolver=FakeResolver(
                _fallback_config() if with_fallback else _runtime_config()
            ),
            preflight=preflight,
        ),
        infer,
    )
    request = _model_request(messages=[HumanMessage(content="long")])

    if with_fallback:
        assert (await handler(request)).content == "recovered"
    else:
        with pytest.raises(openai.InternalServerError, match="maximum context length"):
            await handler(request)

    asked = [("preflight", "gemini"), ("gemini", ["long"])]
    if with_fallback:
        asked += [("preflight", "openai"), ("openai", ["shortened"])]
    assert seen == asked


def _through(stack, handler):
    """``handler`` inside the model-call hooks of ``stack``, as the framework nests them."""
    for middleware in reversed(stack):
        if type(middleware).awrap_model_call is not AgentMiddleware.awrap_model_call:
            handler = partial(middleware.awrap_model_call, handler=handler)
    return handler


def _stack(**overrides):
    from app.ai.workflow.middleware import ToolApprovalMiddleware

    scope = _scope()
    payload = {
        "runtime_model_resolver": FakeResolver(),
        "model_factory": FakeFactory(),
        "agent_key": "chat",
        "agent_id": "chat_agent",
        "user_id": "user-1",
        "model_request": None,
        "usage_recorder": None,
        "hitl_policy": None,
        "max_model_calls": 8,
        "max_tool_calls": 16,
        "tool_execution": ToolExecutionMiddleware(scope=scope, tool_factory=_no_tools),
        "approval": ToolApprovalMiddleware(scope=scope, hitl_policy={}),
    }
    payload.update(overrides)
    return build_specialist_middleware(**payload)


async def test_a_cancelled_backoff_announces_once_and_calls_no_further(monkeypatch):
    import asyncio

    from app.ai import provider_resilience

    notices: list[dict] = []
    sleeping = asyncio.Event()

    async def _blocking_sleep(_delay):
        sleeping.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(provider_resilience, "_sleep", _blocking_sleep)
    monkeypatch.setattr("app.ai.workflow.middleware._stream_writer", lambda: notices.append)
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        raise ConnectionError("transient")

    task = asyncio.create_task(_runtime_middleware().awrap_model_call(_model_request(), handler))
    await asyncio.wait_for(sleeping.wait(), timeout=2.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == 1
    assert [notice["type"] for notice in notices] == ["provider_retry"]
    assert notices[0]["attempt"] == 2


async def test_the_fallback_gets_its_own_retries_after_a_permanent_primary_error():
    """The primary's 401 must not decide whether the fallback's own failure is retried."""
    import httpx
    import openai

    response = httpx.Response(401, request=httpx.Request("POST", "https://x.test"))
    attempts: list[str] = []

    async def handler(request):
        attempts.append(request.model.name)
        if request.model.name.startswith("gemini"):
            raise openai.AuthenticationError("bad key", response=response, body=None)
        if attempts.count("openai:gpt-5") == 1:
            raise ConnectionError("fallback blip")
        return AIMessage(content="recovered")

    result = await _runtime_middleware().awrap_model_call(_model_request(), handler)

    assert result.content == "recovered"
    assert attempts == ["gemini:gemini-3-flash-preview", "openai:gpt-5", "openai:gpt-5"]


def _numbered_from_the_start_again() -> dict:
    """Two model turns from a provider that calls the first call of each ``call_0``."""
    call = {"name": "send_mail", "id": "call_0", "type": "tool_call"}
    return {
        "messages": [
            AIMessage(content="", tool_calls=[{**call, "args": {"text": "first"}}]),
            ToolMessage(content="Sent", tool_call_id="call_0", name="send_mail"),
            AIMessage(content="", tool_calls=[{**call, "args": {"text": "second"}}]),
        ]
    }


async def test_a_call_that_reuses_an_answered_id_is_still_put_to_the_user(monkeypatch):
    from app.ai.workflow.middleware import ToolApprovalMiddleware

    asked = []

    def ask(question):
        asked.append(question["action_requests"][0]["args"])
        return [{"type": "reject", "tool_call_id": "call_0"}]

    monkeypatch.setattr("app.ai.workflow.middleware.interrupt", ask)
    monkeypatch.setattr(
        "app.ai.workflow.middleware.calls_requiring_approval",
        lambda calls, **_: {call["id"] for call in calls},
    )
    gate = ToolApprovalMiddleware(scope=_scope(), hitl_policy={"master_enabled": True})

    update = await gate.aafter_model(_numbered_from_the_start_again())

    assert asked == [{"text": "second"}]
    assert [m.tool_call_id for m in update["messages"][1:]] == ["call_0"]


async def test_a_blocked_turn_refuses_a_call_that_reuses_an_answered_id():
    from types import SimpleNamespace

    from app.ai.workflow.middleware import UnresolvedWriteMiddleware

    blocked = UnresolvedWriteMiddleware(
        tool_execution=SimpleNamespace(mutation_outcome_unknown=True)
    )
    update = await blocked.aafter_model(_numbered_from_the_start_again())
    assert [m.tool_call_id for m in update["messages"]] == ["call_0"]
