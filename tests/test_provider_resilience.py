"""Contract for the shared provider retry policy.

Exceptions are built with the installed SDKs' own types, chained the way the
adapters chain them, so a classifier that only reads the outer exception fails.
"""

from __future__ import annotations

import asyncio
import email.utils
import time

import httpx
import langchain_core.exceptions as lc_exceptions
import openai
import pytest
from google.genai import errors as genai_errors
from langchain_google_genai import chat_models as gemini_chat_models

from app.ai import provider_resilience
from app.ai.provider_resilience import call_with_retry, is_retryable, provider_refused

_URL = "https://api.example.test/v1/chat"


def _response(status: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status, headers=headers or {}, request=httpx.Request("POST", _URL))


def _openai_error(status: int, headers: dict[str, str] | None = None) -> openai.APIStatusError:
    types = {
        400: openai.BadRequestError,
        401: openai.AuthenticationError,
        403: openai.PermissionDeniedError,
        404: openai.NotFoundError,
        409: openai.ConflictError,
        429: openai.RateLimitError,
    }
    fallback = openai.InternalServerError if status >= 500 else openai.APIStatusError
    error_type = types.get(status, fallback)
    return error_type(f"status {status}", response=_response(status, headers), body=None)


def _gemini_client_error(status: int, headers: dict[str, str] | None = None) -> BaseException:
    """Return the exception the installed Gemini adapter raises for a ClientError."""
    sdk_error = genai_errors.ClientError(
        status,
        {"error": {"code": status, "message": "quota", "status": "RESOURCE_EXHAUSTED"}},
        response=_response(status, headers),
    )
    try:
        try:
            raise sdk_error
        except genai_errors.ClientError as exc:
            gemini_chat_models._handle_client_error(exc, {"model": "gemini-test"})
    except Exception as adapted:  # noqa: BLE001 - capturing the adapter's own raise
        return adapted
    raise AssertionError("adapter did not raise")


def _chained(outer: BaseException, cause: BaseException) -> BaseException:
    try:
        try:
            raise cause
        except BaseException as inner:
            raise outer from inner
    except BaseException as raised:
        return raised


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(provider_resilience, "_sleep", _fake_sleep)
    monkeypatch.setattr(provider_resilience, "_random", lambda: 0.0)
    return delays


class _Calls:
    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)
        self.count = 0

    async def __call__(self) -> object:
        self.count += 1
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


# --- classification ------------------------------------------------------


def test_gemini_rate_limit_reads_headers_from_the_chained_cause() -> None:
    error = _gemini_client_error(429, {"Retry-After": "2"})
    assert error.__cause__ is not None
    assert is_retryable(error) is True


async def _gemini_in_stream_error(code: int) -> BaseException:
    """The error the adapter raises when an error arrives inside a 200 stream.

    google-genai attaches an ``HttpResponse`` whose ``status_code`` is fixed at
    200; the real status is only on the exception's ``code``. Adapters from
    4.4 classify the stream; the frozen 4.3.1 lets the SDK error through raw.
    """
    from google.genai._api_client import HttpResponse

    async def _stream():
        chunk = {"error": {"code": code, "message": "overloaded", "status": "UNAVAILABLE"}}
        await genai_errors.APIError.raise_error_async(
            code, chunk, HttpResponse(headers={"content-type": "text/event-stream"})
        )
        yield None

    classified = getattr(gemini_chat_models, "_aclassified_stream", None)
    stream = classified(_stream(), {"model": "gemini-x"}) if classified else _stream()
    try:
        async for _ in stream:
            pass
    except Exception as exc:  # noqa: BLE001 - capturing the adapter's own raise
        return exc
    raise AssertionError("adapter did not raise")


@pytest.mark.parametrize(
    ("code", "expected"), [(503, True), (500, True), (429, True), (400, False)]
)
async def test_gemini_errors_inside_a_stream_use_the_real_status(code: int, expected: bool) -> None:
    assert is_retryable(await _gemini_in_stream_error(code)) is expected


def test_gemini_retry_after_ceiling_is_read_from_the_chained_cause() -> None:
    assert is_retryable(_gemini_client_error(429, {"Retry-After": "3600"})) is False


async def test_gemini_retry_after_on_the_cause_sets_the_delay(no_sleep: list[float]) -> None:
    calls = _Calls(_gemini_client_error(429, {"Retry-After": "3"}), "ok")
    assert await call_with_retry(calls, max_retries=1) == "ok"
    assert no_sleep == [3.0]


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503, 504, 529])
def test_transient_http_statuses_are_retryable(status: int) -> None:
    assert is_retryable(_openai_error(status)) is True


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_http_statuses_are_not_retryable(status: int) -> None:
    assert is_retryable(_openai_error(status)) is False


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_status_wins_over_should_retry_header(status: int) -> None:
    assert is_retryable(_openai_error(status, {"x-should-retry": "true"})) is False


@pytest.mark.parametrize("status", [401, 403, 404])
def test_permanent_gemini_errors_are_not_retryable(status: int) -> None:
    assert is_retryable(_gemini_client_error(status)) is False


def test_should_retry_false_overrides_a_transient_status() -> None:
    assert is_retryable(_openai_error(503, {"X-Should-Retry": "false"})) is False


def test_should_retry_true_cannot_override_the_retry_after_ceiling() -> None:
    error = _openai_error(429, {"Retry-After": "3600", "x-should-retry": "true"})
    assert is_retryable(error) is False


def test_wrapped_transport_timeout_is_retryable() -> None:
    request = httpx.Request("POST", _URL)
    error = _chained(openai.APITimeoutError(request=request), httpx.ReadTimeout("slow"))
    assert is_retryable(error) is True


def test_transport_error_wrapped_in_a_generic_exception_is_retryable() -> None:
    error = _chained(RuntimeError("adapter wrapper"), httpx.ConnectError("refused"))
    assert is_retryable(error) is True


def test_remote_protocol_error_is_retryable() -> None:
    assert is_retryable(httpx.RemoteProtocolError("peer closed")) is True


def test_generic_client_exception_is_not_retryable() -> None:
    assert is_retryable(ValueError("bad argument")) is False


def test_invalid_url_wrapped_as_connection_error_is_not_retryable() -> None:
    request = httpx.Request("POST", _URL)
    error = _chained(
        openai.APIConnectionError(request=request),
        httpx.UnsupportedProtocol("Request URL is missing a scheme"),
    )
    assert is_retryable(error) is False


def test_context_overflow_is_not_retryable_even_with_a_transient_status() -> None:
    error = openai.BadRequestError(
        "This model's maximum context length is 128000 tokens",
        response=_response(500),
        body=None,
    )
    assert is_retryable(error) is False


def test_cancellation_is_never_retryable() -> None:
    assert is_retryable(asyncio.CancelledError()) is False


def test_cyclic_exception_chain_terminates() -> None:
    first = RuntimeError("first")
    second = RuntimeError("second")
    first.__cause__ = second
    second.__cause__ = first
    assert is_retryable(first) is False


@pytest.mark.skipif(
    not hasattr(lc_exceptions, "ModelRateLimitError"),
    reason="langchain-core before 1.6 has no ModelError classification to apply",
)
def test_langchain_classification_applies_without_http_metadata() -> None:
    assert is_retryable(lc_exceptions.ModelRateLimitError("slow down")) is True
    assert is_retryable(lc_exceptions.ModelAuthenticationError("bad key")) is False


def test_classification_works_on_langchain_core_without_model_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Absent already on the frozen langchain-core 1.5.0; removed here on newer ones.
    monkeypatch.delattr(lc_exceptions, "ModelError", raising=False)
    monkeypatch.delattr(lc_exceptions, "ContextOverflowError")
    assert is_retryable(_openai_error(503)) is True
    assert is_retryable(_openai_error(401)) is False
    assert is_retryable(httpx.ConnectTimeout("connect")) is True
    assert is_retryable(ValueError("bad")) is False


# --- retry delay headers --------------------------------------------------


async def test_retry_after_seconds_sets_the_delay(no_sleep: list[float]) -> None:
    calls = _Calls(_openai_error(429, {"Retry-After": "2"}), "ok")
    assert await call_with_retry(calls, max_retries=2) == "ok"
    assert no_sleep == [2.0]


async def test_retry_after_ms_sets_the_delay(no_sleep: list[float]) -> None:
    calls = _Calls(_openai_error(503, {"retry-after-ms": "1500"}), "ok")
    assert await call_with_retry(calls, max_retries=2) == "ok"
    assert no_sleep == [1.5]


async def test_retry_after_http_date_sets_the_delay(no_sleep: list[float]) -> None:
    future = email.utils.formatdate(time.time() + 30, usegmt=True)
    calls = _Calls(_openai_error(503, {"Retry-After": future}), "ok")
    assert await call_with_retry(calls, max_retries=2) == "ok"
    assert len(no_sleep) == 1
    assert 27.0 <= no_sleep[0] <= 31.0


@pytest.mark.parametrize("value", ["soon", "inf", "nan", "-5"])
async def test_unusable_retry_after_falls_back_to_backoff(
    no_sleep: list[float], value: str
) -> None:
    calls = _Calls(_openai_error(503, {"Retry-After": value}), "ok")
    assert await call_with_retry(calls, max_retries=2) == "ok"
    assert no_sleep == [0.5]


# --- retry loop -----------------------------------------------------------


async def test_zero_retries_makes_one_attempt(no_sleep: list[float]) -> None:
    calls = _Calls(_openai_error(503), "ok")
    with pytest.raises(openai.InternalServerError):
        await call_with_retry(calls, max_retries=0)
    assert calls.count == 1
    assert no_sleep == []


async def test_exhaustion_raises_the_last_exception(no_sleep: list[float]) -> None:
    last = _openai_error(502)
    calls = _Calls(_openai_error(503), _openai_error(503), last)
    with pytest.raises(openai.InternalServerError) as raised:
        await call_with_retry(calls, max_retries=2)
    assert raised.value is last
    assert calls.count == 3


async def test_backoff_is_exponential_and_capped(no_sleep: list[float]) -> None:
    calls = _Calls(_openai_error(503))
    with pytest.raises(openai.InternalServerError):
        await call_with_retry(calls, max_retries=6)
    assert no_sleep == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]


async def test_jitter_shrinks_the_delay_by_at_most_a_quarter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(provider_resilience, "_sleep", _fake_sleep)
    monkeypatch.setattr(provider_resilience, "_random", lambda: 1.0)
    with pytest.raises(openai.InternalServerError):
        await call_with_retry(_Calls(_openai_error(503)), max_retries=1)
    assert delays == [0.375]


async def test_permanent_error_is_raised_after_one_attempt(no_sleep: list[float]) -> None:
    calls = _Calls(_openai_error(401))
    with pytest.raises(openai.AuthenticationError):
        await call_with_retry(calls, max_retries=5)
    assert calls.count == 1


async def test_invalid_url_is_raised_after_one_attempt(no_sleep: list[float]) -> None:
    calls = _Calls(httpx.InvalidURL("not a url"))
    with pytest.raises(httpx.InvalidURL):
        await call_with_retry(calls, max_retries=5)
    assert calls.count == 1


async def test_rejected_result_is_retried_and_last_one_returned(no_sleep: list[float]) -> None:
    calls = _Calls("failed-1", "failed-2", "failed-3")
    result = await call_with_retry(
        calls, max_retries=2, retry_result=lambda value: value.startswith("failed")
    )
    assert result == "failed-3"
    assert calls.count == 3


async def test_accepted_result_returns_immediately(no_sleep: list[float]) -> None:
    calls = _Calls("failed", "good", "failed")
    result = await call_with_retry(
        calls, max_retries=2, retry_result=lambda value: value == "failed"
    )
    assert result == "good"
    assert calls.count == 2


async def test_failed_result_then_permanent_error_raises_the_error(
    no_sleep: list[float],
) -> None:
    calls = _Calls("failed", _openai_error(401))
    with pytest.raises(openai.AuthenticationError):
        await call_with_retry(calls, max_retries=3, retry_result=lambda value: value == "failed")
    assert calls.count == 2


async def test_on_retry_reports_only_scheduled_retries(no_sleep: list[float]) -> None:
    notices: list[tuple[int, int, float]] = []
    calls = _Calls(_openai_error(503), _openai_error(503), _openai_error(503))
    with pytest.raises(openai.InternalServerError):
        await call_with_retry(calls, max_retries=2, on_retry=lambda *notice: notices.append(notice))
    assert notices == [(2, 3, 0.5), (3, 3, 1.0)]


async def test_custom_retry_on_is_honoured(no_sleep: list[float]) -> None:
    calls = _Calls(ValueError("transient by policy"), "ok")
    result = await call_with_retry(
        calls, max_retries=1, retry_on=lambda exc: isinstance(exc, ValueError)
    )
    assert result == "ok"


async def test_deadline_refuses_a_retry_whose_delay_would_consume_it(
    no_sleep: list[float],
) -> None:
    notices: list[tuple[int, int, float]] = []
    deadline = asyncio.get_running_loop().time() + 1.0
    calls = _Calls(_openai_error(429, {"Retry-After": "5"}), "ok")
    with pytest.raises(openai.RateLimitError):
        await call_with_retry(
            calls,
            max_retries=2,
            deadline=deadline,
            on_retry=lambda *notice: notices.append(notice),
        )
    assert calls.count == 1
    assert notices == []
    assert no_sleep == []


async def test_deadline_allows_a_retry_that_fits(no_sleep: list[float]) -> None:
    deadline = asyncio.get_running_loop().time() + 10.0
    calls = _Calls(_openai_error(429, {"Retry-After": "2"}), "ok")
    assert await call_with_retry(calls, max_retries=2, deadline=deadline) == "ok"


async def test_cancellation_during_the_call_propagates_without_retry() -> None:
    started = asyncio.Event()
    count = 0

    async def _blocked() -> str:
        nonlocal count
        count += 1
        started.set()
        await asyncio.Event().wait()
        return "never"

    task = asyncio.create_task(call_with_retry(_blocked, max_retries=3))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert count == 1


async def test_cancellation_during_backoff_prevents_another_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeping = asyncio.Event()

    async def _blocking_sleep(delay: float) -> None:
        sleeping.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(provider_resilience, "_sleep", _blocking_sleep)
    calls = _Calls(_openai_error(503), "ok")
    task = asyncio.create_task(call_with_retry(calls, max_retries=3))
    await asyncio.wait_for(sleeping.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls.count == 1


# --- settings ---------------------------------------------------------------


def test_resilience_settings_defaults_and_bounds() -> None:
    from pydantic import ValidationError

    from app.core.config import Settings

    settings = Settings(_env_file=None)
    assert settings.llm_request_timeout_seconds == 600.0
    assert settings.llm_connect_timeout_seconds == 5.0
    assert settings.llm_max_retries == 2
    for field, value in [
        ("llm_request_timeout_seconds", 0),
        ("llm_connect_timeout_seconds", -1),
        ("llm_max_retries", -1),
        ("llm_max_retries", 11),
    ]:
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **{field: value})
    assert Settings(_env_file=None, llm_max_retries=0).llm_max_retries == 0
    assert Settings(_env_file=None, llm_max_retries=10).llm_max_retries == 10


# --- answer-stream guard ---------------------------------------------------


def _guard_after_text(*, tags=None, metadata=None):
    from uuid import uuid4

    from app.ai.provider_resilience import AnswerStreamGuard

    guard = AnswerStreamGuard()
    run_id = uuid4()
    guard.on_chat_model_start({}, [[]], run_id=run_id, tags=tags, metadata=metadata)
    guard.on_stream_event(
        {"event": "content-block-delta", "delta": {"type": "text-delta", "text": "Hel"}},
        run_id=run_id,
    )
    return guard


def test_answer_text_from_a_public_node_commits_the_guard():
    guard = _guard_after_text(metadata={"langgraph_node": "chat_agent"})
    assert guard.committed is True


def test_unattributed_answer_text_commits_the_guard():
    assert _guard_after_text().committed is True


@pytest.mark.parametrize(
    ("tags", "metadata"),
    [
        (["internal"], None),
        (None, {"internal": True}),
        (None, {"langgraph_node": "planning_actions"}),
        (None, {"langgraph_node": "route"}),
    ],
    ids=["internal-tag", "internal-metadata", "private-node", "router-node"],
)
def test_text_that_can_never_be_published_leaves_retries_available(tags, metadata):
    assert _guard_after_text(tags=tags, metadata=metadata).committed is False


def test_reasoning_and_tool_fragments_do_not_commit_the_guard():
    from uuid import uuid4

    from app.ai.provider_resilience import AnswerStreamGuard

    guard = AnswerStreamGuard()
    run_id = uuid4()
    guard.on_chat_model_start({}, [[]], run_id=run_id, metadata={"langgraph_node": "chat_agent"})
    for event in (
        {"event": "content-block-delta", "delta": {"type": "reasoning-delta", "reasoning": "x"}},
        {"event": "content-block-start", "content": {"type": "tool_call_chunk", "args": "{"}},
        {"event": "content-block-delta", "delta": {"type": "text-delta", "text": ""}},
    ):
        guard.on_stream_event(event, run_id=run_id)
    assert guard.committed is False


@pytest.mark.parametrize(
    ("failure", "refused"),
    [
        (_openai_error(400), True),
        (_openai_error(429), True),
        (_gemini_client_error(429), True),
        (httpx.ConnectError("refused"), True),
        (_chained(RuntimeError("adapter"), httpx.ConnectTimeout("no route")), True),
        # From here on, the request may have been carried out.
        (_openai_error(408), False),
        (_openai_error(500), False),
        (_openai_error(502), False),
        # Overloaded: neither provider says that nothing was generated or charged.
        (_openai_error(503), False),
        (
            _chained(
                RuntimeError("adapter"),
                genai_errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}}),
            ),
            False,
        ),
        (_openai_error(504), False),
        (httpx.ReadTimeout("no answer"), False),
        (httpx.RemoteProtocolError("closed"), False),
        (RuntimeError("anything else"), False),
    ],
)
def test_only_a_request_that_was_not_carried_out_counts_as_refused(failure, refused):
    """What may be repeated without paying for a second picture."""
    assert provider_refused(failure) is refused
