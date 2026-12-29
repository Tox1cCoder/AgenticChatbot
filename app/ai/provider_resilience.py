"""One retry policy for provider calls.

The router, the answer-specialist middleware, and the legacy agent loop all
call :func:`call_with_retry` with :func:`is_retryable`, so a provider failure
is classified, delayed, and surfaced the same way on every covered path. SDK
clients on those paths are built with ``max_retries=0``: retries happen here,
once, never stacked on top of a transport-level retry.
"""

from __future__ import annotations

import asyncio
import contextlib
import email.utils
import math
import random
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextvars import ContextVar
from typing import Any, TypeVar
from uuid import UUID

import httpx
import langchain_core.exceptions as _lc_exceptions
from langchain_core.callbacks import BaseCallbackHandler, BaseCallbackManager
from langchain_core.runnables.config import var_child_runnable_config

from app.ai.context_overflow import is_context_overflow_error
from app.ai.request_budget import ContextBudgetExceededError
from app.core.exceptions.http import CustomHTTPException

T = TypeVar("T")

# Indirection points so tests can drive delays without real time.
_sleep = asyncio.sleep
_random = random.random

INITIAL_RETRY_DELAY_SECONDS = 0.5
MAX_BACKOFF_SECONDS = 8.0
# A provider asking for a longer wait than this is telling us the request will
# not succeed soon; waiting would hold the turn hostage, so the error surfaces.
MAX_RETRY_AFTER_SECONDS = 120.0

_CHAIN_LIMIT = 8
_PERMANENT_STATUSES = frozenset({400, 401, 403, 404})
_TRANSIENT_STATUSES = frozenset({408, 409, 429})

_TRANSIENT_TRANSPORT_TYPES: tuple[type[BaseException], ...] = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    TimeoutError,
    ConnectionError,
)


def _optional_transport_types() -> tuple[type[BaseException], ...]:
    types: list[type[BaseException]] = []
    try:
        import openai

        # A timeout is always transient. APIConnectionError is deliberately
        # absent: the OpenAI SDK wraps every request failure in it, an invalid
        # URL included, so its chained cause decides instead.
        types.append(openai.APITimeoutError)
    except ImportError:
        pass
    try:
        import aiohttp

        types.extend([aiohttp.ClientConnectionError, aiohttp.ServerTimeoutError])
    except ImportError:
        pass
    return tuple(types)


_TRANSIENT_TRANSPORT_TYPES = _TRANSIENT_TRANSPORT_TYPES + _optional_transport_types()


def _langchain_type(name: str) -> type[BaseException] | None:
    """Look a LangChain exception up at call time; older cores lack the taxonomy."""
    candidate = getattr(_lc_exceptions, name, None)
    return candidate if isinstance(candidate, type) else None


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield ``exc`` and its causes/contexts, bounded and cycle-safe."""
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending and len(seen) < _CHAIN_LIMIT:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for linked in (current.__cause__, current.__context__):
            if linked is not None and id(linked) not in seen:
                pending.append(linked)


def _as_status(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 100 <= value <= 599 else None


def _error_status(value: Any) -> int | None:
    """An HTTP status that reports a failure; a success status says nothing.

    An error delivered inside a streamed 200 carries that 200 on its response
    (google-genai fixes ``HttpResponse.status_code`` at 200); the real status
    is then only on the exception.
    """
    status = _as_status(value)
    return status if status is not None and status >= 400 else None


def _exception_status(linked: BaseException) -> int | None:
    status = _error_status(getattr(linked, "status_code", None))
    return status if status is not None else _error_status(getattr(linked, "code", None))


def _http_metadata(exc: BaseException) -> tuple[int | None, Mapping[str, str]]:
    """Return the status and headers of the first response found in the chain."""
    for linked in _exception_chain(exc):
        response = getattr(linked, "response", None)
        if response is not None:
            status = _error_status(getattr(response, "status_code", None))
            if status is None:
                status = _error_status(getattr(response, "status", None))
            if status is None:
                status = _exception_status(linked)
            headers = getattr(response, "headers", None) or {}
            return status, {str(key).lower(): str(value) for key, value in headers.items()}
        status = _exception_status(linked)
        if status is not None:
            return status, {}
    return None, {}


def _finite_non_negative(value: str) -> float | None:
    try:
        parsed = float(value)
    except ValueError:
        return None
    if not math.isfinite(parsed) or parsed < 0:
        return None
    return parsed


def _retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    """Parse ``retry-after-ms`` or ``retry-after`` (seconds or HTTP date)."""
    milliseconds = headers.get("retry-after-ms")
    if milliseconds is not None:
        parsed_ms = _finite_non_negative(milliseconds.strip())
        if parsed_ms is not None:
            return parsed_ms / 1000.0
    value = headers.get("retry-after")
    if value is None:
        return None
    seconds = _finite_non_negative(value.strip())
    if seconds is not None:
        return seconds
    try:
        moment = email.utils.parsedate_to_datetime(value.strip())
    except (TypeError, ValueError):
        return None
    if moment is None:
        return None
    delay = moment.timestamp() - time.time()
    return delay if delay >= 0 else None


def _is_context_overflow(exc: BaseException) -> bool:
    overflow_type = _langchain_type("ContextOverflowError")
    for linked in _exception_chain(exc):
        if overflow_type is not None and isinstance(linked, overflow_type):
            return True
        if is_context_overflow_error(linked):
            return True
    return False


def _langchain_classification(exc: BaseException) -> bool | None:
    model_error = _langchain_type("ModelError")
    if model_error is None:
        return None
    for linked in _exception_chain(exc):
        if isinstance(linked, model_error):
            return bool(getattr(linked, "is_retryable", False))
    return None


def is_retryable(exc: BaseException) -> bool:
    """Return whether repeating the same provider request may succeed."""
    if not isinstance(exc, Exception) or isinstance(exc, asyncio.CancelledError):
        return False
    if _is_context_overflow(exc):
        return False
    status, headers = _http_metadata(exc)
    if status in _PERMANENT_STATUSES:
        return False
    delay = _retry_after_seconds(headers)
    if delay is not None and delay > MAX_RETRY_AFTER_SECONDS:
        return False
    should_retry = headers.get("x-should-retry", "").strip().lower()
    if should_retry in ("true", "false"):
        return should_retry == "true"
    if status is not None:
        return status in _TRANSIENT_STATUSES or status >= 500
    classified = _langchain_classification(exc)
    if classified is not None:
        return classified
    return any(isinstance(linked, _TRANSIENT_TRANSPORT_TYPES) for linked in _exception_chain(exc))


def provider_refused(exc: BaseException) -> bool:
    """Whether the provider declined the request, or never received it.

    A timeout, a lost connection and any 5xx leave that open: the request may have
    been carried out with nobody left to hear about it. That includes a 503, even
    one that asks for a retry: neither OpenAI nor Google documents that an
    overloaded request was not processed or not charged.
    """
    status, _ = _http_metadata(exc)
    if status is None:
        never_sent = (ContextBudgetExceededError, httpx.ConnectError, httpx.ConnectTimeout)
        return any(isinstance(linked, never_sent) for linked in _exception_chain(exc))
    return 400 <= status < 500 and status != 408


def _backoff_seconds(retry_index: int) -> float:
    base = min(INITIAL_RETRY_DELAY_SECONDS * (2**retry_index), MAX_BACKOFF_SECONDS)
    return base * (1 - 0.25 * _random())


def _delay_for(exc: BaseException | None, retry_index: int) -> float:
    if exc is not None:
        _, headers = _http_metadata(exc)
        delay = _retry_after_seconds(headers)
        if delay is not None:
            return delay
    return _backoff_seconds(retry_index)


async def call_with_retry(
    call: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    retry_on: Callable[[BaseException], bool] = is_retryable,
    retry_result: Callable[[T], object] | None = None,
    deadline: float | None = None,
    on_retry: Callable[[int, int, float], object] | None = None,
) -> T:
    """Await ``call`` until it succeeds, retrying eligible failures.

    ``retry_result`` flags a returned value as failed (truthy = retry). When
    attempts or time run out the last failed value is returned or the last
    exception re-raised. ``deadline`` is an absolute event-loop time; a retry
    whose delay would reach it is not scheduled. ``on_retry(next_attempt,
    max_attempts, delay_seconds)`` fires only for a retry that will happen.
    Cancellation propagates immediately, during the call and the backoff.
    """
    max_attempts = max(0, max_retries) + 1
    loop = asyncio.get_running_loop()
    for attempt in range(1, max_attempts + 1):
        error: Exception | None = None
        try:
            result = await call()
        except Exception as exc:  # CancelledError is a BaseException and passes through.
            if not retry_on(exc):
                raise
            error = exc
        else:
            if retry_result is None or not retry_result(result):
                return result
        delay = _delay_for(error, attempt - 1)
        out_of_attempts = attempt >= max_attempts
        out_of_time = deadline is not None and loop.time() + delay >= deadline
        if out_of_attempts or out_of_time:
            if error is not None:
                raise error
            return result
        if on_retry is not None:
            on_retry(attempt + 1, max_attempts, delay)
        await _sleep(delay)
    raise AssertionError("unreachable: the final attempt always returns or raises")


# --- answer-stream guard -------------------------------------------------------

PROVIDER_STREAM_INTERRUPTED = "provider_stream_interrupted"
PROVIDER_STREAM_INTERRUPTED_TEXT = "The provider connection was interrupted. Retry the answer."


def provider_stream_interrupted() -> CustomHTTPException:
    """The sanitized, retryable terminal error for a stream that broke after text.

    The provider's own message is not included: it can carry URLs or request
    identifiers. Raise it ``from`` the provider error so the original is logged.
    """
    return CustomHTTPException(503, PROVIDER_STREAM_INTERRUPTED_TEXT, PROVIDER_STREAM_INTERRUPTED)


def is_provider_stream_interrupted(exc: BaseException) -> bool:
    return (
        isinstance(exc, CustomHTTPException)
        and getattr(exc, "error_code", None) == PROVIDER_STREAM_INTERRUPTED
    )


# --- model unavailable -----------------------------------------------------------

MODEL_UNAVAILABLE = "model_unavailable"
MODEL_UNAVAILABLE_TEXT = (
    "The selected model is not available from its provider. "
    "Choose a model listed in Settings, then send the message again."
)


def is_model_unavailable(exc: BaseException) -> bool:
    """Whether the provider reported the requested model as missing or retired.

    A retired model (``gemini-3-pro-preview``) answers 404 on every call, so
    :func:`is_retryable` already refuses to repeat it; this names the outcome.
    """
    not_found = _langchain_type("ModelNotFoundError")
    if not_found is not None and any(
        isinstance(linked, not_found) for linked in _exception_chain(exc)
    ):
        return True
    status, _headers = _http_metadata(exc)
    return status == 404


def model_unavailable() -> CustomHTTPException:
    """The sanitized, non-retriable terminal error for a missing or retired model.

    The provider's message is not included; raise it ``from`` the provider error
    so the original is logged.
    """
    return CustomHTTPException(503, MODEL_UNAVAILABLE_TEXT, MODEL_UNAVAILABLE)


def is_model_unavailable_error(exc: BaseException) -> bool:
    return (
        isinstance(exc, CustomHTTPException)
        and getattr(exc, "error_code", None) == MODEL_UNAVAILABLE
    )


def surface_provider_failure(exc: Exception) -> Exception:
    """The error a turn reports for a provider failure that ends it."""
    return model_unavailable() if is_model_unavailable(exc) else exc


def _is_internal(tags: Any, metadata: Any) -> bool:
    """Whether this run's text can never reach the user.

    Mirrors the stream projector: an ``internal`` tag or flag, or a model run
    attributed to a control-plane node. Unattributed runs count as public.
    """
    if isinstance(tags, (list, tuple)) and "internal" in tags:
        return True
    if not isinstance(metadata, Mapping):
        return False
    if metadata.get("internal") is True:
        return True
    # Imported here: the projector lives in the service layer, which imports
    # this module's callers.
    from app.services.event_streaming.langchain_v3 import _is_internal_node, _node_from_metadata

    return _is_internal_node(_node_from_metadata(dict(metadata)), metadata=dict(metadata))


def _text_from_stream_event(event: Any) -> str:
    """Answer-class text carried by one LangChain v3 protocol event."""
    if not isinstance(event, Mapping):
        return ""
    kind = event.get("event")
    if kind == "content-block-delta":
        delta = event.get("delta")
        if isinstance(delta, Mapping) and delta.get("type") == "text-delta":
            return str(delta.get("text") or "")
        return ""
    if kind in ("content-block-start", "content-block-finish"):
        block = event.get("content")
        if isinstance(block, Mapping) and block.get("type") == "text":
            return str(block.get("text") or "")
    return ""


def _text_from_chunk(token: Any, chunk: Any) -> str:
    message = getattr(chunk, "message", None)
    if message is not None:
        text = getattr(message, "text", "")
        return text if isinstance(text, str) else ""
    return token if isinstance(token, str) else ""


class AnswerStreamGuard(BaseCallbackHandler):
    """Records, at the producer, whether a model call has emitted answer text.

    Installed as an inherited callback around one logical model call (every
    retry, compaction, and fallback attempt inside it). Once any non-internal
    chat-model run under it emits non-empty text, replaying the call would show
    the user a second answer, so ``committed`` turns true and stays true.
    Reasoning, tool-call fragments, and empty chunks do not commit.

    It runs inline (synchronously, in the producer's callback dispatch), so the
    flag is set before the chunk can be scheduled to any consumer -- including
    one that buffers text before publishing it.
    """

    run_inline = True

    def __init__(self) -> None:
        super().__init__()
        self.committed = False
        self._active_runs: set[UUID] = set()

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        private = (metadata or {}).get("answer_visibility") == "private"
        if not _is_internal(tags, metadata) and not private:
            self._active_runs.add(run_id)

    def on_llm_new_token(self, token: str, *, chunk: Any = None, run_id: UUID, **kwargs: Any):
        if run_id in self._active_runs and _text_from_chunk(token, chunk):
            self.committed = True

    def on_stream_event(self, event: Any, *, run_id: UUID, **kwargs: Any) -> None:
        if run_id in self._active_runs and _text_from_stream_event(event):
            self.committed = True

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._active_runs.discard(run_id)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._active_runs.discard(run_id)

    @contextlib.contextmanager
    def installed(self) -> Iterator[AnswerStreamGuard]:
        """Attach this guard to every runnable started in the current context.

        A model invoked without an explicit config inherits the child config
        from LangChain's context variable, so extending that config's callbacks
        reaches the provider call without changing what the caller passes.
        """
        parent = var_child_runnable_config.get() or {}
        callbacks = parent.get("callbacks")
        if isinstance(callbacks, BaseCallbackManager):
            extended: Any = callbacks.copy()
            extended.add_handler(self, inherit=True)
        else:
            extended = [*(callbacks or []), self]
        config_token = var_child_runnable_config.set({**parent, "callbacks": extended})
        guard_token = _ACTIVE_GUARD.set(self)
        try:
            yield self
        finally:
            _ACTIVE_GUARD.reset(guard_token)
            var_child_runnable_config.reset(config_token)


_ACTIVE_GUARD: ContextVar[AnswerStreamGuard | None] = ContextVar(
    "answer_stream_guard", default=None
)


def active_answer_guard() -> AnswerStreamGuard | None:
    """The guard of the model invocation currently in progress, if any."""
    return _ACTIVE_GUARD.get()


@contextlib.contextmanager
def answer_stream_guard() -> Iterator[AnswerStreamGuard]:
    """The guard for the enclosing model invocation, installing one if none is active.

    An outer recovery scope (several attempts that would each replay the
    answer) installs the guard once; every call nested inside it shares that
    guard instead of starting a fresh, uncommitted one.
    """
    active = _ACTIVE_GUARD.get()
    if active is not None:
        yield active
        return
    with AnswerStreamGuard().installed() as guard:
        yield guard
