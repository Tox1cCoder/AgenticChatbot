"""One retry policy for provider calls.

The router, the answer-specialist middleware, and the legacy agent loop all
call :func:`call_with_retry` with :func:`is_retryable`, so a provider failure
is classified, delayed, and surfaced the same way on every covered path. SDK
clients on those paths are built with ``max_retries=0``: retries happen here,
once, never stacked on top of a transport-level retry.
"""

from __future__ import annotations

import asyncio
import email.utils
import math
import random
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from typing import Any, TypeVar

import httpx
import langchain_core.exceptions as _lc_exceptions

from app.ai.context_overflow import is_context_overflow_error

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


def _http_metadata(exc: BaseException) -> tuple[int | None, Mapping[str, str]]:
    """Return the status and headers of the first response found in the chain."""
    for linked in _exception_chain(exc):
        response = getattr(linked, "response", None)
        if response is not None:
            status = _as_status(getattr(response, "status_code", None))
            if status is None:
                status = _as_status(getattr(response, "status", None))
            if status is None:
                status = _as_status(getattr(linked, "status_code", None))
            if status is None:
                status = _as_status(getattr(linked, "code", None))
            headers = getattr(response, "headers", None) or {}
            return status, {str(key).lower(): str(value) for key, value in headers.items()}
        status = _as_status(getattr(linked, "status_code", None))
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
