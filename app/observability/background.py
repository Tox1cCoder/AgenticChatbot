"""What an operator can see of background work, without seeing whose it is.

The state -- how long jobs wait, which leases ran out, what is parked -- is read
from PostgreSQL when it is asked for, so it is never older than the scrape. Events
happen in worker processes, which nothing scrapes, so they are tallied in one small
Redis hash with a closed set of fields. The tally is best effort: an event that
cannot be counted is dropped, and flushing Redis starts it again from zero.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, Metric

from app.observability.labels import bounded_label

logger = logging.getLogger(__name__)

__all__ = [
    "BackgroundLoad",
    "BackgroundMetrics",
    "EventTally",
    "close_event_tally",
    "count_conflict",
    "count_recovery",
    "count_refused_write",
    "open_event_tally",
]

TALLY_KEY = "background_generation:events:v1"
_RECOVERY = "recovery"
_STALE_WRITE = "stale_write_refused"
_CONFLICT = "conflict:"
_CONFLICT_CODES = (
    "background_control_required",
    "continuation_unavailable",
    "conversation_moved_on",
    "conversation_turn_conflict",
    "idempotency_key_conflict",
    "illegal_transition",
    "stale_command",
    "other",
)
#: A finished job is history, not load. One that needs a review stays in view.
_PHASES = (
    "queued",
    "working",
    "waiting_for_approval",
    "waiting_for_device",
    "waiting_to_continue",
    "needs_review",
)
_REDIS_TIMEOUT_SECONDS = 0.5


@dataclass(frozen=True)
class BackgroundLoad:
    """The state of all background jobs at one moment."""

    #: Since the job that has waited longest for a worker was accepted or resumed.
    queue_age_seconds: float = 0.0
    expired_leases: int = 0
    expired_lease_age_seconds: float = 0.0
    jobs: dict[str, int] = field(default_factory=dict)


class EventTally:
    """Counts shared by every process of a deployment."""

    def __init__(self, client: Any) -> None:
        self._redis = client
        # Counting must not hold up an event loop, nor a transaction.
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="background-tally")

    def add(self, name: str) -> None:
        try:
            self._writer.submit(self._add, name)
        except RuntimeError:
            logger.debug("A background event came after its tally was closed")

    def _add(self, name: str) -> None:
        try:
            self._redis.hincrby(TALLY_KEY, name, 1)
        except Exception as exc:  # noqa: BLE001 - a count is not worth a job
            logger.warning("Could not count a background event: %s", type(exc).__name__)

    def flush(self) -> None:
        """Wait until everything counted so far was sent."""
        self._writer.submit(lambda: None).result()

    def read(self) -> dict[str, int]:
        return {str(name): int(value) for name, value in self._redis.hgetall(TALLY_KEY).items()}

    def close(self) -> None:
        self._writer.shutdown(wait=True)
        self._redis.close()


_tally: EventTally | None = None


def open_event_tally(redis_url: str) -> None:
    """Count this process's events. Until then, and without Redis, they are dropped."""
    global _tally
    if not (redis_url or "").strip():
        return
    import redis

    close_event_tally()
    _tally = EventTally(
        redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=_REDIS_TIMEOUT_SECONDS,
            socket_timeout=_REDIS_TIMEOUT_SECONDS,
        )
    )


def close_event_tally() -> None:
    global _tally
    tally, _tally = _tally, None
    if tally is not None:
        tally.close()


def _count(name: str) -> None:
    if _tally is not None:
        _tally.add(name)


def count_recovery() -> None:
    """A worker took over a job whose worker was lost."""
    _count(_RECOVERY)


def count_refused_write() -> None:
    """A worker that no longer held its job tried to write, and was refused."""
    _count(_STALE_WRITE)


def count_conflict(code: str) -> None:
    """A client's send or command was refused with a 409."""
    _count(_CONFLICT + bounded_label(code, _CONFLICT_CODES))


class BackgroundMetrics:
    """The Prometheus page. Reads both sources each time it is rendered."""

    def __init__(
        self,
        measure: Callable[[], BackgroundLoad],
        tally: Callable[[], EventTally | None] = lambda: _tally,
    ) -> None:
        self._measure = measure
        self._tally = tally
        self.registry = CollectorRegistry()
        self.registry.register(self)

    def render(self) -> bytes:
        return generate_latest(self.registry)

    @staticmethod
    def describe() -> Iterable[Metric]:
        """Nothing, so that registering does not read either source."""
        return []

    def collect(self) -> Iterable[Metric]:
        load = _read(self._measure)
        tally = self._tally()
        events = _read(tally.read) if tally is not None else None
        available = GaugeMetricFamily(
            "background_generation_metrics_available",
            "Whether the source of these metrics could be read. If not, they are left out.",
            labels=["source"],
        )
        available.add_metric(["database"], float(load is not None))
        available.add_metric(["events"], float(events is not None))
        yield available
        if load is not None:
            yield from _state(load)
        if events is not None:
            yield from _tallied(events)


def _read(source: Callable[[], Any]) -> Any:
    try:
        return source()
    except Exception as exc:  # noqa: BLE001 - reported as unavailable
        logger.warning("Could not read background metrics: %s", type(exc).__name__)
        return None


def _state(load: BackgroundLoad) -> Iterable[Metric]:
    yield GaugeMetricFamily(
        "background_generation_queue_age_seconds",
        "How long the job waiting longest for a worker has waited.",
        value=load.queue_age_seconds,
    )
    yield GaugeMetricFamily(
        "background_generation_expired_leases",
        "Jobs whose worker was lost and that no other worker has taken over yet.",
        value=load.expired_leases,
    )
    yield GaugeMetricFamily(
        "background_generation_expired_lease_age_seconds",
        "How long ago the oldest of those leases ran out.",
        value=load.expired_lease_age_seconds,
    )
    jobs = GaugeMetricFamily(
        "background_generation_jobs",
        "Jobs that are not finished, by phase. needs_review: a write with an unknown outcome "
        "blocked the job, which was ended for a person to check.",
        labels=["phase"],
    )
    for phase in _PHASES:
        jobs.add_metric([phase], load.jobs.get(phase, 0))
    yield jobs


def _tallied(events: dict[str, int]) -> Iterable[Metric]:
    yield CounterMetricFamily(
        "background_generation_recoveries",
        "Jobs taken over from a lost worker.",
        value=events.get(_RECOVERY, 0),
    )
    yield CounterMetricFamily(
        "background_generation_stale_writes_refused",
        "Runs ended because the worker wrote after it had lost the job. Nothing was written.",
        value=events.get(_STALE_WRITE, 0),
    )
    conflicts = CounterMetricFamily(
        "background_generation_command_conflicts",
        "Sends and commands refused with a 409, by error code.",
        labels=["code"],
    )
    for code in _CONFLICT_CODES:
        conflicts.add_metric([code], events.get(_CONFLICT + code, 0))
    yield conflicts
