"""What an operator can see of background work, and what they must never see.

The state is read from PostgreSQL when it is asked for. What happens in a worker
is tallied in Redis, because nothing scrapes a worker.
"""

from __future__ import annotations

import asyncio
import threading
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.health import create_health_router
from app.observability import background
from app.observability.background import (
    BackgroundLoad,
    BackgroundMetrics,
    EventTally,
    count_conflict,
    count_recovery,
    count_refused_write,
)
from app.repositories.background_lease import LeaseLost
from app.services.background_runner import BackgroundRunner
from app.services.generation_registry import GenerationRegistry
from tests.test_chat_worker import FAST, ScriptedLeases


class _Redis:
    """The two commands the tally uses."""

    def __init__(self, broken: bool = False) -> None:
        self.broken = broken
        self.hashes: dict[str, dict[str, int]] = {}
        self.closed = False

    def hincrby(self, key: str, name: str, amount: int) -> int:
        if self.broken:
            raise ConnectionError("no broker")
        fields = self.hashes.setdefault(key, {})
        fields[name] = fields.get(name, 0) + amount
        return fields[name]

    def hgetall(self, key: str) -> dict[str, str]:
        if self.broken:
            raise ConnectionError("no broker")
        return {name: str(value) for name, value in self.hashes.get(key, {}).items()}

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def tally(monkeypatch):
    opened = EventTally(_Redis())
    monkeypatch.setattr(background, "_tally", opened)
    yield opened
    opened.close()


def _events(tally: EventTally) -> dict[str, int]:
    tally.flush()
    return tally.read()


def _load(**values) -> BackgroundLoad:
    return BackgroundLoad(**values)


def _page(load=None, tally: EventTally | None = None) -> str:
    metrics = BackgroundMetrics(measure=load or _load, tally=lambda: tally)
    app = FastAPI()
    app.include_router(create_health_router(background_metrics=metrics))
    response = TestClient(app).get("/metrics/background-generations")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    return response.text


def test_the_page_shows_the_queue_the_leases_and_the_jobs():
    text = _page(
        lambda: _load(
            queue_age_seconds=12.5,
            expired_leases=2,
            expired_lease_age_seconds=31.0,
            jobs={"queued": 3, "needs_review": 1},
        )
    )

    assert "background_generation_queue_age_seconds 12.5" in text
    assert "background_generation_expired_leases 2.0" in text
    assert "background_generation_expired_lease_age_seconds 31.0" in text
    assert 'background_generation_jobs{phase="queued"} 3.0' in text
    assert 'background_generation_jobs{phase="needs_review"} 1.0' in text
    # Shown as nothing rather than left out, so that an alert has a series to read.
    assert 'background_generation_jobs{phase="working"} 0.0' in text


def test_the_page_shows_what_every_process_counted(tally):
    count_recovery()
    count_recovery()
    count_refused_write()
    count_conflict("stale_command")
    tally.flush()

    text = _page(tally=tally)

    assert "background_generation_recoveries_total 2.0" in text
    assert "background_generation_stale_writes_refused_total 1.0" in text
    assert 'background_generation_command_conflicts_total{code="stale_command"} 1.0' in text


def test_a_conflict_code_nobody_listed_is_other(tally):
    count_conflict(f"user-{uuid4()}")

    assert _events(tally) == {"conflict:other": 1}


def test_a_field_somebody_else_put_in_the_tally_is_not_a_label(tally):
    tally._redis.hincrby(background.TALLY_KEY, "conflict:user-1", 1)

    assert "user-1" not in _page(tally=tally)


def test_the_page_says_so_when_it_cannot_see():
    def unreachable():
        raise ConnectionError("password=secret")

    text = _page(unreachable, tally=EventTally(_Redis(broken=True)))

    assert 'background_generation_metrics_available{source="database"} 0.0' in text
    assert 'background_generation_metrics_available{source="events"} 0.0' in text
    # No number is better than one that says that all is well.
    assert "background_generation_queue_age_seconds " not in text
    assert "background_generation_recoveries_total " not in text
    assert "secret" not in text


def test_counting_without_redis_changes_nothing(monkeypatch):
    broken = EventTally(_Redis(broken=True))
    monkeypatch.setattr(background, "_tally", broken)
    count_recovery()
    broken.flush()
    broken.close()
    count_recovery()
    monkeypatch.setattr(background, "_tally", None)
    count_recovery()


def test_counting_does_not_wait_for_redis(monkeypatch):
    answer = threading.Event()

    class Slow(_Redis):
        def hincrby(self, *args):
            answer.wait(10)
            return super().hincrby(*args)

    slow = EventTally(Slow())
    monkeypatch.setattr(background, "_tally", slow)
    count_recovery()
    # Returned while Redis is still silent.
    assert slow._redis.hashes == {}
    answer.set()

    assert _events(slow) == {"recovery": 1}
    slow.close()
    assert slow._redis.closed


@pytest.mark.parametrize(("held", "counted"), [(False, 1), (True, 0)])
async def test_a_write_refused_to_a_replaced_worker_is_counted(tally, held, counted):
    leases = ScriptedLeases()
    leases.held, leases.ends_with = held, None

    async def execute(_job):
        raise LeaseLost("job")

    runner = BackgroundRunner(
        repository=leases, execute=execute, registry=GenerationRegistry(), timing=FAST
    )
    await runner.run(uuid4())

    events = await asyncio.to_thread(_events, tally)
    assert events.get("stale_write_refused", 0) == counted


async def test_a_worker_that_noticed_in_time_made_no_stale_write(tally):
    leases = ScriptedLeases(renewals=lambda: False)
    leases.held, leases.ends_with = False, None

    async def execute(_job):
        await asyncio.Event().wait()

    runner = BackgroundRunner(
        repository=leases, execute=execute, registry=GenerationRegistry(), timing=FAST
    )
    assert await runner.run(uuid4()) == "lease_lost"

    assert await asyncio.to_thread(_events, tally) == {}
