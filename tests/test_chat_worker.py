"""One worker process running background jobs.

The lease rules are PostgreSQL's and are tested against it. Here the storage is a
script, so that what the worker does with each answer can be seen: when it stops
the graph, when it hands a job back, and when it reports a failure.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import replace
from uuid import UUID, uuid4

import pytest

from app.core.config import settings
from app.models.generation import GenerationStatus, WorkOperation
from app.repositories.background_lease import MAX_ACTIVE_SECONDS, LeaseLost
from app.schemas.generation import BackgroundJob, BackgroundLease, TurnUsage
from app.services import client_runtime_store
from app.services.background_runner import BackgroundRunner, RunnerTiming, TurnFailed
from app.services.client_runtime_store import InMemoryClientRuntimeStore
from app.services.generation_registry import GenerationRegistry
from app.workers import chat
from app.workers.celery_app import celery_app
from app.workers.chat_resources import _require_shared_device_bridge

FAST = RunnerTiming(renew_seconds=0.02, lease_seconds=0.15, tick_seconds=0.005)


class ScriptedLeases:
    """Grants one lease and records what the worker asks for afterwards."""

    def __init__(self, *, claimable: bool = True, renewals=lambda: True) -> None:
        self.lease = BackgroundLease(generation_id=uuid4(), token=uuid4(), epoch=0)
        self.claimable = claimable
        self.renewals = renewals
        self.calls: list[str] = []
        self.concluded: list[str | None] = []
        self.ends_with: GenerationStatus | None = GenerationStatus.STOPPED
        self.held = True

    async def aclaim(self, generation_id):
        self.calls.append("claim")
        return self.lease if self.claimable else None

    async def aload(self, lease):
        return BackgroundJob(
            lease=lease,
            user_id=uuid4(),
            conversation_id=uuid4(),
            logical_turn_id="turn",
            checkpoint_thread_id="thread",
            reserved_reply_id=uuid4(),
            operation=WorkOperation.START,
            usage=TurnUsage(max_model_calls=10, max_tool_calls=10),
        )

    async def arenew(self, lease):
        self.calls.append("renew")
        answer = self.renewals()
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def aconclude(self, lease, *, failure=None):
        self.calls.append("conclude")
        self.concluded.append(failure)
        return self.ends_with

    async def arelinquish(self, lease):
        self.calls.append("relinquish")
        return self.held


def _runner(leases: ScriptedLeases, execute, **overrides) -> BackgroundRunner:
    values = {"registry": GenerationRegistry(), "timing": FAST, **overrides}
    return BackgroundRunner(repository=leases, execute=execute, **values)


async def _forever(job):
    await asyncio.Event().wait()


# --- the runner -------------------------------------------------------------------


async def test_a_job_that_cannot_be_claimed_is_not_executed():
    leases = ScriptedLeases(claimable=False)

    async def execute(job):
        raise AssertionError("executed without a lease")

    assert await _runner(leases, execute).run(leases.lease.generation_id) == "not_claimed"
    assert leases.calls == ["claim"]


async def test_the_heartbeat_lives_exactly_as_long_as_the_work():
    leases = ScriptedLeases()
    leases.ends_with = None  # The executor settled it.

    async def execute(job):
        await asyncio.sleep(0.1)

    assert await _runner(leases, execute).run(leases.lease.generation_id) == "finished"
    renewals = leases.calls.count("renew")
    assert renewals >= 2
    await asyncio.sleep(0.06)
    assert leases.calls.count("renew") == renewals


@pytest.mark.parametrize("ended", [GenerationStatus.STOPPED, None], ids=["stop", "taken-over"])
async def test_a_refused_renewal_cancels_the_graph(ended):
    leases = ScriptedLeases(renewals=lambda: False)
    leases.ends_with = ended
    cancelled = []

    async def execute(job):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(job.lease.token)
            raise

    async with asyncio.timeout(2):
        await _runner(leases, execute).run(leases.lease.generation_id)

    assert cancelled == [leases.lease.token]
    assert leases.concluded == [None]


async def test_one_failed_renewal_is_not_a_lost_lease():
    answers = iter([ConnectionError("database restarting")])
    leases = ScriptedLeases(renewals=lambda: next(answers, True))

    async def execute(job):
        await asyncio.sleep(0.1)

    await _runner(leases, execute).run(leases.lease.generation_id)

    assert leases.calls.count("renew") >= 2
    assert leases.concluded == ["unsettled"]


async def test_work_stops_before_an_unrenewable_lease_can_expire():
    leases = ScriptedLeases(renewals=lambda: ConnectionError("database gone"))
    started = asyncio.get_running_loop().time()

    async with asyncio.timeout(2):
        await _runner(leases, _forever).run(leases.lease.generation_id)

    assert asyncio.get_running_loop().time() - started < FAST.lease_seconds + 0.1


async def test_a_hanging_renewal_counts_as_no_renewal():
    leases = ScriptedLeases()

    async def hang(lease):
        await asyncio.Event().wait()

    leases.arenew = hang

    async with asyncio.timeout(2):
        await _runner(leases, _forever).run(leases.lease.generation_id)


async def test_a_stop_signal_reaches_a_blocked_graph_through_the_registry():
    leases = ScriptedLeases()
    registry = GenerationRegistry()
    running = asyncio.Event()

    async def execute(job):
        running.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(
        _runner(leases, execute, registry=registry).run(leases.lease.generation_id)
    )
    await running.wait()
    assert registry.request_cancel(leases.lease.generation_id)
    async with asyncio.timeout(2):
        assert await task == "stopped"
    assert leases.concluded == [None]
    assert leases.lease.generation_id not in registry


async def test_a_cancellation_nobody_recorded_hands_the_job_back():
    leases = ScriptedLeases()
    leases.ends_with = None
    registry = GenerationRegistry()

    async def execute(job):
        registry.request_cancel(job.lease.generation_id)
        await asyncio.Event().wait()

    outcome = await _runner(leases, execute, registry=registry).run(leases.lease.generation_id)

    assert outcome == "relinquished"


async def test_a_failure_is_reported_without_its_message(caplog):
    leases = ScriptedLeases()
    leases.ends_with = GenerationStatus.FAILED

    async def execute(job):
        raise ValueError("user text that must not be logged")

    assert await _runner(leases, execute).run(leases.lease.generation_id) == "failed"
    assert leases.concluded == ["execution_failed"]
    assert "user text" not in caplog.text


async def test_a_turn_that_names_its_reason_is_recorded_with_it():
    leases = ScriptedLeases()
    leases.ends_with = GenerationStatus.FAILED

    async def execute(job):
        raise TurnFailed("checkpoint_missing")

    assert await _runner(leases, execute).run(leases.lease.generation_id) == "failed"
    assert leases.concluded == ["checkpoint_missing"]


async def test_the_follow_up_runs_once_the_job_is_settled_and_unleased():
    leases = ScriptedLeases()
    leases.ends_with = None

    async def follow_up():
        leases.calls.append("follow_up")
        renewals = leases.calls.count("renew")
        await asyncio.sleep(0.06)
        assert leases.calls.count("renew") == renewals

    async def execute(job):
        return follow_up

    assert await _runner(leases, execute).run(leases.lease.generation_id) == "finished"
    assert leases.calls[-2:] == ["conclude", "follow_up"]


async def test_a_turn_that_ended_otherwise_has_no_follow_up():
    leases = ScriptedLeases()  # Concludes as stopped: the executor settled nothing.

    async def follow_up():
        raise AssertionError("enriched an answer that was never saved")

    async def execute(job):
        return follow_up

    assert await _runner(leases, execute).run(leases.lease.generation_id) == "stopped"


@pytest.mark.parametrize("trouble", ["hangs", "raises"])
async def test_a_follow_up_cannot_undo_or_hold_up_a_finished_job(trouble):
    leases = ScriptedLeases()
    leases.ends_with = None

    async def follow_up():
        if trouble == "raises":
            raise RuntimeError("title model is down")
        await asyncio.Event().wait()

    async def execute(job):
        return follow_up

    timing = replace(FAST, follow_up_seconds=0.05)
    async with asyncio.timeout(2):
        outcome = await _runner(leases, execute, timing=timing).run(leases.lease.generation_id)

    assert outcome == "finished"


async def test_a_write_refused_for_its_lease_is_not_reported_as_a_failure():
    leases = ScriptedLeases()
    leases.ends_with, leases.held = None, False

    async def execute(job):
        raise LeaseLost("taken over")

    assert await _runner(leases, execute).run(leases.lease.generation_id) == "lease_lost"
    assert leases.concluded == [None]


async def test_a_write_refused_because_of_a_stop_ends_as_stopped():
    leases = ScriptedLeases()

    async def execute(job):
        raise LeaseLost("stop requested")

    assert await _runner(leases, execute).run(leases.lease.generation_id) == "stopped"


async def test_draining_waits_for_a_write_and_then_hands_the_job_back():
    leases = ScriptedLeases()
    writing = True
    finished_write = []

    async def execute(job):
        nonlocal writing
        await asyncio.sleep(0.05)
        finished_write.append(True)
        writing = False
        await asyncio.Event().wait()

    runner = _runner(
        leases, execute, draining=lambda: True, write_in_flight=lambda: writing
    )
    async with asyncio.timeout(2):
        assert await runner.run(leases.lease.generation_id) == "relinquished"

    assert finished_write == [True]
    assert "conclude" not in leases.calls


async def test_a_cancelled_worker_hands_the_job_back():
    leases = ScriptedLeases()
    task = asyncio.create_task(_runner(leases, _forever).run(leases.lease.generation_id))
    await asyncio.sleep(0.03)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert leases.calls[-1] == "relinquish"


# --- the process around it -----------------------------------------------------------


class _Resources:
    def __init__(self) -> None:
        self.opened: list[asyncio.AbstractEventLoop] = []
        self.closed: list[asyncio.AbstractEventLoop] = []
        self.ran: list[tuple[UUID, asyncio.AbstractEventLoop]] = []
        self.fail = False

    async def open(self, stack):
        if self.fail:
            raise ConnectionError("no database yet")
        loop = asyncio.get_running_loop()
        self.opened.append(loop)

        async def close():
            self.closed.append(asyncio.get_running_loop())

        stack.push_async_callback(close)
        return self

    async def run(self, generation_id):
        self.ran.append((generation_id, asyncio.get_running_loop()))
        return "finished"


def test_one_loop_and_one_set_of_resources_serve_every_job():
    resources = _Resources()
    process = chat.WorkerProcess(resources.open)

    ids = [uuid4(), uuid4()]
    assert [process.run(item) for item in ids] == ["finished", "finished"]
    process.close()

    (loop,) = resources.opened
    assert [item for item, _ in resources.ran] == ids
    assert {ran_on for _, ran_on in resources.ran} == {loop}
    assert resources.closed == [loop]
    assert isinstance(loop, asyncio.SelectorEventLoop)
    assert loop.is_closed()
    process.close()


def test_a_process_that_could_not_open_tries_again_for_the_next_job():
    resources = _Resources()
    process = chat.WorkerProcess(resources.open)
    resources.fail = True
    with pytest.raises(ConnectionError):
        process.run(uuid4())
    assert resources.ran == []

    resources.fail = False
    assert process.run(uuid4()) == "finished"
    process.close()


def test_resources_opened_before_a_fork_are_not_used_after_it(monkeypatch):
    resources = _Resources()
    process = chat.WorkerProcess(resources.open)
    process.run(uuid4())
    parent = os.getpid()

    monkeypatch.setattr(chat.os, "getpid", lambda: parent + 1)
    process.run(uuid4())

    assert len(resources.opened) == 2
    # The parent's connections are the parent's to close.
    assert resources.closed == []
    process.close()
    assert resources.closed == [resources.opened[1]]
    resources.opened[0].close()


def test_a_shutdown_signal_is_visible_to_the_jobs(monkeypatch):
    from celery import signals

    monkeypatch.setattr(chat, "_drain", bytearray(1))
    assert not chat.is_draining()

    signals.worker_shutting_down.send(sender="worker", sig="TERM", how="Warm", exitcode=0)

    assert chat.is_draining()


# --- the tasks -------------------------------------------------------------------------


def test_the_run_task_is_never_replayed_by_celery():
    task = celery_app.tasks["app.workers.chat.run_generation"]

    assert task.acks_late is True
    assert not getattr(task, "autoretry_for", ())
    assert task.ignore_result is True
    # The inherited limits would kill every job after five minutes.
    assert task.soft_time_limit > MAX_ACTIVE_SECONDS
    assert task.time_limit > task.soft_time_limit
    assert task.time_limit < celery_app.conf.broker_transport_options["visibility_timeout"]


def test_the_tasks_are_routed_and_the_scan_is_scheduled():
    routes = dict(celery_app.conf.task_routes)
    assert routes["app.workers.chat.run_generation"] == {"queue": "chat"}
    assert routes["app.workers.chat.reconcile_generations"] == {"queue": "summary"}
    assert "app.workers.chat" in celery_app.conf.imports
    entry = celery_app.conf.beat_schedule["reconcile-background-generations"]
    assert entry["task"] == "app.workers.chat.reconcile_generations"
    assert entry["schedule"] == 15
    assert entry["options"]["queue"] == "summary"


def test_only_an_id_is_published(monkeypatch):
    sent = []
    monkeypatch.setattr(
        chat.run_generation, "apply_async", lambda *args, **kwargs: sent.append((args, kwargs))
    )
    generation_id = uuid4()

    chat.publish_generation(generation_id)

    assert sent == [((), {"args": [str(generation_id)], "retry": False})]


def test_a_message_that_is_not_an_id_is_dropped(monkeypatch):
    monkeypatch.setattr(chat, "_process", None)

    assert chat.run_generation.run("not-an-id") == "invalid"


@pytest.mark.parametrize("bridge_enabled", [True, False])
def test_a_worker_does_not_take_the_in_memory_device_store_for_the_devices(
    monkeypatch, bridge_enabled
):
    """Every device would look disconnected, and every turn that needs one would pause."""
    monkeypatch.setattr(settings, "enable_client_runtime_bridge", bridge_enabled)
    monkeypatch.setattr(client_runtime_store, "_store", InMemoryClientRuntimeStore())

    if not bridge_enabled:
        _require_shared_device_bridge()
        return
    with pytest.raises(RuntimeError, match="Redis"):
        _require_shared_device_bridge()
    # The next start of this process asks Redis again.
    assert client_runtime_store._store is None
