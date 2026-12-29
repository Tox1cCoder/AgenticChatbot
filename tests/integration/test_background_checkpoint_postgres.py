"""Checkpoints of a background turn are written only by whoever owns the turn.

A LangGraph save happens on the saver's own connection, outside every transaction
the application controls. For a fenced worker the lease check and the save have to
be one transaction, which only works if the pinned saver really does write through
a connection, and a transaction, that somebody else opened. The first tests prove
that about the library; the rest prove the guard built on it.
"""

from __future__ import annotations

import asyncio
import os
import threading
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError

from app.ai.checkpoint import CheckpointManager, _build_checkpoint_serializer
from app.ai.hitl_config import pending_interrupt_payload
from app.ai.lease_guarded_saver import LeaseGuardedSaver
from app.core.background_context import acting_under, after_settlement
from app.models.conversation import Conversation
from app.models.generation import Generation, GenerationStatus, GenerationWork
from app.repositories.background_lease import LeaseLost
from tests.durable_chat_support import DurableChat, durable_chat, open_engines
from tests.integration.test_planning_worker_resume_postgres import (
    RecordingWorkerRuntime,
    _build_graph,
    _config,
    _turn,
)

pytestmark = pytest.mark.selector_event_loop

_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


class Crash(Exception):
    """The process dies here."""


@pytest.fixture(scope="module")
def engines():
    with open_engines() as opened:
        yield opened


@pytest.fixture()
def chat(engines, tmp_path):
    with durable_chat(engines, tmp_path) as opened:
        yield opened


@pytest.fixture()
async def pool():
    async with AsyncConnectionPool(
        os.environ["TEST_DATABASE_URL"], min_size=1, max_size=8, open=False
    ) as opened:
        async with opened.connection() as connection:
            await connection.set_autocommit(True)
            await AsyncPostgresSaver(connection).setup()
            await connection.set_autocommit(False)
        yield opened


def _stored(chat: DurableChat, thread_id: str) -> dict[str, int]:
    with chat.engines.sync() as session:
        return {
            table: session.execute(
                text(f"SELECT count(*) FROM {table} WHERE thread_id = :thread"),  # noqa: S608
                {"thread": thread_id},
            ).scalar_one()
            for table in _TABLES
        }


NOTHING = dict.fromkeys(_TABLES, 0)


async def _save(saver, thread_id: str) -> None:
    """One checkpoint with a blob, then one task's pending write, as a wave does."""
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"messages": ["a value too rich to inline"]}
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    saved = await saver.aput(
        config, checkpoint, {"source": "loop", "step": 1}, {"messages": "00000001.1"}
    )
    await saver.aput_writes(saved, [("messages", ["pending"])], "task-1")


async def _claimed(chat: DurableChat):
    snapshot = await chat.service().submit(user_id=chat.owner_id, request=chat.submission())
    lease = await chat.repository.aclaim(snapshot.generation_id)
    return lease, chat.generation(lease.generation_id).checkpoint_thread_id


async def test_a_connection_that_died_while_idle_does_not_cost_a_turn(chat):
    manager = CheckpointManager(
        os.environ["TEST_DATABASE_URL"] + "?application_name=idle-saver",
        SimpleNamespace(
            checkpoint_schema="public", checkpoint_pool_min_size=1, checkpoint_pool_max_size=1
        ),
    )
    await manager.setup()
    try:
        with chat.engines.sync.begin() as session:
            ended = session.execute(
                text(
                    "SELECT count(pg_terminate_backend(pid)) FROM pg_stat_activity "
                    "WHERE application_name = 'idle-saver'"
                )
            ).scalar_one()
        assert ended == 1
        thread_id = f"after-an-outage-{uuid4()}"

        await _save(manager.get_checkpointer(), thread_id)

        assert _stored(chat, thread_id)["checkpoints"] == 1
    finally:
        await manager.cleanup()


# --- the pinned saver, inside a transaction it did not open ----------------------


async def test_the_pinned_saver_commits_with_the_callers_transaction(chat, pool):
    thread_id = f"caller-owned-{uuid4()}"

    async with pool.connection() as connection, connection.transaction():
        await _save(
            AsyncPostgresSaver(connection, serde=_build_checkpoint_serializer()), thread_id
        )
        assert _stored(chat, thread_id) == NOTHING, "the saver committed on its own"

    assert _stored(chat, thread_id) == dict.fromkeys(_TABLES, 1)


async def test_an_error_after_the_delegated_saves_leaves_nothing_behind(chat, pool):
    thread_id = f"rolled-back-{uuid4()}"

    with pytest.raises(Crash):
        async with pool.connection() as connection, connection.transaction():
            await _save(
                AsyncPostgresSaver(connection, serde=_build_checkpoint_serializer()), thread_id
            )
            raise Crash

    assert _stored(chat, thread_id) == NOTHING


# --- the guard --------------------------------------------------------------------


async def test_the_owner_of_a_job_saves_its_checkpoints(chat, pool):
    lease, thread_id = await _claimed(chat)
    saver = LeaseGuardedSaver(pool, serde=_build_checkpoint_serializer())

    with acting_under(lease):
        await _save(saver, thread_id)

    assert _stored(chat, thread_id) == dict.fromkeys(_TABLES, 1)


def _taken_over(chat, lease):
    chat.set(GenerationWork, lease.generation_id, lease_token=uuid4())


def _expired(chat, lease):
    chat.set(
        GenerationWork,
        lease.generation_id,
        lease_expires_at=chat.database_now() - timedelta(seconds=1),
    )


def _stopped(chat, lease):
    chat.set(Generation, lease.generation_id, status=GenerationStatus.STOP_REQUESTED)


def _out_of_time(chat, lease):
    chat.set(GenerationWork, lease.generation_id, deadline_at=chat.database_now())


def _next_epoch(chat, lease):
    chat.set(Generation, lease.generation_id, execution_epoch=lease.epoch + 1)


@pytest.mark.parametrize("write", ["checkpoint", "pending_writes"])
@pytest.mark.parametrize("lose", [_taken_over, _expired, _stopped, _out_of_time, _next_epoch])
async def test_a_worker_that_lost_the_job_saves_nothing(chat, pool, lose, write):
    lease, thread_id = await _claimed(chat)
    saver = LeaseGuardedSaver(pool, serde=_build_checkpoint_serializer())
    lose(chat, lease)

    with acting_under(lease), pytest.raises(LeaseLost):
        if write == "checkpoint":
            await _save(saver, thread_id)
        else:
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": "",
                    "checkpoint_id": "checkpoint-1",
                }
            }
            await saver.aput_writes(config, [("messages", ["late"])], "task-1")

    assert _stored(chat, thread_id) == NOTHING


async def test_a_lease_opens_only_its_own_thread(chat, pool):
    lease, thread_id = await _claimed(chat)
    saver = LeaseGuardedSaver(pool, serde=_build_checkpoint_serializer())
    other = f"{thread_id}-other"

    with acting_under(lease), pytest.raises(LeaseLost):
        await _save(saver, other)

    assert _stored(chat, other) == NOTHING


async def test_a_save_outside_any_job_is_refused(chat, pool):
    _, thread_id = await _claimed(chat)
    saver = LeaseGuardedSaver(pool, serde=_build_checkpoint_serializer())

    with pytest.raises(LeaseLost):
        await _save(saver, thread_id)

    assert _stored(chat, thread_id) == NOTHING


async def test_the_guarded_saver_does_not_delete_threads(chat, pool):
    lease, thread_id = await _claimed(chat)
    saver = LeaseGuardedSaver(pool, serde=_build_checkpoint_serializer())

    with acting_under(lease):
        await _save(saver, thread_id)
        with pytest.raises(NotImplementedError):
            await saver.adelete_thread(thread_id)

    assert _stored(chat, thread_id) == dict.fromkeys(_TABLES, 1)


async def test_nobody_takes_the_job_while_a_save_is_being_written(chat, pool):
    """The check would be worth nothing if the lease could move right after it."""
    lease, thread_id = await _claimed(chat)
    writing, proceed = threading.Event(), threading.Event()

    class SlowSerializer(type(_build_checkpoint_serializer())):
        def dumps_typed(self, value):
            writing.set()
            assert proceed.wait(10)
            return super().dumps_typed(value)

    saver = LeaseGuardedSaver(pool, serde=SlowSerializer())

    def _lock_now(model, key):
        with chat.engines.sync() as session:
            session.execute(select(model).where(key).with_for_update(nowait=True, key_share=True))

    with acting_under(lease):
        save = asyncio.create_task(_save(saver, thread_id))
    try:
        assert await asyncio.to_thread(writing.wait, 10)
        for model, key in (
            (Generation, Generation.id == lease.generation_id),
            (GenerationWork, GenerationWork.generation_id == lease.generation_id),
        ):
            with pytest.raises(OperationalError):
                await asyncio.to_thread(_lock_now, model, key)
    finally:
        proceed.set()
    await save


@pytest.mark.parametrize("status", [GenerationStatus.COMPLETED, GenerationStatus.RUNNING])
async def test_a_settled_job_may_still_tidy_its_own_checkpoint(chat, pool, status):
    lease, thread_id = await _claimed(chat)
    saver = LeaseGuardedSaver(pool, serde=_build_checkpoint_serializer())
    chat.set(Generation, lease.generation_id, status=status)

    with after_settlement(lease.generation_id):
        if status is GenerationStatus.COMPLETED:
            await _save(saver, thread_id)
        else:
            with pytest.raises(LeaseLost):
                await _save(saver, thread_id)

    assert _stored(chat, thread_id)["checkpoints"] == (status is GenerationStatus.COMPLETED)


# --- nested Planning workers ------------------------------------------------------


async def test_a_planning_worker_saves_under_the_same_guard(chat, pool):
    """One worker finishes, the other pauses, and another process carries on."""
    lease, thread_id = await _claimed(chat)
    done: list[str] = []
    turn = _turn(str(chat.conversation_id), str(chat.owner_id))

    def graph(pause=()):
        saver = LeaseGuardedSaver(pool, serde=_build_checkpoint_serializer())
        return _build_graph(saver, RecordingWorkerRuntime(done, pause_task_ids=pause))

    first = graph(pause={"w2"})
    with acting_under(lease):
        await first.ainvoke(turn, config=_config(thread_id), durability="sync")
    pending = pending_interrupt_payload(await first.aget_state(_config(thread_id)))
    assert done == ["w1"]

    answer = Command(resume={pending.interrupt_ids[0]: {"decision": "accept"}})
    _taken_over(chat, lease)
    with acting_under(lease), pytest.raises(LeaseLost):
        await graph().ainvoke(answer, config=_config(thread_id), durability="sync")
    still = pending_interrupt_payload(await first.aget_state(_config(thread_id)))
    assert still == pending, "a stale worker answered the question for its successor"

    done[:] = ["w1"]
    chat.set(GenerationWork, lease.generation_id, lease_token=lease.token)
    with acting_under(lease):
        await graph().ainvoke(answer, config=_config(thread_id), durability="sync")
    assert done == ["w1", "w2"]


async def test_a_worker_finishing_after_a_takeover_records_no_result(chat, pool):
    lease, thread_id = await _claimed(chat)
    done: list[str] = []
    saver = LeaseGuardedSaver(pool, serde=_build_checkpoint_serializer())

    class LosesTheJob(RecordingWorkerRuntime):
        async def run(self, task, state, writer=None):
            # Off this loop, as another process would do it: a checkpoint being saved
            # on the loop can hold the row's lock.
            await asyncio.to_thread(_taken_over, chat, lease)
            return await super().run(task, state, writer)

    graph = _build_graph(saver, LosesTheJob(done))
    with acting_under(lease), pytest.raises(LeaseLost):
        await graph.ainvoke(
            _turn(str(chat.conversation_id), str(chat.owner_id)),
            config=_config(thread_id),
            durability="sync",
        )

    snapshot = await graph.aget_state(_config(thread_id))
    assert not snapshot.values.get("worker_results")
    assert all(task.result is None for task in snapshot.tasks)


# --- retention --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "deleted", "held"),
    [
        (GenerationStatus.STARTING, False, True),
        (GenerationStatus.RUNNING, False, True),
        (GenerationStatus.STOP_REQUESTED, False, True),
        (GenerationStatus.CONTINUABLE, False, True),
        (GenerationStatus.CONTINUABLE, True, False),
        (GenerationStatus.RUNNING, True, True),
        (GenerationStatus.COMPLETED, False, False),
        (GenerationStatus.STOPPED, False, False),
    ],
)
async def test_a_checkpoint_is_held_until_nothing_can_resume_it(chat, status, deleted, held):
    """A paused turn in a deleted conversation has nobody left to resume it."""
    lease, thread_id = await _claimed(chat)
    chat.set(Generation, lease.generation_id, status=status)
    if deleted:
        chat.set(Conversation, chat.conversation_id, deleted_at=chat.database_now())

    found = chat.repository.held_threads([thread_id, "someone-elses"])

    assert found == ({thread_id} if held else set())


async def test_a_guarded_manager_hands_out_only_the_guarded_saver(chat):
    settings = SimpleNamespace(checkpoint_schema="public")
    manager = CheckpointManager(os.environ["TEST_DATABASE_URL"], settings)
    with pytest.raises(RuntimeError, match="Set up"):
        manager.guard_writes()
    await manager.setup()
    try:
        manager.guard_writes()
        lease, thread_id = await _claimed(chat)

        with pytest.raises(LeaseLost):
            await _save(manager.get_checkpointer(), thread_id)
        with acting_under(lease):
            await _save(manager.get_checkpointer(), thread_id)
    finally:
        await manager.cleanup()

    assert _stored(chat, thread_id) == dict.fromkeys(_TABLES, 1)
