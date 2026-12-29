"""Who may run a background job, decided by PostgreSQL.

Celery delivers ids at least once, late, twice, or never. These tests hold the
database to the one rule that makes that harmless: a job has at most one owner,
and an owner that lost its lease can change nothing.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.producer_identity import current_producer_token
from app.models.generation import Generation, GenerationStatus, GenerationWork
from app.models.tool_execution_receipt import ReceiptStatus, ToolExecutionReceipt
from app.repositories.background_generation import BackgroundGenerationRepository
from app.repositories.tool_execution_receipt import ToolExecutionReceiptRepository
from app.schemas.generation import BackgroundLease, CreateGeneration
from app.services.generation_reaper import (
    reclaim_orphaned_generations,
    terminalize_own_generations,
)
from app.services.tool_execution_receipt_service import (
    MutationExecutionScope,
    MutationNotAdmitted,
    MutationOutcomeUnknown,
    NormalizedToolResult,
    ToolExecutionReceiptService,
    execution_key,
)
from app.workers.chat import dispatch_due
from tests.durable_chat_support import DurableChat, durable_chat, open_engines

pytestmark = pytest.mark.selector_event_loop


@pytest.fixture(scope="module")
def engines():
    with open_engines() as opened:
        yield opened


@pytest.fixture()
def chat(engines, tmp_path):
    with durable_chat(engines, tmp_path) as opened:
        yield opened


async def _accepted(chat: DurableChat, **submission):
    request = chat.submission(**submission)
    snapshot = await chat.service().submit(user_id=chat.owner_id, request=request)
    chat.published.clear()
    return snapshot.generation_id


def _worker(chat: DurableChat) -> BackgroundGenerationRepository:
    """A second worker process: nothing shared but the database."""
    return BackgroundGenerationRepository(
        session_factory=chat.engines.sync, async_session_factory=chat.engines.async_sessions
    )


def _expire(chat: DurableChat, generation_id) -> None:
    past = chat.database_now() - timedelta(seconds=1)
    chat.set(GenerationWork, generation_id, lease_expires_at=past, next_dispatch_at=past)


# --- claiming --------------------------------------------------------------------


async def test_racing_claims_have_one_winner(chat):
    generation_id = await _accepted(chat)

    leases = await asyncio.gather(*(_worker(chat).aclaim(generation_id) for _ in range(6)))

    (winner,) = [lease for lease in leases if lease is not None]
    work = chat.work(generation_id)
    generation = chat.generation(generation_id)
    assert winner.generation_id == generation_id
    assert work.lease_token == winner.token
    assert (generation.status, generation.version) == (GenerationStatus.RUNNING, 2)
    assert winner.epoch == generation.execution_epoch == 0
    assert work.recovery_count == 0
    remaining = work.lease_expires_at - chat.database_now()
    assert timedelta(seconds=40) < remaining <= timedelta(seconds=45)
    assert work.next_dispatch_at == work.lease_expires_at
    cap = work.deadline_at - chat.database_now()
    assert timedelta(minutes=29) < cap <= timedelta(minutes=30)


async def test_a_claim_does_not_wait_for_the_scans_deferral(chat):
    generation_id = await _accepted(chat)
    assert dispatch_due(chat.repository, chat.published.append) >= 1

    assert chat.work(generation_id).next_dispatch_at > chat.database_now()
    assert await chat.repository.aclaim(generation_id) is not None


@pytest.mark.parametrize(
    "state",
    [
        {"next_dispatch_at": None},
        {"status": GenerationStatus.COMPLETED},
        {"status": GenerationStatus.CONTINUABLE},
    ],
    ids=["parked", "finished", "paused"],
)
async def test_only_scheduled_active_work_can_be_claimed(chat, state):
    generation_id = await _accepted(chat)
    model = GenerationWork if "next_dispatch_at" in state else Generation
    chat.set(model, generation_id, **state)

    assert await chat.repository.aclaim(generation_id) is None
    assert chat.work(generation_id).lease_token is None


async def test_neither_a_foreground_turn_nor_an_unknown_id_can_be_claimed(chat):
    foreground = await chat.generations.acreate(
        CreateGeneration(
            conversation_id=chat.conversation_id,
            user_id=chat.owner_id,
            logical_turn_id=str(uuid4()),
            checkpoint_thread_id="thread",
        )
    )

    assert await chat.repository.aclaim(foreground.generation_id) is None
    assert await chat.repository.aclaim(uuid4()) is None
    assert chat.generation(foreground.generation_id).status is GenerationStatus.STARTING


async def test_a_continued_job_starts_running_in_the_epoch_it_was_given(chat):
    generation_id = await _accepted(chat)
    chat.set(
        Generation,
        generation_id,
        status=GenerationStatus.CONTINUING,
        execution_epoch=3,
        version=9,
    )

    lease = await chat.repository.aclaim(generation_id)

    generation = chat.generation(generation_id)
    assert lease.epoch == generation.execution_epoch == 3
    assert (generation.status, generation.version) == (GenerationStatus.RUNNING, 10)


# --- renewing ----------------------------------------------------------------------


async def test_heartbeats_extend_the_lease_and_stay_invisible(chat):
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    soon = chat.database_now() + timedelta(seconds=5)
    chat.set(GenerationWork, generation_id, lease_expires_at=soon, next_dispatch_at=soon)
    before = chat.generation(generation_id)

    assert await chat.repository.arenew(lease) is True

    work, after = chat.work(generation_id), chat.generation(generation_id)
    assert work.lease_expires_at > soon + timedelta(seconds=30)
    assert work.next_dispatch_at == work.lease_expires_at
    assert (after.version, after.updated_at) == (before.version, before.updated_at)


async def test_an_expired_lease_cannot_be_renewed_even_before_a_takeover(chat):
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    _expire(chat, generation_id)

    assert await chat.repository.arenew(lease) is False


async def test_a_renewal_reports_a_durable_stop(chat):
    """The only way a worker hears of a Stop whose Redis signal was lost."""
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    chat.set(Generation, generation_id, status=GenerationStatus.STOP_REQUESTED, version=3)

    assert await chat.repository.arenew(lease) is False
    assert await chat.repository.aconclude(lease) is GenerationStatus.STOPPED
    work = chat.work(generation_id)
    assert (work.lease_token, work.next_dispatch_at) == (None, None)


async def test_a_renewal_past_the_deadline_is_refused(chat):
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    chat.set(GenerationWork, generation_id, deadline_at=chat.database_now())

    assert await chat.repository.arenew(lease) is False
    assert await chat.repository.aconclude(lease) is GenerationStatus.FAILED
    assert chat.generation(generation_id).terminal_reason == "deadline_exceeded"


async def test_a_write_sent_in_time_is_recorded_after_the_deadline(chat):
    """The limit keeps a new write out. It must not lose what a finished one answered."""
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)

    async def slowly():
        chat.set(GenerationWork, generation_id, deadline_at=chat.database_now())
        return NormalizedToolResult(content="done")

    await _receipts(chat).execute_mutation(_scope(chat, generation_id, lease), slowly)

    (row,) = chat.rows(ToolExecutionReceipt, ToolExecutionReceipt.user_id == chat.owner_id)
    assert row.status is ReceiptStatus.COMPLETED
    assert await chat.repository.aconclude(lease) is GenerationStatus.FAILED
    assert chat.generation(generation_id).terminal_reason == "deadline_exceeded"


async def test_a_stop_still_wins_once_the_time_is_up(chat):
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    chat.set(GenerationWork, generation_id, deadline_at=chat.database_now())
    chat.set(Generation, generation_id, status=GenerationStatus.STOP_REQUESTED)

    assert await chat.repository.arenew(lease) is False
    assert await chat.repository.aconclude(lease) is GenerationStatus.STOPPED


# --- takeover -------------------------------------------------------------------------


async def test_the_previous_owner_can_do_nothing_after_a_takeover(chat):
    generation_id = await _accepted(chat)
    old = await chat.repository.aclaim(generation_id)
    assert await _worker(chat).aclaim(generation_id) is None
    _expire(chat, generation_id)
    version = chat.generation(generation_id).version

    new = await _worker(chat).aclaim(generation_id)

    assert new.token != old.token
    assert new.epoch == old.epoch
    assert chat.generation(generation_id).version == version
    assert chat.work(generation_id).recovery_count == 1
    assert await chat.repository.arenew(old) is False
    assert await chat.repository.aconclude(old, failure="crashed") is None
    assert await chat.repository.arelinquish(old) is False
    with pytest.raises(MutationNotAdmitted):
        await _receipts(chat).execute_mutation(_scope(chat, generation_id, old), _write([]))
    # The replacement is untouched by all of it.
    assert chat.work(generation_id).lease_token == new.token
    assert await _worker(chat).arenew(new) is True


async def test_three_recoveries_are_the_limit(chat):
    generation_id = await _accepted(chat)
    for expected in range(4):
        assert await chat.repository.aclaim(generation_id) is not None
        assert chat.work(generation_id).recovery_count == expected
        _expire(chat, generation_id)

    assert await chat.repository.aclaim(generation_id) is None

    generation = chat.generation(generation_id)
    assert (generation.status, generation.terminal_reason) == (
        GenerationStatus.FAILED,
        "recovery_exhausted",
    )
    assert chat.work(generation_id).next_dispatch_at is None


async def test_a_worker_that_hands_a_job_back_spends_no_recovery(chat):
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)

    assert await chat.repository.arelinquish(lease) is True

    work = chat.work(generation_id)
    assert work.lease_token is None
    assert work.next_dispatch_at <= chat.database_now()
    assert await _worker(chat).aclaim(generation_id) is not None
    assert chat.work(generation_id).recovery_count == 0


def _minutes_left(chat: DurableChat, generation_id) -> float:
    left = chat.work(generation_id).deadline_at - chat.database_now()
    return left.total_seconds() / 60


async def test_the_time_limit_does_not_run_while_nobody_has_the_job(chat):
    """The workers were gone for ten minutes. The job had five left when they went."""
    generation_id = await _accepted(chat)
    await chat.repository.aclaim(generation_id)
    now = chat.database_now()
    lost_at = now - timedelta(minutes=10)
    chat.set(
        GenerationWork,
        generation_id,
        lease_expires_at=lost_at,
        next_dispatch_at=lost_at,
        deadline_at=lost_at + timedelta(minutes=5),
    )

    assert await _worker(chat).aclaim(generation_id) is not None

    assert _minutes_left(chat, generation_id) == pytest.approx(5, abs=0.1)


async def test_a_job_handed_back_keeps_the_time_it_had_left(chat):
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    assert _minutes_left(chat, generation_id) == pytest.approx(30, abs=0.1)
    in_ten = chat.database_now() + timedelta(minutes=10)
    chat.set(GenerationWork, generation_id, deadline_at=in_ten)

    await chat.repository.arelinquish(lease)

    # No clock is left to run out while it waits for a worker.
    assert chat.work(generation_id).deadline_at is None
    second = await _worker(chat).aclaim(generation_id)
    assert _minutes_left(chat, generation_id) == pytest.approx(10, abs=0.1)

    chat.set(GenerationWork, generation_id, deadline_at=chat.database_now())
    await chat.repository.arelinquish(second)
    assert await _worker(chat).aclaim(generation_id) is None
    assert chat.generation(generation_id).terminal_reason == "deadline_exceeded"


async def test_a_dead_worker_leaves_a_requested_stop_to_the_next_claim(chat):
    generation_id = await _accepted(chat)
    await chat.repository.aclaim(generation_id)
    chat.set(Generation, generation_id, status=GenerationStatus.STOP_REQUESTED, version=3)
    _expire(chat, generation_id)

    assert await _worker(chat).aclaim(generation_id) is None

    generation = chat.generation(generation_id)
    assert (generation.status, generation.version) == (GenerationStatus.STOPPED, 4)
    assert generation.terminal_at is not None


# --- scanning --------------------------------------------------------------------------


async def test_a_job_never_published_is_found_by_the_scan(chat):
    generation_id = await _accepted(chat)

    dispatch_due(chat.repository, chat.published.append)

    assert generation_id in chat.published
    chat.published.clear()
    dispatch_due(chat.repository, chat.published.append)
    assert generation_id not in chat.published


async def test_overlapping_scans_publish_a_job_once(chat):
    generation_id = await _accepted(chat)

    await asyncio.gather(
        *(
            asyncio.to_thread(dispatch_due, _worker(chat), chat.published.append)
            for _ in range(5)
        )
    )

    assert chat.published.count(generation_id) == 1


async def test_a_scan_passes_over_a_job_another_scan_is_reserving(chat):
    generation_id = await _accepted(chat)
    with chat.engines.sync() as other_scan:
        other_scan.execute(
            select(GenerationWork.generation_id)
            .where(GenerationWork.generation_id == generation_id)
            .with_for_update()
        )
        async with asyncio.timeout(3):
            await asyncio.to_thread(dispatch_due, chat.repository, chat.published.append)
        other_scan.rollback()

    assert generation_id not in chat.published


async def test_a_live_job_is_left_alone_and_an_abandoned_one_is_found(chat):
    generation_id = await _accepted(chat)
    await chat.repository.aclaim(generation_id)

    dispatch_due(chat.repository, chat.published.append)
    assert generation_id not in chat.published
    _expire(chat, generation_id)
    dispatch_due(chat.repository, chat.published.append)

    assert generation_id in chat.published


async def test_a_broker_that_refuses_one_id_still_gets_the_rest(chat):
    generation_id = await _accepted(chat)
    calls = []

    def publisher(published_id):
        calls.append(published_id)
        raise ConnectionError("broker down")

    assert dispatch_due(chat.repository, publisher) == 0
    assert generation_id in calls
    chat.set(GenerationWork, generation_id, next_dispatch_at=chat.database_now())
    dispatch_due(chat.repository, chat.published.append)
    assert generation_id in chat.published


# --- the write boundary -------------------------------------------------------------------


def _receipts(chat: DurableChat) -> ToolExecutionReceiptService:
    return ToolExecutionReceiptService(
        repository=ToolExecutionReceiptRepository(
            session_factory=chat.engines.sync, async_session_factory=chat.engines.async_sessions
        ),
        admission_wait_seconds=1.0,
    )


def _scope(
    chat: DurableChat, generation_id, lease: BackgroundLease, call: str = "call-1"
) -> MutationExecutionScope:
    generation = chat.generation(generation_id)
    return MutationExecutionScope(
        thread_id=generation.checkpoint_thread_id,
        dispatch_id="dispatch",
        task_id="task",
        tool_call_id=call,
        tool_id="mail::send",
        user_id=chat.owner_id,
        conversation_id=chat.conversation_id,
        turn_id=generation.logical_turn_id,
        operation_digest="a" * 64,
        lease=lease,
    )


def _write(sent: list):
    async def invoke():
        sent.append("sent")
        return NormalizedToolResult(content="done")

    return invoke


async def test_a_reservation_records_which_claim_made_it(chat):
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    sent: list = []

    await _receipts(chat).execute_mutation(_scope(chat, generation_id, lease), _write(sent))

    (row,) = chat.rows(ToolExecutionReceipt, ToolExecutionReceipt.user_id == chat.owner_id)
    assert row.claim_token == lease.token
    assert sent == ["sent"]


@pytest.mark.parametrize("change", ["expired", "stop_requested", "deadline", "epoch"])
async def test_no_write_is_admitted_without_a_live_right_to_run(chat, change):
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    if change == "expired":
        _expire(chat, generation_id)
    elif change == "stop_requested":
        chat.set(Generation, generation_id, status=GenerationStatus.STOP_REQUESTED)
    elif change == "deadline":
        chat.set(GenerationWork, generation_id, deadline_at=chat.database_now())
    else:
        chat.set(Generation, generation_id, execution_epoch=1)
    sent: list = []

    with pytest.raises(MutationNotAdmitted):
        await _receipts(chat).execute_mutation(_scope(chat, generation_id, lease), _write(sent))

    assert sent == []
    assert chat.rows(ToolExecutionReceipt, ToolExecutionReceipt.user_id == chat.owner_id) == []


async def test_a_write_lost_with_its_worker_is_unknown_to_the_next_one(chat):
    """The receipt outlives its claim; the successor must neither resend nor ignore it."""
    generation_id = await _accepted(chat)
    old = await chat.repository.aclaim(generation_id)
    repository = ToolExecutionReceiptRepository(
        session_factory=chat.engines.sync, async_session_factory=chat.engines.async_sessions
    )
    lost = _scope(chat, generation_id, old)
    assert (await repository.areserve(scope=lost, key=execution_key(lost))).fresh
    _expire(chat, generation_id)
    new = await _worker(chat).aclaim(generation_id)
    sent: list = []

    for call in ("call-1", "call-2"):
        with pytest.raises(MutationOutcomeUnknown):
            await _receipts(chat).execute_mutation(
                _scope(chat, generation_id, new, call), _write(sent)
            )

    assert sent == []
    (row,) = chat.rows(ToolExecutionReceipt, ToolExecutionReceipt.user_id == chat.owner_id)
    assert (ReceiptStatus(row.status), row.claim_token) == (
        ReceiptStatus.OUTCOME_UNKNOWN,
        old.token,
    )


# --- the host reaper ------------------------------------------------------------------------


async def test_the_process_reaper_never_touches_a_background_job(chat, caplog):
    """Its evidence is a pid on this host; a background owner is a lease."""
    generation_id = await _accepted(chat)
    await chat.repository.aclaim(generation_id)

    assert None not in await chat.generations.aget_active_producer_tokens()
    chat.set(Generation, generation_id, producer_token=current_producer_token())
    await reclaim_orphaned_generations(chat.generations)
    await terminalize_own_generations(chat.generations)

    assert chat.generation(generation_id).status is GenerationStatus.RUNNING


# --- what an operator sees ----------------------------------------------------------


async def test_the_load_names_the_oldest_wait_and_the_oldest_lost_lease(chat):
    before = chat.repository.measure()
    generation_id = await _accepted(chat)
    accepted_at = chat.database_now() - timedelta(minutes=10)
    chat.set(Generation, generation_id, updated_at=accepted_at)

    waiting = chat.repository.measure()
    assert waiting.jobs["queued"] == before.jobs.get("queued", 0) + 1
    assert waiting.queue_age_seconds == pytest.approx(max(600, before.queue_age_seconds), abs=30)

    assert await chat.repository.aclaim(generation_id) is not None
    chat.set(Generation, generation_id, updated_at=accepted_at)
    working = chat.repository.measure()
    assert working.jobs["working"] == before.jobs.get("working", 0) + 1
    assert working.queue_age_seconds == pytest.approx(before.queue_age_seconds, abs=30)
    assert working.expired_leases == before.expired_leases

    past = chat.database_now() - timedelta(seconds=90)
    chat.set(GenerationWork, generation_id, lease_expires_at=past, next_dispatch_at=past)
    lost = chat.repository.measure()
    assert lost.expired_leases == before.expired_leases + 1
    oldest = max(90, before.expired_lease_age_seconds)
    assert lost.expired_lease_age_seconds == pytest.approx(oldest, abs=30)


async def test_the_load_leaves_out_what_is_over_except_open_reviews(chat):
    before = chat.repository.measure().jobs
    done = await _accepted(chat)
    chat.set(Generation, done, status=GenerationStatus.COMPLETED)
    chat.set(GenerationWork, done, next_dispatch_at=None)
    unsure = await _accepted(chat, idempotencyKey="another-send")
    assert unsure != done
    chat.set(
        Generation,
        unsure,
        status=GenerationStatus.COMPLETED_PARTIAL,
        continuation_block_reason="mutation_outcome_unknown",
    )
    chat.set(GenerationWork, unsure, next_dispatch_at=None)

    after = chat.repository.measure().jobs
    assert "finished" not in after

    assert after.pop("needs_review") == before.pop("needs_review", 0) + 1
    assert after == before


async def test_only_a_takeover_counts_as_a_recovery(chat, monkeypatch):
    recoveries = []
    monkeypatch.setattr(
        "app.repositories.background_lease.count_recovery", lambda: recoveries.append(1)
    )
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    await chat.repository.arelinquish(lease)
    await chat.repository.aclaim(generation_id)
    assert recoveries == []

    _expire(chat, generation_id)
    assert await chat.repository.aclaim(generation_id) is not None
    assert recoveries == [1]
