"""Who runs a background job, and until when.

A lease is a random token and an expiry, both written by PostgreSQL. Holding the
token is the only right to continue a job: every write that matters -- a
checkpoint, a tool reservation, the published answer -- re-reads it inside its
own transaction, so a worker that lost its lease without noticing changes
nothing.

Celery may deliver an id twice, late, or never. Delivery only suggests looking;
:meth:`BackgroundLeases.aclaim` decides.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.models.generation import (
    ACTIVE_STATUSES,
    REVIEW_BLOCK_REASON,
    Generation,
    GenerationStatus,
    GenerationWork,
)
from app.models.tool_execution_receipt import UNDECIDED_RECEIPTS, ToolExecutionReceipt
from app.schemas.generation import BackgroundJob, BackgroundLease

__all__ = [
    "DEADLINE_REASON",
    "LEASE_SECONDS",
    "RECOVERY_REASON",
    "BackgroundLeases",
    "LeaseLost",
    "require_lease",
]

LEASE_SECONDS = 45
#: How long a scan leaves a job it has just published to be picked up.
DISPATCH_GRACE_SECONDS = 45
MAX_RECOVERIES = 3
MAX_ACTIVE_SECONDS = 30 * 60

DEADLINE_REASON = "deadline_exceeded"
RECOVERY_REASON = "recovery_exhausted"

#: Statuses in which an owner may still change something. ``stop_requested`` is
#: missing on purpose: from there the only thing left to do is settle.
_WORKING = (GenerationStatus.RUNNING, GenerationStatus.FINALIZING_AFTER_LIMIT)


class LeaseLost(Exception):
    """This worker may no longer act for the job. Nothing was written."""


@dataclass
class _Held:
    """Both rows of one job, locked, and the database's clock after locking."""

    generation: Generation
    work: GenerationWork
    now: datetime

    def owned_by(self, lease: BackgroundLease) -> bool:
        return (
            self.work.lease_token == lease.token
            and self.work.lease_expires_at > self.now
            and self.generation.execution_epoch == lease.epoch
        )

    @property
    def past_deadline(self) -> bool:
        return self.work.deadline_at is not None and self.work.deadline_at <= self.now


def _lock(session: Session, generation_id: uuid.UUID) -> _Held | None:
    """Lock generation, then work. ``None`` for a foreground or unknown id."""
    generation = session.scalars(
        select(Generation)
        .where(Generation.id == generation_id, Generation.submission_key.is_not(None))
        .with_for_update(key_share=True)
    ).one_or_none()
    if generation is None:
        return None
    work = session.scalars(
        select(GenerationWork)
        .where(GenerationWork.generation_id == generation_id)
        .with_for_update()
    ).one()
    # Asked for after the locks: a clock read while waiting for them would call
    # an expired lease live.
    now = session.execute(select(func.clock_timestamp())).scalar_one()
    return _Held(generation, work, now)


def require_lease(session: Session, lease: BackgroundLease) -> _Held:
    """Lock the job and prove ``lease`` may still act for it, or raise.

    For use inside the transaction that does the acting: the locks are what keep
    a takeover or a Stop out until that transaction ends.
    """
    held = _lock(session, lease.generation_id)
    if held is None or not held.owned_by(lease) or held.generation.status not in _WORKING:
        raise LeaseLost(str(lease.generation_id))
    return held


def _has_undecided_write(session: Session, generation: Generation) -> bool:
    receipt = ToolExecutionReceipt
    return (
        session.execute(
            select(receipt.id)
            .where(
                receipt.user_id == generation.user_id,
                receipt.conversation_id == generation.conversation_id,
                receipt.thread_id == generation.checkpoint_thread_id,
                receipt.status.in_(UNDECIDED_RECEIPTS),
            )
            .limit(1)
        ).first()
        is not None
    )


def _settle(session: Session, held: _Held, reason: str) -> GenerationStatus:
    """End a job that will produce no more output. The caller commits.

    A Stop that is already on record wins over any other reason to end. A write
    nobody has decided is reported either way, and keeps the job from claiming
    that nothing happened.
    """
    generation = held.generation
    undecided = _has_undecided_write(session, generation)
    if generation.status is GenerationStatus.STOP_REQUESTED:
        generation.status, reason = GenerationStatus.STOPPED, "stopped"
    elif undecided:
        generation.status = GenerationStatus.COMPLETED_PARTIAL
    else:
        generation.status = GenerationStatus.FAILED
    generation.terminal_reason = reason
    generation.terminal_at = held.now
    generation.continuation_available = False
    generation.continuation_id = None
    generation.continuation_block_reason = REVIEW_BLOCK_REASON if undecided else None
    generation.version += 1
    release(held.work)
    return generation.status


def release(work: GenerationWork, *, due: datetime | None = None) -> None:
    """Drop the lease; ``due`` schedules another run, ``None`` parks the job."""
    work.lease_token = None
    work.lease_expires_at = None
    work.next_dispatch_at = due


def _extend(held: _Held) -> None:
    held.work.lease_expires_at = held.now + timedelta(seconds=LEASE_SECONDS)
    # The scan finds a dead owner's job the moment its lease runs out.
    held.work.next_dispatch_at = held.work.lease_expires_at


class BackgroundLeases:
    """Lease transitions, for a repository that provides ``_run`` and ``_arun``."""

    _run: Any
    _arun: Any

    async def aclaim(self, generation_id: uuid.UUID) -> BackgroundLease | None:
        """Take the job, or ``None`` when there is nothing here to run.

        A job that must not run again -- stopped, out of time, out of
        recoveries -- is settled here, because no worker is left to do it.
        """

        def work(session: Session) -> BackgroundLease | None:
            held = _lock(session, generation_id)
            if held is None or not _is_claimable(held):
                return None
            ending = _reason_to_end(held)
            if ending is not None:
                _settle(session, held, ending)
                session.commit()
                return None
            generation, job = held.generation, held.work
            if job.lease_token is not None:
                job.recovery_count += 1
            if job.deadline_at is None:
                job.deadline_at = held.now + timedelta(seconds=MAX_ACTIVE_SECONDS)
            if generation.status not in _WORKING:
                generation.status = GenerationStatus.RUNNING
                generation.version += 1
            job.lease_token = uuid.uuid4()
            _extend(held)
            lease = BackgroundLease(
                generation_id=generation.id,
                token=job.lease_token,
                epoch=generation.execution_epoch,
            )
            session.commit()
            return lease

        return await self._arun(work)

    async def aload(self, lease: BackgroundLease) -> BackgroundJob:
        """What this owner has to run. Raises :class:`LeaseLost`."""

        def work(session: Session) -> BackgroundJob:
            held = require_lease(session, lease)
            return BackgroundJob.from_rows(lease, held.generation, held.work)

        return await self._arun(work)

    async def arenew(self, lease: BackgroundLease) -> bool:
        """Extend the lease. ``False`` means stop working, whatever the reason.

        Nothing a client can see changes: ``version`` fences client commands, and
        a heartbeat that moved it would make every one of them stale.
        """

        def work(session: Session) -> bool:
            try:
                held = require_lease(session, lease)
            except LeaseLost:
                return False
            if held.past_deadline:
                return False
            _extend(held)
            session.commit()
            return True

        return await self._arun(work)

    async def aconclude(
        self, lease: BackgroundLease, *, failure: str | None = None
    ) -> GenerationStatus | None:
        """End the job if it has a reason to end: a Stop, its deadline, ``failure``.

        ``None`` means nothing was written: the lease is gone, or the job is
        still entitled to run.
        """

        def work(session: Session) -> GenerationStatus | None:
            held = _lock(session, lease.generation_id)
            if held is None or not held.owned_by(lease):
                return None
            ending = _reason_to_end(held) or failure
            if ending is None or held.generation.status not in ACTIVE_STATUSES:
                return None
            status = _settle(session, held, ending)
            session.commit()
            return status

        return await self._arun(work)

    async def arelinquish(self, lease: BackgroundLease) -> bool:
        """Hand the job back, due now, without spending one of its recoveries."""

        def work(session: Session) -> bool:
            held = _lock(session, lease.generation_id)
            if held is None or not held.owned_by(lease):
                return False
            release(held.work, due=held.now)
            session.commit()
            return True

        return await self._arun(work)

    def defer_due(self, limit: int) -> list[uuid.UUID]:
        """Reserve due jobs for one scan and name them.

        Locks work rows only, and skips those another scan holds. It must never
        go on to lock a generation: that is the wrong order.
        """

        def work(session: Session) -> list[uuid.UUID]:
            now = func.clock_timestamp()
            due = session.scalars(
                select(GenerationWork.generation_id)
                .where(GenerationWork.next_dispatch_at <= now)
                .order_by(GenerationWork.next_dispatch_at)
                .limit(limit)
                .with_for_update(skip_locked=True)
            ).all()
            if due:
                session.execute(
                    update(GenerationWork)
                    .where(GenerationWork.generation_id.in_(due))
                    .values(next_dispatch_at=now + timedelta(seconds=DISPATCH_GRACE_SECONDS))
                    .execution_options(synchronize_session=False)
                )
            session.commit()
            return list(due)

        return self._run(work)


def _is_claimable(held: _Held) -> bool:
    work = held.work
    if held.generation.status not in ACTIVE_STATUSES or work.next_dispatch_at is None:
        return False
    return work.lease_expires_at is None or work.lease_expires_at <= held.now


def _reason_to_end(held: _Held) -> str | None:
    if held.generation.status is GenerationStatus.STOP_REQUESTED:
        return "stopped"
    if held.past_deadline:
        return DEADLINE_REASON
    lost = held.work.lease_expires_at is not None and held.work.lease_expires_at <= held.now
    if lost and held.work.recovery_count >= MAX_RECOVERIES:
        return RECOVERY_REASON
    return None
