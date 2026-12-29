"""Who runs a background job, and until when.

A lease is a random token and an expiry, both written by PostgreSQL. Holding the
token is the only right to continue a job: every write that matters -- a
checkpoint, a tool reservation, a charge, the published answer -- re-reads it
inside its own transaction, so a worker that lost its lease or ran out of time
without noticing changes nothing.

Celery may deliver an id twice, late, or never. Delivery only suggests looking;
:meth:`BackgroundLeases.aclaim` decides.
"""

from __future__ import annotations

import uuid
from collections import Counter
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.models.generation import (
    ACTIVE_STATUSES,
    WORKING_STATUSES,
    Generation,
    GenerationStatus,
    GenerationWork,
)
from app.models.hitl_interrupt import HITLInterruptStatus
from app.observability.background import BackgroundLoad, count_recovery
from app.repositories.background_settlement import (
    FAILED_TEXT,
    STOPPED_TEXT,
    HeldJob,
    TurnReply,
    close_reply,
    end,
    lock_conversation_of,
    publish,
    release,
    undecided_writes,
    write_review_notice,
)
from app.repositories.conversation_compaction import ConversationCompactionRepository
from app.repositories.hitl_interrupt import HITLInterruptRepository
from app.schemas.generation import BackgroundJob, BackgroundLease, TurnUsage, background_phase

__all__ = [
    "DEADLINE_REASON",
    "LEASE_SECONDS",
    "RECOVERY_REASON",
    "BackgroundLeases",
    "LeaseLost",
    "LockedJob",
    "lock_job",
    "require_lease",
]

LEASE_SECONDS = 45
#: How long a scan leaves a job it has just published to be picked up.
DISPATCH_GRACE_SECONDS = 45
MAX_RECOVERIES = 3
MAX_ACTIVE_SECONDS = 30 * 60

DEADLINE_REASON = "deadline_exceeded"
RECOVERY_REASON = "recovery_exhausted"


class LeaseLost(Exception):
    """This worker may no longer act for the job. Nothing was written."""


class LockedJob(HeldJob):
    """A locked job, asked who owns it."""

    def owned_by(self, lease: BackgroundLease) -> bool:
        return (
            self.work.lease_token == lease.token
            and self.work.lease_expires_at > self.now
            and self.generation.execution_epoch == lease.epoch
        )

    @property
    def leased(self) -> bool:
        """Whether a worker may be running it at this moment."""
        expires_at = self.work.lease_expires_at
        return expires_at is not None and expires_at > self.now

    @property
    def past_deadline(self) -> bool:
        return self.work.deadline_at is not None and self.work.deadline_at <= self.now


def lock_job(session: Session, generation_id: uuid.UUID) -> LockedJob | None:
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
    return LockedJob(generation, work, now)


def require_lease(session: Session, lease: BackgroundLease) -> LockedJob:
    """Lock the job and prove ``lease`` may still act for it, or raise.

    For use inside the transaction that does the acting: the locks are what keep
    a takeover or a Stop out until that transaction ends. Ending the job needs
    less than this: :meth:`BackgroundLeases.aconclude` works past the deadline.
    """
    held = lock_job(session, lease.generation_id)
    if (
        held is None
        or not held.owned_by(lease)
        or held.generation.status not in WORKING_STATUSES
        or held.past_deadline
    ):
        raise LeaseLost(str(lease.generation_id))
    return held


def _extend(held: LockedJob) -> None:
    held.work.lease_expires_at = held.now + timedelta(seconds=LEASE_SECONDS)
    # The scan finds a dead owner's job the moment its lease runs out.
    held.work.next_dispatch_at = held.work.lease_expires_at


class BackgroundLeases:
    """Lease transitions, for a repository that provides ``_run`` and ``_arun``."""

    _run: Any
    _arun: Any
    _messages: ConversationCompactionRepository

    async def aclaim(self, generation_id: uuid.UUID) -> BackgroundLease | None:
        """Take the job, or ``None`` when there is nothing here to run.

        A job that must not run again -- stopped, out of time, out of
        recoveries -- is settled here, because no worker is left to do it.
        """

        def work(session: Session) -> BackgroundLease | None:
            lock_conversation_of(session, generation_id)
            held = lock_job(session, generation_id)
            if held is None or not _is_claimable(held):
                return None
            _restart_clock(held)
            ending = _reason_to_end(held)
            if ending is not None:
                self._settle(session, held, ending)
                session.commit()
                return None
            generation, job = held.generation, held.work
            takeover = job.lease_token is not None
            if takeover:
                job.recovery_count += 1
            if generation.status not in WORKING_STATUSES:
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
            if takeover:
                count_recovery()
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
            _extend(held)
            session.commit()
            return True

        return await self._arun(work)

    async def acharge(
        self, lease: BackgroundLease, model_calls: int, tool_calls: int, keep: int
    ) -> tuple[bool, TurnUsage]:
        """Take calls from the turn's budget before they are made.

        Committed on its own: a call that was made stays charged, whatever becomes
        of the worker. ``keep`` is how many model calls have to be left afterwards.
        """

        def work(session: Session) -> tuple[bool, TurnUsage]:
            held = require_lease(session, lease)
            usage = TurnUsage.model_validate(held.work.usage_counters)
            charged = usage.spend(model_calls, tool_calls, keep=keep)
            if charged is None:
                return False, usage
            held.work.usage_counters = charged.model_dump()
            session.commit()
            return True, charged

        return await self._arun(work)

    async def asettle(self, lease: BackgroundLease, reply: TurnReply) -> GenerationStatus:
        """Save what a run of the graph produced, and end or park the job with it.

        Raises :class:`LeaseLost` with nothing written when the job is no longer
        this worker's. That includes a Stop and the deadline: an answer they beat
        is not published.
        """

        def work(session: Session) -> GenerationStatus:
            lock_conversation_of(session, lease.generation_id)
            held = require_lease(session, lease)
            publish(session, self._messages, held, reply)
            session.commit()
            return held.generation.status

        return await self._arun(work)

    async def aconclude(
        self, lease: BackgroundLease, *, failure: str | None = None
    ) -> GenerationStatus | None:
        """End the job if it has a reason to end: a Stop, its deadline, ``failure``.

        ``None`` means nothing was written: the lease is gone, or the job is
        still entitled to run.
        """

        def work(session: Session) -> GenerationStatus | None:
            lock_conversation_of(session, lease.generation_id)
            held = lock_job(session, lease.generation_id)
            if held is None or not held.owned_by(lease):
                return None
            ending = _reason_to_end(held) or failure
            if ending is None or held.generation.status not in ACTIVE_STATUSES:
                return None
            status = self._settle(session, held, ending)
            session.commit()
            return status

        return await self._arun(work)

    def _settle(self, session: Session, held: LockedJob, reason: str) -> GenerationStatus:
        """End a job that will produce no more output. The caller commits.

        A Stop that is already on record wins over any other reason to end. A
        write nobody has decided is reported either way, and keeps the job from
        claiming that nothing happened.
        """
        generation = held.generation
        undecided = undecided_writes(session, generation)
        stopped = generation.status is GenerationStatus.STOP_REQUESTED
        if stopped:
            status, reason = GenerationStatus.STOPPED, "stopped"
        elif undecided:
            status = GenerationStatus.COMPLETED_PARTIAL
        else:
            status = GenerationStatus.FAILED
        if undecided:
            write_review_notice(session, self._messages, generation, undecided)
        elif stopped:
            close_reply(session, self._messages, generation, STOPPED_TEXT, stopped=True)
        else:
            close_reply(session, self._messages, generation, FAILED_TEXT)
        HITLInterruptRepository.close_in_session(
            session,
            generation.checkpoint_thread_id,
            HITLInterruptStatus.RESOLVING,
            HITLInterruptStatus.FAILED,
            resolution_source=reason,
        )
        end(held, status, reason, needs_review=bool(undecided))
        return status

    async def arelinquish(self, lease: BackgroundLease) -> bool:
        """Hand the job back, due now, without spending one of its recoveries."""

        def work(session: Session) -> bool:
            held = lock_job(session, lease.generation_id)
            if held is None or not held.owned_by(lease):
                return False
            _stop_clock(held)
            release(held.work, due=held.now)
            session.commit()
            return True

        return await self._arun(work)

    def measure(self) -> BackgroundLoad:
        """How much work there is and how long it has waited, for an operator."""

        def work(session: Session) -> BackgroundLoad:
            now = session.execute(select(func.clock_timestamp())).scalar_one()
            running = Generation.status.in_(ACTIVE_STATUSES)
            expired = running & (GenerationWork.lease_expires_at <= now)
            leased = func.coalesce(GenerationWork.lease_expires_at > now, False)
            waiting = running & GenerationWork.lease_token.is_(None)
            groups = session.execute(
                select(
                    Generation.status,
                    Generation.continuation_block_reason,
                    leased,
                    func.count(),
                    func.min(Generation.updated_at).filter(waiting),
                    func.count().filter(expired),
                    func.min(GenerationWork.lease_expires_at).filter(expired),
                )
                .join(GenerationWork, GenerationWork.generation_id == Generation.id)
                .group_by(Generation.status, Generation.continuation_block_reason, leased)
            ).all()
            jobs: Counter[str] = Counter()
            for status, reason, held, count, *_ in groups:
                jobs[background_phase(status, reason, leased=held)] += count
            del jobs["finished"]
            return BackgroundLoad(
                queue_age_seconds=max((_age(now, row[4]) for row in groups), default=0.0),
                expired_leases=sum(row[5] for row in groups),
                expired_lease_age_seconds=max((_age(now, row[6]) for row in groups), default=0.0),
                jobs=dict(jobs),
            )

        return self._run(work)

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


def _age(now: datetime, since: datetime | None) -> float:
    return max(0.0, (now - since).total_seconds()) if since is not None else 0.0


def _restart_clock(held: LockedJob) -> None:
    """Move the deadline by the time nobody had the job: only a worker uses it up."""
    work = held.work
    if work.deadline_at is None:
        used = TurnUsage.model_validate(work.usage_counters).active_seconds
        work.deadline_at = held.now + timedelta(seconds=MAX_ACTIVE_SECONDS - used)
    elif work.lease_expires_at is not None:
        work.deadline_at += held.now - work.lease_expires_at


def _stop_clock(held: LockedJob) -> None:
    left = (held.work.deadline_at - held.now).total_seconds()
    held.work.usage_counters = {
        **held.work.usage_counters,
        "active_seconds": max(0.0, MAX_ACTIVE_SECONDS - left),
    }
    held.work.deadline_at = None


def _is_claimable(held: LockedJob) -> bool:
    if held.generation.status not in ACTIVE_STATUSES or held.work.next_dispatch_at is None:
        return False
    return not held.leased


def _reason_to_end(held: LockedJob) -> str | None:
    if held.generation.status is GenerationStatus.STOP_REQUESTED:
        return "stopped"
    if held.past_deadline:
        return DEADLINE_REASON
    lost = held.work.lease_expires_at is not None and held.work.lease_expires_at <= held.now
    if lost and held.work.recovery_count >= MAX_RECOVERIES:
        return RECOVERY_REASON
    return None
