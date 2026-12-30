"""What a client may tell a background job, each time in one transaction.

A command is claimed, checked, applied, recorded and scheduled together, or not at
all. The locks are taken in the order every other writer uses, so a command races a
worker, a scan and another command, and one of them is first.

A refusal writes nothing, not even the key: the version a command was issued
against is what keeps it from being accepted later, when it would mean something
else.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import exists, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.generation import (
    APPROVAL_PAUSE_REASON,
    BUDGET_PAUSE_REASON,
    DEVICE_PAUSE_REASON,
    TERMINAL_STATUSES,
    Generation,
    GenerationCommand,
    GenerationCommandAction,
    GenerationStatus,
    GenerationWork,
    WorkOperation,
)
from app.models.hitl_interrupt import HITLInterrupt, HITLInterruptStatus
from app.models.message import Message
from app.repositories.background_lease import LockedJob, lock_job
from app.repositories.background_settlement import (
    STOPPED_TEXT,
    close_reply,
    end,
    lock_conversation_of,
    release,
)
from app.repositories.conversation_compaction import ConversationCompactionRepository
from app.repositories.generation import read_snapshot
from app.repositories.hitl_interrupt import HITLInterruptRepository
from app.schemas.generation import GenerationSnapshot, TurnUsage
from app.services.generation_control_service import (
    ContinuationUnavailable,
    GenerationNotFound,
    IllegalTransition,
    StaleCommand,
)

__all__ = [
    "ActiveTurnExists",
    "ApprovalExpired",
    "BackgroundCommands",
    "CommandKeyReused",
    "CommandOutcome",
    "ControlCommand",
    "ParkedJob",
]

EXPIRED_REASON = "approval_expired"
EXPIRED_TEXT = (
    "This task ended because its approval request expired. The action it asked about "
    "was not run."
)


class ActiveTurnExists(Exception):
    """The conversation already has a turn that is running or queued."""


class ApprovalExpired(Exception):
    """The approval request had run out, and the job has been ended with it."""


class CommandKeyReused(Exception):
    """The key already names another command, or this one with other contents."""


@dataclass(frozen=True)
class ControlCommand:
    """One request about one job, and the state its sender was looking at."""

    generation_id: uuid.UUID
    user_id: uuid.UUID
    conversation_id: uuid.UUID
    key: str
    expected_version: int
    #: What was asked for, hashed, so that a reused key for something else shows.
    fingerprint: str | None = None


@dataclass(frozen=True)
class CommandOutcome:
    snapshot: GenerationSnapshot
    #: This key had been answered before, and nothing happened this time.
    replayed: bool = False


@dataclass(frozen=True)
class ParkedJob:
    """The pause an answer is given to. Everything the answer is bound to."""

    generation_id: uuid.UUID
    thread_id: str
    checkpoint_id: str | None
    interrupt_ids: tuple[str, ...]
    #: The graph's epoch at the pause.
    epoch: int
    #: The approval request, when that is what the job waits for.
    asked: HITLInterrupt | None = None
    device_id: str | None = None


#: Checks an answer against the pause and returns it in the form that is stored.
Seal = Callable[[ParkedJob], str]


class BackgroundCommands:
    """Client commands, for a repository that provides ``_run`` and ``_arun``."""

    _run: Any
    _arun: Any
    _settle: Any
    _messages: ConversationCompactionRepository

    # -- commands ------------------------------------------------------------

    async def afind_command(
        self, command: ControlCommand, action: GenerationCommandAction
    ) -> CommandOutcome | None:
        """What this key was answered with, or ``None`` when it is new."""

        def work(session: Session) -> CommandOutcome | None:
            owned = session.scalars(
                select(Generation.id).where(
                    Generation.id == command.generation_id,
                    Generation.user_id == command.user_id,
                    Generation.conversation_id == command.conversation_id,
                )
            ).one_or_none()
            return None if owned is None else _recorded(session, command, action)

        return await self._arun(work)

    async def aresume(
        self, command: ControlCommand, *, interrupt_id: str, seal: Seal
    ) -> CommandOutcome:
        """Answer an approval request or a wait for a device, and queue the job.

        Raises :class:`ApprovalExpired` after ending the job when the answer comes
        too late, and otherwise leaves a refused job as it was.
        """

        def apply(session: Session, held: LockedJob) -> None:
            generation, work = held.generation, held.work
            pending = tuple(work.pending_interrupt_ids or ())
            waits = work.pause_reason in (APPROVAL_PAUSE_REASON, DEVICE_PAUSE_REASON)
            if generation.status is not GenerationStatus.CONTINUABLE or not waits:
                raise IllegalTransition(
                    "this generation is not waiting for an answer",
                    detail={"status": generation.status.value},
                )
            if interrupt_id not in pending:
                raise IllegalTransition("this generation is not waiting on that interrupt")
            asked = None
            if work.pause_reason == APPROVAL_PAUSE_REASON:
                asked = self._open_request(session, held)
            _require_same_head(session, held)
            work.pending_decision = seal(_parked(held, asked))
            if asked is not None:
                asked.status = HITLInterruptStatus.RESOLVING
                asked.resolved_by_user_id = command.user_id
            # A turn that never started has nothing to resume.
            started = work.pending_checkpoint_id is not None
            self._queue(
                session,
                held,
                GenerationStatus.RUNNING,
                WorkOperation.RESUME if started else WorkOperation.START,
            )

        return await self._acommand(command, GenerationCommandAction.RESUME, apply)

    async def acontinue(
        self, command: ControlCommand, *, continuation_id: uuid.UUID, seal: Seal
    ) -> CommandOutcome:
        """Use up the offer to continue, open the next epoch and queue it."""

        def apply(session: Session, held: LockedJob) -> None:
            generation = held.generation
            offered = (
                generation.status is GenerationStatus.CONTINUABLE
                and held.work.pause_reason == BUDGET_PAUSE_REASON
                and generation.continuation_available
            )
            usage = TurnUsage.model_validate(held.work.usage_counters)
            if not offered or generation.continuation_id != continuation_id or usage.depleted:
                raise ContinuationUnavailable(
                    generation.continuation_block_reason or "this generation cannot be continued",
                    detail={"status": generation.status.value},
                )
            _require_same_head(session, held)
            held.work.pending_decision = seal(_parked(held, None))
            generation.execution_epoch += 1
            generation.continuation_available = False
            generation.continuation_id = None
            generation.execution_budget = None
            held.work.usage_counters = usage.next_epoch().model_dump()
            self._queue(session, held, GenerationStatus.CONTINUING, WorkOperation.CONTINUE)

        return await self._acommand(command, GenerationCommandAction.CONTINUE, apply)

    async def astop(self, command: ControlCommand) -> CommandOutcome:
        """Stop the job, or ask its worker to when there is one.

        A finished job is reported as it is: the user wanted it over, and it is.
        """

        def apply(session: Session, held: LockedJob) -> None:
            generation = held.generation
            if generation.status is GenerationStatus.CONTINUABLE:
                HITLInterruptRepository.close_in_session(
                    session,
                    generation.checkpoint_thread_id,
                    HITLInterruptStatus.PENDING,
                    HITLInterruptStatus.EXPIRED,
                    resolution_source="generation_stopped",
                )
                close_reply(session, self._messages, generation, STOPPED_TEXT, stopped=True)
                end(held, GenerationStatus.COMPLETED_PARTIAL, "stopped_partial")
                return
            if held.leased:
                if generation.status is not GenerationStatus.STOP_REQUESTED:
                    generation.status = GenerationStatus.STOP_REQUESTED
                    generation.version += 1
                return
            # Nobody is running it, so nobody is left to confirm.
            generation.status = GenerationStatus.STOP_REQUESTED
            self._settle(session, held, "stopped")

        return await self._acommand(
            command, GenerationCommandAction.STOP, apply, finished_is_answer=True
        )

    # -- expiry --------------------------------------------------------------

    def end_expired_approvals(self, limit: int = 100) -> int:
        """End jobs whose approval request ran out unanswered. Returns how many."""

        def find(session: Session) -> list[uuid.UUID]:
            return list(
                session.scalars(
                    select(GenerationWork.generation_id)
                    .join(Generation, Generation.id == GenerationWork.generation_id)
                    .join(HITLInterrupt, HITLInterrupt.id == GenerationWork.interrupt_id)
                    .where(
                        Generation.status == GenerationStatus.CONTINUABLE,
                        GenerationWork.pause_reason == APPROVAL_PAUSE_REASON,
                        or_(
                            HITLInterrupt.status == HITLInterruptStatus.EXPIRED,
                            HITLInterrupt.expires_at <= func.clock_timestamp(),
                        ),
                    )
                    .limit(limit)
                )
            )

        def finish(session: Session, generation_id: uuid.UUID) -> bool:
            lock_conversation_of(session, generation_id)
            held = lock_job(session, generation_id)
            if (
                held is None
                or held.generation.status is not GenerationStatus.CONTINUABLE
                or held.work.pause_reason != APPROVAL_PAUSE_REASON
            ):
                return False
            try:
                self._open_request(session, held)
            except ApprovalExpired:
                session.commit()
                return True
            return False

        return sum(
            self._run(lambda session, found=generation_id: finish(session, found))
            for generation_id in self._run(find)
        )

    # -- internals -----------------------------------------------------------

    async def _acommand(
        self,
        command: ControlCommand,
        action: GenerationCommandAction,
        apply: Callable[[Session, LockedJob], None],
        *,
        finished_is_answer: bool = False,
    ) -> CommandOutcome:
        def work(session: Session) -> CommandOutcome:
            lock_conversation_of(session, command.generation_id)
            held = lock_job(session, command.generation_id)
            if held is None or (held.generation.user_id, held.generation.conversation_id) != (
                command.user_id,
                command.conversation_id,
            ):
                raise GenerationNotFound("generation is not readable by this owner")
            recorded = _recorded(session, command, action)
            if recorded is not None:
                return recorded
            generation = held.generation
            if finished_is_answer and generation.status in TERMINAL_STATUSES:
                return CommandOutcome(read_snapshot(session, generation))
            current = generation.version == command.expected_version
            if not current and not (
                action is GenerationCommandAction.STOP
                and not _answered_since(session, command)
            ):
                raise StaleCommand(
                    "this command was issued against another state",
                    detail={
                        "issued_at_version": command.expected_version,
                        "version": generation.version,
                    },
                )
            try:
                apply(session, held)
                session.flush()
            except ApprovalExpired:
                session.commit()
                raise
            except IntegrityError as exc:
                # The index that admits one active turn for each conversation.
                raise ActiveTurnExists from exc
            snapshot = read_snapshot(session, generation)
            session.add(
                GenerationCommand(
                    generation_id=generation.id,
                    idempotency_key=command.key,
                    action=action,
                    fence=command.expected_version,
                    request_fingerprint=command.fingerprint,
                    result=snapshot.model_dump(mode="json"),
                    completed_at=held.now,
                )
            )
            session.commit()
            return CommandOutcome(snapshot)

        return await self._arun(work)

    def _open_request(self, session: Session, held: LockedJob) -> HITLInterrupt:
        """The approval request, if it can still be answered. Ends the job if not."""
        asked = session.get(HITLInterrupt, held.work.interrupt_id, with_for_update=True)
        if asked is None:
            raise IllegalTransition("the approval request no longer exists")
        if asked.status is HITLInterruptStatus.PENDING and asked.expires_at > held.now:
            return asked
        if asked.status not in (HITLInterruptStatus.PENDING, HITLInterruptStatus.EXPIRED):
            raise IllegalTransition("the approval request has already been answered")
        asked.status = HITLInterruptStatus.EXPIRED
        asked.resolution_source = asked.resolution_source or "timeout"
        close_reply(session, self._messages, held.generation, EXPIRED_TEXT)
        end(held, GenerationStatus.FAILED, EXPIRED_REASON)
        raise ApprovalExpired(asked.id)

    def _queue(
        self,
        session: Session,
        held: LockedJob,
        status: GenerationStatus,
        operation: WorkOperation,
    ) -> None:
        """Schedule a new operation, with its own time and its own recoveries.

        What the job waited for stays on the row next to the answer, until the turn
        has got past it.
        """
        generation, work = held.generation, held.work
        generation.status = status
        generation.version += 1
        generation.continuation_block_reason = None
        work.operation = operation.value
        work.recovery_count = 0
        work.deadline_at = None
        work.usage_counters = {**work.usage_counters, "active_seconds": 0}
        release(work, due=held.now)
        close_reply(session, self._messages, generation)


def _answered_since(session: Session, command: ControlCommand) -> bool:
    """Whether a person moved the job on after the state ``command`` was issued for.

    What a worker did since is no reason to refuse a Stop: a job that was just
    claimed is still the one its sender wants to end.
    """
    return bool(
        session.scalar(
            select(
                exists().where(
                    GenerationCommand.generation_id == command.generation_id,
                    GenerationCommand.action.in_(
                        [GenerationCommandAction.RESUME, GenerationCommandAction.CONTINUE]
                    ),
                    GenerationCommand.fence >= command.expected_version,
                )
            )
        )
    )


def _parked(held: LockedJob, asked: HITLInterrupt | None) -> ParkedJob:
    return ParkedJob(
        generation_id=held.generation.id,
        thread_id=held.generation.checkpoint_thread_id,
        checkpoint_id=held.work.pending_checkpoint_id,
        interrupt_ids=tuple(held.work.pending_interrupt_ids or ()),
        epoch=held.generation.execution_epoch,
        asked=asked,
        device_id=held.work.options.get("device_id"),
    )


def _require_same_head(session: Session, held: LockedJob) -> None:
    """Refuse to go on with a turn that later messages have left behind."""
    head = session.scalars(
        select(Message.id)
        .where(
            Message.conversation_id == held.generation.conversation_id,
            Message.deleted_at.is_(None),
        )
        .order_by(Message.sequence.desc())
        .limit(1)
    ).one_or_none()
    if head != held.work.expected_head_message_id:
        raise IllegalTransition(
            "the conversation has moved on since this turn paused",
            detail={"reason": "conversation_moved_on"},
        )


def _recorded(
    session: Session, command: ControlCommand, action: GenerationCommandAction
) -> CommandOutcome | None:
    row = session.scalars(
        select(GenerationCommand).where(
            GenerationCommand.generation_id == command.generation_id,
            GenerationCommand.idempotency_key == command.key,
        )
    ).one_or_none()
    if row is None:
        return None
    if (row.action, row.request_fingerprint) != (action, command.fingerprint):
        raise CommandKeyReused(command.key)
    return CommandOutcome(GenerationSnapshot.model_validate(row.result), replayed=True)
