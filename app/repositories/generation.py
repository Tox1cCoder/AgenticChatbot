"""Owner-scoped compare-and-set access to the generation lifecycle.

Every mutation here is one statement. "Read the status, decide, then write it"
is the bug this table exists to prevent: two Continues on the same paused turn
would both observe ``continuable``, both pass the check, and both increment the
epoch — producing two answers to one question. The ``WHERE version =
:expected`` clause is what makes the decision, and ``RETURNING`` is what tells
the winner what it won.

Reads are filtered by owner *and* conversation, never by id alone. A generation
id is returned to clients, so an id-only lookup would let one user ask about
another user's turn and learn from the answer whether it exists.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.producer_identity import current_producer_token
from app.models.generation import (
    ACTIVE_STATUSES,
    BUDGET_PAUSE_REASON,
    DEVICE_PAUSE_REASON,
    Generation,
    GenerationCommand,
    GenerationCommandAction,
    GenerationStatus,
    GenerationWork,
)
from app.models.hitl_interrupt import HITLInterrupt
from app.repositories.session_transport import RepositorySessionMixin
from app.schemas.generation import (
    CommandClaim,
    CreateGeneration,
    GenerationSnapshot,
    PendingAction,
)

logger = logging.getLogger(__name__)

__all__ = [
    "GenerationRepository",
    "ResumeContext",
    "has_active_background_job",
    "insert_generation",
    "read_snapshot",
]


@dataclass(frozen=True)
class ResumeContext:
    """Server-side fields a Continue needs. Never returned to a client."""

    checkpoint_thread_id: str
    active_agent_id: str | None
    research_accounting: dict[str, Any] | None
    execution_budget: dict[str, Any] | None

_RETURNED = tuple(Generation.__table__.c)


def _now() -> datetime:
    return datetime.now(UTC)


def insert_generation(session: Session, command: CreateGeneration, **columns: Any) -> Any:
    """Insert a lifecycle row in the caller's transaction, which the caller commits."""
    return session.execute(
        insert(Generation)
        .values(
            id=uuid.uuid4(),
            logical_turn_id=command.logical_turn_id,
            checkpoint_thread_id=command.checkpoint_thread_id,
            user_id=command.user_id,
            conversation_id=command.conversation_id,
            status=GenerationStatus.STARTING,
            version=1,
            execution_epoch=0,
            active_agent_id=command.active_agent_id,
            continuation_available=False,
            **columns,
        )
        .returning(*_RETURNED)
    ).one()


def read_snapshot(session: Session, row: Any) -> GenerationSnapshot:
    """Project a row, reading the work record when it is background work.

    The lease is judged by the database clock that wrote it: a host whose clock
    is off would otherwise report a running job as queued.
    """
    if row.submission_key is None:
        return GenerationSnapshot.from_row(row)
    work, now = session.execute(
        select(GenerationWork, func.clock_timestamp()).where(
            GenerationWork.generation_id == row.id
        )
    ).one()
    return GenerationSnapshot.from_row(
        row, work=work, now=now, pending_action=_pending_action(session, row, work)
    )


def _pending_action(session: Session, row: Any, work: GenerationWork) -> PendingAction | None:
    """What a parked job waits for. Names and references, and never an argument."""
    if row.status is not GenerationStatus.CONTINUABLE:
        return None
    if work.pause_reason == BUDGET_PAUSE_REASON:
        return PendingAction(kind="continue")
    waits = {
        "interrupt_id": work.interrupt_id,
        "interrupt_ids": list(work.pending_interrupt_ids or ()),
    }
    if work.pause_reason == DEVICE_PAUSE_REASON:
        return PendingAction(kind="device", device_id=work.options.get("device_id"), **waits)
    asked = session.get(HITLInterrupt, work.interrupt_id) if work.interrupt_id else None
    if asked is None:
        return None
    return PendingAction(
        kind="approval",
        tool_names=[str(request.get("action")) for request in asked.action_requests_json],
        device_id=asked.device_id,
        expires_at=asked.expires_at,
        **waits,
    )


def has_active_background_job(session: Session, conversation_id: uuid.UUID) -> bool:
    """Queued or running background work. A paused job blocks nothing."""
    statement = select(Generation.id).where(
        Generation.conversation_id == conversation_id,
        Generation.submission_key.is_not(None),
        Generation.status.in_(tuple(ACTIVE_STATUSES)),
    )
    return session.execute(statement.limit(1)).first() is not None


class GenerationRepository(RepositorySessionMixin):
    """The only writer of ``generations`` and ``generation_commands``."""

    # ------------------------------------------------------------------
    # creation and reads
    # ------------------------------------------------------------------

    async def acreate(self, command: CreateGeneration) -> GenerationSnapshot:
        """Allocate the lifecycle row for a new turn.

        Raises ``IntegrityError`` when the conversation already has an active
        generation or the logical turn was claimed. Both are the partial unique
        index doing its job, and the caller decides whether that is a conflict
        to report or a race it lost.
        """

        def work(session: Session) -> GenerationSnapshot:
            # The producer is stamped here rather than taken from the command:
            # it is whichever process is doing the writing, and a caller able
            # to name someone else's could have its rows reclaimed out from
            # under it.
            row = insert_generation(session, command, producer_token=current_producer_token())
            session.commit()
            return GenerationSnapshot.from_row(row)

        return await self._arun(work)

    async def aget_owned(
        self,
        generation_id: uuid.UUID,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> GenerationSnapshot | None:
        """Read one generation, or ``None`` for anyone who does not own it."""

        def work(session: Session) -> GenerationSnapshot | None:
            row = session.execute(
                select(*_RETURNED).where(
                    Generation.id == generation_id,
                    Generation.user_id == user_id,
                    Generation.conversation_id == conversation_id,
                )
            ).first()
            return None if row is None else read_snapshot(session, row)

        return await self._arun(work)

    async def aget_resume_context(
        self,
        generation_id: uuid.UUID,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> ResumeContext | None:
        """The parts of the row a resume needs and a client must not see.

        Separate from ``aget_owned`` on purpose: the checkpoint thread is a
        resume handle and the accounting is server bookkeeping, so neither
        belongs on the snapshot every transport returns.
        """

        def work(session: Session) -> ResumeContext | None:
            row = session.execute(
                select(
                    Generation.checkpoint_thread_id,
                    Generation.active_agent_id,
                    Generation.research_accounting,
                    Generation.execution_budget,
                ).where(
                    Generation.id == generation_id,
                    Generation.user_id == user_id,
                    Generation.conversation_id == conversation_id,
                )
            ).first()
            if row is None:
                return None
            return ResumeContext(
                checkpoint_thread_id=row.checkpoint_thread_id,
                active_agent_id=row.active_agent_id,
                research_accounting=row.research_accounting,
                execution_budget=row.execution_budget,
            )

        return await self._arun(work)

    async def aget_by_logical_turn(
        self,
        logical_turn_id: str,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> GenerationSnapshot | None:
        """Read the generation for one logical turn.

        This is how a caller holding only a turn-scoped id — the user message
        id an older Stop endpoint carries — reaches the lifecycle row. It
        deliberately never falls back to the conversation's active turn:
        resolving a stale turn id to "whatever is active in this conversation"
        would let a delayed Stop cancel a turn it was never issued against,
        which is the R5 defect one level up.
        """

        def work(session: Session) -> GenerationSnapshot | None:
            row = session.execute(
                select(*_RETURNED).where(
                    Generation.logical_turn_id == str(logical_turn_id),
                    Generation.user_id == user_id,
                    Generation.conversation_id == conversation_id,
                )
            ).first()
            return None if row is None else read_snapshot(session, row)

        return await self._arun(work)

    # ------------------------------------------------------------------
    # transitions
    # ------------------------------------------------------------------

    async def atransition(
        self,
        *,
        generation_id: uuid.UUID,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        expected_statuses: tuple[GenerationStatus, ...],
        expected_version: int,
        values: dict[str, Any],
    ) -> GenerationSnapshot | None:
        """Apply one transition, or return ``None`` if the fence has moved.

        ``None`` is not an error. It means another worker got there first, and
        the caller's next move is to re-read the row rather than to retry
        blindly — the winning transition may already be the one it wanted.
        """
        if "version" in values:
            raise ValueError("version is owned by the transition, not the caller")

        def work(session: Session) -> GenerationSnapshot | None:
            row = session.execute(
                update(Generation)
                .where(
                    Generation.id == generation_id,
                    Generation.user_id == user_id,
                    Generation.conversation_id == conversation_id,
                    Generation.version == expected_version,
                    Generation.status.in_(expected_statuses),
                )
                .values(**values, version=Generation.version + 1, updated_at=_now())
                .returning(*_RETURNED)
            ).first()
            snapshot = None if row is None else read_snapshot(session, row)
            session.commit()
            if snapshot is None:
                logger.info(
                    "Generation %s not transitioned: version %s or status no longer matched",
                    generation_id,
                    expected_version,
                )
            return snapshot

        return await self._arun(work)

    # ------------------------------------------------------------------
    # reclaiming abandoned turns
    # ------------------------------------------------------------------

    async def aget_active_producer_tokens(self) -> list[str | None]:
        """The distinct producers of every currently active generation.

        Deliberately not owner-scoped: a reaper acts on behalf of the
        deployment, not a user, and an abandoned row blocks its conversation
        regardless of who owns it. ``None`` is included rather than filtered
        out so the caller can report rows that name no producer instead of
        silently ignoring them. Background jobs are left out: a lease, not a
        process on some host, says whether one of those is still being worked on.
        """

        def work(session: Session) -> list[str | None]:
            rows = session.execute(
                select(Generation.producer_token)
                .where(
                    Generation.status.in_(tuple(ACTIVE_STATUSES)),
                    Generation.submission_key.is_(None),
                )
                .distinct()
            ).all()
            return [row[0] for row in rows]

        return await self._arun(work)

    async def afail_active_by_producer(
        self,
        producer_tokens: Sequence[str],
        *,
        terminal_reason: str,
    ) -> int:
        """Terminalize the active generations produced by ``producer_tokens``.

        Scoped to the named producers and to ``ACTIVE_STATUSES``. Both halves
        matter: the first is what keeps a peer worker's streaming turn out of
        the statement, and the second is what leaves a ``continuable`` turn
        alone -- it holds no worker, blocks no conversation, and the user can
        still continue it.

        ``version`` is incremented like any other transition, so a client
        holding the pre-reclaim fence is refused as stale rather than having
        its command applied to a row that has since been failed.
        """
        tokens = [str(token) for token in producer_tokens if token]
        if not tokens:
            return 0

        def work(session: Session) -> int:
            now = _now()
            result = session.execute(
                update(Generation)
                .where(
                    Generation.producer_token.in_(tokens),
                    Generation.submission_key.is_(None),
                    Generation.status.in_(tuple(ACTIVE_STATUSES)),
                )
                .values(
                    status=GenerationStatus.FAILED,
                    terminal_reason=terminal_reason,
                    terminal_at=now,
                    updated_at=now,
                    version=Generation.version + 1,
                )
            )
            session.commit()
            return int(result.rowcount or 0)

        return await self._arun(work)

    # ------------------------------------------------------------------
    # command ledger
    # ------------------------------------------------------------------

    async def aclaim_command(
        self,
        *,
        generation_id: uuid.UUID,
        idempotency_key: str,
        action: GenerationCommandAction,
        fence: int,
    ) -> CommandClaim:
        """Claim a command, or report that it has already been issued.

        The insert is the claim. A second caller with the same key loses on the
        unique index and reads the winner's row, so a retried Stop returns the
        result the first Stop recorded instead of stopping something else.

        The recorded ``fence`` is the caller's, not the row's current version.
        A replay therefore carries the epoch it was *issued* against, which is
        what lets a delayed command be recognised as stale rather than applied.
        """

        def work(session: Session) -> CommandClaim:
            try:
                with session.begin_nested():
                    session.execute(
                        insert(GenerationCommand).values(
                            id=uuid.uuid4(),
                            generation_id=generation_id,
                            idempotency_key=idempotency_key,
                            action=action,
                            fence=fence,
                        )
                    )
            except IntegrityError:
                existing = session.execute(
                    select(
                        GenerationCommand.action,
                        GenerationCommand.fence,
                        GenerationCommand.result,
                    ).where(
                        GenerationCommand.generation_id == generation_id,
                        GenerationCommand.idempotency_key == idempotency_key,
                    )
                ).one()
                session.commit()
                return CommandClaim(
                    claimed=False,
                    action=existing.action,
                    fence=existing.fence,
                    result=existing.result,
                )
            session.commit()
            return CommandClaim(claimed=True, action=action, fence=fence, result=None)

        return await self._arun(work)

    async def arecord_command_result(
        self,
        *,
        generation_id: uuid.UUID,
        idempotency_key: str,
        result: dict[str, Any],
    ) -> None:
        """Record what a claimed command did, so its replay can answer."""

        def work(session: Session) -> None:
            outcome = session.execute(
                update(GenerationCommand)
                .where(
                    GenerationCommand.generation_id == generation_id,
                    GenerationCommand.idempotency_key == idempotency_key,
                    GenerationCommand.result.is_(None),
                )
                .values(result=result, completed_at=_now())
            )
            session.commit()
            if outcome.rowcount == 0:
                # Already recorded. Overwriting is exactly what must not
                # happen: the first result is the one every replay answered.
                logger.info(
                    "Command %s on generation %s already had a recorded result",
                    idempotency_key,
                    generation_id,
                )

        await self._arun(work)
