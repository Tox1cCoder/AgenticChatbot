"""Repository for durable mutation execution receipts.

Every transition here is a compare-and-set, never a read-then-write. Two
replays of the same turn can run concurrently, so "check the status, then
update it" would let both observe ``reserved`` and both call the provider. The
row's unique key and the ``WHERE status = ...`` clauses are what make the
decision atomic.

A reservation also has to look at the turn's other writes, which no single
row's key can guard, so it runs under a lock on the owned conversation. Locks
are taken in one order everywhere: conversation, generation, work, receipt.

Reads are always filtered by owner. A receipt is not a global cache: one
user's completed effect answering another user's call would be a cross-user
data leak dressed up as a retry.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import and_, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models.conversation import Conversation
from app.models.tool_execution_receipt import (
    UNDECIDED_RECEIPTS,
    ReceiptStatus,
    ToolExecutionReceipt,
)
from app.repositories.background_lease import LeaseLost, require_lease
from app.repositories.session_transport import RepositorySessionMixin

logger = logging.getLogger(__name__)

__all__ = ["ToolExecutionReceiptRepository"]


class ToolExecutionReceiptRepository(RepositorySessionMixin):
    """Atomic lifecycle transitions for :class:`ToolExecutionReceipt`."""

    def __init__(
        self,
        session_factory: Callable[[], Any],
        async_session_factory: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(
            session_factory=session_factory,
            async_session_factory=async_session_factory,
        )

    # ------------------------------------------------------------------
    # reservation
    # ------------------------------------------------------------------

    async def areserve(self, *, scope: Any, key: str) -> Any:
        """Claim the right to send one write, or report why there is none.

        ``fresh`` is returned only after the reservation committed. Otherwise
        the record is the caller's own earlier row, or -- marked ``blocking``
        -- another undecided write of the same turn. A key, conversation or
        operation that is not the caller's raises ``MutationNotAdmitted``.
        """
        from app.services.tool_execution_receipt_service import MutationNotAdmitted

        def work(session: Session) -> Any:
            owned = session.execute(
                select(Conversation.id)
                .where(
                    Conversation.id == scope.conversation_id,
                    Conversation.owner_id == scope.user_id,
                )
                .with_for_update(key_share=True)
            ).first()
            if owned is None:
                raise MutationNotAdmitted("conversation_not_owned")
            if scope.lease is not None:
                try:
                    require_lease(session, scope.lease)
                except LeaseLost:
                    raise MutationNotAdmitted("lease_lost") from None

            existing = session.scalars(
                select(ToolExecutionReceipt).where(ToolExecutionReceipt.execution_key == key)
            ).first()
            if existing is not None and not _is_reclaimable(existing, scope):
                return _record(existing)

            outstanding = session.scalars(_outstanding_writes(scope, key)).first()
            if outstanding is not None:
                return _record(outstanding, blocking=True)

            if session.execute(_claim(scope, key)).first() is None:
                raise MutationNotAdmitted("receipt_not_claimable")
            session.commit()
            return _reserved(key)

        return await self._arun(work)

    async def aread(self, *, scope: Any, key: str) -> Any:
        """The caller's own receipt for ``key``, or ``None``."""

        def work(session: Session) -> Any:
            row = session.scalars(
                select(ToolExecutionReceipt).where(
                    ToolExecutionReceipt.execution_key == key, *_owned_by(scope)
                )
            ).first()
            return None if row is None else _record(row)

        return await self._arun(work)

    # ------------------------------------------------------------------
    # terminal transitions
    # ------------------------------------------------------------------

    async def acomplete(
        self,
        *,
        key: str,
        scope: Any,
        result: dict[str, Any] | None,
        provider_receipt_id: str | None,
    ) -> bool:
        """Record the effect. Only the owner's reserved row may complete."""
        return await self._atransition(
            key=key,
            scope=scope,
            expected=(ReceiptStatus.RESERVED,),
            values={
                "status": ReceiptStatus.COMPLETED,
                "result_json": result,
                "artifact_ref": (result or {}).get("artifact_ref"),
                "provider_receipt_id": provider_receipt_id,
                "completed_at": datetime.now(UTC),
            },
        )

    async def afail(
        self,
        *,
        key: str,
        scope: Any,
        error_code: str,
        result: dict[str, Any] | None = None,
    ) -> bool:
        """Record a decided failure, with the tool's own report when it gave one."""
        return await self._atransition(
            key=key,
            scope=scope,
            expected=(ReceiptStatus.RESERVED,),
            values={
                "status": ReceiptStatus.FAILED,
                "error_code": str(error_code)[:128],
                "result_json": result,
            },
        )

    async def ahas_unresolved_task(
        self,
        *,
        user_id: Any,
        conversation_id: Any,
        thread_id: str,
        dispatch_id: str,
        task_id: str,
    ) -> bool:
        """Whether one task holds a receipt whose effect nobody has decided.

        ``reserved`` counts: a receipt still reserved after its worker stopped
        means the call was sent and its outcome was never recorded.
        """

        def work(session: Session) -> bool:
            row = session.execute(
                select(ToolExecutionReceipt.id)
                .where(
                    ToolExecutionReceipt.user_id == user_id,
                    ToolExecutionReceipt.conversation_id == conversation_id,
                    ToolExecutionReceipt.thread_id == thread_id,
                    ToolExecutionReceipt.dispatch_id == dispatch_id,
                    ToolExecutionReceipt.task_id == task_id,
                    ToolExecutionReceipt.status.in_(UNDECIDED_RECEIPTS),
                )
                .limit(1)
            ).first()
            return row is not None

        return await self._arun(work)

    async def aunresolved_in_turn(
        self, *, user_id: Any, conversation_id: Any, thread_id: str, turn_id: str
    ) -> list[tuple[str, ReceiptStatus]]:
        """This turn's receipts that no outcome was recorded for, by key."""

        def work(session: Session) -> list[tuple[str, ReceiptStatus]]:
            rows = session.execute(
                select(ToolExecutionReceipt.execution_key, ToolExecutionReceipt.status).where(
                    ToolExecutionReceipt.user_id == user_id,
                    ToolExecutionReceipt.conversation_id == conversation_id,
                    ToolExecutionReceipt.thread_id == thread_id,
                    ToolExecutionReceipt.turn_id == turn_id,
                    ToolExecutionReceipt.status.in_(UNDECIDED_RECEIPTS),
                )
            )
            return [(key, ReceiptStatus(status)) for key, status in rows]

        return await self._arun(work)

    async def amark_outcome_unknown(self, *, key: str, scope: Any) -> bool:
        """Record that nobody can say whether the effect happened."""
        return await self._atransition(
            key=key,
            scope=scope,
            expected=(ReceiptStatus.RESERVED,),
            values={"status": ReceiptStatus.OUTCOME_UNKNOWN},
        )

    async def _atransition(
        self,
        *,
        key: str,
        scope: Any,
        expected: tuple[ReceiptStatus, ...],
        values: dict[str, Any],
    ) -> bool:
        """Compare-and-set on the caller's own row; whether it changed one.

        Owner-scoped like every read here: matching on the key alone could
        write one caller's outcome onto another owner's row.
        """

        def work(session: Session) -> bool:
            outcome = session.execute(
                update(ToolExecutionReceipt)
                .where(
                    ToolExecutionReceipt.execution_key == key,
                    *_owned_by(scope),
                    ToolExecutionReceipt.status.in_(expected),
                )
                .values(**values)
            )
            session.commit()
            if outcome.rowcount == 0:
                # Already closed, or not this owner's row. Not an error either
                # way: overwriting a recorded outcome, or someone else's, is
                # exactly what must not happen.
                logger.info(
                    "Receipt %s... was already terminal or not owned; %s not applied",
                    key[:12],
                    values.get("status"),
                )
            return outcome.rowcount > 0

        return await self._arun(work)


def _owned_by(scope: Any) -> tuple[Any, ...]:
    return (
        ToolExecutionReceipt.user_id == scope.user_id,
        ToolExecutionReceipt.conversation_id == scope.conversation_id,
    )


def _is_reclaimable(row: ToolExecutionReceipt, scope: Any) -> bool:
    """Whether ``row`` proves its call was never sent, for this very operation.

    Raises when the row cannot answer this caller at all: someone else's, or
    the same call id now asking for something other than what was approved.
    """
    from app.services.tool_execution_receipt_service import (
        REJECTED_BEFORE_EFFECT,
        MutationNotAdmitted,
    )

    if (row.user_id, row.conversation_id) != (scope.user_id, scope.conversation_id):
        logger.warning("Execution key %s... is held by another owner", row.execution_key[:12])
        raise MutationNotAdmitted("receipt_not_owned")
    status = ReceiptStatus(row.status)
    if status in UNDECIDED_RECEIPTS:
        return False
    if row.qualified_tool_id != scope.tool_id or (
        row.operation_digest is not None and row.operation_digest != scope.operation_digest
    ):
        raise MutationNotAdmitted("operation_changed")
    # A row without a digest cannot say what was approved, so it proves nothing.
    return (
        status is ReceiptStatus.FAILED
        and row.error_code == REJECTED_BEFORE_EFFECT
        and row.operation_digest is not None
    )


def _outstanding_writes(scope: Any, key: str) -> Any:
    """The turn's other undecided writes, an adjudicated one first."""
    return (
        select(ToolExecutionReceipt)
        .where(
            *_owned_by(scope),
            ToolExecutionReceipt.thread_id == scope.thread_id,
            ToolExecutionReceipt.turn_id == scope.turn_id,
            ToolExecutionReceipt.status.in_(UNDECIDED_RECEIPTS),
            ToolExecutionReceipt.execution_key != key,
        )
        .order_by(
            (ToolExecutionReceipt.status == ReceiptStatus.OUTCOME_UNKNOWN).desc(),
            ToolExecutionReceipt.created_at,
        )
        .limit(1)
    )


def _claim(scope: Any, key: str) -> Any:
    """Insert the reservation, or retake one proven never to have been sent."""
    from app.services.tool_execution_receipt_service import REJECTED_BEFORE_EFFECT

    receipt = ToolExecutionReceipt
    return (
        insert(receipt)
        .values(
            execution_key=key,
            status=ReceiptStatus.RESERVED,
            user_id=scope.user_id,
            conversation_id=scope.conversation_id,
            turn_id=scope.turn_id,
            thread_id=scope.thread_id,
            dispatch_id=scope.dispatch_id,
            task_id=scope.task_id,
            tool_call_id=scope.tool_call_id,
            qualified_tool_id=scope.tool_id,
            operation_digest=scope.operation_digest,
            claim_token=scope.claim_token,
            provider_idempotency=bool(scope.provider_idempotency),
        )
        .on_conflict_do_update(
            index_elements=[receipt.execution_key],
            where=and_(
                *_owned_by(scope),
                receipt.qualified_tool_id == scope.tool_id,
                receipt.status == ReceiptStatus.FAILED,
                receipt.error_code == REJECTED_BEFORE_EFFECT,
                receipt.operation_digest == scope.operation_digest,
            ),
            set_={
                "status": ReceiptStatus.RESERVED,
                "error_code": None,
                "claim_token": scope.claim_token,
                "updated_at": func.now(),
            },
        )
        .returning(receipt.id)
    )


def _reserved(key: str) -> Any:
    from app.services.tool_execution_receipt_service import ReceiptRecord

    return ReceiptRecord(execution_key=key, status=ReceiptStatus.RESERVED, fresh=True)


def _record(row: ToolExecutionReceipt, *, blocking: bool = False) -> Any:
    from app.services.tool_execution_receipt_service import ReceiptRecord

    result = dict(row.result_json) if isinstance(row.result_json, dict) else None
    if result is not None and row.artifact_ref:
        result.setdefault("artifact_ref", row.artifact_ref)
    return ReceiptRecord(
        execution_key=row.execution_key,
        status=ReceiptStatus(row.status),
        blocking=blocking,
        result=result,
        provider_receipt_id=row.provider_receipt_id,
        operation_digest=row.operation_digest,
    )
