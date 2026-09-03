"""Atomic persistence operations for mutation execution receipts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert

from app.models.tool_execution_receipt import ReceiptStatus, ToolExecutionReceipt

if TYPE_CHECKING:
    from app.services.tool_execution_receipt_service import MutationExecutionScope


@dataclass(frozen=True)
class ReceiptReservation:
    """The scoped receipt and whether this caller created its reservation."""

    receipt: ToolExecutionReceipt
    created: bool


class ToolExecutionReceiptRepository:
    """Own receipt reservations and compare-and-set lifecycle transitions."""

    def __init__(self, session_factory) -> None:
        self.session_factory = session_factory

    def reserve(self, scope: MutationExecutionScope, key: str) -> ReceiptReservation:
        """Create a receipt once, then return it only to its original owner scope."""

        values = {
            "execution_key": key,
            "user_id": scope.user_id,
            "conversation_id": scope.conversation_id,
            "turn_id": scope.turn_id,
            "thread_id": scope.thread_id,
            "dispatch_id": scope.dispatch_id,
            "task_id": scope.task_id,
            "tool_call_id": scope.tool_call_id,
            "tool_id": scope.tool_id,
            "provider_idempotency": scope.provider_idempotency,
            "status": ReceiptStatus.RESERVED,
        }
        with self.session_factory() as session:
            inserted_id = session.execute(
                insert(ToolExecutionReceipt)
                .values(**values)
                .on_conflict_do_nothing(index_elements=["execution_key"])
                .returning(ToolExecutionReceipt.id)
            ).scalar_one_or_none()
            receipt = self._get_for_scope(session, scope, key)
            if receipt is None:
                session.rollback()
                raise LookupError("tool_execution_receipt_owner_mismatch")
            session.commit()
            session.expunge(receipt)
            return ReceiptReservation(receipt=receipt, created=inserted_id is not None)

    def get_for_scope(
        self, scope: MutationExecutionScope, key: str
    ) -> ToolExecutionReceipt | None:
        """Read one receipt through every immutable execution owner predicate."""

        with self.session_factory() as session:
            receipt = self._get_for_scope(session, scope, key)
            if receipt is not None:
                session.expunge(receipt)
            return receipt

    def transition(
        self,
        scope: MutationExecutionScope,
        key: str,
        *,
        expected_status: ReceiptStatus,
        status: ReceiptStatus,
        result: dict[str, Any] | None = None,
        artifact_ref: str | None = None,
        provider_receipt_id: str | None = None,
        error_code: str | None = None,
    ) -> ToolExecutionReceipt | None:
        """Apply one status transition only when its prior state still matches."""

        values: dict[str, Any] = {
            "status": status,
            "result": result,
            "artifact_ref": artifact_ref,
            "provider_receipt_id": provider_receipt_id,
            "error_code": error_code,
            "resolved_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        }
        with self.session_factory() as session:
            receipt = session.execute(
                update(ToolExecutionReceipt)
                .where(
                    ToolExecutionReceipt.execution_key == key,
                    ToolExecutionReceipt.user_id == scope.user_id,
                    ToolExecutionReceipt.conversation_id == scope.conversation_id,
                    ToolExecutionReceipt.turn_id == scope.turn_id,
                    ToolExecutionReceipt.thread_id == scope.thread_id,
                    ToolExecutionReceipt.dispatch_id == scope.dispatch_id,
                    ToolExecutionReceipt.task_id == scope.task_id,
                    ToolExecutionReceipt.tool_call_id == scope.tool_call_id,
                    ToolExecutionReceipt.tool_id == scope.tool_id,
                    ToolExecutionReceipt.status == expected_status,
                )
                .values(**values)
                .returning(ToolExecutionReceipt)
            ).scalar_one_or_none()
            session.commit()
            if receipt is not None:
                session.expunge(receipt)
            return receipt

    @staticmethod
    def _get_for_scope(
        session: Any,
        scope: MutationExecutionScope,
        key: str,
    ) -> ToolExecutionReceipt | None:
        return session.execute(
            select(ToolExecutionReceipt).where(
                ToolExecutionReceipt.execution_key == key,
                ToolExecutionReceipt.user_id == scope.user_id,
                ToolExecutionReceipt.conversation_id == scope.conversation_id,
                ToolExecutionReceipt.turn_id == scope.turn_id,
                ToolExecutionReceipt.thread_id == scope.thread_id,
                ToolExecutionReceipt.dispatch_id == scope.dispatch_id,
                ToolExecutionReceipt.task_id == scope.task_id,
                ToolExecutionReceipt.tool_call_id == scope.tool_call_id,
                ToolExecutionReceipt.tool_id == scope.tool_id,
            )
        ).scalar_one_or_none()
