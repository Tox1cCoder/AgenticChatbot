"""An in-memory receipt repository with the production admission rules.

For tests whose subject is the agent loop rather than the SQL. The rules
themselves are proved against PostgreSQL in
``tests/integration/test_tool_execution_receipt_repository_postgres.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.models.tool_execution_receipt import ReceiptStatus
from app.services.tool_execution_receipt_service import (
    REJECTED_BEFORE_EFFECT,
    ReceiptRecord,
    ToolExecutionReceiptService,
)

_UNDECIDED = (ReceiptStatus.RESERVED, ReceiptStatus.OUTCOME_UNKNOWN)


@dataclass
class _Row:
    scope: Any
    status: ReceiptStatus = ReceiptStatus.RESERVED
    error_code: str | None = None
    result: dict[str, Any] | None = None

    def record(self, key: str, *, blocking: bool = False) -> ReceiptRecord:
        return ReceiptRecord(
            execution_key=key,
            status=self.status,
            blocking=blocking,
            result=self.result,
            operation_digest=self.scope.operation_digest,
        )


class InMemoryReceipts:
    """Keyed by execution key, in insertion order."""

    def __init__(self) -> None:
        self.rows: dict[str, _Row] = {}

    @property
    def statuses(self) -> list[str]:
        return [row.status.value for row in self.rows.values()]

    async def areserve(self, *, scope: Any, key: str) -> ReceiptRecord:
        row = self.rows.get(key)
        if row is not None and row.error_code != REJECTED_BEFORE_EFFECT:
            return row.record(key)
        for other, sibling in self.rows.items():
            if (
                other != key
                and sibling.scope.turn_id == scope.turn_id
                and sibling.status in _UNDECIDED
            ):
                return sibling.record(other, blocking=True)
        self.rows[key] = _Row(scope=scope)
        return ReceiptRecord(execution_key=key, status=ReceiptStatus.RESERVED, fresh=True)

    async def aread(self, *, scope: Any, key: str) -> ReceiptRecord | None:
        row = self.rows.get(key)
        return None if row is None else row.record(key)

    async def acomplete(self, *, key, scope, result, provider_receipt_id) -> bool:
        return self._settle(key, ReceiptStatus.COMPLETED, result=result)

    async def afail(self, *, key, scope, error_code, result=None) -> bool:
        return self._settle(key, ReceiptStatus.FAILED, result=result, error_code=error_code)

    async def amark_outcome_unknown(self, *, key, scope) -> bool:
        return self._settle(key, ReceiptStatus.OUTCOME_UNKNOWN)

    async def ahas_unresolved_task(self, *, task_id: str, **_: Any) -> bool:
        return any(
            row.scope.task_id == task_id and row.status in _UNDECIDED
            for row in self.rows.values()
        )

    async def aunresolved_in_turn(self, *, turn_id: str, **_: Any) -> list[tuple[str, Any]]:
        return [
            (key, row.status)
            for key, row in self.rows.items()
            if row.scope.turn_id == turn_id and row.status in _UNDECIDED
        ]

    def _settle(self, key: str, status: ReceiptStatus, **values: Any) -> bool:
        row = self.rows.get(key)
        if row is None or row.status is not ReceiptStatus.RESERVED:
            return False
        row.status = status
        row.error_code = values.get("error_code")
        row.result = values.get("result")
        return True


def in_memory_receipt_service() -> ToolExecutionReceiptService:
    return ToolExecutionReceiptService(repository=InMemoryReceipts())
