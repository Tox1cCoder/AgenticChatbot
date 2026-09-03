"""Behavioral tests for durable mutation execution receipts.

The repository double deliberately models state transitions rather than
asserting calls on a mock.  These tests protect the outcomes a resumed graph
must observe: one stable receipt identity, completed-result replay, and a
fail-closed answer after an ambiguous non-idempotent reservation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import pytest

from app.models.tool_execution_receipt import ReceiptStatus
from app.services.tool_execution_receipt_service import (
    MutationExecutionScope,
    MutationOutcomeUnknown,
    NormalizedToolResult,
    ToolExecutionReceiptService,
    execution_key,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
CONVERSATION_ID = UUID("22222222-2222-2222-2222-222222222222")


@dataclass
class _Receipt:
    status: ReceiptStatus
    result: dict[str, Any] | None = None
    artifact_ref: str | None = None
    provider_receipt_id: str | None = None
    error_code: str | None = None


@dataclass(frozen=True)
class _Reservation:
    receipt: _Receipt
    created: bool


class _Repository:
    def __init__(self, receipt: _Receipt | None = None) -> None:
        self.receipt = receipt
        self.reserved_keys: list[str] = []

    def reserve(self, scope: MutationExecutionScope, key: str) -> _Reservation:
        del scope
        self.reserved_keys.append(key)
        if self.receipt is None:
            self.receipt = _Receipt(status=ReceiptStatus.RESERVED)
            return _Reservation(self.receipt, created=True)
        return _Reservation(self.receipt, created=False)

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
    ) -> _Receipt | None:
        del scope, key
        if self.receipt is None or self.receipt.status is not expected_status:
            return None
        self.receipt.status = status
        self.receipt.result = result
        self.receipt.artifact_ref = artifact_ref
        self.receipt.provider_receipt_id = provider_receipt_id
        self.receipt.error_code = error_code
        return self.receipt

    def get_for_scope(self, scope: MutationExecutionScope, key: str) -> _Receipt | None:
        del scope, key
        return self.receipt


def _scope(*, provider_idempotency: bool = False) -> MutationExecutionScope:
    return MutationExecutionScope(
        thread_id="routing-v2:conversation:turn",
        dispatch_id="dispatch-1",
        task_id="worker-1",
        tool_call_id="call-1",
        tool_id="mcp::write",
        user_id=USER_ID,
        conversation_id=CONVERSATION_ID,
        turn_id="turn",
        provider_idempotency=provider_idempotency,
    )


def test_execution_key_is_stable() -> None:
    scope = _scope()

    assert execution_key(scope) == execution_key(scope)
    assert len(execution_key(scope)) == 64


@pytest.mark.asyncio
async def test_completed_receipt_returns_recorded_result_without_reinvoking() -> None:
    repository = _Repository(
        _Receipt(
            status=ReceiptStatus.COMPLETED,
            result={"content": "created", "artifact_ref": "blob:1"},
            artifact_ref="blob:1",
        )
    )
    service = ToolExecutionReceiptService(repository)
    invoked = False

    async def invoke(_key: str) -> NormalizedToolResult:
        nonlocal invoked
        invoked = True
        return NormalizedToolResult(content="must not run")

    result = await service.execute_mutation(_scope(), invoke)

    assert result.content == "created"
    assert result.artifact_ref == "blob:1"
    assert invoked is False


@pytest.mark.asyncio
async def test_reserved_non_idempotent_call_becomes_unknown() -> None:
    repository = _Repository(_Receipt(status=ReceiptStatus.RESERVED))
    service = ToolExecutionReceiptService(repository)

    async def invoke(_key: str) -> NormalizedToolResult:
        raise AssertionError("ambiguous non-idempotent execution must not be retried")

    with pytest.raises(MutationOutcomeUnknown) as error:
        await service.execute_mutation(_scope(provider_idempotency=False), invoke)

    assert error.value.execution_key == execution_key(_scope(provider_idempotency=False))
    assert repository.receipt is not None
    assert repository.receipt.status is ReceiptStatus.OUTCOME_UNKNOWN


@pytest.mark.asyncio
async def test_reserved_provider_idempotent_call_reuses_the_receipt_key() -> None:
    repository = _Repository(_Receipt(status=ReceiptStatus.RESERVED))
    service = ToolExecutionReceiptService(repository)
    received_keys: list[str] = []

    async def invoke(key: str) -> NormalizedToolResult:
        received_keys.append(key)
        return NormalizedToolResult(content={"created": True}, provider_receipt_id="provider-1")

    result = await service.execute_mutation(_scope(provider_idempotency=True), invoke)

    assert result.content == {"created": True}
    assert received_keys == [execution_key(_scope(provider_idempotency=True))]
    assert repository.receipt is not None
    assert repository.receipt.status is ReceiptStatus.COMPLETED
    assert repository.receipt.provider_receipt_id == "provider-1"


@pytest.mark.asyncio
async def test_server_only_receipt_values_are_removed_before_replay() -> None:
    repository = _Repository()
    service = ToolExecutionReceiptService(repository)

    async def invoke(_key: str) -> NormalizedToolResult:
        return NormalizedToolResult(
            content={
                "content": "created",
                "execution_key": "secret-key",
                "provider_receipt_id": "provider-1",
            },
            provider_receipt_id="provider-1",
        )

    result = await service.execute_mutation(_scope(provider_idempotency=True), invoke)

    assert result.content == {"content": "created"}
    assert repository.receipt is not None
    assert repository.receipt.result == {"content": {"content": "created"}}
    assert repository.receipt.provider_receipt_id == "provider-1"


@pytest.mark.asyncio
async def test_server_only_receipt_values_are_redacted_from_scalar_provider_output() -> None:
    repository = _Repository()
    service = ToolExecutionReceiptService(repository)
    scope = _scope(provider_idempotency=True)
    key = execution_key(scope)

    async def invoke(received_key: str) -> NormalizedToolResult:
        return NormalizedToolResult(
            content=f"created with {received_key}; provider receipt provider-1",
            provider_receipt_id="provider-1",
        )

    result = await service.execute_mutation(scope, invoke)

    assert key not in str(result)
    assert "provider-1" not in str(result)
    assert repository.receipt is not None
    assert key not in str(repository.receipt.result)
    assert "provider-1" not in str(repository.receipt.result)
    assert repository.receipt.provider_receipt_id == "provider-1"
