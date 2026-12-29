"""Durable receipts for mutating tool calls.

A checkpoint is written *after* a node returns. A mutation that succeeded and
then lost the process therefore leaves no record, and the replay calls the
provider again — a second charge, a second message sent, a second row created.
A receipt closes that gap by being reserved *before* the call and completed in
the same breath as the effect.

What a receipt cannot do is invent exactly-once behavior a provider does not
offer. A reserved receipt with no completion means the outcome is genuinely
unknown, and saying so is the only honest answer: retrying would risk a
duplicate, and reporting failure would risk denying an effect that happened.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from app.models.tool_execution_receipt import ReceiptStatus
from app.services.tool_execution_receipt_service import (
    MutationExecutionScope,
    MutationNotAdmitted,
    MutationOutcomeUnknown,
    MutationRejected,
    NormalizedToolResult,
    ReceiptRecord,
    ToolExecutionReceiptService,
    execution_key,
    operation_digest,
)
from tests.receipt_doubles import InMemoryReceipts

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
CONVERSATION_ID = UUID("22222222-2222-2222-2222-222222222222")
OTHER_USER_ID = UUID("33333333-3333-3333-3333-333333333333")


def _scope(**overrides) -> MutationExecutionScope:
    payload = {
        "thread_id": "routing-v2:conversation-1:turn-1",
        "dispatch_id": "d1",
        "task_id": "w1",
        "tool_call_id": "call-1",
        "tool_id": "mcp::write",
        "user_id": USER_ID,
        "conversation_id": CONVERSATION_ID,
        "turn_id": "turn-1",
        "provider_idempotency": False,
        "operation_digest": operation_digest(tool_id="mcp::write", arguments={"n": 1}),
    }
    payload.update(overrides)
    return MutationExecutionScope(**payload)


class FakeReceiptRepository:
    """In-memory stand-in with the same compare-and-set contract as SQL."""

    def __init__(self):
        self.status: ReceiptStatus | None = None
        self.error_code: str | None = None
        self.completed_result: dict | None = None
        self.provider_receipt_id: str | None = None
        self.reserved: list[str] = []
        self.completed: list[tuple[str, dict | None]] = []
        self.failed: list[tuple[str, str]] = []
        self.unknown: list[str] = []
        self.owner_user_id: UUID = USER_ID
        self.owner_conversation_id: UUID = CONVERSATION_ID
        self.transition_scopes: list[MutationExecutionScope] = []

    def _owns(self, scope: MutationExecutionScope) -> bool:
        return (scope.user_id, scope.conversation_id) == (
            self.owner_user_id,
            self.owner_conversation_id,
        )

    async def areserve(self, *, scope: MutationExecutionScope, key: str) -> ReceiptRecord:
        if self.status is None:
            self.reserved.append(key)
            self.status = ReceiptStatus.RESERVED
            return ReceiptRecord(execution_key=key, status=ReceiptStatus.RESERVED, fresh=True)
        if not self._owns(scope):
            raise MutationNotAdmitted("not_owned")
        if self.status is ReceiptStatus.FAILED and self.error_code == "rejected_before_effect":
            self.reserved.append(key)
            self.status = ReceiptStatus.RESERVED
            return ReceiptRecord(execution_key=key, status=ReceiptStatus.RESERVED, fresh=True)
        return ReceiptRecord(
            execution_key=key,
            status=self.status,
            fresh=False,
            result=self.completed_result,
            provider_receipt_id=self.provider_receipt_id,
        )

    def _may_transition(self, scope: MutationExecutionScope) -> bool:
        # Mirrors the SQL: a transition matches only the owner's row.
        self.transition_scopes.append(scope)
        return self._owns(scope)

    async def acomplete(
        self,
        *,
        key: str,
        scope: MutationExecutionScope,
        result: dict | None,
        provider_receipt_id: str | None,
    ) -> bool:
        if not self._may_transition(scope):
            return False
        self.completed.append((key, result))
        self.status = ReceiptStatus.COMPLETED
        self.completed_result = result
        self.provider_receipt_id = provider_receipt_id
        return True

    async def afail(
        self,
        *,
        key: str,
        scope: MutationExecutionScope,
        error_code: str,
        result: dict | None = None,
    ) -> bool:
        if not self._may_transition(scope):
            return False
        self.failed.append((key, error_code))
        self.status = ReceiptStatus.FAILED
        self.error_code = error_code
        self.completed_result = result
        return True

    async def amark_outcome_unknown(self, *, key: str, scope: MutationExecutionScope) -> bool:
        if not self._may_transition(scope):
            return False
        self.unknown.append(key)
        self.status = ReceiptStatus.OUTCOME_UNKNOWN
        return True

    async def aread(self, *, scope: MutationExecutionScope, key: str) -> ReceiptRecord | None:
        if self.status is None or not self._owns(scope):
            return None
        return ReceiptRecord(execution_key=key, status=self.status, result=self.completed_result)


def _service(**overrides) -> ToolExecutionReceiptService:
    payload = {"repository": FakeReceiptRepository()}
    payload.update(overrides)
    return ToolExecutionReceiptService(**payload)


# ----------------------------------------------------------------------
# the execution key
# ----------------------------------------------------------------------


def test_execution_key_is_stable():
    scope = _scope()
    assert execution_key(scope) == execution_key(scope)
    assert len(execution_key(scope)) == 64


def test_execution_key_is_derived_only_from_call_identity():
    """Provider capability is not identity: the same call keeps the same key."""
    base = _scope()
    assert execution_key(base) == execution_key(_scope(provider_idempotency=True))
    assert execution_key(base) != execution_key(_scope(tool_call_id="call-2"))
    assert execution_key(base) != execution_key(_scope(task_id="w2"))
    assert execution_key(base) != execution_key(_scope(dispatch_id="d2"))
    assert execution_key(base) != execution_key(_scope(thread_id="routing-v2:c:other"))


def test_execution_key_separator_cannot_be_forged_from_field_content():
    """Concatenation without a reserved separator would collide."""
    left = _scope(dispatch_id="d", task_id="1:w")
    right = _scope(dispatch_id="d:1", task_id="w")
    assert execution_key(left) != execution_key(right)


def test_a_model_cannot_supply_or_read_an_execution_key():
    from pydantic import ValidationError

    assert "execution_key" not in MutationExecutionScope.model_fields
    with pytest.raises(ValidationError):
        MutationExecutionScope.model_validate({**_scope().model_dump(), "execution_key": "forged"})


# ----------------------------------------------------------------------
# the state machine
# ----------------------------------------------------------------------


async def test_a_first_call_reserves_then_completes():
    service = _service()
    invoke = AsyncMock(return_value=NormalizedToolResult(content="created"))

    result = await service.execute_mutation(_scope(), invoke)

    assert result.content == "created"
    invoke.assert_awaited_once()
    key = execution_key(_scope())
    assert service.repository.reserved == [key]
    assert service.repository.completed == [(key, {"content": "created"})]


async def test_completed_receipt_returns_recorded_result():
    service = _service()
    service.repository.status = ReceiptStatus.COMPLETED
    service.repository.completed_result = {"content": "created", "artifact_ref": "blob:1"}
    invoke = AsyncMock()

    result = await service.execute_mutation(_scope(), invoke)

    assert result.content == "created"
    assert result.artifact_ref == "blob:1"
    invoke.assert_not_awaited()


async def test_a_proven_rejection_may_be_sent_again():
    service = _service()
    service.repository.status = ReceiptStatus.FAILED
    service.repository.error_code = "rejected_before_effect"
    invoke = AsyncMock(return_value=NormalizedToolResult(content="created"))

    result = await service.execute_mutation(_scope(), invoke)

    assert result.content == "created"
    invoke.assert_awaited_once()


async def test_a_legacy_failure_is_not_proof_that_nothing_happened():
    """Older rows recorded every exception as failed, including a lost response."""
    service = _service()
    service.repository.status = ReceiptStatus.FAILED
    service.repository.error_code = "tool_execution_failed"
    invoke = AsyncMock()

    with pytest.raises(MutationOutcomeUnknown):
        await service.execute_mutation(_scope(), invoke)

    invoke.assert_not_awaited()


async def test_a_failure_the_tool_reported_is_answered_again_without_sending():
    service = _service()
    invoke = AsyncMock(return_value=NormalizedToolResult(content="exit code 1", is_error=True))

    first = await service.execute_mutation(_scope(), invoke)
    second = await service.execute_mutation(_scope(), invoke)

    assert (first.content, first.is_error) == ("exit code 1", True)
    assert (second.content, second.is_error) == ("exit code 1", True)
    invoke.assert_awaited_once()
    assert service.repository.status is ReceiptStatus.FAILED


async def test_reserved_non_idempotent_call_becomes_unknown():
    service = _service()
    service.repository.status = ReceiptStatus.RESERVED
    invoke = AsyncMock()

    with pytest.raises(MutationOutcomeUnknown) as excinfo:
        await service.execute_mutation(_scope(provider_idempotency=False), invoke)

    invoke.assert_not_awaited()
    assert excinfo.value.execution_key == execution_key(_scope())
    assert service.repository.unknown == [execution_key(_scope())]


async def test_reserved_idempotent_call_retries_under_the_same_key():
    """Only a provider that deduplicates on our key may be called twice."""
    service = _service()
    service.repository.status = ReceiptStatus.RESERVED
    seen_keys: list[str] = []

    async def invoke(*, idempotency_key: str) -> NormalizedToolResult:
        seen_keys.append(idempotency_key)
        return NormalizedToolResult(content="created", provider_receipt_id="prov-1")

    result = await service.execute_mutation(_scope(provider_idempotency=True), invoke)

    assert seen_keys == [execution_key(_scope())]
    assert result.provider_receipt_id == "prov-1"
    assert service.repository.status is ReceiptStatus.COMPLETED


async def test_outcome_unknown_receipt_is_never_retried():
    service = _service()
    service.repository.status = ReceiptStatus.OUTCOME_UNKNOWN
    invoke = AsyncMock()

    with pytest.raises(MutationOutcomeUnknown):
        await service.execute_mutation(_scope(), invoke)

    invoke.assert_not_awaited()


async def test_an_explicit_rejection_is_recorded_as_one():
    service = _service()

    async def invoke() -> NormalizedToolResult:
        raise MutationRejected("bad arguments")

    with pytest.raises(MutationRejected, match="bad arguments"):
        await service.execute_mutation(_scope(), invoke)

    assert service.repository.failed == [(execution_key(_scope()), "rejected_before_effect")]


async def test_an_unexpected_exception_is_not_evidence_of_no_effect():
    service = _service()

    async def invoke() -> NormalizedToolResult:
        raise RuntimeError("socket closed")

    with pytest.raises(MutationOutcomeUnknown) as raised:
        await service.execute_mutation(_scope(), invoke)

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert service.repository.failed == []
    assert service.repository.unknown == [execution_key(_scope())]


async def test_an_unreachable_store_sends_nothing():
    service = _service()
    service.repository.areserve = AsyncMock(side_effect=ConnectionError("database down"))
    invoke = AsyncMock()

    with pytest.raises(MutationNotAdmitted):
        await service.execute_mutation(_scope(), invoke)

    invoke.assert_not_awaited()


async def test_an_effect_that_could_not_be_recorded_is_unknown():
    service = _service()
    service.repository.acomplete = AsyncMock(side_effect=ConnectionError("database down"))
    invoke = AsyncMock(return_value=NormalizedToolResult(content="sent"))

    with pytest.raises(MutationOutcomeUnknown):
        await service.execute_mutation(_scope(), invoke)


async def test_a_completion_that_changed_no_row_is_unknown():
    service = _service()
    service.repository.acomplete = AsyncMock(return_value=False)
    invoke = AsyncMock(return_value=NormalizedToolResult(content="sent"))

    with pytest.raises(MutationOutcomeUnknown):
        await service.execute_mutation(_scope(), invoke)


async def test_a_completion_whose_acknowledgement_was_lost_is_read_back():
    service = _service()
    committed = service.repository.acomplete

    async def commit_then_drop(**kwargs):
        await committed(**kwargs)
        raise ConnectionError("connection reset")

    service.repository.acomplete = commit_then_drop
    invoke = AsyncMock(return_value=NormalizedToolResult(content="sent"))

    assert (await service.execute_mutation(_scope(), invoke)).content == "sent"


async def test_a_cancelled_call_leaves_the_receipt_reserved():
    service = _service()

    async def invoke() -> NormalizedToolResult:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.execute_mutation(_scope(), invoke)

    assert service.repository.status is ReceiptStatus.RESERVED


async def test_control_flow_exceptions_leave_the_receipt_reserved():
    """An approval pause is not a failure and must not close the receipt."""
    from langgraph.errors import GraphBubbleUp

    service = _service()

    async def invoke() -> NormalizedToolResult:
        raise GraphBubbleUp("paused")

    with pytest.raises(GraphBubbleUp):
        await service.execute_mutation(_scope(), invoke)

    assert service.repository.failed == []
    assert service.repository.unknown == []
    assert service.repository.status is ReceiptStatus.RESERVED


@pytest.mark.parametrize("status", [ReceiptStatus.COMPLETED, ReceiptStatus.RESERVED])
async def test_a_key_held_by_another_user_sends_nothing(status):
    """Without a receipt of its own, the caller has no right to dispatch."""
    service = _service()
    service.repository.status = status
    service.repository.completed_result = {"content": "someone elses effect"}
    service.repository.owner_user_id = OTHER_USER_ID
    invoke = AsyncMock()

    with pytest.raises(MutationNotAdmitted):
        await service.execute_mutation(_scope(), invoke)

    invoke.assert_not_awaited()
    assert service.repository.status is status


# ----------------------------------------------------------------------
# what was approved
# ----------------------------------------------------------------------


def test_the_operation_digest_names_the_whole_operation():
    base = {
        "tool_id": "fs::write",
        "arguments": {"path": "a", "text": "b"},
        "device_id": "device-1",
        "tool_instance_id": "instance-1",
    }
    digest = operation_digest(**base)

    assert len(digest) == 64
    assert digest == operation_digest(**{**base, "arguments": {"text": "b", "path": "a"}})
    for change in (
        {"tool_id": "fs::delete"},
        {"arguments": {"path": "a", "text": "c"}},
        {"device_id": "device-2"},
        {"tool_instance_id": "instance-2"},
    ):
        assert digest != operation_digest(**{**base, **change})


# ----------------------------------------------------------------------
# nothing leaks
# ----------------------------------------------------------------------


def test_the_normalized_result_carries_no_key():
    assert "execution_key" not in NormalizedToolResult.model_fields
    result = NormalizedToolResult(content="created", provider_receipt_id="prov-1")
    assert "execution_key" not in result.model_dump()


def test_model_visible_payload_strips_key_and_provider_receipt():
    result = NormalizedToolResult(
        content="created", provider_receipt_id="prov-1", artifact_ref="blob:1"
    )
    payload = result.model_visible_payload()

    assert payload == {"content": "created", "artifact_ref": "blob:1"}
    assert "provider_receipt_id" not in payload


def test_receipt_keys_are_absent_from_the_streaming_and_rendering_surfaces():
    """A key or provider receipt reaching a stream is a leak, not a detail."""
    import pathlib

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    surfaces = [
        *sorted((repo_root / "app" / "services" / "event_streaming").rglob("*.py")),
        repo_root / "app" / "ai" / "tool_result_rendering.py",
    ]
    for path in surfaces:
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        assert "execution_key" not in source, path
        assert "provider_receipt" not in source, path


# ----------------------------------------------------------------------
# what a turn left open
# ----------------------------------------------------------------------


class _TurnReceipts(InMemoryReceipts):
    """Counts the reads, and may change what the next one finds."""

    def __init__(self, *, between_reads=None) -> None:
        super().__init__()
        self.reads = 0
        self._between_reads = between_reads

    async def aunresolved_in_turn(self, **query):
        rows = await super().aunresolved_in_turn(**query)
        self.reads += 1
        if self.reads == 1 and self._between_reads is not None:
            self._between_reads(self)
        return rows


async def _left_open(service) -> bool:
    scope = _scope()
    return await service.turn_has_unresolved_mutation(
        user_id=scope.user_id,
        conversation_id=scope.conversation_id,
        thread_id=scope.thread_id,
        turn_id=scope.turn_id,
    )


async def test_a_write_that_is_still_running_here_is_not_a_lost_one():
    receipts = _TurnReceipts()
    service = ToolExecutionReceiptService(repository=receipts)
    sent, answer = asyncio.Event(), asyncio.Event()

    async def invoke():
        sent.set()
        await answer.wait()
        return NormalizedToolResult(content="sent")

    write = asyncio.create_task(service.execute_mutation(_scope(), invoke))
    await sent.wait()
    assert await _left_open(service) is False
    answer.set()
    await write
    assert await _left_open(service) is False


async def test_a_reservation_no_process_is_working_on_was_lost():
    receipts = _TurnReceipts()
    await receipts.areserve(scope=_scope(), key="from-a-dead-worker")

    assert await _left_open(ToolExecutionReceiptService(repository=receipts)) is True


async def test_a_write_that_ends_while_it_is_being_looked_at_is_not_lost():
    receipts = _TurnReceipts(between_reads=lambda ledger: ledger.rows.clear())
    await receipts.areserve(scope=_scope(), key="just-finishing")

    assert await _left_open(ToolExecutionReceiptService(repository=receipts)) is False


async def test_an_adjudicated_unknown_write_is_open():
    receipts = _TurnReceipts()
    await receipts.areserve(scope=_scope(), key="k")
    await receipts.amark_outcome_unknown(key="k", scope=_scope())

    assert await _left_open(ToolExecutionReceiptService(repository=receipts)) is True
    assert receipts.reads == 1


async def test_receipts_that_cannot_be_read_count_as_open():
    class Unreadable(InMemoryReceipts):
        async def aunresolved_in_turn(self, **_):
            raise ConnectionError("database restarting")

    assert await _left_open(ToolExecutionReceiptService(repository=Unreadable())) is True
