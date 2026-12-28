"""What a client may read about a generation, and what it must never be shown."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.models.generation import (
    APPROVAL_PAUSE_REASON,
    DEVICE_PAUSE_REASON,
    REVIEW_BLOCK_REASON,
    GenerationStatus,
)
from app.schemas.generation import GenerationSnapshot, PendingAction
from app.schemas.message import GenerationSnapshotResponse

_NOW = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)


def _row(status: GenerationStatus, **overrides):
    values = {
        "id": uuid4(),
        "logical_turn_id": "turn",
        "conversation_id": uuid4(),
        "status": status,
        "version": 3,
        "execution_epoch": 0,
        "continuation_id": None,
        "continuation_available": False,
        "continuation_block_reason": None,
        "assistant_message_id": None,
        "terminal_reason": None,
        "updated_at": _NOW,
        "submission_key": "send-intent-0001",
        "submission_digest": "d" * 64,
        "reserved_reply_id": uuid4(),
    }
    return SimpleNamespace(**{**values, **overrides})


def _work(**overrides):
    values = {
        "lease_token": None,
        "lease_expires_at": None,
        "pending_decision": "ciphertext",
        "options": {"persona": "private"},
    }
    return SimpleNamespace(**{**values, **overrides})


@pytest.mark.parametrize(
    ("status", "block_reason", "leased", "phase"),
    [
        (GenerationStatus.STARTING, None, False, "queued"),
        (GenerationStatus.CONTINUING, None, False, "queued"),
        # A resume was accepted, or a worker was lost: nobody is running it now.
        (GenerationStatus.RUNNING, None, False, "queued"),
        (GenerationStatus.RUNNING, None, True, "working"),
        (GenerationStatus.STOP_REQUESTED, None, True, "working"),
        (GenerationStatus.CONTINUABLE, APPROVAL_PAUSE_REASON, False, "waiting_for_approval"),
        (GenerationStatus.CONTINUABLE, DEVICE_PAUSE_REASON, False, "waiting_for_device"),
        (GenerationStatus.CONTINUABLE, None, False, "waiting_to_continue"),
        (GenerationStatus.COMPLETED_PARTIAL, REVIEW_BLOCK_REASON, False, "needs_review"),
        (GenerationStatus.STOPPED, REVIEW_BLOCK_REASON, False, "needs_review"),
        (GenerationStatus.COMPLETED, None, False, "finished"),
        (GenerationStatus.FAILED, None, False, "finished"),
    ],
)
def test_the_phase_comes_from_stored_facts(status, block_reason, leased, phase):
    work = _work(
        lease_token=uuid4() if leased else None,
        lease_expires_at=_NOW + timedelta(seconds=30) if leased else None,
    )

    snapshot = GenerationSnapshot.from_row(
        _row(status, continuation_block_reason=block_reason), work=work, now=_NOW
    )

    assert snapshot.phase == phase


def test_an_expired_lease_is_not_a_running_worker():
    work = _work(lease_token=uuid4(), lease_expires_at=_NOW - timedelta(seconds=1))

    snapshot = GenerationSnapshot.from_row(_row(GenerationStatus.RUNNING), work=work, now=_NOW)

    assert snapshot.phase == "queued"


def test_a_foreground_row_reads_as_interactive_and_working():
    row = _row(GenerationStatus.RUNNING, submission_key=None)

    snapshot = GenerationSnapshot.from_row(row)

    assert snapshot.execution_mode == "interactive"
    assert snapshot.phase == "working"


def test_the_response_publishes_only_named_fields():
    snapshot = GenerationSnapshot.from_row(
        _row(GenerationStatus.CONTINUABLE, continuation_block_reason=APPROVAL_PAUSE_REASON),
        work=_work(lease_token=uuid4(), lease_expires_at=_NOW),
        pending_action=PendingAction(kind="approval", interrupt_id="i-1", interrupt_ids=["i-1"]),
        now=_NOW,
    )

    body = GenerationSnapshotResponse(**snapshot.model_dump()).model_dump(
        by_alias=True, mode="json"
    )

    assert body["executionMode"] == "background"
    assert body["phase"] == "waiting_for_approval"
    assert body["pendingAction"]["interruptId"] == "i-1"
    assert body["updatedAt"].startswith("2026-12-28T12:00:00")
    private = {"submissionKey", "submissionDigest", "reservedReplyId", "leaseToken", "options"}
    assert not private & set(body)
    assert "ciphertext" not in str(body) and "private" not in str(body)


def test_a_command_result_recorded_before_these_fields_still_replays():
    recorded = {
        "generation_id": str(uuid4()),
        "logical_turn_id": "turn",
        "conversation_id": str(uuid4()),
        "status": "stop_requested",
        "version": 2,
        "execution_epoch": 0,
    }

    snapshot = GenerationSnapshot.model_validate(recorded)

    assert snapshot.execution_mode == "interactive"
    assert snapshot.pending_action is None
