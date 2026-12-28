"""Commands and snapshots for the generation lifecycle.

:class:`GenerationSnapshot` is the one shape every transport returns — internal
SSE, AI SDK v6, the client-backend proxy and the JSON status endpoint all
project this and nothing else. What it deliberately omits is as much of the
contract as what it carries: a checkpoint thread id is a resume handle, and a
budget or research-accounting blob is server bookkeeping. Neither belongs in a
response a client can read.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.generation import (
    APPROVAL_PAUSE_REASON,
    DEVICE_PAUSE_REASON,
    REVIEW_BLOCK_REASON,
    TERMINAL_STATUSES,
    GenerationCommandAction,
    GenerationStatus,
    WorkOperation,
)

__all__ = [
    "BackgroundJob",
    "BackgroundLease",
    "CommandClaim",
    "ContinuationLease",
    "ContinueGenerationCommand",
    "CreateGeneration",
    "GenerationSnapshot",
    "MarkCompleted",
    "MarkContinuable",
    "MarkStopped",
    "PendingAction",
    "StopGenerationCommand",
]


def _require_text(value: str, field: str) -> str:
    cleaned = " ".join(str(value or "").split())
    if not cleaned:
        raise ValueError(f"{field} must not be blank")
    return cleaned


ExecutionMode = Literal["interactive", "background"]
GenerationPhase = Literal[
    "queued",
    "working",
    "waiting_for_approval",
    "waiting_for_device",
    "waiting_to_continue",
    "needs_review",
    "finished",
]

_PAUSE_PHASES: dict[str | None, GenerationPhase] = {
    APPROVAL_PAUSE_REASON: "waiting_for_approval",
    DEVICE_PAUSE_REASON: "waiting_for_device",
}


class PendingAction(BaseModel):
    """What a parked generation is waiting for a person to do, redacted.

    An interrupt reference and tool names only. The arguments are in the saved
    approval message, which history already serves to the owner.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["approval", "device", "continue"]
    interrupt_id: str | None = None
    interrupt_ids: list[str] = Field(default_factory=list)
    tool_names: list[str] = Field(default_factory=list)
    device_id: UUID | None = None
    expires_at: datetime | None = None


def _lease_is_live(work: Any, now: datetime | None) -> bool:
    expires_at = getattr(work, "lease_expires_at", None)
    return expires_at is not None and expires_at > (now or datetime.now(UTC))


def background_phase(
    status: GenerationStatus, block_reason: str | None, *, leased: bool
) -> GenerationPhase:
    """Read the phase off stored facts. A missing socket is never one of them."""
    if status in TERMINAL_STATUSES:
        return "needs_review" if block_reason == REVIEW_BLOCK_REASON else "finished"
    if status is GenerationStatus.CONTINUABLE:
        return _PAUSE_PHASES.get(block_reason, "waiting_to_continue")
    return "working" if leased else "queued"


def _phase(row: Any, work: Any, *, background: bool, now: datetime | None) -> GenerationPhase:
    """An interactive turn has no lease, and no phase for a review."""
    phase = background_phase(
        row.status,
        getattr(row, "continuation_block_reason", None),
        leased=not background or _lease_is_live(work, now),
    )
    return "finished" if phase == "needs_review" and not background else phase


class GenerationSnapshot(BaseModel):
    """The public state of one generation. Immutable by construction."""

    model_config = ConfigDict(frozen=True)

    generation_id: UUID
    logical_turn_id: str
    conversation_id: UUID
    status: GenerationStatus
    version: int
    execution_epoch: int
    continuation_id: UUID | None = None
    continuation_available: bool = False
    continuation_block_reason: str | None = None
    assistant_message_id: UUID | None = None
    terminal_reason: str | None = None
    # Defaulted, because command results recorded before these fields existed
    # are replayed through this model.
    execution_mode: ExecutionMode = "interactive"
    phase: GenerationPhase | None = None
    updated_at: datetime | None = None
    pending_action: PendingAction | None = None

    @classmethod
    def from_row(
        cls,
        row: Any,
        *,
        work: Any = None,
        pending_action: PendingAction | None = None,
        now: datetime | None = None,
    ) -> GenerationSnapshot:
        """Project a ``Generation`` row, naming every field that crosses over.

        Written out rather than derived from the model so that adding a column
        does not silently start publishing it. ``work`` contributes one derived
        word, whether a worker holds the job, and none of its columns.
        """
        background = getattr(row, "submission_key", None) is not None
        return cls(
            generation_id=row.id,
            logical_turn_id=row.logical_turn_id,
            conversation_id=row.conversation_id,
            status=row.status,
            version=row.version,
            execution_epoch=row.execution_epoch,
            continuation_id=row.continuation_id,
            continuation_available=bool(row.continuation_available),
            continuation_block_reason=row.continuation_block_reason,
            assistant_message_id=row.assistant_message_id,
            terminal_reason=row.terminal_reason,
            execution_mode="background" if background else "interactive",
            phase=_phase(row, work, background=background, now=now),
            updated_at=getattr(row, "updated_at", None),
            pending_action=pending_action,
        )


class BackgroundLease(BaseModel):
    """The right to run one background job. Internal: never sent to a client."""

    model_config = ConfigDict(frozen=True)

    generation_id: UUID
    token: UUID
    epoch: int


class TurnUsage(BaseModel):
    """What a background turn has spent, and what it may spend in all its epochs."""

    model_config = ConfigDict(frozen=True)

    model_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    epoch_model_calls: int = Field(default=0, ge=0)
    epoch_tool_calls: int = Field(default=0, ge=0)
    #: Fixed when the turn is accepted. Continue does not raise them.
    max_model_calls: int = Field(ge=1)
    max_tool_calls: int = Field(ge=0)
    #: What this operation has used of its time, once its worker handed it back.
    active_seconds: float = Field(default=0, ge=0)

    @property
    def model_calls_left(self) -> int:
        return max(0, self.max_model_calls - self.model_calls)

    @property
    def tool_calls_left(self) -> int:
        return max(0, self.max_tool_calls - self.tool_calls)

    @property
    def depleted(self) -> bool:
        """Whether another epoch could do no more than write the same answer again."""
        return self.model_calls_left < 2 or self.tool_calls_left < 1

    def spend(self, model_calls: int, tool_calls: int, *, keep: int = 0) -> TurnUsage | None:
        """The usage after this charge, or ``None`` when there is no room for it."""
        if model_calls and self.model_calls_left - model_calls < keep:
            return None
        if self.tool_calls_left < tool_calls:
            return None
        return self.model_copy(
            update={
                "model_calls": self.model_calls + model_calls,
                "tool_calls": self.tool_calls + tool_calls,
                "epoch_model_calls": self.epoch_model_calls + model_calls,
                "epoch_tool_calls": self.epoch_tool_calls + tool_calls,
            }
        )

    def next_epoch(self) -> TurnUsage:
        return self.model_copy(update={"epoch_model_calls": 0, "epoch_tool_calls": 0})


class BackgroundJob(BaseModel):
    """What the owner of a lease has to run."""

    model_config = ConfigDict(frozen=True)

    lease: BackgroundLease
    user_id: UUID
    conversation_id: UUID
    logical_turn_id: str
    checkpoint_thread_id: str
    reserved_reply_id: UUID
    operation: WorkOperation
    options: dict[str, Any] = Field(default_factory=dict)
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    recovery_count: int = 0
    active_agent_id: str | None = None
    research_accounting: dict[str, Any] | None = None
    #: Ciphertext of the answer to the pause this operation resumes from.
    pending_decision: str | None = Field(default=None, repr=False)
    usage: TurnUsage

    @classmethod
    def from_rows(cls, lease: BackgroundLease, generation: Any, work: Any) -> BackgroundJob:
        return cls(
            lease=lease,
            user_id=generation.user_id,
            conversation_id=generation.conversation_id,
            logical_turn_id=generation.logical_turn_id,
            checkpoint_thread_id=generation.checkpoint_thread_id,
            reserved_reply_id=generation.reserved_reply_id,
            operation=WorkOperation(work.operation),
            options=dict(work.options or {}),
            attachments=list(work.attachments or []),
            recovery_count=work.recovery_count,
            active_agent_id=generation.active_agent_id,
            research_accounting=generation.research_accounting,
            pending_decision=work.pending_decision,
            usage=TurnUsage.model_validate(work.usage_counters),
        )


class CreateGeneration(BaseModel):
    """Everything needed before the first model call of a new turn."""

    conversation_id: UUID
    user_id: UUID
    logical_turn_id: str = Field(min_length=1, max_length=160)
    checkpoint_thread_id: str = Field(min_length=1, max_length=320)
    active_agent_id: str | None = Field(default=None, max_length=160)

    @field_validator("logical_turn_id", "checkpoint_thread_id")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        # ``min_length`` counts whitespace, and the logical turn is the table's
        # unique key: a row of spaces would claim the turn and never match again.
        return _require_text(value, "identity")


class StopGenerationCommand(BaseModel):
    """Stop one generation, fenced against the version the client last saw."""

    generation_id: UUID
    conversation_id: UUID
    user_id: UUID
    idempotency_key: str = Field(min_length=8, max_length=160)
    # R5: without a fence, a delayed replay of a Stop issued against epoch 0
    # cancels whatever epoch is running when it arrives.
    expected_version: int = Field(ge=1)


class ContinueGenerationCommand(BaseModel):
    """Continue a paused or stopped generation from its exact checkpoint."""

    generation_id: UUID
    continuation_id: UUID
    conversation_id: UUID
    user_id: UUID
    idempotency_key: str = Field(min_length=8, max_length=160)
    expected_version: int = Field(ge=1)
    inline_rich_response_v1: bool = False


class CommandClaim(BaseModel):
    """Whether this caller owns a command, or is replaying someone else's.

    ``claimed`` is the whole point. A caller that claimed the command must
    execute it and then record its result; a caller that did not must return
    ``result`` unchanged and do nothing else — that is what makes a retried
    Stop return "stopped" rather than stopping something new.
    """

    model_config = ConfigDict(frozen=True)

    claimed: bool
    action: GenerationCommandAction
    fence: int
    result: dict[str, Any] | None = None


class MarkContinuable(BaseModel):
    """A validated partial answer is persisted and the turn may be continued.

    ``research_accounting`` is carried here, not left in process memory: the
    Continue may be served by a different worker, and an absent budget looks to
    that worker exactly like a fresh turn with a full quota.

    ``execution_epoch`` is the epoch the *graph* paused in. The graph is the
    source of truth for it and rolls epochs the row never sees, so the row
    records it here; ``prepare_continue`` then leases from the epoch the
    checkpoint is really in. ``None`` leaves the row's epoch as it is.
    """

    generation_id: UUID
    conversation_id: UUID
    user_id: UUID
    expected_version: int = Field(ge=1)
    assistant_message_id: UUID
    research_accounting: dict[str, Any] | None = None
    execution_budget: dict[str, Any] | None = None
    execution_epoch: int | None = Field(default=None, ge=0)
    continuation_block_reason: str | None = Field(default=None, max_length=128)


class MarkStopped(BaseModel):
    """The worker actually stopped, and says whether the turn can resume."""

    generation_id: UUID
    conversation_id: UUID
    user_id: UUID
    expected_version: int = Field(ge=1)
    assistant_message_id: UUID | None = None
    continuation_available: bool = False
    continuation_id: UUID | None = None
    continuation_block_reason: str | None = Field(default=None, max_length=128)
    terminal_reason: str | None = Field(default=None, max_length=128)


class MarkCompleted(BaseModel):
    """The answer finished on its own. Nothing here is continuable."""

    generation_id: UUID
    conversation_id: UUID
    user_id: UUID
    expected_version: int = Field(ge=1)
    assistant_message_id: UUID | None = None
    partial: bool = False
    terminal_reason: str | None = Field(default=None, max_length=128)


class ContinuationLease(BaseModel):
    """Permission to run one more epoch, and what it must run with.

    Internal, unlike :class:`GenerationSnapshot`: it carries the checkpoint
    thread and the carried accounting because the caller is the worker that
    resumes the graph, not a client.

    Two epochs are named, and confusing them breaks Continue silently:

    * ``execution_epoch`` is the one now leased — the row has already been
      advanced to it.
    * ``paused_epoch`` is the one the *graph* is still sitting in. The pause
      node fences the resume against its own state and advances the epoch
      itself, so the value sent back into the graph is this one. Passing the
      leased epoch instead is refused as stale, and the refusal looks exactly
      like a legitimately expired continuation. It equals the graph's epoch
      only because ``mark_continuable`` records the graph's epoch on the row:
      the graph also rolls epochs on its own, which the row never sees.
    """

    model_config = ConfigDict(frozen=True)

    snapshot: GenerationSnapshot
    execution_epoch: int
    paused_epoch: int
    checkpoint_thread_id: str
    active_agent_id: str | None = None
    research_accounting: dict[str, Any] | None = None
