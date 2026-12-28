"""The authoritative lifecycle of one assistant generation.

A turn used to be identified by the message it produced, which is why Stop was
unreliable: the message ID exists only after the answer does, so there was
nothing to cancel during the part of the turn that takes the longest. This
table owns identity instead. It is created before the first model call and
outlives every worker that touches it.

Three properties are database guarantees rather than application checks,
because the operations they protect run concurrently across workers:

* ``version`` is the compare-and-set fence. Every transition is one
  ``UPDATE ... WHERE version = :expected``, so two Continues racing on the same
  paused turn produce exactly one epoch increment.
* one active lifecycle per conversation, enforced by a partial unique index
  over :data:`ACTIVE_STATUSES`. ``continuable`` is deliberately outside that
  set: a paused turn holds no worker and must not block the next question.
* one row per ``(generation_id, idempotency_key)`` in
  :class:`GenerationCommand`, so a command that arrives twice returns its own
  recorded result. A single "last command" column cannot: Stop completes
  against epoch 0, Continue overwrites the column, and a delayed retry of the
  Stop is no longer recognisable — so it cancels epoch 1 instead.
"""

import enum
import uuid

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy import Enum as SQLEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID

from app.models.base import Base
from app.models.enums import enum_values

__all__ = [
    "ACTIVE_STATUSES",
    "APPROVAL_PAUSE_REASON",
    "CONTINUABLE_STATUSES",
    "DEVICE_PAUSE_REASON",
    "REVIEW_BLOCK_REASON",
    "TERMINAL_STATUSES",
    "WORKING_STATUSES",
    "Generation",
    "GenerationCommand",
    "GenerationCommandAction",
    "GenerationStatus",
    "GenerationWork",
    "WorkOperation",
]


#: Why a generation that holds no worker cannot simply be continued. Stored in
#: ``continuation_block_reason``; the first two are answered by a resume and the
#: third by nobody, because the effect it reports may already have happened.
APPROVAL_PAUSE_REASON = "tool_approval_required"
DEVICE_PAUSE_REASON = "device_unavailable"
REVIEW_BLOCK_REASON = "mutation_outcome_unknown"
#: Why a background job waits when it can be continued. Never a block reason.
BUDGET_PAUSE_REASON = "execution_budget_exhausted"


class GenerationStatus(str, enum.Enum):
    """Where one generation stands. The only authority on that question."""

    STARTING = "starting"
    RUNNING = "running"
    FINALIZING_AFTER_LIMIT = "finalizing_after_limit"
    CONTINUABLE = "continuable"
    CONTINUING = "continuing"
    STOP_REQUESTED = "stop_requested"
    STOPPED = "stopped"
    COMPLETED = "completed"
    COMPLETED_PARTIAL = "completed_partial"
    FAILED = "failed"


class GenerationCommandAction(str, enum.Enum):
    """The commands a client may issue against a generation."""

    STOP = "stop"
    CONTINUE = "continue"
    #: An approval or device decision on a background generation.
    RESUME = "resume"


#: A worker is doing work, or is being asked to stop doing it. The partial
#: unique index is built from exactly this set, so adding a status here changes
#: what "one turn at a time" means.
ACTIVE_STATUSES = frozenset(
    {
        GenerationStatus.STARTING,
        GenerationStatus.RUNNING,
        GenerationStatus.FINALIZING_AFTER_LIMIT,
        GenerationStatus.CONTINUING,
        GenerationStatus.STOP_REQUESTED,
    }
)

#: An owner may still change something. ``stop_requested`` is missing on purpose:
#: from there the only thing left to do is settle.
WORKING_STATUSES = frozenset(
    {GenerationStatus.RUNNING, GenerationStatus.FINALIZING_AFTER_LIMIT}
)

#: Nothing further happens on its own. Some of these can still be continued.
TERMINAL_STATUSES = frozenset(
    {
        GenerationStatus.STOPPED,
        GenerationStatus.COMPLETED,
        GenerationStatus.COMPLETED_PARTIAL,
        GenerationStatus.FAILED,
    }
)

#: A Continue may be accepted from here, subject to ``continuation_available``.
#: ``stopped`` appears in both this and :data:`TERMINAL_STATUSES` on purpose:
#: Stop ends an epoch, and whether it ended the turn is a separate decision.
CONTINUABLE_STATUSES = frozenset(
    {
        GenerationStatus.CONTINUABLE,
        GenerationStatus.STOPPED,
    }
)

_ACTIVE_STATUS_SQL = ", ".join(
    f"'{status.value}'" for status in sorted(ACTIVE_STATUSES, key=lambda item: item.value)
)


class Generation(Base):
    """One assistant generation, across however many epochs it takes."""

    __tablename__ = "generations"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime(timezone=True), default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=func.now(), onupdate=func.now(), nullable=False
    )
    terminal_at = Column(DateTime(timezone=True), nullable=True)

    # --- identity --------------------------------------------------------
    # ``logical_turn_id`` survives Continue; ``id`` does too. What increments
    # is ``execution_epoch``. Declared as a unique *index* rather than
    # ``unique=True``: autogenerate distinguishes a UNIQUE constraint from a
    # unique index, and the mismatch reads as schema drift forever.
    logical_turn_id = Column(String(160), nullable=False)
    checkpoint_thread_id = Column(String(320), nullable=False)

    # --- producer --------------------------------------------------------
    # ``hostname:pid:started_at`` for the worker streaming this turn, so a
    # later process can tell an abandoned turn from a live one. The partial
    # unique index below admits one active row per conversation, so a row left
    # active by a dead worker blocks that conversation until something
    # terminalizes it, and nothing else recorded identifies the producer:
    # ``build_sha`` is shared by every worker of a build, and the worker count
    # belongs to the launch command rather than to any setting.
    #
    # Nullable on purpose. Rows written before this column existed name no
    # producer, and the reaper reads those as unknown rather than as dead.
    producer_token = Column(String(255), nullable=True)

    # --- owners ----------------------------------------------------------
    # Every read is filtered by both. A generation is not addressable by id
    # alone; that would let one user probe another's conversations.
    # No single-column index: ``ix_generations_owner_status`` leads with it.
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    conversation_id = Column(
        UUID(as_uuid=True), ForeignKey("conversations.id"), nullable=False, index=True
    )

    # --- lifecycle -------------------------------------------------------
    status = Column(
        SQLEnum(
            GenerationStatus,
            name="generation_status",
            create_type=True,
            values_callable=enum_values,
        ),
        nullable=False,
    )
    version = Column(Integer, nullable=False, default=1, server_default=text("1"))
    execution_epoch = Column(Integer, nullable=False, default=0, server_default=text("0"))
    active_agent_id = Column(String(160), nullable=True)
    terminal_reason = Column(String(128), nullable=True)

    # --- carried accounting ----------------------------------------------
    # Both are bounded JSON snapshots, not transcripts. ``research_accounting``
    # lives here because a Continue may be served by a different worker than
    # the epoch it continues, and an in-process budget would look to that
    # worker exactly like a fresh turn with a full quota.
    execution_budget = Column(JSONB, nullable=True)
    research_accounting = Column(JSONB, nullable=True)

    # --- continuation ----------------------------------------------------
    # The continuation ID is opaque and single-use: it is what a client
    # presents to continue, and rotating it is what makes a consumed
    # continuation unusable without consulting the status alone.
    # ``SET NULL``, not the default: a generation row is bookkeeping *about* a
    # turn and must not be able to veto deletion of the message the turn
    # produced. ``CASCADE`` would take the opposite wrong turn and destroy the
    # lifecycle history. Same choice, for the same reason, as
    # ``model_usage_events.request_message_id``.
    assistant_message_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "messages.id",
            name="fk_generations_assistant_message",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    continuation_id = Column(UUID(as_uuid=True), nullable=True)
    continuation_available = Column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    continuation_block_reason = Column(String(128), nullable=True)

    # --- background submission -------------------------------------------
    # All three are NULL on a foreground turn, and a non-null ``submission_key``
    # is what makes a turn background work. The digest is what tells a repeat of
    # the same send from a different send that reused its key.
    submission_key = Column(String(160), nullable=True)
    submission_digest = Column(String(64), nullable=True)
    # The id the answer will be saved under, reserved at acceptance so a second
    # worker publishes the same message rather than another one. Kept apart from
    # ``assistant_message_id``, which references a row that does not exist yet.
    reserved_reply_id = Column(UUID(as_uuid=True), nullable=True)

    __table_args__ = (
        Index("uq_generations_logical_turn_id", "logical_turn_id", unique=True),
        # One turn in flight per conversation. ``continuable`` is excluded, so a
        # paused turn does not block the next question while it waits.
        Index(
            "uq_generations_active_per_conversation",
            "conversation_id",
            unique=True,
            postgresql_where=text(f"status IN ({_ACTIVE_STATUS_SQL})"),
        ),
        Index("ix_generations_owner_status", "user_id", "status"),
        Index("ix_generations_checkpoint_thread", "checkpoint_thread_id"),
        Index("ix_generations_continuation_id", "continuation_id"),
        # Serves the ``SET NULL`` when an assistant message is deleted.
        Index("ix_generations_assistant_message_id", "assistant_message_id"),
        # One accepted send per key. Partial, so foreground rows never compete.
        Index(
            "uq_generation_submission",
            "user_id",
            "conversation_id",
            "submission_key",
            unique=True,
            postgresql_where=text("submission_key IS NOT NULL"),
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<Generation(id={self.id}, turn='{self.logical_turn_id}', "
            f"status={self.status.value if self.status else None}, "
            f"epoch={self.execution_epoch}, version={self.version})>"
        )


class GenerationCommand(Base):
    """One Stop or Continue, recorded with the fence it was issued against.

    The ledger is the idempotency mechanism, not a log of one. A caller claims
    a command by inserting; the unique index decides the winner, and the loser
    reads the recorded result instead of acting. ``fence`` is the lifecycle
    version the client believed it was addressing, which is what lets a delayed
    replay be refused as stale rather than applied to a later epoch.
    """

    __tablename__ = "generation_commands"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime(timezone=True), default=func.now(), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    generation_id = Column(
        UUID(as_uuid=True),
        ForeignKey("generations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    idempotency_key = Column(String(160), nullable=False)
    action = Column(
        SQLEnum(
            GenerationCommandAction,
            name="generation_command_action",
            create_type=True,
            values_callable=enum_values,
        ),
        nullable=False,
    )
    fence = Column(Integer, nullable=False)
    # What the command asked for, hashed. A key repeated with other content is a
    # conflict, not a replay. NULL on commands whose key already names the ask.
    request_fingerprint = Column(String(64), nullable=True)
    result = Column(JSONB, nullable=True)

    __table_args__ = (
        Index(
            "uq_generation_commands_key",
            "generation_id",
            "idempotency_key",
            unique=True,
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<GenerationCommand(generation={self.generation_id}, "
            f"action={self.action.value if self.action else None}, fence={self.fence})>"
        )


class WorkOperation(str, enum.Enum):
    """What the next claim of a background generation has to do."""

    START = "start"
    RESUME = "resume"
    CONTINUE = "continue"


_WORK_OPERATIONS_SQL = ", ".join(f"'{operation.value}'" for operation in WorkOperation)


class GenerationWork(Base):
    """The delivery and ownership half of one background generation.

    Its own table because none of it is lifecycle: a foreground turn has no
    lease and nothing to dispatch, and a renewal every few seconds must not
    touch the row whose ``version`` fences client commands.

    ``next_dispatch_at`` is the scheduling intent, committed with the acceptance
    that created it. A lost publish, a lost message and an unavailable broker all
    leave it due, so the recovery scan finds the job again. NULL means parked:
    waiting on a person, a device, or nothing because the turn is over.
    """

    __tablename__ = "generation_work"

    generation_id = Column(
        UUID(as_uuid=True),
        ForeignKey("generations.id", ondelete="CASCADE"),
        primary_key=True,
    )
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    # --- what to run -----------------------------------------------------
    operation = Column(
        String(16),
        nullable=False,
        default=WorkOperation.START.value,
        server_default=WorkOperation.START.value,
    )
    options = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    attachments = Column(JSONB, nullable=True)
    # A comparison value, never a foreign key: a parked job must not be able to
    # veto deleting the message it was accepted after.
    expected_head_message_id = Column(UUID(as_uuid=True), nullable=True)

    # --- what it is waiting for ------------------------------------------
    pause_reason = Column(String(128), nullable=True)
    interrupt_id = Column(String(255), nullable=True)
    pending_interrupt_ids = Column(JSONB, nullable=True)
    pending_checkpoint_id = Column(String(255), nullable=True)
    # Ciphertext, and only between acceptance and the checkpoint consuming it.
    pending_decision = Column(Text, nullable=True)

    # --- who may run it --------------------------------------------------
    lease_token = Column(UUID(as_uuid=True), nullable=True)
    lease_expires_at = Column(DateTime(timezone=True), nullable=True)
    next_dispatch_at = Column(DateTime(timezone=True), nullable=True)
    recovery_count = Column(Integer, nullable=False, default=0, server_default=text("0"))
    deadline_at = Column(DateTime(timezone=True), nullable=True)
    usage_counters = Column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )

    __table_args__ = (
        CheckConstraint(
            f"operation IN ({_WORK_OPERATIONS_SQL})", name="ck_generation_work_operation"
        ),
        CheckConstraint(
            "(lease_token IS NULL) = (lease_expires_at IS NULL)",
            name="ck_generation_work_lease_fields_together",
        ),
        Index(
            "ix_generation_work_due",
            "next_dispatch_at",
            postgresql_where=text("next_dispatch_at IS NOT NULL"),
        ),
    )

    def __repr__(self) -> str:
        return f"<GenerationWork(generation={self.generation_id}, operation={self.operation})>"
