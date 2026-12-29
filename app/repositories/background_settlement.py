"""How a background turn ends, or pauses: in one transaction, or not at all.

The answer, everything it refers to, the lifecycle change and the released lease
commit together. A worker that dies before the commit leaves the job as it was,
and its successor finds a finished checkpoint and settles it again; one that dies
after leaves nothing to do.

A write whose outcome nobody knows outranks every other ending. The conversation
then says which action to check, and offers no way to run it again.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.factories.message_factory import MessageFactory
from app.models.conversation import Conversation
from app.models.generation import (
    APPROVAL_PAUSE_REASON,
    BUDGET_PAUSE_REASON,
    DEVICE_PAUSE_REASON,
    REVIEW_BLOCK_REASON,
    Generation,
    GenerationStatus,
    GenerationWork,
)
from app.models.hitl_interrupt import HITLInterruptStatus
from app.models.message import Message
from app.models.tool_execution_receipt import UNDECIDED_RECEIPTS, ToolExecutionReceipt
from app.repositories.conversation_compaction import ConversationCompactionRepository
from app.repositories.hitl_interrupt import HITLInterruptRepository

__all__ = [
    "ApprovalRequest",
    "ContinuationOffer",
    "DeviceReconnect",
    "HeldJob",
    "TurnReply",
    "close_reply",
    "end",
    "lock_conversation_of",
    "publish",
    "release",
    "undecided_writes",
    "write_review_notice",
]

COMPLETED_REASON = "completed"
CONTINUED_REASON = "continued"
BUDGET_SPENT_REASON = "turn_budget_exhausted"

STOPPED_TEXT = "This task was stopped before it finished."
FAILED_TEXT = "This task ended before it finished."

#: What a saved reply says about a pause, and must not say once it is over.
_PAUSE_KEYS = frozenset(
    {
        "continuable",
        "interrupt",
        "next",
        "pause_reason",
        "paused",
        "pending_tool_calls",
        "waiting_for_device",
    }
)


def _nothing(_session: Session, _metadata: dict[str, Any]) -> None:
    return None


@dataclass(frozen=True)
class ApprovalRequest:
    """A pause only a person can end, and the exact interrupts they answer."""

    interrupt_id: str
    interrupt_ids: Sequence[str]
    #: Columns of the ``hitl_interrupts`` row, beside the ids it is stored under.
    record: Mapping[str, Any]


@dataclass(frozen=True)
class ContinuationOffer:
    """A validated partial that ran out of budget, and where the graph paused."""

    #: The graph's epoch, not the row's: it advances on its own as well.
    execution_epoch: int
    execution_budget: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class DeviceReconnect:
    """A wait for the user's device, and the interrupts its return answers."""

    interrupt_ids: Sequence[str]


@dataclass(frozen=True)
class TurnReply:
    """What one run of the graph has to say, ready to be saved."""

    content: str
    metadata: dict[str, Any]
    active_agent_id: str | None = None
    checkpoint_id: str | None = None
    pause: ApprovalRequest | ContinuationOffer | DeviceReconnect | None = None
    #: The budget that cut this answer short, when going on is not possible.
    spent_budget: Mapping[str, Any] | None = None
    #: What the turn has searched for, for the process that goes on with it.
    research_accounting: Mapping[str, Any] | None = None
    #: Writes the rows this answer refers to, and may complete the metadata.
    #: Runs inside the settlement, once the job is known to be this worker's.
    attach: Callable[[Session, dict[str, Any]], None] = field(default=_nothing)


@dataclass(frozen=True)
class HeldJob:
    """Both rows of one job, locked, and the database's clock after locking."""

    generation: Generation
    work: GenerationWork
    now: datetime


def lock_conversation_of(session: Session, generation_id: uuid.UUID) -> None:
    """Take the first lock of the order for a job known only by its id."""
    session.execute(
        select(Conversation.id)
        .where(
            Conversation.id
            == select(Generation.conversation_id)
            .where(Generation.id == generation_id)
            .scalar_subquery()
        )
        .with_for_update(key_share=True)
    )


def undecided_writes(session: Session, generation: Generation) -> list[ToolExecutionReceipt]:
    """This turn's writes that were sent, or may have been, with no known result."""
    receipt = ToolExecutionReceipt
    return list(
        session.scalars(
            select(receipt)
            .where(
                receipt.user_id == generation.user_id,
                receipt.conversation_id == generation.conversation_id,
                receipt.thread_id == generation.checkpoint_thread_id,
                receipt.status.in_(UNDECIDED_RECEIPTS),
            )
            .order_by(receipt.created_at, receipt.id)
        )
    )


def release(work: GenerationWork, *, due: datetime | None = None) -> None:
    """Drop the lease; ``due`` schedules another run, ``None`` parks the job."""
    work.lease_token = None
    work.lease_expires_at = None
    work.next_dispatch_at = due


def publish(
    session: Session,
    messages: ConversationCompactionRepository,
    held: HeldJob,
    reply: TurnReply,
) -> None:
    """Save the reply and end or park the job. The caller holds the lease and commits."""
    generation, work = held.generation, held.work
    undecided = undecided_writes(session, generation)
    metadata = dict(reply.metadata)
    reply.attach(session, metadata)
    content = reply.content
    if undecided:
        metadata["needs_review"] = _review_items(undecided)
        if reply.pause is not None or not content.strip():
            # A pause invites the user to go on, which is what must not happen.
            offered = content if isinstance(reply.pause, ContinuationOffer) else ""
            content, metadata = _review_reply(session, generation, undecided, answer=offered)
    message_id = _save_reply(session, messages, generation, content, metadata)

    generation.assistant_message_id = message_id
    generation.active_agent_id = reply.active_agent_id or generation.active_agent_id
    if reply.research_accounting is not None:
        generation.research_accounting = reply.research_accounting
    _clear_pending(generation, work)
    # The turn got past the question it was given an answer to.
    HITLInterruptRepository.close_in_session(
        session,
        generation.checkpoint_thread_id,
        HITLInterruptStatus.RESOLVING,
        HITLInterruptStatus.RESOLVED,
        resolution_source="user",
    )
    if undecided:
        end(held, GenerationStatus.COMPLETED_PARTIAL, REVIEW_BLOCK_REASON, needs_review=True)
    elif isinstance(reply.pause, ApprovalRequest):
        _park(held, APPROVAL_PAUSE_REASON, message_id, reply.checkpoint_id)
        generation.continuation_block_reason = APPROVAL_PAUSE_REASON
        work.interrupt_id = reply.pause.interrupt_id
        work.pending_interrupt_ids = list(reply.pause.interrupt_ids)
        # The message is referenced by the row below, and nothing flushes for us.
        session.flush()
        HITLInterruptRepository.open_in_session(
            session,
            reply.pause.interrupt_id,
            conversation_id=generation.conversation_id,
            user_id=generation.user_id,
            thread_id=generation.checkpoint_thread_id,
            assistant_message_id=message_id,
            **reply.pause.record,
        )
    elif isinstance(reply.pause, DeviceReconnect):
        _park(held, DEVICE_PAUSE_REASON, message_id, reply.checkpoint_id)
        generation.continuation_block_reason = DEVICE_PAUSE_REASON
        # A turn that never started has no interrupt; its job id names the wait.
        waits = list(reply.pause.interrupt_ids) or [f"device:{generation.id}"]
        work.interrupt_id = waits[0]
        work.pending_interrupt_ids = waits
    elif isinstance(reply.pause, ContinuationOffer):
        _park(held, BUDGET_PAUSE_REASON, message_id, reply.checkpoint_id)
        generation.continuation_available = True
        generation.continuation_id = uuid.uuid4()
        generation.execution_epoch = reply.pause.execution_epoch
        generation.execution_budget = reply.pause.execution_budget
    elif reply.spent_budget is not None:
        generation.execution_budget = reply.spent_budget
        end(held, GenerationStatus.COMPLETED_PARTIAL, BUDGET_SPENT_REASON)
    elif generation.execution_epoch > 0:
        end(held, GenerationStatus.COMPLETED_PARTIAL, CONTINUED_REASON)
    else:
        end(held, GenerationStatus.COMPLETED, COMPLETED_REASON)
    session.flush()


def end(
    held: HeldJob, status: GenerationStatus, reason: str, *, needs_review: bool = False
) -> None:
    """Put a job in its last state and give up the lease."""
    generation = held.generation
    generation.status = status
    generation.terminal_reason = reason
    generation.terminal_at = held.now
    generation.version += 1
    _clear_pending(generation, held.work)
    generation.continuation_block_reason = REVIEW_BLOCK_REASON if needs_review else None
    release(held.work)


def write_review_notice(
    session: Session,
    messages: ConversationCompactionRepository,
    generation: Generation,
    undecided: Sequence[ToolExecutionReceipt],
) -> None:
    """Tell the user what to check when no answer is left to say it."""
    content, metadata = _review_reply(session, generation, undecided)
    generation.assistant_message_id = _save_reply(
        session, messages, generation, content, metadata
    )


def close_reply(
    session: Session,
    messages: ConversationCompactionRepository,
    generation: Generation,
    note: str = "",
    **facts: Any,
) -> None:
    """Take a pause out of the saved reply, if there is a reply.

    What it said of the answer stays. When it said nothing, ``note`` takes its place.
    """
    saved = session.get(Message, generation.reserved_reply_id)
    if saved is None:
        return
    before = saved.message_metadata or {}
    metadata = {key: value for key, value in before.items() if key not in _PAUSE_KEYS}
    # The text of a wait is about the wait.
    content = "" if "waiting_for_device" in before else saved.content
    messages.rewrite_message(
        session,
        saved.id,
        content=content if content.strip() else note,
        metadata={**metadata, "partial": True, **facts},
    )


def _clear_pending(generation: Generation, work: GenerationWork) -> None:
    """Forget what the job was waiting for, and the answer it was given."""
    generation.continuation_available = False
    generation.continuation_id = None
    generation.continuation_block_reason = None
    work.pause_reason = None
    work.interrupt_id = None
    work.pending_interrupt_ids = None
    work.pending_checkpoint_id = None
    work.pending_decision = None


def _park(
    held: HeldJob, reason: str, message_id: uuid.UUID, checkpoint_id: str | None
) -> None:
    """Wait for a person: no lease, nothing scheduled, and the head as it is now."""
    held.generation.status = GenerationStatus.CONTINUABLE
    held.generation.version += 1
    held.work.pause_reason = reason
    held.work.pending_checkpoint_id = checkpoint_id
    held.work.expected_head_message_id = message_id
    release(held.work)


def _save_reply(
    session: Session,
    messages: ConversationCompactionRepository,
    generation: Generation,
    content: str,
    metadata: Mapping[str, Any],
) -> uuid.UUID:
    """Write the one message this job owns, whether or not it exists already."""
    row = MessageFactory.create_bot_response(
        conversation_id=generation.conversation_id,
        content=content,
        message_metadata=dict(metadata),
        id=generation.reserved_reply_id,
    )
    saved = messages.rewrite_message(
        session, row["id"], content=row["content"], metadata=row["message_metadata"]
    )
    if saved is None:
        messages.insert_message(session, row)
    return row["id"]


def _tool_label(receipt: ToolExecutionReceipt) -> str:
    """The tool's own name. Ids carry where the tool comes from in front of it."""
    return receipt.qualified_tool_id.rsplit("::", 1)[-1]


def _started_at(receipt: ToolExecutionReceipt) -> datetime:
    return receipt.created_at.astimezone(UTC)


def _review_items(undecided: Sequence[ToolExecutionReceipt]) -> list[dict[str, str]]:
    return [
        {"tool": _tool_label(receipt), "started_at": _started_at(receipt).isoformat()}
        for receipt in undecided
    ]


def _review_reply(
    session: Session,
    generation: Generation,
    undecided: Sequence[ToolExecutionReceipt],
    *,
    answer: str = "",
) -> tuple[str, dict[str, Any]]:
    """The notice, after whatever part of the answer the user has or may have."""
    saved = session.get(Message, generation.reserved_reply_id)
    kept = answer.strip() or (saved.content.strip() if saved is not None else "")
    notice = _review_text(undecided)
    return (
        f"{kept}\n\n{notice}" if kept else notice,
        {"needs_review": _review_items(undecided), "partial": True},
    )


def _review_text(undecided: Sequence[ToolExecutionReceipt]) -> str:
    actions = "\n".join(
        f"- `{_tool_label(receipt)}`, started {_started_at(receipt):%Y-%m-%d %H:%M} UTC"
        for receipt in undecided
    )
    return (
        "This task stopped because the result of an action is unknown. "
        "It may or may not have taken effect:\n\n"
        f"{actions}\n\n"
        "Check the affected system before asking for it again. "
        "The action was not repeated."
    )
