"""Durable, server-owned receipts for externally visible tool mutations."""

from __future__ import annotations

import enum
import uuid

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Index, String, UniqueConstraint, func
from sqlalchemy import Enum as SQLEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import relationship

from app.models.base import Base


class ReceiptStatus(str, enum.Enum):
    """The one-way lifecycle of a mutation execution receipt."""

    RESERVED = "reserved"
    COMPLETED = "completed"
    FAILED = "failed"
    OUTCOME_UNKNOWN = "outcome_unknown"


def _enum_member_values(enum_class: type[enum.Enum]) -> list[str]:
    """Persist enum values rather than Python enum member names."""

    return [str(member.value) for member in enum_class]


class ToolExecutionReceipt(Base):
    """A crash-safe record of one approved mutation execution attempt.

    ``execution_key`` is generated only from server-owned checkpoint and
    dispatch identity.  It deliberately has no relationship to model tool
    arguments, messages, artifacts, streams, or provider-visible output.
    """

    __tablename__ = "tool_execution_receipts"
    __table_args__ = (
        UniqueConstraint("execution_key", name="uq_tool_execution_receipts_execution_key"),
        Index(
            "ix_tool_execution_receipts_owner_status",
            "user_id",
            "conversation_id",
            "status",
        ),
        Index(
            "ix_tool_execution_receipts_owner_turn",
            "user_id",
            "conversation_id",
            "turn_id",
        ),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    execution_key = Column(String(64), nullable=False)

    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", name="fk_tool_execution_receipts_user", ondelete="CASCADE"),
        nullable=False,
    )
    conversation_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "conversations.id",
            name="fk_tool_execution_receipts_conversation",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    turn_id = Column(String(160), nullable=False)
    thread_id = Column(String(320), nullable=False)
    dispatch_id = Column(String(160), nullable=False)
    task_id = Column(String(160), nullable=False)
    tool_call_id = Column(String(255), nullable=False)
    tool_id = Column(String(512), nullable=False)
    provider_idempotency = Column(Boolean, nullable=False, default=False, server_default="false")

    status = Column(
        SQLEnum(
            ReceiptStatus,
            name="tool_execution_receipt_status",
            create_type=True,
            values_callable=_enum_member_values,
        ),
        nullable=False,
        default=ReceiptStatus.RESERVED,
        server_default=ReceiptStatus.RESERVED.value,
    )
    result = Column(JSONB, nullable=True)
    artifact_ref = Column(String(512), nullable=True)
    provider_receipt_id = Column(String(512), nullable=True)
    error_code = Column(String(96), nullable=True)

    reserved_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    resolved_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    user = relationship("User", backref="tool_execution_receipts")
    conversation = relationship("Conversation", backref="tool_execution_receipts")

    def __repr__(self) -> str:
        return (
            "<ToolExecutionReceipt("
            f"id={self.id}, status={self.status.value!r}, tool_id={self.tool_id!r})>"
        )
