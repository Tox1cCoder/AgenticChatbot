"""Add durable receipts for mutation tool execution.

Revision ID: b8c9d0e1f2a3
Revises: a7b8c9d0e1f2
Create Date: 2026-09-03
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "b8c9d0e1f2a3"
down_revision: str | None = "a7b8c9d0e1f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_STATUS = postgresql.ENUM(
    "reserved",
    "completed",
    "failed",
    "outcome_unknown",
    name="tool_execution_receipt_status",
    create_type=False,
)


def upgrade() -> None:
    _STATUS.create(op.get_bind(), checkfirst=True)
    op.create_table(
        "tool_execution_receipts",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("execution_key", sa.String(length=64), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("conversation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("turn_id", sa.String(length=160), nullable=False),
        sa.Column("thread_id", sa.String(length=320), nullable=False),
        sa.Column("dispatch_id", sa.String(length=160), nullable=False),
        sa.Column("task_id", sa.String(length=160), nullable=False),
        sa.Column("tool_call_id", sa.String(length=255), nullable=False),
        sa.Column("tool_id", sa.String(length=512), nullable=False),
        sa.Column("provider_idempotency", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("status", _STATUS, nullable=False, server_default="reserved"),
        sa.Column("result", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("artifact_ref", sa.String(length=512), nullable=True),
        sa.Column("provider_receipt_id", sa.String(length=512), nullable=True),
        sa.Column("error_code", sa.String(length=96), nullable=True),
        sa.Column(
            "reserved_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_tool_execution_receipts_conversation",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_tool_execution_receipts_user",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("execution_key", name="uq_tool_execution_receipts_execution_key"),
    )
    op.create_index(
        "ix_tool_execution_receipts_owner_status",
        "tool_execution_receipts",
        ["user_id", "conversation_id", "status"],
        unique=False,
    )
    op.create_index(
        "ix_tool_execution_receipts_owner_turn",
        "tool_execution_receipts",
        ["user_id", "conversation_id", "turn_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_tool_execution_receipts_owner_turn", table_name="tool_execution_receipts")
    op.drop_index("ix_tool_execution_receipts_owner_status", table_name="tool_execution_receipts")
    op.drop_table("tool_execution_receipts")
    _STATUS.drop(op.get_bind(), checkfirst=True)
