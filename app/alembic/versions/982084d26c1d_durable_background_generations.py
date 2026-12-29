"""durable background generations

Revision ID: 982084d26c1d
Revises: c4f1a7b9d2e6
Create Date: 2026-12-28 20:30:00.000000

Additive only. Every column on an existing table is nullable and nothing is
backfilled, so a foreground generation, its commands and its receipts read
exactly as they did. ``generation_work`` holds delivery and ownership for
background turns alone; a foreground turn never gets a row.

``resume`` is added to ``generation_command_action`` but not used here:
PostgreSQL refuses a new enum value inside the transaction that added it.
Removing it again is not possible without rewriting the type, so the downgrade
leaves it, and refuses outright while accepted background work is unfinished.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision: str = "982084d26c1d"
down_revision: str | Sequence[str] | None = "c4f1a7b9d2e6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_UNFINISHED = """
    SELECT count(*) FROM generation_work AS work
    JOIN generations AS generation ON generation.id = work.generation_id
    WHERE generation.status NOT IN ('stopped', 'completed', 'completed_partial', 'failed')
"""


def upgrade() -> None:
    op.execute("ALTER TYPE generation_command_action ADD VALUE IF NOT EXISTS 'resume'")

    op.add_column("generations", sa.Column("submission_key", sa.String(160), nullable=True))
    op.add_column("generations", sa.Column("submission_digest", sa.String(64), nullable=True))
    op.add_column("generations", sa.Column("reserved_reply_id", UUID(as_uuid=True), nullable=True))
    op.create_index(
        "uq_generation_submission",
        "generations",
        ["user_id", "conversation_id", "submission_key"],
        unique=True,
        postgresql_where=sa.text("submission_key IS NOT NULL"),
    )

    op.add_column(
        "generation_commands", sa.Column("request_fingerprint", sa.String(64), nullable=True)
    )

    op.add_column(
        "tool_execution_receipts", sa.Column("operation_digest", sa.String(64), nullable=True)
    )
    op.add_column(
        "tool_execution_receipts", sa.Column("claim_token", UUID(as_uuid=True), nullable=True)
    )

    op.create_table(
        "generation_work",
        sa.Column("generation_id", UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("operation", sa.String(16), server_default="start", nullable=False),
        sa.Column("options", JSONB, server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("attachments", JSONB, nullable=True),
        sa.Column("expected_head_message_id", UUID(as_uuid=True), nullable=True),
        sa.Column("pause_reason", sa.String(128), nullable=True),
        sa.Column("interrupt_id", sa.String(255), nullable=True),
        sa.Column("pending_interrupt_ids", JSONB, nullable=True),
        sa.Column("pending_checkpoint_id", sa.String(255), nullable=True),
        sa.Column("pending_decision", sa.Text(), nullable=True),
        sa.Column("lease_token", UUID(as_uuid=True), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("next_dispatch_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("recovery_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("usage_counters", JSONB, server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.ForeignKeyConstraint(["generation_id"], ["generations.id"], ondelete="CASCADE"),
        sa.CheckConstraint(
            "operation IN ('start', 'resume', 'continue')", name="ck_generation_work_operation"
        ),
        sa.CheckConstraint(
            "(lease_token IS NULL) = (lease_expires_at IS NULL)",
            name="ck_generation_work_lease_fields_together",
        ),
    )
    op.create_index(
        "ix_generation_work_due",
        "generation_work",
        ["next_dispatch_at"],
        postgresql_where=sa.text("next_dispatch_at IS NOT NULL"),
    )


def downgrade() -> None:
    unfinished = op.get_bind().execute(sa.text(_UNFINISHED)).scalar_one()
    if unfinished:
        raise RuntimeError(
            f"{unfinished} background generation(s) are unfinished. Disable admission with "
            "BACKGROUND_CHAT_ENABLED=false and let the chat workers finish or stop them first."
        )

    op.drop_index("ix_generation_work_due", table_name="generation_work")
    op.drop_table("generation_work")
    op.drop_column("tool_execution_receipts", "claim_token")
    op.drop_column("tool_execution_receipts", "operation_digest")
    op.drop_column("generation_commands", "request_fingerprint")
    op.drop_index("uq_generation_submission", table_name="generations")
    op.drop_column("generations", "reserved_reply_id")
    op.drop_column("generations", "submission_digest")
    op.drop_column("generations", "submission_key")
