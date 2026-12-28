"""Repository for durable HITL interrupt lifecycle records."""

import logging
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import exists, select, update
from sqlalchemy.orm import Session

from app.models.generation import Generation
from app.models.hitl_interrupt import HITLInterrupt, HITLInterruptStatus

logger = logging.getLogger(__name__)


class HITLInterruptRepository:
    """CRUD and lifecycle management for HITL interrupt records."""

    def __init__(self, session_factory: callable):
        self.session_factory = session_factory

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def create(
        self,
        interrupt_id: str,
        conversation_id: UUID,
        user_id: UUID,
        thread_id: str,
        expires_at: datetime,
        action_requests_json: list,
        assistant_message_id: UUID | None = None,
        device_id: UUID | None = None,
        interrupt_metadata_json: dict | None = None,
        session_id: str | None = None,
        catalog_version: int | None = None,
        tool_instance_id: str | None = None,
    ) -> HITLInterrupt:
        """Persist a new interrupt session in PENDING state."""
        record = HITLInterrupt(
            id=interrupt_id,
            conversation_id=conversation_id,
            user_id=user_id,
            thread_id=thread_id,
            assistant_message_id=assistant_message_id,
            status=HITLInterruptStatus.PENDING,
            expires_at=expires_at,
            action_requests_json=action_requests_json,
            device_id=device_id,
            interrupt_metadata_json=interrupt_metadata_json or {},
            session_id=session_id,
            catalog_version=catalog_version,
            tool_instance_id=tool_instance_id,
        )
        with self.session_factory() as db:
            db.add(record)
            db.commit()
            db.refresh(record)
            return record

    @staticmethod
    def open_in_session(session: Session, interrupt_id: str, **fields: Any) -> HITLInterrupt:
        """Ask for a decision in the caller's transaction, which the caller commits.

        LangGraph derives an interrupt id from the task that raised it, so a task
        that pauses twice asks under the same id. The second question replaces
        the first one, which has been answered.
        """
        record = session.get(HITLInterrupt, interrupt_id, with_for_update=True)
        if record is None:
            record = HITLInterrupt(id=interrupt_id)
            session.add(record)
        elif (record.user_id, record.conversation_id) != (
            fields["user_id"],
            fields["conversation_id"],
        ):
            raise ValueError("interrupt_belongs_to_another_conversation")
        for name, value in fields.items():
            setattr(record, name, value)
        record.status = HITLInterruptStatus.PENDING
        record.resolved_at = None
        record.resolved_by_user_id = None
        record.resolution_source = None
        return record

    @staticmethod
    def close_in_session(
        session: Session,
        thread_id: str,
        status: HITLInterruptStatus,
        outcome: HITLInterruptStatus,
        *,
        resolution_source: str,
    ) -> None:
        """Move a turn's requests on in the caller's transaction, which the caller commits."""
        now = datetime.now(UTC)
        session.execute(
            update(HITLInterrupt)
            .where(HITLInterrupt.thread_id == thread_id, HITLInterrupt.status == status)
            .values(
                status=outcome,
                resolution_source=resolution_source,
                resolved_at=now,
                updated_at=now,
            )
        )

    def try_transition_to_resolving(
        self,
        interrupt_id: str,
        conversation_id: UUID,
        resolved_by_user_id: UUID,
    ) -> bool:
        """
        Atomically move the interrupt from PENDING to RESOLVING.

        Returns True if this caller won the race (first-write-wins).
        Returns False if the interrupt was already resolved, resolving,
        expired, or not found.
        """
        now = datetime.now(UTC)
        with self.session_factory() as db:
            result = db.execute(
                update(HITLInterrupt)
                .where(
                    HITLInterrupt.id == interrupt_id,
                    HITLInterrupt.conversation_id == conversation_id,
                    HITLInterrupt.status == HITLInterruptStatus.PENDING,
                    HITLInterrupt.expires_at > now,
                )
                .values(
                    status=HITLInterruptStatus.RESOLVING,
                    resolved_by_user_id=resolved_by_user_id,
                    updated_at=now,
                )
            )
            db.commit()
            return result.rowcount == 1

    def mark_resolved(
        self,
        interrupt_id: str,
        resolution_source: str = "user",
    ) -> None:
        """Mark an interrupt as fully resolved after graph resumption."""
        now = datetime.now(UTC)
        with self.session_factory() as db:
            db.execute(
                update(HITLInterrupt)
                .where(
                    HITLInterrupt.id == interrupt_id,
                    HITLInterrupt.status.in_(
                        [
                            HITLInterruptStatus.PENDING,
                            HITLInterruptStatus.RESOLVING,
                        ]
                    ),
                )
                .values(
                    status=HITLInterruptStatus.RESOLVED,
                    resolved_at=now,
                    resolution_source=resolution_source,
                    updated_at=now,
                )
            )
            db.commit()

    def mark_failed(self, interrupt_id: str, *, resolution_source: str) -> bool:
        """Mark a claimed interrupt as failed if it is still resolving."""
        now = datetime.now(UTC)
        with self.session_factory() as db:
            result = db.execute(
                update(HITLInterrupt)
                .where(
                    HITLInterrupt.id == interrupt_id,
                    HITLInterrupt.status == HITLInterruptStatus.RESOLVING,
                )
                .values(
                    status=HITLInterruptStatus.FAILED,
                    resolution_source=resolution_source,
                    resolved_at=now,
                    updated_at=now,
                )
            )
            db.commit()
            return result.rowcount == 1

    def mark_expired(
        self,
        interrupt_id: str,
        resolution_source: str = "timeout",
    ) -> None:
        """Mark an interrupt as expired."""
        now = datetime.now(UTC)
        with self.session_factory() as db:
            db.execute(
                update(HITLInterrupt)
                .where(
                    HITLInterrupt.id == interrupt_id,
                    HITLInterrupt.status == HITLInterruptStatus.PENDING,
                )
                .values(
                    status=HITLInterruptStatus.EXPIRED,
                    resolution_source=resolution_source,
                    updated_at=now,
                )
            )
            db.commit()

    def expire_pending_for_thread(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        thread_id: str,
        resolution_source: str = "generation_stopped",
    ) -> int:
        """Invalidate pending approvals only on the stopped owner's exact thread."""
        now = datetime.now(UTC)
        with self.session_factory() as db:
            result = db.execute(
                update(HITLInterrupt)
                .where(
                    HITLInterrupt.user_id == user_id,
                    HITLInterrupt.conversation_id == conversation_id,
                    HITLInterrupt.thread_id == thread_id,
                    HITLInterrupt.status == HITLInterruptStatus.PENDING,
                )
                .values(
                    status=HITLInterruptStatus.EXPIRED,
                    resolution_source=resolution_source,
                    resolved_at=now,
                    updated_at=now,
                )
            )
            db.commit()
            return result.rowcount

    def expire_pending_if_due_for_user(self, interrupt_id: str, user_id: UUID) -> bool:
        """Expire an owned pending interrupt only when its stored expiry is due."""
        now = datetime.now(UTC)
        with self.session_factory() as db:
            result = db.execute(
                update(HITLInterrupt)
                .where(
                    HITLInterrupt.id == interrupt_id,
                    HITLInterrupt.user_id == user_id,
                    HITLInterrupt.status == HITLInterruptStatus.PENDING,
                    HITLInterrupt.expires_at <= now,
                )
                .values(
                    status=HITLInterruptStatus.EXPIRED,
                    resolution_source="timeout",
                    updated_at=now,
                )
            )
            db.commit()
            return result.rowcount == 1

    def expire_stale_client_tool_interrupts(
        self,
        device_id: UUID,
        current_session_id: str,
    ) -> int:
        """
        Expire all PENDING client-tool interrupts for a device whose session_id
        does not match the current active session.

        Called when a sidecar reconnects with a new session to prevent stale
        interrupts from being resumed against the wrong session.

        Requests of background turns are left alone. Their worker compares the
        connection itself before it runs anything, and asks again if it changed;
        expiring the request would end a job the user is about to answer.

        Returns the number of records expired.
        """
        now = datetime.now(UTC)
        with self.session_factory() as db:
            result = db.execute(
                update(HITLInterrupt)
                .where(
                    HITLInterrupt.device_id == device_id,
                    HITLInterrupt.status == HITLInterruptStatus.PENDING,
                    HITLInterrupt.session_id != current_session_id,
                    HITLInterrupt.session_id.is_not(None),
                    ~exists().where(
                        Generation.checkpoint_thread_id == HITLInterrupt.thread_id,
                        Generation.submission_key.is_not(None),
                    ),
                )
                .values(
                    status=HITLInterruptStatus.EXPIRED,
                    resolution_source="session_changed",
                    updated_at=now,
                )
            )
            db.commit()
            expired_count = result.rowcount if hasattr(result, "rowcount") else 0
            if expired_count:
                # The device runtime WebSocket connects with this session id,
                # so it stays out of logs.
                logger.info(
                    "Expired %d stale client-tool interrupt(s) for device=%s",
                    expired_count,
                    device_id,
                )
            return expired_count

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_by_id(self, interrupt_id: str) -> HITLInterrupt | None:
        """Look up an interrupt record by its ID."""
        with self.session_factory() as db:
            return db.get(HITLInterrupt, interrupt_id)

    def get_by_id_for_user(self, interrupt_id: str, user_id: UUID) -> HITLInterrupt | None:
        """Look up an interrupt only when it belongs to the requesting user."""
        with self.session_factory() as db:
            stmt = select(HITLInterrupt).where(
                HITLInterrupt.id == interrupt_id,
                HITLInterrupt.user_id == user_id,
            )
            return db.execute(stmt).scalar_one_or_none()

    def get_expired_pending(self, now: datetime) -> list[HITLInterrupt]:
        """Return PENDING records whose expiry time has passed."""
        with self.session_factory() as db:
            stmt = select(HITLInterrupt).where(
                HITLInterrupt.status == HITLInterruptStatus.PENDING,
                HITLInterrupt.expires_at <= now,
            )
            return list(db.execute(stmt).scalars().all())
