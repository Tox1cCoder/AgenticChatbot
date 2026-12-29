"""Acceptance and lookup of background generations.

Everything a background job needs to survive a restart is written in one
transaction: the user's message, the lifecycle row, the work record and the
uploads they refer to. Either all of it is there and a scan will find it due, or
none of it is and the client's retry starts clean.

Locks are taken in one order throughout background work: conversation,
generation, work, receipt or command, then the contents of images.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, insert, select, tuple_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.conversation import Conversation
from app.models.generation import (
    ACTIVE_STATUSES,
    Generation,
    GenerationStatus,
    GenerationWork,
    WorkOperation,
)
from app.repositories.background_commands import ActiveTurnExists, BackgroundCommands
from app.repositories.background_lease import BackgroundLeases
from app.repositories.chat_image import ChatImageRepository
from app.repositories.conversation_compaction import ConversationCompactionRepository
from app.repositories.generation import (
    has_active_background_job,
    insert_generation,
    read_snapshot,
)
from app.repositories.session_transport import RepositorySessionMixin
from app.schemas.generation import CreateGeneration, GenerationSnapshot, TurnUsage
from app.services.chat_image_service import ChatImageStorageService, StagedImage

__all__ = [
    "AcceptedSubmission",
    "ActiveTurnExists",
    "AttachmentMissing",
    "BackgroundGenerationRepository",
    "ConversationMissing",
    "NewSubmission",
]


class ConversationMissing(Exception):
    """No live conversation with this id belongs to this user."""


class AttachmentMissing(Exception):
    """A referenced upload does not belong to this user."""


@dataclass(frozen=True)
class NewSubmission:
    """One send, validated and with its uploads already on disk."""

    user_id: uuid.UUID
    conversation_id: uuid.UUID
    key: str
    digest: str
    #: The message row, without its attachments: their ids are known only once
    #: the upload rows are in the same transaction.
    message: dict[str, Any]
    checkpoint_thread_id: str
    options: dict[str, Any]
    usage: TurnUsage
    attachments: Sequence[dict[str, Any] | StagedImage] = field(default_factory=tuple)


@dataclass(frozen=True)
class AcceptedSubmission:
    snapshot: GenerationSnapshot
    digest: str


class BackgroundGenerationRepository(
    BackgroundCommands, BackgroundLeases, RepositorySessionMixin
):
    """Storage of background jobs: addressed by their owner, run under a lease."""

    def __init__(
        self,
        session_factory: Callable[[], Any],
        async_session_factory: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(
            session_factory=session_factory, async_session_factory=async_session_factory
        )
        self._messages = ConversationCompactionRepository(
            session_factory, async_session_factory=async_session_factory
        )

    # -- acceptance ---------------------------------------------------------

    async def afind_submission(
        self, *, user_id: uuid.UUID, conversation_id: uuid.UUID, key: str
    ) -> AcceptedSubmission | None:
        """The job this key already names, whatever has become of it."""
        return await self._arun(
            lambda session: self._find_submission(session, user_id, conversation_id, key)
        )

    async def aaccept(self, submission: NewSubmission) -> AcceptedSubmission:
        """Accept a send once. A repeat gets the first acceptance back.

        Raises :class:`ActiveTurnExists`, :class:`ConversationMissing` or
        :class:`AttachmentMissing` with nothing written.
        """

        def work(session: Session) -> AcceptedSubmission:
            try:
                accepted = self._accept(session, submission)
                session.commit()
                return accepted
            except IntegrityError:
                # Lost to a copy of this send, or to a foreground turn: starting
                # one inserts a row without the conversation lock.
                session.rollback()
                existing = self._find_submission(
                    session, submission.user_id, submission.conversation_id, submission.key
                )
                if existing is None and not self._has_active_turn(
                    session, submission.conversation_id
                ):
                    raise
                if existing is None:
                    raise ActiveTurnExists from None
                return existing

        return await self._arun(work)

    def _accept(self, session: Session, submission: NewSubmission) -> AcceptedSubmission:
        self._lock_conversation(session, submission.user_id, submission.conversation_id)
        existing = self._find_submission(
            session, submission.user_id, submission.conversation_id, submission.key
        )
        if existing is not None:
            return existing
        if self._has_active_turn(session, submission.conversation_id):
            raise ActiveTurnExists
        staged = [item for item in submission.attachments if isinstance(item, StagedImage)]
        saved = iter(ChatImageStorageService.insert_staged(session, staged))
        attachments = [
            ChatImageStorageService.reference(next(saved), name=item.name, sha=item.sha256)
            if isinstance(item, StagedImage)
            else self._attachment_reference(session, submission.user_id, item)
            for item in submission.attachments
        ]
        data = dict(submission.message)
        if attachments:
            data["message_metadata"] = {
                **(data.get("message_metadata") or {}),
                "attachments": attachments,
            }
        message = self._messages.insert_message(session, data)
        row = insert_generation(
            session,
            CreateGeneration(
                conversation_id=submission.conversation_id,
                user_id=submission.user_id,
                logical_turn_id=str(message.id),
                checkpoint_thread_id=submission.checkpoint_thread_id,
            ),
            submission_key=submission.key,
            submission_digest=submission.digest,
            reserved_reply_id=uuid.uuid4(),
        )
        session.execute(
            insert(GenerationWork).values(
                generation_id=row.id,
                operation=WorkOperation.START.value,
                options=submission.options,
                usage_counters=submission.usage.model_dump(),
                attachments=attachments or None,
                expected_head_message_id=message.id,
                next_dispatch_at=func.clock_timestamp(),
            )
        )
        return AcceptedSubmission(snapshot=read_snapshot(session, row), digest=submission.digest)

    @staticmethod
    def _lock_conversation(
        session: Session, user_id: uuid.UUID, conversation_id: uuid.UUID
    ) -> None:
        """Take the first lock of the order, on a conversation that still exists.

        ``key_share`` leaves inserts that reference the conversation free to
        proceed; what must wait is another holder of this same lock.
        """
        locked = session.execute(
            select(Conversation.id)
            .where(
                Conversation.id == conversation_id,
                Conversation.owner_id == user_id,
                Conversation.deleted_at.is_(None),
            )
            .with_for_update(key_share=True)
        ).scalar_one_or_none()
        if locked is None:
            raise ConversationMissing

    @staticmethod
    def _find_submission(
        session: Session, user_id: uuid.UUID, conversation_id: uuid.UUID, key: str
    ) -> AcceptedSubmission | None:
        row = session.execute(
            select(*Generation.__table__.c).where(
                Generation.user_id == user_id,
                Generation.conversation_id == conversation_id,
                Generation.submission_key == key,
            )
        ).first()
        if row is None:
            return None
        return AcceptedSubmission(
            snapshot=read_snapshot(session, row), digest=row.submission_digest
        )

    @staticmethod
    def _has_active_turn(session: Session, conversation_id: uuid.UUID) -> bool:
        statement = select(Generation.id).where(
            Generation.conversation_id == conversation_id,
            Generation.status.in_(tuple(ACTIVE_STATUSES)),
        )
        return session.execute(statement.limit(1)).first() is not None

    @staticmethod
    def _attachment_reference(
        session: Session, user_id: uuid.UUID, attachment: dict[str, Any]
    ) -> dict[str, Any]:
        """What is stored for one attachment that is no upload: a reference this
        user may read."""
        image_id = attachment.get("image_id")
        if not image_id:
            return dict(attachment)
        try:
            owned = ChatImageRepository.owned_in_session(
                session, uuid.UUID(str(image_id)), user_id
            )
        except ValueError:
            owned = None
        if owned is None:
            raise AttachmentMissing
        # Rebuilt from the row: the client's own url and type are not evidence.
        return ChatImageStorageService.reference(
            owned, name=attachment.get("name") or "image", sha=owned.sha256
        )

    # -- reads --------------------------------------------------------------

    async def alist_recent(
        self,
        *,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        limit: int,
        before: uuid.UUID | None = None,
    ) -> list[GenerationSnapshot]:
        """This owner's jobs in one conversation, newest first.

        Keyed on ``(created_at, id)`` rather than an offset, so a job accepted
        between two pages neither repeats a row nor hides one.
        """

        def work(session: Session) -> list[GenerationSnapshot]:
            owned = (
                Generation.user_id == user_id,
                Generation.conversation_id == conversation_id,
                Generation.submission_key.is_not(None),
            )
            statement = select(*Generation.__table__.c).where(*owned)
            if before is not None:
                cursor = (
                    select(Generation.created_at, Generation.id)
                    .where(*owned, Generation.id == before)
                    .subquery()
                )
                statement = statement.where(
                    tuple_(Generation.created_at, Generation.id)
                    < select(cursor.c.created_at, cursor.c.id).scalar_subquery()
                )
            rows = session.execute(
                statement.order_by(Generation.created_at.desc(), Generation.id.desc()).limit(limit)
            ).all()
            return [read_snapshot(session, row) for row in rows]

        return await self._arun(work)

    def held_threads(self, thread_ids: Sequence[str]) -> set[str]:
        """Which of these checkpoint threads a background turn may still read.

        A pause keeps its thread for whoever answers it, unless the conversation
        is deleted: nobody can answer there any more.
        """
        in_use = Generation.status.in_(tuple(ACTIVE_STATUSES)) | (
            (Generation.status == GenerationStatus.CONTINUABLE) & Conversation.deleted_at.is_(None)
        )
        statement = (
            select(Generation.checkpoint_thread_id)
            .join(Conversation, Conversation.id == Generation.conversation_id)
            .where(
                Generation.checkpoint_thread_id.in_(tuple(thread_ids)),
                Generation.submission_key.is_not(None),
                in_use,
            )
        )
        with self.session_factory() as session:
            return set(session.scalars(statement))

    async def ahas_active(self, conversation_id: uuid.UUID) -> bool:
        """Whether a background job is queued or running in this conversation."""

        def work(session: Session) -> bool:
            return has_active_background_job(session, conversation_id)

        return await self._arun(work)

    async def afind_owned(
        self,
        *,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        generation_id: uuid.UUID | None = None,
        checkpoint_thread_id: str | None = None,
    ) -> GenerationSnapshot | None:
        """The background job a control request names, if it is one.

        ``None`` covers a foreground generation too: the caller asks in order to
        leave those exactly as they were.
        """
        if (generation_id is None) == (checkpoint_thread_id is None):
            raise ValueError("name the job by generation or by checkpoint thread")
        identity = (
            Generation.id == generation_id
            if generation_id is not None
            else Generation.checkpoint_thread_id == checkpoint_thread_id
        )

        def work(session: Session) -> GenerationSnapshot | None:
            row = session.execute(
                select(*Generation.__table__.c).where(
                    identity,
                    Generation.user_id == user_id,
                    Generation.conversation_id == conversation_id,
                    Generation.submission_key.is_not(None),
                )
            ).first()
            return None if row is None else read_snapshot(session, row)

        return await self._arun(work)
