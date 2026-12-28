"""A real-PostgreSQL harness for the durable background chat tests.

The guarantees under test are database guarantees: one accepted send per key,
one owner per lease, one published answer. A fake repository would agree with
whatever it was written to agree with, so everything here uses real sessions on
the disposable test database and only the model, the tools and the broker are
doubles.
"""

from __future__ import annotations

import base64
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401 - registers every table before create_all
from app.core.config import settings
from app.models.base import Base
from app.models.chat_image import ChatImage
from app.models.client_device import ClientDevice
from app.models.conversation import Conversation
from app.models.conversation_memory_summary import ConversationMemorySummary
from app.models.conversation_summary_job import ConversationSummaryJob
from app.models.generation import Generation, GenerationWork
from app.models.hitl_interrupt import HITLInterrupt
from app.models.message import Message
from app.models.task_plan import TaskPlan
from app.models.tool_execution_receipt import ToolExecutionReceipt
from app.models.user import User
from app.models.web_image_reference import WebImageReference
from app.repositories.background_generation import BackgroundGenerationRepository
from app.repositories.chat_image import ChatImageRepository
from app.repositories.generation import GenerationRepository
from app.repositories.message import MessageRepository
from app.schemas.message import BackgroundSubmit
from app.services.background_generation import BackgroundGenerationService
from app.services.chat_image_service import ChatImageStorageService
from app.services.conversation_turn_coordinator import (
    ConversationTurnCoordinator,
    PostgresAdvisoryLockBackend,
)
from app.utils.validation.conversation_validation import ConversationValidationUtils
from tests.database_isolation import run_on_psycopg_loop

PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


ENCRYPTION_KEY = base64.urlsafe_b64encode(b"k" * 32).decode()


def async_url(database_url: str) -> str:
    return database_url.replace("postgresql://", "postgresql+psycopg://", 1)


@dataclass(frozen=True)
class Engines:
    sync: Any
    asynchronous: Any
    async_sessions: Any


@contextmanager
def open_engines() -> Iterator[Engines]:
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is required for PostgreSQL integration tests")
    engine = create_engine(database_url)
    Base.metadata.create_all(engine)
    async_engine = create_async_engine(async_url(database_url))
    try:
        yield Engines(
            # As the application configures them: nothing flushes on its own.
            sync=sessionmaker(bind=engine, autoflush=False, expire_on_commit=False),
            asynchronous=async_engine,
            async_sessions=async_sessionmaker(
                bind=async_engine, autoflush=False, expire_on_commit=False
            ),
        )
    finally:
        engine.dispose()
        run_on_psycopg_loop(async_engine.dispose())


@dataclass
class DurableChat:
    """One owner, one stranger, one conversation, and the services around them."""

    engines: Engines
    storage_root: Path
    owner_id: UUID = field(default_factory=uuid4)
    stranger_id: UUID = field(default_factory=uuid4)
    conversation_id: UUID = field(default_factory=uuid4)
    stranger_conversation_id: UUID = field(default_factory=uuid4)
    published: list[UUID] = field(default_factory=list)

    def __post_init__(self) -> None:
        sessions = {
            "session_factory": self.engines.sync,
            "async_session_factory": self.engines.async_sessions,
        }
        self.repository = BackgroundGenerationRepository(**sessions)
        self.generations = GenerationRepository(**sessions)
        self.messages = MessageRepository(**sessions)
        self.access = ConversationValidationUtils(**sessions)
        self.images = ChatImageStorageService(
            ChatImageRepository(self.engines.sync),
            storage_root=self.storage_root,
            max_bytes=1024 * 1024,
        )
        self.coordinator = self.new_coordinator()

    def new_coordinator(self, timeout_seconds: float = 5.0) -> ConversationTurnCoordinator:
        """A coordinator of its own, as another API process would have."""
        return ConversationTurnCoordinator(
            backend=PostgresAdvisoryLockBackend(self.engines.async_sessions),
            timeout_seconds=timeout_seconds,
            production=True,
        )

    def service(self, **overrides: Any) -> BackgroundGenerationService:
        values: dict[str, Any] = {
            "repository": self.repository,
            "conversation_validation_utils": self.access,
            "turn_coordinator": self.new_coordinator(),
            "chat_image_service": self.images,
            "publisher": self.published.append,
            "enabled": True,
        }
        values.update(overrides)
        return BackgroundGenerationService(**values)

    def submission(self, **overrides: Any) -> BackgroundSubmit:
        values: dict[str, Any] = {
            "conversationId": self.conversation_id,
            "content": "Review the uploaded report",
            "idempotencyKey": "send-intent-0001",
            "responseMode": "auto",
        }
        values.update(overrides)
        return BackgroundSubmit.model_validate(values)

    # -- reading what was really stored ------------------------------------

    def rows(self, model: Any, *where: Any) -> list[Any]:
        with self.engines.sync() as session:
            return list(session.execute(select(model).where(*where)).scalars().all())

    def message_rows(self, conversation_id: UUID | None = None) -> list[Message]:
        with self.engines.sync() as session:
            return list(
                session.execute(
                    select(Message)
                    .where(Message.conversation_id == (conversation_id or self.conversation_id))
                    .order_by(Message.sequence)
                )
                .scalars()
                .all()
            )

    def generation(self, generation_id: UUID) -> Generation:
        return self.rows(Generation, Generation.id == generation_id)[0]

    def work(self, generation_id: UUID) -> GenerationWork:
        return self.rows(GenerationWork, GenerationWork.generation_id == generation_id)[0]

    def set(self, model: Any, key: Any, **values: Any) -> None:
        """Move a row by hand, for states another process would have produced."""
        with self.engines.sync.begin() as session:
            row = session.get(model, key)
            for name, value in values.items():
                setattr(row, name, value)

    def database_now(self) -> Any:
        with self.engines.sync() as session:
            return session.execute(select(func.clock_timestamp())).scalar_one()

    # -- lifetime -----------------------------------------------------------

    def seed(self) -> None:
        with self.engines.sync.begin() as session:
            for user_id, label in ((self.owner_id, "owner"), (self.stranger_id, "stranger")):
                session.add(
                    User(
                        id=user_id,
                        username=f"{label}-{user_id}",
                        email=f"{user_id}@example.test",
                        password_hash="test",
                    )
                )
            session.add(
                Conversation(id=self.conversation_id, owner_id=self.owner_id, title="durable")
            )
            session.add(
                Conversation(
                    id=self.stranger_conversation_id, owner_id=self.stranger_id, title="other"
                )
            )

    def cleanup(self) -> None:
        users = [self.owner_id, self.stranger_id]
        with self.engines.sync.begin() as session:
            conversations = select(Conversation.id).where(Conversation.owner_id.in_(users))
            session.execute(
                delete(ToolExecutionReceipt).where(ToolExecutionReceipt.user_id.in_(users))
            )
            session.execute(delete(Generation).where(Generation.user_id.in_(users)))
            session.execute(delete(ChatImage).where(ChatImage.user_id.in_(users)))
            for model in (
                ConversationSummaryJob,
                ConversationMemorySummary,
                HITLInterrupt,
                TaskPlan,
                WebImageReference,
            ):
                session.execute(delete(model).where(model.conversation_id.in_(conversations)))
            session.execute(delete(Message).where(Message.conversation_id.in_(conversations)))
            session.execute(delete(Conversation).where(Conversation.owner_id.in_(users)))
            session.execute(delete(ClientDevice).where(ClientDevice.user_id.in_(users)))
            session.execute(delete(User).where(User.id.in_(users)))


@contextmanager
def durable_chat(engines: Engines, storage_root: Path) -> Iterator[DurableChat]:
    chat = DurableChat(engines=engines, storage_root=storage_root)
    chat.seed()
    try:
        with pytest.MonkeyPatch.context() as patch:
            # Without one, the key is looked for in the application's own database.
            patch.setattr(settings, "model_encryption_key", ENCRYPTION_KEY)
            yield chat
    finally:
        chat.cleanup()
