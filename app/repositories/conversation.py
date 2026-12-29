from collections.abc import Callable
from typing import Any
from uuid import UUID

from sqlalchemy import asc, case, desc, exists, func, or_, select
from sqlalchemy.orm import Session

from app.core.exceptions import ConversationTurnConflictError
from app.models.conversation import Conversation
from app.models.enums import PlanLifecycle
from app.models.message import Message
from app.repositories.command_strategy import DefaultCommandStrategy
from app.repositories.generation import has_active_background_job
from app.repositories.query_strategy import DefaultQueryStrategy
from app.repositories.session_transport import RepositorySessionMixin
from app.repositories.utils.pagination import Paginator
from app.schemas.conversation import ConversationCreate, ConversationUpdate
from app.utils.validation.pagination_validation import validate_pagination_params

MATCH_SNIPPET_LENGTH = 200


def _normalize_search(search: str | None) -> str:
    return search.strip().lower() if isinstance(search, str) else ""


def _build_owned_conversation_queries(
    *,
    owner_id: UUID,
    page: int,
    limit: int,
    order_by: str,
    order_direction: str,
    search: str | None,
    project_id: UUID | None = None,
) -> tuple[Any, Any]:
    """Build matching count and page queries for one owner's conversations."""
    conditions = [
        Conversation.owner_id == owner_id,
        Conversation.deleted_at.is_(None),
    ]
    if project_id is not None:
        conditions.append(Conversation.project_id == project_id)
    normalized_search = _normalize_search(search)

    if normalized_search:
        title = func.lower(Conversation.title)
        title_exact = title == normalized_search
        title_prefix = title.startswith(normalized_search, autoescape=True)
        title_contains = title.contains(normalized_search, autoescape=True)
        message_match = exists(
            select(Message.id).where(
                Message.conversation_id == Conversation.id,
                Message.deleted_at.is_(None),
                func.lower(Message.content).contains(normalized_search, autoescape=True),
            )
        ).correlate(Conversation)
        conditions.append(or_(title_contains, message_match))
        relevance = case(
            (title_exact, 0),
            (title_prefix, 1),
            (title_contains, 2),
            (message_match, 3),
            else_=4,
        )
        ordering = (relevance.asc(), Conversation.updated_at.desc(), Conversation.id.asc())
    else:
        order_column = getattr(Conversation, order_by, Conversation.updated_at)
        ordering = (asc(order_column) if order_direction.lower() == "asc" else desc(order_column),)

    count_statement = select(func.count(Conversation.id)).where(*conditions)
    page_statement = (
        select(Conversation)
        .where(*conditions)
        .order_by(*ordering)
        .offset((page - 1) * limit)
        .limit(limit)
    )
    return count_statement, page_statement


def _live_message_previews(
    db: Session, conversation_ids: list[UUID], latest_messages: int
) -> tuple[dict[UUID, int], dict[UUID, list[Message]]]:
    """Live message count and newest ``latest_messages`` rows (oldest first) per id."""
    live = (Message.conversation_id.in_(conversation_ids), Message.deleted_at.is_(None))
    counts = dict(
        db.execute(
            select(Message.conversation_id, func.count(Message.id))
            .where(*live)
            .group_by(Message.conversation_id)
        ).all()
    )

    recent_rank = (
        func.row_number()
        .over(
            partition_by=Message.conversation_id,
            order_by=(Message.created_at.desc(), Message.sequence.desc()),
        )
        .label("recent_rank")
    )
    ranked = select(Message.id.label("id"), recent_rank).where(*live).subquery()
    statement = (
        select(Message)
        .join(ranked, ranked.c.id == Message.id)
        .where(ranked.c.recent_rank <= latest_messages)
        .order_by(Message.conversation_id, Message.created_at.asc(), Message.sequence.asc())
    )
    recent: dict[UUID, list[Message]] = {}
    for message in db.execute(statement).scalars().all():
        recent.setdefault(message.conversation_id, []).append(message)
    return counts, recent


def _attach_match_snippets(
    db: Session, conversations: list[Conversation], search: str | None
) -> None:
    """Set ``match_snippet`` to an excerpt of each row's newest matching live message.

    The database cuts the excerpt, so the case folding that found the message is
    the one that locates it, and whole messages are never loaded.
    """
    term = _normalize_search(search)
    snippets: dict[UUID, str] = {}
    if term and conversations:
        content = func.lower(Message.content)
        lead = max(0, MATCH_SNIPPET_LENGTH - len(term)) // 2
        start = func.greatest(func.strpos(content, term) - lead, 1)
        statement = (
            select(
                Message.conversation_id,
                func.substr(Message.content, start, MATCH_SNIPPET_LENGTH),
            )
            .distinct(Message.conversation_id)
            .where(
                Message.conversation_id.in_([row.id for row in conversations]),
                Message.deleted_at.is_(None),
                content.contains(term, autoescape=True),
            )
            .order_by(Message.conversation_id, Message.created_at.desc(), Message.sequence.desc())
        )
        snippets = {row[0]: row[1] for row in db.execute(statement)}
    for conversation in conversations:
        conversation.match_snippet = snippets.get(conversation.id)


class ConversationCRUDStrategy(
    DefaultCommandStrategy[Conversation, ConversationCreate, ConversationUpdate],
    DefaultQueryStrategy[Conversation],
):
    """Custom CRUD strategy for Conversation operations"""

    def __init__(self, model: type[Conversation]):
        DefaultCommandStrategy.__init__(self, model)
        DefaultQueryStrategy.__init__(self, model)

    def get_by_owner_id(
        self,
        db: Session,
        owner_id: UUID,
        page: int = 1,
        limit: int = 10,
        order_by: str = "updated_at",
        order_direction: str = "desc",
        search: str | None = None,
        project_id: UUID | None = None,
    ) -> Paginator[Conversation]:
        """Get conversations by owner ID with page-based pagination and ordering"""

        validate_pagination_params(page, limit)
        count_statement, page_statement = _build_owned_conversation_queries(
            owner_id=owner_id,
            page=page,
            limit=limit,
            order_by=order_by,
            order_direction=order_direction,
            search=search,
            project_id=project_id,
        )
        total = int(db.execute(count_statement).scalar() or 0)
        items = list(db.execute(page_statement).scalars().all())
        _attach_match_snippets(db, items, search)

        return Paginator.create(items, total, page, limit)

    def count_by_owner_id(
        self,
        db: Session,
        owner_id: UUID,
        search: str | None = None,
        project_id: UUID | None = None,
    ) -> int:
        """Count conversations by owner ID"""
        count_statement, _ = _build_owned_conversation_queries(
            owner_id=owner_id,
            page=1,
            limit=1,
            order_by="updated_at",
            order_direction="desc",
            search=search,
            project_id=project_id,
        )
        return int(db.execute(count_statement).scalar() or 0)

    def get_with_recent_messages(
        self,
        db: Session,
        owner_id: UUID,
        latest_messages: int = 3,
        order_by: str = "updated_at",
        order_direction: str = "desc",
        page: int = 1,
        limit: int = 10,
        search: str | None = None,
        project_id: UUID | None = None,
    ) -> list[Conversation]:
        """Get a page of conversations with their newest live messages and live count.

        The preview and the count both exclude soft-deleted messages, and both
        are loaded for the whole page in two queries rather than two per
        conversation.
        """
        _, page_statement = _build_owned_conversation_queries(
            owner_id=owner_id,
            page=page,
            limit=limit,
            order_by=order_by,
            order_direction=order_direction,
            search=search,
            project_id=project_id,
        )
        conversations = list(db.execute(page_statement).scalars().all())
        if not conversations:
            return conversations

        counts, recent = _live_message_previews(
            db, [conversation.id for conversation in conversations], latest_messages
        )
        _attach_match_snippets(db, conversations, search)
        for conversation in conversations:
            db.expunge(conversation)
            conversation.__dict__["messages"] = recent.get(conversation.id, [])
            conversation.__dict__["message_count"] = counts.get(conversation.id, 0)

        return conversations

    def user_owns_conversation(self, db: Session, owner_id: UUID, conversation_id: UUID) -> bool:
        """Check if user owns the conversation"""
        statement = select(Conversation.id).where(
            Conversation.id == conversation_id,
            Conversation.owner_id == owner_id,
            Conversation.deleted_at.is_(None),
        )
        return db.execute(statement).scalar() is not None

    def get_soft_deleted(self, db: Session, limit: int) -> list[Conversation]:
        """The most recently soft-deleted conversations, at most ``limit`` of them."""
        statement = (
            select(Conversation)
            .where(Conversation.deleted_at.is_not(None))
            .order_by(Conversation.deleted_at.desc(), Conversation.id)
            .limit(max(1, int(limit)))
        )
        return list(db.execute(statement).scalars().all())


class ConversationRepository(RepositorySessionMixin):
    """Repository for Conversation model using session factory pattern"""

    def __init__(
        self,
        session_factory: callable,
        async_session_factory: Callable[[], Any] | None = None,
    ):
        """Initialize repository with session factory for dependency injection."""
        super().__init__(
            session_factory=session_factory,
            async_session_factory=async_session_factory,
        )
        self._crud_strategy = ConversationCRUDStrategy(Conversation)

    def get_by_owner_id(
        self,
        owner_id: UUID,
        page: int = 1,
        limit: int = 10,
        order_by: str = "updated_at",
        order_direction: str = "desc",
        include: list[str] = None,
        latest_messages: int = 3,
        search: str | None = None,
        project_id: UUID | None = None,
    ) -> Paginator[Conversation]:
        """Get conversations by owner ID with optional includes"""
        if include is None:
            include = []

        validate_pagination_params(page, limit)
        with self.session_factory() as session:
            if "messages" in include:
                conversations = self._crud_strategy.get_with_recent_messages(
                    session,
                    owner_id,
                    latest_messages,
                    order_by,
                    order_direction,
                    page,
                    limit,
                    search,
                    project_id=project_id,
                )
                # Get total count for pagination
                total = self._crud_strategy.count_by_owner_id(
                    session, owner_id, search, project_id=project_id
                )
                return Paginator.create(conversations, total, page, limit)
            else:
                return self._crud_strategy.get_by_owner_id(
                    session,
                    owner_id,
                    page,
                    limit,
                    order_by,
                    order_direction,
                    search,
                    project_id=project_id,
                )

    def count_by_owner_id(
        self, owner_id: UUID, search: str | None = None, project_id: UUID | None = None
    ) -> int:
        """Count conversations by owner ID"""
        with self.session_factory() as session:
            return self._crud_strategy.count_by_owner_id(
                session, owner_id, search, project_id=project_id
            )

    def user_owns_conversation(self, owner_id: UUID, conversation_id: UUID) -> bool:
        """Check if user owns the conversation"""
        with self.session_factory() as session:
            return self._crud_strategy.user_owns_conversation(session, owner_id, conversation_id)

    async def auser_owns_conversation(self, owner_id: UUID, conversation_id: UUID) -> bool:
        """Async twin of :meth:`user_owns_conversation`."""
        return await self._arun(
            lambda session: self._crud_strategy.user_owns_conversation(
                session, owner_id, conversation_id
            )
        )

    def create(self, input_schema: ConversationCreate) -> Conversation:
        """Create a new conversation"""
        with self.session_factory() as session:
            return self._crud_strategy.create(session, input_schema)

    def get_by_id(self, id: UUID) -> Conversation | None:
        """Get conversation by ID"""
        with self.session_factory() as session:
            return self._crud_strategy.get_by_id(session, id)

    async def aget_by_id(self, id: UUID) -> Conversation | None:
        """Async twin of :meth:`get_by_id`."""
        return await self._arun(lambda session: self._crud_strategy.get_by_id(session, id))

    def _update_in_session(
        self, session: Session, id: UUID, input_schema: ConversationUpdate
    ) -> Conversation | None:
        """Load-then-update body shared by both transports.

        Both statements must share one transaction, which is why this is a
        single session-taking function rather than two calls.
        """
        db_obj = self._crud_strategy.get_by_id(session, id)
        if db_obj is None:
            return None
        return self._crud_strategy.update(session, db_obj, input_schema)

    def update(self, id: UUID, input_schema: ConversationUpdate) -> Conversation | None:
        """Update conversation by ID"""
        return self._run(lambda session: self._update_in_session(session, id, input_schema))

    def set_plan_lifecycle(self, id: UUID, lifecycle: PlanLifecycle | None) -> Conversation | None:
        """Persist the internal plan lifecycle state."""
        with self.session_factory() as session:
            db_obj = self._crud_strategy.get_by_id(session, id)
            if db_obj is None:
                return None

            db_obj.plan_lifecycle = lifecycle
            session.commit()
            session.refresh(db_obj)
            return db_obj

    def delete(self, id: UUID) -> bool:
        """Delete conversation by ID, unless background work is running in it.

        A foreground turn ends with its connection; a background one would run
        on, spending and writing for a conversation nobody can open. The lock is
        the one acceptance takes, so a send cannot be accepted in between.
        """
        with self.session_factory() as session:
            session.execute(
                select(Conversation.id)
                .where(Conversation.id == id)
                .with_for_update(key_share=True)
            )
            if has_active_background_job(session, id):
                raise ConversationTurnConflictError
            return self._crud_strategy.delete(session, id)

    def exists(self, id: UUID) -> bool:
        """Check if conversation exists"""
        with self.session_factory() as session:
            return self._crud_strategy.exists(session, id)

    async def aexists(self, id: UUID) -> bool:
        """Async twin of :meth:`exists`."""
        return await self._arun(lambda session: self._crud_strategy.exists(session, id))

    #: Checkpoint retention's safety net re-reads this list on every run and
    #: nothing marks a conversation as already reaped, so an unbounded read
    #: grew with every deletion ever made (985 on the application database on
    #: 2026-09-30). Newest first: a conversation whose delete-time cleanup
    #: failed is retried on the runs that follow its deletion.
    SOFT_DELETED_BATCH = 500

    def get_soft_deleted(self, limit: int = SOFT_DELETED_BATCH) -> list[Conversation]:
        """The most recently soft-deleted conversations (checkpoint retention cleanup)."""
        with self.session_factory() as session:
            return self._crud_strategy.get_soft_deleted(session, limit)
