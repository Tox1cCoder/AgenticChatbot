"""A search result carries the message that matched.

Skipped without ``TEST_DATABASE_URL``. Everything runs in one transaction that is
rolled back, so the test database keeps no rows.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.models.conversation import Conversation
from app.models.enums import MessageRole
from app.models.message import Message
from app.models.user import User
from app.repositories.conversation import (
    MATCH_SNIPPET_LENGTH,
    ConversationCRUDStrategy,
)

START = datetime(2026, 1, 1, tzinfo=UTC)
STRATEGY = ConversationCRUDStrategy(Conversation)


@pytest.fixture()
def db() -> Iterator[Session]:
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is required for PostgreSQL integration tests")
    engine = create_engine(database_url)
    with Session(engine) as session:
        yield session
        session.rollback()
    engine.dispose()


def _owner(db: Session) -> UUID:
    owner_id = uuid4()
    db.add(
        User(
            id=owner_id,
            username=f"owner-{owner_id}",
            email=f"{owner_id}@example.test",
            password_hash="test",
        )
    )
    db.flush()
    return owner_id


def _conversation(
    db: Session, owner_id: UUID, *texts: str, title: str = "Untitled", deleted: tuple[int, ...] = ()
) -> UUID:
    conversation_id = uuid4()
    db.add(Conversation(id=conversation_id, owner_id=owner_id, title=title))
    db.flush()
    for index, text in enumerate(texts):
        db.add(
            Message(
                conversation_id=conversation_id,
                sender=MessageRole.user,
                content=text,
                sequence=index + 1,
                created_at=START + timedelta(minutes=index),
                deleted_at=START if index in deleted else None,
            )
        )
    db.flush()
    return conversation_id


def _search(db: Session, owner_id: UUID, term: str | None, **kwargs) -> list[Conversation]:
    return STRATEGY.get_with_recent_messages(db, owner_id, search=term, **kwargs)


def test_an_older_match_outside_the_recent_messages_is_shown(db):
    owner = _owner(db)
    _conversation(db, owner, "Discuss the budget next.", "weather", "lunch", "travel")

    [result] = _search(db, owner, "budget")

    assert [message.content for message in result.messages] == ["weather", "lunch", "travel"]
    assert result.match_snippet == "Discuss the budget next."


def test_the_newest_live_match_wins(db):
    owner = _owner(db)
    _conversation(db, owner, "budget one", "budget two", "budget three", deleted=(2,))

    [result] = _search(db, owner, "budget")

    assert result.match_snippet == "budget two"


@pytest.mark.parametrize("length", [1, 140, 141, 200])
def test_snippet_preserves_the_full_search_term(db, length):
    owner = _owner(db)
    term = "b" * length
    _conversation(db, owner, "a" * 300 + term + "c" * 300)

    [result] = _search(db, owner, term)

    assert term in result.match_snippet
    assert len(result.match_snippet) <= MATCH_SNIPPET_LENGTH


def test_a_long_message_is_cut_around_the_match(db):
    owner = _owner(db)
    _conversation(db, owner, "A" * 500 + " budget " + "B" * 500)

    [result] = _search(db, owner, "BUDGET")

    assert "budget" in result.match_snippet
    assert len(result.match_snippet) <= MATCH_SNIPPET_LENGTH


@pytest.mark.parametrize(
    ("term", "text"),
    [
        ("été", "Vacances d'ÉTÉ à la mer"),
        ("погода", "Какая ПОГОДА завтра"),
        ("天気", "明日の天気を教えて"),
        ("الطقس", "كيف الطقس غدا"),
    ],
)
def test_any_script_matches(db, term, text):
    owner = _owner(db)
    _conversation(db, owner, text)

    [result] = _search(db, owner, term)

    assert result.match_snippet == text


@pytest.mark.parametrize(("term", "other"), [("50%", "50 units"), ("a_b", "axb")])
def test_wildcards_are_literal(db, term, other):
    owner = _owner(db)
    _conversation(db, owner, f"value {term} here", other)

    [result] = _search(db, owner, term)

    assert result.match_snippet == f"value {term} here"


def test_a_title_only_match_has_no_snippet(db):
    owner = _owner(db)
    _conversation(db, owner, "unrelated", title="Budget")

    [result] = _search(db, owner, "budget")

    assert result.match_snippet is None


def test_another_owners_messages_never_appear(db):
    owner, other = _owner(db), _owner(db)
    _conversation(db, owner, "nothing here", title="Budget")
    _conversation(db, other, "secret budget")

    [result] = _search(db, owner, "budget")

    assert result.owner_id == owner
    assert result.match_snippet is None


def test_pages_are_stable_and_each_row_keeps_its_own_match(db):
    owner = _owner(db)
    ids = {_conversation(db, owner, f"budget {n}", "later"): f"budget {n}" for n in range(5)}

    pages = [_search(db, owner, "budget", page=page, limit=2) for page in (1, 2, 3)]

    rows = [row for page in pages for row in page]
    assert {row.id: row.match_snippet for row in rows} == ids
    assert len(rows) == 5


def test_an_unfiltered_list_has_no_snippets(db):
    owner = _owner(db)
    _conversation(db, owner, "budget")

    [result] = _search(db, owner, None)

    assert result.match_snippet is None


def test_the_list_without_messages_carries_the_match_too(db):
    owner = _owner(db)
    _conversation(db, owner, "Discuss the budget next.")

    page = STRATEGY.get_by_owner_id(db, owner, search="budget")

    assert page.items[0].match_snippet == "Discuss the budget next."
