"""A search result carries the message that matched.

Skipped without ``TEST_DATABASE_URL``. Everything runs in one transaction that is
rolled back, so the test database keeps no rows. The cases do not depend on the
locale of the database, so run them on one created with ``--locale=C`` as well.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4
from weakref import WeakKeyDictionary

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session

from app.core.exceptions import SearchConfigurationError
from app.models.conversation import Conversation
from app.models.enums import MessageRole
from app.models.message import Message
from app.models.project import Project
from app.models.user import User
from app.repositories.conversation import (
    MATCH_SNIPPET_LENGTH,
    ConversationCRUDStrategy,
)
from app.repositories.utils import case_folding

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
    for index, content in enumerate(texts):
        db.add(
            Message(
                conversation_id=conversation_id,
                sender=MessageRole.user,
                content=content,
                sequence=index + 1,
                created_at=START + timedelta(minutes=index),
                deleted_at=START if index in deleted else None,
            )
        )
    db.flush()
    return conversation_id


def _search(db: Session, owner_id: UUID, term: str | None, **kwargs) -> list[Conversation]:
    """The page with messages, after seeing that the other readers agree with it."""
    page = STRATEGY.get_with_recent_messages(db, owner_id, search=term, **kwargs)
    found = [(row.id, row.match_snippet) for row in page]
    plain = STRATEGY.get_by_owner_id(db, owner_id, search=term, **kwargs)
    assert [(row.id, row.match_snippet) for row in plain.items] == found
    project_id = kwargs.get("project_id")
    count = STRATEGY.count_by_owner_id(db, owner_id, term, project_id=project_id)
    assert count == plain.meta.total
    assert count == len(found) or "limit" in kwargs
    return page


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
        ("ÉTÉ", "Vacances d'été à la mer"),
        ("погода", "Какая ПОГОДА завтра"),
        ("ПОГОДА", "Какая погода завтра"),
        ("αθηνα", "ΑΘΗΝΑ"),
        # A sigma has two lower-case forms, and which one depends on its place.
        ("ΟΔΟΣ", "Η οδος είναι κλειστή"),
        ("οδος", "Η ΟΔΟΣ ΕΙΝΑΙ ΚΛΕΙΣΤΗ"),
        ("ΟΔΟΣ", "ΟΔΟΣΑ"),
        ("istanbul", "İSTANBUL"),
        ("İSTANBUL", "istanbul"),
        ("天気", "明日の天気を教えて"),
        ("الطقس", "كيف الطقس غدا"),
    ],
)
def test_any_script_matches(db, term, text):
    owner = _owner(db)
    _conversation(db, owner, text)

    [result] = _search(db, owner, term)

    assert result.match_snippet == text


@pytest.mark.parametrize("term", ["été", "ÉTÉ"])
def test_a_title_in_any_case_matches(db, term):
    owner = _owner(db)
    wanted = _conversation(db, owner, title="Vacances d'ÉTÉ")
    _conversation(db, owner, title="Vacances d'hiver")

    assert [row.id for row in _search(db, owner, term)] == [wanted]


def test_titles_come_before_messages_and_the_closest_title_first(db):
    owner = _owner(db)
    message = _conversation(db, owner, "Un ÉTÉ", title="Voyage")
    inside = _conversation(db, owner, title="Bel ÉTÉ")
    start = _conversation(db, owner, title="ÉTÉ 2026")
    exact = _conversation(db, owner, title="ÉTÉ")

    assert [row.id for row in _search(db, owner, " été ")] == [exact, start, inside, message]


def test_a_blank_search_is_no_search(db):
    owner = _owner(db)
    _conversation(db, owner, "budget")

    [result] = _search(db, owner, "   ")

    assert result.match_snippet is None


def test_a_search_stays_within_its_project(db):
    owner = _owner(db)
    project = Project(id=uuid4(), owner_id=owner, name="Travel")
    db.add(project)
    db.flush()
    inside = _conversation(db, owner, "Un ÉTÉ")
    _conversation(db, owner, "Un autre ÉTÉ")
    db.get(Conversation, inside).project_id = project.id
    db.flush()

    assert [row.id for row in _search(db, owner, "été", project_id=project.id)] == [inside]


def test_a_deleted_conversation_is_not_found(db):
    owner = _owner(db)
    gone = _conversation(db, owner, "Un ÉTÉ", title="ÉTÉ")
    db.get(Conversation, gone).deleted_at = START
    db.flush()

    assert _search(db, owner, "été") == []


@pytest.mark.parametrize("before", ["İ" * 300, "İa" * 250, "ẞİ" + "x" * 400])
def test_letters_that_could_grow_when_folded_do_not_move_the_excerpt(db, before):
    """In some locales a lower-case "İ" is two characters long."""
    owner = _owner(db)
    text = f"{before} the budget {'z' * 400}"
    _conversation(db, owner, text)

    [result] = _search(db, owner, "BUDGET")

    assert "budget" in result.match_snippet
    assert result.match_snippet in text
    # In the middle, not at an edge that happens to include it.
    assert 60 < result.match_snippet.index("budget") < 140


def test_an_excerpt_of_a_very_long_message_is_cut_at_once(db):
    owner = _owner(db)
    _conversation(db, owner, "İstanbul " + "x" * 200_000 + " budget")
    db.execute(text("SET LOCAL statement_timeout = '3s'"))

    [result] = _search(db, owner, "budget")

    assert result.match_snippet.endswith("x budget")


def test_a_term_that_could_grow_when_folded_is_found(db):
    owner = _owner(db)
    _conversation(db, owner, "x" * 300 + " İSTANBUL " + "y" * 300)

    [result] = _search(db, owner, "İstanbul")

    assert "İSTANBUL" in result.match_snippet


# --- which collation ----------------------------------------------------------------


@pytest.fixture
def unknown_database(monkeypatch):
    """Forget what earlier tests found out about this server."""
    monkeypatch.setattr(case_folding, "_chosen", WeakKeyDictionary())


def test_the_collation_is_looked_up_once_for_a_database(db, unknown_database):
    asked: list[str] = []
    event.listen(db.get_bind(), "before_cursor_execute", lambda *args: asked.append(args[2]))

    first = case_folding.search_collation(db)
    count = len(asked)

    assert first in {"pg_c_utf8", "und-x-icu", None}
    assert case_folding.search_collation(db) == first
    assert len(asked) == count > 0


def test_a_server_without_the_collations_uses_its_locale_only_if_that_works(
    db, unknown_database, monkeypatch
):
    monkeypatch.setattr(case_folding, "_COLLATIONS", ())
    owner = _owner(db)
    _conversation(db, owner, "Vacances d'ÉTÉ")

    if db.scalar(text("SELECT lower('ÉTÉ ПОГОДА')")) == "été погода":
        assert len(_search(db, owner, "été")) == 1
        return
    with pytest.raises(SearchConfigurationError) as refused:
        _search(db, owner, "été")
    assert (refused.value.status_code, refused.value.error_code) == (503, "search_unavailable")
    # A list that folds nothing is as good as before.
    assert len(_search(db, owner, None)) == 1


@pytest.mark.parametrize(
    ("term", "other"), [("50%", "50 units"), ("a_b", "axb"), ("c:\\tmp", "c:tmp"), ("\\", "/")]
)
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
