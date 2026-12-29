from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from app.repositories.utils.pagination import Paginator
from app.services.conversation_service import ConversationService


def _entity(**extra):
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return SimpleNamespace(
        id=uuid4(), owner_id=uuid4(), title="t", persona_prompt=None,
        created_at=now, updated_at=now, deleted_at=None, **extra,
    )


def test_the_api_returns_the_match_snippet_in_camel_case() -> None:
    read = ConversationService._convert_to_read_schema(_entity(match_snippet="budget"))

    assert read.model_dump(by_alias=True)["matchSnippet"] == "budget"


def test_a_conversation_that_was_not_searched_has_no_snippet() -> None:
    assert ConversationService._convert_to_read_schema(_entity()).match_snippet is None


def test_the_database_gets_the_search_as_typed() -> None:
    """Python lower-cases "İ" to two characters, the database to one or two."""
    repository = Mock()
    repository.get_by_owner_id.return_value = Paginator.create([], 0, 1, 10)

    ConversationService(repository, Mock(), Mock()).get_by_user_id(uuid4(), search="İstanbul")

    assert repository.get_by_owner_id.call_args.kwargs["search"] == "İstanbul"
