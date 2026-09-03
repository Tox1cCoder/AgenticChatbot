"""PostgreSQL coverage for durable mutation receipt persistence."""

from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker

from app.models.base import Base
from app.models.conversation import Conversation
from app.models.tool_execution_receipt import ReceiptStatus, ToolExecutionReceipt
from app.models.user import User
from app.repositories.tool_execution_receipt import ToolExecutionReceiptRepository
from app.services.tool_execution_receipt_service import MutationExecutionScope, execution_key


@pytest.fixture(scope="module")
def session_factory():
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is required for PostgreSQL integration tests")
    engine = create_engine(database_url)
    Base.metadata.create_all(
        engine,
        tables=[User.__table__, Conversation.__table__, ToolExecutionReceipt.__table__],
    )
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        yield factory
    finally:
        engine.dispose()


@pytest.fixture()
def repository_scope(
    session_factory,
) -> Iterator[
    tuple[ToolExecutionReceiptRepository, MutationExecutionScope, MutationExecutionScope]
]:
    owner_id, other_owner_id = uuid4(), uuid4()
    conversation_id, other_conversation_id = uuid4(), uuid4()
    with session_factory.begin() as session:
        session.add_all(
            [
                User(
                    id=owner_id,
                    username=f"owner-{owner_id}",
                    email=f"owner-{owner_id}@example.test",
                    password_hash="test",
                ),
                User(
                    id=other_owner_id,
                    username=f"other-{other_owner_id}",
                    email=f"other-{other_owner_id}@example.test",
                    password_hash="test",
                ),
                Conversation(id=conversation_id, owner_id=owner_id, title="receipt owner"),
                Conversation(
                    id=other_conversation_id,
                    owner_id=other_owner_id,
                    title="receipt other owner",
                ),
            ]
        )
    repository = ToolExecutionReceiptRepository(session_factory)
    scope = _scope(owner_id, conversation_id)
    other_scope = _scope(other_owner_id, other_conversation_id)
    yield repository, scope, other_scope
    with session_factory.begin() as session:
        session.execute(
            delete(ToolExecutionReceipt).where(
                ToolExecutionReceipt.user_id.in_([owner_id, other_owner_id])
            )
        )
        session.execute(
            delete(Conversation).where(
                Conversation.id.in_([conversation_id, other_conversation_id])
            )
        )
        session.execute(delete(User).where(User.id.in_([owner_id, other_owner_id])))


def _scope(user_id: UUID, conversation_id: UUID) -> MutationExecutionScope:
    return MutationExecutionScope(
        thread_id="routing-v2:conversation:turn",
        dispatch_id="dispatch-1",
        task_id="worker-1",
        tool_call_id="call-1",
        tool_id="mcp::write",
        user_id=user_id,
        conversation_id=conversation_id,
        turn_id="turn",
        provider_idempotency=False,
    )


def test_unique_key_reserves_one_receipt(repository_scope) -> None:
    repository, scope, _ = repository_scope
    key = execution_key(scope)

    first = repository.reserve(scope, key)
    repeated = repository.reserve(scope, key)

    assert first.created is True
    assert repeated.created is False
    assert first.receipt.id == repeated.receipt.id


def test_owner_filtering_refuses_a_conflicting_execution_key(repository_scope) -> None:
    repository, scope, other_scope = repository_scope
    key = execution_key(scope)
    repository.reserve(scope, key)

    with pytest.raises(LookupError, match="tool_execution_receipt_owner_mismatch"):
        repository.reserve(other_scope, key)


def test_compare_and_set_transition_never_overwrites_a_terminal_receipt(repository_scope) -> None:
    repository, scope, _ = repository_scope
    key = execution_key(scope)
    repository.reserve(scope, key)

    completed = repository.transition(
        scope,
        key,
        expected_status=ReceiptStatus.RESERVED,
        status=ReceiptStatus.COMPLETED,
        result={"content": "created"},
    )
    overwritten = repository.transition(
        scope,
        key,
        expected_status=ReceiptStatus.RESERVED,
        status=ReceiptStatus.OUTCOME_UNKNOWN,
    )

    assert completed is not None
    assert completed.status is ReceiptStatus.COMPLETED
    assert overwritten is None


def test_concurrent_reservation_has_exactly_one_creator(repository_scope) -> None:
    repository, scope, _ = repository_scope
    key = execution_key(scope)

    with ThreadPoolExecutor(max_workers=2) as executor:
        reservations = list(executor.map(lambda _: repository.reserve(scope, key), range(2)))

    assert sum(reservation.created for reservation in reservations) == 1
    assert len({reservation.receipt.id for reservation in reservations}) == 1


def test_bounded_json_result_round_trips_through_postgres(repository_scope) -> None:
    repository, scope, _ = repository_scope
    key = execution_key(scope)
    repository.reserve(scope, key)
    bounded = {"content": "x" * 65_000}

    completed = repository.transition(
        scope,
        key,
        expected_status=ReceiptStatus.RESERVED,
        status=ReceiptStatus.COMPLETED,
        result=bounded,
    )
    stored = repository.get_for_scope(scope, key)

    assert completed is not None
    assert stored is not None
    assert stored.result == bounded
