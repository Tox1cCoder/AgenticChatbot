"""PostgreSQL integration test for ToolExecutionReceiptRepository.

Everything the receipt design rests on is a database guarantee, and none of it
is observable against a fake: the unique index on ``execution_key`` is what
makes two concurrent replays resolve to one provider call, and the
``WHERE status IN (...)`` clauses are what stop a recorded outcome from being
overwritten. A read-then-write repository, or a missing index, would pass every
unit test in ``test_tool_execution_receipt_service.py`` and duplicate real
effects in production.

Mirrors the ``session_factory``/``create_all`` pattern in
``test_tool_result_blob_repository_postgres.py``. The module-wide
``selector_event_loop`` marker is required, not cosmetic: async psycopg raises
``InterfaceError`` at connect time on Windows' default ``ProactorEventLoop``
(see ``pytest_asyncio_loop_factories`` in ``tests/conftest.py``).
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Iterator
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine, delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.models.base import Base
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.tool_execution_receipt import ReceiptStatus, ToolExecutionReceipt
from app.models.user import User
from app.repositories.tool_execution_receipt import ToolExecutionReceiptRepository
from app.services.tool_execution_receipt_service import (
    MutationExecutionScope,
    MutationOutcomeUnknown,
    NormalizedToolResult,
    ToolExecutionReceiptService,
    execution_key,
)

pytestmark = pytest.mark.selector_event_loop

Seeded = tuple[ToolExecutionReceiptRepository, UUID, UUID, UUID, UUID, object]


def _async_url(database_url: str) -> str:
    if database_url.startswith("postgresql+psycopg://"):
        return database_url
    if database_url.startswith("postgresql+psycopg2://"):
        return database_url.replace("postgresql+psycopg2://", "postgresql+psycopg://", 1)
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+psycopg://", 1)
    return database_url


@pytest.fixture(scope="module")
def engines():
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is required for PostgreSQL integration tests")
    engine = create_engine(database_url)
    Base.metadata.create_all(
        engine,
        tables=[
            User.__table__,
            Conversation.__table__,
            Message.__table__,
            ToolExecutionReceipt.__table__,
        ],
    )
    async_engine = create_async_engine(_async_url(database_url))
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    async_factory = async_sessionmaker(bind=async_engine, expire_on_commit=False)
    try:
        yield factory, async_factory
    finally:
        engine.dispose()
        if sys.platform == "win32":
            asyncio.run(async_engine.dispose(), loop_factory=asyncio.SelectorEventLoop)
        else:
            asyncio.run(async_engine.dispose())


@pytest.fixture()
def seeded(engines) -> Iterator[Seeded]:
    """Two independent owners, so an ANDed predicate is distinguishable."""
    session_factory, async_session_factory = engines
    owner_id = uuid4()
    other_user_id = uuid4()
    conversation_id = uuid4()
    other_conversation_id = uuid4()
    with session_factory.begin() as session:
        session.add(
            User(
                id=owner_id,
                username=f"owner-{owner_id}",
                email=f"{owner_id}@example.test",
                password_hash="test",
            )
        )
        session.add(
            User(
                id=other_user_id,
                username=f"other-{other_user_id}",
                email=f"{other_user_id}@example.test",
                password_hash="test",
            )
        )
        session.add(Conversation(id=conversation_id, owner_id=owner_id, title="receipt test"))
        session.add(
            Conversation(id=other_conversation_id, owner_id=other_user_id, title="unrelated")
        )

    repository = ToolExecutionReceiptRepository(
        session_factory=session_factory, async_session_factory=async_session_factory
    )
    yield (
        repository,
        owner_id,
        conversation_id,
        other_user_id,
        other_conversation_id,
        session_factory,
    )
    with session_factory.begin() as session:
        session.execute(
            delete(ToolExecutionReceipt).where(
                ToolExecutionReceipt.user_id.in_([owner_id, other_user_id])
            )
        )
        session.execute(
            delete(Conversation).where(
                Conversation.id.in_([conversation_id, other_conversation_id])
            )
        )
        session.execute(delete(User).where(User.id.in_([owner_id, other_user_id])))


def _scope(owner_id: UUID, conversation_id: UUID, **overrides) -> MutationExecutionScope:
    payload = {
        "thread_id": f"routing-v2:{conversation_id}:turn-1",
        "dispatch_id": "d1",
        "task_id": "w1",
        "tool_call_id": f"call-{uuid4()}",
        "tool_id": "mcp::write",
        "user_id": owner_id,
        "conversation_id": conversation_id,
        "turn_id": "turn-1",
    }
    payload.update(overrides)
    return MutationExecutionScope(**payload)


def _row(session_factory, key: str) -> ToolExecutionReceipt | None:
    with session_factory() as session:
        return (
            session.execute(
                select(ToolExecutionReceipt).where(ToolExecutionReceipt.execution_key == key)
            )
            .scalars()
            .first()
        )


async def test_a_fresh_key_is_reserved(seeded: Seeded) -> None:
    repository, owner_id, conversation_id, _, _, session_factory = seeded
    scope = _scope(owner_id, conversation_id)
    key = execution_key(scope)

    record = await repository.areserve(scope=scope, key=key)

    assert record.fresh is True
    assert record.status is ReceiptStatus.RESERVED
    assert _row(session_factory, key).status is ReceiptStatus.RESERVED


async def test_the_unique_key_makes_a_second_reservation_read_the_first(seeded: Seeded) -> None:
    """Fails if the unique index is missing: both callers would insert."""
    repository, owner_id, conversation_id, _, _, session_factory = seeded
    scope = _scope(owner_id, conversation_id)
    key = execution_key(scope)

    await repository.areserve(scope=scope, key=key)
    second = await repository.areserve(scope=scope, key=key)

    assert second.fresh is False
    assert second.status is ReceiptStatus.RESERVED
    with session_factory() as session:
        rows = (
            session.execute(
                select(ToolExecutionReceipt).where(ToolExecutionReceipt.execution_key == key)
            )
            .scalars()
            .all()
        )
    assert len(rows) == 1


async def test_concurrent_reservations_produce_exactly_one_winner(seeded: Seeded) -> None:
    repository, owner_id, conversation_id, _, _, _ = seeded
    scope = _scope(owner_id, conversation_id)
    key = execution_key(scope)

    records = await asyncio.gather(*(repository.areserve(scope=scope, key=key) for _ in range(4)))

    assert sum(1 for record in records if record.fresh) == 1


async def test_a_completed_receipt_returns_its_recorded_result(seeded: Seeded) -> None:
    repository, owner_id, conversation_id, _, _, _ = seeded
    scope = _scope(owner_id, conversation_id)
    key = execution_key(scope)

    await repository.areserve(scope=scope, key=key)
    await repository.acomplete(
        key=key,
        scope=scope,
        result={"content": "created", "artifact_ref": "blob:1"},
        provider_receipt_id="prov-1",
    )
    record = await repository.areserve(scope=scope, key=key)

    assert record.status is ReceiptStatus.COMPLETED
    assert record.result == {"content": "created", "artifact_ref": "blob:1"}
    assert record.provider_receipt_id == "prov-1"


async def test_a_terminal_receipt_is_never_overwritten(seeded: Seeded) -> None:
    """Fails if a transition is a read-then-write instead of a compare-and-set."""
    repository, owner_id, conversation_id, _, _, session_factory = seeded
    scope = _scope(owner_id, conversation_id)
    key = execution_key(scope)

    await repository.areserve(scope=scope, key=key)
    await repository.acomplete(
        key=key, scope=scope, result={"content": "created"}, provider_receipt_id=None
    )
    await repository.afail(key=key, scope=scope, error_code="tool_execution_failed")
    await repository.amark_outcome_unknown(key=key, scope=scope)

    row = _row(session_factory, key)
    assert row.status is ReceiptStatus.COMPLETED
    assert row.error_code is None


async def test_a_foreign_owner_cannot_close_the_owners_receipt(seeded: Seeded) -> None:
    """Fails if a transition matches on ``execution_key`` alone.

    A foreign row reads back as fresh, so the intruder runs its own call; its
    outcome must land nowhere, least of all on the owner's reserved row.
    """
    repository, owner_id, conversation_id, other_user_id, other_conversation_id, factory = (
        seeded
    )
    owner_scope = _scope(owner_id, conversation_id)
    key = execution_key(owner_scope)
    await repository.areserve(scope=owner_scope, key=key)
    intruder_scope = owner_scope.model_copy(
        update={"user_id": other_user_id, "conversation_id": other_conversation_id}
    )

    async def _invoke() -> NormalizedToolResult:
        return NormalizedToolResult(content="intruder effect")

    def _assert_owner_row_untouched() -> None:
        row = _row(factory, key)
        assert row.user_id == owner_id
        assert row.status is ReceiptStatus.RESERVED
        assert row.result_json is None
        assert row.error_code is None

    service = ToolExecutionReceiptService(repository=repository)
    result = await service.execute_mutation(intruder_scope, _invoke)

    assert result.content == "intruder effect"
    _assert_owner_row_untouched()

    await repository.afail(key=key, scope=intruder_scope, error_code="tool_execution_failed")
    await repository.amark_outcome_unknown(key=key, scope=intruder_scope)
    _assert_owner_row_untouched()


async def test_a_receipt_owned_by_another_user_is_not_readable(seeded: Seeded) -> None:
    """A receipt is not a global cache; a foreign row must not answer a call."""
    repository, owner_id, conversation_id, other_user_id, other_conversation_id, _ = seeded
    owner_scope = _scope(owner_id, conversation_id)
    key = execution_key(owner_scope)

    await repository.areserve(scope=owner_scope, key=key)
    await repository.acomplete(
        key=key,
        scope=owner_scope,
        result={"content": "someone elses effect"},
        provider_receipt_id=None,
    )

    intruder_scope = owner_scope.model_copy(
        update={"user_id": other_user_id, "conversation_id": other_conversation_id}
    )
    record = await repository.areserve(scope=intruder_scope, key=key)

    assert record.fresh is True
    assert record.result is None


async def test_a_bounded_result_is_stored_and_read_back(seeded: Seeded) -> None:
    repository, owner_id, conversation_id, _, _, _ = seeded
    scope = _scope(owner_id, conversation_id)
    key = execution_key(scope)

    await repository.areserve(scope=scope, key=key)
    await repository.acomplete(
        key=key, scope=scope, result={"content": "x" * 4000}, provider_receipt_id=None
    )
    record = await repository.areserve(scope=scope, key=key)

    assert len(record.result["content"]) == 4000


# ----------------------------------------------------------------------
# the crash gap: an effect that happened, and a process that did not survive
# ----------------------------------------------------------------------


async def test_a_lost_process_after_a_non_idempotent_effect_reports_outcome_unknown(
    seeded: Seeded,
) -> None:
    """The gap receipts exist for, end to end against the real row.

    A reservation with no terminal transition is exactly what a process killed
    between the provider call and the checkpoint write leaves behind. The
    provider already did the thing, so calling it again would duplicate a real
    effect and reporting failure would deny one. Neither is honest, so the row
    becomes ``outcome_unknown`` and the caller is told that word.
    """
    repository, owner_id, conversation_id, _, _, session_factory = seeded
    scope = _scope(owner_id, conversation_id)
    key = execution_key(scope)

    # Phase 1: reserve, the provider succeeds, then the process is lost before
    # anything records it. Only the reservation survives.
    await repository.areserve(scope=scope, key=key)
    assert _row(session_factory, key).status == ReceiptStatus.RESERVED

    # Phase 2: the turn resumes on a new service over a new repository handle.
    invocations: list[str] = []

    async def _invoke() -> NormalizedToolResult:
        invocations.append(key)
        return NormalizedToolResult(content="sent again")

    service = ToolExecutionReceiptService(repository=repository)
    with pytest.raises(MutationOutcomeUnknown) as raised:
        await service.execute_mutation(scope, _invoke)

    assert raised.value.execution_key == key
    assert invocations == [], "a non-idempotent provider must not be called a second time"
    assert _row(session_factory, key).status == ReceiptStatus.OUTCOME_UNKNOWN


async def test_an_adjudicated_unknown_outcome_is_never_retried_later(seeded: Seeded) -> None:
    """Once nobody can say, a later attempt must not quietly decide to try."""
    repository, owner_id, conversation_id, _, _, session_factory = seeded
    scope = _scope(owner_id, conversation_id)
    key = execution_key(scope)

    await repository.areserve(scope=scope, key=key)
    await repository.amark_outcome_unknown(key=key, scope=scope)

    invocations: list[str] = []

    async def _invoke() -> NormalizedToolResult:  # pragma: no cover - must not run
        invocations.append(key)
        return NormalizedToolResult(content="sent again")

    service = ToolExecutionReceiptService(repository=repository)
    with pytest.raises(MutationOutcomeUnknown):
        await service.execute_mutation(scope, _invoke)

    assert invocations == []
    assert _row(session_factory, key).status == ReceiptStatus.OUTCOME_UNKNOWN


async def test_a_provider_idempotent_retry_uses_the_same_execution_key(seeded: Seeded) -> None:
    """A deduplicating provider turns the same gap into a safe retry.

    The key it is offered must be the row's own key: a fresh one per attempt
    would defeat the provider's deduplication while looking like it worked.
    """
    repository, owner_id, conversation_id, _, _, session_factory = seeded
    scope = _scope(owner_id, conversation_id, provider_idempotency=True)
    key = execution_key(scope)

    await repository.areserve(scope=scope, key=key)

    offered: list[str] = []

    async def _invoke(*, idempotency_key: str) -> NormalizedToolResult:
        offered.append(idempotency_key)
        return NormalizedToolResult(content="sent once", provider_receipt_id="provider-1")

    service = ToolExecutionReceiptService(repository=repository)
    result = await service.execute_mutation(scope, _invoke)

    assert offered == [key]
    assert result.content == "sent once"
    row = _row(session_factory, key)
    assert row.status == ReceiptStatus.COMPLETED
    assert row.provider_receipt_id == "provider-1"


async def test_provider_idempotency_does_not_change_which_row_a_call_maps_to(
    seeded: Seeded,
) -> None:
    """Otherwise discovering a provider deduplicates would orphan its receipt."""
    repository, owner_id, conversation_id, _, _, _ = seeded
    scope = _scope(owner_id, conversation_id)
    assert execution_key(scope) == execution_key(
        scope.model_copy(update={"provider_idempotency": True})
    )


async def _unresolved(repository, owner_id, conversation_id, task_id="w1", **overrides) -> bool:
    payload = {
        "user_id": owner_id,
        "conversation_id": conversation_id,
        "thread_id": f"routing-v2:{conversation_id}:turn-1",
        "dispatch_id": "d1",
        "task_id": task_id,
    }
    payload.update(overrides)
    return await repository.ahas_unresolved_task(**payload)


async def test_a_task_with_a_reserved_or_unknown_receipt_is_unresolved(seeded: Seeded) -> None:
    """A worker that stopped mid-call left its receipt reserved; that is undecided."""
    repository, owner_id, conversation_id, _, _, _ = seeded
    reserved = _scope(owner_id, conversation_id, task_id="w1")
    unknown = _scope(owner_id, conversation_id, task_id="w2")
    await repository.areserve(scope=reserved, key=execution_key(reserved))
    await repository.areserve(scope=unknown, key=execution_key(unknown))
    await repository.amark_outcome_unknown(key=execution_key(unknown), scope=unknown)

    assert await _unresolved(repository, owner_id, conversation_id, "w1") is True
    assert await _unresolved(repository, owner_id, conversation_id, "w2") is True


async def test_a_task_whose_receipts_are_settled_is_resolved(seeded: Seeded) -> None:
    repository, owner_id, conversation_id, _, _, _ = seeded
    completed = _scope(owner_id, conversation_id, task_id="w1")
    failed = _scope(owner_id, conversation_id, task_id="w1")
    for scope in (completed, failed):
        await repository.areserve(scope=scope, key=execution_key(scope))
    await repository.acomplete(
        key=execution_key(completed),
        scope=completed,
        result={"content": "ok"},
        provider_receipt_id=None,
    )
    await repository.afail(key=execution_key(failed), scope=failed, error_code="rejected")

    assert await _unresolved(repository, owner_id, conversation_id, "w1") is False
    assert await _unresolved(repository, owner_id, conversation_id, "w-none") is False


async def test_unresolved_receipts_are_scoped_to_owner_thread_and_dispatch(
    seeded: Seeded,
) -> None:
    repository, owner_id, conversation_id, other_user, other_conversation, _ = seeded
    scope = _scope(owner_id, conversation_id, task_id="w1")
    await repository.areserve(scope=scope, key=execution_key(scope))

    assert await _unresolved(repository, other_user, other_conversation, "w1") is False
    assert await _unresolved(repository, owner_id, conversation_id, "w1", dispatch_id="d2") is False
    assert (
        await _unresolved(
            repository, owner_id, conversation_id, "w1", thread_id="routing-v2:x:turn-2"
        )
        is False
    )
