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
from collections.abc import Iterator
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine, delete, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.models.base import Base
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.tool_execution_receipt import ReceiptStatus, ToolExecutionReceipt
from app.models.user import User
from app.repositories.tool_execution_receipt import ToolExecutionReceiptRepository
from app.services.tool_execution_receipt_service import (
    MutationBusy,
    MutationExecutionScope,
    MutationNotAdmitted,
    MutationOutcomeUnknown,
    MutationRejected,
    NormalizedToolResult,
    ToolExecutionReceiptService,
    execution_key,
    operation_digest,
)
from tests.database_isolation import run_on_psycopg_loop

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
        run_on_psycopg_loop(async_engine.dispose())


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
        "operation_digest": operation_digest(tool_id="mcp::write", arguments={"to": "team"}),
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


def _intruding(scope: MutationExecutionScope, user: UUID, conversation: UUID):
    return scope.model_copy(update={"user_id": user, "conversation_id": conversation})


async def test_a_foreign_owner_gets_no_right_to_send(seeded: Seeded) -> None:
    """The key is taken and the row is not theirs, so there is nothing to dispatch under."""
    repository, owner_id, conversation_id, other_user_id, other_conversation_id, factory = (
        seeded
    )
    owner_scope = _scope(owner_id, conversation_id)
    key = execution_key(owner_scope)
    await repository.areserve(scope=owner_scope, key=key)
    intruder = _intruding(owner_scope, other_user_id, other_conversation_id)
    sent: list[str] = []

    async def _invoke() -> NormalizedToolResult:
        sent.append("intruder effect")
        return NormalizedToolResult(content="intruder effect")

    with pytest.raises(MutationNotAdmitted):
        await ToolExecutionReceiptService(repository=repository).execute_mutation(
            intruder, _invoke
        )
    assert await repository.afail(key=key, scope=intruder, error_code="x") is False
    assert await repository.amark_outcome_unknown(key=key, scope=intruder) is False

    assert sent == []
    row = _row(factory, key)
    assert row.user_id == owner_id
    assert row.status is ReceiptStatus.RESERVED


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
    intruder = _intruding(owner_scope, other_user_id, other_conversation_id)

    with pytest.raises(MutationNotAdmitted):
        await repository.areserve(scope=intruder, key=key)
    assert await repository.aread(scope=intruder, key=key) is None


async def test_successful_reclaim_is_replayed(seeded: Seeded) -> None:
    repo, user, conversation, _, _, sessions = seeded
    service = ToolExecutionReceiptService(repository=repo)
    scope = _scope(user, conversation)
    effects: list[str] = []

    async def reject() -> NormalizedToolResult:
        raise MutationRejected("rejected before send")

    async def send() -> NormalizedToolResult:
        effects.append("sent")
        return NormalizedToolResult(content="sent")

    with pytest.raises(MutationRejected):
        await service.execute_mutation(scope, reject)
    for _ in range(2):
        assert (await service.execute_mutation(scope, send)).content == "sent"
    assert effects == ["sent"]
    assert _row(sessions, execution_key(scope)).status == ReceiptStatus.COMPLETED


@pytest.mark.parametrize("mismatched_owner", [False, True])
async def test_a_conversation_the_user_does_not_own_admits_nothing(
    seeded: Seeded, mismatched_owner: bool
) -> None:
    repo, user, _, _, other_conversation, sessions = seeded
    scope = _scope(user, other_conversation if mismatched_owner else uuid4())

    with pytest.raises(MutationNotAdmitted):
        await repo.areserve(scope=scope, key=execution_key(scope))
    assert _row(sessions, execution_key(scope)) is None


@pytest.mark.parametrize(
    "change",
    [
        {"tool_id": "mcp::delete"},
        {"operation_digest": operation_digest(tool_id="mcp::write", arguments={"to": "all"})},
    ],
)
@pytest.mark.parametrize("completed", [False, True])
async def test_a_changed_operation_cannot_use_the_same_call(
    seeded: Seeded, change: dict, completed: bool
) -> None:
    repo, user, conversation, _, _, sessions = seeded
    scope = _scope(user, conversation)
    key = execution_key(scope)
    await repo.areserve(scope=scope, key=key)
    if completed:
        await repo.acomplete(
            key=key, scope=scope, result={"content": "sent"}, provider_receipt_id=None
        )
    else:
        await repo.afail(key=key, scope=scope, error_code="rejected_before_effect")

    with pytest.raises(MutationNotAdmitted):
        await repo.areserve(scope=scope.model_copy(update=change), key=key)
    assert _row(sessions, key).status is not ReceiptStatus.RESERVED


async def test_a_receipt_without_a_fingerprint_never_authorizes_a_send(seeded: Seeded) -> None:
    """Rows older than the column cannot say what was approved."""
    repo, user, conversation, _, _, sessions = seeded
    scope = _scope(user, conversation)
    key = execution_key(scope)
    await repo.areserve(scope=scope, key=key)
    await repo.afail(key=key, scope=scope, error_code="rejected_before_effect")
    with sessions.begin() as session:
        session.execute(
            update(ToolExecutionReceipt)
            .where(ToolExecutionReceipt.execution_key == key)
            .values(operation_digest=None)
        )

    assert (await repo.areserve(scope=scope, key=key)).fresh is False


async def test_two_simultaneous_reclaims_send_once(seeded: Seeded) -> None:
    repo, user, conversation, _, _, sessions = seeded
    scope = _scope(user, conversation)
    key = execution_key(scope)
    await repo.areserve(scope=scope, key=key)
    await repo.afail(key=key, scope=scope, error_code="rejected_before_effect")

    claims = await asyncio.gather(*(repo.areserve(scope=scope, key=key) for _ in range(4)))

    assert [claim.fresh for claim in claims].count(True) == 1
    row = _row(sessions, key)
    assert row.status is ReceiptStatus.RESERVED
    assert row.error_code is None


async def test_a_concurrent_caller_waits_for_the_winner_and_reads_its_result(
    seeded: Seeded,
) -> None:
    """A live reservation is a call in progress, not a lost one."""
    repo, user, conversation, _, _, sessions = seeded
    service = ToolExecutionReceiptService(repository=repo)
    scope = _scope(user, conversation)
    started, release = asyncio.Event(), asyncio.Event()
    effects: list[str] = []

    async def send() -> NormalizedToolResult:
        effects.append("sent")
        started.set()
        await release.wait()
        return NormalizedToolResult(content="sent")

    winner = asyncio.create_task(service.execute_mutation(scope, send))
    await started.wait()
    loser = asyncio.create_task(service.execute_mutation(scope, send))
    await asyncio.sleep(0.1)
    assert not loser.done()
    release.set()

    assert [r.content for r in await asyncio.gather(winner, loser)] == ["sent", "sent"]
    assert effects == ["sent"]
    assert _row(sessions, execution_key(scope)).status is ReceiptStatus.COMPLETED


async def test_waiting_for_another_write_is_bounded(seeded: Seeded) -> None:
    repo, user, conversation, _, _, sessions = seeded
    service = ToolExecutionReceiptService(repository=repo, admission_wait_seconds=0.1)
    first, second = _scope(user, conversation), _scope(user, conversation)
    started, release = asyncio.Event(), asyncio.Event()

    async def hold() -> NormalizedToolResult:
        started.set()
        await release.wait()
        return NormalizedToolResult(content="first")

    async def never() -> NormalizedToolResult:
        raise AssertionError("sent while another write was outstanding")

    holder = asyncio.create_task(service.execute_mutation(first, hold))
    await started.wait()
    with pytest.raises(MutationBusy):
        await service.execute_mutation(second, never)
    release.set()

    assert (await holder).content == "first"
    assert _row(sessions, execution_key(second)) is None


@pytest.mark.parametrize("adjudicated", [False, True])
async def test_an_undecided_write_blocks_every_later_write_of_its_turn(
    seeded: Seeded, adjudicated: bool
) -> None:
    repo, user, conversation, _, _, sessions = seeded
    lost = _scope(user, conversation, task_id="w1")
    await repo.areserve(scope=lost, key=execution_key(lost))
    if adjudicated:
        await repo.amark_outcome_unknown(key=execution_key(lost), scope=lost)
    later = _scope(user, conversation, task_id="w2", dispatch_id="d2")
    sent: list[str] = []

    async def send() -> NormalizedToolResult:
        sent.append("sent")
        return NormalizedToolResult(content="sent")

    service = ToolExecutionReceiptService(repository=repo)
    with pytest.raises(MutationOutcomeUnknown):
        await service.execute_mutation(later, send)

    assert sent == []
    assert _row(sessions, execution_key(later)) is None
    # Another turn of the same conversation is not held up by it.
    other_turn = _scope(user, conversation, turn_id="turn-2", thread_id="routing-v2:c:turn-2")
    assert (await service.execute_mutation(other_turn, send)).content == "sent"


async def test_a_completed_call_is_replayed_even_while_the_turn_is_blocked(
    seeded: Seeded,
) -> None:
    repo, user, conversation, _, _, _ = seeded
    done, lost = _scope(user, conversation), _scope(user, conversation)
    await repo.areserve(scope=done, key=execution_key(done))
    await repo.acomplete(
        key=execution_key(done), scope=done, result={"content": "ok"}, provider_receipt_id=None
    )
    await repo.areserve(scope=lost, key=execution_key(lost))

    async def never() -> NormalizedToolResult:
        raise AssertionError("a completed call was sent again")

    service = ToolExecutionReceiptService(repository=repo)
    assert (await service.execute_mutation(done, never)).content == "ok"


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
    # Its own turn: an undecided write admits no other write in the same one.
    unknown = _scope(owner_id, conversation_id, task_id="w2", turn_id="turn-1b")
    await repository.areserve(scope=reserved, key=execution_key(reserved))
    await repository.areserve(scope=unknown, key=execution_key(unknown))
    await repository.amark_outcome_unknown(key=execution_key(unknown), scope=unknown)

    assert await _unresolved(repository, owner_id, conversation_id, "w1") is True
    assert await _unresolved(repository, owner_id, conversation_id, "w2") is True


async def test_a_task_whose_receipts_are_settled_is_resolved(seeded: Seeded) -> None:
    repository, owner_id, conversation_id, _, _, _ = seeded
    completed = _scope(owner_id, conversation_id, task_id="w1")
    failed = _scope(owner_id, conversation_id, task_id="w1")
    await repository.areserve(scope=completed, key=execution_key(completed))
    await repository.acomplete(
        key=execution_key(completed),
        scope=completed,
        result={"content": "ok"},
        provider_receipt_id=None,
    )
    await repository.areserve(scope=failed, key=execution_key(failed))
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


async def test_a_turn_is_unresolved_while_any_of_its_writes_is(seeded: Seeded) -> None:
    """Whichever worker sent it, and for this owner's turn only."""
    repository, owner_id, conversation_id, other_user, other_conversation, _ = seeded
    scope = _scope(owner_id, conversation_id, task_id="w7", dispatch_id="d7")
    key = execution_key(scope)
    turn = {
        "user_id": owner_id,
        "conversation_id": conversation_id,
        "thread_id": scope.thread_id,
        "turn_id": scope.turn_id,
    }
    assert await repository.aunresolved_in_turn(**turn) == []

    await repository.areserve(scope=scope, key=key)
    assert await repository.aunresolved_in_turn(**turn) == [(key, ReceiptStatus.RESERVED)]
    for elsewhere in (
        {"user_id": other_user, "conversation_id": other_conversation},
        {"thread_id": "routing-v2:x:turn-1"},
        {"turn_id": "turn-2"},
    ):
        assert await repository.aunresolved_in_turn(**{**turn, **elsewhere}) == []

    await repository.amark_outcome_unknown(key=key, scope=scope)
    assert await repository.aunresolved_in_turn(**turn) == [(key, ReceiptStatus.OUTCOME_UNKNOWN)]


async def test_a_turn_with_only_settled_writes_is_resolved(seeded: Seeded) -> None:
    repository, owner_id, conversation_id, _, _, _ = seeded
    scope = _scope(owner_id, conversation_id)
    await repository.areserve(scope=scope, key=execution_key(scope))
    await repository.afail(key=execution_key(scope), scope=scope, error_code="rejected")

    assert (
        await repository.aunresolved_in_turn(
            user_id=owner_id,
            conversation_id=conversation_id,
            thread_id=scope.thread_id,
            turn_id=scope.turn_id,
        )
        == []
    )
