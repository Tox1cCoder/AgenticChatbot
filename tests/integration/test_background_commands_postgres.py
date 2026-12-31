"""Approve, reconnect, continue and stop: each accepted once, whoever dies next.

A command is a row, a state change and a scheduling intent in one transaction. The
races are run against PostgreSQL, and what the winner did is then counted in the
world outside, not in the return values.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage

import app.ai.workflow.background_tools as background_tools
from app.ai.deferred_tool_state import reset_deferred_tool_state
from app.core.config import settings
from app.core.exceptions import (
    ConversationTurnConflictError,
    CustomHTTPException,
    IdempotencyKeyConflictError,
    ResourceNotFoundException,
)
from app.factories.message_factory import MessageFactory
from app.models.client_device import ClientDevice
from app.models.enums import MessageRole
from app.models.generation import (
    APPROVAL_PAUSE_REASON,
    Generation,
    GenerationCommand,
    GenerationCommandAction,
    GenerationStatus,
    GenerationWork,
    WorkOperation,
)
from app.models.hitl_interrupt import HITLInterrupt, HITLInterruptStatus
from app.models.tool_execution_receipt import ReceiptStatus, ToolExecutionReceipt
from app.repositories.background_commands import ControlCommand
from app.repositories.hitl_interrupt import HITLInterruptRepository
from app.schemas.generation import CreateGeneration
from app.schemas.message import MessageCreate
from app.services.background_runner import RunnerTiming
from app.services.client_runtime_store import InMemoryClientRuntimeStore
from app.services.generation_control_bus import InMemoryGenerationControlBus
from app.services.generation_control_service import (
    ContinuationUnavailable,
    GenerationNotFound,
    IllegalTransition,
    StaleCommand,
)
from tests.background_command_support import (
    Decisions,
    asked,
    commands,
    continue_,
    continue_request,
    control,
    new_key,
    resume,
    resume_request,
    stop,
)
from tests.background_effects_support import (
    Specialist,
    approval_for,
    calls,
    server_tool,
    specialist_graph,
)
from tests.background_turn_support import Crash, Script, _turn_graph, worker
from tests.durable_chat_support import DurableChat, durable_chat, open_engines

pytestmark = pytest.mark.selector_event_loop

SECRET = "the-merger-is-on-friday"


@pytest.fixture(scope="module")
def engines():
    with open_engines() as opened:
        yield opened


@pytest.fixture()
def chat(engines, tmp_path):
    with durable_chat(engines, tmp_path) as opened:
        yield opened


@pytest.fixture(autouse=True)
def quiet_world(monkeypatch):
    async def nothing(**_):
        return []

    async def no_manager():
        return None

    monkeypatch.setattr("app.services.message_service.generate_follow_up_suggestions", nothing)
    monkeypatch.setattr("app.ai.mcp_registry.get_global_mcp_manager", no_manager)
    monkeypatch.setattr(settings, "enable_client_runtime_bridge", False)
    monkeypatch.setattr(background_tools, "_DEVICE_GRACE_SECONDS", 0.1)
    monkeypatch.setattr(background_tools, "_DEVICE_POLL_SECONDS", 0.02)
    reset_deferred_tool_state()


# --- turns to give commands to ----------------------------------------------------------


async def _accepted(chat: DurableChat, **submission) -> UUID:
    snapshot = await chat.service().submit(
        user_id=chat.owner_id, request=chat.submission(**submission)
    )
    return snapshot.generation_id


async def _run(chat: DurableChat, generation_id: UUID, script, prepare=None) -> str:
    graph = specialist_graph if isinstance(script, Specialist) else _turn_graph
    async with worker(chat, script, graph) as process:
        if prepare is not None:
            prepare(process)
        return await process.run(generation_id)


async def _crash(chat: DurableChat, generation_id: UUID, script, prepare=None) -> None:
    with pytest.raises(BaseException) as died:
        await _run(chat, generation_id, script, prepare)
    assert died.group_contains(Crash)
    _abandon(chat, generation_id)


def _abandon(chat: DurableChat, generation_id: UUID) -> None:
    past = chat.database_now() - timedelta(seconds=1)
    chat.set(GenerationWork, generation_id, lease_expires_at=past, next_dispatch_at=past)
    reset_deferred_tool_state()


def _dies_at(name: str):
    """A worker that dies on reaching this step of its executor."""

    def prepare(process) -> None:
        def die(*_args):
            raise Crash

        setattr(process.executor, name, die)

    return prepare


def _mail(world: list[str], *sends: tuple[str, str], **overrides) -> Specialist:
    """An assistant that sends each ``(text, call id)`` and then answers."""

    def send(text: str) -> str:
        world.append(text)
        return f"Sent: {text}"

    steps = [calls(("send_mail", {"text": text}, call_id)) for text, call_id in sends]
    values = {
        "steps": [*steps, AIMessage(content="It is done.")],
        "tools": lambda _request: [server_tool("send_mail", send)],
        "policy": approval_for("send_mail"),
        **overrides,
    }
    return Specialist(**values)


async def _waiting_for_approval(chat: DurableChat, *sends) -> tuple[UUID, Specialist, list[str]]:
    world: list[str] = []
    script = _mail(world, *(sends or [("hello", "call-1")]))
    generation_id = await _accepted(chat)
    await _run(chat, generation_id, script)
    assert chat.generation(generation_id).continuation_block_reason == APPROVAL_PAUSE_REASON
    assert world == []
    return generation_id, script, world


def _device(chat: DurableChat) -> UUID:
    device_id = uuid4()
    with chat.engines.sync.begin() as session:
        session.add(
            ClientDevice(
                id=device_id,
                user_id=chat.owner_id,
                device_identifier=str(device_id),
                display_name="Laptop",
            )
        )
    return device_id


async def _out_of_budget(chat: DurableChat, *, epoch: int = 4) -> tuple[UUID, Script]:
    script = Script(
        partial={
            "generation_id": "",
            "logical_turn_id": "turn",
            "execution_epoch": epoch,
            "active_agent_id": "planning_agent",
            "validated_content": "The first half.",
        }
    )
    generation_id = await _accepted(chat)
    await _run(chat, generation_id, script)
    assert chat.generation(generation_id).continuation_available is True
    return generation_id, script


def _reply(chat: DurableChat):
    (reply,) = [row for row in chat.message_rows() if row.sender == MessageRole.assistant]
    return reply


def _commands(chat: DurableChat, generation_id: UUID) -> list[GenerationCommand]:
    return chat.rows(GenerationCommand, GenerationCommand.generation_id == generation_id)


def _refusals(results) -> list[Exception]:
    return [result for result in results if isinstance(result, Exception)]


# --- a decision -------------------------------------------------------------------------


async def test_an_accepted_decision_is_stored_with_the_intent_to_act_on_it(chat):
    generation_id, _, _ = await _waiting_for_approval(chat)
    used = {**chat.work(generation_id).usage_counters, "active_seconds": 900}
    chat.set(
        GenerationWork,
        generation_id,
        recovery_count=2,
        deadline_at=chat.database_now(),
        usage_counters=used,
    )
    before = chat.generation(generation_id)

    snapshot = await resume(chat, generation_id, "edit", args={"text": SECRET})

    after, work = chat.generation(generation_id), chat.work(generation_id)
    assert (snapshot.status, snapshot.phase) == (GenerationStatus.RUNNING, "queued")
    assert snapshot.pending_action is None
    assert after.version == before.version + 1 == snapshot.version
    assert after.execution_epoch == before.execution_epoch
    assert after.continuation_block_reason is None
    assert work.operation == WorkOperation.RESUME.value
    assert work.next_dispatch_at <= chat.database_now()
    # A new operation has its own time and its own recoveries.
    assert (work.lease_token, work.deadline_at, work.recovery_count) == (None, None, 0)
    assert work.usage_counters["active_seconds"] == 0
    assert work.pending_decision and SECRET not in work.pending_decision
    assert asked(chat, generation_id).status is HITLInterruptStatus.RESOLVING
    assert asked(chat, generation_id).resolved_by_user_id == chat.owner_id
    assert chat.published == [generation_id, generation_id]
    (command,) = _commands(chat, generation_id)
    assert command.completed_at is not None
    assert SECRET not in str(command.result)
    # History stops offering what has been decided.
    assert "interrupt" not in _reply(chat).message_metadata


@pytest.mark.parametrize(
    ("decision", "overrides", "sent"),
    [
        ("approve", {}, ["hello"]),
        ("edit", {"args": {"text": "goodbye"}}, ["goodbye"]),
        ("reject", {}, []),
    ],
)
async def test_a_decision_is_carried_out_by_whichever_worker_comes(
    chat, decision, overrides, sent
):
    generation_id, script, world = await _waiting_for_approval(chat)
    await resume(chat, generation_id, decision, **overrides)

    assert await _run(chat, generation_id, script) == "finished"

    assert world == sent
    reply, work = _reply(chat), chat.work(generation_id)
    assert reply.content == "It is done."
    assert chat.generation(generation_id).status is GenerationStatus.COMPLETED
    assert (work.pending_decision, work.interrupt_id) == (None, None)
    (record,) = chat.rows(HITLInterrupt, HITLInterrupt.user_id == chat.owner_id)
    assert record.status is HITLInterruptStatus.RESOLVED


async def test_a_worker_that_dies_with_the_decision_leaves_it_to_the_next(chat):
    generation_id, script, world = await _waiting_for_approval(chat)
    await resume(chat, generation_id)

    await _crash(chat, generation_id, script, _dies_at("_advance"))
    assert world == []
    assert await _run(chat, generation_id, script) == "finished"

    assert world == ["hello"]
    assert len(_commands(chat, generation_id)) == 1


@pytest.mark.parametrize("second_id", ["call-2", "call-1"])
async def test_a_used_decision_does_not_answer_the_next_question(chat, second_id):
    """The worker dies between asking again and saying so. Some providers reuse call ids."""
    generation_id, script, world = await _waiting_for_approval(
        chat, ("hello", "call-1"), ("delete everything", second_id)
    )
    await resume(chat, generation_id)

    await _crash(chat, generation_id, script, _dies_at("_approval_reply"))
    await _run(chat, generation_id, script)

    assert world == ["hello"]
    assert chat.generation(generation_id).continuation_block_reason == APPROVAL_PAUSE_REASON
    (request,) = asked(chat, generation_id).action_requests_json
    assert request["args"] == {"text": "delete everything"}
    assert asked(chat, generation_id).status is HITLInterruptStatus.PENDING


async def test_an_answer_that_was_changed_in_storage_is_not_used(chat):
    generation_id, script, world = await _waiting_for_approval(chat)
    await resume(chat, generation_id)
    stored = chat.work(generation_id).pending_decision
    chat.set(GenerationWork, generation_id, pending_decision=stored[:-6] + "AAAA==")

    assert await _run(chat, generation_id, script) == "failed"
    assert world == []


async def test_an_answer_belongs_to_the_job_it_was_given_to(chat, engines, tmp_path):
    generation_id, script, world = await _waiting_for_approval(chat)
    await resume(chat, generation_id)
    with durable_chat(engines, tmp_path) as other:
        other_id, _, _ = await _waiting_for_approval(other)
        await resume(other, other_id)
        foreign = other.work(other_id).pending_decision
    chat.set(GenerationWork, generation_id, pending_decision=foreign)

    assert await _run(chat, generation_id, script) == "failed"
    assert world == []


async def test_two_people_deciding_at_once_leave_one_decision(chat):
    generation_id, script, world = await _waiting_for_approval(chat)
    requests = [resume_request(chat, generation_id, kind) for kind in ("approve", "reject")]

    results = await asyncio.gather(
        *(
            commands(chat).resume(
                user_id=chat.owner_id, generation_id=generation_id, request=request
            )
            for request in requests
        ),
        return_exceptions=True,
    )

    (refused,) = _refusals(results)
    assert isinstance(refused, StaleCommand)
    assert len(_commands(chat, generation_id)) == 1
    await _run(chat, generation_id, script)
    approved = not isinstance(results[0], Exception)
    assert world == (["hello"] if approved else [])


async def test_a_repeated_decision_returns_what_the_first_one_did(chat):
    generation_id, script, world = await _waiting_for_approval(chat)
    request = resume_request(chat, generation_id)
    audit = Decisions()

    async def send():
        return await commands(chat, audit).resume(
            user_id=chat.owner_id, generation_id=generation_id, request=request
        )

    first, second = await asyncio.gather(send(), send())
    await _run(chat, generation_id, script)
    delivered = len(chat.published)
    late = await send()
    assert len(chat.published) == delivered

    assert first == second == late
    assert world == ["hello"]
    assert len(_commands(chat, generation_id)) == 1
    # The audit trail has one decision too, with what was asked.
    (written,) = audit.written
    assert (written["tool_call_id"], written["original_args"]) == ("call-1", {"text": "hello"})


async def test_a_changed_decision_under_the_same_key_conflicts(chat):
    generation_id, _, _ = await _waiting_for_approval(chat)
    key, version = new_key(), chat.generation(generation_id).version
    same = {"idempotencyKey": key, "expectedVersion": version}
    await resume(chat, generation_id, "reject", **same)

    with pytest.raises(IdempotencyKeyConflictError):
        await resume(chat, generation_id, "approve", **same)
    with pytest.raises(IdempotencyKeyConflictError):
        await commands(chat).continue_(
            user_id=chat.owner_id,
            generation_id=generation_id,
            request=continue_request(chat, generation_id, continuationId=uuid4(), **same),
        )


@pytest.mark.parametrize(
    ("decisions", "code"),
    [
        ([], "INTERRUPT_INCOMPLETE_DECISIONS"),
        ([{"type": "approve", "toolCallId": "call-9"}], "INTERRUPT_UNKNOWN_DECISION"),
    ],
)
async def test_an_incomplete_decision_changes_nothing(chat, decisions, code):
    generation_id, _, _ = await _waiting_for_approval(chat)

    with pytest.raises(CustomHTTPException) as refused:
        await resume(chat, generation_id, decisions=decisions)

    assert (refused.value.status_code, refused.value.error_code) == (422, code)
    assert chat.generation(generation_id).status is GenerationStatus.CONTINUABLE
    assert asked(chat, generation_id).status is HITLInterruptStatus.PENDING
    assert _commands(chat, generation_id) == []


async def test_a_decision_about_another_interrupt_is_refused(chat):
    generation_id, _, _ = await _waiting_for_approval(chat)
    with pytest.raises(IllegalTransition):
        await resume(chat, generation_id, interruptId="another-interrupt")
    assert chat.work(generation_id).pending_decision is None


async def test_a_stranger_cannot_decide_and_learns_nothing(chat):
    generation_id, _, _ = await _waiting_for_approval(chat)
    request = resume_request(chat, generation_id)
    foreign = request.model_copy(update={"conversation_id": chat.stranger_conversation_id})

    with pytest.raises(ResourceNotFoundException):
        await commands(chat).resume(
            user_id=chat.stranger_id, generation_id=generation_id, request=request
        )
    with pytest.raises(GenerationNotFound):
        await commands(chat).resume(
            user_id=chat.stranger_id, generation_id=generation_id, request=foreign
        )
    assert chat.generation(generation_id).status is GenerationStatus.CONTINUABLE


async def test_a_request_somebody_else_answered_is_not_answered_again(chat):
    generation_id, _, _ = await _waiting_for_approval(chat)
    chat.set(HITLInterrupt, asked(chat, generation_id).id, status=HITLInterruptStatus.RESOLVED)

    with pytest.raises(IllegalTransition):
        await resume(chat, generation_id)
    assert chat.generation(generation_id).status is GenerationStatus.CONTINUABLE


async def test_a_command_is_for_the_owner_of_the_job(chat):
    """Even one that names the right conversation, from a caller that did not check."""
    generation_id = await _accepted(chat)
    command = ControlCommand(
        generation_id=generation_id,
        user_id=chat.stranger_id,
        conversation_id=chat.conversation_id,
        key=new_key(),
        expected_version=chat.generation(generation_id).version,
    )

    with pytest.raises(GenerationNotFound):
        await chat.repository.astop(command)
    assert await chat.repository.afind_command(command, GenerationCommandAction.STOP) is None
    assert chat.generation(generation_id).status is GenerationStatus.STARTING


async def test_an_approval_does_not_outlive_the_next_message(chat):
    """The conversation moved on; the action was proposed for an earlier state of it."""
    generation_id, _, world = await _waiting_for_approval(chat)
    await chat.messages.acreate(
        MessageFactory.create_from_schema_with_role(
            MessageCreate(conversation_id=chat.conversation_id, content="Never mind."),
            MessageRole.user,
        )
    )

    with pytest.raises(IllegalTransition) as refused:
        await resume(chat, generation_id)

    assert refused.value.detail["reason"] == "conversation_moved_on"
    assert chat.generation(generation_id).status is GenerationStatus.CONTINUABLE
    assert world == []


async def test_an_expired_approval_ends_the_job(chat):
    generation_id, _, _ = await _waiting_for_approval(chat)
    thread_id = chat.generation(generation_id).checkpoint_thread_id
    chat.set(
        HITLInterrupt,
        asked(chat, generation_id).id,
        expires_at=chat.database_now() - timedelta(seconds=1),
    )
    record_id = asked(chat, generation_id).id

    with pytest.raises(CustomHTTPException) as refused:
        await resume(chat, generation_id)

    assert (refused.value.status_code, refused.value.error_code) == (410, "INTERRUPT_EXPIRED")
    _assert_expired(chat, generation_id, record_id)
    assert chat.repository.held_threads([thread_id]) == set()


async def test_the_cleanup_ends_jobs_whose_approval_expired(chat):
    generation_id, _, _ = await _waiting_for_approval(chat)
    record_id = asked(chat, generation_id).id
    chat.repository.end_expired_approvals()
    assert chat.generation(generation_id).status is GenerationStatus.CONTINUABLE

    # Another route may have noticed the time first.
    chat.set(HITLInterrupt, record_id, status=HITLInterruptStatus.EXPIRED)
    assert chat.repository.end_expired_approvals() >= 1

    _assert_expired(chat, generation_id, record_id)


def _assert_expired(chat, generation_id, record_id) -> None:
    generation, reply = chat.generation(generation_id), _reply(chat)
    assert (generation.status, generation.terminal_reason) == (
        GenerationStatus.FAILED,
        "approval_expired",
    )
    (record,) = chat.rows(HITLInterrupt, HITLInterrupt.id == record_id)
    assert record.status is HITLInterruptStatus.EXPIRED
    assert "interrupt" not in reply.message_metadata
    assert "expired" in reply.content


async def test_a_reconnected_device_does_not_cancel_a_background_approval(chat):
    """The worker asks again when it finds the connection changed. Expiring ends the job."""
    generation_id, _, _ = await _waiting_for_approval(chat)
    device_id = _device(chat)
    chat.set(HITLInterrupt, asked(chat, generation_id).id, session_id="old")
    chat.set(HITLInterrupt, asked(chat, generation_id).id, device_id=device_id)

    expired = HITLInterruptRepository(chat.engines.sync).expire_stale_client_tool_interrupts(
        device_id=device_id, current_session_id="new"
    )

    assert expired == 0
    assert asked(chat, generation_id).status is HITLInterruptStatus.PENDING


async def test_a_custom_agent_detached_during_the_pause_is_not_resumed(chat):
    generation_id, script, world = await _waiting_for_approval(chat)
    chat.set(Generation, generation_id, active_agent_id="custom:gone")
    await resume(chat, generation_id)

    def detached(process) -> None:
        def refuse(_owner, _conversation, agent_id):
            assert agent_id == "custom:gone"
            raise CustomHTTPException(409, "gone", "CUSTOM_AGENT_RESUME_CONFLICT")

        process.messages._revalidate_resume_custom_agent = refuse

    assert await _run(chat, generation_id, script, detached) == "failed"
    assert world == []
    generation = chat.generation(generation_id)
    assert generation.terminal_reason == "CUSTOM_AGENT_RESUME_CONFLICT"
    (record,) = chat.rows(HITLInterrupt, HITLInterrupt.user_id == chat.owner_id)
    assert record.status is HITLInterruptStatus.FAILED
    # The request is gone from history, and the reply says how it ended.
    assert "interrupt" not in _reply(chat).message_metadata
    assert _reply(chat).content


# --- continue ---------------------------------------------------------------------------


async def test_continue_opens_one_epoch_from_where_the_graph_stopped(chat):
    generation_id, script = await _out_of_budget(chat, epoch=4)
    before = chat.generation(generation_id)

    snapshot = await continue_(chat, generation_id)

    after = chat.generation(generation_id)
    assert snapshot.status is after.status is GenerationStatus.CONTINUING
    assert (after.execution_epoch, after.version) == (5, before.version + 1)
    assert (after.continuation_available, after.continuation_id) == (False, None)
    assert chat.work(generation_id).operation == WorkOperation.CONTINUE.value
    # The partial stays readable while the rest is written.
    assert _reply(chat).content == "The first half."

    assert await _run(chat, generation_id, script) == "finished"
    # The graph is told the epoch it paused in, not the one just opened.
    assert script.resumed == [
        {
            "action": "continue",
            "continuation_id": str(before.continuation_id),
            "expected_epoch": 4,
        }
    ]
    done = chat.generation(generation_id)
    assert (done.status, done.execution_epoch) == (GenerationStatus.COMPLETED_PARTIAL, 5)
    assert _reply(chat).content == "Both pieces are done."


async def test_a_continuation_is_used_once(chat):
    generation_id, _ = await _out_of_budget(chat)
    requests = [continue_request(chat, generation_id) for _ in range(2)]

    results = await asyncio.gather(
        *(
            commands(chat).continue_(
                user_id=chat.owner_id, generation_id=generation_id, request=request
            )
            for request in requests
        ),
        return_exceptions=True,
    )

    (refused,) = _refusals(results)
    assert isinstance(refused, StaleCommand)
    assert chat.generation(generation_id).execution_epoch == 5


async def test_a_continuation_nobody_offered_is_refused(chat):
    generation_id, _ = await _out_of_budget(chat)
    with pytest.raises(ContinuationUnavailable):
        await continue_(chat, generation_id, continuationId=uuid4())
    with pytest.raises(IllegalTransition):
        await resume(chat, generation_id, None, interruptId="anything")
    assert chat.generation(generation_id).execution_epoch == 4


async def test_death_during_a_continuation_does_not_open_another_epoch(chat):
    generation_id, script = await _out_of_budget(chat)
    await continue_(chat, generation_id)

    await _crash(chat, generation_id, script, _dies_at("_advance"))
    assert await _run(chat, generation_id, script) == "finished"

    assert len(script.resumed) == 1
    assert chat.generation(generation_id).execution_epoch == 5


async def test_a_continuation_does_not_answer_the_next_budget_pause(chat):
    """The rest ran out of budget as well, and its worker died before saying so."""
    generation_id, script = await _out_of_budget(chat, epoch=4)
    await continue_(chat, generation_id)
    script.partials = [{**script.partial, "execution_epoch": 5}]

    await _crash(chat, generation_id, script, _dies_at("_partial_reply"))
    await _run(chat, generation_id, script)

    generation = chat.generation(generation_id)
    assert generation.status is GenerationStatus.CONTINUABLE
    assert (generation.continuation_available, generation.execution_epoch) == (True, 5)


async def test_what_was_already_searched_is_remembered_across_a_continuation(chat, monkeypatch):
    generation_id, script = await _out_of_budget(chat)
    turn_id = chat.generation(generation_id).logical_turn_id
    chat.set(Generation, generation_id, research_accounting={"searches": ["a"]})
    installed = []
    monkeypatch.setattr(
        "app.ai.research_budget.install_research_budget",
        lambda payload, **identity: installed.append((payload, identity)),
    )
    await continue_(chat, generation_id)
    await _run(chat, generation_id, script)

    assert installed == [
        (
            {"searches": ["a"]},
            {"logical_turn_id": turn_id, "conversation_id": str(chat.conversation_id)},
        )
    ]


async def test_an_unreadable_research_record_ends_the_continuation(chat):
    generation_id, script = await _out_of_budget(chat)
    chat.set(Generation, generation_id, research_accounting={"unknown": "shape"})
    await continue_(chat, generation_id)

    assert await _run(chat, generation_id, script) == "failed"
    assert chat.generation(generation_id).terminal_reason == "research_accounting_unreadable"
    assert script.resumed == []
    # The first half was an answer in its own right.
    assert _reply(chat).content == "The first half."


async def test_continue_and_a_new_message_do_not_both_start(chat):
    generation_id, _ = await _out_of_budget(chat)
    impatient = commands(chat, turn_coordinator=chat.new_coordinator(timeout_seconds=0.2))
    request = continue_request(chat, generation_id)

    async with chat.new_coordinator().hold(str(chat.conversation_id), request_id="foreground"):
        with pytest.raises(ConversationTurnConflictError):
            await impatient.continue_(
                user_id=chat.owner_id, generation_id=generation_id, request=request
            )
    assert _commands(chat, generation_id) == []

    # Without the lock, the index that admits one active turn still decides.
    await chat.generations.acreate(
        CreateGeneration(
            conversation_id=chat.conversation_id,
            user_id=chat.owner_id,
            logical_turn_id=str(uuid4()),
            checkpoint_thread_id="foreground",
        )
    )
    with pytest.raises(ConversationTurnConflictError):
        await impatient.continue_(
            user_id=chat.owner_id, generation_id=generation_id, request=request
        )
    assert _commands(chat, generation_id) == []
    assert chat.generation(generation_id).continuation_available is True


async def test_a_repeat_is_answered_while_another_turn_runs(chat):
    generation_id, script = await _out_of_budget(chat)
    request = continue_request(chat, generation_id)
    impatient = commands(chat, turn_coordinator=chat.new_coordinator(timeout_seconds=0.2))

    async def send():
        return await impatient.continue_(
            user_id=chat.owner_id, generation_id=generation_id, request=request
        )

    first = await send()
    await _run(chat, generation_id, script)
    async with chat.new_coordinator().hold(str(chat.conversation_id), request_id="foreground"):
        assert await send() == first


# --- a device ---------------------------------------------------------------------------


async def _waiting_for_a_device(chat, monkeypatch) -> tuple[UUID, Script, list]:
    """A turn that has not begun, because its device was not there."""
    device_id = _device(chat)
    sessions: list = [None]
    monkeypatch.setattr(settings, "enable_client_runtime_bridge", True)
    # Checking the request reads the shared store, which would be the configured Redis.
    monkeypatch.setattr(
        "app.services.client_runtime_store._store", InMemoryClientRuntimeStore()
    )
    for service in ("background_turn", "background_generation"):
        monkeypatch.setattr(
            f"app.services.{service}.get_active_client_runtime_session",
            lambda **_: sessions[-1],
        )
    generation_id = await _accepted(chat, deviceId=device_id)
    script = Script()
    await _run(chat, generation_id, script)
    assert script.asked == []
    return generation_id, script, sessions


async def test_a_turn_that_waited_for_its_device_starts_when_told_to(chat, monkeypatch):
    generation_id, script, sessions = await _waiting_for_a_device(chat, monkeypatch)
    request = resume_request(chat, generation_id, None)
    service = commands(chat)
    with pytest.raises(CustomHTTPException) as offline:
        await service.resume(user_id=chat.owner_id, generation_id=generation_id, request=request)
    assert (offline.value.status_code, offline.value.error_code) == (
        409,
        "BACKGROUND_DEVICE_OFFLINE",
    )
    assert _commands(chat, generation_id) == []
    sessions.append(SimpleNamespace(session_id="s", tool_catalog_version=1))

    snapshot = await service.resume(
        user_id=chat.owner_id, generation_id=generation_id, request=request
    )
    assert snapshot.status is GenerationStatus.RUNNING
    assert "waiting_for_device" not in _reply(chat).message_metadata

    assert await _run(chat, generation_id, script) == "finished"
    assert _reply(chat).content == "Both pieces are done."


async def test_reconnecting_approves_nothing(chat, monkeypatch):
    generation_id, _, _ = await _waiting_for_a_device(chat, monkeypatch)
    with pytest.raises(CustomHTTPException) as refused:
        await resume(
            chat,
            generation_id,
            None,
            decisions=[{"type": "approve", "toolCallId": "call-1"}],
        )
    assert (refused.value.status_code, refused.value.error_code) == (
        422,
        "INTERRUPT_UNKNOWN_DECISION",
    )
    assert chat.generation(generation_id).status is GenerationStatus.CONTINUABLE


# --- stop -------------------------------------------------------------------------------


async def test_stopping_a_queued_job_needs_no_worker(chat):
    generation_id = await _accepted(chat)
    key = new_key()

    stopped = await stop(chat, generation_id, key=key, version=1)
    again = await stop(chat, generation_id, key=key, version=1)

    assert stopped == again
    assert (stopped.status, stopped.phase) == (GenerationStatus.STOPPED, "finished")
    assert chat.work(generation_id).next_dispatch_at is None
    assert await _run(chat, generation_id, Script()) == "not_claimed"
    assert len(_commands(chat, generation_id)) == 1


async def test_a_running_job_is_told_after_the_stop_is_on_record(chat):
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    bus, heard = InMemoryGenerationControlBus(), []

    async def hear(signal):
        heard.append((signal.generation_id, chat.generation(generation_id).status))

    await bus.subscribe(hear)
    snapshot = await stop(chat, generation_id, bus=bus)
    again = await stop(chat, generation_id)

    assert snapshot.status is GenerationStatus.STOP_REQUESTED
    assert again.version == snapshot.version
    assert heard == [(generation_id, GenerationStatus.STOP_REQUESTED)]
    assert await chat.repository.arenew(lease) is False


async def test_a_worker_that_never_hears_the_signal_still_stops(chat):
    """Redis lost the message. The next renewal reads it from the row."""
    generation_id = await _accepted(chat)
    reached, script = asyncio.Event(), Script()

    async def hang(step: str) -> None:
        if step == "model":
            reached.set()
            await asyncio.sleep(60)

    script.before = hang

    def hurry(process) -> None:
        process.runner._timing = RunnerTiming(renew_seconds=0.05, tick_seconds=0.02)

    running = asyncio.create_task(_run(chat, generation_id, script, hurry))
    await asyncio.wait_for(reached.wait(), 10)
    requested = await stop(chat, generation_id)
    assert await asyncio.wait_for(running, 10) == "stopped"

    assert requested.status is GenerationStatus.STOP_REQUESTED
    snapshot = await chat.generations.aget_owned(
        generation_id, chat.owner_id, chat.conversation_id
    )
    assert (snapshot.status, snapshot.terminal_reason) == (GenerationStatus.STOPPED, "stopped")
    assert [row.sender for row in chat.message_rows()] == [MessageRole.user]
    assert chat.work(generation_id).lease_token is None


@pytest.mark.parametrize("uncertain", [False, True])
async def test_stopping_a_job_whose_worker_died_settles_it(chat, uncertain):
    generation_id = await _accepted(chat)
    await chat.repository.aclaim(generation_id)
    _abandon(chat, generation_id)
    if uncertain:
        _write_in_flight(chat, generation_id)

    snapshot = await stop(chat, generation_id)

    assert snapshot.status is GenerationStatus.STOPPED
    assert snapshot.phase == ("needs_review" if uncertain else "finished")
    replies = [row for row in chat.message_rows() if row.sender == MessageRole.assistant]
    assert [bool(row.message_metadata["needs_review"]) for row in replies] == [True] * uncertain


def _write_in_flight(chat: DurableChat, generation_id: UUID) -> None:
    generation = chat.generation(generation_id)
    with chat.engines.sync.begin() as session:
        session.add(
            ToolExecutionReceipt(
                execution_key=uuid4().hex,
                user_id=chat.owner_id,
                conversation_id=chat.conversation_id,
                turn_id=generation.logical_turn_id,
                thread_id=generation.checkpoint_thread_id,
                dispatch_id=uuid4().hex,
                task_id="w1",
                tool_call_id="call-1",
                qualified_tool_id="office::send_mail",
                status=ReceiptStatus.OUTCOME_UNKNOWN,
            )
        )


async def test_stopping_a_paused_job_withdraws_its_question(chat):
    generation_id, _, world = await _waiting_for_approval(chat)
    record_id, version = asked(chat, generation_id).id, chat.generation(generation_id).version
    decision = resume_request(chat, generation_id)

    snapshot = await stop(chat, generation_id)

    assert snapshot.status is GenerationStatus.COMPLETED_PARTIAL
    assert (snapshot.version, snapshot.terminal_reason) == (version + 1, "stopped_partial")
    (record,) = chat.rows(HITLInterrupt, HITLInterrupt.id == record_id)
    assert record.status is HITLInterruptStatus.EXPIRED
    reply = _reply(chat)
    assert "interrupt" not in reply.message_metadata and reply.content
    with pytest.raises(StaleCommand):
        await commands(chat).resume(
            user_id=chat.owner_id, generation_id=generation_id, request=decision
        )
    assert world == []


async def test_stopping_an_unfinished_answer_keeps_it(chat):
    generation_id, _ = await _out_of_budget(chat)
    snapshot = await stop(chat, generation_id)

    assert snapshot.status is GenerationStatus.COMPLETED_PARTIAL
    assert snapshot.continuation_available is False
    reply = _reply(chat)
    assert reply.content == "The first half."
    assert "continuable" not in reply.message_metadata


async def test_stopping_after_the_approval_takes_the_decision_back(chat):
    generation_id, script, world = await _waiting_for_approval(chat)
    await resume(chat, generation_id)

    snapshot = await stop(chat, generation_id)

    assert snapshot.status is GenerationStatus.STOPPED
    assert chat.work(generation_id).pending_decision is None
    (record,) = chat.rows(HITLInterrupt, HITLInterrupt.user_id == chat.owner_id)
    assert record.status is HITLInterruptStatus.FAILED
    assert _reply(chat).content
    assert await _run(chat, generation_id, script) == "not_claimed"
    assert world == []


async def test_stop_and_approval_at_once_have_one_winner(chat):
    generation_id, script, world = await _waiting_for_approval(chat)
    version = chat.generation(generation_id).version
    request = resume_request(chat, generation_id)

    stopped, approved = await asyncio.gather(
        stop(chat, generation_id, version=version),
        commands(chat).resume(
            user_id=chat.owner_id, generation_id=generation_id, request=request
        ),
        return_exceptions=True,
    )

    (refused,) = _refusals([stopped, approved])
    assert isinstance(refused, StaleCommand)
    await _run(chat, generation_id, script)
    assert world == ([] if approved is refused else ["hello"])


async def test_stopping_a_finished_job_reports_where_it_landed(chat):
    generation_id = await _accepted(chat)
    await _run(chat, generation_id, Script())

    snapshot = await stop(chat, generation_id, version=1)

    assert snapshot.status is GenerationStatus.COMPLETED
    assert _commands(chat, generation_id) == []


async def test_a_stop_reaches_a_job_that_a_worker_moved_on(chat):
    """The page still showed it as queued when the person pressed Stop."""
    generation_id = await _accepted(chat)
    seen = chat.generation(generation_id).version
    await chat.repository.aclaim(generation_id)
    assert chat.generation(generation_id).version > seen

    snapshot = await stop(chat, generation_id, version=seen)
    again = await stop(chat, generation_id, version=seen)

    assert snapshot.status is again.status is GenerationStatus.STOP_REQUESTED


async def test_a_stop_from_before_an_answer_does_not_undo_it(chat):
    """Another tab approved since. Its person has not asked for that to be stopped."""
    generation_id, _, _ = await _waiting_for_approval(chat)
    seen = chat.generation(generation_id).version
    await resume(chat, generation_id)

    with pytest.raises(StaleCommand):
        await stop(chat, generation_id, version=seen)

    assert chat.generation(generation_id).status is GenerationStatus.RUNNING


async def test_a_job_under_review_takes_no_further_command(chat):
    generation_id = await _accepted(chat)
    _write_in_flight(chat, generation_id)
    await _run(chat, generation_id, Script())
    before = chat.generation(generation_id)
    assert before.continuation_block_reason == "mutation_outcome_unknown"

    with pytest.raises(ContinuationUnavailable):
        await continue_(chat, generation_id, continuationId=uuid4())
    with pytest.raises(IllegalTransition):
        await resume(chat, generation_id, None, interruptId="anything")
    assert chat.generation(generation_id).version == before.version


# --- what a client is shown --------------------------------------------------------------


async def test_a_parked_job_says_what_it_waits_for_and_not_what_is_in_it(chat):
    generation_id, _, _ = await _waiting_for_approval(chat, (SECRET, "call-1"))

    snapshot = await control(chat).aget_snapshot(
        generation_id=generation_id,
        user_id=chat.owner_id,
        conversation_id=chat.conversation_id,
    )

    action, record = snapshot.pending_action, asked(chat, generation_id)
    assert snapshot.phase == "waiting_for_approval"
    assert (action.kind, action.tool_names) == ("approval", ["send_mail"])
    assert (action.interrupt_id, action.interrupt_ids) == (record.id, [record.id])
    assert action.expires_at == record.expires_at
    assert SECRET not in snapshot.model_dump_json()


async def test_a_wait_for_a_device_names_the_device(chat, monkeypatch):
    generation_id, _, _ = await _waiting_for_a_device(chat, monkeypatch)
    (snapshot,) = await chat.repository.alist_recent(
        user_id=chat.owner_id, conversation_id=chat.conversation_id, limit=5
    )
    action = snapshot.pending_action
    assert action.kind == "device"
    assert action.interrupt_id == chat.work(generation_id).interrupt_id
    assert str(action.device_id) == chat.work(generation_id).options["device_id"]


async def test_an_offer_to_continue_is_a_pending_action(chat):
    generation_id, _ = await _out_of_budget(chat)
    (snapshot,) = await chat.repository.alist_recent(
        user_id=chat.owner_id, conversation_id=chat.conversation_id, limit=5
    )
    assert snapshot.generation_id == generation_id
    assert snapshot.pending_action.kind == "continue"
