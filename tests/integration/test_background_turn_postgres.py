"""One background turn, one saved answer, however often its worker dies.

Every scenario runs the production runner, executor and guarded saver against
PostgreSQL. A crash is an exception nothing handles, followed by a new worker that
shares no memory with the first.
"""

from __future__ import annotations

import asyncio
import base64
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg_pool import PoolTimeout
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError, ProgrammingError

from app.models.chat_image import ChatImage
from app.models.conversation import Conversation
from app.models.enums import MessageRole, PlanLifecycle, TaskStatus
from app.models.generation import (
    APPROVAL_PAUSE_REASON,
    REVIEW_BLOCK_REASON,
    Generation,
    GenerationStatus,
    GenerationWork,
)
from app.models.hitl_interrupt import HITLInterrupt, HITLInterruptStatus
from app.models.message import Message
from app.models.task_plan import TaskPlan
from app.models.tool_execution_receipt import ReceiptStatus, ToolExecutionReceipt
from app.models.web_image_reference import WebImageReference
from app.repositories.background_lease import LeaseLost
from app.repositories.tool_execution_receipt import ToolExecutionReceiptRepository
from app.services.background_answer import AcceptedAnswer
from tests.background_command_support import stop
from tests.background_turn_support import Crash, Script, worker
from tests.durable_chat_support import PNG_BASE64, DurableChat, durable_chat, open_engines

LOST_CONNECTIONS = [
    lambda: OperationalError("SELECT 1", {}, psycopg.OperationalError("server closed")),
    lambda: psycopg.errors.AdminShutdown("terminating connection"),
    lambda: PoolTimeout("no connection after 30 s"),
]

pytestmark = pytest.mark.selector_event_loop


@pytest.fixture(scope="module")
def engines():
    with open_engines() as opened:
        yield opened


@pytest.fixture()
def chat(engines, tmp_path):
    with durable_chat(engines, tmp_path) as opened:
        yield opened


@pytest.fixture(autouse=True)
def suggestions(monkeypatch):
    """No model is asked for follow-up questions."""

    async def suggest(**_):
        return ["What next?"]

    monkeypatch.setattr("app.services.message_service.generate_follow_up_suggestions", suggest)


async def _accepted(chat: DurableChat, **submission) -> UUID:
    snapshot = await chat.service().submit(
        user_id=chat.owner_id, request=chat.submission(**submission)
    )
    return snapshot.generation_id


def _abandon(chat: DurableChat, generation_id: UUID) -> None:
    """Let the dead worker's lease run out."""
    past = chat.database_now() - timedelta(seconds=1)
    chat.set(GenerationWork, generation_id, lease_expires_at=past, next_dispatch_at=past)


def _replies(chat: DurableChat) -> list[Message]:
    return [row for row in chat.message_rows() if row.sender == MessageRole.assistant]


def _questions(chat: DurableChat) -> list[Message]:
    return [row for row in chat.message_rows() if row.sender == MessageRole.user]


def _only_reply(chat: DurableChat, generation_id: UUID) -> Message:
    (reply,) = _replies(chat)
    generation = chat.generation(generation_id)
    assert reply.id == generation.reserved_reply_id == generation.assistant_message_id
    return reply


def _once(step: str):
    """Crash the first time ``step`` is reached."""
    crashed = []

    def before(reached: str) -> None:
        if reached == step and not crashed:
            crashed.append(step)
            raise Crash(step)

    return before


def _reserve_write(
    chat: DurableChat,
    generation_id: UUID,
    status=ReceiptStatus.RESERVED,
    thread_id: str | None = None,
) -> None:
    """A write that was sent, by a worker that never heard back."""
    generation = chat.generation(generation_id)
    with chat.engines.sync.begin() as session:
        session.add(
            ToolExecutionReceipt(
                execution_key=uuid4().hex,
                user_id=chat.owner_id,
                conversation_id=chat.conversation_id,
                turn_id=generation.logical_turn_id,
                thread_id=thread_id or generation.checkpoint_thread_id,
                dispatch_id=uuid4().hex,
                task_id="w1",
                tool_call_id="call-w1",
                qualified_tool_id="server_mcp::mail::send_email",
                status=status,
            )
        )


# --- the ordinary run ---------------------------------------------------------------


async def test_a_turn_saves_one_answer_and_ends(chat):
    generation_id = await _accepted(chat, content="Compare both reports")
    script = Script()

    async with worker(chat, script) as process:
        assert await process.run(generation_id) == "finished"

    reply = _only_reply(chat, generation_id)
    generation = chat.generation(generation_id)
    work = chat.work(generation_id)
    assert reply.content == "Both pieces are done."
    assert reply.message_metadata["reply_to_user_message_id"] == generation.logical_turn_id
    assert (generation.status, generation.terminal_reason) == (
        GenerationStatus.COMPLETED,
        "completed",
    )
    assert generation.terminal_at is not None
    assert generation.active_agent_id == "planning_agent"
    assert (work.lease_token, work.lease_expires_at, work.next_dispatch_at) == (None, None, None)
    assert script.asked[0] == "Compare both reports"
    assert sorted(script.worked) == ["w1", "w2"]
    assert len(_questions(chat)) == 1


async def test_what_follows_the_answer_is_done_after_it_is_saved(chat):
    chat.set(Conversation, chat.conversation_id, title="New Conversation")
    generation_id = await _accepted(chat)

    async with worker(chat, Script()) as process:
        await process.run(generation_id)
        state = await process.messages.ai_service.workflow.graph.aget_state(
            {"configurable": {"thread_id": chat.generation(generation_id).checkpoint_thread_id}}
        )

    (conversation,) = chat.rows(Conversation, Conversation.id == chat.conversation_id)
    assert conversation.title == "A generated title"
    assert _only_reply(chat, generation_id).message_metadata["suggested_questions"] == [
        "What next?"
    ]
    assert state.values["messages"] == [], "the finished checkpoint kept its transcript"


async def test_the_turn_reads_the_history_as_it_is_now(chat):
    """The question was saved by the API process, behind this worker's cache."""
    generation_id = await _accepted(chat)
    seen = []

    async with worker(chat, Script(before=seen.append)) as process:
        process.messages.ai_service.invalidate_history_cache = lambda _id: seen.append("fresh")
        await process.run(generation_id)

    assert seen[0] == "fresh"
    assert seen[-1] == "fresh", "the next turn here would not see this answer"


async def test_progress_is_on_record_before_the_next_step_starts(chat):
    """What a killed process leaves behind is what it had committed, nothing else."""
    generation_id = await _accepted(chat)
    thread_id = chat.generation(generation_id).checkpoint_thread_id
    saved = {}

    def count(step):
        with chat.engines.sync() as session:
            saved[step] = session.scalar(
                text("SELECT count(*) FROM checkpoints WHERE thread_id = :thread"),
                {"thread": thread_id},
            )

    async with worker(chat, Script(before=count)) as process:
        await process.run(generation_id)

    assert 0 < saved["w1"] < saved["finalize"]


async def test_the_last_part_of_a_continued_turn_says_it_was_continued(chat):
    generation_id = await _accepted(chat)
    chat.set(Generation, generation_id, execution_epoch=1)

    async with worker(chat, Script()) as process:
        await process.run(generation_id)

    generation = chat.generation(generation_id)
    metadata = _only_reply(chat, generation_id).message_metadata
    assert (generation.status, generation.terminal_reason) == (
        GenerationStatus.COMPLETED_PARTIAL,
        "continued",
    )
    assert (metadata["continued"], metadata["execution_epoch"]) == (True, 1)


async def test_a_failing_follow_up_leaves_the_answer_alone(chat):
    generation_id = await _accepted(chat)

    async with worker(chat, Script()) as process:

        async def broken(*_args, **_kwargs):
            raise RuntimeError("no model today")

        process.messages._generate_and_add_suggestions = broken
        assert await process.run(generation_id) == "finished"

    assert _only_reply(chat, generation_id).content == "Both pieces are done."
    assert chat.generation(generation_id).status is GenerationStatus.COMPLETED


async def test_an_upload_reaches_the_turn_with_its_bytes(chat):
    generation_id = await _accepted(
        chat, attachments=[{"name": "plan.png", "mime": "image/png", "data": PNG_BASE64}]
    )

    async with worker(chat, Script()) as process:
        await process.run(generation_id)
        thread = {
            "configurable": {"thread_id": chat.generation(generation_id).checkpoint_thread_id}
        }
        state = await process.messages.ai_service.workflow.graph.aget_state(thread)

    assert state.values["attachments"] == [
        {"name": "plan.png", "mime": "image/png", "data": PNG_BASE64}
    ]


async def test_an_upload_deleted_before_the_turn_ran_fails_it(chat):
    generation_id = await _accepted(
        chat, attachments=[{"name": "plan.png", "mime": "image/png", "data": PNG_BASE64}]
    )
    (image,) = chat.rows(ChatImage, ChatImage.user_id == chat.owner_id)
    chat.set(ChatImage, image.id, deleted_at=chat.database_now())
    script = Script()

    async with worker(chat, script) as process:
        assert await process.run(generation_id) == "failed"

    assert chat.generation(generation_id).terminal_reason == "attachment_unavailable"
    assert script.asked == [] and _replies(chat) == []


# --- a worker dies ------------------------------------------------------------------


async def _crash_then_recover(chat, generation_id, script, *, break_first=None) -> str:
    async with worker(chat, script) as first:
        if break_first is not None:
            break_first(first)
        with pytest.raises(BaseException) as died:
            await first.run(generation_id)
        assert died.group_contains(Crash)
    assert chat.generation(generation_id).status is GenerationStatus.RUNNING
    _abandon(chat, generation_id)
    async with worker(chat, script) as second:
        return await second.run(generation_id)


def _assert_one_of_each(chat, generation_id) -> None:
    assert len(_questions(chat)) == 1
    assert _only_reply(chat, generation_id).content == "Both pieces are done."
    generation = chat.generation(generation_id)
    assert generation.status is GenerationStatus.COMPLETED
    assert chat.work(generation_id).recovery_count == 1


async def test_death_before_the_first_checkpoint_starts_the_turn_once(chat):
    generation_id = await _accepted(chat)
    script = Script()

    def lose_the_request(process):
        async def die(**_):
            raise Crash

        process.messages._build_user_message_workflow_request = die

    outcome = await _crash_then_recover(
        chat, generation_id, script, break_first=lose_the_request
    )

    assert outcome == "finished"
    assert sorted(script.worked) == ["w1", "w2"]
    _assert_one_of_each(chat, generation_id)


async def test_death_during_the_first_step_does_not_ask_the_question_twice(chat):
    generation_id = await _accepted(chat, content="Only once")
    script = Script(before=_once("model"))

    assert await _crash_then_recover(chat, generation_id, script) == "finished"

    async with worker(chat, script) as process:
        history = [
            state
            async for state in process.messages.ai_service.workflow.graph.aget_state_history(
                {"configurable": {"thread_id": chat.generation(generation_id).checkpoint_thread_id}}
            )
        ]
    asked = [
        sum(message.type == "human" for message in state.values.get("messages", []))
        for state in history
    ]
    assert max(asked) == 1
    _assert_one_of_each(chat, generation_id)


async def test_death_in_the_middle_of_a_wave_keeps_the_finished_worker(chat):
    generation_id = await _accepted(chat)
    crashed = []
    script = Script()

    async def die_after_its_sibling():
        while "w1" not in script.worked:
            await asyncio.sleep(0.01)
        # The sibling's result is on its way to PostgreSQL.
        await asyncio.sleep(0.2)
        crashed.append(True)
        raise Crash

    script.before = lambda step: (
        die_after_its_sibling() if step == "w2" and not crashed else None
    )

    assert await _crash_then_recover(chat, generation_id, script) == "finished"

    assert script.worked == ["w1", "w2"], "a finished worker ran again"
    _assert_one_of_each(chat, generation_id)


async def test_death_after_the_final_checkpoint_only_saves_the_answer(chat):
    generation_id = await _accepted(chat)
    script = Script()

    def lose_the_answer(process):
        async def die(*_args, **_kwargs):
            raise Crash

        process.messages._prepare_answer = die

    outcome = await _crash_then_recover(chat, generation_id, script, break_first=lose_the_answer)

    assert outcome == "finished"
    assert script.answered == 1, "a finished turn was run again"
    _assert_one_of_each(chat, generation_id)


async def test_death_right_after_the_commit_leaves_nothing_to_do(chat):
    generation_id = await _accepted(chat)
    script = Script()

    async with worker(chat, script) as first:

        async def die(*_args):
            raise Crash

        first.executor._follow_up = die
        with pytest.raises(Crash):
            await first.run(generation_id)

    async with worker(chat, script) as second:
        assert await second.run(generation_id) == "not_claimed"
    assert script.answered == 1
    assert _only_reply(chat, generation_id).content == "Both pieces are done."


async def test_a_worker_that_was_replaced_publishes_nothing(chat):
    """The slow worker finishes its answer after its successor has the job."""
    generation_id = await _accepted(chat)
    script = Script(answer="from the stale worker")

    async with worker(chat, script) as slow, worker(chat, Script()) as successor:
        lease = await chat.repository.aclaim(generation_id)
        job = await chat.repository.aload(lease)
        prepare = slow.messages._prepare_answer

        async def overtaken(*args, **kwargs):
            _abandon(chat, generation_id)
            assert await successor.run(generation_id) == "finished"
            return await prepare(*args, **kwargs)

        slow.messages._prepare_answer = overtaken
        with pytest.raises(LeaseLost):
            await slow.executor(job)

    assert _only_reply(chat, generation_id).content == "from the stale worker"
    assert chat.generation(generation_id).version == 3
    assert script.answered == 1


async def test_an_answer_that_comes_after_the_deadline_is_not_published(chat):
    generation_id = await _accepted(chat)
    script = Script(metadata={"images": [{"data": PNG_BASE64, "mime": "image/png"}]})

    async with worker(chat, script) as process:
        prepare = process.messages._prepare_answer

        async def at_the_last_second(*args, **kwargs):
            prepared = await prepare(*args, **kwargs)
            chat.set(GenerationWork, generation_id, deadline_at=chat.database_now())
            return prepared

        process.messages._prepare_answer = at_the_last_second
        assert await process.run(generation_id) == "failed"

    assert script.answered == 1
    assert chat.generation(generation_id).terminal_reason == "deadline_exceeded"
    assert chat.work(generation_id).lease_token is None
    assert _replies(chat) == []
    # The picture it came with is gone too.
    assert chat.rows(ChatImage, ChatImage.user_id == chat.owner_id) == []
    assert [path for path in chat.storage_root.rglob("*") if path.is_file()] == []


async def test_a_worker_cancelled_while_saving_still_saves_all_of_it(chat):
    generation_id = await _accepted(chat)
    script = Script(metadata={"images": [{"data": PNG_BASE64, "mime": "image/png"}]})
    saving, go_on = asyncio.Event(), asyncio.Event()

    async with worker(chat, script) as process:
        settle = chat.repository.asettle

        async def slowly(lease, reply):
            saving.set()
            await go_on.wait()
            return await settle(lease, reply)

        process.executor._repository = SimpleNamespace(
            asettle=slowly, acharge=chat.repository.acharge
        )
        job = await chat.repository.aload(await chat.repository.aclaim(generation_id))
        run = asyncio.create_task(process.executor(job))
        await saving.wait()
        run.cancel()
        await asyncio.sleep(0)
        go_on.set()
        with pytest.raises(asyncio.CancelledError):
            await run
        async with asyncio.timeout(5):
            while not _replies(chat):
                await asyncio.sleep(0.02)

    _only_reply(chat, generation_id)
    (image,) = chat.rows(ChatImage, ChatImage.user_id == chat.owner_id)
    assert (chat.storage_root / image.storage_path).exists()


# --- resuming something that is not there ---------------------------------------------


@pytest.mark.parametrize("operation", ["resume", "continue"])
async def test_a_resume_without_its_checkpoint_does_not_start_over(chat, operation):
    generation_id = await _accepted(chat)
    chat.set(GenerationWork, generation_id, operation=operation)
    script = Script()

    async with worker(chat, script) as process:
        assert await process.run(generation_id) == "failed"

    assert chat.generation(generation_id).terminal_reason == "checkpoint_missing"
    assert script.asked == [] and script.worked == [] and _replies(chat) == []


async def test_an_error_in_the_graph_fails_the_turn_without_a_retry(chat):
    generation_id = await _accepted(chat)

    def broken(step):
        if step == "finalize":
            raise RuntimeError("model said: secret user text")

    script = Script(before=broken)
    async with worker(chat, script) as process:
        assert await process.run(generation_id) == "failed"
        assert await process.run(generation_id) == "not_claimed"

    generation = chat.generation(generation_id)
    assert generation.terminal_reason == "execution_failed"
    assert sorted(script.worked) == ["w1", "w2"]


@pytest.mark.parametrize("lost_connection", LOST_CONNECTIONS)
async def test_a_turn_that_loses_the_database_is_taken_up_again(chat, lost_connection):
    """An outage of a few seconds is a lost worker, and not the end of the turn."""
    generation_id = await _accepted(chat)
    failures = [lost_connection()]

    def lose_it_once(step):
        if step == "finalize" and failures:
            raise RuntimeError("wrapped on the way") from failures.pop()

    script = Script(before=lose_it_once)
    async with worker(chat, script) as process:
        assert await process.run(generation_id) == "database_lost"
    assert chat.generation(generation_id).status is GenerationStatus.RUNNING
    assert _replies(chat) == []

    _abandon(chat, generation_id)
    async with worker(chat, script) as process:
        assert await process.run(generation_id) == "finished"
    assert chat.work(generation_id).recovery_count == 1
    assert sorted(script.worked) == ["w1", "w2"]
    _assert_one_of_each(chat, generation_id)


async def test_a_statement_the_database_refuses_still_fails_the_turn(chat):
    """The same statement would be refused again after every takeover."""
    generation_id = await _accepted(chat)

    def refused(step):
        if step == "finalize":
            raise ProgrammingError("SELECT", {}, psycopg.errors.UndefinedColumn("no such column"))

    async with worker(chat, Script(before=refused)) as process:
        assert await process.run(generation_id) == "failed"


async def test_receipts_that_cannot_be_read_do_not_end_the_turn(chat, monkeypatch):
    """Not knowing is a reason to look again, and not to tell the user to check."""
    generation_id = await _accepted(chat)
    script = Script(before=_once("model"))
    async with worker(chat, script) as process:
        with pytest.raises(BaseException) as died:
            await process.run(generation_id)
    assert died.group_contains(Crash)
    _abandon(chat, generation_id)

    async def unreachable(self, **_):
        raise LOST_CONNECTIONS[0]()

    with monkeypatch.context() as patch:
        patch.setattr(ToolExecutionReceiptRepository, "aunresolved_in_turn", unreachable)
        async with worker(chat, script) as process:
            assert await process.run(generation_id) == "database_lost"
    _abandon(chat, generation_id)

    async with worker(chat, script) as process:
        assert await process.run(generation_id) == "finished"
    assert _only_reply(chat, generation_id).content == script.answer


# --- Stop against completion -------------------------------------------------------------


async def test_a_stop_just_before_the_commit_wins(chat):
    generation_id = await _accepted(chat)

    async with worker(chat, Script()) as process:
        prepare = process.messages._prepare_answer

        async def stopped_meanwhile(*args, **kwargs):
            prepared = await prepare(*args, **kwargs)
            await stop(chat, generation_id)
            return prepared

        process.messages._prepare_answer = stopped_meanwhile
        assert await process.run(generation_id) == "stopped"

    assert _replies(chat) == []
    generation = chat.generation(generation_id)
    assert (generation.status, generation.terminal_reason) == (GenerationStatus.STOPPED, "stopped")
    assert chat.work(generation_id).lease_token is None


# --- pauses --------------------------------------------------------------------------------


async def test_an_approval_pause_saves_the_question_and_lets_the_job_go(chat):
    generation_id = await _accepted(chat)
    script = Script(ask_for={"w2"})

    async with worker(chat, script) as process:
        assert await process.run(generation_id) == "finished"

    reply = _only_reply(chat, generation_id)
    generation, work = chat.generation(generation_id), chat.work(generation_id)
    (asked,) = chat.rows(HITLInterrupt, HITLInterrupt.conversation_id == chat.conversation_id)
    assert generation.status is GenerationStatus.CONTINUABLE
    assert generation.continuation_block_reason == APPROVAL_PAUSE_REASON
    assert generation.continuation_available is False
    assert (work.lease_token, work.next_dispatch_at) == (None, None)
    assert work.pause_reason == APPROVAL_PAUSE_REASON
    assert work.expected_head_message_id == reply.id
    assert work.pending_interrupt_ids == [work.interrupt_id] == [asked.id]
    assert work.pending_checkpoint_id
    assert (asked.status, asked.assistant_message_id) == (HITLInterruptStatus.PENDING, reply.id)
    assert asked.thread_id == generation.checkpoint_thread_id
    assert reply.message_metadata["paused"] is True
    assert reply.message_metadata["interrupt"]["interrupt_id"] == asked.id
    assert script.worked == ["w1"]


async def test_death_between_the_pause_and_its_commit_asks_once(chat):
    generation_id = await _accepted(chat)
    script = Script(ask_for={"w2"})

    async with worker(chat, script) as first:

        def die(*_args):
            raise Crash

        first.executor._approval_reply = die
        with pytest.raises(BaseException):  # noqa: B017 - the group around Crash
            await first.run(generation_id)
    _abandon(chat, generation_id)
    async with worker(chat, script) as second:
        assert await second.run(generation_id) == "finished"

    _only_reply(chat, generation_id)
    asked = chat.rows(HITLInterrupt, HITLInterrupt.conversation_id == chat.conversation_id)
    assert len(asked) == 1
    assert script.worked == ["w1"]
    assert chat.generation(generation_id).status is GenerationStatus.CONTINUABLE


async def test_a_budget_pause_saves_the_partial_and_offers_to_continue(chat):
    generation_id = await _accepted(chat)
    turn_id = chat.generation(generation_id).logical_turn_id
    script = Script(
        partial={
            "generation_id": "",
            "logical_turn_id": turn_id,
            "execution_epoch": 4,
            "active_agent_id": "planning_agent",
            "validated_content": "So far: the first report is newer.",
            "budget": {"exhausted_by": "model_calls"},
        }
    )

    async with worker(chat, script) as process:
        await process.run(generation_id)

    reply = _only_reply(chat, generation_id)
    generation = chat.generation(generation_id)
    assert reply.content == "So far: the first report is newer."
    assert reply.message_metadata["continuable"] is True
    assert generation.status is GenerationStatus.CONTINUABLE
    assert generation.continuation_available is True
    assert generation.continuation_id is not None
    assert generation.execution_epoch == 4
    assert generation.execution_budget == {"exhausted_by": "model_calls"}
    assert chat.work(generation_id).expected_head_message_id == reply.id
    assert "suggested_questions" not in reply.message_metadata


async def test_a_second_pause_forgets_what_the_first_one_waited_for(chat):
    generation_id = await _accepted(chat)
    chat.set(
        GenerationWork,
        generation_id,
        interrupt_id="answered",
        pending_interrupt_ids=["answered"],
        pending_decision=AcceptedAnswer(
            kind="approval",
            generation_id=generation_id,
            thread_id=chat.generation(generation_id).checkpoint_thread_id,
        ).seal(),
    )
    script = Script(
        partial={
            "generation_id": "",
            "logical_turn_id": "turn",
            "execution_epoch": 0,
            "active_agent_id": "planning_agent",
            "validated_content": "The first half.",
        }
    )

    async with worker(chat, script) as process:
        await process.run(generation_id)

    work = chat.work(generation_id)
    assert work.pause_reason == "execution_budget_exhausted"
    assert (work.interrupt_id, work.pending_interrupt_ids, work.pending_decision) == (
        None,
        None,
        None,
    )


# --- a write nobody can account for -----------------------------------------------------------


@pytest.mark.parametrize("status", [ReceiptStatus.RESERVED, ReceiptStatus.OUTCOME_UNKNOWN])
async def test_an_unknown_write_turns_an_answer_into_a_review(chat, status):
    generation_id = await _accepted(chat)
    _reserve_write(chat, generation_id, status)

    async with worker(chat, Script()) as process:
        await process.run(generation_id)

    reply = _only_reply(chat, generation_id)
    generation = chat.generation(generation_id)
    assert generation.status is GenerationStatus.COMPLETED_PARTIAL
    assert generation.continuation_block_reason == REVIEW_BLOCK_REASON
    assert reply.content == "Both pieces are done."
    (item,) = reply.message_metadata["needs_review"]
    assert item["tool"] == "send_email"
    assert datetime.fromisoformat(item["started_at"]).tzinfo is not None


async def test_a_write_of_another_turn_is_not_this_turns_to_review(chat):
    generation_id = await _accepted(chat)
    _reserve_write(chat, generation_id, thread_id="routing-v2:another:turn")

    async with worker(chat, Script()) as process:
        await process.run(generation_id)

    assert chat.generation(generation_id).status is GenerationStatus.COMPLETED


async def test_a_turn_that_died_during_a_write_is_not_taken_further(chat):
    generation_id = await _accepted(chat)
    died = []

    def die_mid_write(step: str) -> None:
        if step == "w2" and not died:
            died.append(step)
            _reserve_write(chat, generation_id)
            raise Crash(step)

    script = Script(before=die_mid_write)

    await _crash_then_recover(chat, generation_id, script)

    assert len(script.asked) == 1, "the model was asked again after an unknown write"
    assert script.worked.count("w2") == 0
    reply = _only_reply(chat, generation_id)
    generation = chat.generation(generation_id)
    assert generation.status is GenerationStatus.COMPLETED_PARTIAL
    assert generation.continuation_block_reason == REVIEW_BLOCK_REASON
    assert "`send_email`" in reply.content


async def test_an_unknown_write_is_not_followed_by_a_request_for_approval(chat):
    generation_id = await _accepted(chat)
    _reserve_write(chat, generation_id)

    async with worker(chat, Script(ask_for={"w2"})) as process:
        await process.run(generation_id)

    reply = _only_reply(chat, generation_id)
    generation = chat.generation(generation_id)
    assert generation.status is GenerationStatus.COMPLETED_PARTIAL
    assert "`send_email`" in reply.content
    assert f"{datetime.now(UTC):%Y-%m-%d}" in reply.content
    assert "interrupt" not in reply.message_metadata
    assert chat.rows(HITLInterrupt, HITLInterrupt.conversation_id == chat.conversation_id) == []


async def test_an_unknown_write_keeps_the_partial_and_withdraws_the_offer(chat):
    generation_id = await _accepted(chat)
    _reserve_write(chat, generation_id)
    script = Script(
        partial={
            "generation_id": "",
            "logical_turn_id": "turn",
            "execution_epoch": 0,
            "active_agent_id": "planning_agent",
            "validated_content": "The first half.",
        }
    )

    async with worker(chat, script) as process:
        await process.run(generation_id)

    reply = _only_reply(chat, generation_id)
    generation = chat.generation(generation_id)
    assert reply.content.startswith("The first half.\n\n")
    assert "`send_email`" in reply.content
    assert "continuable" not in reply.message_metadata
    assert (generation.continuation_available, generation.continuation_id) == (False, None)


@pytest.mark.parametrize("stopped", [False, True], ids=["failed", "stopped"])
async def test_a_turn_that_dies_with_an_unknown_write_says_what_to_check(chat, stopped):
    generation_id = await _accepted(chat)
    _reserve_write(chat, generation_id)
    lease = await chat.repository.aclaim(generation_id)
    if stopped:
        chat.set(Generation, generation_id, status=GenerationStatus.STOP_REQUESTED)

    status = await chat.repository.aconclude(lease, failure="execution_failed")

    assert status is (GenerationStatus.STOPPED if stopped else GenerationStatus.COMPLETED_PARTIAL)
    reply = _only_reply(chat, generation_id)
    assert "`send_email`" in reply.content
    assert chat.generation(generation_id).continuation_block_reason == REVIEW_BLOCK_REASON


# --- what is saved together with the answer -------------------------------------------------------


async def test_images_and_plan_commit_with_the_answer(chat):
    generation_id = await _accepted(chat)
    script = Script(
        metadata={
            "images": [{"data": PNG_BASE64, "mime": "image/png", "name": "chart"}],
            "todos": [
                {"id": "", "description": "Read both reports", "status": "completed"},
                {"id": "", "description": "Write the summary", "status": "in_progress"},
            ],
        }
    )

    async with worker(chat, script) as process:
        await process.run(generation_id)

    metadata = _only_reply(chat, generation_id).message_metadata
    (image,) = chat.rows(ChatImage, ChatImage.user_id == chat.owner_id)
    assert metadata["images"][0]["image_id"] == str(image.id)
    assert "data" not in metadata["images"][0]
    assert (chat.storage_root / image.storage_path).exists()
    assert metadata["todos_synced"] is True
    plan = chat.rows(TaskPlan, TaskPlan.conversation_id == chat.conversation_id)
    assert {task.description: task.status for task in plan} == {
        "Read both reports": TaskStatus.completed,
        "Write the summary": TaskStatus.in_progress,
    }
    (conversation,) = chat.rows(Conversation, Conversation.id == chat.conversation_id)
    assert conversation.planning_mode_enabled is True
    assert conversation.plan_lifecycle == PlanLifecycle.executing


async def test_a_picture_survives_an_identical_upload_that_is_thrown_away(chat):
    generation_id = await _accepted(chat)
    script = Script(metadata={"images": [{"data": PNG_BASE64, "mime": "image/png"}]})
    upload = chat.images.stage(
        conversation_id=chat.stranger_conversation_id,
        user_id=chat.stranger_id,
        mime="image/png",
        data_b64=PNG_BASE64,
        name="same",
    )

    async with worker(chat, script) as process:
        prepare = process.messages._prepare_answer

        async def then_the_upload_is_refused(*args, **kwargs):
            prepared = await prepare(*args, **kwargs)
            await asyncio.to_thread(chat.images.discard, upload)
            return prepared

        process.messages._prepare_answer = then_the_upload_is_refused
        assert await process.run(generation_id) == "finished"

    (image,) = chat.rows(ChatImage, ChatImage.user_id == chat.owner_id)
    assert chat.images.read_bytes(image) == base64.b64decode(PNG_BASE64)


async def test_an_image_the_owner_already_has_is_not_stored_twice(chat):
    owned = chat.images.store(
        conversation_id=chat.conversation_id,
        user_id=chat.owner_id,
        mime="image/png",
        data_b64=PNG_BASE64,
        name="earlier",
    )
    generation_id = await _accepted(chat)
    script = Script(metadata={"images": [{"data": PNG_BASE64, "mime": "image/png"}]})

    async with worker(chat, script) as process:
        await process.run(generation_id)

    (shown,) = _only_reply(chat, generation_id).message_metadata["images"]
    assert shown["image_id"] == owned["image_id"]
    assert shown["url"].endswith(owned["image_id"])


async def test_a_refused_settlement_leaves_no_trace(chat):
    generation_id = await _accepted(chat)
    script = Script(
        metadata={
            "images": [{"data": PNG_BASE64, "mime": "image/png", "name": "chart"}],
            "todos": [{"description": "Read both reports", "status": "completed"}],
        }
    )

    async with worker(chat, script) as process:
        lease = await chat.repository.aclaim(generation_id)
        job = await chat.repository.aload(lease)
        prepare = process.messages._prepare_answer

        async def lose_the_job(*args, **kwargs):
            prepared = await prepare(*args, **kwargs)
            chat.set(GenerationWork, generation_id, lease_token=uuid4())
            return prepared

        process.messages._prepare_answer = lose_the_job
        with pytest.raises(LeaseLost):
            await process.executor(job)

    assert _replies(chat) == []
    assert chat.rows(ChatImage, ChatImage.user_id == chat.owner_id) == []
    assert [path for path in chat.storage_root.rglob("*") if path.is_file()] == []
    assert chat.rows(TaskPlan, TaskPlan.conversation_id == chat.conversation_id) == []
    assert chat.generation(generation_id).status is GenerationStatus.RUNNING


async def test_a_plan_that_cannot_be_written_does_not_cost_the_answer(chat):
    generation_id = await _accepted(chat)
    script = Script(metadata={"todos": [{"description": "Read both", "status": "completed"}]})

    async with worker(chat, script) as process:

        def broken(session, *_args, **_kwargs):
            session.execute(text("SELECT 1 / 0"))

        process.messages.task_plan_service.record_turn_in_session = broken
        await process.run(generation_id)

    reply = _only_reply(chat, generation_id)
    assert reply.content == "Both pieces are done."
    assert "todos_synced" not in reply.message_metadata


async def test_web_images_are_kept_only_by_a_saved_answer(chat, monkeypatch):
    monkeypatch.setattr("app.core.config.settings.inline_rich_response_enabled", True)
    generation_id = await _accepted(chat)

    async with worker(chat, Script()) as process:
        prepare = process.messages._prepare_answer

        async def with_a_picture(*args, **kwargs):
            content, metadata = await prepare(*args, **kwargs)
            return await process.messages._externalize_remote_rich_images(
                content,
                {
                    **metadata,
                    "rich_items": [
                        {
                            "id": "picture",
                            "type": "image",
                            "payload": {"url": "https://images.example.test/a.png"},
                        }
                    ],
                },
                kwargs["conversation_id"],
                kwargs["user_id"],
            )

        process.messages._prepare_answer = with_a_picture
        await process.run(generation_id)

    (stored,) = chat.rows(
        WebImageReference, WebImageReference.conversation_id == chat.conversation_id
    )
    assert stored.lifecycle_state == "selected"
    (item,) = _only_reply(chat, generation_id).message_metadata["rich_items"]
    assert item["payload"]["url"] == f"/web-images/{stored.id}"


async def test_an_updated_reply_drops_the_summary_that_covered_it(chat):
    """A paused reply can be summarized before the turn finishes it."""
    from app.models.conversation_memory_summary import ConversationMemorySummary

    generation_id = await _accepted(chat)
    async with worker(chat, Script(ask_for={"w2"})) as process:
        await process.run(generation_id)
    reply = _only_reply(chat, generation_id)
    with chat.engines.sync.begin() as session:
        session.add(
            ConversationMemorySummary(
                conversation_id=chat.conversation_id,
                summary_payload={"facts": ["paused"]},
                last_summarized_sequence=reply.sequence,
                is_valid=True,
                summary_version=1,
            )
        )
    with chat.engines.sync.begin() as session:
        chat.repository._messages.rewrite_message(
            session, reply.id, content="the final answer", metadata={"a": 1}
        )

    with chat.engines.sync() as session:
        summary = session.execute(
            select(ConversationMemorySummary).where(
                ConversationMemorySummary.conversation_id == chat.conversation_id
            )
        ).scalar_one()
        assert (summary.is_valid, summary.summary_payload) == (False, {})
        session.delete(summary)
        session.commit()
    assert _only_reply(chat, generation_id).content == "the final answer"
