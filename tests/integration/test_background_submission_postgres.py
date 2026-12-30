"""Accepting a background send exactly once, against real PostgreSQL.

Every property here is a race or a crash window: two copies of one request, a
reply the client never received, a broker that was down at commit. A fake store
cannot disagree with the code about any of them.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import text

from app.core.exceptions import CustomHTTPException
from app.models.chat_image import ChatImage
from app.models.conversation import Conversation
from app.models.generation import Generation, GenerationStatus, GenerationWork
from app.repositories.background_generation import ActiveTurnExists
from app.repositories.chat_image import ChatImageRepository
from app.repositories.conversation import ConversationRepository
from app.schemas.generation import CreateGeneration
from app.schemas.message import MessageCreate
from app.services.chat_image_service import ChatImageStorageService
from app.services.generation_control_service import GenerationControlService
from app.services.message_service import MessageService
from tests.durable_chat_support import PNG_BASE64, DurableChat, durable_chat, open_engines

pytestmark = pytest.mark.selector_event_loop


@pytest.fixture(scope="module")
def engines():
    with open_engines() as opened:
        yield opened


@pytest.fixture()
def chat(engines, tmp_path):
    with durable_chat(engines, tmp_path) as opened:
        yield opened


async def _refusal(awaitable) -> CustomHTTPException:
    with pytest.raises(CustomHTTPException) as refused:
        await awaitable
    return refused.value


def _counts(chat: DurableChat) -> tuple[int, int, int]:
    generations = chat.rows(Generation, Generation.conversation_id == chat.conversation_id)
    work = chat.rows(
        GenerationWork, GenerationWork.generation_id.in_([row.id for row in generations])
    )
    return len(generations), len(chat.message_rows()), len(work)


# --- one send, once ---------------------------------------------------------


async def test_two_concurrent_copies_of_a_send_are_one_job(chat):
    first, second = chat.service(), chat.service()

    one, two = await asyncio.gather(
        first.submit(user_id=chat.owner_id, request=chat.submission()),
        second.submit(user_id=chat.owner_id, request=chat.submission()),
    )

    assert one.generation_id == two.generation_id
    assert _counts(chat) == (1, 1, 1)
    assert set(chat.published) == {one.generation_id}


async def test_two_sends_racing_on_one_conversation_admit_one(chat):
    outcomes = await asyncio.gather(
        *(
            chat.service().submit(
                user_id=chat.owner_id,
                request=chat.submission(idempotencyKey=f"send-intent-{index:04d}"),
            )
            for index in range(4)
        ),
        return_exceptions=True,
    )

    refused = [outcome for outcome in outcomes if isinstance(outcome, CustomHTTPException)]
    assert len(refused) == 3
    assert {(error.status_code, error.error_code) for error in refused} == {
        (409, "conversation_turn_conflict")
    }
    assert _counts(chat) == (1, 1, 1)


async def test_acceptance_records_everything_a_worker_needs(chat):
    device_id = uuid4()
    before = chat.database_now()

    snapshot = await chat.service().submit(
        user_id=chat.owner_id,
        request=chat.submission(deviceId=str(device_id), modelConfig={"model": "m"}),
    )

    generation = chat.generation(snapshot.generation_id)
    work = chat.work(snapshot.generation_id)
    (message,) = chat.message_rows()
    assert (snapshot.execution_mode, snapshot.phase, snapshot.version) == (
        "background",
        "queued",
        1,
    )
    assert generation.status is GenerationStatus.STARTING
    assert generation.producer_token is None
    assert generation.logical_turn_id == str(message.id)
    assert generation.checkpoint_thread_id == f"routing-v2:{chat.conversation_id}:{message.id}"
    assert generation.reserved_reply_id not in (None, message.id)
    assert generation.assistant_message_id is None
    assert message.content == "Review the uploaded report"
    assert work.expected_head_message_id == message.id
    assert work.lease_token is None
    assert before <= work.next_dispatch_at <= chat.database_now()
    assert work.options["device_id"] == str(device_id)
    assert work.options["response_mode"] == "auto"
    # The text is in the message, which is what the owner can edit or delete.
    assert "content" not in work.options


@pytest.mark.parametrize(
    "changed",
    [
        {"content": "Something else"},
        {"responseMode": "answer_only"},
        {"attachments": [{"image_id": "00000000-0000-4000-8000-00000000000a", "name": "a"}]},
        {"modelConfig": {"provider": "openai", "model": "other"}},
    ],
)
async def test_a_key_reused_for_other_inputs_conflicts(chat, changed):
    service = chat.service()
    await service.submit(user_id=chat.owner_id, request=chat.submission())

    error = await _refusal(
        service.submit(user_id=chat.owner_id, request=chat.submission(**changed))
    )

    assert (error.status_code, error.error_code) == (409, "idempotency_key_conflict")
    assert _counts(chat) == (1, 1, 1)


async def test_a_repeat_after_completion_returns_the_finished_job(chat):
    service = chat.service()
    accepted = await service.submit(user_id=chat.owner_id, request=chat.submission())
    chat.set(Generation, accepted.generation_id, status=GenerationStatus.COMPLETED, version=5)

    repeated = await service.submit(user_id=chat.owner_id, request=chat.submission())

    assert repeated.generation_id == accepted.generation_id
    assert (repeated.status, repeated.phase, repeated.version) == (
        GenerationStatus.COMPLETED,
        "finished",
        5,
    )
    assert _counts(chat) == (1, 1, 1)
    changed = await _refusal(
        service.submit(user_id=chat.owner_id, request=chat.submission(content="New text"))
    )
    assert changed.error_code == "idempotency_key_conflict"


async def test_a_send_whose_reply_was_lost_can_be_repeated(chat):
    """The request task dies after the commit; the client retries the same key."""
    committed = asyncio.Event()

    def publisher(generation_id):
        chat.published.append(generation_id)
        committed.set()
        raise ConnectionError("the API process went away")

    task = asyncio.create_task(
        chat.service(publisher=publisher).submit(
            user_id=chat.owner_id, request=chat.submission()
        )
    )
    await committed.wait()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    repeated = await chat.service().submit(user_id=chat.owner_id, request=chat.submission())

    assert repeated.generation_id == chat.published[0]
    assert _counts(chat) == (1, 1, 1)


async def test_a_broker_outage_leaves_the_accepted_job_due(chat):
    def publisher(_generation_id):
        raise ConnectionError("broker down")

    accepted = await chat.service(publisher=publisher).submit(
        user_id=chat.owner_id, request=chat.submission()
    )

    assert accepted.phase == "queued"
    assert chat.work(accepted.generation_id).next_dispatch_at <= chat.database_now()


async def test_the_id_is_published_only_once_the_job_is_visible_to_others(chat):
    seen = []

    def publisher(generation_id):
        seen.append(len(chat.rows(Generation, Generation.id == generation_id)))

    await chat.service(publisher=publisher).submit(
        user_id=chat.owner_id, request=chat.submission()
    )

    assert seen == [1]


# --- ownership --------------------------------------------------------------


async def test_a_stranger_gets_a_404_and_writes_nothing(chat):
    service = chat.service()
    accepted = await service.submit(user_id=chat.owner_id, request=chat.submission())

    submit = await _refusal(
        service.submit(user_id=chat.stranger_id, request=chat.submission())
    )
    recent = await _refusal(
        service.recent(user_id=chat.stranger_id, conversation_id=chat.conversation_id)
    )

    assert submit.status_code == recent.status_code == 404
    assert _counts(chat) == (1, 1, 1)
    assert (
        await chat.generations.aget_owned(
            accepted.generation_id, chat.stranger_id, chat.conversation_id
        )
        is None
    )


async def test_a_missing_conversation_and_a_foreign_one_answer_alike(chat):
    service = chat.service()

    foreign = await _refusal(
        service.submit(
            user_id=chat.owner_id,
            request=chat.submission(conversationId=chat.stranger_conversation_id),
        )
    )
    missing = await _refusal(
        service.submit(user_id=chat.owner_id, request=chat.submission(conversationId=uuid4()))
    )

    assert (foreign.status_code, foreign.error_code, foreign.detail) == (
        missing.status_code,
        missing.error_code,
        missing.detail,
    )


# --- attachments ------------------------------------------------------------


def _files(chat: DurableChat) -> list:
    return [path for path in chat.storage_root.rglob("*") if path.is_file()]


async def test_uploaded_bytes_are_stored_before_acceptance_and_referenced(chat):
    accepted = await chat.service().submit(
        user_id=chat.owner_id,
        request=chat.submission(
            attachments=[{"name": "p.png", "mime": "image/png", "data": PNG_BASE64}]
        ),
    )

    (image,) = chat.rows(ChatImage, ChatImage.user_id == chat.owner_id)
    (message,) = chat.message_rows()
    (stored,) = message.message_metadata["attachments"]
    assert stored["image_id"] == str(image.id)
    assert "data" not in stored
    assert chat.work(accepted.generation_id).attachments == [stored]
    assert len(_files(chat)) == 1


async def test_a_refused_send_leaves_no_staged_upload_behind(chat):
    await chat.service().submit(user_id=chat.owner_id, request=chat.submission())

    error = await _refusal(
        chat.service().submit(
            user_id=chat.owner_id,
            request=chat.submission(
                idempotencyKey="send-intent-0002",
                attachments=[{"name": "p.png", "mime": "image/png", "data": PNG_BASE64}],
            ),
        )
    )

    assert error.error_code == "conversation_turn_conflict"
    assert chat.rows(ChatImage, ChatImage.user_id == chat.owner_id) == []
    assert _files(chat) == []


async def test_cleaning_up_never_removes_bytes_another_message_uses(chat):
    kept = chat.images.store(
        conversation_id=chat.conversation_id,
        user_id=chat.owner_id,
        mime="image/png",
        data_b64=PNG_BASE64,
        name="kept",
    )
    await chat.service().submit(user_id=chat.owner_id, request=chat.submission())

    await _refusal(
        chat.service().submit(
            user_id=chat.owner_id,
            request=chat.submission(
                idempotencyKey="send-intent-0002",
                attachments=[{"name": "p.png", "mime": "image/png", "data": PNG_BASE64}],
            ),
        )
    )

    (image,) = chat.rows(ChatImage, ChatImage.user_id == chat.owner_id)
    assert str(image.id) == kept["image_id"]
    assert chat.images.read_bytes(image)


def _upload(chat: DurableChat, data: str = PNG_BASE64) -> dict:
    return {
        "conversationId": chat.stranger_conversation_id,
        "attachments": [{"name": "p.png", "mime": "image/png", "data": data}],
    }


async def test_a_discarded_upload_leaves_the_file_to_an_identical_one(chat):
    """Refusing an upload must leave an identical upload free to commit."""
    first_staged, second_staged, first_gone = (asyncio.Event() for _ in range(3))

    async def refused(_submission):
        first_staged.set()
        await second_staged.wait()
        raise ActiveTurnExists

    async def accepted(submission):
        second_staged.set()
        await first_gone.wait()
        return await chat.repository.aaccept(submission)

    def service(accept):
        found = SimpleNamespace(afind_submission=chat.repository.afind_submission, aaccept=accept)
        return chat.service(repository=found)

    async def first():
        attachments = _upload(chat)["attachments"]
        request = chat.submission(attachments=attachments)
        await _refusal(service(refused).submit(user_id=chat.owner_id, request=request))
        first_gone.set()

    async def second():
        await first_staged.wait()
        request = chat.submission(**_upload(chat))
        await service(accepted).submit(user_id=chat.stranger_id, request=request)

    async with asyncio.timeout(20), asyncio.TaskGroup() as group:
        group.create_task(first())
        group.create_task(second())

    (image,) = chat.rows(ChatImage, ChatImage.user_id == chat.stranger_id)
    assert chat.images.read_bytes(image) == base64.b64decode(PNG_BASE64)
    assert len(_files(chat)) == 1


def _stage(chat: DurableChat, user_id):
    return chat.images.stage(
        conversation_id=chat.conversation_id,
        user_id=user_id,
        mime="image/png",
        data_b64=PNG_BASE64,
        name="p.png",
    )


async def _waits_for_a_lock(chat: DurableChat, task: asyncio.Task) -> bool:
    """Whether ``task`` is held up by the database, or was not and has ended."""
    waiting = text("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted")
    async with asyncio.timeout(10):
        while not task.done():
            with chat.engines.sync() as session:
                if session.execute(waiting).scalar_one():
                    return True
            await asyncio.sleep(0.02)
    return False


async def test_cleaning_up_waits_for_an_upload_that_is_being_saved(chat):
    discarded, saved = _stage(chat, chat.owner_id), _stage(chat, chat.stranger_id)

    with chat.engines.sync() as session:
        ChatImageStorageService.insert_staged(session, [saved])
        cleanup = asyncio.create_task(asyncio.to_thread(chat.images.discard, discarded))
        waited = await _waits_for_a_lock(chat, cleanup)
        session.commit()
    await cleanup

    assert waited
    (image,) = chat.rows(ChatImage, ChatImage.user_id == chat.stranger_id)
    assert chat.images.read_bytes(image)


def test_durable_upload_repairs_a_truncated_file_before_commit(chat):
    upload = _stage(chat, chat.owner_id)
    path = upload.storage_root / upload.record["storage_path"]
    path.parent.mkdir(parents=True)
    path.write_bytes(upload.content[:8])

    with chat.engines.sync.begin() as session:
        (row,) = ChatImageStorageService.insert_staged(session, [upload])

    assert chat.images.read_bytes(row) == upload.content
    assert _files(chat) == [path]


async def test_two_identical_uploads_that_are_both_refused_leave_nothing(chat):
    first, second = _stage(chat, chat.owner_id), _stage(chat, chat.stranger_id)
    chat.images.discard(first)
    with chat.engines.sync() as session:
        ChatImageStorageService.insert_staged(session, [second])
        assert len(_files(chat)) == 1
        session.rollback()

    chat.images.discard(second)

    assert _files(chat) == []


async def test_uploads_are_taken_in_one_order_whatever_order_they_came_in(chat):
    """Two sends with the same two pictures must not end up waiting for each other."""
    pictures = sorted((b"one", b"two"), key=lambda raw: hashlib.sha256(raw).hexdigest())
    low, high = (hashlib.sha256(raw).hexdigest() for raw in pictures)
    attachments = [
        {"name": "p.png", "mime": "image/png", "data": base64.b64encode(raw).decode()}
        for raw in reversed(pictures)
    ]
    request = chat.submission(attachments=attachments)

    with chat.engines.sync() as session:
        ChatImageRepository.hold_contents(session, [low])
        send = asyncio.create_task(chat.service().submit(user_id=chat.owner_id, request=request))
        assert await _waits_for_a_lock(chat, send)
        with chat.engines.sync() as other:
            other.execute(text("SET LOCAL lock_timeout = '2s'"))
            ChatImageRepository.hold_contents(other, [high])
        session.commit()
    await send

    (message,) = chat.message_rows()
    stored = [item["content_hash"] for item in message.message_metadata["attachments"]]
    assert stored == [high, low]


async def test_another_users_upload_cannot_be_attached(chat):
    foreign = chat.images.store(
        conversation_id=chat.stranger_conversation_id,
        user_id=chat.stranger_id,
        mime="image/png",
        data_b64=PNG_BASE64,
        name="private",
    )

    error = await _refusal(
        chat.service().submit(
            user_id=chat.owner_id, request=chat.submission(attachments=[foreign])
        )
    )

    assert (error.status_code, error.error_code) == (404, "ATTACHMENT_NOT_FOUND")
    assert _counts(chat) == (0, 0, 0)


async def test_an_unreadable_upload_is_refused_rather_than_kept_inline(chat):
    error = await _refusal(
        chat.service().submit(
            user_id=chat.owner_id,
            request=chat.submission(
                attachments=[{"name": "p.png", "mime": "image/png", "data": "not base64!"}]
            ),
        )
    )

    assert (error.status_code, error.error_code) == (422, "INVALID_ATTACHMENT")
    assert _counts(chat) == (0, 0, 0)


# --- the switch --------------------------------------------------------------


async def test_the_switch_refuses_new_keys_and_still_answers_old_ones(chat):
    accepted = await chat.service().submit(user_id=chat.owner_id, request=chat.submission())
    off = chat.service(enabled=False)

    repeated = await off.submit(user_id=chat.owner_id, request=chat.submission())
    recent = await off.recent(user_id=chat.owner_id, conversation_id=chat.conversation_id)
    refused = await _refusal(
        off.submit(
            user_id=chat.owner_id, request=chat.submission(idempotencyKey="send-intent-0002")
        )
    )

    assert repeated.generation_id == accepted.generation_id
    assert [job.generation_id for job in recent.items] == [accepted.generation_id]
    assert (refused.status_code, refused.error_code) == (503, "background_unavailable")


# --- recent jobs --------------------------------------------------------------


async def test_recent_jobs_page_newest_first_without_gaps(chat):
    service = chat.service()
    accepted = []
    for index in range(5):
        job = await service.submit(
            user_id=chat.owner_id,
            request=chat.submission(idempotencyKey=f"send-intent-{index:04d}"),
        )
        chat.set(Generation, job.generation_id, status=GenerationStatus.COMPLETED)
        accepted.append(job.generation_id)
    # A foreground turn in the same conversation is not a background job.
    await chat.generations.acreate(
        CreateGeneration(
            conversation_id=chat.conversation_id,
            user_id=chat.owner_id,
            logical_turn_id=f"foreground-{uuid4()}",
            checkpoint_thread_id="thread",
        )
    )

    first = await service.recent(
        user_id=chat.owner_id, conversation_id=chat.conversation_id, limit=2
    )
    second = await service.recent(
        user_id=chat.owner_id,
        conversation_id=chat.conversation_id,
        limit=2,
        before=first.next_before,
    )
    last = await service.recent(
        user_id=chat.owner_id,
        conversation_id=chat.conversation_id,
        limit=2,
        before=second.next_before,
    )

    paged = [job.generation_id for page in (first, second, last) for job in page.items]
    assert paged == list(reversed(accepted))
    assert last.next_before is None


# --- foreground turns stay out of the way -------------------------------------


def _message_service(chat: DurableChat) -> MessageService:
    service = MessageService.__new__(MessageService)
    service.repository = chat.messages
    service.conversation_validation_utils = chat.access
    service.generation_control_service = GenerationControlService(
        repository=chat.generations, bus=SimpleNamespace(), stop_wait_seconds=0
    )
    service.background_generation_repository = chat.repository
    service._turn_coordinator = chat.new_coordinator()
    service.ai_service = SimpleNamespace(invalidate_history_cache=lambda _id: None)
    service.chat_image_service = None
    return service


async def test_a_queued_job_refuses_foreground_turns_before_they_write(chat):
    accepted = await chat.service().submit(user_id=chat.owner_id, request=chat.submission())
    service = _message_service(chat)
    data = MessageCreate(conversation_id=chat.conversation_id, content="and another thing")

    events = [event async for event in service.create_message_stream(data, chat.owner_id)]
    refused = await _refusal(service.create_message(data, chat.owner_id))

    assert [event.type for event in events] == ["error"]
    assert events[0].data["code"] == "conversation_turn_conflict"
    assert (refused.status_code, refused.error_code) == (409, "conversation_turn_conflict")
    assert _counts(chat) == (1, 1, 1)
    assert chat.generation(accepted.generation_id).status is GenerationStatus.STARTING


async def test_the_streaming_continue_refuses_a_background_job(chat):
    accepted = await chat.service().submit(user_id=chat.owner_id, request=chat.submission())
    continuation = uuid4()
    chat.set(
        Generation,
        accepted.generation_id,
        status=GenerationStatus.CONTINUABLE,
        continuation_available=True,
        continuation_id=continuation,
    )

    events = [
        event
        async for event in _message_service(chat).continue_message_generation_stream(
            generation_id=accepted.generation_id,
            continuation_id=continuation,
            conversation_id=chat.conversation_id,
            user_id=chat.owner_id,
            idempotency_key="continue-0001",
            expected_version=1,
        )
    ]

    assert [event.type for event in events] == ["error"]
    assert events[0].data["error_code"] == "background_control_required"
    assert events[0].data["control_url"] == (
        f"/messages/background/{accepted.generation_id}/continue"
    )
    assert chat.generation(accepted.generation_id).status is GenerationStatus.CONTINUABLE


async def test_the_streaming_resume_refuses_a_background_approval(chat):
    accepted = await chat.service().submit(user_id=chat.owner_id, request=chat.submission())
    generation = chat.generation(accepted.generation_id)
    chat.set(
        Generation,
        accepted.generation_id,
        status=GenerationStatus.CONTINUABLE,
        continuation_block_reason="tool_approval_required",
    )

    events = [
        event
        async for event in _message_service(chat).resume_message_creation_stream(
            thread_id=generation.checkpoint_thread_id,
            conversation_id=chat.conversation_id,
            user_id=chat.owner_id,
            decisions=[],
            interrupt_id="interrupt-1",
        )
    ]

    assert [event.type for event in events] == ["error"]
    assert events[0].data["error_code"] == "background_control_required"
    assert events[0].data["control_url"].endswith("/resume")
    assert chat.generation(accepted.generation_id).status is GenerationStatus.CONTINUABLE


async def test_a_conversation_with_a_running_job_cannot_be_deleted(chat):
    accepted = await chat.service().submit(user_id=chat.owner_id, request=chat.submission())
    conversations = ConversationRepository(chat.engines.sync)

    refused = pytest.raises(CustomHTTPException)
    with refused as error:
        conversations.delete(chat.conversation_id)
    chat.set(Generation, accepted.generation_id, status=GenerationStatus.CONTINUABLE)
    deleted = conversations.delete(chat.conversation_id)

    assert error.value.status_code == 409
    assert deleted is True
    (row,) = chat.rows(Conversation, Conversation.id == chat.conversation_id)
    assert row.deleted_at is not None


async def test_an_unreachable_broker_does_not_hold_the_reply(chat, monkeypatch):
    from app.services import background_generation

    monkeypatch.setattr(background_generation, "PUBLISH_WAIT_SECONDS", 0.05)
    released = threading.Event()

    try:
        async with asyncio.timeout(3):
            accepted = await chat.service(publisher=lambda _id: released.wait(10)).submit(
                user_id=chat.owner_id, request=chat.submission()
            )
    finally:
        released.set()

    assert chat.work(accepted.generation_id).next_dispatch_at is not None
