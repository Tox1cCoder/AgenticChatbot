"""What a person does about a background turn, through the production services."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from app.models.hitl_interrupt import HITLInterrupt
from app.schemas.generation import GenerationSnapshot, StopGenerationCommand
from app.schemas.message import BackgroundContinueRequest, BackgroundResumeRequest
from app.services.generation_control_bus import InMemoryGenerationControlBus
from app.services.generation_control_service import GenerationControlService
from app.services.message_service import MessageService
from tests.durable_chat_support import DurableChat


def new_key() -> str:
    return f"command-{uuid4()}"


class Decisions:
    """The part of the approval audit that writes, kept in a list."""

    def __init__(self) -> None:
        self.written: list[dict[str, Any]] = []

    def create(self, data: dict[str, Any]) -> None:
        self.written.append(data)


def commands(chat: DurableChat, audit: Decisions | None = None, **overrides: Any):
    messages = MessageService.__new__(MessageService)
    messages.tool_approval_repository = audit
    return chat.service(messages=messages, **overrides)


def control(chat: DurableChat, bus: Any = None) -> GenerationControlService:
    return GenerationControlService(
        repository=chat.generations,
        background_repository=chat.repository,
        bus=bus or InMemoryGenerationControlBus(),
        stop_wait_seconds=0,
    )


def asked(chat: DurableChat, generation_id: UUID) -> HITLInterrupt:
    """The approval request the job is parked on."""
    (record,) = chat.rows(
        HITLInterrupt, HITLInterrupt.id == chat.work(generation_id).interrupt_id
    )
    return record


def resume_request(
    chat: DurableChat, generation_id: UUID, decision: str | None = "approve", **overrides: Any
) -> BackgroundResumeRequest:
    """An answer to whatever the job waits for. ``decision`` covers every call asked about."""
    fields = {
        name: overrides.pop(name)
        for name in ("idempotencyKey", "expectedVersion", "interruptId", "decisions")
        if name in overrides
    }
    decisions = []
    if decision is not None:
        decisions = [
            {"type": decision, "toolCallId": request["tool_call_id"], **overrides}
            for request in asked(chat, generation_id).action_requests_json
        ]
    return BackgroundResumeRequest.model_validate(
        {
            "conversationId": chat.conversation_id,
            "interruptId": chat.work(generation_id).interrupt_id,
            "expectedVersion": chat.generation(generation_id).version,
            "idempotencyKey": new_key(),
            "decisions": decisions,
            **fields,
        }
    )


async def resume(
    chat: DurableChat, generation_id: UUID, decision: str | None = "approve", **overrides: Any
) -> GenerationSnapshot:
    return await commands(chat).resume(
        user_id=chat.owner_id,
        generation_id=generation_id,
        request=resume_request(chat, generation_id, decision, **overrides),
    )


def continue_request(
    chat: DurableChat, generation_id: UUID, **overrides: Any
) -> BackgroundContinueRequest:
    generation = chat.generation(generation_id)
    return BackgroundContinueRequest.model_validate(
        {
            "conversationId": chat.conversation_id,
            "continuationId": generation.continuation_id,
            "expectedVersion": generation.version,
            "idempotencyKey": new_key(),
            **overrides,
        }
    )


async def continue_(
    chat: DurableChat, generation_id: UUID, **overrides: Any
) -> GenerationSnapshot:
    return await commands(chat).continue_(
        user_id=chat.owner_id,
        generation_id=generation_id,
        request=continue_request(chat, generation_id, **overrides),
    )


async def stop(
    chat: DurableChat,
    generation_id: UUID,
    *,
    bus: Any = None,
    key: str | None = None,
    version: int | None = None,
) -> GenerationSnapshot:
    return await control(chat, bus).request_stop(
        StopGenerationCommand(
            generation_id=generation_id,
            conversation_id=chat.conversation_id,
            user_id=chat.owner_id,
            idempotency_key=key or new_key(),
            expected_version=version or chat.generation(generation_id).version,
        )
    )
