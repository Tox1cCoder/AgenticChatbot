"""Ask an image model once, however often the process around it dies.

The image specialist has no tool call to hang a receipt on: the model's answer is
the image, and asking again is a second charge. So each request gets an id of its
own, checkpointed in a step before the one that sends it. A process that takes
over finds the same id, and with it the images if they were made.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, NotRequired
from uuid import UUID, uuid4

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState, ModelResponse
from langchain_core.messages import AIMessage, messages_from_dict, messages_to_dict

from app.ai.provider_resilience import provider_refused
from app.ai.utils import extract_inline_images_from_content, make_json_safe
from app.core.background_context import current_lease
from app.services.tool_execution_receipt_service import (
    MutationExecutionScope,
    MutationOutcomeUnknown,
    MutationRejected,
    NormalizedToolResult,
    operation_digest,
)

logger = logging.getLogger(__name__)

__all__ = ["RecordedGenerationMiddleware"]

GENERATION_TOOL_ID = "internal::image_generation"
GENERATION_UNKNOWN_TEXT = (
    "The image request was sent, but its result never arrived. It may have been "
    "generated and charged, so it was not sent again."
)
_STORED_IMAGE = "stored_image"


class _GenerationState(AgentState):
    generation_request_id: NotRequired[str]


class RecordedGenerationMiddleware(AgentMiddleware):
    """Runs outside provider retries, so that one receipt covers all of them."""

    state_schema = _GenerationState

    def __init__(self, *, scope: Any, tool_execution: Any, images: Any) -> None:
        super().__init__()
        self._scope = scope
        self._tool_execution = tool_execution
        self._images = images
        self._undecided = False

    def may_resend(self, exc: BaseException) -> bool:
        """Whether a failed attempt proves that nothing was generated."""
        if not provider_refused(exc):
            self._undecided = True
        return not self._undecided

    async def abefore_model(self, state: Any, runtime: Any = None) -> dict[str, Any]:
        return {"generation_request_id": uuid4().hex}

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        self._undecided = False
        failure: list[Exception] = []
        answer: list[Any] = []

        async def generate(**_: Any) -> NormalizedToolResult:
            try:
                response = await handler(request)
            except Exception as exc:
                failure.append(exc)
                if self._undecided:
                    raise
                raise MutationRejected("image_generation_refused") from exc
            answer.append(response)
            return NormalizedToolResult(produced=await self._recorded(response))

        try:
            result = await self._scope.receipt_service.execute_mutation(
                self._receipt(request.state["generation_request_id"]), generate
            )
        except MutationRejected:
            raise failure[0] from None
        except MutationOutcomeUnknown:
            self._tool_execution.mutation_outcome_unknown = True
            return ModelResponse(result=[AIMessage(content=GENERATION_UNKNOWN_TEXT)])
        return answer[0] if answer else await self._restored(result.produced or {})

    def _receipt(self, request_id: str) -> MutationExecutionScope:
        scope = self._scope
        return MutationExecutionScope(
            thread_id=scope.thread_id or "",
            dispatch_id=scope.dispatch_id,
            task_id=scope.task_id,
            tool_call_id=request_id,
            tool_id=GENERATION_TOOL_ID,
            user_id=UUID(str(scope.user_id)),
            conversation_id=UUID(str(scope.conversation_id)),
            turn_id=scope.turn_id or "",
            operation_digest=operation_digest(tool_id=GENERATION_TOOL_ID, arguments={}),
            lease=current_lease(),
        )

    async def _recorded(self, response: ModelResponse) -> dict[str, Any]:
        """The answer in a form a receipt can hold: its images by reference."""
        messages = []
        for message in response.result:
            if isinstance(message.content, list):
                blocks = [await self._stored(block) for block in message.content]
                message = message.model_copy(update={"content": blocks})
            messages.append(message)
        return {"messages": make_json_safe(messages_to_dict(messages))}

    async def _stored(self, block: Any) -> Any:
        inline = extract_inline_images_from_content([block])
        if not inline:
            return block
        (stored,) = await self._scope.store_images([inline[0]])
        reference = stored.get("stored_ref")
        if reference is None:
            return block
        return {"type": _STORED_IMAGE, "image_id": reference["image_id"]}

    async def _restored(self, produced: dict[str, Any]) -> ModelResponse:
        messages = messages_from_dict(produced.get("messages") or [])
        for index, message in enumerate(messages):
            if isinstance(message.content, list):
                blocks = [await self._loaded(block) for block in message.content]
                messages[index] = message.model_copy(update={"content": blocks})
        return ModelResponse(result=messages)

    async def _loaded(self, block: Any) -> Any:
        if not isinstance(block, dict) or block.get("type") != _STORED_IMAGE:
            return block
        try:
            url = await asyncio.to_thread(
                self._images.load_data_url,
                UUID(str(block["image_id"])),
                UUID(str(self._scope.user_id)),
            )
        except OSError as exc:
            logger.warning("A generated image could not be read: %s", type(exc).__name__)
            url = None
        if url is None:
            return {"type": "text", "text": "The generated image is no longer available."}
        return {"type": "image_url", "image_url": {"url": url}}
