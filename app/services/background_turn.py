"""One run of a background turn: the graph, then its reply, saved in one go.

The interactive path does the same work around a socket: it streams, saves the
pieces as they arrive and closes the row at the end. Here nothing is visible
until the settlement commits, so everything before it may be repeated by another
worker and everything after it may be lost. What is slow or remote happens
before, what must agree happens inside, and what the user could do without
happens after.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from app.ai import research_budget
from app.ai.client_runtime_tools import get_active_client_runtime_session
from app.ai.durable_execution import CheckpointMissing, TurnState
from app.ai.schemas import GraphStateView
from app.ai.workflow.background_tools import DeviceWait, device_deadline, returning_device
from app.core.background_context import acting_under, after_settlement
from app.core.config import settings
from app.core.exceptions import CustomHTTPException
from app.core.turn_budget import TurnBudget, spending
from app.models.enums import PlanLifecycle
from app.models.generation import GenerationStatus, WorkOperation
from app.repositories.background_settlement import (
    ApprovalRequest,
    ContinuationOffer,
    DeviceReconnect,
    TurnReply,
)
from app.repositories.chat_image import ChatImageRepository
from app.repositories.web_image_reference import WebImageReferenceRepository
from app.schemas.generation import BackgroundJob
from app.schemas.message import MessageCreate
from app.schemas.workflow import WorkflowExecutionRequest, WorkflowResponse
from app.services.background_answer import AcceptedAnswer, AnswerUnusable
from app.services.background_runner import TurnFailed
from app.services.chat_image_service import ChatImageStorageService, StagedImage
from app.services.message_service import MessageService, _InterruptPersistContext
from app.usage import UsageContext
from app.utils.cancellation import await_to_completion, run_to_completion
from app.utils.text_processing import fix_markdown_code_blocks

logger = logging.getLogger(__name__)

__all__ = ["BackgroundTurnExecutor"]

_UNTITLED = {None, "", "New Conversation", "Untitled"}

DEVICE_WAIT_TEXT = (
    "This task is waiting for your device, which is not connected. Reconnect it and "
    "resume the task. Nothing was sent to the device while it was away."
)


class _DeviceAway(Exception):
    """The turn needs a device that is not there, and has not started."""


class BackgroundTurnExecutor:
    """Runs a claimed job's turn and settles it.

    Built on :class:`MessageService` for everything an answer goes through on its
    way into the history, so a background answer is saved like any other.
    """

    def __init__(self, *, messages: MessageService, repository: Any) -> None:
        self._messages = messages
        self._ai = messages.ai_service
        self._images: ChatImageStorageService | None = messages.chat_image_service
        self._repository = repository

    async def __call__(self, job: BackgroundJob) -> Callable[[], Awaitable[None]]:
        """Run the turn and commit its outcome. Returns what may follow the commit.

        Raises :class:`TurnFailed` for a turn that ends without an answer, and
        ``LeaseLost`` when the job is no longer this worker's.
        """
        # Another process saved the question; this one may hold an older history.
        self._ai.invalidate_history_cache(str(job.conversation_id))
        question = await self._messages.repository.aget_by_id(UUID(job.logical_turn_id))
        if question is None:
            raise TurnFailed("message_missing")
        budget = TurnBudget(job.usage, partial(self._repository.acharge, job.lease))
        with acting_under(job.lease), spending(budget):
            state, response = await self._advance(job, question)
            staged: list[StagedImage] = []
            try:
                reply = await self._reply(job, state, response, staged)
            except BaseException:
                await self._discard(staged)
                raise
            # Never cut in half: whether the answer was saved decides everything
            # that follows, here and in the worker that comes next.
            status = await await_to_completion(self._settle(job, reply, staged))
        return partial(self._follow_up, job, question.content, reply, status)

    # -- running the graph ----------------------------------------------------

    async def _advance(
        self, job: BackgroundJob, question: Any
    ) -> tuple[TurnState, WorkflowResponse | None]:
        starts = job.operation is WorkOperation.START
        try:
            answer = AcceptedAnswer.open(job)
        except AnswerUnusable as exc:
            raise TurnFailed("decision_unusable") from exc
        if not starts:
            self._remember_research(job)
        try:
            return await self._ai.advance_turn(
                thread_id=job.checkpoint_thread_id,
                usage=UsageContext(
                    user_id=job.user_id,
                    conversation_id=job.conversation_id,
                    request_message_id=question.id,
                    correlation_id=job.checkpoint_thread_id,
                    operation="workflow",
                ),
                start=partial(self._request, job, question) if starts else None,
                answer=answer.command_for if answer is not None else lambda _state: None,
                before_resuming=partial(self._require_same_world, job),
            )
        except CheckpointMissing as exc:
            raise TurnFailed("checkpoint_missing") from exc
        except _DeviceAway:
            return TurnState({}, device=DeviceWait(job.options["device_id"])), None

    @staticmethod
    def _remember_research(job: BackgroundJob) -> None:
        """Restore what was searched for before the pause, so it is not repeated."""
        if job.research_accounting is None:
            return
        try:
            research_budget.install_research_budget(
                job.research_accounting,
                logical_turn_id=job.logical_turn_id,
                conversation_id=str(job.conversation_id),
            )
        except research_budget.ResearchAccountingUnreadable as exc:
            raise TurnFailed("research_accounting_unreadable") from exc

    def _researched(self, job: BackgroundJob) -> dict[str, Any] | None:
        return self._messages._research_accounting_snapshot(
            job.logical_turn_id, job.conversation_id
        )

    async def _require_same_world(self, job: BackgroundJob) -> None:
        """End a turn that may not go on: its agent is gone, or a write is unaccounted for.

        Going on after such a write would let the model act on a history in which the
        action never happened.
        """
        try:
            await asyncio.to_thread(
                self._messages._revalidate_resume_custom_agent,
                job.user_id,
                job.conversation_id,
                job.active_agent_id,
            )
        except CustomHTTPException as exc:
            raise TurnFailed(exc.error_code or "execution_failed") from exc
        if await self._ai.turn_has_unresolved_write(
            user_id=job.user_id,
            conversation_id=job.conversation_id,
            thread_id=job.checkpoint_thread_id,
            turn_id=job.logical_turn_id,
        ):
            raise TurnFailed("mutation_outcome_unknown")

    async def _request(self, job: BackgroundJob, question: Any) -> WorkflowExecutionRequest:
        """The turn's input, rebuilt from what was accepted and what is allowed now."""
        options = job.options
        if await self._device_is_away(job):
            # Built without it, the turn would never learn that it had a device.
            raise _DeviceAway
        message = MessageCreate(
            conversation_id=job.conversation_id,
            content=question.content,
            device_id=options.get("device_id"),
            attachments=await self._attachments(job) or None,
            model_config_field=options.get("model_request"),
            inline_rich_response_v1=bool(options.get("inline_rich_response_v1")),
            answer_visuals_v1=bool(options.get("answer_visuals_v1")),
            source_figures_v1=bool(options.get("source_figures_v1")),
            response_mode=options.get("response_mode") or "auto",
        )
        _, _, request = await self._messages._build_user_message_workflow_request(
            message_create_data=message,
            user_id=job.user_id,
            conversation=await self._conversation(job),
            user_message_id=question.id,
            assistant_message_id=job.reserved_reply_id,
        )
        return request.model_copy(update={"thread_id": job.checkpoint_thread_id})

    @staticmethod
    async def _device_is_away(job: BackgroundJob) -> bool:
        device_id = job.options.get("device_id")
        if not device_id or not settings.enable_client_runtime_bridge:
            return False
        look = partial(
            get_active_client_runtime_session,
            user_id=str(job.user_id),
            device_id=str(device_id),
        )
        return await returning_device(look, device_deadline()) is None

    async def _attachments(self, job: BackgroundJob) -> list[dict[str, str]]:
        """The accepted uploads with their bytes, as an interactive send has them.

        Read again under the owner's name: what was allowed at acceptance may
        have been deleted since. A turn is not run without a picture it is about.
        """
        loaded = []
        for attachment in job.attachments:
            image_id = attachment.get("image_id")
            if not image_id:
                loaded.append({key: str(value) for key, value in attachment.items()})
                continue
            data_url = None
            if self._images is not None:
                try:
                    data_url = await asyncio.to_thread(
                        self._images.load_data_url, UUID(str(image_id)), job.user_id
                    )
                except OSError:
                    logger.warning("Background upload %s could not be read", image_id)
            if data_url is None:
                raise TurnFailed("attachment_unavailable")
            header, data = data_url.split(",", 1)
            mime = header.removeprefix("data:").split(";", 1)[0]
            loaded.append(
                {"name": str(attachment.get("name") or "image"), "mime": mime, "data": data}
            )
        return loaded

    async def _conversation(self, job: BackgroundJob) -> Any:
        repository = self._messages.conversation_validation_utils.conversation_repository
        return await repository.aget_by_id(job.conversation_id)

    # -- preparing the reply --------------------------------------------------

    async def _reply(
        self,
        job: BackgroundJob,
        state: TurnState,
        response: WorkflowResponse | None,
        staged: list[StagedImage],
    ) -> TurnReply:
        if state.approval is not None and response is not None:
            return self._approval_reply(job, state, response)
        if state.device is not None:
            return self._device_reply(job, state)
        if state.continuation is not None:
            return await self._partial_reply(job, state)
        if response is None:
            raise TurnFailed("no_response_generated")
        return await self._answer(job, state, response, staged)

    def _approval_reply(
        self, job: BackgroundJob, state: TurnState, response: WorkflowResponse
    ) -> TurnReply:
        interrupt = dict(response.metadata["interrupt"])
        context = _InterruptPersistContext(
            sanitized_persona=state.values.get("persona"),
            pending_tool_calls=interrupt.get("action_requests"),
            thread_id=job.checkpoint_thread_id,
            user_id=job.user_id,
            message_id=job.reserved_reply_id,
            active_agent_id=response.agent_id,
            custom_agents=GraphStateView(state.values).custom_agents(),
        )
        return TurnReply(
            content="",
            metadata=self._messages._interrupt_message_metadata(interrupt, context),
            active_agent_id=response.agent_id,
            checkpoint_id=state.checkpoint_id,
            pause=ApprovalRequest(
                interrupt_id=interrupt["interrupt_id"],
                interrupt_ids=state.approval.interrupt_ids,
                record=self._messages._interrupt_record_fields(interrupt),
            ),
            research_accounting=self._researched(job),
            attach=partial(self._record_plan, job, None, PlanLifecycle.paused, False),
        )

    def _device_reply(self, job: BackgroundJob, state: TurnState) -> TurnReply:
        return TurnReply(
            content=DEVICE_WAIT_TEXT,
            metadata={
                "partial": True,
                "waiting_for_device": {
                    "device_id": state.device.device_id,
                    "tools": list(state.device.tool_names),
                },
            },
            active_agent_id=state.values.get("active_agent_id"),
            checkpoint_id=state.checkpoint_id,
            pause=DeviceReconnect(interrupt_ids=state.device.interrupt_ids),
            research_accounting=self._researched(job),
            attach=partial(self._record_plan, job, None, PlanLifecycle.paused, False),
        )

    async def _partial_reply(self, job: BackgroundJob, state: TurnState) -> TurnReply:
        """A validated partial, for a turn that ran out of budget."""
        payload = state.continuation.model_dump(mode="json")
        agent_id = payload.get("active_agent_id") or None
        metadata = self._messages._continuation_pause_metadata(
            payload,
            generation_id=job.lease.generation_id,
            sanitized_persona=state.values.get("persona"),
        )
        self._messages._attach_active_agent_metadata(
            metadata, agent_id, GraphStateView(state.values).custom_agents()
        )
        content = payload["validated_content"].strip()
        content, metadata = await self._messages._externalize_remote_rich_images(
            fix_markdown_code_blocks(content) if content else content,
            metadata,
            job.conversation_id,
            job.user_id,
        )
        return TurnReply(
            content=content,
            metadata=metadata,
            active_agent_id=agent_id,
            checkpoint_id=state.checkpoint_id,
            pause=ContinuationOffer(
                execution_epoch=state.continuation.execution_epoch,
                execution_budget=payload["budget"] or None,
            ),
            research_accounting=self._researched(job),
            attach=partial(self._select_web_images, job),
        )

    async def _answer(
        self,
        job: BackgroundJob,
        state: TurnState,
        response: WorkflowResponse,
        staged: list[StagedImage],
    ) -> TurnReply:
        code = response.error.get("code") if isinstance(response.error, dict) else None
        if code == "response_mode_conflict":
            raise TurnFailed(code)
        try:
            content, metadata = await self._messages._prepare_answer(
                response,
                conversation_id=job.conversation_id,
                user_id=job.user_id,
                sanitized_persona=state.values.get("persona"),
                reply_to_user_message_id=UUID(job.logical_turn_id),
                store_image=partial(self._stage, job, staged),
            )
        except CustomHTTPException as exc:
            # A typed failure of the turn, not an answer to publish.
            raise TurnFailed(exc.error_code or "execution_failed") from exc
        if job.lease.epoch > 0:
            metadata.update(
                partial=True,
                continued=True,
                generation_id=str(job.lease.generation_id),
                logical_turn_id=job.logical_turn_id,
                execution_epoch=job.lease.epoch,
            )
        budget = state.values.get("execution_budget") or {}
        spent = budget if budget.get("exhausted_by") else None
        if spent is not None:
            metadata.update(partial=True, exhausted_by=spent["exhausted_by"])
        conversation = await self._conversation(job)
        todos = (response.metadata or {}).get("todos")
        plan = partial(
            self._record_plan,
            job,
            todos if isinstance(todos, list) else None,
            self._messages._infer_plan_lifecycle(
                response=response,
                current_lifecycle=getattr(conversation, "plan_lifecycle", None),
            ),
            bool(state.values.get("planning_mode_enabled")),
        )

        def attach(session: Session, metadata: dict[str, Any]) -> None:
            self._insert_images(session, staged, metadata)
            self._select_web_images(job, session, metadata)
            plan(session, metadata)

        return TurnReply(
            content=content,
            metadata=metadata,
            active_agent_id=response.agent_id or None,
            checkpoint_id=state.checkpoint_id,
            spent_budget=spent,
            attach=attach,
        )

    def _stage(
        self, job: BackgroundJob, staged: list[StagedImage], *, mime: str, data_b64: str, name: str
    ) -> dict[str, str]:
        """Put a generated image on disk. Its row is written with the answer."""
        image = self._images.stage(
            conversation_id=job.conversation_id,
            user_id=job.user_id,
            mime=mime,
            data_b64=data_b64,
            name=name,
        )
        staged.append(image)
        return ChatImageStorageService.reference(image.record, name=name, sha=image.sha256)

    # -- saving it ------------------------------------------------------------

    async def _settle(
        self, job: BackgroundJob, reply: TurnReply, staged: list[StagedImage]
    ) -> GenerationStatus:
        try:
            return await self._repository.asettle(job.lease, reply)
        except BaseException:
            await self._discard(staged)
            raise

    async def _discard(self, staged: list[StagedImage]) -> None:
        for image in staged:
            await run_to_completion(self._images.discard, image)

    @staticmethod
    def _insert_images(
        session: Session, staged: list[StagedImage], metadata: dict[str, Any]
    ) -> None:
        """Insert the rows, and point the answer at whichever row owns the bytes."""
        stored = {}
        for image in staged:
            row = ChatImageRepository.insert_in_session(session, image.record)
            stored[str(image.record["id"])] = ChatImageStorageService.reference(
                row, name=image.name, sha=image.sha256
            )
        if stored:
            metadata["images"] = [
                stored.get(str(entry.get("image_id")), entry) for entry in metadata["images"]
            ]

    def _select_web_images(
        self, job: BackgroundJob, session: Session, metadata: dict[str, Any]
    ) -> None:
        image_ids = self._messages._persisted_web_image_ids(metadata)
        if image_ids:
            WebImageReferenceRepository.select_in_session(
                session, image_ids, user_id=job.user_id, conversation_id=job.conversation_id
            )

    def _record_plan(
        self,
        job: BackgroundJob,
        todos: list[dict[str, Any]] | None,
        lifecycle: PlanLifecycle | None,
        planning: bool,
        session: Session,
        metadata: dict[str, Any],
    ) -> None:
        """Bring the plan in line with the turn. Never costs the user the answer."""
        plans = self._messages.task_plan_service
        if plans is None or not (planning or todos is not None or lifecycle is not None):
            return
        try:
            with session.begin_nested():
                upcoming = plans.record_turn_in_session(
                    session, job.conversation_id, todos=todos, lifecycle=lifecycle
                )
        except Exception:
            logger.warning("Could not update the plan of a background turn", exc_info=True)
            return
        if todos is not None:
            metadata["todos_synced"] = True
        if planning and upcoming is not None:
            metadata["next_task"] = self._messages._next_task_metadata(upcoming)

    # -- afterwards -----------------------------------------------------------

    async def _follow_up(
        self, job: BackgroundJob, question: str, reply: TurnReply, status: GenerationStatus
    ) -> None:
        """Everything the saved answer is complete without."""
        self._ai.invalidate_history_cache(str(job.conversation_id))
        steps = [self._title(job, question)]
        if status is GenerationStatus.COMPLETED:
            steps += [self._compact(job), self._suggest(job, question, reply.content)]
        for failure in await asyncio.gather(*steps, return_exceptions=True):
            if isinstance(failure, Exception):
                logger.warning("Background follow-up failed: %s", type(failure).__name__)

    async def _compact(self, job: BackgroundJob) -> None:
        with after_settlement(job.lease.generation_id):
            await self._ai.compact_checkpoint_after_terminal_response(job.checkpoint_thread_id)

    async def _title(self, job: BackgroundJob, question: str) -> None:
        starts = job.operation is WorkOperation.START
        if not starts or job.options.get("response_mode") == "answer_only":
            return
        conversation = await self._conversation(job)
        if conversation is not None and conversation.title in _UNTITLED:
            await self._messages._generate_title_async(
                job.conversation_id, question, user_id=job.user_id
            )

    async def _suggest(self, job: BackgroundJob, question: str, answer: str) -> None:
        extra: dict[str, Any] = {}
        await self._messages._generate_and_add_suggestions(
            question,
            answer,
            extra,
            user_id=job.user_id,
            conversation_id=job.conversation_id,
            request_message_id=UUID(job.logical_turn_id),
        )
        if extra:
            await self._messages.repository.aannotate(job.reserved_reply_id, extra)
