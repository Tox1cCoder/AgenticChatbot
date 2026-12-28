"""Accept background chat work once, and report on it afterwards.

Acceptance is a commit, not a delivery. Once :meth:`submit` returns, the job is
in PostgreSQL and due; whether the broker heard about it only decides how soon a
worker looks. Nothing here runs a model.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from app.ai.workflow.contracts import WorkflowRoutingException
from app.ai.workflow.state import build_checkpoint_thread_id
from app.core.exceptions import (
    AttachmentNotFoundError,
    AuthorizationException,
    BackgroundUnavailableError,
    ConversationTurnConflictError,
    IdempotencyKeyConflictError,
    InvalidAttachmentError,
    ResourceNotFoundException,
)
from app.factories.message_factory import MessageFactory
from app.repositories.background_generation import (
    AcceptedSubmission,
    ActiveTurnExists,
    AttachmentMissing,
    ConversationMissing,
    NewSubmission,
)
from app.schemas.generation import GenerationSnapshot
from app.schemas.message import BackgroundSubmit
from app.services.chat_image_service import StagedImage
from app.utils.cancellation import run_to_completion

logger = logging.getLogger(__name__)

PUBLISH_WAIT_SECONDS = 2.0

__all__ = ["BackgroundGenerationService", "RecentJobs", "submission_digest"]


@dataclass(frozen=True)
class RecentJobs:
    """One page of jobs. ``next_before`` is ``None`` on the last page."""

    items: list[GenerationSnapshot]
    next_before: UUID | None


def _inline_data(attachment: dict[str, Any]) -> str | None:
    return attachment.get("data") or attachment.get("base64") or None


def _attachment_identity(attachment: dict[str, Any]) -> dict[str, Any]:
    """An attachment as the turn sees it: what it is, not how it was sent."""
    identity = {"name": attachment.get("name") or "image"}
    data = _inline_data(attachment)
    if data:
        # A data URL and bare base64 carry the same picture.
        payload = data.split(",", 1)[1] if data.startswith("data:") else data
        identity["mime"] = attachment.get("mime") or attachment.get("mimeType") or "image/png"
        identity["bytes"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    elif attachment.get("image_id"):
        identity["image_id"] = str(attachment["image_id"]).lower()
    else:
        identity.update({key: value for key, value in attachment.items() if value})
    return identity


def _turn_options(request: BackgroundSubmit) -> dict[str, Any]:
    """The choices that shape the turn, beside its text and attachments."""
    return {
        "response_mode": request.response_mode,
        "device_id": str(request.device_id) if request.device_id else None,
        "model_request": request.model_config_field or None,
        "inline_rich_response_v1": request.inline_rich_response_v1,
        "answer_visuals_v1": request.answer_visuals_v1,
        "source_figures_v1": request.source_figures_v1,
    }


def submission_digest(request: BackgroundSubmit) -> str:
    """Fingerprint what was asked, so a reused key for something else is caught.

    The key itself is left out, and so is anything that only describes the
    transport. Text is taken exactly: two sends that differ by a space are two
    sends.
    """
    semantic = {
        "conversation_id": str(request.conversation_id),
        "content": request.content,
        "attachments": [_attachment_identity(item) for item in request.attachments or []],
        "options": _turn_options(request),
    }
    canonical = json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class BackgroundGenerationService:
    """The API's side of background work."""

    def __init__(
        self,
        *,
        repository: Any,
        conversation_validation_utils: Any,
        turn_coordinator: Any,
        chat_image_service: Any,
        enabled: bool,
        publisher: Callable[[UUID], Any] | None = None,
        history_invalidator: Callable[[str], Any] | None = None,
    ) -> None:
        self._repository = repository
        self._access = conversation_validation_utils
        self._turns = turn_coordinator
        self._images = chat_image_service
        self._enabled = bool(enabled)
        self._publisher = publisher
        self._invalidate_history = history_invalidator

    async def submit(self, *, user_id: UUID, request: BackgroundSubmit) -> GenerationSnapshot:
        """Accept a send, or return the job its key already names.

        The switch is consulted only for a key nobody has used: a client that
        lost its reply must be able to find the job it started, whether or not
        new ones are being taken.
        """
        await self._require_access(user_id, request.conversation_id)
        digest = submission_digest(request)
        existing = await self._find(user_id, request)
        if existing is not None:
            return self._replay(existing, digest)
        if not self._enabled:
            raise BackgroundUnavailableError

        accepted = await self._accept(user_id, request, digest)
        snapshot = self._replay(accepted, digest)
        if self._invalidate_history is not None:
            self._invalidate_history(str(request.conversation_id))
        await self._publish(snapshot.generation_id)
        return snapshot

    async def recent(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        limit: int = 20,
        before: UUID | None = None,
    ) -> RecentJobs:
        """Recent background jobs of one conversation, whatever state they are in."""
        await self._require_access(user_id, conversation_id)
        found = await self._repository.alist_recent(
            user_id=user_id, conversation_id=conversation_id, limit=limit + 1, before=before
        )
        items = found[:limit]
        return RecentJobs(
            items=items, next_before=items[-1].generation_id if len(found) > limit else None
        )

    async def _accept(
        self, user_id: UUID, request: BackgroundSubmit, digest: str
    ) -> AcceptedSubmission:
        staged: list[StagedImage] = []
        try:
            # A foreground turn holds this lock from its first write to its
            # last, including turns that keep no lifecycle row.
            async with self._turns.hold(
                str(request.conversation_id), request_id=request.idempotency_key
            ):
                existing = await self._find(user_id, request)
                if existing is not None:
                    return existing
                attachments = await self._stage(user_id, request, staged)
                accepted = await self._repository.aaccept(
                    self._new_submission(user_id, request, digest, attachments)
                )
                # Inside the block, so a key taken by another send since the
                # look above also gives back what this one staged.
                self._replay(accepted, digest)
        except BaseException as exc:
            for image in staged:
                await run_to_completion(self._images.discard, image)
            self._raise_public(exc)
            raise
        return accepted

    @staticmethod
    def _raise_public(exc: BaseException) -> None:
        """Turn a storage refusal into the answer the client gets, if it is one."""
        if isinstance(exc, ActiveTurnExists | WorkflowRoutingException):
            raise ConversationTurnConflictError from exc
        if isinstance(exc, ConversationMissing):
            raise ResourceNotFoundException(
                detail="Conversation not found", error_code="CONVERSATION_NOT_FOUND"
            ) from exc
        if isinstance(exc, AttachmentMissing):
            raise AttachmentNotFoundError from exc

    async def _stage(
        self, user_id: UUID, request: BackgroundSubmit, staged: list[StagedImage]
    ) -> list[dict[str, Any] | StagedImage]:
        """Put uploads on disk, recording each as it lands so a failure can undo it.

        An upload that cannot be stored refuses the send. The interactive path
        falls back to keeping the bytes in the message; a job that another host
        may run later has no such fallback.
        """
        attachments: list[dict[str, Any] | StagedImage] = []
        for item in request.attachments or []:
            data = _inline_data(item)
            if not data:
                attachments.append(dict(item))
                continue
            try:
                image = await run_to_completion(
                    lambda item=item, data=data: self._images.stage(
                        conversation_id=request.conversation_id,
                        user_id=user_id,
                        mime=item.get("mime") or item.get("mimeType") or "image/png",
                        data_b64=data,
                        name=item.get("name") or "image",
                    )
                )
            except ValueError as exc:
                raise InvalidAttachmentError(str(exc)) from exc
            staged.append(image)
            attachments.append(image)
        return attachments

    @staticmethod
    def _new_submission(
        user_id: UUID,
        request: BackgroundSubmit,
        digest: str,
        attachments: list[dict[str, Any] | StagedImage],
    ) -> NewSubmission:
        bare = request.model_copy(update={"attachments": None})
        message = MessageFactory.create_from_schema_with_role(bare, request.role)
        return NewSubmission(
            user_id=user_id,
            conversation_id=request.conversation_id,
            key=request.idempotency_key,
            digest=digest,
            message=message,
            # The message id is the turn's identity, as it is interactively.
            checkpoint_thread_id=build_checkpoint_thread_id(
                str(request.conversation_id), str(message["id"])
            ),
            options=_turn_options(request),
            attachments=attachments,
        )

    async def _find(self, user_id: UUID, request: BackgroundSubmit) -> AcceptedSubmission | None:
        return await self._repository.afind_submission(
            user_id=user_id,
            conversation_id=request.conversation_id,
            key=request.idempotency_key,
        )

    @staticmethod
    def _replay(accepted: AcceptedSubmission, digest: str) -> GenerationSnapshot:
        if accepted.digest != digest:
            raise IdempotencyKeyConflictError
        return accepted.snapshot

    async def _require_access(self, user_id: UUID, conversation_id: UUID) -> None:
        """A foreign conversation answers exactly like one that does not exist."""
        try:
            await self._access.avalidate_conversation_access(user_id, conversation_id)
        except AuthorizationException as exc:
            raise ResourceNotFoundException(
                detail="Conversation not found", error_code="CONVERSATION_NOT_FOUND"
            ) from exc

    async def _publish(self, generation_id: UUID) -> None:
        """Tell a worker now rather than at the next scan, if the broker will listen."""
        if self._publisher is None:
            return
        try:
            # Bounded, because an unreachable broker can take minutes to say so
            # and the job is already safe.
            async with asyncio.timeout(PUBLISH_WAIT_SECONDS):
                await run_to_completion(self._publisher, generation_id)
        except Exception:
            logger.warning(
                "Background generation %s was accepted but not published; the "
                "recovery scan will deliver it",
                generation_id,
                exc_info=True,
            )
