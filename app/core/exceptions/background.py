"""Refusals of the background chat API, mapped to the API error contract."""

from __future__ import annotations

from fastapi import status

from .http import CustomHTTPException


class BackgroundUnavailableError(CustomHTTPException):
    """503 — this deployment is not accepting new background work."""

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Background chat is not accepting new requests right now.",
            error_code="background_unavailable",
        )


class IdempotencyKeyConflictError(CustomHTTPException):
    """409 — the key already names a request with other inputs."""

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            detail="This idempotency key was already used for a different request.",
            error_code="idempotency_key_conflict",
        )


class ConversationTurnConflictError(CustomHTTPException):
    """409 — a turn is running in this conversation. Worth a retry later."""

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another turn is already running in this conversation.",
            error_code="conversation_turn_conflict",
        )


class InvalidAttachmentError(CustomHTTPException):
    """422 — an upload that cannot be decoded or is too large to store."""

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=422, detail=detail, error_code="INVALID_ATTACHMENT")


class AttachmentNotFoundError(CustomHTTPException):
    """404 — a reference to an upload this user does not have."""

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Attachment not found.",
            error_code="ATTACHMENT_NOT_FOUND",
        )
