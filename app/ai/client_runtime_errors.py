from __future__ import annotations

from typing import Any, Literal

from pydantic import ValidationError

from app.core.background_context import current_lease
from app.core.mcp_adapter_utils import FailedToolContent, failed_text
from app.schemas.runtime_protocol import (
    RUNTIME_ERROR_NOT_STARTED,
    RUNTIME_ERROR_REQUEST_REJECTED,
    RUNTIME_ERROR_SENSITIVE_PATH,
    RuntimeErrorContext,
)
from shared.skills import errors as skill_errors

UNKNOWN_RUNTIME_ERROR = "UNKNOWN_RUNTIME_ERROR"

# The device refused the call before running anything: its own request checks,
# or a skill check that comes before the command is started.
NEVER_RAN_CODES = frozenset(
    {
        RUNTIME_ERROR_NOT_STARTED,
        RUNTIME_ERROR_REQUEST_REJECTED,
        RUNTIME_ERROR_SENSITIVE_PATH,
        skill_errors.CAPABILITY_NOT_FOUND,
        skill_errors.COMMAND_NOT_FOUND,
        skill_errors.INVALID_ARGUMENTS,
        skill_errors.MISSING_SECRET,
        skill_errors.PERMISSION_DENIED,
        skill_errors.PERMISSION_REQUIRED,
        skill_errors.SKILL_NOT_READY,
        skill_errors.SKILL_RUNTIME_STALE,
        skill_errors.SKILL_SETUP_FAILED,
        skill_errors.SKILL_SETUP_REQUIRED,
        skill_errors.UNSAFE_BUNDLE_PATH,
    }
)
# The tool ran and the device answered with a failure of its own. That says nothing
# about how far it got: an interactive turn leaves that to the person watching, and a
# background turn counts the write as one that may have happened. Every code in
# neither set -- a timeout, a lost connection, one this server does not know --
# leaves the effect undecided.
REPORTED_FAILURE_CODES = frozenset(
    {skill_errors.RUNTIME_ERROR, skill_errors.REMOTE_API_ERROR, "ToolException"}
)

ClientRuntimeErrorKind = Literal[
    "validation",
    "permission",
    "session",
    "network",
    "timeout",
    "unknown",
]


class ClientRuntimeToolError(RuntimeError):
    """Typed sidecar failure that preserves structured runtime context."""

    def __init__(self, context: RuntimeErrorContext):
        super().__init__(context.message)
        self.context = context


def not_sent(message: str) -> FailedToolContent:
    """Answer a call the device was never sent.

    An interactive turn reads ``message`` as the tool's failure and goes on. In a
    background turn nobody is there to see that the device is away, so the call
    fails as one that never ran, which lets it be sent when the device is back.
    """
    if current_lease() is None:
        return failed_text(message)
    raise ClientRuntimeToolError(
        RuntimeErrorContext(message=message, code=RUNTIME_ERROR_NOT_STARTED)
    )


def runtime_error_context_from_response(response: dict[str, Any]) -> RuntimeErrorContext:
    """Safely recover structured context from an unsuccessful sidecar response."""
    raw_context = response.get("error_context")
    context: RuntimeErrorContext | None = None
    if isinstance(raw_context, RuntimeErrorContext):
        context = raw_context
    elif isinstance(raw_context, dict):
        try:
            context = RuntimeErrorContext.model_validate(raw_context)
        except ValidationError:
            context = None

    if context is not None:
        if context.code:
            return context
        return context.model_copy(update={"code": UNKNOWN_RUNTIME_ERROR})

    raw_message = response.get("error")
    message = (
        str(raw_message).strip()
        if raw_message not in (None, "")
        else "Client runtime tool failed without structured error context."
    )
    return RuntimeErrorContext(message=message, code=UNKNOWN_RUNTIME_ERROR)


def client_runtime_error_from_response(response: dict[str, Any]) -> ClientRuntimeToolError:
    return ClientRuntimeToolError(runtime_error_context_from_response(response))


def classify_client_runtime_error_code(code: str | None) -> ClientRuntimeErrorKind:
    normalized = str(code or "").strip().upper()
    if normalized.startswith(("INVALID_", "VALIDATION_")):
        return "validation"
    if normalized.startswith(("PERMISSION_", "DENIED_")):
        return "permission"
    if normalized.startswith(("DEVICE_", "SESSION_", "CATALOG_")):
        return "session"
    if normalized.startswith(("NETWORK_", "UNAVAILABLE_")):
        return "network"
    if normalized.startswith("TIMEOUT_"):
        return "timeout"
    return "unknown"
