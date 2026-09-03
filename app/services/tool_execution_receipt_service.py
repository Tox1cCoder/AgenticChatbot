"""Crash-safe execution of approved, externally visible tool mutations."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel, ConfigDict, Field

from app.models.tool_execution_receipt import ReceiptStatus

_MAX_STORED_RESULT_BYTES = 64 * 1024
_SERVER_ONLY_RESULT_KEYS = frozenset(
    {
        "execution_key",
        "executionkey",
        "idempotency_key",
        "idempotencykey",
        "provider_receipt_id",
        "providerreceiptid",
    }
)


class MutationExecutionScope(BaseModel):
    """Server-owned identifiers for one mutation execution attempt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str = Field(min_length=1, max_length=320)
    dispatch_id: str = Field(min_length=1, max_length=160)
    task_id: str = Field(min_length=1, max_length=160)
    tool_call_id: str = Field(min_length=1, max_length=255)
    tool_id: str = Field(min_length=1, max_length=512)
    user_id: UUID
    conversation_id: UUID
    turn_id: str = Field(min_length=1, max_length=160)
    provider_idempotency: bool = False


@dataclass(frozen=True)
class NormalizedToolResult:
    """One tool result normalized for receipt storage and pipeline replay.

    ``provider_receipt_id`` is deliberately separate from ``content``.  The
    execution pipeline consumes only ``content`` and never places this server
    field into a model message, artifact, stream, or log record.
    """

    content: Any
    artifact_ref: str | None = None
    provider_receipt_id: str | None = None
    error_code: str | None = None
    error_detail: dict[str, Any] | None = None
    error_content: str | None = None
    execution_detail: dict[str, Any] | None = None

    @classmethod
    def from_storage(
        cls,
        value: dict[str, Any] | None,
        *,
        artifact_ref: str | None,
    ) -> NormalizedToolResult:
        payload = value if isinstance(value, dict) else {}
        return cls(
            content=payload.get("content"),
            artifact_ref=artifact_ref or _text_or_none(payload.get("artifact_ref")),
            error_code=_text_or_none(payload.get("error_code")),
            error_detail=_dict_or_none(payload.get("error_detail")),
            error_content=_text_or_none(payload.get("error_content")),
            execution_detail=_dict_or_none(payload.get("execution_detail")),
        )

    def storage_payload(self, *, redactions: Iterable[str | None] = ()) -> dict[str, Any]:
        """Return a bounded, model-safe JSONB representation of this result."""

        private_values = _private_values(redactions)
        payload = {
            "content": _without_server_fields(self.content, private_values=private_values),
            "artifact_ref": _redact_text(self.artifact_ref, private_values),
            "error_code": _sanitize_error_code(self.error_code, private_values=private_values),
            "error_detail": _without_server_fields(
                self.error_detail, private_values=private_values
            ),
            "error_content": _redact_text(self.error_content, private_values),
            "execution_detail": _without_server_fields(
                self.execution_detail, private_values=private_values
            ),
        }
        payload = {key: value for key, value in payload.items() if value is not None}
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            default=str,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(encoded) > _MAX_STORED_RESULT_BYTES:
            raise ValueError("tool_execution_receipt_result_too_large")
        return json.loads(encoded)

    def model_safe(self, *, redactions: Iterable[str | None] = ()) -> NormalizedToolResult:
        """Drop receipt/private provider fields before a result returns to the pipeline."""

        private_values = _private_values(redactions)
        return NormalizedToolResult(
            content=_without_server_fields(self.content, private_values=private_values),
            artifact_ref=_redact_text(self.artifact_ref, private_values),
            error_code=_sanitize_error_code(self.error_code, private_values=private_values),
            error_detail=_without_server_fields(self.error_detail, private_values=private_values),
            error_content=_redact_text(self.error_content, private_values),
            execution_detail=_without_server_fields(
                self.execution_detail, private_values=private_values
            ),
        )


class MutationOutcomeUnknown(RuntimeError):
    """A mutation may have reached its provider, but no durable result exists."""

    def __init__(self, execution_key: str) -> None:
        super().__init__("mutation_outcome_unknown")
        self.execution_key = execution_key


def execution_key(scope: MutationExecutionScope) -> str:
    """Derive the stable receipt key from checkpoint and dispatch identity only."""

    raw = "\x1f".join(
        (scope.thread_id, scope.dispatch_id, scope.task_id, scope.tool_call_id)
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ToolExecutionReceiptService:
    """Execute a mutation once, replaying only durable known outcomes.

    ``invoke`` receives the server-only receipt key.  A provider-idempotent
    adapter may forward that key out of band; it must never append the key to
    model-produced tool arguments.
    """

    def __init__(self, repository: Any) -> None:
        self.repository = repository

    async def execute_mutation(
        self,
        scope: MutationExecutionScope,
        invoke: Callable[[str], Awaitable[NormalizedToolResult]],
    ) -> NormalizedToolResult:
        key = execution_key(scope)
        reservation = self.repository.reserve(scope, key)
        receipt = reservation.receipt
        status = ReceiptStatus(receipt.status)

        if reservation.created:
            return await self._invoke_and_record(scope, key, invoke)
        if status is ReceiptStatus.COMPLETED or status is ReceiptStatus.FAILED:
            return NormalizedToolResult.from_storage(
                receipt.result,
                artifact_ref=receipt.artifact_ref,
            ).model_safe(redactions=(key, receipt.provider_receipt_id))
        if status is ReceiptStatus.OUTCOME_UNKNOWN:
            raise MutationOutcomeUnknown(key)
        if status is ReceiptStatus.RESERVED and scope.provider_idempotency:
            return await self._invoke_and_record(scope, key, invoke)

        self.repository.transition(
            scope,
            key,
            expected_status=ReceiptStatus.RESERVED,
            status=ReceiptStatus.OUTCOME_UNKNOWN,
            error_code="interrupted_non_idempotent_mutation",
        )
        raise MutationOutcomeUnknown(key)

    async def _invoke_and_record(
        self,
        scope: MutationExecutionScope,
        key: str,
        invoke: Callable[[str], Awaitable[NormalizedToolResult]],
    ) -> NormalizedToolResult:
        try:
            result = await invoke(key)
        except (asyncio.CancelledError, GraphBubbleUp):
            # Preserve the checkpoint/control-flow signal.  The reservation
            # remains durable; a later non-idempotent resume will mark it
            # outcome_unknown rather than risk a duplicate mutation.
            raise
        except Exception:
            self.repository.transition(
                scope,
                key,
                expected_status=ReceiptStatus.RESERVED,
                status=ReceiptStatus.OUTCOME_UNKNOWN,
                error_code="mutation_invocation_interrupted",
            )
            raise MutationOutcomeUnknown(key) from None

        if not isinstance(result, NormalizedToolResult):
            result = NormalizedToolResult(content=result)
        try:
            payload = result.storage_payload(redactions=(key, result.provider_receipt_id))
        except ValueError:
            self.repository.transition(
                scope,
                key,
                expected_status=ReceiptStatus.RESERVED,
                status=ReceiptStatus.OUTCOME_UNKNOWN,
                error_code="receipt_result_too_large",
            )
            raise MutationOutcomeUnknown(key) from None

        terminal_status = ReceiptStatus.FAILED if result.error_code else ReceiptStatus.COMPLETED
        recorded = self.repository.transition(
            scope,
            key,
            expected_status=ReceiptStatus.RESERVED,
            status=terminal_status,
            result=payload,
            artifact_ref=result.artifact_ref,
            provider_receipt_id=_text_or_none(result.provider_receipt_id),
            error_code=_sanitize_error_code(result.error_code),
        )
        if recorded is not None:
            return result.model_safe(redactions=(key, result.provider_receipt_id))

        current = self.repository.get_for_scope(scope, key)
        if current is not None and ReceiptStatus(current.status) in {
            ReceiptStatus.COMPLETED,
            ReceiptStatus.FAILED,
        }:
            return NormalizedToolResult.from_storage(
                current.result,
                artifact_ref=current.artifact_ref,
            ).model_safe(redactions=(key, current.provider_receipt_id))
        raise MutationOutcomeUnknown(key)


def _without_server_fields(value: Any, *, private_values: frozenset[str]) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _without_server_fields(nested, private_values=private_values)
            for key, nested in value.items()
            if str(key).replace("-", "_").lower() not in _SERVER_ONLY_RESULT_KEYS
        }
    if isinstance(value, list):
        return [_without_server_fields(item, private_values=private_values) for item in value]
    if isinstance(value, tuple):
        return [_without_server_fields(item, private_values=private_values) for item in value]
    if isinstance(value, str):
        return _redact_text(value, private_values)
    return value


def _sanitize_error_code(value: Any, *, private_values: frozenset[str] = frozenset()) -> str | None:
    if value in (None, ""):
        return None
    sanitized = re.sub(
        r"[^a-z0-9_.-]+", "_", _redact_text(value, private_values).lower()
    ).strip("_")
    return (sanitized or "unknown_error")[:96]


def _text_or_none(value: Any) -> str | None:
    text = str(value).strip() if value not in (None, "") else ""
    return text or None


def _private_values(values: Iterable[str | None]) -> frozenset[str]:
    return frozenset(value for item in values if (value := _text_or_none(item)))


def _redact_text(value: Any, private_values: frozenset[str]) -> str | None:
    text = _text_or_none(value)
    if text is None:
        return None
    for private_value in private_values:
        text = text.replace(private_value, "[redacted]")
    return text


def _dict_or_none(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None
