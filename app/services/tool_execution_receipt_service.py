"""Receipt-backed execution for mutating tool calls.

The gap this closes: a LangGraph checkpoint is written after a node returns,
so a mutation that reached the provider and then lost the process leaves no
record. The replay calls the provider again — a second charge, a second
message sent, a second row created.

The state machine is deliberately small:

* no row          -> reserve, invoke, complete in the same breath as the effect
* ``completed``   -> return the recorded result; do not invoke
* ``failed``      -> proven never sent: may be sent again. Reported by the tool
  itself: return that report. Anything else (older rows): unknown
* ``reserved``    -> a call in progress here, or one its process lost mid-flight
* ``outcome_unknown`` -> already adjudicated as unknowable; never retried

The right to send is one committed reservation, never the absence of a row.
Every other answer -- no store, no owner, a different operation under the same
key, another undecided write in the turn -- sends nothing.

A ``reserved`` row whose call is not running in this process was lost. If the
provider deduplicates on a key we supply, retrying under the *same* key is safe
and we do it. If it does not, nobody can say whether the effect happened:
retrying risks a duplicate and reporting failure risks denying a real effect.
So the row becomes ``outcome_unknown`` and the caller is told exactly that.
A turn runs in one process at a time, which is what makes "not running here"
mean "lost".

A model can neither supply nor read an execution key. Identity comes from
runtime and config metadata only, because a key the model could choose is a
key it could reuse to replay someone else's effect — or vary to force a
duplicate.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from uuid import UUID

from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel, ConfigDict, Field

from app.core.background_context import current_lease
from app.models.tool_execution_receipt import ReceiptStatus
from app.schemas.generation import BackgroundLease

logger = logging.getLogger(__name__)

__all__ = [
    "REJECTED_BEFORE_EFFECT",
    "MutationBusy",
    "MutationExecutionScope",
    "MutationNotAdmitted",
    "MutationOutcomeUnknown",
    "MutationRejected",
    "NormalizedToolResult",
    "ReceiptRecord",
    "ToolExecutionReceiptService",
    "execution_key",
    "operation_digest",
]

#: The one failure code that licenses sending the same call again.
REJECTED_BEFORE_EFFECT = "rejected_before_effect"
#: The tool ran and answered with a failure. Final: replayed, never re-sent.
REPORTED_FAILURE = "reported_failure"

#: Reserved separator for the key preimage. A field cannot contain it, so no
#: combination of field values can be rearranged into a different call's key.
_KEY_SEPARATOR = "\x1f"


class MutationOutcomeUnknown(RuntimeError):
    """The effect may or may not have happened, and nothing can decide it.

    Raised instead of retrying or reporting failure. The execution key travels
    with it so an operator can find the exact row to reconcile.
    """

    def __init__(self, execution_key: str) -> None:
        super().__init__("mutation_outcome_unknown")
        self.execution_key = execution_key


class MutationRejected(RuntimeError):
    """The call was definitely refused before it could have any effect.

    Carries the text the model sees. Raise it only on proof: it is what lets a
    later attempt send the same call.
    """


class MutationBusy(RuntimeError):
    """Another write of this turn is still running. This call was not sent."""


class MutationNotAdmitted(RuntimeError):
    """The caller has no right to send this call. It was not sent."""


class MutationExecutionScope(BaseModel):
    """The identity of one mutating tool call.

    There is no ``execution_key`` field: the key is derived, never supplied.
    ``lease`` is the background owner's right to act, checked where the write is
    reserved; it is no part of the identity, or a recovered job would not
    recognize the calls its previous owner made.
    ``provider_idempotency`` describes a provider capability and is
    deliberately *not* part of the identity, so discovering that a provider
    deduplicates does not change which row a call maps to.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str = Field(min_length=1, max_length=320)
    dispatch_id: str = Field(min_length=1, max_length=64)
    task_id: str = Field(min_length=1, max_length=160)
    tool_call_id: str = Field(min_length=1, max_length=255)
    tool_id: str = Field(min_length=1, max_length=512)
    user_id: UUID
    conversation_id: UUID
    turn_id: str = Field(min_length=1, max_length=160)
    operation_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_idempotency: bool = False
    lease: BackgroundLease | None = None

    @property
    def claim_token(self) -> UUID | None:
        return self.lease.token if self.lease is not None else None


def execution_key(scope: MutationExecutionScope) -> str:
    """The stable 64-character identity of one mutating call.

    Derived from the checkpoint thread, the dispatch, the task, and the tool
    call — the four things that together name one call in one turn, and that a
    replay reproduces exactly.
    """
    raw = _KEY_SEPARATOR.join(
        (scope.thread_id, scope.dispatch_id, scope.task_id, scope.tool_call_id)
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def operation_digest(
    *,
    tool_id: str,
    arguments: Mapping[str, Any],
    device_id: str | None = None,
    tool_instance_id: str | None = None,
) -> str:
    """What was approved: the arguments and the exact tool they were approved for.

    The execution key names a call; this names what the call does. A key whose
    digest changed is a different operation wearing an approved call's identity.
    """
    operation = {
        "tool": tool_id,
        "arguments": arguments,
        "device": device_id,
        "instance": tool_instance_id,
    }
    canonical = json.dumps(
        operation, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class NormalizedToolResult(BaseModel):
    """What a mutating tool produced, in the shape a replay can return.

    ``provider_receipt_id`` is retained for reconciliation and is stripped from
    anything the model, the stream, or the trace can see: it is a provider-side
    handle, not part of the answer.
    """

    model_config = ConfigDict(extra="forbid")

    content: str = ""
    artifact_ref: str | None = None
    provider_receipt_id: str | None = None
    #: The tool answered, and its answer was a failure.
    is_error: bool = False
    #: What else the call left for the turn, its images by reference. Not for the model.
    produced: dict[str, Any] | None = None

    def model_visible_payload(self) -> dict[str, Any]:
        """The subset a model may read. Never includes a provider receipt."""
        payload: dict[str, Any] = {"content": self.content}
        if self.artifact_ref:
            payload["artifact_ref"] = self.artifact_ref
        return payload

    def stored_payload(self) -> dict[str, Any]:
        """The bounded record a replay reads back."""
        payload = self.model_visible_payload()
        if self.is_error:
            payload["is_error"] = True
        if self.produced is not None:
            payload["produced"] = self.produced
        return payload


class ReceiptRecord(BaseModel):
    """What the repository knows about one execution key right now.

    ``fresh`` is the right to send. ``blocking`` means the row is not the
    caller's own: it is another write of the same turn whose effect is still
    undecided, and the caller's was not admitted because of it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    execution_key: str
    status: ReceiptStatus
    fresh: bool = False
    blocking: bool = False
    result: dict[str, Any] | None = None
    provider_receipt_id: str | None = None
    operation_digest: str | None = None


MutationInvoke = Callable[..., Awaitable[NormalizedToolResult]]


class ToolExecutionReceiptService:
    """Runs one mutating tool call at most once per execution key."""

    def __init__(self, *, repository: Any, admission_wait_seconds: float = 120.0) -> None:
        self.repository = repository
        self._admission_wait_seconds = admission_wait_seconds
        #: Calls this process is making now, by execution key. The event is set
        #: when the call ends, however it ends.
        self._in_flight: dict[str, asyncio.Event] = {}

    @property
    def busy(self) -> bool:
        """Whether this process is sending a write, or about to."""
        return bool(self._in_flight)

    async def execute_mutation(
        self, scope: MutationExecutionScope, invoke: MutationInvoke
    ) -> NormalizedToolResult:
        """Reserve, invoke, and record one mutation.

        Insert this after authorization and approval and before the provider
        call: a receipt for a call the user was never allowed to make would
        make the refusal unretryable.
        """
        key = execution_key(scope)
        deadline = asyncio.get_running_loop().time() + self._admission_wait_seconds
        while (running := self._in_flight.get(key)) is not None:
            await self._wait_for(running, deadline)

        finished = self._in_flight[key] = asyncio.Event()
        try:
            decided = await self._admit(scope, key, deadline)
            if decided is not None:
                return decided
            return await self._invoke_and_record(scope, invoke, key)
        finally:
            del self._in_flight[key]
            finished.set()

    async def _admit(
        self, scope: MutationExecutionScope, key: str, deadline: float
    ) -> NormalizedToolResult | None:
        """``None`` once this caller holds the right to send, else the recorded answer."""
        suspected: str | None = None
        while True:
            record = await self._reserve(scope, key)
            if record.fresh:
                return None
            if not record.blocking:
                if record.status is not ReceiptStatus.RESERVED:
                    return self._replay(record, key)
                if scope.provider_idempotency:
                    return None
                # Held by this caller's own entry in ``_in_flight``, so no call
                # is behind the reservation any more.
                if await self.repository.amark_outcome_unknown(key=key, scope=scope):
                    logger.warning("Write %s on %s was lost mid-call", key[:12], scope.tool_id)
                    raise MutationOutcomeUnknown(key)
                continue  # It was settled between the read and the mark.

            blocker = record.execution_key
            running = self._in_flight.get(blocker)
            if record.status is ReceiptStatus.RESERVED and running is not None:
                await self._wait_for(running, deadline)
            elif record.status is ReceiptStatus.RESERVED and suspected != blocker:
                # It may have ended between the read and this check; only a
                # second look that still finds it reserved proves it was lost.
                suspected = blocker
            else:
                raise MutationOutcomeUnknown(blocker)

    async def _reserve(self, scope: MutationExecutionScope, key: str) -> ReceiptRecord:
        try:
            return await self.repository.areserve(scope=scope, key=key)
        except MutationNotAdmitted:
            raise
        except Exception as exc:
            raise MutationNotAdmitted("receipt_store_unavailable") from exc

    @staticmethod
    async def _wait_for(running: asyncio.Event, deadline: float) -> None:
        try:
            async with asyncio.timeout_at(deadline):
                await running.wait()
        except TimeoutError:
            raise MutationBusy("another_write_is_running") from None

    async def recorded_result(
        self, scope: MutationExecutionScope
    ) -> NormalizedToolResult | None:
        """What this exact call answered when it ran, or ``None`` if that is not known.

        Not a permission to send it: only :meth:`execute_mutation` decides that.
        """
        key = execution_key(scope)
        try:
            record = await self.repository.aread(scope=scope, key=key)
        except Exception as exc:  # noqa: BLE001 - "not known", and nothing is sent on it
            logger.warning("Could not read a receipt: %s", type(exc).__name__)
            return None
        if record is None or record.operation_digest != scope.operation_digest:
            return None
        return self._replay(record, key) if _has_answer(record) else None

    async def task_has_unresolved_mutation(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        thread_id: str,
        dispatch_id: str,
        task_id: str,
    ) -> bool:
        """Whether a task that stopped before reporting left an undecided effect.

        Fails closed: when the store cannot answer, the effect is treated as
        undecided, because the cost of a wrong "decided" is a repeated
        side effect and the cost of a wrong "undecided" is a stopped turn.
        A background turn raises instead: it can ask again after a takeover.
        """
        try:
            return bool(
                await self.repository.ahas_unresolved_task(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    thread_id=thread_id,
                    dispatch_id=dispatch_id,
                    task_id=task_id,
                )
            )
        except Exception as exc:  # noqa: BLE001 - fail closed, see docstring
            if current_lease() is not None:
                raise
            logger.warning(
                "Could not read receipts for task %s; treating its effects as undecided: %s",
                task_id,
                type(exc).__name__,
            )
            return True

    async def turn_has_unresolved_mutation(
        self, *, user_id: UUID, conversation_id: UUID, thread_id: str, turn_id: str
    ) -> bool:
        """Whether any write of this turn was sent with nobody left to report it.

        A write this process is still making is not one: a turn runs in one
        process at a time, so a reservation without a call here is a lost one.
        Fails as :meth:`task_has_unresolved_mutation` does.
        """
        suspects: set[str] = set()
        # Twice: a write may finish between the read and the look at what is
        # running, and only one still open on a second read was really lost.
        for _ in range(2):
            running = set(self._in_flight)
            try:
                rows = await self.repository.aunresolved_in_turn(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    thread_id=thread_id,
                    turn_id=turn_id,
                )
            except Exception as exc:  # noqa: BLE001 - fail closed, see docstring
                if current_lease() is not None:
                    raise
                logger.warning(
                    "Could not read the receipts of a turn; treating its effects as undecided: %s",
                    type(exc).__name__,
                )
                return True
            if any(status == ReceiptStatus.OUTCOME_UNKNOWN for _, status in rows):
                return True
            lost = {key for key, _ in rows} - running - set(self._in_flight)
            if not lost:
                return False
            if lost & suspects:
                return True
            suspects = lost
        return False

    @staticmethod
    def _replay(record: ReceiptRecord, key: str) -> NormalizedToolResult:
        """Answer from the recorded outcome, or say there is none to answer from."""
        stored = record.result
        if not _has_answer(record):
            # ``outcome_unknown``, or an older ``failed`` row: every exception
            # was recorded that way, including a response that never arrived.
            raise MutationOutcomeUnknown(key)
        stored = stored or {}
        return NormalizedToolResult(
            content=str(stored.get("content") or ""),
            artifact_ref=stored.get("artifact_ref"),
            provider_receipt_id=record.provider_receipt_id,
            is_error=bool(stored.get("is_error")),
            produced=stored.get("produced"),
        )

    async def _invoke_and_record(
        self, scope: MutationExecutionScope, invoke: MutationInvoke, key: str
    ) -> NormalizedToolResult:
        # Every transition names the caller's scope: the repository closes only
        # a receipt this owner holds, never one that merely shares the key.
        try:
            result = await self._call(invoke, key=key, scope=scope)
        except GraphBubbleUp:
            # Control flow, not an outcome. The receipt stays reserved so the
            # resumed turn recognizes the call it already started.
            raise
        except MutationRejected:
            try:
                await self.repository.afail(key=key, scope=scope, error_code=REJECTED_BEFORE_EFFECT)
            except Exception as exc:  # noqa: BLE001 - still reserved, which blocks a resend
                logger.warning("Could not record a refusal: %s", type(exc).__name__)
            raise
        except Exception as exc:
            await self._mark_unknown(scope, key)
            raise MutationOutcomeUnknown(key) from exc

        await self._record(scope, key, result)
        return result

    async def _mark_unknown(self, scope: MutationExecutionScope, key: str) -> None:
        try:
            await self.repository.amark_outcome_unknown(key=key, scope=scope)
        except Exception as exc:  # noqa: BLE001 - still reserved, which blocks the same calls
            logger.warning("Could not mark write %s unknown: %s", key[:12], type(exc).__name__)

    async def _record(
        self, scope: MutationExecutionScope, key: str, result: NormalizedToolResult
    ) -> None:
        """Record what the tool answered, or raise: an unrecorded effect is unknown."""
        stored = result.stored_payload()
        try:
            if result.is_error:
                recorded = await self.repository.afail(
                    key=key, scope=scope, error_code=REPORTED_FAILURE, result=stored
                )
            else:
                recorded = await self.repository.acomplete(
                    key=key,
                    scope=scope,
                    result=stored,
                    provider_receipt_id=result.provider_receipt_id,
                )
            if recorded:
                return
            failure: Exception | None = None
        except Exception as exc:  # noqa: BLE001 - decided by the read below
            failure = exc
        # The write may have committed with its acknowledgement lost.
        try:
            row = await self.repository.aread(scope=scope, key=key)
        except Exception as exc:  # noqa: BLE001 - reported as unknown
            row, failure = None, exc
        expected = ReceiptStatus.FAILED if result.is_error else ReceiptStatus.COMPLETED
        if row is None or row.status is not expected or row.result != stored:
            raise MutationOutcomeUnknown(key) from failure

    @staticmethod
    async def _call(
        invoke: MutationInvoke, *, key: str, scope: MutationExecutionScope
    ) -> NormalizedToolResult:
        """Invoke the provider, passing the key only where it deduplicates.

        A provider that ignores the key would silently accept a duplicate, so
        the key is offered only to an adapter that declares it honors one.
        """
        offer_key = scope.provider_idempotency and _accepts_idempotency_key(invoke)
        return await invoke(**({"idempotency_key": key} if offer_key else {}))


def _has_answer(record: ReceiptRecord) -> bool:
    return record.status is ReceiptStatus.COMPLETED or (
        record.status is ReceiptStatus.FAILED and record.result is not None
    )


def _accepts_idempotency_key(invoke: MutationInvoke) -> bool:
    try:
        signature = inspect.signature(invoke)
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        return False
    parameters = signature.parameters
    if "idempotency_key" in parameters:
        return True
    return any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
