"""Focused middleware for routing-v2 specialist subgraphs.

The framework owns the ReAct loop; these pieces supply only the behavior the
framework cannot know about: which model this user gets, which scope its tools
execute in, when a human must approve, and how usage and artifacts are
accounted for.

Each class does one thing and is tested on its own. The order they compose in
is itself a contract — see :func:`build_specialist_middleware`.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import reduce
from types import SimpleNamespace
from typing import Annotated, Any, Literal, NotRequired
from uuid import UUID, uuid4

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.constants import CONFIG_KEY_CHECKPOINTER
from langgraph.errors import GraphBubbleUp, GraphInterrupt
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from app.ai.client_runtime_tools import get_active_client_runtime_session
from app.ai.client_tool_catalog import get_client_tool_catalog
from app.ai.deferred_tool_inventory import strip_deferred_tool_inventory
from app.ai.deferred_tool_state import get_deferred_tool_state
from app.ai.hitl_config import (
    build_tool_interrupt_payload,
    calls_requiring_approval,
    resolve_call_identity,
)
from app.ai.model_context import build_context_window_usage, resolve_model_context_window
from app.ai.provider_resilience import (
    AnswerStreamGuard,
    call_with_retry,
    is_retryable,
    provider_stream_interrupted,
    surface_provider_failure,
)
from app.ai.request_budget import ContextBudgetExceededError
from app.ai.tool_context import tool_execution_context
from app.ai.tool_effects import may_write
from app.ai.tool_error_policy import FailureEffect
from app.ai.tool_execution import (
    SERVER_ONLY_WEB_TOOL_NAMES,
    TOOL_LOADING_TOOLS,
    build_rejected_tool_artifacts,
    ensure_agent_tool_map,
    execute_tool_calls,
    is_server_descriptor_tool,
    refused_arguments,
)
from app.ai.utils import apply_hitl_decisions, make_json_safe, normalize_tool_call
from app.ai.web_research.model_context import inject_latest_web_evidence
from app.ai.workflow.background_tools import (
    BackgroundToolGate,
    LoadedToolsMiddleware,
    approved_for_another_connection,
    with_approvals,
)
from app.ai.workflow.recorded_generation import RecordedGenerationMiddleware
from app.core.background_context import current_lease
from app.core.config import settings
from app.core.exceptions.http import CustomHTTPException
from app.core.runtime_modeling import ResolvedRuntimeModelConfig
from app.services.event_streaming.events import (
    ANSWER_ATTEMPT_KEY,
    ANSWER_VISIBILITY_KEY,
    AnswerVisibility,
)
from app.services.tool_execution_receipt_service import (
    MutationBusy,
    MutationExecutionScope,
    MutationNotAdmitted,
    MutationOutcomeUnknown,
    MutationRejected,
    NormalizedToolResult,
    execution_key,
    operation_digest,
)
from app.usage.normalizers import normalize_provider_usage

logger = logging.getLogger(__name__)

__all__ = [
    "AnswerVisibilityMiddleware",
    "EvidenceStatus",
    "RequestBudgetMiddleware",
    "RuntimeModelMiddleware",
    "SpecialistToolScope",
    "ToolApprovalMiddleware",
    "ToolExecutionMiddleware",
    "UsageRecordingMiddleware",
    "WebEvidenceMiddleware",
    "WorkerToolScopeMiddleware",
    "answer_attempt_scope",
    "build_specialist_middleware",
    "tool_identities",
]

PreflightCallable = Callable[[Any, ResolvedRuntimeModelConfig], Awaitable[Any]]
ToolFactory = Callable[[], Awaitable[list[Any]]]

#: Dispatch identity for a call made by the public specialist rather than by a
#: Planning worker. Its task is the active specialist, so a top-level call and
#: a delegated one can never collide on the same execution key.
TOP_LEVEL_DISPATCH_ID = "top-level"

#: What the model is told when a mutation's outcome cannot be determined. It is
#: deliberately not "failed": the effect may have happened.
MUTATION_OUTCOME_UNKNOWN_TEXT = (
    "The outcome of this operation could not be confirmed. It may or may not have "
    "taken effect. Do not retry it; report the uncertainty instead."
)

#: The call was never sent: nothing recorded a right to send it.
MUTATION_NOT_ADMITTED_TEXT = (
    "This operation was not run, because it could not be recorded safely first. "
    "Nothing was changed. Tell the user instead of trying again."
)
#: The call was never sent: an earlier write of this turn has no known result.
MUTATION_BLOCKED_TEXT = (
    "This was not run, because the result of an earlier change could not be confirmed. "
    "No more tools can be used now. Tell the user what to check first."
)
#: The call was never sent: an earlier write of this turn has not finished.
MUTATION_BUSY_TEXT = (
    "This operation was not run, because an earlier change is still in progress. "
    "Nothing was changed by this call."
)


def _stream_writer() -> Callable[[dict[str, Any]], None] | None:
    """The live custom-event writer, when there is a run to write into."""
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    # Outside a run there is no config (RuntimeError), or only a callbacks-only
    # child config with no ``configurable`` section (KeyError).
    except (RuntimeError, ImportError, KeyError):
        return None


def _publish_provider_retry(attempt: int, max_attempts: int, delay_seconds: float) -> None:
    """Tell the client a retry is scheduled, so a wait does not look like a hang.

    Only the counts and the delay are published; the provider's error stays in
    the logs.
    """
    try:
        writer = _stream_writer()
        if writer is None:
            return
        writer(
            {
                "type": "provider_retry",
                "attempt": attempt,
                "max_attempts": max_attempts,
                "delay_seconds": round(delay_seconds, 3),
            }
        )
    except Exception as exc:  # noqa: BLE001 - a status notice never fails a turn
        logger.debug("Dropped provider retry notice: %s", exc)


def _is_control_flow(exc: BaseException) -> bool:
    """Exceptions that steer the run or are already typed, not provider failures.

    They are never retried and never relabelled as a broken provider stream.
    Only an interrupt also skips recovery; a budget stop still reaches the
    fallback, whose own preflight counts against the fallback's context window.
    """
    return isinstance(exc, (GraphBubbleUp, ContextBudgetExceededError, CustomHTTPException))


@dataclass
class _WriteCall:
    """One write's progress in this invocation, for the siblings queued behind it."""

    started: asyncio.Event = field(default_factory=asyncio.Event)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    #: What it is waiting for a person to do, when it stopped before being sent.
    paused_on: Any = None


class SpecialistToolScope:
    """The authenticated scope one specialist invocation executes tools in.

    Shared by the execution and approval middleware so both resolve the same
    tool map: approval decides on a tool's provenance, and provenance comes
    from the very object that will run.
    """

    def __init__(
        self,
        *,
        agent: Any,
        agent_key: str,
        conversation_id: str | None,
        user_id: str | None,
        device_id: str | None,
        rich_response_capable: bool = True,
        internal_tools: list[Any] | None = None,
        receipt_service: Any = None,
        thread_id: str | None = None,
        turn_id: str | None = None,
        dispatch_id: str = TOP_LEVEL_DISPATCH_ID,
        task_id: str | None = None,
        web_research_session: Any = None,
        image_store: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.agent = agent
        self.agent_key = agent_key
        self.conversation_id = conversation_id
        self.user_id = user_id
        self.device_id = device_id
        self.rich_response_capable = rich_response_capable
        self.internal_tools = internal_tools
        # Mutation-receipt identity. All of it comes from runtime and config
        # metadata: a model can neither supply nor read an execution key,
        # because a key it could choose is a key it could reuse to replay
        # someone else's effect -- or vary to force a duplicate.
        self.receipt_service = receipt_service
        self.thread_id = thread_id
        self.turn_id = turn_id
        self.dispatch_id = dispatch_id or TOP_LEVEL_DISPATCH_ID
        self.task_id = task_id or agent_key
        self.web_research_session = web_research_session
        self._image_store = image_store
        self._restored_tools = False
        self._followed_session: str | None = None
        self._tool_map: dict[str, Any] | None = None
        self._bound: dict[str, Any] = {}
        self._loading_calls: dict[str, asyncio.Event] = {}
        self._write_calls: dict[str, _WriteCall] = {}

    def loading_call_done(self, call_id: str) -> asyncio.Event:
        """The event a loading tool call sets when it finishes in this invocation."""
        return self._loading_calls.setdefault(call_id, asyncio.Event())

    def write_call(self, call_id: str) -> _WriteCall:
        return self._write_calls.setdefault(call_id, _WriteCall())

    def worker_event(self, phase: str, tool_call: dict[str, Any], **extra: Any) -> None:
        """Announce one worker tool call on the graph's custom channel.

        Only a delegated call is announced. A top-level specialist's tools
        already surface through the ordinary tool-execution events, and
        emitting both would show the same call twice.

        The payload names the call, never its arguments or result: a worker's
        tool arguments can carry document content and credentials.
        """
        if self.dispatch_id == TOP_LEVEL_DISPATCH_ID:
            return
        writer = _stream_writer()
        if writer is None:
            return
        event = {
            "type": "planning_worker_tool",
            "phase": phase,
            "dispatch_id": self.dispatch_id,
            "task_id": self.task_id,
            "agent_id": self.agent_key,
            "tool_call_id": str(tool_call.get("id") or ""),
            "tool_name": str(tool_call.get("name") or ""),
            **extra,
        }
        try:
            writer(event)
        except Exception as exc:  # noqa: BLE001 - telemetry never fails a turn
            logger.debug("Dropped worker tool event: %s", exc)

    @staticmethod
    def records(identity: Any, tool: Any = None) -> bool:
        """Whether this call needs a receipt before it may be sent."""
        if current_lease() is not None:
            return may_write(identity, tool)
        return bool(getattr(identity, "mutation", False))

    def mutation_scope(
        self, tool_call: dict[str, Any], identity: Any, tool: Any = None
    ) -> MutationExecutionScope | None:
        """The receipt identity for one call, or ``None`` for a read.

        What counts as a write depends on the turn: see :mod:`app.ai.tool_effects`.

        A write that cannot be identified raises ``MutationNotAdmitted``. It
        used to run without a receipt, which is exactly the call nobody can
        reconcile after a crash.
        """
        if not self.records(identity, tool):
            return None
        if self.receipt_service is None:
            raise MutationNotAdmitted("receipt_service_unavailable")
        tool_id = str(identity.qualified_tool_id or identity.name)
        try:
            return MutationExecutionScope(
                thread_id=self.thread_id or "",
                dispatch_id=self.dispatch_id,
                task_id=self.task_id,
                tool_call_id=str(tool_call.get("id") or ""),
                tool_id=tool_id,
                user_id=UUID(str(self.user_id)),
                conversation_id=UUID(str(self.conversation_id)),
                turn_id=self.turn_id or "",
                operation_digest=self._digest(tool_call, tool_id, tool),
                # No adapter has been shown to deliver the key to its provider,
                # and a tool's own metadata is a claim, not that proof.
                provider_idempotency=False,
                lease=current_lease(),
            )
        except (ValueError, ValidationError) as exc:
            logger.warning("Write %s was not run: incomplete identity (%s)", identity.name, exc)
            raise MutationNotAdmitted("incomplete_identity") from exc

    def _digest(self, tool_call: dict[str, Any], tool_id: str, tool: Any) -> str:
        """What this call does.

        A background call must be recognized by a process that has not loaded its
        tool, and after its device came back under a new connection. So there it is
        named the way the model named it, and which connection an approval was for is
        checked on its own.
        """
        metadata = getattr(tool, "metadata", None)
        metadata = metadata if isinstance(metadata, dict) else {}
        arguments = tool_call.get("args") or {}
        if current_lease() is not None:
            return operation_digest(
                tool_id=str(tool_call.get("name") or ""),
                arguments=arguments,
                device_id=self.device_id,
            )
        return operation_digest(
            tool_id=tool_id,
            arguments=arguments,
            device_id=metadata.get("device_id"),
            tool_instance_id=metadata.get("tool_instance_id"),
        )

    async def turn_is_unresolved(self) -> bool:
        """Whether an earlier write of this turn was sent and never accounted for.

        Without a receipt store or a complete identity no write was admitted, so
        there is nothing to have been left open.
        """
        if self.receipt_service is None or not self.thread_id or not self.turn_id:
            return False
        try:
            user_id, conversation_id = UUID(str(self.user_id)), UUID(str(self.conversation_id))
        except ValueError:
            return False
        return await self.receipt_service.turn_has_unresolved_mutation(
            user_id=user_id,
            conversation_id=conversation_id,
            thread_id=self.thread_id,
            turn_id=self.turn_id,
        )

    def offer(self, tools: Sequence[Any]) -> None:
        """Record the tool objects this invocation actually bound to the model.

        Execution and approval must judge the same objects the model was
        offered. A tool the agent map does not know about — an internal
        ``hand_off``, a skill tool — is still callable, so it belongs in the
        execution map too.
        """
        self._bound = {tool.name: tool for tool in tools if getattr(tool, "name", None)}
        if self._tool_map is not None:
            self._tool_map.update(self._bound)

    def rebind(self, tools: Sequence[Any]) -> None:
        """Forget every tool object seen so far and start from ``tools``."""
        self._tool_map = None
        self.offer(tools)

    def device_session(self) -> Any:
        """The connection of this turn's own device, or ``None`` while it is away."""
        return get_active_client_runtime_session(user_id=self.user_id, device_id=self.device_id)

    def _loaded_tools_scope(self) -> dict[str, Any]:
        session = self.device_session()
        return {
            "conversation_id": self.conversation_id,
            "agent_key": self.agent_key,
            "device_id": self.device_id,
            "session_id": session.session_id if session is not None else None,
            "user_id": self.user_id,
        }

    def loaded_tools(self, state: Any = None) -> dict[str, Any]:
        """The tools found by search so far, in a form a checkpoint can hold.

        Those of a device that is away are taken from ``state``: with no
        connection there is nowhere else to read them from.
        """
        scope = self._loaded_tools_scope()
        snapshot = make_json_safe(get_deferred_tool_state().snapshot(**scope))
        if scope["session_id"] is None:
            snapshot["client_tools"] = _saved_loaded_tools(state).get("client_tools") or []
        return snapshot

    def restore_loaded_tools(self, state: Any) -> None:
        """Load what an earlier process had loaded, for the device's present connection."""
        snapshot = _saved_loaded_tools(state)
        if not snapshot:
            return
        if not self._restored_tools:
            self._restored_tools = True
            get_deferred_tool_state().restore(snapshot=snapshot, **self._loaded_tools_scope())
        self._follow_device(snapshot)

    def _follow_device(self, snapshot: Mapping[str, Any]) -> None:
        """Find the device's tools again after it reconnected, once per connection.

        A reconnect renames every capability of the device, so what was loaded
        under the old connection no longer names anything. This repeats the search
        that found it, by server and name on the same device. It approves nothing:
        an approval names the connection it was given for.
        """
        session = self.device_session()
        if session is None or not session.tool_catalog_version:
            return
        if session.session_id == self._followed_session:
            return
        self._followed_session = session.session_id
        catalog = get_client_tool_catalog(self.device_id, self.user_id)
        found = [
            catalog.get_tool(str(entry.get("tool_name")), str(entry.get("server_name")))
            for entry in snapshot.get("client_tools") or []
            if entry.get("device_id") == str(self.device_id)
            and entry.get("session_id") != session.session_id
        ]
        references = [tool for tool in found if tool is not None]
        if references:
            get_deferred_tool_state().autoload_client_tools(
                references=references, **self._loaded_tools_scope()
            )
            self._tool_map = None

    async def store_images(self, images: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """``images`` by reference where they could be stored, so a record can hold them."""
        stored = []
        for image in images:
            data = image.get("data")
            if not data or self._image_store is None:
                stored.append(image)
                continue
            try:
                reference = await asyncio.to_thread(
                    self._image_store,
                    conversation_id=UUID(str(self.conversation_id)),
                    user_id=UUID(str(self.user_id)),
                    mime=image.get("mime") or "image/png",
                    data_b64=data,
                    name=image.get("name") or "image",
                )
            except Exception as exc:  # noqa: BLE001 - the inline bytes still work
                logger.warning("Could not store a tool image: %s", type(exc).__name__)
                stored.append(image)
                continue
            rest = {key: value for key, value in image.items() if key != "data"}
            stored.append({**rest, "stored_ref": reference})
        return stored

    async def tool_map(self) -> dict[str, Any]:
        """The execution map for this invocation, resolved once.

        The same mutable dict is reused for every call in the turn, so a tool
        that ``tool_search`` loads part way through is executable by the calls
        that follow it.
        """
        if self._tool_map is None:
            self._tool_map = await ensure_agent_tool_map(
                self.agent,
                conversation_id=self.conversation_id,
                user_id=self.user_id,
                device_id=self.device_id,
                internal_tools=self.internal_tools,
            )
            self._tool_map.update(self._bound)
        return self._tool_map

    def execution_context(self):
        return tool_execution_context(
            self.conversation_id,
            self.user_id,
            self.agent_key,
            self.device_id,
            rich_response_capable=self.rich_response_capable,
            logical_turn_id=self.turn_id,
            web_research_session=self.web_research_session,
        )


def _saved_loaded_tools(state: Any) -> Mapping[str, Any]:
    saved = state.get("loaded_tools") if isinstance(state, Mapping) else None
    return saved if isinstance(saved, Mapping) else {}


class RuntimeModelMiddleware(AgentMiddleware):
    """Resolve the model for this invocation and own provider recovery.

    Resolution happens per invocation because provider, model, and credential
    are user-scoped. A failed request can use one configured fallback provider.
    Each provider runs its own request preflight, which shortens the request to
    that provider's window. One that overflows even so is not retried there.
    """

    def __init__(
        self,
        *,
        runtime_model_resolver: Any,
        model_factory: Any,
        agent_key: str,
        user_id: str | None,
        model_request: dict[str, Any] | None,
        may_resend: Callable[[BaseException], bool] = lambda _exc: True,
    ) -> None:
        super().__init__()
        #: Asked about every failed attempt, before any other attempt is made.
        self._may_resend = may_resend
        self._resolver = runtime_model_resolver
        self._model_factory = model_factory
        self._agent_key = agent_key
        self._user_id = user_id
        self._model_request = model_request
        self._max_retries = settings.llm_max_retries
        self._runtime_config: ResolvedRuntimeModelConfig | None = None

    @property
    def runtime_config(self) -> ResolvedRuntimeModelConfig | None:
        """The config the most recent attempt actually used."""
        return self._runtime_config

    def resolve(self) -> ResolvedRuntimeModelConfig:
        config = self._resolver.resolve_runtime_config(
            self._user_id, self._agent_key, self._model_request
        )
        self._runtime_config = config
        return config

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        """Call the model, retrying and recovering only before answer text exists.

        One guard covers every attempt in this call -- same-provider retries
        and the fallback -- because each of them would replay the answer from
        the start. Every attempt goes through
        ``handler``, so the inner stack (preflight, usage recording, execution
        accounting) runs once per provider attempt.
        """
        config = self.resolve()
        model = self._model_factory.create_model_from_runtime(config)
        attempt = request.override(model=model)
        guard = AnswerStreamGuard()
        with guard.installed():
            try:
                return await self._call_with_retries(handler, attempt, guard)
            except Exception as exc:
                failure = exc
            # Recovery runs outside the ``except`` block: a failure raised in
            # there would chain the first failure as its ``__context__``, and
            # that failure's status or overflow text would then decide whether
            # the recovery attempt's own failure is retried.
            return await self._recover(request, handler, config, guard, failure)

    async def _call_with_retries(self, handler: Any, request: Any, guard: AnswerStreamGuard):
        def _retry_on(exc: BaseException) -> bool:
            return (
                self._may_resend(exc)
                and not guard.committed
                and not _is_control_flow(exc)
                and is_retryable(exc)
            )

        try:
            response = await call_with_retry(
                lambda: handler(request),
                max_retries=self._max_retries,
                retry_on=_retry_on,
                on_retry=_publish_provider_retry,
            )
        except Exception as exc:
            if guard.committed and not _is_control_flow(exc):
                raise provider_stream_interrupted() from exc
            raise
        config = self.runtime_config
        message = _attempt_message(response)
        if config is not None and message is not None:
            context = getattr(config, "context_window", None) or resolve_model_context_window(
                config.provider, config.model
            ).to_dict()
            usage = normalize_provider_usage(provider=config.provider, payload=message)
            message.response_metadata["context_window"] = {
                **context,
                **build_context_window_usage(context, usage),
            }
        return response

    async def _recover(
        self,
        request: Any,
        handler: Any,
        config: ResolvedRuntimeModelConfig,
        guard: AnswerStreamGuard,
        exc: Exception,
    ) -> Any:
        if guard.committed or isinstance(exc, GraphBubbleUp) or not self._may_resend(exc):
            raise exc

        fallback = getattr(config, "fallback_config", None)
        if fallback is None or not (getattr(fallback, "api_key", "") or "").strip():
            surfaced = surface_provider_failure(exc)
            if surfaced is exc:
                raise exc
            raise surfaced from exc

        logger.warning(
            "Specialist %s falling back from %s to %s after %s: %s",
            self._agent_key,
            config.provider,
            fallback.provider,
            type(exc).__name__,
            exc,
            exc_info=logger.isEnabledFor(logging.DEBUG),
        )
        fallback_config = ResolvedRuntimeModelConfig(
            agent_key=config.agent_key,
            provider=fallback.provider,
            model=fallback.model,
            temperature=fallback.temperature,
            api_key=fallback.api_key,
            key_source=fallback.key_source,
            source="fallback",
            warnings=list(config.warnings),
            capabilities=dict(fallback.capabilities),
            provider_fallback={
                "from": config.provider,
                "to": fallback.provider,
                "reason": "provider_error",
            },
            reasoning_effort=fallback.reasoning_effort,
            context_window=(dict(fallback.context_window) if fallback.context_window else None),
        )
        self._runtime_config = fallback_config
        fallback_model = self._model_factory.create_model_from_runtime(fallback_config)
        try:
            return await self._call_with_retries(
                handler, request.override(model=fallback_model), guard
            )
        except Exception as fallback_exc:
            surfaced = surface_provider_failure(fallback_exc)
            if surfaced is fallback_exc:
                raise
            raise surfaced from fallback_exc


class UsageRecordingMiddleware(AgentMiddleware):
    """Record exactly one usage event per provider attempt.

    A failed attempt still consumed the provider's time and the user's quota,
    so it is recorded too. This sits *inside* provider recovery so a fallback
    attempt gets its own record under its own provider/model.

    ``usage_transform`` is the agent's own enrichment (the image agent counts
    the images its reply delivers). It runs on the provider's message after
    token normalization and before the event is persisted, as it does on the
    agent's direct path.
    """

    def __init__(
        self,
        *,
        usage_recorder: Any,
        agent_id: str,
        runtime_config_provider: Callable[[], ResolvedRuntimeModelConfig | None],
        usage_transform: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        super().__init__()
        self._usage_recorder = usage_recorder
        self._agent_id = agent_id
        self._runtime_config_provider = runtime_config_provider
        self._usage_transform = usage_transform

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        if self._usage_recorder is None:
            return await handler(request)

        from app.usage import begin_usage_operation, bind_usage_context, current_usage_context
        config = self._runtime_config_provider()
        provider = getattr(config, "provider", "unknown")
        model = getattr(config, "model", "unknown")

        async def _call() -> Any:
            return await handler(request)

        def _provider_usage(response: Any, usage: Any) -> Any:
            # The handler answers with the framework's ``ModelResponse``, which
            # wraps the provider's message; its usage is on that message.
            message = _attempt_message(response)
            if message is None:
                return usage
            if getattr(usage, "source", None) == "unavailable":
                usage = normalize_provider_usage(provider=provider, payload=message)
            if self._usage_transform is not None:
                usage = self._usage_transform(message, usage)
            return usage

        context = current_usage_context().child(agent_id=self._agent_id)
        with bind_usage_context(context), begin_usage_operation() as operation:
            return await self._usage_recorder.record_one_async_attempt(
                call=_call,
                provider=provider,
                model=model,
                operation=operation,
                usage_transform=_provider_usage,
            )


def _attempt_message(response: Any) -> AIMessage | None:
    """The provider's message inside a model-call result, whichever shape it has.

    ``wrap_model_call`` handlers return an ``AIMessage``, a ``ModelResponse``
    (``result``), or an ``ExtendedModelResponse`` (``model_response``).
    """
    if isinstance(response, AIMessage):
        return response
    response = getattr(response, "model_response", response)
    for message in reversed(getattr(response, "result", None) or ()):
        if isinstance(message, AIMessage):
            return message
    return None


class RequestBudgetMiddleware(AgentMiddleware):
    """Run the token-budget preflight before every model attempt.

    It runs per attempt rather than once per invocation because a fallback
    changes provider, and a budget counted against the provider that failed
    would be the wrong number.
    """

    def __init__(
        self,
        *,
        preflight: PreflightCallable,
        runtime_config_provider: Callable[[], ResolvedRuntimeModelConfig | None],
    ) -> None:
        super().__init__()
        self._preflight = preflight
        self._runtime_config_provider = runtime_config_provider

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        with answer_attempt_scope("private"):
            replacement = await self._preflight(request, self._runtime_config_provider())
        if replacement:
            request = request.override(messages=replacement)
        return await handler(request)


def _publish_web_progress(*, completed: bool) -> None:
    """Tell the client about a page the server opens without a model's tool call."""
    writer = _stream_writer()
    if writer is not None:
        writer({"type": "web_progress", "completed": completed})


def _latest_evidence(
    current: dict[str, Any] | None, new: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Of two snapshots of one session, the later. Parallel calls each write one."""
    if not current or not new:
        return new or current
    return new if new["revision"] >= current["revision"] else current


async def _evidence_of_finished_calls(runtime: Any) -> list[dict[str, Any]]:
    """What calls that ran beside this one had saved when their worker was lost.

    LangGraph keeps the writes of a finished call and does not run it again, but puts
    them into the state only once every call of the step is done. A call that is
    repeated has to look them up, or it would give their source IDs to other pages.
    """
    execution = getattr(runtime, "execution_info", None)
    configurable = (getattr(runtime, "config", None) or {}).get("configurable") or {}
    saver = configurable.get(CONFIG_KEY_CHECKPOINTER)
    if execution is None or not isinstance(saver, BaseCheckpointSaver):
        return []
    step = await saver.aget_tuple(
        {
            "configurable": {
                "thread_id": execution.thread_id,
                # The task's own namespace is one level below that of its graph.
                "checkpoint_ns": execution.checkpoint_ns.rpartition("|")[0],
                "checkpoint_id": execution.checkpoint_id,
            }
        }
    )
    writes = (step.pending_writes if step is not None else None) or ()
    return [value for _task, channel, value in writes if channel == "web_evidence"]


class _WebEvidenceState(AgentState):
    web_evidence: NotRequired[Annotated[dict[str, Any] | None, _latest_evidence]]


@dataclass(frozen=True)
class RequestedPage:
    """The page the user's message consists of, and how long reading it may take."""

    url: str
    timeout: float


class WebEvidenceMiddleware(AgentMiddleware):
    """Keep this turn's web evidence, and show it to each model attempt.

    The session lives in one process. Its evidence goes to the checkpoint with the
    tool result it belongs to, so a run resumed elsewhere still knows what ``S1`` is.
    """

    state_schema = _WebEvidenceState

    def __init__(self, *, session: Any, requested_page: RequestedPage | None = None) -> None:
        super().__init__()
        self._session = session
        self._requested_page = requested_page
        self._restored = False
        self._restoring = asyncio.Lock()

    def _restore(self, state: Any, finished: Sequence[dict[str, Any]] = ()) -> None:
        """Take over what an earlier process gathered, before anything adds to it."""
        saved = reduce(_latest_evidence, finished, (state or {}).get("web_evidence"))
        if saved and not self._restored:
            self._session.restore(saved)
        self._restored = True

    async def abefore_model(self, state: Any, runtime: Any = None) -> dict[str, Any] | None:
        self._restore(state)
        page = self._requested_page
        if page is None or self._session.requested_page is not None:
            return None
        _publish_web_progress(completed=False)
        await self._session.open_requested_page(page.url, timeout=page.timeout)
        _publish_web_progress(completed=True)
        return {"web_evidence": self._session.snapshot()}

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        async with self._restoring:
            if not self._restored:
                # No model call came first, so this process picked the run up in the
                # middle of its tool calls.
                finished = await _evidence_of_finished_calls(getattr(request, "runtime", None))
                self._restore(getattr(request, "state", None), finished)
        answer = await handler(request)
        if request.tool_call["name"] not in SERVER_ONLY_WEB_TOOL_NAMES or not isinstance(
            answer, ToolMessage
        ):
            return answer
        return Command(update={"messages": [answer], "web_evidence": self._session.snapshot()})

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        self._restore(getattr(request, "state", None))
        messages = inject_latest_web_evidence(list(request.messages), self._session)
        return await handler(request.override(messages=messages))


#: Where a specialist stands on evidence it must ground its answer in.
#: ``admitted``: this turn holds web evidence, so the answer is grounded and
#: may only be previewed. ``unresolved``: the turn requires research it has not
#: got. ``not_required``: neither.
EvidenceStatus = Literal["admitted", "unresolved", "not_required"]


@contextmanager
def answer_attempt_scope(visibility: AnswerVisibility) -> Iterator[str]:
    """Run one model attempt with its visibility and a fresh identity in metadata.

    ``create_agent`` invokes the bound model with no config of its own, so the
    run inherits the ambient runnable config -- the same channel LangGraph uses
    to put ``langgraph_node`` on a run. Metadata added there reaches the stream
    metadata of exactly the runs started inside this scope. Neither alternative
    works: ``with_config`` on the model is dropped by ``bind_tools``, and
    stamping the model object would label every other attempt that shares the
    instance with this one's identity.
    """
    current = var_child_runnable_config.get() or {}
    attempt_id = uuid4().hex
    metadata = {
        **(current.get("metadata") or {}),
        ANSWER_VISIBILITY_KEY: visibility,
        ANSWER_ATTEMPT_KEY: attempt_id,
    }
    token = var_child_runnable_config.set({**current, "metadata": metadata})
    try:
        yield attempt_id
    finally:
        var_child_runnable_config.reset(token)


class AnswerVisibilityMiddleware(AgentMiddleware):
    """Decide, per provider attempt, who may see the attempt's text.

    The model cannot decide this: text written in a round that can still call
    a tool is a guess about an answer that does not exist yet, however much it
    reads like one. So the verdict is the runtime's, from the tool list the
    provider is actually offered and the turn's evidence requirement:

    * a Planning worker -> ``private``;
    * evidence admitted, tools bound or not -> ``draft`` (a grounded preview
      at most, as the existing preview rules always allowed after a search);
    * any bound tool otherwise -> ``private``;
    * no tools, required evidence still missing -> ``private``;
    * no tools, nothing to ground -> ``answer``.

    It must be the innermost model-call wrapper so it sees the final tool list
    and stamps every attempt -- a context-overflow retry and a provider
    fallback re-enter the chain below provider recovery and get their own
    identity. Recomputed from the request on every build, so a resumed or
    continued turn derives it from the checkpointed policy, never from memory.
    """

    def __init__(
        self,
        *,
        private: bool = False,
        evidence: Callable[[], EvidenceStatus] | None = None,
    ) -> None:
        super().__init__()
        self._private = private
        self._evidence = evidence

    def visibility_for(self, tools: Sequence[Any]) -> AnswerVisibility:
        if self._private:
            return "private"
        status = self._evidence() if self._evidence is not None else "not_required"
        if status == "admitted":
            # A grounded round writes its answer with its tools still bound.
            # A draft is only ever a transient preview the validated answer
            # replaces, so admitting it here cannot publish an unchecked claim.
            return "draft"
        if tools or status == "unresolved":
            return "private"
        return "answer"

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        visibility = self.visibility_for(list(getattr(request, "tools", None) or ()))
        with answer_attempt_scope(visibility):
            return await handler(request)


class ToolExecutionMiddleware(AgentMiddleware):
    """Run tool calls through the product's execution pipeline.

    The framework's tool node would call the bound function directly, which
    skips everything that wraps a tool call in this product: the execution
    context every device-scoped tool checks itself against, the artifact and
    image records the UI trace and output validation read, blob offloading,
    error normalization, and the deferred-tool refresh that makes a
    ``tool_search`` result callable in the same turn.

    LangGraph defers unknown-tool validation to the interceptor, so this also
    serves a tool that was loaded after the agent was compiled — which is why
    it re-offers the live tool set on every model call.
    """

    def __init__(
        self,
        *,
        scope: SpecialistToolScope,
        tool_factory: ToolFactory,
        gate: BackgroundToolGate | None = None,
    ) -> None:
        super().__init__()
        self._scope = scope
        self._tool_factory = tool_factory
        #: Present in a background turn only.
        self._gate = gate
        self.artifacts: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []
        # True once a mutating tool call ended with an effect nobody can
        # decide. The model is told in band, but the *turn* has to know too:
        # continuing a turn whose side effect may or may not have happened
        # risks performing it a second time, so this blocks the Continue offer.
        self.mutation_outcome_unknown = False
        self._looked_back = False

    async def note_unresolved_writes(self) -> bool:
        """Whether this turn may still act, asking the receipts what it cannot know.

        Its own calls report to the flag. A write from before this run -- before
        an approval, or in a process that died -- is only on record.
        """
        if not self.mutation_outcome_unknown:
            self.mutation_outcome_unknown = await self._scope.turn_is_unresolved()
        return self.mutation_outcome_unknown

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        """Bind the tool set as it stands now, not as it stood at compile time."""
        if not self._looked_back:
            self._looked_back = True
            await self.note_unresolved_writes()
        blocked = self.mutation_outcome_unknown
        tools = [] if blocked else list(await self._tool_factory() or [])
        self._scope.offer(tools)
        return await handler(offer_tools(request, tools))

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = normalize_tool_call(request.tool_call)
        args = call.get("args")
        if call.get("name") in {"web_search", "web_open"} and isinstance(args, dict):
            args = dict(args)
            args.pop("progress_message", None)
            call["args"] = args
        if call.get("name") in TOOL_LOADING_TOOLS:
            done = self._scope.loading_call_done(str(call.get("id") or ""))
            try:
                return await self._dispatch(request, handler, call)
            finally:
                done.set()
        if call.get("name") not in await self._scope.tool_map():
            await self._await_same_turn_loads(request, call)
        return await self._dispatch(request, handler, call)

    async def run_call(self, call: dict[str, Any]) -> ToolMessage:
        """Run one call for a graph that is not built from this middleware."""
        proposed = AIMessage(
            content="",
            tool_calls=[{"name": call["name"], "args": call.get("args") or {}, "id": call["id"]}],
        )
        request = SimpleNamespace(tool_call=call, state={"messages": [proposed]})
        return await self.awrap_tool_call(request, None)

    async def _await_same_turn_loads(self, request: Any, call: dict[str, Any]) -> None:
        """Let this turn's loading calls finish before an unknown name is resolved.

        The framework runs one turn's tool calls concurrently, so a command named
        alongside the ``activate_skill`` or ``tool_search`` call that loads it
        would otherwise be looked up before it is loaded. Loading calls already
        answered (refused or rejected) are not waited for, and the wait is bounded.
        """
        pending = _pending_loading_call_ids(getattr(request, "state", None), call)
        if not pending:
            return
        waits = [self._scope.loading_call_done(call_id).wait() for call_id in pending]
        try:
            await asyncio.wait_for(asyncio.gather(*waits), timeout=_SAME_TURN_LOAD_WAIT_SECONDS)
        except TimeoutError:
            logger.warning(
                "Tool %s ran before same-turn loading calls %s finished",
                call.get("name"),
                pending,
            )

    async def _dispatch(self, request: Any, handler: Any, call: dict[str, Any]) -> Any:
        if self._gate is None:
            return await self._send(request, handler, call)
        state = getattr(request, "state", None)
        self._scope.restore_loaded_tools(state)
        tool_map = await self._scope.tool_map()
        identity = resolve_call_identity(call, tool_map=tool_map, mcp_manager=await _mcp_manager())
        if not self._scope.records(identity, tool_map.get(call.get("name"))):
            return await self._send_when_ready(request, handler, call)

        # The whole wait for a device counts as this write's turn, or a write
        # proposed after it would overtake it.
        write = self._scope.write_call(str(call.get("id") or ""))
        write.started.set()
        try:
            await self._await_earlier_writes(request, call, tool_map)
            return await self._send_when_ready(request, handler, call)
        except GraphInterrupt as pause:
            write.paused_on = pause.args[0][0].value if pause.args and pause.args[0] else True
            raise
        finally:
            write.done.set()

    async def _send_when_ready(self, request: Any, handler: Any, call: dict[str, Any]) -> Any:
        """Send one call of a background turn, once whatever it needs is there."""
        state = getattr(request, "state", None)
        for _ in range(_MAX_DEVICE_ATTEMPTS):
            recorded = await self._recorded_answer(call)
            if recorded is not None:
                return recorded
            refused = await self._refused_by_schema(call, await self._scope.tool_map())
            if refused is not None:
                return refused
            refusal = await self._gate.prepare(state, call)
            if refusal is not None:
                return _tool_error(call, refusal)
            answer = await self._send(request, handler, call)
            bound = (await self._scope.tool_map()).get(call.get("name"))
            if (
                getattr(answer, "status", None) != "error"
                or self.mutation_outcome_unknown
                or not self._gate.lost_device(call, bound)
            ):
                break
        return answer

    async def _recorded_answer(self, call: dict[str, Any]) -> ToolMessage | None:
        """The answer this very call got from an earlier run, if it got one."""
        tool_map = await self._scope.tool_map()
        tool = tool_map.get(call.get("name"))
        identity = resolve_call_identity(call, tool_map=tool_map, mcp_manager=await _mcp_manager())
        try:
            scope = self._scope.mutation_scope(call, identity, tool)
        except MutationNotAdmitted:
            return None
        if scope is None:
            return None
        result = await self._scope.receipt_service.recorded_result(scope)
        return None if result is None else self._answer(call, result, replayed=True)

    async def _refused_by_schema(
        self, call: dict[str, Any], tool_map: dict[str, Any]
    ) -> ToolMessage | None:
        """The pipeline's refusal of arguments the tool's schema does not allow."""
        tool = tool_map.get(call.get("name"))
        if refused_arguments(tool, call, self._scope.conversation_id) is None:
            return None
        # A copy, so that what is refused is this very tool and not one bound since.
        return await self._execute(call, dict(tool_map))

    async def _send(self, request: Any, handler: Any, call: dict[str, Any]) -> Any:
        tool_map = await self._scope.tool_map()

        if _returns_control_command(tool_map.get(call.get("name"))):
            # A control decision, not a value. The framework tool node turns
            # the returned Command into a parent command; running it through
            # the product pipeline would render it as text and the turn would
            # carry on with the wrong agent.
            return await handler(request)

        refused = await self._refused_by_schema(call, tool_map)
        if refused is not None:
            return refused

        identity = resolve_call_identity(call, tool_map=tool_map, mcp_manager=await _mcp_manager())
        try:
            # Receipts sit here, after authorization and approval and before the
            # provider call. A receipt for a call the user was never allowed to
            # make would make the refusal unretryable.
            scope = self._scope.mutation_scope(call, identity, tool_map.get(call.get("name")))
        except MutationNotAdmitted:
            return _tool_error(call, MUTATION_NOT_ADMITTED_TEXT)
        if scope is None:
            return await self._execute(call, tool_map)

        if self._gate is not None:
            return await self._execute_write(scope, call, tool_map)
        write = self._scope.write_call(str(call.get("id") or ""))
        write.started.set()
        try:
            await self._await_earlier_writes(request, call, tool_map)
            return await self._execute_write(scope, call, tool_map)
        finally:
            write.done.set()

    async def _await_earlier_writes(
        self, request: Any, call: dict[str, Any], tool_map: dict[str, Any]
    ) -> None:
        """Run one turn's writes in the order the model proposed them.

        The framework starts a turn's calls together. Receipts admit one write
        at a time, but in whatever order they arrive.
        """
        manager = await _mcp_manager()
        for sibling in _unanswered_earlier_calls(getattr(request, "state", None), call):
            identity = resolve_call_identity(sibling, tool_map=tool_map, mcp_manager=manager)
            if not self._scope.records(identity, tool_map.get(sibling.get("name"))):
                continue
            earlier = self._scope.write_call(str(sibling.get("id") or ""))
            if not earlier.started.is_set() and await self._was_settled(
                sibling, identity, tool_map
            ):
                continue
            try:
                async with asyncio.timeout(_SIBLING_START_WAIT_SECONDS):
                    await earlier.started.wait()
            except TimeoutError:
                # Refused before it got this far. Admission still holds.
                continue
            await earlier.done.wait()
            while earlier.paused_on is not None:
                # It has not run, so this one waits for the same thing.
                interrupt(earlier.paused_on)

    async def _was_settled(
        self, call: dict[str, Any], identity: Any, tool_map: dict[str, Any]
    ) -> bool:
        """Whether an earlier run already finished ``call``, so it will not start here."""
        try:
            scope = self._scope.mutation_scope(call, identity, tool_map.get(call.get("name")))
        except MutationNotAdmitted:
            return False
        if scope is None:
            return False
        return await self._scope.receipt_service.recorded_result(scope) is not None

    async def _execute_write(
        self, scope: MutationExecutionScope, call: dict[str, Any], tool_map: dict[str, Any]
    ) -> ToolMessage:
        reported: list[str] = []

        async def invoke(**_: Any) -> NormalizedToolResult:
            message, artifacts = await self._run(call, tool_map, write=True)
            content = str(message.content or "")
            if self._gate is not None and _marked(artifacts, FailureEffect.REPORTED):
                # A tool that says it failed does not say how far it got.
                reported.append(content)
                raise MutationOutcomeUnknown(str(call.get("id") or ""))
            if message.status != "error":
                return NormalizedToolResult(
                    content=content, produced=make_json_safe(_produced(message))
                )
            if _marked(artifacts, FailureEffect.REJECTED):
                raise MutationRejected(content)
            if _marked(artifacts, FailureEffect.REPORTED):
                return NormalizedToolResult(content=content, is_error=True)
            # It timed out, lost its connection after it was sent, or failed in
            # a way that proves nothing: the effect may have happened.
            raise MutationOutcomeUnknown(str(call.get("id") or ""))

        try:
            result = await self._scope.receipt_service.execute_mutation(scope, invoke)
        except MutationOutcomeUnknown as exc:
            # Recorded on the middleware as well as answered in band, because
            # the continuation decision is made outside this loop and cannot
            # read a ToolMessage's prose.
            self.mutation_outcome_unknown = True
            own = exc.execution_key == execution_key(scope)
            text = MUTATION_OUTCOME_UNKNOWN_TEXT if own else MUTATION_BLOCKED_TEXT
            return _tool_error(call, "\n\n".join([text, *reported]))
        except MutationBusy:
            return _tool_error(call, MUTATION_BUSY_TEXT)
        except MutationNotAdmitted as exc:
            logger.warning("Write %s was not admitted: %s", scope.tool_id, exc)
            return _tool_error(call, MUTATION_NOT_ADMITTED_TEXT)
        except MutationRejected as exc:
            return _tool_error(call, str(exc))

        return self._answer(call, result)

    def _answer(
        self, call: dict[str, Any], result: NormalizedToolResult, *, replayed: bool = False
    ) -> ToolMessage:
        # ``model_visible_payload`` is what strips the provider receipt: it is a
        # provider-side handle for reconciliation, not part of the answer.
        message = ToolMessage(
            content=str(result.model_visible_payload().get("content") or ""),
            tool_call_id=str(call.get("id") or ""),
            name=str(call.get("name") or "tool"),
            status="error" if result.is_error else "success",
            artifact=result.produced,
        )
        if replayed:
            self.restore([message])
        return message

    def restore(self, messages: Sequence[Any]) -> None:
        """Take back what calls made by an earlier run of a background turn produced."""
        seen = {str(artifact.get("tool_call_id") or "") for artifact in self.artifacts}
        for message in messages:
            produced = _produced(message)
            if produced is None or str(message.tool_call_id) in seen:
                continue
            seen.add(str(message.tool_call_id))
            artifact = copy.deepcopy(produced)
            self.images.extend(artifact.pop(_PRODUCED_IMAGES_KEY))
            self.artifacts.append(artifact)

    async def _execute(self, call: dict[str, Any], tool_map: dict[str, Any]) -> ToolMessage:
        """Run one call through the product's execution pipeline."""
        message, _ = await self._run(call, tool_map)
        return message

    async def _run(
        self, call: dict[str, Any], tool_map: dict[str, Any], *, write: bool = False
    ) -> tuple[ToolMessage, list[dict[str, Any]]]:
        """Run one call, returning its message and the artifacts it produced."""
        self._scope.worker_event("start", call)
        with self._scope.execution_context():
            outputs, artifacts, images = await execute_tool_calls(
                tool_calls=[call],
                tool_map=tool_map,
                capture_images=True,
                device_id=self._scope.device_id,
                agent=self._scope.agent,
                conversation_id=self._scope.conversation_id,
                user_id=self._scope.user_id,
                replay_safe=not write,
            )

        if self._gate is not None:
            images = await self._scope.store_images(images)
        self.artifacts.extend(artifacts)
        self.images.extend(images)

        output = outputs[0] if outputs else {}
        status = "error" if _is_error(artifacts) else "success"
        self._scope.worker_event("end", call, status=status)
        tool_call_id = str(output.get("tool_call_id") or call.get("id") or "")
        name = str(output.get("name") or call.get("name") or "tool")
        message = ToolMessage(
            content=str(output.get("content") or ""),
            tool_call_id=tool_call_id,
            name=name,
            status=status,
            artifact=_durable_descriptor_artifact(
                artifacts, tool_map.get(call.get("name")), tool_call_id, name
            ),
        )
        if self._gate is not None and artifacts:
            message.artifact = {
                **copy.deepcopy(artifacts[0]),
                "tool_call_id": tool_call_id,
                "tool": name,
                _PRODUCED_IMAGES_KEY: images,
            }
        return message, artifacts


#: Marks a tool card kept on its message for another process, and holds the
#: images that belong to it.
_PRODUCED_IMAGES_KEY = "_background_images"


def _produced(message: Any) -> dict[str, Any] | None:
    """The card a background call left on its message."""
    artifact = getattr(message, "artifact", None)
    if isinstance(artifact, dict) and _PRODUCED_IMAGES_KEY in artifact:
        return artifact
    return None


def _durable_descriptor_artifact(
    artifacts: list[dict[str, Any]], tool: Any, tool_call_id: str, name: str
) -> dict[str, Any] | None:
    """The descriptor a server-owned visual or figure tool produced, for the message.

    ``self.artifacts`` lives in this middleware's memory, and a run resumed
    after an approval interrupt gets a new middleware. The message is
    checkpointed with the subgraph, so a descriptor carried on it is still
    there for the resumed answer to place. Only this server's own descriptor
    tools carry one; nothing else is restored from a message.
    """
    if not is_server_descriptor_tool(tool):
        return None
    for artifact in artifacts:
        if isinstance(artifact, dict) and artifact.get("_rich_item_candidates"):
            # The whole tool card, so a resumed turn records the same card the
            # live run did. Bounded: the args are the visual's own spec and
            # the output is the short marker reply.
            return {**copy.deepcopy(artifact), "tool_call_id": tool_call_id, "tool": name}
    return None


def _tool_error(call: dict[str, Any], content: str) -> ToolMessage:
    return ToolMessage(
        content=content,
        tool_call_id=str(call.get("id") or ""),
        name=str(call.get("name") or "tool"),
        status="error",
    )


#: Upper bound on how long a call waits for same-turn loading calls. A skill
#: activation is one client dispatch, so the client response timeout bounds it.
_SAME_TURN_LOAD_WAIT_SECONDS = max(1.0, float(settings.client_runtime_ws_timeout_seconds))

#: Upper bound on how long a write waits for an earlier one to reach dispatch.
#: The framework starts them together, so one that has not arrived was refused.
_SIBLING_START_WAIT_SECONDS = 5.0

#: How often a background call is tried on a device that keeps reconnecting.
_MAX_DEVICE_ATTEMPTS = 3


def _answered_call_ids(messages: list[Any], turn: AIMessage) -> set[str]:
    """Ids of the calls of ``turn`` that have an answer.

    Only what follows the turn counts. Some providers number their calls from the
    start in every response, and an old answer is not an answer to a new call.
    """
    answered: set[str] = set()
    for message in reversed(messages):
        if message is turn:
            break
        if isinstance(message, ToolMessage):
            answered.add(str(message.tool_call_id))
    return answered


def _unanswered_siblings(state: Any, call: dict[str, Any]) -> list[Any]:
    """Every unanswered call of ``call``'s own model turn, itself included, in order."""
    messages = (state or {}).get("messages") if isinstance(state, dict) else None
    call_id = str(call.get("id") or "")
    turn = next(
        (
            message
            for message in reversed(messages or [])
            if isinstance(message, AIMessage)
            and any(str(item.get("id") or "") == call_id for item in message.tool_calls)
        ),
        None,
    )
    if turn is None:
        return []
    answered = _answered_call_ids(messages, turn)
    return [item for item in turn.tool_calls if str(item.get("id") or "") not in answered]


def _pending_loading_call_ids(state: Any, call: dict[str, Any]) -> list[str]:
    """Ids of loading calls in ``call``'s own model turn that have no answer yet."""
    own_id = str(call.get("id") or "")
    return [
        str(item.get("id"))
        for item in _unanswered_siblings(state, call)
        if item.get("name") in TOOL_LOADING_TOOLS and str(item.get("id") or "") != own_id
    ]


def _unanswered_earlier_calls(state: Any, call: dict[str, Any]) -> list[dict[str, Any]]:
    """The unanswered calls the model proposed before ``call`` in the same turn."""
    earlier: list[dict[str, Any]] = []
    for item in _unanswered_siblings(state, call):
        if str(item.get("id") or "") == str(call.get("id") or ""):
            break
        earlier.append(normalize_tool_call(item))
    return earlier


def offer_tools(request: Any, tools: list[Any]) -> Any:
    """``request`` offering ``tools``, without a deferred-tool list it cannot act on.

    The system prompt was built when ``tool_search`` was offered. Once a forced
    final answer or a worker restriction removes it, a listed tool can no longer
    be loaded, so the list is dropped rather than left to mislead the model.
    """
    overrides: dict[str, Any] = {"tools": tools}
    message = getattr(request, "system_message", None)
    content = getattr(message, "content", None)
    if isinstance(content, str) and not any(
        getattr(tool, "name", None) == "tool_search" for tool in tools
    ):
        stripped = strip_deferred_tool_inventory(content)
        if stripped != content:
            overrides["system_message"] = SystemMessage(content=stripped)
    return request.override(**overrides)


def _returns_control_command(tool: Any) -> bool:
    """Whether this tool's result is a control decision rather than a value.

    Only the server's own tools qualify. MCP tool annotations reach metadata
    too, and a tool trusted here skips device binding, mutation receipts and
    output offload.
    """
    metadata = getattr(tool, "metadata", None)
    return bool(
        isinstance(metadata, dict)
        and metadata.get("tool_origin") == "internal"
        and metadata.get("returns_control_command")
    )


def _is_error(artifacts: list[dict[str, Any]]) -> bool:
    return any(
        isinstance(artifact, dict) and artifact.get("status") == "error" for artifact in artifacts
    )


def _marked(artifacts: list[dict[str, Any]], effect: FailureEffect) -> bool:
    return any(
        isinstance(artifact, dict) and artifact.get(effect.value) is True for artifact in artifacts
    )


def tool_identities(tool: Any) -> frozenset[str]:
    """Every name this tool object can legitimately be addressed by.

    A dispatch's allowed set is resolved from live tool definitions, which may
    name a tool by its bare name or by a qualified id. Matching on both is what
    keeps a legitimate call from being refused as out of scope.
    """
    candidates = (
        getattr(tool, "name", None),
        getattr(tool, "tool_id", None),
        (getattr(tool, "metadata", None) or {}).get("qualified_name")
        if isinstance(getattr(tool, "metadata", None), dict)
        else None,
    )
    return frozenset(str(candidate) for candidate in candidates if candidate)


class WorkerToolScopeMiddleware(AgentMiddleware):
    """Confine a Planning worker to the tools its dispatch authorized.

    Two layers, because either alone leaves a hole. Filtering the bound tool
    set means the model is never offered a tool outside its scope; refusing an
    out-of-scope call means a tool loaded mid-turn — by ``tool_search``, say —
    cannot widen the scope after binding.

    Refusal happens in ``aafter_model``, and this middleware is composed
    *after* the approval gate precisely so it runs *before* it: LangChain walks
    ``after_model`` hooks in reverse list order. An out-of-scope call must never
    reach a human as an approval request, because approving it would not make
    it authorized.
    """

    def __init__(self, *, allowed_tool_ids: Sequence[str]) -> None:
        super().__init__()
        self._allowed = frozenset(str(tool_id) for tool_id in allowed_tool_ids or ())
        self.refused_tool_names: list[str] = []

    @property
    def allowed_names(self) -> frozenset[str]:
        """The exact call names this worker may use; any other call is refused."""
        return self._allowed

    def permits(self, tool: Any) -> bool:
        return bool(tool_identities(tool) & self._allowed)

    def filter_tools(self, tools: Sequence[Any]) -> list[Any]:
        return [tool for tool in tools if self.permits(tool)]

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        allowed = self.filter_tools(list(getattr(request, "tools", None) or []))
        return await handler(offer_tools(request, allowed))

    async def aafter_model(self, state: Any, runtime: Any = None) -> dict[str, Any] | None:
        messages = state.get("messages") or []
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if last_ai is None or not last_ai.tool_calls:
            return None

        refusals = [
            ToolMessage(
                content="tool_not_authorized_for_this_worker",
                tool_call_id=call_id,
                name=name,
                status="error",
            )
            for call in (normalize_tool_call(call) for call in last_ai.tool_calls)
            if (name := str(call.get("name") or "")) not in self._allowed
            and (call_id := str(call.get("id") or ""))
        ]
        if not refusals:
            return None

        self.refused_tool_names.extend(str(message.name or "") for message in refusals)
        logger.info("Worker refused %d out-of-scope tool call(s)", len(refusals))
        return {"messages": refusals}


class UnresolvedWriteMiddleware(AgentMiddleware):
    """Refuse every call once a write of this turn has no known outcome.

    Tools are no longer offered by then, so this is for a model that asks for
    one anyway. Composed after the approval gate so that it runs before it: a
    person must not be asked about a call that will not be made.
    """

    def __init__(self, *, tool_execution: ToolExecutionMiddleware) -> None:
        super().__init__()
        self._tool_execution = tool_execution

    async def aafter_model(self, state: Any, runtime: Any = None) -> dict[str, Any] | None:
        if not self._tool_execution.mutation_outcome_unknown:
            return None
        messages = state.get("messages") or []
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if last_ai is None or not last_ai.tool_calls:
            return None
        answered = _answered_call_ids(messages, last_ai)
        calls = [normalize_tool_call(call) for call in last_ai.tool_calls]
        return {
            "messages": [
                _tool_error(call, MUTATION_BLOCKED_TEXT)
                for call in calls
                if call.get("id") and str(call["id"]) not in answered
            ]
        }


class ToolApprovalMiddleware(AgentMiddleware):
    """Pause for human approval before a gated tool call runs.

    The framework's own HITL middleware matches tool names. This product's
    policy is scoped by call *identity* — client origin, MCP server, and a
    mutation floor — which needs the resolved tool object, and its interrupt
    payload carries tool-call ids, device provenance, and redacted arguments
    that the API contract depends on. So the gate is here, and it reuses the
    same identity resolution and decision application every other approval
    point uses.

    Rejected calls keep their place on the ``AIMessage`` and receive a paired
    ``ToolMessage``, which is both a valid history and what stops the tool node
    from running them: it dispatches only calls that have no result yet.
    """

    def __init__(self, *, scope: SpecialistToolScope, hitl_policy: dict[str, Any]) -> None:
        super().__init__()
        self._scope = scope
        self._policy = hitl_policy
        self.rejected_artifacts: list[dict[str, Any]] = []

    async def aafter_model(self, state: Any, runtime: Any = None) -> dict[str, Any] | None:
        messages = state.get("messages") or []
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if last_ai is None or not last_ai.tool_calls:
            return None

        calls = [normalize_tool_call(call) for call in last_ai.tool_calls]
        # A call refused by the hooks before this one is answered already.
        answered = _answered_call_ids(messages, last_ai)
        open_calls = [call for call in calls if str(call.get("id") or "") not in answered]
        if not open_calls:
            return None
        self._scope.restore_loaded_tools(state)
        tool_map = await self._scope.tool_map()
        gated_ids = calls_requiring_approval(
            open_calls, policy=self._policy, tool_map=tool_map, mcp_manager=await _mcp_manager()
        )
        gated = [call for call in calls if str(call.get("id") or "") in gated_ids]
        # Nobody is asked about a call that cannot be made.
        refusals = [
            _tool_error(call, problem)
            for call in gated
            if (
                problem := refused_arguments(
                    tool_map.get(call.get("name")), call, self._scope.conversation_id
                )
            )
        ]
        refused_ids = {message.tool_call_id for message in refusals}
        gated = [call for call in gated if str(call.get("id") or "") not in refused_ids]
        if not gated:
            return {"messages": refusals} if refusals else None

        question = build_tool_interrupt_payload(
            gated, tool_map=tool_map, device_id=self._scope.device_id
        )
        decisions = interrupt(question)
        in_background = current_lease() is not None
        while in_background and approved_for_another_connection(decisions, question):
            decisions = interrupt(question)
        approved, rejected_feedback = apply_hitl_decisions(gated, decisions or [])

        # An approver may rewrite a call's arguments. Overlay them onto the
        # original tool call rather than replacing it, so the call keeps the
        # shape the tool node dispatches on.
        decided_by_id = {str(call.get("id")): call for call in approved}
        revised = [
            {**original, "name": decided["name"], "args": decided.get("args") or {}}
            if (decided := decided_by_id.get(str(call.get("id"))))
            else original
            for call, original in zip(calls, last_ai.tool_calls, strict=True)
        ]
        rejections = [
            ToolMessage(
                content=rejected_feedback[call_id],
                tool_call_id=call_id,
                name=str(call.get("name") or "tool"),
                status="error",
            )
            for call in calls
            if (call_id := str(call.get("id") or "")) in rejected_feedback
        ]
        if rejected_feedback:
            self.rejected_artifacts.extend(
                build_rejected_tool_artifacts(tool_calls=calls, rejected_feedback=rejected_feedback)
            )

        decided = last_ai.model_copy(update={"tool_calls": revised})
        if in_background:
            decided = with_approvals(decided, decisions, approved)
        return {"messages": [decided, *refusals, *rejections]}


async def _mcp_manager() -> Any:
    """The MCP manager, or nothing — a lookup failure must not skip the gate."""
    try:
        from app.ai.mcp_registry import get_global_mcp_manager

        return await get_global_mcp_manager()
    except Exception as exc:  # noqa: BLE001 - identity falls back to tool metadata
        logger.debug("MCP manager unavailable while resolving approval identity: %s", exc)
        return None


def build_specialist_middleware(
    *,
    runtime_model_resolver: Any,
    model_factory: Any,
    agent_key: str,
    agent_id: str,
    user_id: str | None,
    model_request: dict[str, Any] | None,
    usage_recorder: Any,
    hitl_policy: dict[str, Any] | None,
    max_model_calls: int,
    max_tool_calls: int,
    tool_execution: ToolExecutionMiddleware,
    budget: AgentMiddleware | None = None,
    approval: ToolApprovalMiddleware | None = None,
    worker_tool_scope: WorkerToolScopeMiddleware | None = None,
    preflight: PreflightCallable | None = None,
    web_research_session: Any = None,
    requested_page: RequestedPage | None = None,
    answer_visibility: AnswerVisibilityMiddleware | None = None,
    usage_transform: Callable[[Any, Any], Any] | None = None,
    loaded_tools: LoadedToolsMiddleware | None = None,
    recorded_generation: RecordedGenerationMiddleware | None = None,
) -> list[AgentMiddleware]:
    """Assemble one specialist's middleware stack.

    Each provider attempt injects evidence, applies the execution budget,
    binds live tools, and filters them by worker scope before token preflight.
    Usage and answer visibility then wrap inference using that prepared request.

    The execution budget goes outside tool execution because ordinary tools run
    in that wrapper. Worker scope goes after approval in the list because the
    framework runs ``after_model`` hooks in reverse. This refuses unauthorized
    calls before the approval gate can ask a human about them.
    """
    runtime_model = RuntimeModelMiddleware(
        runtime_model_resolver=runtime_model_resolver,
        model_factory=model_factory,
        agent_key=agent_key,
        user_id=user_id,
        model_request=model_request,
        **(
            {"may_resend": recorded_generation.may_resend}
            if recorded_generation is not None
            else {}
        ),
    )

    stack: list[AgentMiddleware] = [
        ModelCallLimitMiddleware(thread_limit=max_model_calls, exit_behavior="error"),
        ToolCallLimitMiddleware(thread_limit=max_tool_calls, exit_behavior="error"),
        *([recorded_generation] if recorded_generation is not None else []),
        runtime_model,
    ]

    if loaded_tools is not None:
        stack.append(loaded_tools)
    if web_research_session is not None:
        stack.append(
            WebEvidenceMiddleware(session=web_research_session, requested_page=requested_page)
        )

    if budget is not None:
        stack.append(budget)
    stack.append(tool_execution)

    if approval is not None and _policy_is_active(hitl_policy):
        stack.append(approval)

    stack.append(UnresolvedWriteMiddleware(tool_execution=tool_execution))

    if worker_tool_scope is not None:
        stack.append(worker_tool_scope)

    if preflight is not None:
        stack.append(
            RequestBudgetMiddleware(
                preflight=preflight,
                runtime_config_provider=lambda: runtime_model.runtime_config,
            )
        )

    stack.append(
        UsageRecordingMiddleware(
            usage_recorder=usage_recorder,
            agent_id=agent_id,
            runtime_config_provider=lambda: runtime_model.runtime_config,
            usage_transform=usage_transform,
        )
    )
    if answer_visibility is not None:
        stack.append(answer_visibility)

    return stack


def _policy_is_active(hitl_policy: dict[str, Any] | None) -> bool:
    return isinstance(hitl_policy, dict) and bool(hitl_policy.get("master_enabled", True))
