"""Focused middleware for routing-v2 specialist subgraphs.

The framework owns the ReAct loop; these pieces supply only the behavior the
framework cannot know about: which model this user gets, which scope its tools
execute in, when a human must approve, and how usage and artifacts are
accounted for.

Each class does one thing and is tested on its own. The order they compose in
is itself a contract — see :func:`build_specialist_middleware`.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Literal
from uuid import UUID, uuid4

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.types import interrupt
from pydantic import ValidationError

from app.ai.context_overflow import is_context_overflow_error
from app.ai.hitl_config import (
    build_tool_interrupt_payload,
    calls_requiring_approval,
    resolve_call_identity,
)
from app.ai.tool_context import tool_execution_context
from app.ai.tool_execution import (
    build_rejected_tool_artifacts,
    ensure_agent_tool_map,
    execute_tool_calls,
    is_server_descriptor_tool,
)
from app.ai.utils import apply_hitl_decisions, normalize_tool_call
from app.ai.web_research.model_context import inject_latest_web_evidence
from app.core.runtime_modeling import ResolvedRuntimeModelConfig
from app.services.event_streaming.events import (
    ANSWER_ATTEMPT_KEY,
    ANSWER_VISIBILITY_KEY,
    AnswerVisibility,
)
from app.services.tool_execution_receipt_service import (
    MutationExecutionScope,
    MutationOutcomeUnknown,
    NormalizedToolResult,
)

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


def _stream_writer() -> Callable[[dict[str, Any]], None] | None:
    """The live custom-event writer, when there is a run to write into."""
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except (RuntimeError, ImportError):  # pragma: no cover - outside a run
        return None


def _provider_idempotency(tool_call: dict[str, Any], bound: dict[str, Any]) -> bool:
    """Whether this tool's provider deduplicates on a key we supply.

    Read from the bound tool's own metadata, never from the call arguments. A
    tool that does not declare it is treated as non-idempotent, which exposes
    the crash gap rather than papering over it.
    """
    tool = bound.get(str(tool_call.get("name") or ""))
    metadata = getattr(tool, "metadata", None)
    return bool(isinstance(metadata, dict) and metadata.get("provider_idempotency"))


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
        self._tool_map: dict[str, Any] | None = None
        self._bound: dict[str, Any] = {}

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

    def mutation_scope(self, tool_call: dict[str, Any], identity: Any) -> Any:
        """The receipt identity for one call, or nothing when it needs none.

        Returns ``None`` for a read, for a turn with no receipt service, and
        for a scope missing an owner: a receipt keyed on a partial identity
        would collide across turns, which is worse than no receipt at all.
        """
        if self.receipt_service is None or not getattr(identity, "mutation", False):
            return None
        if not (self.thread_id and self.turn_id and self.conversation_id and self.user_id):
            logger.warning(
                "Mutation %s ran without a receipt: incomplete execution scope",
                identity.name,
            )
            return None
        try:
            return MutationExecutionScope(
                thread_id=self.thread_id,
                dispatch_id=self.dispatch_id,
                task_id=self.task_id,
                tool_call_id=str(tool_call.get("id") or ""),
                tool_id=str(identity.qualified_tool_id or identity.name),
                user_id=UUID(str(self.user_id)),
                conversation_id=UUID(str(self.conversation_id)),
                turn_id=self.turn_id,
                provider_idempotency=_provider_idempotency(tool_call, self._bound),
            )
        except (ValueError, ValidationError) as exc:
            logger.warning("Mutation %s ran without a receipt: %s", identity.name, exc)
            return None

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


class RuntimeModelMiddleware(AgentMiddleware):
    """Resolve the model for this invocation and own provider recovery.

    Resolution happens per invocation because provider, model, and credential
    are user-scoped. Recovery is deliberately narrow: one context-overflow
    retry with compacted messages, then at most one configured fallback
    provider. Nothing here changes the *agent*.
    """

    def __init__(
        self,
        *,
        runtime_model_resolver: Any,
        model_factory: Any,
        agent_key: str,
        user_id: str | None,
        model_request: dict[str, Any] | None,
        compact_messages: Callable[[list[Any]], list[Any]] | None = None,
    ) -> None:
        super().__init__()
        self._resolver = runtime_model_resolver
        self._model_factory = model_factory
        self._agent_key = agent_key
        self._user_id = user_id
        self._model_request = model_request
        self._compact_messages = compact_messages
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
        config = self.resolve()
        model = self._model_factory.create_model_from_runtime(config)
        attempt = request.override(model=model)

        try:
            return await handler(attempt)
        except Exception as exc:
            if self._compact_messages is not None and is_context_overflow_error(exc):
                compacted = attempt.override(messages=self._compact_messages(attempt.messages))
                return await handler(compacted)

            fallback = getattr(config, "fallback_config", None)
            if fallback is None or not (getattr(fallback, "api_key", "") or "").strip():
                raise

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
                context_window=(
                    dict(fallback.context_window) if fallback.context_window else None
                ),
            )
            self._runtime_config = fallback_config
            fallback_model = self._model_factory.create_model_from_runtime(fallback_config)
            return await handler(request.override(model=fallback_model))


class UsageRecordingMiddleware(AgentMiddleware):
    """Record exactly one usage event per provider attempt.

    A failed attempt still consumed the provider's time and the user's quota,
    so it is recorded too. This sits *inside* provider recovery so a fallback
    attempt gets its own record under its own provider/model.
    """

    def __init__(
        self,
        *,
        usage_recorder: Any,
        agent_id: str,
        runtime_config_provider: Callable[[], ResolvedRuntimeModelConfig | None],
    ) -> None:
        super().__init__()
        self._usage_recorder = usage_recorder
        self._agent_id = agent_id
        self._runtime_config_provider = runtime_config_provider

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        if self._usage_recorder is None:
            return await handler(request)

        from app.usage import begin_usage_operation, bind_usage_context, current_usage_context
        from app.usage.normalizers import normalize_provider_usage

        config = self._runtime_config_provider()
        provider = getattr(config, "provider", "unknown")
        model = getattr(config, "model", "unknown")

        async def _call() -> Any:
            return await handler(request)

        def _provider_usage(response: Any, usage: Any) -> Any:
            # The handler answers with the framework's ``ModelResponse``, which
            # wraps the provider's message; its usage is on that message.
            if getattr(usage, "source", None) != "unavailable":
                return usage
            message = _attempt_message(response)
            if message is None:
                return usage
            return normalize_provider_usage(provider=provider, payload=message)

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
        replacement = await self._preflight(request, self._runtime_config_provider())
        if replacement:
            request = request.override(messages=replacement)
        return await handler(request)


class WebEvidenceMiddleware(AgentMiddleware):
    """Attach the latest validated web evidence for the resolved model attempt."""

    def __init__(self, *, session: Any) -> None:
        super().__init__()
        self._session = session

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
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

    def __init__(self, *, scope: SpecialistToolScope, tool_factory: ToolFactory) -> None:
        super().__init__()
        self._scope = scope
        self._tool_factory = tool_factory
        self.artifacts: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []
        # True once a mutating tool call ended with an effect nobody can
        # decide. The model is told in band, but the *turn* has to know too:
        # continuing a turn whose side effect may or may not have happened
        # risks performing it a second time, so this blocks the Continue offer.
        self.mutation_outcome_unknown = False

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        """Bind the tool set as it stands now, not as it stood at compile time."""
        tools = list(await self._tool_factory() or [])
        self._scope.offer(tools)
        return await handler(request.override(tools=tools))

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = normalize_tool_call(request.tool_call)
        tool_map = await self._scope.tool_map()

        if _returns_control_command(tool_map.get(call.get("name"))):
            # A control decision, not a value. The framework tool node turns
            # the returned Command into a parent command; running it through
            # the product pipeline would render it as text and the turn would
            # carry on with the wrong agent.
            return await handler(request)

        # Receipts sit here, after authorization and approval and before the
        # provider call. A receipt for a call the user was never allowed to
        # make would make the refusal unretryable.
        identity = resolve_call_identity(call, tool_map=tool_map, mcp_manager=await _mcp_manager())
        mutation_scope = self._scope.mutation_scope(call, identity)
        if mutation_scope is None:
            return await self._execute(call, tool_map)

        async def invoke(**_: Any) -> NormalizedToolResult:
            message, artifacts = await self._run(call, tool_map)
            if message.status == "error":
                if _outcome_unknown(artifacts):
                    # It timed out or lost its connection after it was sent, so
                    # the effect may have happened; the receipt must say so.
                    raise MutationOutcomeUnknown(str(call.get("id") or ""))
                # A recorded failure means the provider never accepted the
                # call, so a later replay is free to try again.
                raise _MutationRejected(str(message.content or ""))
            return NormalizedToolResult(content=str(message.content or ""))

        try:
            result = await self._scope.receipt_service.execute_mutation(mutation_scope, invoke)
        except MutationOutcomeUnknown:
            # Recorded on the middleware as well as answered in band, because
            # the continuation decision is made outside this loop and cannot
            # read a ToolMessage's prose.
            self.mutation_outcome_unknown = True
            return ToolMessage(
                content=MUTATION_OUTCOME_UNKNOWN_TEXT,
                tool_call_id=str(call.get("id") or ""),
                name=str(call.get("name") or "tool"),
                status="error",
            )
        except _MutationRejected as exc:
            return ToolMessage(
                content=str(exc),
                tool_call_id=str(call.get("id") or ""),
                name=str(call.get("name") or "tool"),
                status="error",
            )

        # ``model_visible_payload`` is what strips the provider receipt: it is a
        # provider-side handle for reconciliation, not part of the answer.
        return ToolMessage(
            content=str(result.model_visible_payload().get("content") or ""),
            tool_call_id=str(call.get("id") or ""),
            name=str(call.get("name") or "tool"),
            status="success",
        )

    async def _execute(self, call: dict[str, Any], tool_map: dict[str, Any]) -> ToolMessage:
        """Run one call through the product's execution pipeline."""
        message, _ = await self._run(call, tool_map)
        return message

    async def _run(
        self, call: dict[str, Any], tool_map: dict[str, Any]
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
            )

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
        return message, artifacts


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


class _MutationRejected(RuntimeError):
    """The provider refused the mutation, carrying the text the model sees.

    Raised so the receipt records a failure -- which a later replay is allowed
    to retry -- while the model still receives the provider's own feedback.
    """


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


def _outcome_unknown(artifacts: list[dict[str, Any]]) -> bool:
    return any(
        isinstance(artifact, dict) and artifact.get("outcome_unknown") for artifact in artifacts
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

    def permits(self, tool: Any) -> bool:
        return bool(tool_identities(tool) & self._allowed)

    def filter_tools(self, tools: Sequence[Any]) -> list[Any]:
        return [tool for tool in tools if self.permits(tool)]

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        allowed = self.filter_tools(list(getattr(request, "tools", None) or []))
        return await handler(request.override(tools=allowed))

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
        tool_map = await self._scope.tool_map()
        gated_ids = calls_requiring_approval(
            calls, policy=self._policy, tool_map=tool_map, mcp_manager=await _mcp_manager()
        )
        if not gated_ids:
            return None

        gated = [call for call in calls if str(call.get("id") or "") in gated_ids]
        decisions = interrupt(
            build_tool_interrupt_payload(gated, tool_map=tool_map, device_id=self._scope.device_id)
        )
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

        return {"messages": [last_ai.model_copy(update={"tool_calls": revised}), *rejections]}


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
    compact_messages: Callable[[list[Any]], list[Any]] | None = None,
    web_research_session: Any = None,
    answer_visibility: AnswerVisibilityMiddleware | None = None,
) -> list[AgentMiddleware]:
    """Assemble one specialist's middleware stack.

    Composition order is the contract. First in the list is the outermost
    layer, so model calls run limits -> provider recovery -> budget -> usage
    recording -> live tool binding, which puts one usage record around each
    real provider attempt and offers the tool set as it stands at that moment.

    ``budget`` sits immediately before ``tool_execution``, and that position is
    the contract rather than a preference. It must be *before* for tool calls,
    because ``ToolExecutionMiddleware.awrap_tool_call`` runs ordinary tools
    itself and never calls the next handler -- an inner budget would never see
    a tool call at all. It cannot suppress the tool list from here either:
    ``tool_execution`` is the innermost model-call wrapper and re-offers the
    live factory's tools, so suppression is the factory's job and the budget
    only records that synthesis is forced.

    Approval runs after the model and before the tool node dispatches, so a
    gated call is decided on before its implementation can run.

    ``after_model`` hooks run in reverse list order, so the worker tool scope
    is appended last in order to run *first* — an unauthorized call is refused
    before it can be presented to a human for approval.

    ``answer_visibility`` goes after everything, as the innermost model-call
    wrapper: it judges the tool list after live binding and worker filtering.
    It has no ``after_model`` hook, so it does not disturb the order above.
    Without it no attempt is stamped and every live answer delta is withheld.
    """
    runtime_model = RuntimeModelMiddleware(
        runtime_model_resolver=runtime_model_resolver,
        model_factory=model_factory,
        agent_key=agent_key,
        user_id=user_id,
        model_request=model_request,
        compact_messages=compact_messages,
    )

    stack: list[AgentMiddleware] = [
        ModelCallLimitMiddleware(thread_limit=max_model_calls, exit_behavior="error"),
        ToolCallLimitMiddleware(thread_limit=max_tool_calls, exit_behavior="error"),
        runtime_model,
    ]

    if web_research_session is not None:
        stack.append(WebEvidenceMiddleware(session=web_research_session))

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
        )
    )
    if budget is not None:
        stack.append(budget)
    stack.append(tool_execution)

    if approval is not None and _policy_is_active(hitl_policy):
        stack.append(approval)

    if worker_tool_scope is not None:
        stack.append(worker_tool_scope)

    if answer_visibility is not None:
        stack.append(answer_visibility)

    return stack


def _policy_is_active(hitl_policy: dict[str, Any] | None) -> bool:
    return isinstance(hitl_policy, dict) and bool(hitl_policy.get("master_enabled", True))
