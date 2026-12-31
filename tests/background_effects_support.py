"""One specialist with real middleware, for turns that act on the world.

:class:`Specialist` says what the model does and which tools it has. The model is
a function of the messages it is shown, so a process that takes over a turn asks
for exactly the step that comes next. The world the tools act on is a list, which
outlives every process here just as a mail server would.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph

from app.ai.schemas import AgentType
from app.ai.workflow.contracts import WorkerTask
from app.ai.workflow.specialists import (
    SpecialistDefinition,
    SpecialistFactory,
    SpecialistRequest,
    _outcome_budget,
    build_worker_request,
)
from app.ai.workflow.state import WorkflowState
from app.core.config import ToolExecutionPolicyMatch, ToolExecutionPolicyOverride, settings
from app.schemas.runtime_protocol import ToolDispatchRequest, ToolDispatchResult
from app.services.client_runtime_store import DeviceSessionRecord, InMemoryClientRuntimeStore
from tests.turn_budget_support import usage_recorder

NO_APPROVAL = {"master_enabled": False}


def approval_for(*names: str) -> dict[str, Any]:
    return {"master_enabled": True, "client_rules": {}, "global_tools": list(names)}


def calls(*requests: tuple[str, dict[str, Any], str], text: str = "") -> AIMessage:
    """A model step that asks for tools: ``(name, arguments, call id)`` each."""
    return AIMessage(
        content=text,
        tool_calls=[
            {"name": name, "args": dict(args), "id": call_id} for name, args, call_id in requests
        ],
    )


@dataclass
class Specialist:
    """What the model says at each step, and what it can use."""

    #: An exception is a provider that failed at that step.
    steps: list[AIMessage | Exception]
    #: Errors of the first attempts, before the steps are followed.
    refusals: list[Exception] = field(default_factory=list)
    tools: Callable[[SpecialistRequest], list[Any]] = lambda _request: []
    policy: dict[str, Any] = field(default_factory=lambda: dict(NO_APPROVAL))
    agent_type: AgentType = AgentType.CHAT
    agent: Any = None
    images: Any = None
    #: Whether the account has a second provider to fall back to.
    fallback: bool = False
    #: Run it as a Planning worker instead of as the turn's own specialist.
    as_worker: bool = False
    #: The model and tool calls its parent gave that worker, and what it reported.
    share: tuple[int, int] | None = None
    result: Any = None
    #: Called after the specialist is done, before the graph can save that.
    after: Callable[[], None] = lambda: None
    #: Called with the number of each step before the model takes it. May raise.
    before_step: Callable[[int], None] = lambda _step: None

    #: The tool results the model was shown, in order, by every process.
    shown: list[str] = field(default_factory=list)
    asked: int = 0
    #: The tools the model could use at its last step.
    offered: list[str] = field(default_factory=list)


class _StepModel(BaseChatModel):
    specialist: Any = None

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "step"

    def bind_tools(self, tools, **kwargs):
        self.specialist.offered = [tool.name for tool in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        script = self.specialist
        step = sum(isinstance(message, AIMessage) for message in messages)
        script.asked += 1
        script.shown = [str(m.content) for m in messages if isinstance(m, ToolMessage)]
        answer = script.refusals.pop(0) if script.refusals else script.steps[step]
        if isinstance(answer, Exception):
            raise answer
        answer = answer.model_copy(deep=True)
        return ChatResult(generations=[ChatGeneration(message=answer)])


class _BeforeStep(AgentMiddleware):
    """Outside the model, whose own machinery does not let a :class:`Crash` through."""

    def __init__(self, script: Specialist) -> None:
        super().__init__()
        self._script = script

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        self._script.offered = []
        self._script.before_step(sum(isinstance(m, AIMessage) for m in request.messages))
        return await handler(request)


def specialist_graph(script: Specialist, saver: Any, *, receipts: Any) -> Any:
    """The specialist's real subgraph, inside a turn with nothing else in it."""

    async def run(state):
        factory = _factory(script, receipts)
        if script.as_worker:
            task = _worker_task(script)
            result = await factory.invoke_worker(_worker_request(task, state, script), task=task)
            script.result = result
            script.after()
            return {"response": _worker_answer(result)}
        outcome = await factory.invoke(_request(state, script))
        script.after()
        budget = _outcome_budget(outcome)
        outcome.response.metadata = {
            **(outcome.response.metadata or {}),
            "tool_artifacts": list(outcome.provenance.artifacts),
            "tool_images": list(outcome.provenance.images),
        }
        return {
            "response": outcome.response,
            "execution_phase": "completed",
            "execution_budget": budget,
        }

    graph = StateGraph(WorkflowState)
    graph.add_node("chat_agent", run)
    graph.add_edge(START, "chat_agent")
    graph.add_edge("chat_agent", END)
    return graph.compile(checkpointer=saver)


def _factory(script: Specialist, receipts: Any) -> SpecialistFactory:
    definition = SpecialistDefinition(
        agent_id="chat_agent",
        agent_type=script.agent_type,
        model_config_key="chat",
        system_prompt_factory=lambda request: "You are a helpful assistant.",
        tool_factory=script.tools,
        agent=script.agent,
    )
    config = SimpleNamespace(
        agent_key="chat",
        provider="gemini",
        model="gemini-3-flash-preview",
        temperature=1.0,
        api_key="key",
        key_source="user",
        source="default",
        warnings=[],
        capabilities={},
        fallback_config=None,
    )
    if script.fallback:
        config.fallback_config = SimpleNamespace(
            **{**vars(config), "provider": "openai", "reasoning_effort": None},
            context_window=None,
        )
    return SpecialistFactory(
        definitions={"chat_agent": definition},
        runtime_model_resolver=SimpleNamespace(resolve_runtime_config=lambda *a, **k: config),
        model_factory=SimpleNamespace(
            create_model_from_runtime=lambda config, **kw: _StepModel(specialist=script)
        ),
        usage_recorder=usage_recorder(),
        settings=SimpleNamespace(
            generation_hard_model_calls_per_epoch=12,
            generation_soft_model_calls_per_epoch=11,
            generation_hard_tool_calls_per_epoch=12,
            generation_soft_tool_calls_per_epoch=11,
        ),
        agent_builder=lambda **kwargs: create_agent(
            **{**kwargs, "middleware": [_BeforeStep(script), *kwargs["middleware"]]}
        ),
        receipt_service=receipts,
        image_store=lambda: script.images,
    )


def _request(state: Any, script: Specialist) -> SpecialistRequest:
    identity = state["turn_identity"]
    return SpecialistRequest(
        agent_id="chat_agent",
        conversation_id=state["conversation_id"],
        user_id=state["user_id"],
        device_id=state.get("device_id"),
        persona=None,
        model_request=None,
        messages=[HumanMessage(content="Do it.")],
        state=dict(state),
        hitl_policy=script.policy,
        extras={
            "thread_id": identity.checkpoint_thread_id,
            "turn_id": identity.turn_id,
            "task_id": "chat_agent",
        },
    )


def _worker_task(script: Specialist) -> WorkerTask:
    names = [tool.name for tool in script.tools(None)]
    model_calls, tool_calls = script.share or (None, None)
    return WorkerTask(
        dispatch_id="dispatch-1",
        task_id="w1",
        position=0,
        agent_id="chat_agent",
        objective="Do it.",
        parent_context={},
        allowed_tool_ids=tuple(names),
        max_model_calls=model_calls,
        max_tool_calls=tool_calls,
        model_request=None,
    )


def _worker_request(task: WorkerTask, state: Any, script: Specialist) -> SpecialistRequest:
    request = build_worker_request(task, state)
    request.hitl_policy = script.policy
    return request


def _worker_answer(result: Any) -> Any:
    from app.ai.schemas import AgentMessage, AgentResponse, MessageRole

    return AgentResponse(
        agent_type=AgentType.CHAT,
        agent_id="chat_agent",
        message=AgentMessage(role=MessageRole.ASSISTANT, content=result.content or result.status),
        metadata={"worker_unknown": result.mutation_outcome_unknown},
    )


def server_tool(name: str, effect: Callable[..., Any], **metadata: Any) -> StructuredTool:
    """A tool of an MCP server, whose one argument is ``text``."""

    async def run(text: str = "") -> Any:
        result = effect(text)
        return await result if asyncio.iscoroutine(result) else result

    return StructuredTool.from_function(
        coroutine=run,
        name=name,
        description=name,
        metadata={
            "tool_origin": "server_mcp",
            "server_name": "office",
            "qualified_tool_id": f"office::{name}",
            **metadata,
        },
    )


def trusted_read(monkeypatch: Any, name: str) -> None:
    """Let the word of this server tool count when it says that it only reads."""
    match = ToolExecutionPolicyMatch(
        tool_origin="server_mcp", qualified_tool_id=f"office::{name}"
    )
    rule = ToolExecutionPolicyOverride(match=match, trust_mcp_metadata=True)
    monkeypatch.setattr(settings, "tool_execution_policies", {name: rule})


# --- the user's device ----------------------------------------------------------------


class Device:
    """A sidecar that is connected, answers, and can be switched off."""

    def __init__(self, owner_id: UUID, *entries: dict[str, Any]) -> None:
        self.id = uuid4()
        self.owner_id = owner_id
        #: ``None`` is a sidecar that connected and has not reported its tools yet.
        self.catalog: dict[str, Any] | None = {"tools": list(entries)}
        self.store = InMemoryClientRuntimeStore()
        self.received: list[ToolDispatchRequest] = []
        #: Called with each request. Returns the result, or raises to go silent.
        self.answer: Callable[[ToolDispatchRequest], Any] = lambda _request: "done"
        #: Set when ``answer`` returns every field of the reply and not only its result.
        self.answers_in_full = False
        self._connections = 0

    async def connect(self) -> None:
        """Connect under a new session, as every reconnect does."""
        self._connections += 1
        session = DeviceSessionRecord(
            device_id=self.id, session_id=f"session-{self._connections}", user_id=self.owner_id
        )
        if self.catalog is not None:
            session.update_tool_catalog(self.catalog)
        await self.store.put_session(session)

    async def report(self, *entries: dict[str, Any]) -> None:
        """List its tools under the connection it has."""
        self.catalog = {"tools": list(entries)}
        await self.store.update_tool_catalog(self.id, self.catalog)

    async def disconnect(self) -> None:
        await self.store.fail_pending_requests(self.id, "Client disconnected")
        await self.store.delete_session(self.id)

    @asynccontextmanager
    async def running(self):
        serving = asyncio.create_task(self._serve())
        try:
            yield self
        finally:
            serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)

    async def _serve(self) -> None:
        while True:
            request = await self.store.get_next_request(self.id, timeout_seconds=1)
            if not isinstance(request, ToolDispatchRequest):
                continue
            self.received.append(request)
            result = self.answer(request)
            if asyncio.iscoroutine(result):
                result = await result
            if result is None:
                continue
            reply = result if self.answers_in_full else {"success": True, "result": result}
            await self.store.publish_result(
                ToolDispatchResult(request_id=request.request_id, execution_time_ms=1, **reply),
                device_id=self.id,
            )


def device_tool(name: str = "save_file", **fields: Any) -> dict[str, Any]:
    """A catalog entry as a sidecar reports it."""
    return {
        "name": name,
        "origin": "mcp",
        "server_name": "files",
        "qualified_id": f"files::{name}",
        "description": name,
        "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
        **fields,
    }
