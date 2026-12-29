"""Worker processes running real background turns, with a scripted model.

Everything between the claim and the commit is the production code: the runner,
the executor, the guarded saver, LangGraph with real Planning nodes, and
PostgreSQL. Doubles stand where the model, its tools and the user are.

A :class:`WorkerDouble` holds whatever one process holds in memory. Making a
second one is what a restart looks like: only the database is left.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from psycopg_pool import AsyncConnectionPool

from app.ai.checkpoint import _build_checkpoint_serializer
from app.ai.graph import MultiAgentWorkflow
from app.ai.lease_guarded_saver import LeaseGuardedSaver
from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole
from app.ai.workflow.planning_execution import PlanningLimits, PlanningNodeFactory
from app.ai.workflow.state import WorkflowState
from app.repositories.hitl_interrupt import HITLInterruptRepository
from app.repositories.task_plan import TaskPlanRepository
from app.repositories.tool_execution_receipt import ToolExecutionReceiptRepository
from app.repositories.web_image_reference import WebImageReferenceRepository
from app.services.ai_service import AIService
from app.services.background_runner import BackgroundRunner
from app.services.background_turn import BackgroundTurnExecutor
from app.services.generation_registry import GenerationRegistry
from app.services.message_service import MessageService
from app.services.task_plan_service import TaskPlanService
from app.services.tool_execution_receipt_service import ToolExecutionReceiptService
from tests.durable_chat_support import DurableChat
from tests.integration.test_planning_worker_resume_postgres import (
    RecordingWorkerRuntime,
    ScriptedPlanningModel,
    _dispatch_call,
    _inventory,
    _model_response,
    _noop_todo_actions,
)


class Crash(BaseException):
    """The process dies here. Not an ``Exception``: no handler gets to react."""


@dataclass
class Script:
    """What the model and the workers do, and a record of what they did."""

    answer: str = "Both pieces are done."
    metadata: dict[str, Any] = field(default_factory=dict)
    #: Workers that ask for approval.
    ask_for: set[str] = field(default_factory=set)
    #: Called with the name of each step before it runs. May raise.
    before: Callable[[str], Any] = lambda _step: None
    #: When set, the turn runs out of budget with this text.
    partial: dict[str, Any] | None = None
    #: And again after each Continue, with these.
    partials: list[dict[str, Any]] = field(default_factory=list)

    asked: list[str] = field(default_factory=list)
    worked: list[str] = field(default_factory=list)
    #: What each budget pause was answered with.
    resumed: list[Any] = field(default_factory=list)
    answered: int = 0


class _Workers(RecordingWorkerRuntime):
    def __init__(self, script: Script) -> None:
        super().__init__(script.worked, pause_task_ids=script.ask_for)
        self._script = script

    async def run(self, task, state, writer=None):
        await _maybe(self._script.before(task.task_id))
        return await super().run(task, state, writer)


async def _maybe(value: Any) -> None:
    if value is not None:
        await value


def _turn_graph(script: Script, saver: Any, **_: Any) -> Any:
    """Planning's own nodes, then an answer. One dispatch of two workers."""
    model = ScriptedPlanningModel(
        [
            _model_response(tool_calls=(_dispatch_call("w1", "w2"),)),
            _model_response(content="both pieces are done"),
        ]
    )

    async def call_model(state):
        script.asked.append(str(state["messages"][0].content))
        await _maybe(script.before("model"))
        return await model(state)

    async def validate_output(state):
        for partial in [script.partial, *script.partials]:
            if partial is not None:
                answer = interrupt({"type": "execution_budget_exhausted", **partial})
                script.resumed.append(answer)
        return {}

    async def finalize(state):
        await _maybe(script.before("finalize"))
        script.answered += 1
        return {
            "response": AgentResponse(
                agent_type=AgentType.PLANNING,
                agent_id="planning_agent",
                message=AgentMessage(role=MessageRole.ASSISTANT, content=script.answer),
                metadata=dict(script.metadata),
            ),
            "execution_phase": "completed",
        }

    factory = PlanningNodeFactory(
        call_model=call_model,
        worker_runtime=_Workers(script),
        limits=PlanningLimits(
            max_tasks=8,
            max_concurrency=4,
            max_dispatch_waves=2,
            objective_max_chars=4000,
            parent_context_max_chars=12000,
        ),
        inventory_for=lambda state: _inventory(),
        resolve_allowed_tools=lambda agent_id, state: (),
        apply_todo_actions=_noop_todo_actions,
    )
    graph = StateGraph(WorkflowState)
    for name, node, _ in factory.descriptors():
        graph.add_node(name, node, destinations=("validate_output", *_names(factory)))
    graph.add_node("validate_output", validate_output)
    graph.add_node("resolve_transition", finalize)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "planning_model")
    graph.add_edge("validate_output", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=saver)


def _names(factory: PlanningNodeFactory) -> tuple[str, ...]:
    return tuple(name for name, _, _ in factory.descriptors())


def _workflow(
    script: Script, saver: Any, chat: DurableChat, graph: Callable[..., Any]
) -> MultiAgentWorkflow:
    """The production workflow object around the scripted graph."""
    workflow = MultiAgentWorkflow.__new__(MultiAgentWorkflow)
    workflow.checkpointer = saver
    workflow.agents = {}
    workflow.history_provider = None
    workflow.routing_service = None
    workflow.routing_context_builder = None
    workflow.chat_image_service = chat.images
    workflow._model_usage_recorder = None
    workflow._receipt_service = ToolExecutionReceiptService(
        repository=ToolExecutionReceiptRepository(
            session_factory=chat.engines.sync, async_session_factory=chat.engines.async_sessions
        )
    )
    workflow.graph = graph(script, saver, receipts=workflow._receipt_service)
    return workflow


@dataclass
class WorkerDouble:
    """One worker process: its services, and a runner to give jobs to."""

    messages: MessageService
    executor: BackgroundTurnExecutor
    runner: BackgroundRunner

    async def run(self, generation_id: UUID) -> str:
        return await self.runner.run(generation_id)


@asynccontextmanager
async def worker(chat: DurableChat, script: Any, graph: Callable[..., Any] = _turn_graph):
    """Start a process and end it. Nothing it knew survives but the database."""
    async with AsyncConnectionPool(
        os.environ["TEST_DATABASE_URL"], min_size=1, max_size=8, open=False
    ) as pool:
        async with pool.connection() as connection:
            await connection.set_autocommit(True)
            await AsyncPostgresSaver(connection).setup()
            await connection.set_autocommit(False)
        saver = LeaseGuardedSaver(pool, serde=_build_checkpoint_serializer())
        yield _worker(chat, script, saver, graph)


def _worker(
    chat: DurableChat, script: Any, saver: Any, graph: Callable[..., Any] = _turn_graph
) -> WorkerDouble:
    sessions = {
        "session_factory": chat.engines.sync,
        "async_session_factory": chat.engines.async_sessions,
    }
    conversations = chat.access.conversation_repository
    ai_service = AIService(
        workflow_runtime=_workflow(script, saver, chat, graph),
        conversation_repository=conversations,
        checkpointer=saver,
    )
    ai_service.generate_conversation_title = AsyncMock(return_value="A generated title")
    messages = MessageService(
        message_repository=chat.messages,
        conversation_validation_utils=chat.access,
        message_validation_utils=None,
        ai_service=ai_service,
        hitl_interrupt_repository=HITLInterruptRepository(chat.engines.sync),
        task_plan_service=TaskPlanService(
            task_plan_repository=TaskPlanRepository(**sessions),
            conversation_validation_utils=chat.access,
            task_plan_validation_utils=None,
            planning_runtime=None,
            conversation_repository=conversations,
        ),
        chat_image_service=chat.images,
        web_image_service=_WebImages(WebImageReferenceRepository(**sessions)),
        background_generation_repository=chat.repository,
    )
    executor = BackgroundTurnExecutor(messages=messages, repository=chat.repository)
    runner = BackgroundRunner(
        repository=chat.repository, execute=executor, registry=GenerationRegistry()
    )
    return WorkerDouble(messages=messages, executor=executor, runner=runner)


class _WebImages:
    """Registration without the network client around it."""

    def __init__(self, repository: WebImageReferenceRepository) -> None:
        self.repository = repository

    async def register(self, *, provider, expected_mime, **identity):
        return await self.repository.acreate(
            {
                **identity,
                "expected_mime": expected_mime,
                "provider": provider,
                "lifecycle_state": "pending",
            }
        )
