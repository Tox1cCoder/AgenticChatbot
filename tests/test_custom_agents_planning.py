"""Canonical outer-topology coverage for custom Planning workers."""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.ai.workflow.contracts import WorkerResult
from app.ai.workflow.inventory import AgentDescriptor, RoutingInventory
from app.ai.workflow.planning_execution import (
    InvalidPlanningDispatch,
    PlanningLimits,
    PlanningWorkerRuntime,
    WorkerTask,
    validate_dispatch_call,
)


def _limits() -> PlanningLimits:
    return PlanningLimits(
        max_tasks=2,
        max_concurrency=2,
        max_dispatch_waves=2,
        objective_max_chars=4000,
        parent_context_max_chars=12000,
    )


def _task(agent_id: str) -> WorkerTask:
    return WorkerTask(
        dispatch_id="dispatch-1",
        task_id="worker-1",
        position=0,
        objective="analyze the scoped data",
        agent_id=agent_id,
    )


def test_outer_validator_accepts_attached_custom_worker_and_rejects_planning():
    custom_id = f"custom_agent:{uuid4()}"
    inventory = RoutingInventory.from_descriptors(
        [
            AgentDescriptor(agent_id="chat_agent", display_name="Chat", kind="base"),
            AgentDescriptor(agent_id=custom_id, display_name="Data Analyst", kind="custom"),
        ]
    )
    dispatch = validate_dispatch_call(
        tool_call={
            "id": "control-1",
            "name": "dispatch_subagents",
            "args": {
                "tasks": [
                    {"task_id": "worker-1", "objective": "analyze", "agent_id": custom_id}
                ]
            },
        },
        state={},
        inventory=inventory,
        limits=_limits(),
        resolve_allowed_tools=lambda _agent, _state: (),
    )

    assert dispatch.tasks[0].agent_id == custom_id
    with pytest.raises(InvalidPlanningDispatch, match="recursive_planning"):
        validate_dispatch_call(
            tool_call={
                "id": "control-2",
                "name": "dispatch_subagents",
                "args": {
                    "tasks": [
                        {
                            "task_id": "recursive",
                            "objective": "recurse",
                            "agent_id": "planning_agent",
                        }
                    ]
                },
            },
            state={},
            inventory=inventory,
            limits=_limits(),
            resolve_allowed_tools=lambda _agent, _state: (),
        )


@pytest.mark.asyncio
async def test_custom_worker_definition_is_request_scoped_not_registered_globally():
    custom_id = f"custom_agent:{uuid4()}"
    definition = object()

    class Factory:
        def __init__(self) -> None:
            self.registry = {"chat_agent": object()}
            self.calls: list[tuple[object, str]] = []

        async def invoke_worker(self, request, *, task_id, definition_override=None):
            self.calls.append((definition_override, task_id))
            return WorkerResult(
                dispatch_id="untrusted",
                task_id="untrusted",
                position=99,
                agent_id="untrusted",
                status="completed",
                content="done",
            )

    def resolve_definition(task, state):
        if (
            task.agent_id == custom_id
            and state["custom_agents"][custom_id]["name"] == "Data Analyst"
        ):
            return definition
        return None

    factory = Factory()
    runtime = PlanningWorkerRuntime(
        specialist_factory=factory,
        rag_execution_graph=object(),
        custom_definition_resolver=resolve_definition,
    )

    result = await runtime.run(
        _task(custom_id),
        {"custom_agents": {custom_id: {"name": "Data Analyst"}}},
    )

    assert factory.calls == [(definition, "worker-1")]
    assert set(factory.registry) == {"chat_agent"}
    assert result.dispatch_id == "dispatch-1"
    assert result.position == 0
    assert result.agent_id == custom_id
