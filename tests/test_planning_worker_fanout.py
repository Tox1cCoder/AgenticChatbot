"""Production Planning fan-out is owned by the outer workflow graph."""

from __future__ import annotations

from pathlib import Path

import pytest
from langgraph.types import Send

from app.ai.graph import MultiAgentWorkflow
from app.ai.workflow.inventory import AgentDescriptor, RoutingInventory
from app.ai.workflow.planning_execution import (
    InvalidPlanningDispatch,
    PlanningDispatch,
    PlanningLimits,
    WorkerTask,
    create_dispatch_subagents_schema_tool,
    validate_dispatch_call,
)


def _task(task_id: str, position: int) -> WorkerTask:
    return WorkerTask(
        dispatch_id="dispatch-1",
        task_id=task_id,
        position=position,
        objective=f"do {task_id}",
        agent_id="chat_agent",
    )


def _inventory() -> RoutingInventory:
    return RoutingInventory.from_descriptors(
        [AgentDescriptor(agent_id="chat_agent", display_name="Chat", kind="base")]
    )


def _limits() -> PlanningLimits:
    return PlanningLimits(
        max_tasks=2,
        max_concurrency=2,
        max_dispatch_waves=2,
        objective_max_chars=4000,
        parent_context_max_chars=12000,
    )


def test_outer_workflow_creates_one_send_per_validated_task_without_truncation():
    workflow = MultiAgentWorkflow.__new__(MultiAgentWorkflow)
    dispatch = PlanningDispatch(
        dispatch_id="dispatch-1",
        tool_call_id="control-1",
        wave=1,
        tasks=(_task("one", 0), _task("two", 1)),
    )

    sends = workflow._dispatch_planning_workers(
        {
            "planning_dispatch": dispatch,
            "conversation_id": "conversation-1",
            "user_id": "user-1",
            "device_id": "device-1",
            "persona": "helpful",
            "attachments": [{"attachment_id": "attachment-1"}],
            "context": {"hitl_policy": {"master_enabled": True}},
            "custom_agents": {"custom-1": {"name": "Scoped worker"}},
        }
    )

    assert all(isinstance(send, Send) for send in sends)
    assert [send.node for send in sends] == ["planning_worker", "planning_worker"]
    assert [send.arg["planning_worker_task"].task_id for send in sends] == ["one", "two"]
    for send in sends:
        assert send.arg["conversation_id"] == "conversation-1"
        assert send.arg["user_id"] == "user-1"
        assert send.arg["device_id"] == "device-1"
        assert send.arg["persona"] == "helpful"
        assert send.arg["attachments"] == [{"attachment_id": "attachment-1"}]
        assert send.arg["context"] == {"hitl_policy": {"master_enabled": True}}
        assert send.arg["custom_agents"] == {"custom-1": {"name": "Scoped worker"}}


def test_invalid_dispatch_creates_no_outer_worker_sends():
    with pytest.raises(InvalidPlanningDispatch, match="max_tasks_exceeded"):
        validate_dispatch_call(
            tool_call={
                "id": "control-1",
                "name": "dispatch_subagents",
                "args": {
                    "tasks": [
                        {"task_id": "one", "objective": "a", "agent_id": "chat_agent"},
                        {"task_id": "two", "objective": "b", "agent_id": "chat_agent"},
                        {"task_id": "three", "objective": "c", "agent_id": "chat_agent"},
                    ]
                },
            },
            state={},
            inventory=_inventory(),
            limits=_limits(),
            resolve_allowed_tools=lambda _agent, _state: (),
        )


def test_dispatch_tool_is_schema_only_and_has_no_executable_compatibility_path():
    tool = create_dispatch_subagents_schema_tool()

    with pytest.raises(RuntimeError, match="graph control"):
        tool.invoke({"tasks": [{"task_id": "one", "objective": "a", "agent_id": "chat_agent"}]})


def test_live_planning_loop_does_not_import_the_legacy_dispatcher():
    source = Path("app/ai/workflow/planning_loop.py").read_text(encoding="utf-8")
    assert "PlanningSubagentDispatcher" not in source
    assert "create_dispatch_subagents_tool" not in source
