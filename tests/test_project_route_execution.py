"""Synchronous project service calls must not run on the HTTP event loop."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.projects import router
from app.core.auth import get_current_user_id
from app.repositories.utils.pagination import Paginator


def test_project_list_service_runs_outside_event_loop():
    running_loop = []

    def list_projects(*_args, **_kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            running_loop.append(False)
        else:
            running_loop.append(True)
        return Paginator.create([], 0, 1, 10)

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user_id] = uuid4
    route = next(route for route in router.routes if route.path == "/projects")
    dependency = next(
        dep.call for dep in route.dependant.dependencies if dep.name == "project_service"
    )
    app.dependency_overrides[dependency] = lambda: SimpleNamespace(list_projects=list_projects)
    with TestClient(app) as client:
        response = client.get("/projects")
    assert response.status_code == 200
    assert running_loop == [False], "project database work blocks the HTTP event loop"


# ----------------------------------------------------------------------
# project scope at the workflow's route node
#
# A project reaches a turn two ways: its default custom agents are copied into
# the conversation's attached agents, and its instructions are composed into
# the persona Chat itself receives. Only the first is a routing decision.
# ----------------------------------------------------------------------


def _route_runtime(custom_agents):
    from app.ai.workflow.inventory import build_routing_inventory
    from app.ai.workflow.runtime_context import TurnEntryFacts, WorkflowRuntimeContext

    class _Router:
        calls = 0

        async def route(self, *_args, **_kwargs):
            from app.ai.workflow.contracts import RoutingDecision

            self.calls += 1
            return RoutingDecision(agent_id="custom_agent:analyst", confidence=0.7, reason="r")

    async def _context(_state, _inventory):
        return SimpleNamespace(message="", inventory_version=_inventory.version)

    router = _Router()
    context = WorkflowRuntimeContext(
        routing_service=router,
        inventory=build_routing_inventory(
            base_agent_ids=["chat_agent", "search_agent"], custom_agents=custom_agents
        ),
        entry_facts=TurnEntryFacts(
            has_documents=False, has_active_canvas=False, chat_web_research=True
        ),
    )
    context.build_routing_context = _context
    return router, SimpleNamespace(context=context)


def _project_turn(persona: str | None) -> dict:
    from langchain_core.messages import HumanMessage

    return {"messages": [HumanMessage(content="Draft the weekly summary.")], "persona": persona}


async def test_a_project_default_agent_keeps_the_turn_on_the_router():
    from app.ai.workflow.graph_builder import make_route_node

    router, runtime = _route_runtime(
        {"custom_agent:analyst": {"name": "Analyst", "description": "project default"}}
    )

    command = await make_route_node()(_project_turn("Project: weekly reports."), runtime)

    assert router.calls == 1
    assert command.goto == "custom_agent"


async def test_project_instructions_alone_leave_no_routing_decision_open():
    """Instructions are prompt text Chat reads, not a server-side route."""
    from app.ai.workflow.graph_builder import make_route_node

    router, runtime = _route_runtime({})

    command = await make_route_node()(_project_turn("Project: weekly reports."), runtime)

    assert router.calls == 0
    assert command.goto == "chat_agent"
