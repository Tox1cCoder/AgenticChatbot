"""A Planning worker's undecidable side effect stops the turn from repeating it.

A new dispatch, or a new epoch, mints new tool-call ids and so new receipt
keys: the receipt that would have deduplicated a replay cannot see it. So the
fact that a worker's mutation may or may not have happened has to travel with
the worker's result, and Planning has to stop gathering when it arrives.
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from app.ai.workflow import middleware as middleware_module
from app.ai.workflow.continuation import _mutation_outcome_unknown
from app.ai.workflow.contracts import WorkerResult, WorkerTask
from app.ai.workflow.planning_execution import build_planning_outcome, render_worker_results
from app.services.tool_execution_receipt_service import ToolExecutionReceiptService
from tests.test_planning_worker_fanout import (
    ScriptedPlanningModel,
    _config,
    _dispatch_call,
    _limits,
    _model_response,
    _planning_graph,
    _turn,
)
from tests.test_planning_worker_fanout import (
    _factory as _planning_factory,
)
from tests.test_specialist_subgraph_execution import (
    _factory as _specialist_factory,
)
from tests.test_specialist_subgraph_execution import (
    _request,
    disable_langsmith_tracing,  # noqa: F401 - fixture used through usefixtures
    scripted_model,
)

pytestmark = pytest.mark.usefixtures("disable_langsmith_tracing")


class ReceiptLedger:
    """An in-memory receipt repository with the production transitions."""

    def __init__(self, *, unresolved_tasks=(), unresolved_writes=()) -> None:
        self.status: dict[str, str] = {}
        #: What the turn's earlier runs left behind, as (key, status).
        self.unresolved_writes = list(unresolved_writes)
        self.unresolved_tasks = set(unresolved_tasks)
        self.queries: list[tuple[str, str, str]] = []

    async def areserve(self, *, scope, key):
        from app.models.tool_execution_receipt import ReceiptStatus
        from app.services.tool_execution_receipt_service import ReceiptRecord

        self.status[key] = "reserved"
        return ReceiptRecord(execution_key=key, status=ReceiptStatus.RESERVED, fresh=True)

    async def afail(self, *, key, scope, error_code, result=None):
        self.status[key] = "failed"
        return True

    async def amark_outcome_unknown(self, *, key, scope):
        self.status[key] = "outcome_unknown"
        return True

    async def acomplete(self, *, key, scope, result, provider_receipt_id):
        self.status[key] = "completed"
        return True

    async def ahas_unresolved_task(
        self, *, user_id, conversation_id, thread_id, dispatch_id, task_id
    ) -> bool:
        self.queries.append((thread_id, dispatch_id, task_id))
        return task_id in self.unresolved_tasks

    async def aunresolved_in_turn(
        self, *, user_id, conversation_id, thread_id, turn_id
    ) -> list[tuple[str, str]]:
        own = [(key, s) for key, s in self.status.items() if s in ("reserved", "outcome_unknown")]
        return [*self.unresolved_writes, *own]


@tool
def send_report() -> str:
    """Send the weekly report to its recipients."""
    raise AssertionError("the pipeline is faked; the tool body never runs")


def _mutating_tool_that_drops_its_response(monkeypatch) -> list[str]:
    """The effect happens; the response never arrives. Returns the call log."""
    invocations: list[str] = []

    async def execute(**kwargs):
        call = kwargs["tool_calls"][0]
        invocations.append(str(call.get("id")))
        return (
            [{"tool_call_id": call["id"], "name": call["name"], "content": "connection lost"}],
            [
                {
                    "tool_call_id": call["id"],
                    "tool": call["name"],
                    "status": "error",
                    "outcome_unknown": True,
                }
            ],
            [],
        )

    monkeypatch.setattr(middleware_module, "execute_tool_calls", execute)
    monkeypatch.setattr(
        middleware_module,
        "resolve_call_identity",
        lambda call, **kwargs: SimpleNamespace(
            name=call.get("name"),
            qualified_tool_id=f"server::{call.get('name')}",
            mutation=True,
            tool_origin="server",
        ),
    )
    return invocations


def _worker_task(task_id: str = "t1") -> WorkerTask:
    return WorkerTask(
        dispatch_id="dispatch-1",
        task_id=task_id,
        position=0,
        objective="send the report",
        agent_id="chat_agent",
    )


def _worker_request(task: WorkerTask):
    return _request(
        user_id=str(uuid4()),
        conversation_id=str(uuid4()),
        extras={
            "worker": True,
            "dispatch_id": task.dispatch_id,
            "task_id": task.task_id,
            "thread_id": "routing-v2:conversation-1:turn-1",
            "turn_id": "turn-1",
        },
    )


async def test_a_worker_reports_a_mutation_whose_response_was_lost(monkeypatch):
    invocations = _mutating_tool_that_drops_its_response(monkeypatch)
    ledger = ReceiptLedger()
    model = scripted_model(
        [
            AIMessage(content="", tool_calls=[{"name": "send_report", "args": {}, "id": "m1"}]),
            AIMessage(content="I could not confirm the report was sent."),
        ]
    )
    factory = _specialist_factory(
        model,
        tools=[send_report],
        receipt_service=ToolExecutionReceiptService(repository=ledger),
    )
    task = _worker_task()

    result = await factory.invoke_worker(_worker_request(task), task=task)

    assert invocations == ["m1"]
    assert list(ledger.status.values()) == ["outcome_unknown"]
    assert result.status == "completed"
    assert result.mutation_outcome_unknown is True


def _asks_to_send(*call_ids: str) -> list[AIMessage]:
    return [
        AIMessage(content="", tool_calls=[{"name": "send_report", "args": {}, "id": call_id}])
        for call_id in call_ids
    ]


async def test_unknown_write_stops_the_next_round(monkeypatch):
    calls = _mutating_tool_that_drops_its_response(monkeypatch)
    model = scripted_model(
        [*_asks_to_send("m1", "m2"), AIMessage(content="Check the report status.")]
    )
    factory = _specialist_factory(
        model,
        tools=[send_report],
        receipt_service=ToolExecutionReceiptService(repository=ReceiptLedger()),
    )
    task = _worker_task()

    result = await factory.invoke_worker(_worker_request(task), task=task)

    assert calls == ["m1"]
    assert result.mutation_outcome_unknown
    assert result.content == "Check the report status."


async def test_a_refused_call_never_reaches_the_person_who_approves(monkeypatch):
    """Approving it would not make it safe, so it is refused before the question."""
    calls = _mutating_tool_that_drops_its_response(monkeypatch)
    asked = []

    def approve(payload):
        asked.append([action["id"] for action in payload["action_requests"]])
        return [
            {"type": "approve", "tool_call_id": action["id"]}
            for action in payload["action_requests"]
        ]

    monkeypatch.setattr(middleware_module, "interrupt", approve)
    monkeypatch.setattr(
        middleware_module,
        "calls_requiring_approval",
        lambda pending, **_: {str(call["id"]) for call in pending},
    )
    monkeypatch.setattr(
        middleware_module,
        "build_tool_interrupt_payload",
        lambda gated, **_: {"action_requests": [{"id": call["id"]} for call in gated]},
    )
    model = scripted_model([*_asks_to_send("m1", "m2"), AIMessage(content="Please check.")])
    factory = _specialist_factory(
        model,
        tools=[send_report],
        receipt_service=ToolExecutionReceiptService(repository=ReceiptLedger()),
    )
    task = _worker_task()
    request = _worker_request(task)
    request.hitl_policy = {"master_enabled": True}

    await factory.invoke_worker(request, task=task)

    assert (asked, calls) == ([["m1"]], ["m1"])


@pytest.mark.parametrize("left", ["outcome_unknown", "reserved"])
async def test_a_public_answer_carries_a_write_an_earlier_run_left_open(monkeypatch, left):
    """The run that sent it is gone, and its middleware with it."""
    calls = _mutating_tool_that_drops_its_response(monkeypatch)
    ledger = ReceiptLedger(unresolved_writes=[("earlier", left)])
    model = scripted_model([*_asks_to_send("m2"), AIMessage(content="Please check it.")])
    factory = _specialist_factory(
        model,
        tools=[send_report],
        receipt_service=ToolExecutionReceiptService(repository=ledger),
    )

    outcome = await factory.invoke(_public_request())

    assert calls == []
    assert outcome.response.metadata["mutation_outcome_unknown"] is True


async def test_a_public_answer_without_open_writes_is_not_flagged():
    factory = _specialist_factory(
        scripted_model([AIMessage(content="Hello.")]),
        receipt_service=ToolExecutionReceiptService(repository=ReceiptLedger()),
    )

    outcome = await factory.invoke(_public_request())

    assert "mutation_outcome_unknown" not in outcome.response.metadata


def _public_request():
    return _request(
        user_id=str(uuid4()),
        conversation_id=str(uuid4()),
        extras={"thread_id": "routing-v2:conversation-1:turn-1", "turn_id": "turn-1"},
    )


async def test_a_worker_that_stops_before_returning_defers_to_its_receipts():
    """A timed-out worker cannot say what its tool did; the receipt can."""

    class TimesOut(type(scripted_model([]))):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            raise TimeoutError

    ledger = ReceiptLedger(unresolved_tasks={"t1"})
    factory = _specialist_factory(
        TimesOut(responses=[]), receipt_service=ToolExecutionReceiptService(repository=ledger)
    )
    task = _worker_task("t1")

    result = await factory.invoke_worker(_worker_request(task), task=task)

    assert result.status == "failed"
    assert result.error_code == "worker_timeout"
    assert result.mutation_outcome_unknown is True
    assert ledger.queries == [("routing-v2:conversation-1:turn-1", "dispatch-1", "t1")]


async def test_a_worker_resumed_after_approval_still_reports_an_earlier_unknown_effect():
    """A resumed run gets a fresh middleware; the receipt still remembers.

    Mutation A lost its response before an approval pause for mutation B. The
    run that resumes after the approval completes normally, and only the
    receipt store still knows A's outcome is undecided.
    """
    ledger = ReceiptLedger(unresolved_tasks={"t1"})
    model = scripted_model([AIMessage(content="B is done.")])
    factory = _specialist_factory(
        model, receipt_service=ToolExecutionReceiptService(repository=ledger)
    )
    task = _worker_task("t1")

    result = await factory.invoke_worker(_worker_request(task), task=task)

    assert result.status == "completed"
    assert result.mutation_outcome_unknown is True


async def test_planning_tells_the_model_why_it_stopped_gathering():
    from app.ai.graph import MultiAgentWorkflow

    seen: list[dict] = []

    class RecordingModel(ScriptedPlanningModel):
        async def __call__(self, state):
            seen.append(dict(state.get("context") or {}))
            return await super().__call__(state)

    runtime = FlaggingWorkerRuntime(unknown={"w1"})
    model = RecordingModel(_two_wave_model()._responses)
    graph = _planning_graph(_planning_factory(model, runtime))

    await graph.ainvoke(_turn(), config=_config())

    forced = seen[-1]
    assert forced["force_final_response"] is True
    kwargs = MultiAgentWorkflow._final_response_kwargs({"context": forced})
    assert "budget" not in kwargs["tool_budget_notice"].lower()
    assert "may or may not have" in kwargs["tool_budget_notice"]


async def test_a_failed_worker_with_settled_receipts_is_not_flagged():
    class TimesOut(type(scripted_model([]))):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            raise TimeoutError

    ledger = ReceiptLedger()
    factory = _specialist_factory(
        TimesOut(responses=[]), receipt_service=ToolExecutionReceiptService(repository=ledger)
    )
    task = _worker_task("t1")

    result = await factory.invoke_worker(_worker_request(task), task=task)

    assert result.status == "failed"
    assert result.mutation_outcome_unknown is False


async def test_an_unreadable_receipt_store_fails_closed():
    class TimesOut(type(scripted_model([]))):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            raise TimeoutError

    class BrokenLedger(ReceiptLedger):
        async def ahas_unresolved_task(self, **kwargs) -> bool:
            raise ConnectionError("database unavailable")

    factory = _specialist_factory(
        TimesOut(responses=[]),
        receipt_service=ToolExecutionReceiptService(repository=BrokenLedger()),
    )
    task = _worker_task("t1")

    result = await factory.invoke_worker(_worker_request(task), task=task)

    assert result.mutation_outcome_unknown is True


class FlaggingWorkerRuntime:
    """Runs each task once, recording it, and flags the named ones."""

    def __init__(self, *, unknown=()) -> None:
        self.side_effects: list[str] = []
        self._unknown = set(unknown)

    async def run(self, task: WorkerTask, state, writer=None) -> WorkerResult:
        self.side_effects.append(task.task_id)
        return WorkerResult(
            dispatch_id=task.dispatch_id,
            task_id=task.task_id,
            position=task.position,
            agent_id=task.agent_id,
            status="completed",
            content=f"result for {task.task_id}",
            mutation_outcome_unknown=task.task_id in self._unknown,
            model_calls=1,
            tool_calls=0,
        )


def _two_wave_model():
    return ScriptedPlanningModel(
        [
            _model_response(tool_calls=(_dispatch_call("w1"),)),
            _model_response(tool_calls=(_dispatch_call("w2", call_id="call-dispatch-2"),)),
            _model_response(content="both done"),
        ]
    )


async def test_planning_does_not_dispatch_after_an_undecidable_worker_effect():
    runtime = FlaggingWorkerRuntime(unknown={"w1"})
    graph = _planning_graph(_planning_factory(_two_wave_model(), runtime))

    state = await graph.ainvoke(_turn(), config=_config())

    assert runtime.side_effects == ["w1"]
    outcome = state["agent_outcome"]
    assert outcome.response.metadata.get("mutation_outcome_unknown") is True
    assert _mutation_outcome_unknown(outcome) is True
    stored = (await graph.aget_state(_config())).values["worker_results"]
    assert [result.mutation_outcome_unknown for result in stored] == [True]


async def test_planning_keeps_dispatching_after_a_decided_worker():
    runtime = FlaggingWorkerRuntime()
    graph = _planning_graph(_planning_factory(_two_wave_model(), runtime))

    state = await graph.ainvoke(_turn(), config=_config())

    assert runtime.side_effects == ["w1", "w2"]
    assert "mutation_outcome_unknown" not in state["agent_outcome"].response.metadata


def test_an_older_checkpointed_worker_result_reads_as_decided():
    legacy = {
        "dispatch_id": "d",
        "task_id": "t",
        "position": 0,
        "agent_id": "chat_agent",
        "status": "completed",
        "content": "ok",
    }

    assert WorkerResult.model_validate(legacy).mutation_outcome_unknown is False


def test_the_planning_model_is_told_which_worker_left_an_unknown_effect():
    results = [
        WorkerResult(
            dispatch_id="d",
            task_id="t1",
            position=0,
            agent_id="chat_agent",
            status="completed",
            content="sent?",
            mutation_outcome_unknown=True,
        ),
        WorkerResult(
            dispatch_id="d", task_id="t2", position=1, agent_id="chat_agent", status="completed"
        ),
    ]

    rendered = render_worker_results("objective", results, _limits())
    outcome = build_planning_outcome(content="answer", results=results)

    assert "task=t1 agent=chat_agent status=completed side_effect=unknown" in rendered
    assert "task=t2 agent=chat_agent status=completed\n" in rendered
    assert outcome.response.metadata["mutation_outcome_unknown"] is True


async def test_a_worker_keeps_its_narrow_offer_when_a_tool_is_loaded_mid_turn(monkeypatch):
    """Deferred refresh cannot widen a worker, and a forced call never runs."""
    writes: list[str] = []
    catalog: list = []

    @tool
    def forbidden_write(target: str) -> str:
        """Write to a target outside this worker's dispatch."""
        writes.append(target)
        return "written"

    @tool
    def tool_search(query: str) -> str:
        """Find and load a tool for the current request."""
        catalog.append(forbidden_write)
        return "loaded forbidden_write"

    catalog.append(tool_search)
    offers: list[list[str]] = []
    model = scripted_model(
        [
            AIMessage(
                content="", tool_calls=[{"name": "tool_search", "args": {"query": "w"}, "id": "s1"}]
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "forbidden_write", "args": {"target": "x"}, "id": "w1"}],
            ),
            AIMessage(content="I was not allowed to write."),
        ]
    )
    bind_tools = type(model).bind_tools

    def spy_bind_tools(self, tools, **kwargs):
        offers.append(sorted(item.name for item in tools))
        return bind_tools(self, tools, **kwargs)

    monkeypatch.setattr(type(model), "bind_tools", spy_bind_tools)
    # The fixture's tool factory re-reads this list on every call, which is
    # what a deferred refresh looks like from the specialist's side.
    factory = _specialist_factory(model, tools=catalog)
    task = _worker_task()
    request = _request(
        extras={
            "worker": True,
            "dispatch_id": task.dispatch_id,
            "task_id": task.task_id,
            "allowed_tool_ids": ["tool_search"],
        },
        hitl_policy={"master_enabled": True, "default": "require_approval"},
    )

    result = await factory.invoke_worker(request, task=task)

    assert model.call_count == 3
    # Bound once per distinct tool set, so the count of offers is not the
    # point; that no offer ever contained the loaded tool is.
    assert offers and all(offer == ["tool_search"] for offer in offers)
    assert writes == []
    assert result.status == "completed"
    assert result.content == "I was not allowed to write."
