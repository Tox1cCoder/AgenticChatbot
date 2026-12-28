"""What a background turn may spend, and who may spend the last of it."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain.agents.middleware.types import ExtendedModelResponse
from langchain_core.messages import AIMessage, HumanMessage

from app.ai.agents.base_agent import BaseAgent
from app.ai.schemas import AgentMessage, AgentResponse, AgentType, MessageRole
from app.ai.workflow.execution_budget import (
    OUT_OF_CALLS_TEXT,
    ExecutionBudgetAccountant,
    ExecutionBudgetLimits,
    ExecutionBudgetState,
    WorkerAllowance,
    split_allowance,
)
from app.ai.workflow.execution_budget_middleware import SoftExecutionBudgetMiddleware
from app.ai.workflow.finalization import _is_continuable
from app.core.config import settings
from app.core.turn_budget import (
    TurnBudgetSpent,
    charge_model_attempt,
    current_turn_budget,
    spending,
    writing_the_answer,
)
from app.schemas.generation import TurnUsage
from app.usage import begin_usage_operation
from tests.test_model_usage_image_generation import (
    FakeProvider,
    _patch_provider,
)
from tests.test_model_usage_image_generation import (
    _agent as _image_agent,
)
from tests.test_model_usage_workflow_instrumentation import (
    FakeLLM,
    _run_invoke,
    gemini_runtime,
    make_agent,
)
from tests.turn_budget_support import Account, usage_recorder

LIMITS = ExecutionBudgetLimits(
    soft_model_calls=10,
    hard_model_calls=12,
    soft_tool_calls=10,
    hard_tool_calls=12,
    total_epochs_per_turn=3,
)


def _accountant(allowance=None, account: Account | None = None, **state):
    return ExecutionBudgetAccountant(
        limits=LIMITS,
        state=ExecutionBudgetState(**state),
        allowance=allowance,
        turn=account.budget if account is not None else None,
    )


# --- dividing a budget ----------------------------------------------------------------


def test_worker_split_reserves_the_parent_answer():
    assert split_allowance(5 - 1, 2) == (2, 2)
    assert split_allowance(1, 2) == (1, 0)


@pytest.mark.parametrize("remaining", [0, 1, 7, 23])
@pytest.mark.parametrize("workers", [1, 2, 3, 8])
def test_a_split_hands_out_exactly_what_there_is(remaining, workers):
    shares = split_allowance(remaining, workers)
    assert sum(shares) == remaining
    assert len(shares) == workers
    assert list(shares) == sorted(shares, reverse=True)
    assert shares[0] - shares[-1] <= 1


@pytest.mark.parametrize(("remaining", "workers"), [(-1, 2), (3, 0), (3, -1)])
def test_a_split_that_makes_no_sense_is_refused(remaining, workers):
    with pytest.raises(ValueError):
        split_allowance(remaining, workers)


def test_a_parent_keeps_one_call_for_its_answer():
    parent = _accountant(account=Account(model_calls=100), model_calls=5, tool_calls=9)
    assert parent.delegable() == WorkerAllowance(model_calls=4, tool_calls=1)


def test_a_parent_can_hand_out_no_more_than_its_turn_has_left():
    parent = _accountant(account=Account(model_calls=4, tool_calls=2))
    assert parent.delegable() == WorkerAllowance(model_calls=3, tool_calls=2)


def test_a_parent_with_nothing_left_hands_out_nothing():
    spent = _accountant(account=Account(model_calls=100), model_calls=10, tool_calls=10)
    assert spent.delegable() == WorkerAllowance(0, 0)
    assert _accountant(account=Account(model_calls=1, tool_calls=0)).delegable() == (
        WorkerAllowance(0, 0)
    )


# --- a worker's share -----------------------------------------------------------------


def test_the_last_call_of_a_share_is_the_workers_answer_and_there_is_no_next():
    worker = _accountant(WorkerAllowance(model_calls=2, tool_calls=5))
    first, last, over = (worker.note_model_call() for _ in range(3))
    assert (first.allowed, first.tools_suppressed) == (True, False)
    assert (last.allowed, last.tools_suppressed) == (True, True)
    assert not over.allowed
    assert worker.state.model_calls == 2


def test_a_worker_with_no_tool_calls_is_refused_its_first():
    worker = _accountant(WorkerAllowance(model_calls=2, tool_calls=0))
    assert not worker.note_tool_call().allowed
    assert worker.state.exhausted_by == "tool_calls"


def test_collected_usage_is_counted_in_the_epoch_and_in_the_turn():
    parent = _accountant(model_calls=1, turn_model_calls=4, turn_tool_calls=2)
    parent.charge_workers(WorkerAllowance(model_calls=3, tool_calls=2))
    state = parent.state
    assert (state.model_calls, state.tool_calls) == (4, 2)
    assert (state.turn_model_calls, state.turn_tool_calls) == (7, 4)


# --- the turn's own budget ------------------------------------------------------------


def test_usage_is_counted_per_epoch_and_for_the_whole_turn():
    usage = TurnUsage(max_model_calls=5, max_tool_calls=5).spend(2, 1).next_epoch().spend(1, 1)
    assert (usage.model_calls, usage.epoch_model_calls) == (3, 1)
    assert (usage.tool_calls, usage.epoch_tool_calls) == (2, 1)
    assert usage.max_model_calls == 5


@pytest.mark.parametrize(
    ("model_calls", "tool_calls", "depleted"),
    [(0, 0, False), (3, 0, False), (4, 0, True), (0, 4, False), (0, 5, True)],
)
def test_a_turn_is_depleted_when_it_could_only_answer_again(model_calls, tool_calls, depleted):
    usage = TurnUsage(
        max_model_calls=5, max_tool_calls=5, model_calls=model_calls, tool_calls=tool_calls
    )
    assert usage.depleted is depleted


async def test_the_last_model_call_is_kept_for_the_answer():
    account = Account(model_calls=2)
    with spending(account.budget):
        await charge_model_attempt()
        with pytest.raises(TurnBudgetSpent):
            await charge_model_attempt()
        with writing_the_answer():
            await charge_model_attempt()
            with pytest.raises(TurnBudgetSpent):
                await charge_model_attempt()
    assert account.usage.model_calls == 2


async def test_an_interactive_turn_is_not_charged():
    assert current_turn_budget() is None
    await charge_model_attempt()


async def test_late_news_of_an_older_charge_does_not_hide_a_newer_one():
    account = Account(model_calls=10)
    older = asyncio.Event()
    charge = account.charge

    async def out_of_order(*amounts):
        result = await charge(*amounts)
        if result[1].model_calls == 1:
            await older.wait()
        return result

    account.budget._charge = out_of_order
    first = asyncio.create_task(account.budget.charge_model_call())
    await asyncio.sleep(0)
    await account.budget.charge_model_call()
    older.set()
    await first
    assert account.budget.usage.model_calls == 2


async def test_two_siblings_cannot_both_have_the_last_tool_call():
    account = Account(model_calls=10, tool_calls=1)
    share = WorkerAllowance(model_calls=3, tool_calls=1)
    decisions = await asyncio.gather(
        *(_accountant(share, account).spend_tool_call() for _ in range(2))
    )
    assert sorted(decision.allowed for decision in decisions) == [False, True]
    assert account.usage.tool_calls == 1


async def test_a_refused_tool_call_is_not_counted_by_the_one_who_lost_it():
    account = Account(model_calls=10, tool_calls=1)
    loser = _accountant(WorkerAllowance(model_calls=3, tool_calls=1), account)
    account.usage = account.usage.spend(0, 1)
    assert not (await loser.spend_tool_call()).allowed
    assert (loser.state.tool_calls, loser.state.turn_tool_calls) == (0, 0)
    assert loser.state.exhausted_by == "tool_calls"


# --- every attempt is charged ---------------------------------------------------------


async def _attempt(recorder, call):
    with begin_usage_operation() as operation:
        return await recorder.record_one_async_attempt(
            call=call, provider="gemini", model="m", operation=operation
        )


@pytest.mark.parametrize("tracking", [True, False])
async def test_each_attempt_is_charged_before_it_is_made(monkeypatch, tracking):
    monkeypatch.setattr(settings, "model_usage_tracking_enabled", tracking)
    account = Account(model_calls=3)
    charged_when_called = []

    async def fails():
        charged_when_called.append(account.usage.model_calls)
        raise ConnectionError("down")

    recorder = usage_recorder()
    with spending(account.budget):
        for _ in range(2):
            with pytest.raises(ConnectionError):
                await _attempt(recorder, fails)
        with pytest.raises(TurnBudgetSpent):
            await _attempt(recorder, fails)
    assert charged_when_called == [1, 2]


async def test_a_picture_is_charged_like_any_other_call():
    account = Account(model_calls=2)
    agent = _image_agent(None)
    with spending(account.budget), _patch_provider(FakeProvider([])):
        await agent._generate_images("a prompt", "a prompt", source_images=None)
        with pytest.raises(TurnBudgetSpent):
            await agent._generate_images("a prompt", "a prompt", source_images=None)
    assert account.usage.model_calls == 1


async def test_a_picture_nobody_can_pay_for_is_not_answered_with_its_prompt(monkeypatch):
    agent = _image_agent(None)

    async def writes_a_prompt(*_args, **_kwargs):
        message = AgentMessage(role=MessageRole.ASSISTANT, content="a cat, oil on canvas")
        return AgentResponse(
            agent_type=AgentType.IMAGE_GENERATOR, agent_id="image_generator_agent", message=message
        )

    monkeypatch.setattr(BaseAgent, "invoke_model_with_history", writes_a_prompt)
    account = Account(model_calls=1)
    with spending(account.budget), pytest.raises(TurnBudgetSpent):
        await agent.invoke_model_with_history([HumanMessage(content="Draw a cat")], [], None)


async def test_an_agent_does_not_apologize_for_a_spent_budget():
    """An apology would be saved as the answer, and the turn would look complete."""
    agent = make_agent(
        recorder=usage_recorder(), fake_llm=FakeLLM([]), runtime_config=gemini_runtime()
    )
    account = Account(model_calls=1)
    with spending(account.budget), pytest.raises(TurnBudgetSpent):
        await _run_invoke(agent, user_id=uuid4(), conversation_id=uuid4(), request_id=uuid4())


# --- a specialist on a budget ---------------------------------------------------------


class _Request(SimpleNamespace):
    def override(self, **changes):
        return _Request(**{**vars(self), **changes})


def _request(**state):
    return _Request(messages=[], tools=[], state=state)


def _text(response) -> str:
    assert isinstance(response, ExtendedModelResponse)
    return response.model_response.result[-1].content


async def test_a_retry_that_finds_one_call_left_is_made_again_as_the_answer():
    account = Account(model_calls=3)
    middleware = SoftExecutionBudgetMiddleware(accountant=_accountant(account=account))
    prompts = []

    async def provider(request):
        # Two attempts at each step, the first of which always fails.
        prompts.append(len(request.messages))
        if not request.messages:
            await charge_model_attempt()
            await charge_model_attempt()
        await charge_model_attempt()
        return AIMessage(content="the answer")

    with spending(account.budget):
        response = await middleware.awrap_model_call(_request(), provider)

    assert _text(response) == "the answer"
    assert prompts == [0, 1]
    assert account.usage.model_calls == 3
    assert middleware.accountant.state.exhausted_by == "model_calls"
    assert not middleware.out_of_calls


async def test_a_turn_with_no_call_left_answers_without_a_provider():
    account = Account(model_calls=1)
    account.budget = type(account.budget)(account.usage.spend(1, 0), account.charge)
    middleware = SoftExecutionBudgetMiddleware(accountant=_accountant(account=account))

    async def never(_request):
        raise AssertionError("no call was left")

    with spending(account.budget):
        response = await middleware.awrap_model_call(_request(), never)
    assert _text(response) == OUT_OF_CALLS_TEXT
    assert middleware.out_of_calls


async def test_a_worker_does_not_take_the_call_kept_for_its_parent():
    account = Account(model_calls=1)
    worker = _accountant(WorkerAllowance(model_calls=2, tool_calls=2), account)
    middleware = SoftExecutionBudgetMiddleware(accountant=worker)

    async def never(_request):
        raise AssertionError("that call is the parent's")

    with spending(account.budget):
        response = await middleware.awrap_model_call(_request(), never)
    assert _text(response) == OUT_OF_CALLS_TEXT
    assert account.usage.model_calls == 0


async def test_a_forced_worker_does_not_take_it_either():
    """Its last call is its own answer, not the turn's."""
    account = Account(model_calls=2)
    worker = _accountant(WorkerAllowance(model_calls=1, tool_calls=2), account)
    middleware = SoftExecutionBudgetMiddleware(accountant=worker)

    async def provider(_request):
        await charge_model_attempt()
        await charge_model_attempt()
        return AIMessage(content="took it")

    with spending(account.budget):
        response = await middleware.awrap_model_call(_request(), provider)
    assert _text(response) == OUT_OF_CALLS_TEXT
    assert account.usage.model_calls == 1


async def test_counts_go_on_where_the_checkpoint_left_them():
    saved = ExecutionBudgetState(model_calls=4, tool_calls=3).model_dump(mode="json")
    middleware = SoftExecutionBudgetMiddleware(accountant=_accountant())

    async def provider(_request):
        return AIMessage(content="ok")

    response = await middleware.awrap_model_call(_request(execution_budget=saved), provider)
    assert middleware.accountant.state.model_calls == 5
    assert response.command.update["execution_budget"]["model_calls"] == 5
    # The state of the next step holds an older snapshot than this process does.
    await middleware.awrap_model_call(_request(execution_budget=saved), provider)
    assert middleware.accountant.state.model_calls == 6


async def test_an_unreadable_saved_budget_does_not_stop_the_turn():
    middleware = SoftExecutionBudgetMiddleware(accountant=_accountant())
    middleware.restore({"execution_budget": {"model_calls": -1}})
    assert middleware.accountant.state.model_calls == 0


# --- going on -------------------------------------------------------------------------


def _exhausted() -> dict:
    budget = ExecutionBudgetState(model_calls=9, exhausted_by="model_calls")
    return {"execution_budget": budget.model_dump(mode="json")}


@pytest.mark.parametrize(("left", "continuable"), [(5, True), (1, False)])
def test_an_epoch_is_offered_only_while_the_turn_can_pay_for_it(left, continuable):
    account = Account(model_calls=left)
    with spending(account.budget):
        assert _is_continuable(_exhausted(), settings) is continuable


def test_an_interactive_turn_is_still_offered_its_next_epoch():
    assert _is_continuable(_exhausted(), settings)
