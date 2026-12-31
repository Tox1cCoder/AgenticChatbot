"""A background turn spends one budget, whoever runs it and however often.

The counts that decide are in PostgreSQL. Workers crash, pause for a person and
start again here, through the production runner and middleware, and the row is read
afterwards: every attempt is on it, none twice, and never more than was allowed.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage

from app.ai.research_budget import get_research_budget, reset_research_budget
from app.core.config import settings
from app.core.turn_budget import charge_model_attempt
from app.models.enums import MessageRole
from app.models.generation import Generation, GenerationStatus, GenerationWork
from app.repositories.background_lease import LeaseLost
from app.schemas.generation import TurnUsage
from app.services.generation_control_service import ContinuationUnavailable
from tests.background_command_support import continue_, resume
from tests.background_effects_support import (
    Specialist,
    approval_for,
    calls,
    server_tool,
    specialist_graph,
    trusted_read,
)
from tests.background_turn_support import Crash, Script, worker
from tests.durable_chat_support import DurableChat, durable_chat, open_engines

pytestmark = pytest.mark.selector_event_loop

DONE = AIMessage(content="It is done.")
LOOK = calls(("look_up", {"text": "x"}, "call-1"))


@pytest.fixture(scope="module")
def engines():
    with open_engines() as opened:
        yield opened


@pytest.fixture()
def chat(engines, tmp_path):
    with durable_chat(engines, tmp_path) as opened:
        yield opened


@pytest.fixture(autouse=True)
def quiet_world(monkeypatch):
    async def suggest(**_):
        return []

    async def no_manager():
        return None

    monkeypatch.setattr("app.services.message_service.generate_follow_up_suggestions", suggest)
    monkeypatch.setattr("app.ai.mcp_registry.get_global_mcp_manager", no_manager)
    monkeypatch.setattr(settings, "enable_client_runtime_bridge", False)


@pytest.fixture(autouse=True)
def looking_up_is_a_read(monkeypatch):
    trusted_read(monkeypatch, "look_up")


@pytest.fixture()
def allow(monkeypatch):
    def limits(model_calls: int, tool_calls: int = 20) -> None:
        monkeypatch.setattr(settings, "generation_soft_model_calls_per_epoch", model_calls)
        monkeypatch.setattr(settings, "generation_soft_tool_calls_per_epoch", tool_calls)

    return limits


async def _accepted(chat: DurableChat) -> UUID:
    snapshot = await chat.service().submit(user_id=chat.owner_id, request=chat.submission())
    return snapshot.generation_id


async def _run(chat, generation_id, script, graph=specialist_graph) -> str:
    async with worker(chat, script, graph) as process:
        return await process.run(generation_id)


async def _crash(chat, generation_id, script) -> None:
    with pytest.raises(BaseException) as died:
        await _run(chat, generation_id, script)
    assert died.group_contains(Crash)
    past = chat.database_now() - timedelta(seconds=1)
    chat.set(GenerationWork, generation_id, lease_expires_at=past, next_dispatch_at=past)


def _usage(chat: DurableChat, generation_id: UUID) -> TurnUsage:
    return TurnUsage.model_validate(chat.work(generation_id).usage_counters)


def _reply(chat: DurableChat):
    (reply,) = [row for row in chat.message_rows() if row.sender == MessageRole.assistant]
    return reply


def _finds(_text: str) -> str:
    return "found"


def _looks_up(steps: int, **overrides) -> Specialist:
    """Asks for one reading tool per step, then answers."""
    asks = [calls(("look_up", {"text": str(n)}, f"call-{n}")) for n in range(steps)]
    return Specialist(
        steps=[*asks, DONE],
        tools=lambda _request: [server_tool("look_up", _finds, readOnlyHint=True)],
        **overrides,
    )


# --- what is charged ------------------------------------------------------------------


async def test_a_turn_starts_with_one_epochs_worth(chat, allow):
    allow(model_calls=7, tool_calls=3)
    usage = _usage(chat, await _accepted(chat))
    assert usage == TurnUsage(max_model_calls=7, max_tool_calls=3)


async def test_every_step_of_a_turn_is_on_the_row(chat):
    generation_id = await _accepted(chat)
    assert await _run(chat, generation_id, _looks_up(2)) == "finished"
    usage = _usage(chat, generation_id)
    assert (usage.model_calls, usage.tool_calls) == (3, 2)
    assert (usage.epoch_model_calls, usage.epoch_tool_calls) == (3, 2)
    assert chat.generation(generation_id).status is GenerationStatus.COMPLETED


async def test_a_failed_attempt_and_its_retry_are_both_charged(chat, monkeypatch):
    async def at_once(_seconds):
        return None

    monkeypatch.setattr("app.ai.provider_resilience._sleep", at_once)
    failures = [ConnectionError("down")]
    script = Specialist(steps=[DONE])
    answer = script.steps

    class Flaky(list):
        def __getitem__(self, index):
            return failures.pop() if failures else answer[index]

    script.steps = Flaky(answer)
    generation_id = await _accepted(chat)
    assert await _run(chat, generation_id, script) == "finished"
    assert script.asked == 2
    assert _usage(chat, generation_id).model_calls == 2


async def test_a_worker_that_dies_after_paying_gets_nothing_back(chat):
    """The tool was paid for and may have run; the next worker pays again."""
    script = _looks_up(1)
    generation_id = await _accepted(chat)
    charge = chat.repository.acharge

    async def pays_and_dies(lease, model_calls, tool_calls, keep):
        await charge(lease, model_calls, tool_calls, keep)
        if tool_calls:
            raise Crash
        return True, _usage(chat, generation_id)

    chat.repository.acharge = pays_and_dies
    await _crash(chat, generation_id, script)
    chat.repository.acharge = charge
    assert _usage(chat, generation_id).tool_calls == 1

    assert await _run(chat, generation_id, script) == "finished"
    usage = _usage(chat, generation_id)
    assert (usage.model_calls, usage.tool_calls) == (2, 2)


async def test_a_worker_without_the_lease_cannot_spend(chat):
    generation_id = await _accepted(chat)
    stale = await chat.repository.aclaim(generation_id)
    past = chat.database_now() - timedelta(seconds=1)
    chat.set(GenerationWork, generation_id, lease_expires_at=past, next_dispatch_at=past)
    assert await chat.repository.aclaim(generation_id) is not None
    with pytest.raises(LeaseLost):
        await chat.repository.acharge(stale, 1, 0, 1)
    assert _usage(chat, generation_id).model_calls == 0


async def test_a_worker_out_of_time_cannot_spend(chat):
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    chat.set(GenerationWork, generation_id, deadline_at=chat.database_now())
    with pytest.raises(LeaseLost):
        await chat.repository.acharge(lease, 1, 0, 1)
    assert _usage(chat, generation_id).model_calls == 0


async def test_parallel_charges_stop_at_the_limit(chat, allow):
    allow(model_calls=5, tool_calls=3)
    generation_id = await _accepted(chat)
    lease = await chat.repository.aclaim(generation_id)
    models = [chat.repository.acharge(lease, 1, 0, 1) for _ in range(9)]
    tools = [chat.repository.acharge(lease, 0, 1, 0) for _ in range(6)]
    results = await asyncio.gather(*models, *tools)
    assert sum(charged for charged, _ in results[:9]) == 4
    assert sum(charged for charged, _ in results[9:]) == 3
    usage = _usage(chat, generation_id)
    assert (usage.model_calls, usage.tool_calls) == (4, 3)


# --- running out ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_calls", "tool_calls", "counter", "used"),
    [(3, 20, "model_calls", (3, 2)), (9, 2, "tool_calls", (4, 2))],
)
async def test_a_spent_turn_ends_with_its_answer(
    chat, allow, model_calls, tool_calls, counter, used
):
    allow(model_calls, tool_calls)
    script = _looks_up(6)
    if counter == "model_calls":
        script.steps[2] = AIMessage(content="As far as I got.")
    else:
        script.steps[3] = AIMessage(content="As far as I got.")
    generation_id = await _accepted(chat)

    assert await _run(chat, generation_id, script) == "finished"

    usage = _usage(chat, generation_id)
    assert (usage.model_calls, usage.tool_calls) == used
    generation = chat.generation(generation_id)
    assert (generation.status, generation.terminal_reason) == (
        GenerationStatus.COMPLETED_PARTIAL,
        "turn_budget_exhausted",
    )
    assert generation.continuation_available is False
    assert generation.execution_budget["exhausted_by"] == counter
    reply = _reply(chat)
    assert reply.content == "As far as I got."
    assert reply.message_metadata["partial"] is True
    assert reply.message_metadata["exhausted_by"] == counter
    assert "continuable" not in reply.message_metadata
    assert script.offered == []


async def test_a_worker_that_takes_over_with_one_call_left_uses_it_to_answer(chat, allow):
    allow(model_calls=3)
    deaths = [Crash()]

    def before_step(step):
        if step == 1 and deaths:
            raise deaths.pop()

    script = _looks_up(6, before_step=before_step)
    generation_id = await _accepted(chat)
    await _crash(chat, generation_id, script)
    # A call that was made and lost.
    chat.set(
        GenerationWork,
        generation_id,
        usage_counters=_usage(chat, generation_id).spend(1, 0).model_dump(),
    )
    script.steps[1] = AIMessage(content="As far as I got.")

    assert await _run(chat, generation_id, script) == "finished"
    assert _usage(chat, generation_id).model_calls == 3
    assert _reply(chat).content == "As far as I got."
    assert chat.generation(generation_id).terminal_reason == "turn_budget_exhausted"


# --- workers of a turn ----------------------------------------------------------------


async def test_a_worker_stays_within_its_share_and_reports_it(chat):
    script = _looks_up(6, as_worker=True, share=(3, 9))
    script.steps[2] = AIMessage(content="My part.")
    generation_id = await _accepted(chat)
    await _run(chat, generation_id, script)
    assert (script.result.model_calls, script.result.tool_calls) == (3, 2)
    assert (script.result.status, script.result.content) == ("completed", "My part.")
    assert script.offered == []


async def test_a_worker_that_cannot_be_paid_for_reports_a_partial(chat, allow):
    allow(model_calls=2)
    script = _looks_up(6, as_worker=True, share=(5, 5))
    generation_id = await _accepted(chat)
    await _run(chat, generation_id, script)
    assert script.result.status == "partial"
    assert _usage(chat, generation_id).model_calls == 1


@pytest.mark.parametrize("as_worker", [False, True])
async def test_a_finished_run_is_accounted_for_by_whoever_picks_it_up(chat, allow, as_worker):
    """It died between the last step and saving that; the next process runs no step."""
    allow(model_calls=3)
    deaths = [Crash()]

    def after():
        if deaths:
            raise deaths.pop()

    script = _looks_up(6, as_worker=as_worker, share=(3, 9) if as_worker else None, after=after)
    script.steps[1] = script.steps[2] = AIMessage(content="As far as I got.")
    if not as_worker:
        script.steps[1] = calls(("look_up", {"text": "1"}, "call-1"))
    generation_id = await _accepted(chat)
    await _crash(chat, generation_id, script)
    asked = script.asked
    script.result = None

    assert await _run(chat, generation_id, script) == "finished"
    assert script.asked == asked
    if as_worker:
        assert (script.result.model_calls, script.result.tool_calls) == (2, 1)
    else:
        assert chat.generation(generation_id).terminal_reason == "turn_budget_exhausted"


# --- a person in between --------------------------------------------------------------


@pytest.mark.parametrize("as_worker", [False, True])
async def test_counts_survive_the_wait_for_an_approval(chat, as_worker):
    script = Specialist(
        steps=[LOOK, calls(("look_up", {"text": "y"}, "call-2")), DONE],
        tools=lambda _request: [server_tool("look_up", lambda _text: "found")],
        policy=approval_for("look_up"),
        as_worker=as_worker,
    )
    generation_id = await _accepted(chat)
    await _run(chat, generation_id, script)
    assert _usage(chat, generation_id).model_calls == 1
    for expected in (2, 3):
        await resume(chat, generation_id)
        await _run(chat, generation_id, script)
        assert _usage(chat, generation_id).model_calls == expected
    assert _usage(chat, generation_id).tool_calls == 2
    assert chat.generation(generation_id).status is GenerationStatus.COMPLETED


async def test_the_epoch_goes_on_counting_after_an_approval(chat, allow):
    """The specialist's own counts, too: a pause is not a way to start over."""
    allow(model_calls=3)
    script = Specialist(
        steps=[LOOK, calls(("look_up", {"text": "y"}, "call-2")), DONE],
        tools=lambda _request: [server_tool("look_up", lambda _text: "found")],
        policy=approval_for("look_up"),
    )
    generation_id = await _accepted(chat)
    await _run(chat, generation_id, script)
    for _ in range(2):
        await resume(chat, generation_id)
        await _run(chat, generation_id, script)
    budget = chat.generation(generation_id).execution_budget
    assert (budget["model_calls"], budget["tool_calls"]) == (3, 2)


async def test_searches_made_before_an_approval_are_remembered_after_it(chat, monkeypatch):
    identity = {}

    def before_step(_step):
        get_research_budget(**identity).record_search("report 2026", "found")

    script = Specialist(
        steps=[LOOK, DONE],
        tools=lambda _request: [server_tool("look_up", lambda _text: "found")],
        policy=approval_for("look_up"),
        before_step=before_step,
    )
    generation_id = await _accepted(chat)
    identity.update(
        logical_turn_id=chat.generation(generation_id).logical_turn_id,
        conversation_id=str(chat.conversation_id),
    )
    await _run(chat, generation_id, script)
    saved = chat.generation(generation_id).research_accounting
    assert saved is not None
    reset_research_budget(**identity)

    installed = []
    monkeypatch.setattr(
        "app.ai.research_budget.install_research_budget",
        lambda payload, **_: installed.append(payload),
    )
    await resume(chat, generation_id)
    await _run(chat, generation_id, script)
    assert installed == [saved]


# --- Continue -------------------------------------------------------------------------


def _half_an_answer() -> Script:
    def pays(step):
        return charge_model_attempt() if step == "model" else None

    return Script(
        before=pays,
        partial={
            "generation_id": "",
            "logical_turn_id": "turn",
            "execution_epoch": 0,
            "active_agent_id": "planning_agent",
            "validated_content": "The first half.",
        },
    )


async def _paused(chat) -> tuple[UUID, Script]:
    script = _half_an_answer()
    generation_id = await _accepted(chat)
    async with worker(chat, script) as process:
        await process.run(generation_id)
    assert chat.generation(generation_id).status is GenerationStatus.CONTINUABLE
    return generation_id, script


async def test_continue_starts_an_epoch_and_adds_no_budget(chat, allow):
    allow(model_calls=6)
    generation_id, _ = await _paused(chat)
    before = _usage(chat, generation_id)
    assert (before.model_calls, before.epoch_model_calls) == (2, 2)

    await continue_(chat, generation_id)

    after = _usage(chat, generation_id)
    assert (after.model_calls, after.epoch_model_calls) == (2, 0)
    assert after.max_model_calls == 6


async def test_a_turn_that_cannot_pay_for_another_epoch_is_not_continued(chat, allow):
    allow(model_calls=6)
    generation_id, _ = await _paused(chat)
    spent = _usage(chat, generation_id).spend(3, 0)
    chat.set(GenerationWork, generation_id, usage_counters=spent.model_dump())

    with pytest.raises(ContinuationUnavailable):
        await continue_(chat, generation_id)
    assert _usage(chat, generation_id) == spent
    assert chat.rows(Generation, Generation.id == generation_id)[0].status is (
        GenerationStatus.CONTINUABLE
    )
