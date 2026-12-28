"""What a background turn may still spend, taken from the database before it is spent.

The per-epoch budget lives in the graph's checkpoint, so a worker that dies takes
its latest counts with it, and Continue starts a new epoch. Either would let a job
nobody is watching go on spending. This budget belongs to the turn: each attempt at
a provider and each tool call is charged under the lease first, a crash gives nothing
back, and Continue adds nothing.

Interactive turns have none. Everything here is then a no-op.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError

from app.schemas.generation import TurnUsage

__all__ = [
    "TurnBudget",
    "TurnBudgetSpent",
    "charge_model_attempt",
    "current_turn_budget",
    "spending",
    "writing_the_answer",
]

#: Charges the job: ``(model calls, tool calls, model calls to leave)``. Returns
#: whether there was room, and what the turn has used as of now.
Charge = Callable[[int, int, int], Awaitable[tuple[bool, TurnUsage]]]

#: Kept back from every other call, so that a turn can always say what it found.
ANSWER_CALLS = 1


class TurnBudgetSpent(ModelCallLimitExceededError):
    """The provider was not called: the turn has no model call left for this."""

    def __init__(self, usage: TurnUsage) -> None:
        limit = usage.max_model_calls
        super().__init__(usage.model_calls, usage.epoch_model_calls, limit, None)


class TurnBudget:
    """One worker's view of its turn's budget. Parallel tasks share it."""

    def __init__(self, usage: TurnUsage, charge: Charge) -> None:
        self._usage = usage
        self._charge = charge

    @property
    def usage(self) -> TurnUsage:
        return self._usage

    async def charge_model_call(self) -> None:
        keep = 0 if _answering.get() else ANSWER_CALLS
        if not await self._spend(1, 0, keep):
            raise TurnBudgetSpent(self._usage)

    async def charge_tool_call(self) -> bool:
        return await self._spend(0, 1, 0)

    async def _spend(self, model_calls: int, tool_calls: int, keep: int) -> bool:
        charged, usage = await self._charge(model_calls, tool_calls, keep)
        # Parallel charges return in any order, and usage only grows.
        spent = usage.model_calls + usage.tool_calls
        if spent > self._usage.model_calls + self._usage.tool_calls:
            self._usage = usage
        return charged


_turn: ContextVar[TurnBudget | None] = ContextVar("turn_budget", default=None)
_answering: ContextVar[bool] = ContextVar("turn_budget_answering", default=False)


def current_turn_budget() -> TurnBudget | None:
    return _turn.get()


@contextmanager
def spending(budget: TurnBudget) -> Iterator[None]:
    token = _turn.set(budget)
    try:
        yield
    finally:
        _turn.reset(token)


@contextmanager
def writing_the_answer(answering: bool = True) -> Iterator[None]:
    """Let the calls in this block use the one that is kept for the answer."""
    token = _answering.set(answering)
    try:
        yield
    finally:
        _answering.reset(token)


async def charge_model_attempt() -> None:
    """Charge one attempt at a provider. Called right before it is made."""
    budget = _turn.get()
    if budget is not None:
        await budget.charge_model_call()
