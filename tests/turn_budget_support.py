"""A turn budget without a database, for tests of what spends it."""

from __future__ import annotations

from types import SimpleNamespace

from app.core.turn_budget import TurnBudget
from app.schemas.generation import TurnUsage
from app.usage.recorder import ModelUsageRecorder


class Account:
    """Charges like the job row does, one charge at a time."""

    def __init__(self, model_calls: int, tool_calls: int = 100) -> None:
        self.usage = TurnUsage(max_model_calls=model_calls, max_tool_calls=tool_calls)
        self.budget = TurnBudget(self.usage, self.charge)

    async def charge(self, model_calls: int, tool_calls: int, keep: int):
        charged = self.usage.spend(model_calls, tool_calls, keep=keep)
        if charged is None:
            return False, self.usage
        self.usage = charged
        return True, charged


def usage_recorder() -> ModelUsageRecorder:
    """The production recorder, which is where attempts are charged, writing nowhere."""
    repository = SimpleNamespace(record_event=lambda _command: SimpleNamespace(inserted=True))
    return ModelUsageRecorder(
        repository=repository, enqueue_failed_write=lambda _payload: None
    )
