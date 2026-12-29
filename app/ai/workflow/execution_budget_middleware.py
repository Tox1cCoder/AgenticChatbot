"""Adapter that lets a ``create_agent`` specialist share the budget accountant.

Thin on purpose. The counting and the decisions belong to
:mod:`app.ai.workflow.execution_budget`, because RAG and Planning do not run
through this middleware at all and must reach the same answers.

What this adds is the framework-shaped half of the contract:

* refusing a tool call **and pairing a ``ToolMessage`` with it**, because a
  provider rejects a transcript containing an unanswered tool call — refusing
  without answering would convert a budget stop into a provider error one call
  later;
* translating the framework's own limit exception into a budget outcome, so a
  ladder that failed to reserve the answer is recorded as ``hard_limit`` rather
  than surfacing as a generic execution error.

The specialist's live tool factory reads the accountant after this hook runs.
It offers an empty tool list during forced synthesis on every provider attempt.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, NotRequired

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelResponse,
)
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.types import Command
from pydantic import ValidationError

from app.ai.workflow.execution_budget import (
    FORCED_SYNTHESIS_INSTRUCTION,
    OUT_OF_CALLS_TEXT,
    BudgetDecision,
    ExecutionBudgetAccountant,
    ExecutionBudgetState,
)
from app.core.turn_budget import TurnBudgetSpent, writing_the_answer

logger = logging.getLogger(__name__)

__all__ = ["SoftExecutionBudgetMiddleware"]

#: Returned in place of the tool result for a call the budget refused. Phrased
#: as a state of the world rather than a failure: an error-shaped answer invites
#: the model to retry the same call.
_REFUSAL_TEXT = (
    "Evidence gathering has ended for this execution epoch, so this tool was "
    "not run. Answer now from the evidence already gathered, and say plainly "
    "what remains unknown."
)


class _BudgetedState(AgentState):
    execution_budget: NotRequired[dict[str, Any] | None]


class SoftExecutionBudgetMiddleware(AgentMiddleware):
    """Report budget decisions for one specialist invocation.

    The counts are kept in the specialist's own checkpoint as well. An invocation
    that waits for an approval goes on in another process, and so does one whose
    worker died; neither may start counting from zero.
    """

    state_schema = _BudgetedState

    def __init__(self, *, accountant: ExecutionBudgetAccountant) -> None:
        super().__init__()
        self._accountant = accountant
        # One instance serves one specialist invocation, which is one epoch.
        # Continuation carries earlier epochs' refusals into the transcript,
        # so only a refusal made here says "stop gathering" for this epoch.
        self._refused_in_this_epoch = False
        self._restored = False
        #: No model call was left, so the answer is the server's own statement.
        self.out_of_calls = False

    @property
    def accountant(self) -> ExecutionBudgetAccountant:
        return self._accountant

    def snapshot(self) -> dict[str, Any]:
        """The budget as the specialist wrapper stores it on workflow state."""
        return self._accountant.state.model_dump(mode="json")

    def restore(self, state: Any) -> None:
        """Take over the counts of the process that ran this invocation before."""
        if self._restored:
            return
        self._restored = True
        saved = state.get("execution_budget") if isinstance(state, Mapping) else None
        if not saved:
            return
        try:
            self._accountant.resume(ExecutionBudgetState.model_validate(saved))
        except ValidationError:
            logger.warning("Ignored an unreadable execution budget in a specialist checkpoint")

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        self.restore(getattr(request, "state", None))
        decision = await self._accountant.spend_tool_call()
        if decision.allowed:
            return await handler(request)

        call = getattr(request, "tool_call", None) or {}
        logger.info(
            "Refused tool call '%s' after %s tool call(s) in epoch %s",
            call.get("name"),
            self._accountant.state.tool_calls,
            self._accountant.state.execution_epoch,
        )
        self._refused_in_this_epoch = True
        return ToolMessage(
            content=_REFUSAL_TEXT,
            tool_call_id=str(call.get("id") or ""),
            name=str(call.get("name") or "tool"),
            status="success",
        )

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        self.restore(getattr(request, "state", None))
        response = await self._answer_or_go_on(request, handler)
        if isinstance(response, AIMessage):
            response = ModelResponse(result=[response])
        return ExtendedModelResponse(
            model_response=response, command=Command(update={"execution_budget": self.snapshot()})
        )

    async def _answer_or_go_on(self, request: Any, handler: Any) -> Any:
        """Make the call the budget has room for, down to none at all.

        A retry can find that the turn has only its last call left. That one is for
        the answer, so the same step is then taken again as the answer. When that
        is refused as well there is nothing left, and the next look says so.
        """
        while True:
            decision = self._accountant.note_model_call()
            if not decision.allowed:
                self.out_of_calls = True
                return AIMessage(content=OUT_OF_CALLS_TEXT)
            answering = decision.forced_synthesis and self._accountant.writes_the_answer
            try:
                with writing_the_answer(answering):
                    return await self._call(request, handler, decision)
            except TurnBudgetSpent:
                self._accountant.force_answer("model_calls")

    async def _call(self, request: Any, handler: Any, decision: BudgetDecision) -> Any:
        if decision.tools_suppressed and not self._refused_in_this_epoch:
            # The override belongs to this attempt. A fallback receives the
            # original request and needs its own synthesis instruction.
            request = request.override(
                messages=[*request.messages, SystemMessage(FORCED_SYNTHESIS_INSTRUCTION)]
            )
        try:
            return await handler(request)
        except TurnBudgetSpent:
            raise
        except (ModelCallLimitExceededError, ToolCallLimitExceededError):
            # The framework ceiling fired, which means the soft rung below it
            # did not reserve the answer. Recorded as a budget outcome so the
            # graph can build a deterministic partial instead of reporting
            # ``agent_execution_limit`` to a client.
            self._accountant.note_hard_limit()
            raise
