"""Pausing a validated partial answer, and resuming it with its evidence.

The pause is deliberately *after* validation. An answer the user is shown and
offered Continue on has passed exactly the checks a finished answer passes;
pausing earlier would mean offering to continue an unchecked draft.

The harder half is what Continue hands the next epoch. A specialist's next
invocation is assembled from history plus the current-turn slice
(``SpecialistFactory._invocation_messages``), and everything an epoch produced
is sliced off into ``outcome.provenance.private_messages`` -- so resetting the
counters and jumping back to the specialist gives epoch 2 the original question
and no evidence. It would then redo the work epoch 1 already paid for, with a
budget that has just been refilled. :func:`carry_messages` is what prevents
that.

Carrying has one hard rule: a tool call and the result answering it travel
together or not at all. Providers reject a transcript containing an unanswered
tool call, and an orphaned ``ToolMessage`` is a request error rather than a
merely degraded prompt -- so a half-round is dropped, not repaired.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

__all__ = [
    "ContinuationPausePayload",
    "ContinuationResume",
    "carry_messages",
    "make_continuation_pause_node",
    "pairs_are_intact",
    "pending_continuation_payload",
]


class ContinuationPausePayload(BaseModel):
    """What the client is shown when a turn pauses at its budget.

    ``type`` is load-bearing. Tool approval and this both arrive as LangGraph
    interrupts, and confusing them would ask a human to approve a tool call
    that does not exist -- so the discriminator is a literal, not a convention.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["execution_budget_exhausted"] = "execution_budget_exhausted"
    #: Always empty from the graph, which never learns the generation row's id.
    #: The message service owns the row and fills it where it needs one.
    generation_id: str
    logical_turn_id: str
    #: The graph's own epoch, which is the one a Continue is fenced against.
    #: The service records it on the row when it persists the pause.
    execution_epoch: int = Field(ge=0)
    active_agent_id: str
    validated_content: str
    budget: dict[str, Any] = Field(default_factory=dict)
    # Server-owned evidence selected by the validated epoch. These fields are
    # persisted with the partial answer before Continue is advertised; they
    # are not prompt state for the next epoch.
    web_sources: list[dict[str, Any]] = Field(default_factory=list)
    rich_items: list[dict[str, Any]] = Field(default_factory=list)
    web_grounding_warnings: list[dict[str, Any]] = Field(default_factory=list)
    #: A mutating tool call in this epoch ended with an effect nobody can
    #: decide. The partial answer is still shown, but Continue must be refused
    #: until it is reconciled: resuming could perform the side effect twice.
    mutation_outcome_unknown: bool = False


class ContinuationResume(BaseModel):
    """The decision a resumed pause carries back into the graph."""

    model_config = ConfigDict(frozen=True)

    action: Literal["continue", "stop"]
    continuation_id: str
    expected_epoch: int = Field(ge=0)


def carry_messages(produced: list[Any] | tuple[Any, ...]) -> list[BaseMessage]:
    """The evidence from one epoch, in a shape the next one can be sent.

    Kept: complete tool rounds -- the assistant turn requesting a call and the
    ``ToolMessage`` answering it.

    Dropped:

    * the epoch's final answer, which is already persisted and shown, so
      carrying it would repeat it to the model as if it were still deciding;
    * any human message, because the question is already in the current-turn
      slice and a second copy invites the model to answer it twice;
    * any half-round, because a provider rejects an unanswered tool call and an
      orphaned result is a request error rather than a weaker prompt.

    Offloaded results are carried exactly as they are -- a ``blob_id``
    reference stays a reference. Rehydrating it here would undo the offload the
    size limit required in the first place.
    """
    messages = [message for message in produced if isinstance(message, BaseMessage)]
    answered = {
        str(getattr(message, "tool_call_id", "") or "")
        for message in messages
        if isinstance(message, ToolMessage)
    }

    carried: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            # Appended only alongside the request it answers, which the branch
            # below has already decided to keep.
            if _requested_ids(carried) & {str(message.tool_call_id or "")}:
                carried.append(message)
            continue
        if not isinstance(message, AIMessage):
            continue
        requested = _tool_call_ids(message)
        if not requested:
            # A plain assistant turn is this epoch's answer, not its evidence.
            continue
        if not requested <= answered:
            logger.info(
                "Dropped an unanswered tool round from the carried transcript: %s",
                sorted(requested - answered),
            )
            continue
        carried.append(message)

    return carried


#: Carried rounds kept verbatim. Older ones keep their pairing and the head of
#: their result, so a turn of many epochs neither loses a round nor grows its
#: checkpoint by every result's full text.
MAX_CARRIED_FULL_ROUNDS = 24


def merge_carried_messages(
    previous: list[Any] | tuple[Any, ...] | None,
    produced: list[BaseMessage] | tuple[BaseMessage, ...],
) -> list[BaseMessage]:
    """Earlier epochs' carried rounds followed by this epoch's new ones.

    ``previous`` is read through :func:`carry_messages`, so a carry written by
    an older checkpoint -- a plain list of pairs -- is accepted as it is. A
    round whose calls were already carried is not carried twice.
    """
    from app.ai.request_budget import completed_tool_rounds, condense_tool_rounds

    merged = carry_messages(list(previous or ()))
    seen = _requested_ids(merged)
    accepting = False
    # ``carry_messages`` yields whole rounds: an assistant request followed by
    # the results answering it. A round is taken or skipped as a unit.
    for message in carry_messages(list(produced or ())):
        if isinstance(message, AIMessage):
            requested = _tool_call_ids(message)
            accepting = not (requested & seen)
            if accepting:
                seen |= requested
                merged.append(message)
        elif accepting:
            merged.append(message)

    rounds = completed_tool_rounds(merged)
    older = rounds[: max(0, len(rounds) - MAX_CARRIED_FULL_ROUNDS)]
    condensed, _ = condense_tool_rounds(merged, older)
    return condensed


def pairs_are_intact(messages: list[BaseMessage] | tuple[BaseMessage, ...]) -> bool:
    """Whether every tool call in ``messages`` has its answer, and vice versa."""
    requested: set[str] = set()
    answered: set[str] = set()
    for message in messages:
        if isinstance(message, ToolMessage):
            answered.add(str(message.tool_call_id or ""))
        elif isinstance(message, AIMessage):
            requested |= _tool_call_ids(message)
    return requested == answered


def _tool_call_ids(message: Any) -> set[str]:
    return {
        str(call.get("id") or "")
        for call in (getattr(message, "tool_calls", None) or [])
        if isinstance(call, dict)
    }


def _requested_ids(messages: list[BaseMessage]) -> set[str]:
    ids: set[str] = set()
    for message in messages:
        if isinstance(message, AIMessage):
            ids |= _tool_call_ids(message)
    return ids


def make_continuation_pause_node(
    *, interrupt_fn: Any = None, auto_continue: bool | None = None
) -> Any:
    """Build the node a budget-exhausted turn leaves by.

    Reached only from ``validate_output``, and only for an outcome whose budget
    was exhausted *and* still has an epoch left -- ``_is_continuable`` owns both
    checks. Everything it hands the client has therefore already passed the same
    validation a finished answer passes.

    With ``auto_continue`` the turn rolls into the next epoch itself instead of
    writing a partial answer and waiting to be asked. That wait is what makes a
    long plan appear to stop halfway. Nothing else about the ladder changes: the
    per-epoch counters still reset, evidence is still carried, and a turn out of
    epochs never reaches this node at all, so the partial answer remains what a
    genuinely exhausted turn produces. Stop is unaffected -- the streaming
    consumer polls it at every tool and subagent boundary, not here.

    Every epoch starts here, rolled or human, so this is where the epoch is
    counted: ``execution_epoch`` advances and the next budget comes from
    ``begin_epoch``, which is what lets ``validate_output`` stop offering
    epochs once ``generation_total_epochs_per_turn`` is spent.

    Every refusal goes to ``finalize`` rather than raising. This node sits on
    the only path a paused turn can leave by, so raising here would strand the
    turn active with nothing running -- and ``finalize`` is the single terminal
    boundary the whole graph is built around. That matters more under
    ``auto_continue``, where no human is watching the rollover.

    ``interrupt_fn`` is injected so the decision can be scripted in a test;
    production passes LangGraph's own ``interrupt``.
    """
    from langgraph.types import Command, interrupt

    resume_with = interrupt_fn or interrupt

    def _rolls_its_own_epoch() -> bool:
        """Whether this turn advances its own epoch instead of asking.

        Deliberately not named after the auto-continuation outer loop that
        routing-v2 removed (``test_routing_legacy_removal`` still bans its
        vocabulary, so do not reintroduce it here). That was a different
        mechanism and stays removed: it re-entered ``route`` for a second
        round, against a routing decision that is set once per turn. This rolls
        the epoch and returns to the agent the turn already chose -- the same
        ``goto`` the human Continue has always taken.
        """
        if auto_continue is not None:
            return bool(auto_continue)
        from app.core.config import settings

        return bool(getattr(settings, "generation_auto_continue", True))

    async def continuation_pause(state: dict[str, Any], runtime: Any = None) -> Any:
        from app.ai.schemas import GraphStateView
        from app.ai.workflow.specialists import resolve_node_for_agent_id

        outcome = state.get("agent_outcome")
        provenance = getattr(outcome, "provenance", None)
        response_metadata = getattr(getattr(outcome, "response", None), "metadata", None)
        active_agent_id = state.get("active_agent_id")
        epoch = int(state.get("execution_epoch") or 0)
        payload = ContinuationPausePayload(
            generation_id="",
            logical_turn_id=GraphStateView(state).logical_turn_id() or "",
            execution_epoch=epoch,
            active_agent_id=str(active_agent_id or ""),
            validated_content=_validated_content(outcome),
            budget=dict(state.get("execution_budget") or {}),
            web_sources=[dict(item) for item in getattr(provenance, "web_sources", ())],
            rich_items=[dict(item) for item in getattr(provenance, "rich_items", ())],
            web_grounding_warnings=(
                list(response_metadata.get("web_grounding_warnings") or ())
                if isinstance(response_metadata, dict)
                else []
            ),
            mutation_outcome_unknown=_mutation_outcome_unknown(outcome),
        )

        # An undecidable side effect is never rolled over automatically: the next
        # epoch mints new tool-call ids, so its receipts cannot dedupe a replay.
        # It takes the asking path, where the offer is blocked until reconciled.
        #
        # Nor is a hard limit. It means this graph run is out of supersteps
        # (Planning records it when the recursion limit is about to fire), so
        # an epoch rolled inside the same run would die as a recursion error.
        # A human Continue resumes in a fresh run, which has its steps back.
        # Read from the budget, not from the live step count, so the node takes
        # the same branch when it re-executes on resume.
        if (
            _rolls_its_own_epoch()
            and not payload.mutation_outcome_unknown
            and payload.budget.get("exhausted_by") != "hard_limit"
        ):
            # No interrupt at all. Emitting one would advertise a Continue that
            # nothing is waiting to redeem, and the turn would still have to
            # answer it itself.
            logger.info(
                "Auto-continuing turn into epoch %s after %s",
                epoch + 1,
                payload.budget.get("exhausted_by") or "an exhausted budget",
            )
            action, expected_epoch = "continue", epoch
        else:
            decision = resume_with(payload.model_dump(mode="json"))
            action, expected_epoch = _read_decision(decision)

        if action != "continue":
            return Command(update={"execution_phase": "finalizing"}, goto="finalize")
        if expected_epoch != epoch:
            # A Continue issued against an epoch this turn has left. Running it
            # would open a second epoch on top of whatever already moved.
            logger.warning(
                "Refused a continuation for epoch %s; the turn is at epoch %s",
                expected_epoch,
                epoch,
            )
            return Command(update={"execution_phase": "finalizing"}, goto="finalize")

        node = resolve_node_for_agent_id(active_agent_id)
        if not node:
            logger.error("Cannot continue: no graph node for agent %r", active_agent_id)
            return Command(update={"execution_phase": "finalizing"}, goto="finalize")

        return Command(
            update={
                "execution_epoch": epoch + 1,
                "execution_budget": _next_epoch_budget(payload.budget, epoch + 1),
                "execution_phase": "executing",
                # Added to what earlier epochs carried, not in place of it: the
                # specialist reports only what this epoch produced, so replacing
                # lost epoch 1's evidence by epoch 3.
                "carried_messages": merge_carried_messages(
                    state.get("carried_messages"),
                    carry_messages(
                        list(getattr(getattr(outcome, "provenance", None), "private_messages", ()))
                    ),
                ),
                "carried_web_sources": list(
                    getattr(getattr(outcome, "provenance", None), "web_sources", ())
                ),
            },
            # Straight back to the agent the turn already chose. Routing again
            # could land a continuation on a different specialist than the one
            # whose evidence it is carrying.
            goto=node,
        )

    return continuation_pause


def _validated_content(outcome: Any) -> str:
    message = getattr(getattr(outcome, "response", None), "message", None)
    return str(getattr(message, "content", "") or "")


def _next_epoch_budget(budget: dict[str, Any], next_epoch: int) -> dict[str, Any]:
    """The budget the next epoch starts from: its own room back, nothing more.

    Clearing the budget instead -- what this node used to do -- also cleared
    the turn totals and the epoch count, so ``epochs_used`` never passed 1 and
    ``generation_total_epochs_per_turn`` never ended a turn: auto-continue was
    bounded only by the recursion limit. ``begin_epoch`` resets the per-epoch
    counters and records the epoch from the graph's own number, so even an
    unreadable budget cannot reset the count.
    """
    from pydantic import ValidationError

    from app.ai.workflow.execution_budget import (
        ExecutionBudgetAccountant,
        ExecutionBudgetLimits,
        ExecutionBudgetState,
    )
    from app.core.config import settings

    carried: ExecutionBudgetState | None = None
    if budget:
        try:
            carried = ExecutionBudgetState.model_validate(budget)
        except ValidationError:
            logger.warning("Unreadable execution budget at an epoch boundary; turn totals restart")
    accountant = ExecutionBudgetAccountant(
        limits=ExecutionBudgetLimits.from_settings(settings), state=carried
    )
    return accountant.begin_epoch(next_epoch).model_dump(mode="json")


def _mutation_outcome_unknown(outcome: Any) -> bool:
    """Whether this epoch left a side effect nobody can decide.

    Read off the response metadata rather than the tool messages: by the time
    the pause is built, the middleware that saw the failure is gone, and the
    ``ToolMessage`` carries the fact only as prose for the model.
    """
    metadata = getattr(getattr(outcome, "response", None), "metadata", None)
    return bool(isinstance(metadata, dict) and metadata.get("mutation_outcome_unknown"))


def _read_decision(decision: Any) -> tuple[str, int]:
    """Read a resume value, defaulting to stop for anything unrecognised.

    Defaulting to stop is the safe direction: it keeps the validated partial
    the user already has, where guessing "continue" would spend another epoch
    on a decision nobody made.
    """
    if isinstance(decision, ContinuationResume):
        return decision.action, decision.expected_epoch
    if isinstance(decision, dict):
        action = str(decision.get("action") or "stop")
        try:
            return action, int(decision.get("expected_epoch") or 0)
        except (TypeError, ValueError):
            return action, -1
    logger.warning("Unreadable continuation resume value of type %s", type(decision).__name__)
    return "stop", -1


def pending_continuation_payload(snapshot: Any) -> ContinuationPausePayload | None:
    """The live budget pause on a checkpoint, or ``None``.

    Deliberately the mirror of ``hitl_config.pending_interrupt_payload``, and
    deliberately disjoint from it: that one matches on ``action_requests`` and
    this one on the ``type`` literal, so a budget pause can never be presented
    to a human as a tool approval, nor an approval resumed as a budget
    decision. ``tests/test_workflow_continuation.py`` asserts both directions.

    Never raises. A checkpoint is read on every resume, so an unparseable value
    has to mean "not a pause" rather than strand the turn.
    """
    for item in _live_interrupts(snapshot):
        value = getattr(item, "value", None)
        if not isinstance(value, dict):
            continue
        if value.get("type") != "execution_budget_exhausted":
            continue
        try:
            return ContinuationPausePayload.model_validate(value)
        except Exception:
            logger.warning("Ignored an unreadable continuation pause payload")
            return None
    return None


def _live_interrupts(snapshot: Any) -> list[Any]:
    """Interrupts whose task has not produced a result yet.

    ``task.result is None`` is the whole test. LangGraph keeps reporting an
    answered interrupt on both the snapshot and its task, so anything looser
    would re-present a pause the user already decided.
    """
    tasks = list(getattr(snapshot, "tasks", None) or ())
    if tasks:
        return [
            item
            for task in tasks
            if getattr(task, "result", None) is None
            for item in (getattr(task, "interrupts", None) or ())
        ]
    return list(getattr(snapshot, "interrupts", None) or ())
