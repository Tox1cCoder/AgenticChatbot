"""Advance a turn from wherever its checkpoint says it is.

An interactive turn runs once, start to finish, in the process that accepted it.
A background turn may be picked up by a process that knows nothing but a thread
id, so what to do next is read from the checkpoint and never from memory:

==========================  ====================================================
What the checkpoint holds   What happens
==========================  ====================================================
nothing                     the turn starts, unless it was supposed to resume
an unanswered pause         the pause is reported again, or answered if the
                            caller holds the answer to exactly that pause
unfinished work             the graph goes on, with no new input
a finished turn             nothing runs; its result is read
==========================  ====================================================

Pauses are looked for before unfinished work. A paused turn has pending nodes
too, and running it without an answer would only pause it again.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from langgraph.types import Command

from app.ai.hitl_config import PendingInterruptPayload, pending_interrupt_payload
from app.ai.image_context import use_chat_image_loader
from app.ai.schemas import AgentResponse, WorkflowExecutionRequest
from app.ai.workflow.background_tools import DeviceWait, pending_device_wait
from app.ai.workflow.continuation import ContinuationPausePayload, pending_continuation_payload

__all__ = ["CheckpointMissing", "TurnState", "advance_turn"]


async def _nothing() -> None:
    return None


class CheckpointMissing(Exception):
    """A turn was to be resumed, and there is nothing to resume it from.

    Starting over instead would repeat whatever it had already done.
    """


@dataclass(frozen=True)
class TurnState:
    """Where a turn stands: finished, or paused.

    Parallel workers may wait for different things at once. One is reported at a
    time; answering it brings up the next.
    """

    values: dict[str, Any]
    checkpoint_id: str | None = None
    approval: PendingInterruptPayload | None = None
    continuation: ContinuationPausePayload | None = None
    device: DeviceWait | None = None
    #: The validated answer, or the approval request a pause is presented as.
    response: AgentResponse | None = None

    @property
    def paused(self) -> bool:
        return (
            self.approval is not None
            or self.continuation is not None
            or self.device is not None
        )


async def advance_turn(
    workflow: Any,
    *,
    thread_id: str,
    start: Callable[[], Awaitable[WorkflowExecutionRequest]] | None,
    answer: Callable[[TurnState], Command | None] = lambda _state: None,
    before_resuming: Callable[[], Awaitable[None]] = _nothing,
) -> TurnState:
    """Run the turn until it finishes or pauses, and say which.

    ``start`` builds the request of a turn that has never run; ``None`` means the
    turn must already have a checkpoint. ``answer`` is asked about a pause found
    on arrival, and only that one: a decision is never offered to a later pause.
    ``before_resuming`` may raise to keep a turn that has already run from going on.
    A finished turn is read without asking it.
    """
    config = workflow._build_graph_config(thread_id)
    snapshot = await workflow.graph.aget_state(config)
    if snapshot.created_at is None:
        if start is None:
            raise CheckpointMissing(thread_id)
        graph_input: Any = workflow._build_initial_state_from_request(await start())
        runtime = await workflow._prepare_turn_runtime_context(graph_input)
        user_id = graph_input.get("user_id")
    else:
        found = _read_state(workflow, snapshot, thread_id)
        if not snapshot.next:
            return found
        graph_input = answer(found) if found.paused else None
        if found.paused and graph_input is None:
            return found
        await before_resuming()
        runtime = workflow._resume_runtime_context(snapshot.values)
        user_id = snapshot.values.get("user_id")

    with use_chat_image_loader(workflow._build_chat_image_loader(user_id)):
        await workflow.graph.ainvoke(
            graph_input, config=config, context=runtime, durability="sync"
        )
    return _read_state(workflow, await workflow.graph.aget_state(config), thread_id)


def _read_state(workflow: Any, snapshot: Any, thread_id: str) -> TurnState:
    values = snapshot.values if isinstance(snapshot.values, dict) else {}
    checkpoint_id = (snapshot.config or {}).get("configurable", {}).get("checkpoint_id")
    if snapshot.next:
        approval = pending_interrupt_payload(snapshot)
        if approval is not None:
            response = workflow._build_interrupt_agent_response(snapshot, thread_id)
            return TurnState(values, checkpoint_id, approval=approval, response=response)
        device = pending_device_wait(snapshot)
        if device is not None:
            return TurnState(values, checkpoint_id, device=device)
        continuation = pending_continuation_payload(snapshot)
        return TurnState(values, checkpoint_id, continuation=continuation)
    return TurnState(values, checkpoint_id, response=workflow._final_response(values))
