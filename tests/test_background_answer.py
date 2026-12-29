"""Which question an accepted answer answers.

A worker that died may have used the answer already. What the graph asks next can
look like the same question, so each thing that tells them apart is tested alone.
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID

import pytest

from app.ai.durable_execution import TurnState
from app.services.background_answer import AcceptedAnswer, _questions

SENT = {"tool_call_id": "call-1", "action": "send_email", "args": {"to": "a@example.com"}}
OTHER = {"tool_call_id": "call-2", "action": "send_email", "args": {"to": "b@example.com"}}


def _asking(*requests: dict, checkpoint: str = "c1", owners: dict | None = None) -> TurnState:
    owners = owners or {}
    metadata = {
        request["tool_call_id"]: {"interrupt_id": owners.get(request["tool_call_id"], "i1")}
        for request in requests
    }
    return TurnState(
        {},
        checkpoint_id=checkpoint,
        approval=SimpleNamespace(metadata_by_tool_call_id=metadata),
        response=SimpleNamespace(metadata={"interrupt": {"action_requests": list(requests)}}),
    )


def _approval(*requests: dict, interrupts: tuple[str, ...] = ("i1",)) -> AcceptedAnswer:
    return AcceptedAnswer(
        kind="approval",
        generation_id=UUID(int=1),
        thread_id="thread",
        checkpoint_id="c1",
        interrupt_ids=interrupts,
        decisions=[
            {"type": "approve", "tool_call_id": request["tool_call_id"]} for request in requests
        ],
        questions=_questions(requests),
    )


def test_the_question_it_was_given_to_is_answered():
    command = _approval(SENT).command_for(_asking(SENT))

    assert command.resume == {"i1": [{"type": "approve", "tool_call_id": "call-1"}]}


@pytest.mark.parametrize(
    "asking",
    [
        _asking(SENT, checkpoint="c2"),
        _asking(SENT, owners={"call-1": "i2"}),
        _asking({**SENT, "args": {"to": "someone-else@example.com"}}),
        _asking({**SENT, "action": "delete_email"}),
        _asking({**SENT, "tool_call_id": "call-9"}),
    ],
    ids=["another-checkpoint", "another-interrupt", "other-args", "another-tool", "another-call"],
)
def test_a_question_that_only_looks_like_it_is_not(asking):
    assert _approval(SENT).command_for(asking) is None


def test_an_interrupt_is_not_answered_in_part():
    """The graph takes one answer for each interrupt, so half of one is a wrong one."""
    changed = {**OTHER, "args": {"to": "someone-else@example.com"}}

    assert _approval(SENT, OTHER).command_for(_asking(SENT, changed)) is None


def test_a_changed_question_does_not_hold_up_the_others():
    changed = {**OTHER, "args": {"to": "someone-else@example.com"}}
    answer = _approval(SENT, OTHER, interrupts=("i1", "i2"))

    command = answer.command_for(_asking(SENT, changed, owners={"call-2": "i2"}))

    assert list(command.resume) == ["i1"]
