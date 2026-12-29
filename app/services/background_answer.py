"""An accepted answer to a pause, kept safe until the turn has used it.

It may hold what a person typed into an approval, so it is stored encrypted, with
the key that protects provider credentials. It is also bound to one pause of one
job: a worker offers it to the graph only when what the graph asks now is what the
person was shown. A worker that died may have used the answer already, and the next
question can come from the same place in the graph, under the same ids.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any, Literal
from uuid import UUID

from cryptography.fernet import Fernet, InvalidToken
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.ai.durable_execution import TurnState
from app.ai.hitl_config import interrupt_owner_by_tool_call
from app.ai.workflow.continuation import ContinuationResume
from app.core.server_secrets import get_model_encryption_key
from app.repositories.background_commands import ParkedJob
from app.schemas.generation import BackgroundJob

__all__ = ["AcceptedAnswer", "AnswerUnusable", "fingerprint"]


class AnswerUnusable(Exception):
    """The stored answer cannot be read, or was given to something else."""


def fingerprint(value: Any) -> str:
    """The same digest for the same contents, however they are spelled."""
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _questions(requests: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """What was shown about each call, by its id."""
    return {
        str(request.get("tool_call_id") or request.get("task_id") or ""): fingerprint(
            {"action": request.get("action"), "args": request.get("args") or {}}
        )
        for request in requests
    }


class AcceptedAnswer(BaseModel):
    """What was decided, and the pause it was decided about."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["approval", "device", "continue"]
    generation_id: UUID
    thread_id: str
    checkpoint_id: str | None = None
    interrupt_ids: tuple[str, ...] = ()
    #: One for each call, in the form the graph is resumed with.
    decisions: list[dict[str, Any]] = Field(default_factory=list)
    questions: dict[str, str] = Field(default_factory=dict)
    continuation_id: UUID | None = None
    epoch: int = 0

    @classmethod
    def to(cls, parked: ParkedJob, **answer: Any) -> AcceptedAnswer:
        """An answer to ``parked`` and to nothing else."""
        requests = parked.asked.action_requests_json if parked.asked is not None else ()
        return cls(
            generation_id=parked.generation_id,
            thread_id=parked.thread_id,
            checkpoint_id=parked.checkpoint_id,
            interrupt_ids=parked.interrupt_ids,
            questions=_questions(requests),
            epoch=parked.epoch,
            **answer,
        )

    def seal(self) -> str:
        """The answer as it is stored."""
        return _cipher().encrypt(self.model_dump_json().encode("utf-8")).decode("ascii")

    @classmethod
    def open(cls, job: BackgroundJob) -> AcceptedAnswer | None:
        """The answer this job was given, or ``None``. Raises :class:`AnswerUnusable`."""
        if job.pending_decision is None:
            return None
        try:
            answer = cls.model_validate_json(_cipher().decrypt(job.pending_decision))
        except (InvalidToken, ValidationError) as exc:
            raise AnswerUnusable from exc
        if (answer.generation_id, answer.thread_id) != (
            job.lease.generation_id,
            job.checkpoint_thread_id,
        ):
            raise AnswerUnusable
        return answer

    def command_for(self, state: TurnState) -> Command | None:
        """Resume the graph from ``state``, or ``None`` if this is not its answer."""
        if state.checkpoint_id != self.checkpoint_id:
            return None
        if state.approval is not None:
            return self._decide(state) if self.kind == "approval" else None
        if state.device is not None:
            back = [item for item in state.device.interrupt_ids if item in self.interrupt_ids]
            if self.kind != "device" or not back:
                return None
            # Any value does: the waiting call looks for the device itself.
            return Command(resume=dict.fromkeys(back, True))
        if self.kind != "continue" or state.continuation.execution_epoch != self.epoch:
            return None
        decision = ContinuationResume(
            action="continue",
            continuation_id=str(self.continuation_id),
            expected_epoch=self.epoch,
        )
        return Command(resume=decision.model_dump(mode="json"))

    def _decide(self, state: TurnState) -> Command | None:
        """Answer the questions that are still the ones the person saw.

        An interrupt is answered whole or not at all. Those left out stay pending.
        """
        shown = _questions(state.response.metadata["interrupt"]["action_requests"])
        decided = {str(decision["tool_call_id"]): decision for decision in self.decisions}
        resume: dict[str, list[dict[str, Any]]] = {}
        changed = set()
        for call_id, interrupt_id in interrupt_owner_by_tool_call(state.approval).items():
            same = call_id in decided and shown.get(call_id) == self.questions.get(call_id)
            if interrupt_id in self.interrupt_ids and same:
                resume.setdefault(interrupt_id, []).append(decided[call_id])
            else:
                changed.add(interrupt_id)
        answers = {key: value for key, value in resume.items() if key not in changed}
        return Command(resume=answers) if answers else None


def _cipher() -> Fernet:
    return Fernet(get_model_encryption_key())
