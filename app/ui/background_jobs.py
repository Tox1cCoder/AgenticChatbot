"""What a browser session knows about background chat jobs.

Free of Streamlit: the caller supplies the session's state and a function that
performs one request. The rules worth testing are here: polling never submits,
only a send whose fate is unknown is sent again, and always under its own key.
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

from app.ui.hitl_recovery import extract_error_code

FIRST_POLL_SECONDS = 2.0
SLOWEST_POLL_SECONDS = 10.0
_BACKOFF = 1.5

_STATE_KEY = "background_jobs"
_WAITING = frozenset({"waiting_for_approval", "waiting_for_device", "waiting_to_continue"})
_SETTLED = frozenset({"needs_review", "finished"})
#: A server error that says the send was not taken, rather than nothing at all.
_REFUSED_BY_SERVER = frozenset({"background_unavailable"})
#: Answers of a server that has no such route.
_NO_SUCH_ROUTE = frozenset({404, 405, 422})

Job = dict[str, Any]


@dataclass(frozen=True)
class Reply:
    """One response. ``status`` is ``None`` when none arrived."""

    status: int | None
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status is not None and self.status < 400

    @property
    def unknown(self) -> bool:
        """Whether the request may have been carried out all the same."""
        if self.status is None or self.status == 408:
            return True
        return self.status >= 500 and self.code not in _REFUSED_BY_SERVER

    @property
    def code(self) -> str | None:
        return extract_error_code(self.payload)

    @property
    def data(self) -> dict[str, Any]:
        data = self.payload.get("data")
        return data if isinstance(data, dict) else {}

    @property
    def message(self) -> str:
        message = self.payload.get("message")
        return message if isinstance(message, str) and message else "The request was refused."


@dataclass(frozen=True)
class Outcome:
    """How a send or a command went. ``unknown`` means it may have been accepted."""

    accepted: bool
    unknown: bool = False
    message: str = ""


@dataclass(frozen=True)
class Description:
    label: str
    detail: str
    icon: str


Send = Callable[[str, str, dict[str, Any] | None], Reply]


def forget(state: MutableMapping[str, Any]) -> None:
    """Drop everything held for the signed-in user, unsent text included."""
    state.pop(_STATE_KEY, None)


def is_running(job: Mapping[str, Any]) -> bool:
    """Whether the job can change without anybody here doing something."""
    return job.get("phase") not in _WAITING | _SETTLED


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _read_job(data: Mapping[str, Any]) -> Job:
    job = {_snake(str(key)): value for key, value in data.items()}
    action = job.get("pending_action")
    if isinstance(action, Mapping):
        job["pending_action"] = {_snake(str(key)): value for key, value in action.items()}
    return job


def _action(job: Mapping[str, Any]) -> Mapping[str, Any]:
    return job.get("pending_action") or {}


class BackgroundJobs:
    """The background work of one browser session, held in ``state``."""

    def __init__(
        self,
        state: MutableMapping[str, Any],
        send: Send,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._send = send
        self._clock = clock
        held = state.setdefault(_STATE_KEY, {})
        #: conversation -> generation -> job, newest first as the server lists them.
        self._jobs: dict[str, dict[str, Job]] = held.setdefault("jobs", {})
        self._sends: dict[str, dict[str, Any]] = held.setdefault("sends", {})
        self._polls: dict[str, dict[str, float]] = held.setdefault("polls", {})
        self._changed: dict[str, list[str]] = held.setdefault("changed", {})
        #: The job last seen to stop running here, whose end is worth a line.
        self._followed: dict[str, str] = held.setdefault("followed", {})
        self._opened: dict[str, str] = held.setdefault("opened", {})
        self._drafts: dict[str, str] = held.setdefault("drafts", {})

    # -- sending -------------------------------------------------------------

    def submit(self, conversation_id: str, body: Mapping[str, Any]) -> Outcome:
        """Send a new message. The key made here names it until its fate is known."""
        self._sends[conversation_id] = {**body, "idempotencyKey": f"send-{uuid.uuid4()}"}
        reply = self._deliver(conversation_id)
        if reply.unknown:
            return self.confirm(conversation_id)
        return self._settle(conversation_id, reply)

    def unconfirmed(self, conversation_id: str) -> dict[str, Any] | None:
        """The send nobody has answered for, if there is one."""
        return self._sends.get(conversation_id)

    def confirm(self, conversation_id: str) -> Outcome:
        """Find out what became of an unanswered send, looking before repeating it."""
        if not self.restore(conversation_id):
            return Outcome(False, unknown=True)
        reply = self._deliver(conversation_id)
        if reply.code == "idempotency_key_conflict":
            # Nobody else has this key, so the first try was accepted. The sidecar
            # adds the device, which may have connected between the two.
            del self._sends[conversation_id]
            self.restore(conversation_id)
            return Outcome(True)
        if reply.unknown or reply.code == "conversation_turn_conflict":
            # The turn that is in the way may be the first try, still being taken.
            return Outcome(False, unknown=True)
        return self._settle(conversation_id, reply)

    def give_up(self, conversation_id: str) -> None:
        """Stop trying, and keep the text to be edited."""
        message = self._sends.pop(conversation_id, {})
        self._drafts[conversation_id] = str(message.get("content") or "")

    def take_draft(self, conversation_id: str) -> str:
        """The text of a message that was not taken. Handed over once."""
        return self._drafts.pop(conversation_id, "")

    def _deliver(self, conversation_id: str) -> Reply:
        return self._send("POST", "/messages/background", self._sends[conversation_id])

    def _settle(self, conversation_id: str, reply: Reply) -> Outcome:
        """Record an answer that says whether the message was taken."""
        message = self._sends.pop(conversation_id)
        if not reply.ok:
            self._drafts[conversation_id] = str(message.get("content") or "")
            return Outcome(False, message=reply.message)
        self._remember(conversation_id, reply.data)
        return Outcome(True)

    # -- finding and following -----------------------------------------------

    def needs_restore(self, conversation_id: str) -> bool:
        return self._opened.get("conversation") != conversation_id

    def restore(self, conversation_id: str) -> bool:
        """Read the conversation's recent jobs, whoever started them."""
        reply = self._send(
            "GET", f"/messages/background?conversation_id={conversation_id}", None
        )
        if not reply.ok:
            if reply.status in _NO_SUCH_ROUTE:
                self._opened["conversation"] = conversation_id
            return False
        self._opened["conversation"] = conversation_id
        listed = [_read_job(item) for item in reply.data.get("items") or []]
        for job in listed:
            self._remember(conversation_id, job)
        known = self._jobs.get(conversation_id, {})
        order = [str(job["generation_id"]) for job in listed]
        order += [key for key in known if key not in order]
        self._jobs[conversation_id] = {key: known[key] for key in order}
        return True

    def poll(self, conversation_id: str) -> bool:
        """Look at running jobs when it is time to. True when one stopped running."""
        running = self.running(conversation_id)
        schedule = self._polls.get(conversation_id)
        if not running or (schedule and self._clock() < schedule["due"]):
            return False
        delay = min((schedule or {}).get("delay", 0.0) * _BACKOFF, SLOWEST_POLL_SECONDS)
        self._schedule(conversation_id, max(delay, FIRST_POLL_SECONDS))
        for job in running:
            self._refresh(job)
        return len(self.running(conversation_id)) < len(running)

    def _refresh(self, job: Job) -> None:
        conversation_id, generation_id = str(job["conversation_id"]), str(job["generation_id"])
        reply = self._send(
            "GET",
            f"/messages/generations/{generation_id}?conversation_id={conversation_id}",
            None,
        )
        if reply.ok:
            self._remember(conversation_id, reply.data)
        elif reply.status == 404:
            self._jobs.get(conversation_id, {}).pop(generation_id, None)

    def _schedule(self, conversation_id: str, delay: float) -> None:
        self._polls[conversation_id] = {"delay": delay, "due": self._clock() + delay}

    def _remember(self, conversation_id: str, data: Mapping[str, Any]) -> None:
        job = _read_job(data)
        generation_id = str(job.get("generation_id") or "")
        if not generation_id:
            return
        jobs = self._jobs.setdefault(conversation_id, {})
        known = jobs.get(generation_id)
        if known is not None and job["version"] < known["version"]:
            return
        if known is None:
            # Heard of by itself, so it is the one just accepted.
            self._jobs[conversation_id] = {generation_id: job, **jobs}
        else:
            jobs[generation_id] = job
        if known and (known["version"], known["phase"]) == (job["version"], job["phase"]):
            return
        if is_running(job):
            self._schedule(conversation_id, FIRST_POLL_SECONDS)
        elif known is not None:
            self._note_change(conversation_id, job)

    def _note_change(self, conversation_id: str, job: Job) -> None:
        self._followed[conversation_id] = str(job["generation_id"])
        message_id = job.get("assistant_message_id")
        changed = self._changed.setdefault(conversation_id, [])
        if message_id and message_id not in changed:
            changed.append(str(message_id))

    # -- answering, stopping and going on ------------------------------------

    def resume(self, job: Job, decisions: list[dict[str, Any]] | None = None) -> Outcome:
        """Answer an approval request, or say that a device is back."""
        return self._command(
            job,
            "resume",
            {"interruptId": _action(job).get("interrupt_id"), "decisions": decisions or []},
        )

    def continue_(self, job: Job) -> Outcome:
        return self._command(job, "continue", {"continuationId": job.get("continuation_id")})

    def stop(self, job: Job) -> Outcome:
        return self._command(
            job, "stop", {"generationId": job["generation_id"]}, path="/messages/stop"
        )

    def _command(
        self, job: Job, name: str, contents: dict[str, Any], *, path: str | None = None
    ) -> Outcome:
        """Issue a command against the job as shown, then read where that left it.

        The key follows from what was shown, so a second click repeats the
        command instead of issuing another.
        """
        generation_id, version = job["generation_id"], job["version"]
        reply = self._send(
            "POST",
            path or f"/messages/background/{generation_id}/{name}",
            {
                "conversationId": job["conversation_id"],
                "expectedVersion": version,
                "idempotencyKey": f"{name}-{generation_id}-{version}",
                **contents,
            },
        )
        self._refresh(job)
        if reply.unknown:
            return Outcome(False, unknown=True)
        return Outcome(reply.ok, message="" if reply.ok else reply.message)

    # -- what to show --------------------------------------------------------

    def running(self, conversation_id: str) -> list[Job]:
        return [job for job in self._jobs.get(conversation_id, {}).values() if is_running(job)]

    def shown(self, conversation_id: str) -> list[Job]:
        """Jobs that need a line on the page. History speaks for the others."""
        jobs = list(self._jobs.get(conversation_id, {}).values())
        followed = self._followed.get(conversation_id)
        return [
            job
            for place, job in enumerate(jobs)
            if job["phase"] not in _SETTLED
            or (place == 0 and (job["phase"] == "needs_review" or job["generation_id"] == followed))
        ]

    def awaiting_approval(self, conversation_id: str) -> Job | None:
        """The newest job that asks for a decision."""
        jobs = self._jobs.get(conversation_id, {}).values()
        return next((job for job in jobs if job["phase"] == "waiting_for_approval"), None)

    def waiting_on(self, conversation_id: str, interrupt_id: str | None) -> Job | None:
        """The job that asks for a decision on ``interrupt_id``."""
        for job in self._jobs.get(conversation_id, {}).values():
            asks = job["phase"] == "waiting_for_approval"
            if asks and interrupt_id and _action(job).get("interrupt_id") == interrupt_id:
                return job
        return None

    def take_changed_replies(self, conversation_id: str) -> list[str]:
        """Saved messages that changed since they were last read. Reported once."""
        return self._changed.pop(conversation_id, [])


_KEEPS_GOING = (
    "You can close this page and the work goes on. Tools on your computer need "
    "the local sidecar to stay connected."
)

_PHASES: dict[str, tuple[str, str, str]] = {
    "queued": ("Queued", _KEEPS_GOING, ":material/schedule:"),
    "working": ("Working in the background", _KEEPS_GOING, ":material/progress_activity:"),
    "waiting_for_approval": (
        "Waiting for your approval",
        "Nothing more happens until you decide.",
        ":material/front_hand:",
    ),
    "waiting_for_device": (
        "Waiting for your device",
        "Start the local sidecar on the computer this was sent from, then resume.",
        ":material/devices:",
    ),
    "waiting_to_continue": (
        "Paused at the execution limit",
        "The answer so far is saved.",
        ":material/pause_circle:",
    ),
    "needs_review": (
        "Check before you go on",
        "A tool may have made a change that could not be confirmed. It was not "
        "repeated. Check the result yourself before asking for it again.",
        ":material/warning:",
    ),
}


def _describe_ending(job: Mapping[str, Any]) -> Description:
    reason = str(job.get("terminal_reason") or "")
    if job.get("status") == "failed":
        detail = f"Reason: {reason}" if reason else "It ended before it was done."
        return Description("Failed", detail, ":material/error:")
    if job.get("status") == "stopped" or reason.startswith("stopped"):
        return Description("Stopped", "What was saved is above.", ":material/stop_circle:")
    if reason == "turn_budget_exhausted":
        detail = "The task used all the work it was allowed. What it has is above."
        return Description("Finished early", detail, ":material/hourglass_bottom:")
    return Description("Finished", "The answer is above.", ":material/check_circle:")


def describe(job: Mapping[str, Any]) -> Description:
    """A job in the user's words."""
    phase = str(job.get("phase"))
    if phase == "finished":
        return _describe_ending(job)
    if job.get("status") == "stop_requested":
        return Description(
            "Stopping", "Waiting for the current step to end.", ":material/hourglass_top:"
        )
    # A phase this client has not heard of belongs to a job that is still going.
    label, detail, icon = _PHASES.get(phase, _PHASES["working"])
    tools = _action(job).get("tool_names") or []
    if phase == "waiting_for_approval" and tools:
        detail = f"It wants to use {', '.join(tools)}. {detail}"
    return Description(label, detail, icon)
