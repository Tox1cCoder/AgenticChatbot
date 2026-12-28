"""A server of background jobs for client tests, and the ways its replies get lost."""

from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from app.schemas.message import (
    BackgroundContinueRequest,
    BackgroundJobResponse,
    BackgroundResumeRequest,
    BackgroundSubmit,
    StopGenerationRequest,
)
from app.ui.background_jobs import BackgroundJobs, Reply

CONVERSATION = "827faf55-1041-4357-9e1a-0f7d031fa546"
OTHER_CONVERSATION = "9b2f6c7e-2222-4333-8444-555555555555"


_JOB_FIELDS = {field.alias or name for name, field in BackgroundJobResponse.model_fields.items()}
_BODIES = {
    "background": BackgroundSubmit,
    "resume": BackgroundResumeRequest,
    "continue": BackgroundContinueRequest,
    "stop": StopGenerationRequest,
}


def _check_body(path: str, body: dict[str, Any]) -> None:
    """Refuse what the API would refuse. Tests use short names where it has UUIDs."""
    named = {"generationId", "continuationId"}
    real = {key: str(UUID(int=1)) if key in named else value for key, value in body.items()}
    _BODIES[path.rsplit("/", 1)[-1]].model_validate(real)


class JobServer:
    """Accepts a key once, as the API does, and reports what it stored."""

    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self.keys: dict[str, str] = {}
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        #: What happens to the next replies: ``lost`` after the work is done,
        #: ``down`` before it starts, or a :class:`Reply` to give instead.
        self.next: list[Any] = []

    # -- what a test arranges ------------------------------------------------

    def job(self, conversation: str = CONVERSATION, **facts: Any) -> dict[str, Any]:
        number = len(self.jobs) + 1
        job = {
            "generationId": f"gen-{number}",
            "conversationId": conversation,
            "status": "starting",
            "phase": "queued",
            "version": 1,
            "executionMode": "background",
            "continuationAvailable": False,
            "continuationId": None,
            "assistantMessageId": None,
            "terminalReason": None,
            "pendingAction": None,
            **facts,
        }
        assert set(job) <= _JOB_FIELDS
        self.jobs[job["generationId"]] = job
        return job

    def move(self, job: dict[str, Any], phase: str, **facts: Any) -> None:
        job.update(phase=phase, version=job["version"] + 1, **facts)

    # -- what the client reaches ---------------------------------------------

    def send(self, method: str, path: str, body: dict[str, Any] | None = None) -> Reply:
        self.calls.append((method, path, body))
        happens = self.next.pop(0) if self.next else None
        if isinstance(happens, Reply):
            return happens
        if happens == "down":
            return Reply(None)
        reply = self._answer(method, path, body)
        return Reply(None) if happens == "lost" else reply

    def _answer(self, method: str, path: str, body: dict[str, Any] | None) -> Reply:
        url = urlsplit(path)
        if method == "POST":
            _check_body(url.path, body or {})
        asked = {key: values[0] for key, values in parse_qs(url.query).items()}
        if (method, url.path) == ("GET", "/messages/background"):
            found = [
                dict(job)
                for job in reversed(self.jobs.values())
                if job["conversationId"] == asked["conversation_id"]
            ]
            return _ok(200, {"items": found, "nextBefore": None})
        if (method, url.path) == ("POST", "/messages/background"):
            return self._submit(body or {})
        if url.path == "/messages/stop":
            job = self.jobs[(body or {})["generationId"]]
            self.move(job, "working", status="stop_requested")
            return _ok(202, {"status": "stop_requested", "message": None})
        job = self.jobs.get(url.path.split("/")[3])
        if job is None:
            return refusal(404, "GENERATION_NOT_FOUND")
        if method == "GET":
            return _ok(200, dict(job))
        if (body or {})["expectedVersion"] != job["version"]:
            return refusal(409, "stale_command", "The job has moved on.")
        self.move(job, "queued", status="running", pendingAction=None)
        return _ok(202, dict(job))

    def _submit(self, body: dict[str, Any]) -> Reply:
        key = body["idempotencyKey"]
        if key not in self.keys:
            busy = {"queued", "working"}
            if any(
                job["phase"] in busy and job["conversationId"] == body["conversationId"]
                for job in self.jobs.values()
            ):
                return refusal(409, "conversation_turn_conflict")
            self.keys[key] = self.job(body["conversationId"])["generationId"]
        return _ok(202, dict(self.jobs[self.keys[key]]))

    def sent(self, path: str, method: str = "POST") -> list[dict[str, Any] | None]:
        return [body for m, p, body in self.calls if m == method and p.startswith(path)]


def _ok(status: int, data: Any) -> Reply:
    return Reply(status, {"success": True, "data": data})


def refusal(status: int, code: str, message: str = "No.") -> Reply:
    return Reply(status, {"success": False, "code": code, "message": message})


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def browser_tab(
    server: JobServer, clock: Clock | None = None
) -> tuple[dict[str, Any], BackgroundJobs]:
    """A tab with its own, empty session state."""
    state: dict[str, Any] = {}
    return state, BackgroundJobs(state, server.send, clock=clock or Clock())
