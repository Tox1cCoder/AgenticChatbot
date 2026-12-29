"""The background JSON contract, over HTTP, through the API and the sidecar.

What a client depends on: a ``202`` with somewhere to poll, one projection of a
job everywhere, refusals it can act on, and the same answer from either origin.
Storage is proven in ``tests/integration/test_background_submission_postgres.py``.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from dependency_injector import providers
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.messages import router as messages_router
from app.core.auth import get_current_user_id
from app.core.config import Settings
from app.core.container import Container, setup_auto_injection
from app.core.exceptions import (
    BackgroundUnavailableError,
    ConversationTurnConflictError,
    IdempotencyKeyConflictError,
    ResourceNotFoundException,
)
from app.models.enums import MessageRole
from app.models.generation import GenerationStatus
from app.schemas.generation import GenerationSnapshot
from app.schemas.message import BackgroundSubmit
from app.services.background_generation import RecentJobs, submission_digest
from app.services.generation_control_service import (
    GenerationNotFound,
    IllegalTransition,
    StaleCommand,
)
from app.utils.exception_handler import register_exception_handlers
from client_backend.api import common as sidecar_common
from client_backend.api import messages as sidecar_messages
from client_backend.core.auth import require_local_session

CONVERSATION_ID = UUID("00000000-0000-4000-8000-000000000001")
GENERATION_ID = UUID("33333333-3333-4333-8333-333333333333")
#: The request the plan names, byte for byte.
REQUEST = {
    "conversationId": "00000000-0000-4000-8000-000000000001",
    "content": "Review the uploaded report",
    "idempotencyKey": "send-intent-0001",
    "responseMode": "auto",
}


@pytest.fixture(autouse=True)
def _restore_wiring():
    setup_auto_injection(Container)
    yield
    setup_auto_injection(Container)


class _Jobs:
    """Records what each route asked for."""

    def __init__(self) -> None:
        self.submitted: list[tuple[UUID, BackgroundSubmit]] = []
        self.listed: list[dict[str, Any]] = []
        self.commands: list[tuple[str, UUID, UUID, Any]] = []
        self.error: Exception | None = None
        self.accepting = True

    async def resume(self, *, user_id: UUID, generation_id: UUID, request: Any) -> Any:
        return self._command("resume", user_id, generation_id, request)

    async def continue_(self, *, user_id: UUID, generation_id: UUID, request: Any) -> Any:
        return self._command("continue", user_id, generation_id, request)

    def _command(self, *command: Any) -> GenerationSnapshot:
        if self.error is not None:
            raise self.error
        self.commands.append(command)
        return _snapshot()

    async def submit(self, *, user_id: UUID, request: BackgroundSubmit) -> GenerationSnapshot:
        if self.error is not None:
            raise self.error
        self.submitted.append((user_id, request))
        return _snapshot()

    async def recent(self, **kwargs: Any) -> RecentJobs:
        if self.error is not None:
            raise self.error
        self.listed.append(kwargs)
        return RecentJobs(items=[_snapshot()], next_before=GENERATION_ID)


def _snapshot() -> GenerationSnapshot:
    return GenerationSnapshot(
        generation_id=GENERATION_ID,
        logical_turn_id="turn-1",
        conversation_id=CONVERSATION_ID,
        status=GenerationStatus.STARTING,
        version=1,
        execution_epoch=0,
        execution_mode="background",
        phase="queued",
    )


@pytest.fixture()
def jobs():
    service = _Jobs()
    with Container.background_generation_service.override(providers.Object(service)):
        yield service


@pytest.fixture()
def server(jobs) -> TestClient:
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(messages_router)
    app.dependency_overrides[get_current_user_id] = lambda: UUID(int=7)
    return TestClient(app)


class _Bridge:
    def is_connected(self) -> bool:
        return True

    def get_registered_device_id(self) -> str:
        return "00000000-0000-4000-8000-0000000000d1"


class _Upstream:
    """The sidecar's server client, wired to the real API application."""

    def __init__(self, server: TestClient) -> None:
        self._server = server

    async def request_response(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        response = self._server.request(method, path, **kwargs)
        if response.status_code >= 400:
            body = response.json()
            raise sidecar_messages.ServerAPIError(
                body["message"], status_code=response.status_code, detail=body
            )
        return response


@pytest.fixture()
def sidecar(server, monkeypatch) -> TestClient:
    async def _connected() -> None:
        return None

    upstream = _Upstream(server)
    monkeypatch.setattr(sidecar_messages, "get_server_client", lambda: upstream)
    monkeypatch.setattr(
        sidecar_messages, "_ensure_runtime_bridge_for_message_flow", _connected
    )
    monkeypatch.setattr(sidecar_common, "get_runtime_bridge", _Bridge)
    app = FastAPI()
    app.include_router(sidecar_messages.router)
    app.dependency_overrides[require_local_session] = lambda: None
    return TestClient(app)


# --- both origins ------------------------------------------------------------


@pytest.mark.parametrize("origin", ["server", "sidecar"])
def test_a_submission_is_accepted_with_somewhere_to_poll(origin, request, jobs):
    client = request.getfixturevalue(origin)

    response = client.post("/messages/background", json=REQUEST)

    assert response.status_code == 202
    body = response.json()["data"]
    assert body["generationId"] == str(GENERATION_ID)
    assert (body["executionMode"], body["phase"]) == ("background", "queued")
    assert body["statusUrl"] == (
        f"/messages/generations/{GENERATION_ID}?conversation_id={CONVERSATION_ID}"
    )
    ((_, submitted),) = jobs.submitted
    assert submitted.content == REQUEST["content"]
    assert submitted.idempotency_key == REQUEST["idempotencyKey"]


@pytest.mark.parametrize("origin", ["server", "sidecar"])
def test_recent_jobs_are_listed_through_either_origin(origin, request, jobs):
    client = request.getfixturevalue(origin)

    response = client.get(
        "/messages/background",
        params={"conversation_id": str(CONVERSATION_ID), "limit": 5, "before": str(GENERATION_ID)},
    )

    assert response.status_code == 200
    data = response.json()["data"]
    assert [job["generationId"] for job in data["items"]] == [str(GENERATION_ID)]
    assert data["nextBefore"] == str(GENERATION_ID)
    assert jobs.listed == [
        {
            "user_id": UUID(int=7),
            "conversation_id": CONVERSATION_ID,
            "limit": 5,
            "before": GENERATION_ID,
        }
    ]


@pytest.mark.parametrize("origin", ["server", "sidecar"])
def test_a_refusal_keeps_its_status_through_either_origin(origin, request, jobs):
    client = request.getfixturevalue(origin)
    jobs.error = BackgroundUnavailableError()

    response = client.post("/messages/background", json=REQUEST)

    assert response.status_code == 503
    assert "background_unavailable" in response.text


def test_the_sidecar_stamps_its_own_device(sidecar, jobs):
    """A device id is a claim about where the request came from; only it knows."""
    foreign = str(uuid4())

    sidecar.post("/messages/background", json={**REQUEST, "deviceId": foreign})

    ((_, submitted),) = jobs.submitted
    assert str(submitted.device_id) == _Bridge().get_registered_device_id()


# --- the server's own contract -------------------------------------------------


def test_nothing_internal_crosses_the_boundary(server):
    text = server.post("/messages/background", json=REQUEST).text

    for leaked in ("lease", "checkpoint", "digest", "submissionKey", "dispatch", "receipt"):
        assert leaked not in text


def test_the_list_defaults_to_twenty_and_stops_at_a_hundred(server, jobs):
    params = {"conversation_id": str(CONVERSATION_ID)}

    server.get("/messages/background", params=params)
    too_many = server.get("/messages/background", params={**params, "limit": 101})

    assert jobs.listed[0]["limit"] == 20
    assert too_many.status_code == 422


def test_background_is_not_read_as_a_message_id(server, jobs):
    response = server.get(
        "/messages/background", params={"conversation_id": str(CONVERSATION_ID)}
    )

    assert response.status_code == 200
    assert jobs.listed


def test_a_foreign_conversation_is_a_404(server, jobs):
    jobs.error = ResourceNotFoundException()

    assert server.post("/messages/background", json=REQUEST).status_code == 404


@pytest.mark.parametrize(
    "broken",
    [
        {"idempotencyKey": "short"},
        {"idempotencyKey": "k" * 161},
        {"idempotencyKey": None},
        {"idempotencyKey": " " * 12},
        {"content": ""},
        {"role": 2},
        {"responseMode": "sometimes"},
    ],
)
def test_an_invalid_submission_is_refused_before_the_service(server, jobs, broken):
    response = server.post("/messages/background", json={**REQUEST, **broken})

    assert response.status_code == 422
    assert jobs.submitted == []


# --- answering a parked job ----------------------------------------------------

COMMAND = {
    "conversationId": str(CONVERSATION_ID),
    "expectedVersion": 4,
    "idempotencyKey": "answer-intent-0001",
}
RESUME = {
    **COMMAND,
    "interruptId": "interrupt-1",
    "decisions": [{"type": "approve", "toolCallId": "call-1"}],
}
CONTINUE = {**COMMAND, "continuationId": str(UUID(int=9))}
COMMANDS = pytest.mark.parametrize(("name", "body"), [("resume", RESUME), ("continue", CONTINUE)])


def _path(name: str) -> str:
    return f"/messages/background/{GENERATION_ID}/{name}"


@COMMANDS
def test_an_accepted_command_is_a_202_with_the_job(server, jobs, name, body):
    response = server.post(_path(name), json=body)

    assert response.status_code == 202
    assert response.json()["data"]["generationId"] == str(GENERATION_ID)
    ((asked, user_id, generation_id, request),) = jobs.commands
    assert (asked, user_id, generation_id) == (name, UUID(int=7), GENERATION_ID)
    assert (request.expected_version, request.idempotency_key) == (4, "answer-intent-0001")


@COMMANDS
@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (GenerationNotFound("gone"), 404, "GENERATION_NOT_FOUND"),
        (StaleCommand("moved on"), 409, StaleCommand.code),
        (IllegalTransition("not paused"), 409, IllegalTransition.code),
        (
            IllegalTransition("new head", detail={"reason": "conversation_moved_on"}),
            409,
            "conversation_moved_on",
        ),
    ],
)
def test_a_refused_command_says_why(server, jobs, name, body, error, status, code):
    jobs.error = error

    response = server.post(_path(name), json=body)

    assert response.status_code == status
    assert code in response.text


@COMMANDS
@pytest.mark.parametrize("missing", ["conversationId", "expectedVersion", "idempotencyKey"])
def test_a_command_must_be_fenced_and_keyed(server, jobs, name, body, missing):
    unfenced = {key: value for key, value in body.items() if key != missing}

    assert server.post(_path(name), json=unfenced).status_code == 422
    assert jobs.commands == []


# --- what counts as the same send -----------------------------------------------


def _request(**overrides: Any) -> BackgroundSubmit:
    return BackgroundSubmit.model_validate({**REQUEST, **overrides})


def test_a_send_is_always_a_user_message():
    assert _request().role is MessageRole.user


def test_the_digest_ignores_the_key_and_the_spelling_of_defaults():
    assert submission_digest(_request()) == submission_digest(
        _request(idempotencyKey="another-key-0001", attachments=[], modelConfig=None)
    )


def test_the_digest_reads_uploads_by_content():
    """A retry re-encodes the same file; a data URL and bare base64 are one image."""
    bare = [{"name": "a.png", "mime": "image/png", "data": "aGVsbG8="}]
    data_url = [{"name": "a.png", "mime": "image/png", "data": "data:image/png;base64,aGVsbG8="}]
    other = [{"name": "a.png", "mime": "image/png", "data": "d29ybGQ="}]

    assert submission_digest(_request(attachments=bare)) == submission_digest(
        _request(attachments=data_url)
    )
    assert submission_digest(_request(attachments=bare)) != submission_digest(
        _request(attachments=other)
    )


@pytest.mark.parametrize(
    "changed",
    [
        {"content": "Review the uploaded report "},
        {"responseMode": "answer_only"},
        {"deviceId": "00000000-0000-4000-8000-0000000000d1"},
        {"attachments": [{"image_id": "00000000-0000-4000-8000-00000000000a"}]},
        {"inlineRichResponseV1": True},
    ],
)
def test_the_digest_changes_with_anything_that_changes_the_turn(changed):
    assert submission_digest(_request()) != submission_digest(_request(**changed))


@pytest.mark.parametrize("origin", ["server", "sidecar"])
@pytest.mark.parametrize("accepting", [True, False])
def test_a_client_can_ask_whether_new_work_is_taken(origin, request, jobs, accepting):
    """Asked before there is a conversation, so it cannot be part of a job list."""
    jobs.accepting = accepting

    response = request.getfixturevalue(origin).get("/messages/background/capabilities")

    assert response.status_code == 200
    assert response.json()["data"] == {"enabled": accepting}


def test_background_chat_ships_switched_off():
    assert Settings.model_fields["background_chat_enabled"].default is False


# --- what an operator sees ----------------------------------------------------------


@COMMANDS
def test_a_refused_command_is_counted_by_its_code(server, jobs, monkeypatch, name, body):
    counted: list[str] = []
    monkeypatch.setattr("app.api.messages.count_conflict", counted.append)
    jobs.error = StaleCommand("the job has moved on")
    server.post(f"/messages/background/{GENERATION_ID}/{name}", json=body)
    jobs.error = IllegalTransition("newer messages", detail={"reason": "conversation_moved_on"})
    server.post(f"/messages/background/{GENERATION_ID}/{name}", json=body)
    jobs.error = IdempotencyKeyConflictError()
    server.post(f"/messages/background/{GENERATION_ID}/{name}", json=body)
    jobs.error = GenerationNotFound("no such job")
    server.post(f"/messages/background/{GENERATION_ID}/{name}", json=body)
    jobs.error = None
    server.post(f"/messages/background/{GENERATION_ID}/{name}", json=body)

    assert counted == ["stale_command", "conversation_moved_on", "idempotency_key_conflict"]


def test_a_refused_send_is_counted_by_its_code(server, jobs, monkeypatch):
    counted: list[str] = []
    monkeypatch.setattr("app.api.messages.count_conflict", counted.append)
    jobs.error = ConversationTurnConflictError()

    assert server.post("/messages/background", json=REQUEST).status_code == 409

    assert counted == ["conversation_turn_conflict"]


def test_a_send_refused_for_another_reason_is_no_conflict(server, jobs, monkeypatch):
    counted: list[str] = []
    monkeypatch.setattr("app.api.messages.count_conflict", counted.append)
    jobs.error = BackgroundUnavailableError()

    assert server.post("/messages/background", json=REQUEST).status_code == 503

    assert counted == []
