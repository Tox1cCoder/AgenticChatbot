"""A person with a browser, and the computer beside them.

Neither shares anything with the application but HTTP and a WebSocket.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

import httpx
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from tests.background_stack.world import World

PASSWORD = "Passw0rd!234"
#: Phases in which a client goes on polling.
RUNNING = {"queued", "working"}


class Person:
    """One signed-in browser. ``again()`` is the same person in another one."""

    def __init__(self, url: str, email: str | None = None) -> None:
        self._url = url
        self._http = httpx.Client(base_url=url, timeout=60)
        self.email = email or f"{uuid4().hex[:12]}@example.com"
        if email is None:
            name = self.email.split("@")[0]
            self.post("/auth/signup", username=name, email=self.email, password=PASSWORD)
        tokens = self.post("/auth/login", email=self.email, password=PASSWORD)
        self._http.headers["Authorization"] = f"Bearer {tokens['accessToken']}"

    def again(self) -> Person:
        return Person(self._url, self.email)

    def close(self) -> None:
        self._http.close()

    def send(self, method: str, path: str, **options: Any) -> httpx.Response:
        return self._http.request(method, path, **options)

    def post(self, path: str, **body: Any) -> Any:
        return self._data(self.send("POST", path, json=body))

    def get(self, path: str, **query: Any) -> Any:
        return self._data(self.send("GET", path, params=query))

    @staticmethod
    def _data(response: httpx.Response) -> Any:
        said = f"{response.request.url}: {response.status_code} {response.text}"
        assert response.is_success, said
        payload = response.json()
        return payload.get("data", payload) if isinstance(payload, dict) else payload

    # --- a conversation ---------------------------------------------------------------

    def conversation(self, **options: Any) -> str:
        return self.post("/conversations/", title="A conversation", **options)["id"]

    def submission(self, conversation: str, text: str, **options: Any) -> dict[str, Any]:
        """The body of a submit, with a new key."""
        key = f"send-{uuid4()}"
        return {"conversationId": conversation, "content": text, "idempotencyKey": key, **options}

    def submit(self, conversation: str, text: str, **options: Any) -> dict[str, Any]:
        return self.post("/messages/background", **self.submission(conversation, text, **options))

    def job(self, job: dict[str, Any]) -> dict[str, Any]:
        return self.get(
            f"/messages/generations/{job['generationId']}", conversation_id=job["conversationId"]
        )

    def follow(self, job: dict[str, Any], *phases: str, timeout: float = 60) -> dict[str, Any]:
        """Poll until the job is in one of ``phases``, or by default until it rests."""
        deadline = time.monotonic() + timeout
        while True:
            current = self.job(job)
            if current["phase"] in phases or not phases and current["phase"] not in RUNNING:
                return current
            if time.monotonic() > deadline:
                raise AssertionError(f"expected {phases or 'a rest'} within {timeout} s: {current}")
            time.sleep(0.1)

    def history(self, conversation: str) -> list[dict[str, Any]]:
        """Every saved message, oldest first."""
        page = self.get(f"/conversations/{conversation}/messages", limit=100)
        return sorted(page["items"], key=lambda message: message["createdAt"])

    # --- commands ---------------------------------------------------------------------

    def command(self, action: str, job: dict[str, Any], **fields: Any) -> httpx.Response:
        body = {
            "conversationId": job["conversationId"],
            "expectedVersion": job["version"],
            "idempotencyKey": f"{action}-{uuid4()}",
            **fields,
        }
        if action == "stop":
            path = "/messages/stop"
            body["generationId"] = job["generationId"]
        else:
            path = f"/messages/background/{job['generationId']}/{action}"
        return self.send("POST", path, json=body)

    def decide(self, job: dict[str, Any], decision: str = "approve", **fields: Any) -> Any:
        """Answer every call of the request that is open, as the saved message lists them."""
        message = self.get(f"/messages/{job['assistantMessageId']}")
        shown = message["messageMetadata"]["interrupt"]
        assert shown["interrupt_id"] == job["pendingAction"]["interruptId"]
        decisions = [
            {"type": decision, "toolCallId": request["tool_call_id"]}
            for request in shown["action_requests"]
        ]
        response = self.command(
            "resume", job, interruptId=shown["interrupt_id"], decisions=decisions, **fields
        )
        return self._data(response)


class Computer:
    """The person's sidecar: registered, connected by WebSocket, with a few tools."""

    def __init__(self, person: Person, world: World, *tools: dict[str, Any]) -> None:
        self._person = person
        self._world = world
        self._tools = list(tools)
        self._name = f"computer-{uuid4().hex[:8]}"
        self.id = ""
        self.skills: list[dict[str, Any]] = []
        self.received: list[dict[str, Any]] = []
        #: Called with each request before it is carried out.
        self.on_request: Callable[[dict[str, Any]], None] = lambda _request: None
        #: Called when it was, before it is reported. ``False`` reports nothing.
        self.on_done: Callable[[dict[str, Any]], bool | None] = lambda _request: None
        self._socket: Any = None
        self._thread: threading.Thread | None = None

    def connect(self) -> None:
        registered = self._person.post(
            "/client-devices/register",
            device_identifier=self._name,
            display_name=self._name,
            platform="windows",
            app_version="1.0.0",
            runtime_version="1.0.0",
            capabilities={"mcp": True, "skills": True},
        )
        self.id, session = registered["device_id"], registered["session_id"]
        address = self._person._url.replace("http", "ws", 1)
        self._socket = connect(
            f"{address}/device-runtime/{self.id}/connect",
            additional_headers={"X-Device-Session-Id": session},
        )
        json.loads(self._socket.recv(timeout=30))
        self._thread = threading.Thread(target=self._serve, args=(self._socket,), daemon=True)
        self._thread.start()
        response = self._person.send(
            "PUT",
            f"/client-devices/{self.id}/tool-catalog",
            json={"device_id": self.id, "catalog": {"tools": self._tools}},
        )
        assert response.is_success, response.text
        response = self._person.send(
            "PUT",
            f"/client-devices/{self.id}/skill-catalog",
            json={"device_id": self.id, "catalog": {"skills": self.skills}},
        )
        assert response.is_success, response.text

    def disconnect(self) -> None:
        with contextlib.suppress(Exception):
            self._socket.close()

    def _serve(self, socket: Any) -> None:
        with contextlib.suppress(ConnectionClosed, OSError):
            while True:
                try:
                    message = json.loads(socket.recv(timeout=5))
                except TimeoutError:
                    socket.send(json.dumps({"type": "heartbeat"}))
                    continue
                if message.get("type") == "tool_request":
                    self._answer(socket, message)

    def _answer(self, socket: Any, request: dict[str, Any]) -> None:
        self.received.append(request)
        self.on_request(request)
        text = str(request["arguments"].get("text", ""))
        self._world.accept_now(request["tool_name"], text)
        if self.on_done(request) is False:
            return
        result = {
            "type": "tool_result",
            "request_id": request["request_id"],
            "success": True,
            "result": f"Done: {text}",
            "execution_time_ms": 1,
        }
        socket.send(json.dumps(result))
