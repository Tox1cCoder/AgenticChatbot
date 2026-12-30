"""Background work in the real Streamlit page, against a server of jobs.

The page runs under Streamlit's own test runner, so what is asserted is what a
person would see. Only the HTTP session is replaced.
"""

from __future__ import annotations

import json
import types
from typing import Any

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ElementTree

from app.ui import sidecar_session
from tests.background_jobs_support import (
    CONVERSATION,
    OTHER_CONVERSATION,
    JobServer,
    refusal,
)

QUESTION = "Review the uploaded report"
RUN_IN_BACKGROUND = "run_in_background"
DOT = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5E"
    "rkJggg=="
)
REVIEWED = {"title": "Report review", "createdAt": "2026-12-28T10:00:00Z"}


class _Api:
    """The sidecar, as the page's HTTP session: jobs, history and little else."""

    def __init__(self) -> None:
        self.jobs = JobServer()
        self.enabled = True
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        self.unauthorized = False

    def message(self, message_id: str, content: str, *, sender: int = 2, **metadata: Any) -> None:
        """Save a message, replacing the one with this id."""
        saved = self.history.setdefault(CONVERSATION, [])
        row = {
            "id": message_id,
            "conversationId": CONVERSATION,
            "sender": sender,
            "content": content,
            "createdAt": f"2026-12-28T10:00:{len(saved):02d}Z",
            "messageMetadata": metadata,
        }
        for place, existing in enumerate(saved):
            if existing["id"] == message_id:
                saved[place] = {**row, "createdAt": existing["createdAt"]}
                return
        saved.append(row)

    # -- the HTTP session ----------------------------------------------------

    def mount(self, *_args: Any) -> None:
        return None

    def get(self, url: str, **kwargs: Any) -> requests.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> requests.Response:
        return self.request("POST", url, **kwargs)

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        path = "/" + url.split("/", 3)[3]
        body = kwargs.get("json")
        self.requests.append((method, path, body))
        status, payload = self._answer(method, path, body)
        response = requests.Response()
        response.status_code = status
        content = json.dumps(payload)
        if path == "/messages/stream":
            content = f"data: {content}"
        # What a transport would have filled in.
        response._content, response._content_consumed = content.encode(), True  # noqa: SLF001
        return response

    def _answer(self, method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if path.startswith("/users/"):
            return 200, {"success": True, "data": {"username": "user", "email": "u@test"}}
        if path == "/messages/stream":
            return 200, {"type": "error", "error": "Enough for this test."}
        if path == "/messages/background/capabilities":
            return 200, {"success": True, "data": {"enabled": self.enabled}}
        if self.unauthorized and path.startswith("/messages/"):
            return 401, {"success": False, "code": "unauthenticated", "message": "Sign in."}
        if path.startswith(("/messages/background", "/messages/generations", "/messages/stop")):
            known = len(self.jobs.jobs)
            reply = self.jobs.send(method, path, body)
            if (method, path) == ("POST", "/messages/background") and len(self.jobs.jobs) > known:
                self.message(f"u-{known + 1}", body["content"], sender=1)
            if reply.status is None:
                raise requests.exceptions.ReadTimeout("gone")
            return reply.status, reply.payload
        if path.startswith("/messages/") and method == "GET":
            return self._one_message(path.removeprefix("/messages/"))
        if "/messages?" in path:
            return self._page(path.split("/")[2])
        if path.startswith("/conversations/") and path.count("/") == 2 and "?" not in path:
            return 200, {"success": True, "data": {**REVIEWED, "id": CONVERSATION}}
        return 200, {"success": True, "data": {"items": [], "meta": {}}}

    def _one_message(self, message_id: str) -> tuple[int, dict[str, Any]]:
        for row in self.history.get(CONVERSATION, []):
            if row["id"] == message_id:
                return 200, {"success": True, "data": row}
        return 404, {"success": False, "code": "http_error", "message": "Not found"}

    def _page(self, conversation: str) -> tuple[int, dict[str, Any]]:
        newest = list(reversed(self.history.get(conversation, [])))[:10]
        meta = {"currentPage": 1, "lastPage": 1}
        return 200, {"success": True, "data": {"items": newest, "meta": meta}}

    def asked(self, method: str, path: str) -> list[Any]:
        return [body for m, p, body in self.requests if m == method and p.startswith(path)]


@pytest.fixture
def api(monkeypatch) -> _Api:
    api = _Api()
    monkeypatch.setattr(sidecar_session, "SidecarSession", lambda _url: api)
    # Shared by every page in the process, and so by every test.
    st.cache_resource.clear()
    st.cache_data.clear()
    yield api
    st.cache_resource.clear()
    st.cache_data.clear()


def _open(conversation: str = CONVERSATION) -> AppTest:
    """A browser session that knows who is signed in and nothing else."""
    page = AppTest.from_file("../demo.py", default_timeout=60)
    page.session_state["auth_token"] = "token"
    page.session_state["current_user_id"] = "user"
    page.session_state["show_login"] = False
    page.session_state["current_conversation_id"] = conversation
    return _run(page)


def _run(page: AppTest) -> AppTest:
    """Run the page, then once more: the runner keeps what an ``st.rerun`` replaced."""
    page.run()
    assert not page.exception
    page.toasts_shown = [toast.value for toast in page.toast]
    # Without this it would submit the replaced widgets too.
    page._tree = ElementTree()  # noqa: SLF001
    page._tree._runner = page  # noqa: SLF001
    page.run()
    assert not page.exception
    return page


def _send(page: AppTest, text: str = QUESTION) -> AppTest:
    page.toggle(key=RUN_IN_BACKGROUND).set_value(True)
    page.text_area(key=f"msg_input_{page.session_state['current_conversation_id']}").set_value(text)
    return _press(page, "\nSend")


def _visit(page: AppTest, conversation: str) -> AppTest:
    """Open another conversation, as the sidebar does."""
    page.session_state["current_conversation_id"] = conversation
    page.session_state["messages"] = []
    page.session_state["conversation_messages_page"] = 0
    return _run(page)


def _press(page: AppTest, label: str) -> AppTest:
    next(button for button in page.button if button.label == label).click()
    return _run(page)


def _labels(page: AppTest) -> list[str]:
    return [button.label for button in page.button]


def _text(page: AppTest) -> str:
    parts = [*page.markdown, *page.caption, *page.info, *page.warning, *page.error, *page.success]
    return "\n".join(str(part.value) for part in parts)


def _time_passes(page: AppTest) -> AppTest:
    """The next look at running jobs is due, as when the fragment ticks."""
    for schedule in page.session_state["background_jobs"]["polls"].values():
        schedule["due"] = 0.0
    return _run(page)


def _finish(api: _Api, answer: str = "The report is sound.") -> None:
    api.message("m-1", answer)
    job = api.jobs.jobs["gen-1"]
    api.jobs.move(job, "finished", status="completed", assistantMessageId="m-1")


# --- offering it --------------------------------------------------------------


def test_background_is_offered_only_where_the_server_takes_it(api):
    assert _open().toggle(key=RUN_IN_BACKGROUND).value is False

    api.enabled = False
    st.cache_data.clear()
    assert RUN_IN_BACKGROUND not in [toggle.key for toggle in _open().toggle]


def test_an_ordinary_send_still_streams(api):
    page = _open()
    page.text_area(key=f"msg_input_{CONVERSATION}").set_value(QUESTION)
    _press(page, "\nSend")

    assert len(api.asked("POST", "/messages/stream")) == 1
    assert api.asked("POST", "/messages/background") == []


# --- sending and coming back --------------------------------------------------


def test_a_background_send_shows_the_work_and_says_it_goes_on(api):
    page = _send(_open())

    ((body),) = api.asked("POST", "/messages/background")
    assert (body["content"], body["conversationId"]) == (QUESTION, CONVERSATION)
    assert body["inlineRichResponseV1"] is True
    assert api.asked("POST", "/messages/stream") == []
    assert [row["content"] for row in page.session_state["messages"]] == [QUESTION]
    assert "Queued" in _text(page)
    assert "You can close this page" in _text(page)
    assert "Stop" in _labels(page)
    assert "\nSend" not in _labels(page)


def test_images_go_with_the_message_and_stay_if_it_is_refused(api):
    image = {"token": "t-1", "name": "dot.png", "mime": "image/png", "data": DOT}
    page = _open()
    page.session_state["pending_image_attachments"] = [image]
    api.jobs.next = [refusal(409, "conversation_turn_conflict")]

    page = _send(page)
    assert page.session_state["pending_image_attachments"] == [image]

    page = _send(page)
    assert page.session_state["pending_image_attachments"] == []
    assert [body["attachments"] for body in api.asked("POST", "/messages/background")] == [
        [image],
        [image],
    ]


def test_the_page_changes_as_soon_as_the_work_ends(api):
    """Without a click: only the part that follows the job runs on its own."""
    page = _send(_open())
    _finish(api)
    page.session_state["background_jobs"]["polls"][CONVERSATION]["due"] = 0.0

    page.run()

    assert "The report is sound." in _text(page)


def test_an_answer_that_arrives_is_shown_once(api):
    page = _send(_open())
    usage_version = page.session_state["usage_cache_version"]
    _finish(api)

    page = _run(_run(_time_passes(page)))

    assert _text(page).count("The report is sound.") == 1
    assert page.session_state["usage_cache_version"] == usage_version + 1
    assert [row["id"] for row in page.session_state["messages"]] == ["u-1", "m-1"]
    assert "\nSend" in _labels(page)
    assert len(api.asked("POST", "/messages/background")) == 1
    settled = len(api.asked("GET", "/messages/generations"))
    _run(page)
    assert len(api.asked("GET", "/messages/generations")) == settled


def test_an_accepted_send_with_a_lost_reply_is_one_message_in_every_tab(api):
    api.jobs.next = ["lost"]
    first = _send(_open())
    second = _open()

    for page in (first, second):
        assert "Queued" in _text(page)
        (job,) = page.session_state["background_jobs"]["jobs"][CONVERSATION]
        assert job == "gen-1"
    assert len(api.jobs.jobs) == 1

    _finish(api)
    for page in (first, second):
        assert _text(_time_passes(page)).count("The report is sound.") == 1


def test_an_unanswered_send_is_kept_until_the_user_says(api):
    page = _open()
    api.jobs.next = ["down", "down"]
    page = _send(page)

    assert QUESTION in _text(page)
    assert "\nSend" not in _labels(page)

    page = _press(page, "Check again")
    first, again = api.asked("POST", "/messages/background")
    assert first["idempotencyKey"] == again["idempotencyKey"]
    assert "Queued" in _text(page)


def test_giving_up_on_a_send_returns_the_text(api):
    page = _open()
    api.jobs.next = ["down", "down"]
    page = _press(_send(page), "Edit the message")

    assert page.text_area(key=f"msg_input_{CONVERSATION}").value == QUESTION
    assert len(api.asked("POST", "/messages/background")) == 1


def test_a_refused_send_returns_the_text(api):
    page = _open()
    api.jobs.next = [refusal(409, "conversation_turn_conflict", "Another turn is running.")]
    page = _send(page)

    assert page.text_area(key=f"msg_input_{CONVERSATION}").value == QUESTION
    assert "Another turn is running." in page.toasts_shown


def test_a_send_refused_for_another_tabs_work_shows_that_work(api):
    page = _open()
    _send(_open(), "Asked elsewhere")

    page = _send(page)

    assert "Queued" in _text(page)
    assert "Asked elsewhere" in [row["content"] for row in page.session_state["messages"]]


def test_coming_back_shows_what_another_session_finished_meanwhile(api):
    page = _open()
    _visit(page, OTHER_CONVERSATION)
    api.message("m-1", "Written by another session.")
    api.jobs.job(phase="finished", status="completed", assistantMessageId="m-1")

    _visit(page, CONVERSATION)

    assert "Written by another session." in _text(page)


def test_switching_conversations_leaves_the_work_where_it_is(api):
    page = _visit(_send(_open()), OTHER_CONVERSATION)
    assert "Queued" not in _text(page)
    assert "\nSend" in _labels(page)

    _finish(api)
    _visit(page, CONVERSATION)

    assert _text(page).count("The report is sound.") == 1
    assert len(api.asked("POST", "/messages/background")) == 1


def test_the_title_given_meanwhile_is_picked_up(api):
    page = _open()
    page.session_state["conversations_list"] = [
        {"id": CONVERSATION, "title": "New Conversation", "createdAt": "2026-12-28T10:00:00Z"}
    ]
    page = _send(page)
    _finish(api)

    page = _time_passes(page)

    assert "# Report review" in _text(page)


def test_a_session_that_ended_shows_the_login_page(api):
    page = _send(_open())
    api.unauthorized = True

    page = _time_passes(page)

    assert page.session_state["show_login"] is True
    assert "background_jobs" not in page.session_state


# --- answering, stopping and going on ---------------------------------------------


def _asks(api: _Api, action: str = "send_email") -> dict[str, Any]:
    job = api.jobs.job(
        phase="waiting_for_approval",
        status="continuable",
        assistantMessageId="m-1",
        pendingAction={"kind": "approval", "interruptId": "int-1", "toolNames": [action]},
    )
    request = {"action": action, "args": {"to": "a"}, "tool_call_id": "call-1", "task_id": "call-1"}
    api.message(
        "m-1",
        "Approval needed",
        paused=True,
        pause_reason="tool_approval_required",
        thread_id="thread-1",
        interrupt={"interrupt_id": "int-1", "action_requests": [request]},
    )
    return job


@pytest.mark.parametrize(
    ("button", "decision"), [("Approve All", "approve"), ("Cancel All", "reject")]
)
def test_an_approval_can_be_answered_from_a_new_session(api, button, decision):
    _asks(api)
    page = _open()
    assert "send_email" in _text(page)

    page = _press(page, button)

    (body,) = api.asked("POST", "/messages/background/gen-1/resume")
    assert (body["interruptId"], body["expectedVersion"]) == ("int-1", 1)
    assert [(d["type"], d["tool_call_id"]) for d in body["decisions"]] == [(decision, "call-1")]
    assert api.asked("POST", "/messages/resume-interrupt") == []
    # The saved message still says "paused" until the job writes over it.
    assert button not in _labels(page)
    assert "Queued" in _text(page)


def test_an_approval_older_than_the_first_page_of_history_is_asked_for(api):
    _asks(api)
    for number in range(12):
        api.message(f"later-{number}", "Something else.")

    page = _open()

    assert "send_email" in _text(page)
    assert "Approve All" in _labels(page)


def test_a_question_the_job_no_longer_asks_is_not_put_to_the_user(api):
    """Approving what is on the page would approve what the job asks now."""
    job = _asks(api)
    job["pendingAction"] = {"kind": "approval", "interruptId": "int-2", "toolNames": ["wipe"]}

    page = _open()

    assert "Approve All" not in _labels(page)
    assert "Waiting for your approval" in _text(page)


def test_an_approval_answered_in_another_tab_is_not_answered_again(api):
    job = _asks(api)
    page = _open()
    api.jobs.move(job, "working", status="running", pendingAction=None)

    page = _press(page, "Approve All")

    assert "The job has moved on." in page.toasts_shown
    assert "Approve All" not in _labels(page)
    assert "Working in the background" in _text(page)


def test_a_second_approval_in_the_same_job_is_asked_for(api):
    job = _asks(api)
    page = _press(_open(), "Approve All")
    api.jobs.jobs.pop("gen-1")
    second = _asks(api, "delete_file")
    second.update(
        version=job["version"] + 2,
        pendingAction={"kind": "approval", "interruptId": "int-2", "toolNames": ["delete_file"]},
    )
    row = api.history[CONVERSATION][0]["messageMetadata"]
    row["interrupt"]["interrupt_id"] = "int-2"

    page = _time_passes(page)

    assert "delete_file" in _text(page)
    _press(page, "Approve All")
    assert api.asked("POST", "/messages/background/gen-1/resume")[-1]["interruptId"] == "int-2"


def test_a_device_that_is_back_resumes_the_job(api):
    api.jobs.job(
        phase="waiting_for_device",
        status="continuable",
        pendingAction={"kind": "device", "interruptId": "device:gen-1"},
    )
    page = _open()
    assert "Waiting for your device" in _text(page)

    page = _press(page, "Resume")

    (body,) = api.asked("POST", "/messages/background/gen-1/resume")
    assert (body["interruptId"], body["decisions"]) == ("device:gen-1", [])
    assert "Queued" in _text(page)


def test_continue_goes_to_the_job_and_not_to_a_stream(api):
    api.message("m-1", "The first half.")
    api.jobs.job(
        phase="waiting_to_continue",
        status="continuable",
        assistantMessageId="m-1",
        continuationAvailable=True,
        continuationId="cont-1",
        pendingAction={"kind": "continue"},
    )

    page = _press(_open(), "Continue")

    (body,) = api.asked("POST", "/messages/background/gen-1/continue")
    assert body["continuationId"] == "cont-1"
    assert api.asked("POST", "/messages/continue") == []
    assert "Queued" in _text(page)


def test_stop_is_pending_until_the_server_says_otherwise(api):
    page = _press(_send(_open()), "Stop")

    assert "Stopping" in _text(page)
    (stop,) = [button for button in page.button if button.label == "Stop"]
    assert stop.disabled
    assert "\nSend" not in _labels(page)

    api.message("m-1", "Half of it.")
    api.jobs.move(
        api.jobs.jobs["gen-1"],
        "finished",
        status="completed_partial",
        terminalReason="stopped_partial",
        assistantMessageId="m-1",
    )
    page = _time_passes(page)
    assert "Stopped" in _text(page)
    assert _text(page).count("Half of it.") == 1


def test_a_review_warns_and_lets_the_user_go_on(api):
    api.jobs.job(phase="needs_review", status="completed_partial")
    page = _open()

    assert "Check the result yourself" in _text(page)
    assert "\nSend" in _labels(page)


def test_an_older_server_is_an_ordinary_page(api, monkeypatch):
    """No such routes: nothing is offered, nothing is reported as broken."""

    def answer(self: _Api, method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if path.startswith("/messages/background"):
            return 422, {"success": False, "code": "http_error", "message": "Bad message id"}
        return _Api._answer(self, method, path, body)

    api_answer = types.MethodType(answer, api)
    monkeypatch.setattr(api, "_answer", api_answer)
    page = _open()

    assert RUN_IN_BACKGROUND not in [toggle.key for toggle in page.toggle]
    assert page.toasts_shown == []
    assert "\nSend" in _labels(page)
