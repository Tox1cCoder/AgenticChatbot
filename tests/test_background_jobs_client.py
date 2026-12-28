"""What the UI knows about background jobs, and when it may send something twice.

Polling never submits, a lost reply is settled with the key it was sent under, and
two tabs that share nothing but the server see the same job.
"""

from __future__ import annotations

import pytest

from app.schemas.generation import GenerationPhase
from app.ui import background_jobs
from app.ui.background_jobs import BackgroundJobs, Reply, describe
from tests.background_jobs_support import (
    CONVERSATION,
    OTHER_CONVERSATION,
    Clock,
    JobServer,
    browser_tab,
    refusal,
)

BODY = {"content": "Review the uploaded report", "conversationId": CONVERSATION}


@pytest.fixture
def server() -> JobServer:
    return JobServer()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def tab(server, clock) -> BackgroundJobs:
    return browser_tab(server, clock)[1]


def _ids(jobs: list[dict]) -> list[str]:
    return [job["generation_id"] for job in jobs]


# --- sending ------------------------------------------------------------------


def test_a_send_becomes_one_running_job(server, tab):
    assert tab.submit(CONVERSATION, BODY).accepted

    ((body),) = server.sent("/messages/background")
    assert {key: body[key] for key in BODY} == BODY
    assert 8 <= len(body["idempotencyKey"]) <= 160
    assert _ids(tab.running(CONVERSATION)) == ["gen-1"]
    assert tab.unconfirmed(CONVERSATION) is None


def test_every_new_send_gets_its_own_key(server, tab):
    tab.submit(CONVERSATION, BODY)
    server.move(server.jobs["gen-1"], "finished", status="completed")
    tab.submit(CONVERSATION, BODY)

    first, second = server.sent("/messages/background")
    assert first["idempotencyKey"] != second["idempotencyKey"]
    assert len(server.jobs) == 2


def test_an_accepted_send_whose_reply_is_lost_is_found_and_not_repeated(server, tab):
    server.next = ["lost"]

    assert tab.submit(CONVERSATION, BODY).accepted

    methods = [(method, path.split("?")[0]) for method, path, _ in server.calls]
    assert methods == [
        ("POST", "/messages/background"),
        ("GET", "/messages/background"),  # What is there, before anything is sent again.
        ("POST", "/messages/background"),
    ]
    first, again = server.sent("/messages/background")
    assert first == again
    assert len(server.jobs) == 1
    assert _ids(tab.running(CONVERSATION)) == ["gen-1"]


def test_a_send_nobody_answers_waits_for_the_user_with_its_key(server, tab):
    """Offline, repeating would only guess. The key is kept for when it is not."""
    server.next = ["lost", "down"]

    outcome = tab.submit(CONVERSATION, BODY)

    assert not outcome.accepted
    assert outcome.unknown
    assert tab.unconfirmed(CONVERSATION)["content"] == BODY["content"]
    assert len(server.sent("/messages/background")) == 1

    assert tab.confirm(CONVERSATION).accepted
    first, again = server.sent("/messages/background")
    assert first == again
    assert len(server.jobs) == 1
    assert tab.unconfirmed(CONVERSATION) is None


@pytest.mark.parametrize("status", [None, 408, 500, 502, 503, 504])
def test_an_answer_that_settles_nothing_keeps_the_send(server, tab, status):
    server.next = [Reply(status, {"detail": "?"}), "down"]

    assert tab.submit(CONVERSATION, BODY).unknown
    assert tab.unconfirmed(CONVERSATION)


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (409, "conversation_turn_conflict"),
        (422, "INVALID_ATTACHMENT"),
        (503, "background_unavailable"),
    ],
)
def test_a_refused_send_is_over_and_says_why(server, tab, status, code):
    server.next = [refusal(status, code, "Not now.")]

    outcome = tab.submit(CONVERSATION, BODY)

    assert (outcome.accepted, outcome.unknown, outcome.message) == (False, False, "Not now.")
    assert tab.unconfirmed(CONVERSATION) is None
    assert tab.take_draft(CONVERSATION) == BODY["content"]
    assert len(server.calls) == 1


def test_a_first_try_taken_with_another_device_is_still_this_send(server, tab):
    """The sidecar stamps its device, which can connect between the two tries."""
    nothing_yet = Reply(200, {"success": True, "data": {"items": []}})
    server.next = ["lost", nothing_yet, refusal(409, "idempotency_key_conflict")]

    assert tab.submit(CONVERSATION, BODY).accepted
    assert _ids(tab.running(CONVERSATION)) == ["gen-1"]
    assert tab.unconfirmed(CONVERSATION) is None


def test_a_first_try_that_is_still_being_taken_is_not_called_refused(server, tab):
    server.next = ["down", None, refusal(409, "conversation_turn_conflict")]

    assert tab.submit(CONVERSATION, BODY).unknown
    assert tab.unconfirmed(CONVERSATION)
    assert tab.confirm(CONVERSATION).accepted


def test_a_send_given_up_can_be_edited_and_is_not_sent_again(server, tab):
    server.next = ["down", "down"]
    tab.submit(CONVERSATION, BODY)

    tab.give_up(CONVERSATION)

    assert tab.unconfirmed(CONVERSATION) is None
    assert tab.take_draft(CONVERSATION) == BODY["content"]
    assert tab.take_draft(CONVERSATION) == ""
    assert len(server.sent("/messages/background")) == 1


# --- finding jobs -------------------------------------------------------------


def test_a_new_browser_session_finds_the_work_it_never_saw_start(server, tab):
    tab.submit(CONVERSATION, BODY)

    _, reopened = browser_tab(server)
    assert reopened.running(CONVERSATION) == []
    reopened.restore(CONVERSATION)

    assert _ids(reopened.running(CONVERSATION)) == ["gen-1"]
    assert len(server.sent("/messages/background")) == 1


def test_two_tabs_follow_one_job_to_the_same_end(server, clock):
    first, second = (browser_tab(server, clock)[1] for _ in range(2))
    first.submit(CONVERSATION, BODY)
    second.restore(CONVERSATION)
    assert _ids(first.running(CONVERSATION)) == _ids(second.running(CONVERSATION)) == ["gen-1"]

    server.move(server.jobs["gen-1"], "finished", status="completed", assistantMessageId="m-1")
    clock.now += 60

    for tab in (first, second):
        assert tab.poll(CONVERSATION)
        assert tab.running(CONVERSATION) == []
        assert tab.take_changed_replies(CONVERSATION) == ["m-1"]
    assert len(server.sent("/messages/background")) == 1


def test_a_conversation_shows_only_its_own_jobs(server, tab):
    server.job(OTHER_CONVERSATION)
    tab.submit(CONVERSATION, BODY)
    tab.restore(OTHER_CONVERSATION)

    assert _ids(tab.running(CONVERSATION)) == ["gen-2"]
    assert _ids(tab.running(OTHER_CONVERSATION)) == ["gen-1"]


def test_jobs_are_listed_once_until_the_conversation_is_opened_again(server, tab):
    server.job()
    assert tab.needs_restore(CONVERSATION)
    tab.restore(CONVERSATION)
    assert not tab.needs_restore(CONVERSATION)

    tab.restore(OTHER_CONVERSATION)
    assert tab.needs_restore(CONVERSATION)


def test_an_older_job_heard_of_later_is_still_the_older_one(server, tab):
    """The newest job decides what is shown and which approval is asked for."""
    server.job(phase="waiting_for_approval", status="continuable")
    tab.submit(CONVERSATION, BODY)
    tab.restore(CONVERSATION)

    assert _ids(tab.shown(CONVERSATION)) == ["gen-2", "gen-1"]


def test_a_list_that_did_not_arrive_is_asked_for_again(server, tab):
    server.next = ["down"]
    tab.restore(CONVERSATION)
    assert tab.needs_restore(CONVERSATION)


@pytest.mark.parametrize("status", [404, 405, 422])
def test_a_server_without_background_work_is_not_asked_on_every_run(server, tab, status):
    server.next = [refusal(status, "http_error")]
    tab.restore(CONVERSATION)
    assert not tab.needs_restore(CONVERSATION)
    assert tab.shown(CONVERSATION) == []


def test_signing_out_forgets_the_jobs_and_the_unsent_text(server):
    server.next = ["down", "down"]
    state, tab = browser_tab(server)
    state["messages"] = ["kept by its own rules"]
    tab.submit(CONVERSATION, BODY)
    tab.restore(CONVERSATION)

    background_jobs.forget(state)

    assert state == {"messages": ["kept by its own rules"]}


# --- polling ------------------------------------------------------------------


def test_polling_starts_at_two_seconds_and_settles_at_ten(server, tab, clock):
    tab.submit(CONVERSATION, BODY)
    asked: list[float] = []
    started = clock.now
    for _ in range(600):
        clock.now += 0.1
        before = len(server.calls)
        tab.poll(CONVERSATION)
        if len(server.calls) > before:
            asked.append(clock.now - started)

    waits = [round(b - a, 1) for a, b in zip([0.0, *asked], asked, strict=False)]
    assert waits[0] == pytest.approx(2.0, abs=0.11)
    assert waits == sorted(waits)
    assert waits[-1] == pytest.approx(10.0, abs=0.11)
    assert max(waits) <= 10.11
    assert all(method == "GET" for method, _, _ in server.calls[1:])


@pytest.mark.parametrize("version", [1, 2])
def test_progress_brings_the_next_look_forward(server, tab, clock, version):
    """A worker taking the job changes its phase and not its version."""
    tab.submit(CONVERSATION, BODY)
    for _ in range(8):
        clock.now += 10
        tab.poll(CONVERSATION)
    server.jobs["gen-1"].update(phase="working", status="running", version=version)
    clock.now += 10
    tab.poll(CONVERSATION)
    asked = len(server.calls)

    clock.now += 2.1
    tab.poll(CONVERSATION)

    assert len(server.calls) == asked + 1


@pytest.mark.parametrize(
    "phase",
    [
        "waiting_for_approval",
        "waiting_for_device",
        "waiting_to_continue",
        "needs_review",
        "finished",
    ],
)
def test_a_job_that_is_not_running_is_not_polled(server, tab, clock, phase):
    server.job(phase=phase)
    tab.restore(CONVERSATION)
    asked = len(server.calls)

    clock.now += 3600
    assert not tab.poll(CONVERSATION)
    assert len(server.calls) == asked


def test_an_outage_while_polling_changes_nothing(server, tab, clock):
    tab.submit(CONVERSATION, BODY)
    server.next = ["down", Reply(502, {})]
    for _ in range(2):
        clock.now += 10
        assert not tab.poll(CONVERSATION)

    assert _ids(tab.running(CONVERSATION)) == ["gen-1"]


def test_a_job_deleted_with_its_conversation_is_dropped(server, tab, clock):
    tab.submit(CONVERSATION, BODY)
    server.jobs.clear()
    clock.now += 10

    assert tab.poll(CONVERSATION)
    assert tab.shown(CONVERSATION) == []


def test_a_late_answer_does_not_bring_back_an_older_state(server, tab, clock):
    tab.submit(CONVERSATION, BODY)
    stale = dict(server.jobs["gen-1"])
    server.move(server.jobs["gen-1"], "finished", status="completed")
    clock.now += 10
    tab.poll(CONVERSATION)

    server.next = [Reply(200, {"success": True, "data": {"items": [stale]}})]
    tab.restore(CONVERSATION)

    assert tab.running(CONVERSATION) == []


# --- answering, stopping and going on -------------------------------------------


def _parked(server: JobServer, kind: str = "approval", **action) -> dict:
    phases = {"approval": "waiting_for_approval", "device": "waiting_for_device"}
    return server.job(
        phase=phases.get(kind, "waiting_to_continue"),
        status="continuable",
        version=4,
        assistantMessageId="m-1",
        pendingAction={"kind": kind, "interruptId": "int-1", "interruptIds": ["int-1"], **action},
    )


def _only(jobs: list[dict]) -> dict:
    (job,) = jobs
    return job


def test_an_approval_is_answered_for_the_version_it_was_shown_at(server, tab):
    _parked(server)
    tab.restore(CONVERSATION)
    job = tab.waiting_on(CONVERSATION, "int-1")
    decisions = [{"type": "approve", "tool_call_id": "call-1"}]

    assert tab.resume(job, decisions).accepted

    (body,) = server.sent("/messages/background/gen-1/resume")
    assert body == {
        "conversationId": CONVERSATION,
        "interruptId": "int-1",
        "expectedVersion": 4,
        "idempotencyKey": "resume-gen-1-4",
        "decisions": decisions,
    }


def test_a_device_that_is_back_decides_nothing(server, tab):
    _parked(server, "device")
    tab.restore(CONVERSATION)

    tab.resume(_only(tab.shown(CONVERSATION)))

    (body,) = server.sent("/messages/background/gen-1/resume")
    assert body["decisions"] == []


def test_only_the_job_that_asked_is_matched_to_an_interrupt(server, tab):
    _parked(server, "device")
    tab.restore(CONVERSATION)

    assert tab.waiting_on(CONVERSATION, "int-1") is None

    server.job(phase="waiting_for_approval", status="continuable")
    tab.restore(CONVERSATION)
    assert tab.waiting_on(CONVERSATION, None) is None


def test_continue_uses_the_offer_it_was_given(server, tab):
    _parked(server, "continue", interruptId=None).update(
        continuationAvailable=True, continuationId="cont-1"
    )
    tab.restore(CONVERSATION)

    tab.continue_(_only(tab.shown(CONVERSATION)))

    (body,) = server.sent("/messages/background/gen-1/continue")
    assert body == {
        "conversationId": CONVERSATION,
        "continuationId": "cont-1",
        "expectedVersion": 4,
        "idempotencyKey": "continue-gen-1-4",
    }


def test_stop_names_the_job_and_reads_back_what_became_of_it(server, tab):
    tab.submit(CONVERSATION, BODY)

    assert tab.stop(_only(tab.running(CONVERSATION))).accepted

    (body,) = server.sent("/messages/stop")
    assert body == {
        "conversationId": CONVERSATION,
        "generationId": "gen-1",
        "expectedVersion": 1,
        "idempotencyKey": "stop-gen-1-1",
    }
    assert _only(tab.running(CONVERSATION))["status"] == "stop_requested"


def test_a_command_another_tab_was_first_with_shows_where_the_job_is_now(server, tab):
    job = _parked(server)
    tab.restore(CONVERSATION)
    server.move(job, "working", status="running", pendingAction=None)
    server.next = [refusal(409, "stale_command", "The job has moved on.")]

    outcome = tab.resume(tab.waiting_on(CONVERSATION, "int-1"), [])

    assert (outcome.accepted, outcome.message) == (False, "The job has moved on.")
    assert tab.waiting_on(CONVERSATION, "int-1") is None
    assert _ids(tab.running(CONVERSATION)) == ["gen-1"]


def test_a_command_whose_reply_is_lost_repeats_under_the_same_key(server, tab):
    _parked(server)
    tab.restore(CONVERSATION)
    server.next = ["down", "down"]

    assert tab.resume(tab.waiting_on(CONVERSATION, "int-1"), []).unknown
    tab.resume(tab.waiting_on(CONVERSATION, "int-1"), [])

    first, again = server.sent("/messages/background/gen-1/resume")
    assert first == again


# --- what is shown ------------------------------------------------------------


def test_a_parked_reply_is_reloaded_once_after_each_change(server, tab, clock):
    tab.submit(CONVERSATION, BODY)
    server.move(server.jobs["gen-1"], "waiting_to_continue", assistantMessageId="m-1")
    clock.now += 10
    tab.poll(CONVERSATION)

    assert tab.take_changed_replies(CONVERSATION) == ["m-1"]
    assert tab.take_changed_replies(CONVERSATION) == []


def test_a_reply_that_changed_twice_is_read_once(server, tab, clock):
    job = _parked(server)
    tab.restore(CONVERSATION)
    tab.resume(tab.waiting_on(CONVERSATION, "int-1"), [])
    for phase in ("waiting_to_continue", "finished"):
        server.move(job, phase)
        tab.restore(CONVERSATION)

    assert tab.take_changed_replies(CONVERSATION) == ["m-1"]


def test_an_old_finished_job_is_left_to_history(server, tab):
    server.job(phase="finished", status="completed", assistantMessageId="m-1")
    tab.restore(CONVERSATION)

    assert tab.shown(CONVERSATION) == []
    assert tab.take_changed_replies(CONVERSATION) == []


def test_the_end_of_a_job_watched_here_is_shown_until_the_next_send(server, tab, clock):
    tab.submit(CONVERSATION, BODY)
    server.move(server.jobs["gen-1"], "finished", status="failed", terminalReason="x")
    clock.now += 10
    tab.poll(CONVERSATION)
    assert _ids(tab.shown(CONVERSATION)) == ["gen-1"]

    tab.submit(CONVERSATION, BODY)
    assert _ids(tab.shown(CONVERSATION)) == ["gen-2"]


def test_a_review_stays_until_a_newer_job(server, tab):
    server.job(phase="needs_review", status="completed_partial")
    tab.restore(CONVERSATION)
    assert _ids(tab.shown(CONVERSATION)) == ["gen-1"]

    server.job(phase="finished", status="completed")
    tab.restore(CONVERSATION)
    assert tab.shown(CONVERSATION) == []


def test_every_phase_the_server_can_report_has_words_of_its_own():
    phases = GenerationPhase.__args__
    labels = {phase: describe({"phase": phase, "status": "running"}).label for phase in phases}
    assert len(set(labels.values())) == len(set(phases))


@pytest.mark.parametrize(
    ("job", "words"),
    [
        ({"phase": "working", "status": "stop_requested"}, "Stopping"),
        ({"phase": "queued", "status": "stop_requested"}, "Stopping"),
        ({"phase": "finished", "status": "failed"}, "Failed"),
        ({"phase": "finished", "status": "stopped"}, "Stopped"),
        (
            {
                "phase": "finished",
                "status": "completed_partial",
                "terminal_reason": "stopped_partial",
            },
            "Stopped",
        ),
        (
            {
                "phase": "finished",
                "status": "completed_partial",
                "terminal_reason": "turn_budget_exhausted",
            },
            "Finished early",
        ),
        ({"phase": "finished", "status": "completed"}, "Finished"),
    ],
)
def test_an_ending_is_named_for_what_it_was(job, words):
    assert describe(job).label.startswith(words)


def test_an_approval_names_the_tools_and_a_review_warns_against_repeating():
    asking = describe(
        {
            "phase": "waiting_for_approval",
            "status": "continuable",
            "pending_action": {"tool_names": ["send_email", "write_file"]},
        }
    )
    assert "send_email" in asking.detail
    assert "write_file" in asking.detail
    review = describe({"phase": "needs_review", "status": "completed_partial"})
    assert "may have" in review.detail


def test_only_running_work_promises_to_go_on_without_the_browser():
    running = describe({"phase": "working", "status": "running"}).detail
    assert "close" in running
    assert "sidecar" in running
    assert "close" not in describe({"phase": "finished", "status": "completed"}).detail
