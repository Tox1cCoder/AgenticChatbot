"""Background work across real process deaths.

One API, four chat workers, a maintenance worker and Beat, on their own database.
The model and everything the tools act on live in the test process, which keeps
the only independent count of what was accepted. A process is lost by killing it at
a named point, never by raising inside it.

The lease of a killed worker is made to run out at once, except in the one test
that waits for the real clock.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from tests.background_stack.people import Person
from tests.background_stack.room import SKILL_COMMAND, WRITES, Room, device_tool, room_for
from tests.background_stack.stack import NOWHERE, PREFORK, SCAN_SECONDS, Stack
from tests.background_stack.world import World
from tests.database_isolation import requires_test_database

pytestmark = [
    requires_test_database,
    pytest.mark.skipif(not os.getenv("TEST_REDIS_URL"), reason="needs TEST_REDIS_URL"),
]


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    world = World()
    world.start()
    stack = Stack(tmp_path_factory.mktemp("stack"), world)
    try:
        stack.start()
        yield stack
    finally:
        stack.stop()
        world.stop()


@pytest.fixture(autouse=True)
def explained(stack, request):
    """Record every job, and show what the processes said when a test fails."""
    failed = request.session.testsfailed
    stack.rooms.clear()
    stack.world.confused.clear()
    yield
    for room in stack.rooms:
        # Kept by ``--junitxml``, as the record of what each case came to.
        for row in room.record():
            request.node.user_properties.append(("job", json.dumps(row, default=str)))
    if request.session.testsfailed > failed:
        print(stack.tails())
    assert stack.world.confused == []


@pytest.fixture
def room(stack) -> Room:
    return Room(stack)


def _settle() -> None:
    """Give a scan and a repeated message time to do harm."""
    time.sleep(3 * SCAN_SECONDS)


# --- every kind of write, at every point a process can be lost ----------------------------


@pytest.mark.parametrize("kind", WRITES)
@pytest.mark.parametrize("point", ["reserved", "before-receipt"])
def test_a_write_that_may_have_happened_is_reviewed_and_never_repeated(stack, kind, point):
    """The first point is before the change, the second after it. Nobody can tell which."""
    room, write = room_for(stack, kind)
    gate = stack.world.gate(point, room.conversation)
    job = room.submit(**write.submit)
    room.kill_at(gate, job)
    happened = write.done()
    assert len(happened) == (0 if point == "reserved" else 1)

    ended = room.person.follow(job)

    assert (ended["phase"], ended["status"]) == ("needs_review", "completed_partial")
    assert ended["terminalReason"] == "mutation_outcome_unknown"
    assert ended["continuationAvailable"] is False
    metadata = room.answer(ended)["messageMetadata"]
    assert [item["tool"] for item in metadata["needs_review"]] == [write.tool]
    _settle()
    assert write.done() == happened


@pytest.mark.parametrize("kind", WRITES)
def test_a_recorded_write_is_replayed_from_its_receipt(stack, kind):
    """The worker dies between the receipt and the checkpoint that would name it."""
    room, write = room_for(stack, kind)
    gate = stack.world.gate("after-receipt", room.conversation)
    job = room.submit(**write.submit)
    room.kill_at(gate, job)

    ended = room.person.follow(job)

    assert (ended["phase"], ended["status"]) == ("finished", "completed")
    room.answer(ended)
    assert len(write.done()) == 1
    assert stack.lease(job["generationId"])["recovery_count"] == 1


def test_a_write_that_failed_after_it_was_sent_is_reviewed(room):
    """The model wants to try again. It gets no tool to do it with."""
    forward = [("forward_mail", {"text": room.case})]
    find = [("tool_search", {"select": ["forward_mail"]})]
    room.model(lambda ask: [find, forward, forward][ask.step] if ask.step < 3 else "Sorry.")

    ended = room.person.follow(room.submit())

    assert (ended["phase"], ended["status"]) == ("needs_review", "completed_partial")
    (item,) = room.answer(ended)["messageMetadata"]["needs_review"]
    assert item["tool"] == "forward_mail"
    _settle()
    assert room.effects() == [room.case]


def test_a_picture_answered_with_503_is_reviewed_and_asked_for_once(room):
    """An overloaded provider does not say whether it made the picture. This one did."""
    room.model(["A red square."], agent="image_generator_agent", image_status=503)

    ended = room.person.follow(room.submit())

    assert (ended["phase"], ended["status"]) == ("needs_review", "completed_partial")
    (item,) = room.answer(ended)["messageMetadata"]["needs_review"]
    assert item["tool"] == "image_generation"
    _settle()
    assert len(room.effects("draw")) == 1


@pytest.mark.skipif(not PREFORK, reason="only a prefork worker outlives its child")
@pytest.mark.parametrize("point", ["before-receipt", "after-receipt"])
def test_a_pool_child_can_be_lost_without_its_worker(stack, room, point):
    """The worker puts the message back at once, while the dead child's lease still runs."""
    room.model([[("send_mail", {"text": room.case})], "It is done."])
    gate = stack.world.gate(point, room.conversation)
    job = room.submit()
    gate.wait()
    worker = room.owner(job)
    worker.kill_children()
    gate.open()
    _settle()
    assert worker.alive
    assert stack.lease(job["generationId"])["recovery_count"] == 0
    stack.expire_lease(job["generationId"])

    ended = room.person.follow(job)

    phase = "needs_review" if point == "before-receipt" else "finished"
    assert ended["phase"] == phase
    room.answer(ended)
    _settle()
    assert room.effects() == [room.case]


# --- sending ------------------------------------------------------------------------------


def test_the_same_send_from_many_tabs_is_one_job(stack, room):
    room.model([[("send_mail", {"text": room.case})], "Sent."])
    body = room.person.submission(room.conversation, room.case)
    tabs = [room.person, *(room.person.again() for _ in range(5))]

    with ThreadPoolExecutor(len(tabs)) as pool:
        jobs = list(pool.map(lambda tab: tab.post("/messages/background", **body), tabs))

    assert len({job["generationId"] for job in jobs}) == 1
    ended = room.person.follow(jobs[0])
    room.answer(ended)
    # The reply to the first send was lost, and the person tries again much later.
    late = room.person.post("/messages/background", **body)
    assert late["generationId"] == ended["generationId"]
    _settle()
    room.answer(ended)
    assert room.effects() == [room.case]


def test_a_key_belongs_to_one_message(room):
    room.model(["Done."])
    body = room.person.submission(room.conversation, room.case)
    job = room.person.post("/messages/background", **body)

    other = room.person.send("POST", "/messages/background", json={**body, "content": "Other."})

    assert (other.status_code, other.json()["code"]) == (409, "idempotency_key_conflict")
    room.answer(room.person.follow(job))


def test_a_job_belongs_to_one_person(stack, room):
    room.model([[("place_order", {"text": room.case})], "Ordered."])
    parked = room.person.follow(room.submit())
    stranger = Person(stack.url)

    path = f"/messages/generations/{parked['generationId']}"
    query = {"conversation_id": room.conversation}
    assert stranger.send("GET", path, params=query).status_code == 404
    assert stranger.send("GET", "/messages/background", params=query).status_code == 404
    decision = {"interruptId": parked["pendingAction"]["interruptId"], "decisions": [
        {"type": "approve", "toolCallId": "call-1"}
    ]}
    assert stranger.command("resume", parked, **decision).status_code == 404
    assert stranger.command("stop", parked).status_code == 404
    assert room.person.job(parked) == parked
    assert room.effects() == []


# --- one whole run of every category of tool -----------------------------------------------

# The seven kinds of WRITES are run above, with a worker lost on the way.


def _finished(room: Room, **options) -> dict:
    ended = room.person.follow(room.submit(**options))
    assert (ended["phase"], ended["status"]) == ("finished", "completed"), ended
    return room.answer(ended)


def test_a_page_is_written_to_the_canvas(room):
    room.model([f"```html\n<p>{room.case}</p>\n```"], agent="canvas_agent")

    artifact = _finished(room)["messageMetadata"]["canvas_artifact"]

    assert artifact["content"] == f"<p>{room.case}</p>"
    assert artifact["revision"] == 1


def test_the_web_is_searched(stack, room):
    search = {"objective": "Find news", "query": f"{room.case} news"}
    room.model([[("web_search", search)], "Read all about it [[source:S1]]."])

    answer = _finished(room)

    assert "https://example.com/news" in stack.world.asked(room.case)[-1].results[0]
    assert "https://example.com/news" in answer["content"]


def test_a_link_is_opened_once_even_when_the_worker_is_lost_after_it(stack, room):
    """The page is in the checkpoint before the model is asked for the first time."""
    page = f"https://forum.example.com/{room.case}?id=7"
    room.model(["It asks for a book [[source:S1]]."])
    gate = stack.world.gate("model", f"{room.case}:0")
    job = room.person.submit(room.conversation, page)
    room.kill_at(gate, job)

    ended = room.person.follow(job)

    assert (ended["phase"], ended["status"]) == ("finished", "completed")
    assert stack.lease(job["generationId"])["recovery_count"] == 1
    assert [url for url in stack.world.opened if room.case in url] == [page]
    assert page in room.answer(ended)["content"]


def test_pages_opened_side_by_side_keep_their_numbers_when_the_worker_is_lost(stack, room):
    """One page was read and the other not yet; the first is neither lost nor read again."""
    # Without the marker of the case, which would make a page look like a new question.
    forum = f"https://forum.example.com/{room.case.removeprefix('case-')}"
    calls = [("web_open", {"urls": [f"{forum}?id={n}"], "question": "Why?"}) for n in (1, 2)]
    room.model([calls, "They agree [[source:S1]] and [[source:S2]]."])
    gate = stack.world.gate("open", f"{forum}:2")
    job = room.submit()
    gate.wait()
    # Either call may be the first to go.
    read, waiting = [url for url in stack.world.opened if forum in url]
    saved = "SELECT 1 FROM checkpoint_writes WHERE channel = 'web_evidence' AND thread_id LIKE :run"
    _until(lambda: stack.rows(saved, run=f"%{room.conversation}%"))
    room.kill_at(gate, job)

    ended = room.person.follow(job)

    assert (ended["phase"], ended["status"]) == ("finished", "completed")
    assert stack.lease(job["generationId"])["recovery_count"] == 1
    assert [url for url in stack.world.opened if forum in url] == [read, waiting, waiting]
    shown = " ".join(stack.world.asked(room.case)[-1].results).replace("\\", "")
    for number, url in (("S1", read), ("S2", waiting)):
        assert f'"requested_url": "{url}", "status": "opened", "source_id": "{number}"' in shown
    content = room.answer(ended)["content"]
    assert read in content and waiting in content


def test_a_document_is_read(stack, room):
    document = room.document("contract.txt", f"The deposit is 42 euros. {room.case}")
    read = {"action": "read_document", "document_id": document}
    steps = [[("search_documents", read)], "The deposit is 42 euros."]
    room.model(steps, agent="rag_agent")

    answer = _finished(room)

    assert answer["messageMetadata"]["provenance"]["evidence_ids"] == ["E1"]
    assert "42 euros" in stack.world.asked(room.case)[-1].results[0]


def test_a_skill_is_read_and_its_command_run(room):
    computer = room.computer(SKILL_COMMAND, skills=[{"name": "report", "description": "Reports"}])
    activate = [("activate_skill", {"skill_name": "report"})]
    command = [("client__report__run_skill_command", {"text": room.case})]
    room.model([activate, command, "Built."])

    _finished(room, deviceId=computer.id)

    assert [request["tool_name"] for request in computer.received] == [
        "activate_skill",
        "run_skill_command",
    ]


def test_a_server_tool_is_found_by_search(room):
    hidden = [("archive_mail", {"text": room.case})]
    room.model([[("tool_search", {"select": ["archive_mail"]})], hidden, "Archived."])

    _finished(room)

    assert room.effects() == [room.case]


def test_a_plan_with_two_workers_that_each_write(stack):
    room = Room(stack, {"planning_mode_enabled": True})
    names = ("w1", "w2")
    tasks = [
        {"task_id": name, "objective": f"{room.case}/{name} Send it.", "agent_id": "chat_agent"}
        for name in names
    ]
    room.model([[("dispatch_subagents", {"tasks": tasks})], "Both sent."], agent="planning_agent")
    for name in names:
        mail = [("send_mail", {"text": f"{room.case} {name}"})]
        room.model([mail, f"{name} sent it."], worker=name)

    answer = _finished(room)

    assert answer["content"] == "Both sent."
    assert sorted(room.effects()) == [f"{room.case} w1", f"{room.case} w2"]


# --- losing and replacing processes -------------------------------------------------------


def test_a_lost_worker_is_replaced_within_the_lease_and_one_scan(stack, room):
    """The one test on the real clock: nothing here helps the lease to run out."""
    room.model(["The answer."])
    recoveries = _metric(stack, "background_generation_recoveries_total")
    gate = stack.world.gate("model", f"{room.case}:0")
    job = room.submit()
    gate.wait()
    first = stack.lease(job["generationId"])["lease_token"]
    lost_at = time.monotonic()
    stack.lose(room.owner(job))
    gate.open()
    assert room.person.job(job)["phase"] == "working"

    ended = room.person.follow(job, timeout=80)

    # The lease was last renewed up to 10 s before the loss. It lasts 45 s.
    assert 30 < time.monotonic() - lost_at < 60
    assert ended["status"] == "completed"
    assert room.answer(ended)["content"] == "The answer."
    after = stack.lease(job["generationId"])
    assert after["recovery_count"] == 1
    assert after["lease_token"] != first
    assert _metric(stack, "background_generation_recoveries_total") == recoveries + 1
    assert _metric(stack, "background_generation_expired_leases") == 0


def test_a_job_outlives_a_short_outage_of_the_database(stack, room):
    room.model([[("send_mail", {"text": room.case})], "It is done."])
    gate = stack.world.gate("model", f"{room.case}:1")
    job = room.submit()
    gate.wait()

    with stack.database_outage():
        # The model answers now, and there is nowhere to put it.
        gate.open()
        time.sleep(5)

    ended = room.person.follow(job, timeout=90)
    assert (ended["phase"], ended["status"]) == ("finished", "completed"), ended
    assert room.answer(ended)["content"] == "It is done."
    assert room.effects() == [room.case]


def _metric(stack, name: str) -> float:
    """One number of the page that an operator's Prometheus reads."""
    page = httpx.get(f"{stack.url}/metrics/background-generations").text
    (line,) = [line for line in page.splitlines() if line.startswith(f"{name} ")]
    return float(line.split()[1])


def _wakes_up_after_a_takeover(stack, room, late) -> None:
    """A machine sleeps in the middle of a model call, and its job is finished
    elsewhere. Then it gets the model's ``late`` reply."""
    room.model(lambda ask: "The answer." if ask.earlier else late)
    gate = stack.world.gate("model", f"{room.case}:0")
    job = room.submit()
    gate.wait()
    sleeper = room.owner(job)
    sleeper.freeze()
    stack.expire_lease(job["generationId"])
    ended = room.person.follow(job)
    saved, checkpoints = room.answer(ended), _checkpoints(stack, job)

    gate.open()
    sleeper.thaw()
    _until(lambda: f"{job['generationId']}: lease_lost" in sleeper.tail(500))

    assert saved["content"] == "The answer."
    assert room.person.job(job) == ended
    assert room.answer(ended) == saved
    assert _checkpoints(stack, job) == checkpoints
    assert room.effects() == []


@pytest.mark.parametrize("late_reply", ["an answer", "a write"])
def test_a_worker_that_wakes_up_after_a_takeover_changes_nothing(stack, room, late_reply):
    """Whether its heartbeat stops it first, or the database refuses what it writes."""
    write = [("send_mail", {"text": f"{room.case} from the past"})]
    _wakes_up_after_a_takeover(stack, room, write if late_reply == "a write" else "Too late.")


def test_a_write_refused_to_a_replaced_worker_is_counted(stack, room):
    """No heartbeat comes in time here, so the late write is what finds out."""
    name = "background_generation_stale_writes_refused_total"
    refused = _metric(stack, name)
    stack.replace_workers(2, STACK_RENEW_SECONDS="3600")
    try:
        _wakes_up_after_a_takeover(stack, room, "Too late.")
        # The API and the workers count in one place.
        _until(lambda: _metric(stack, name) == refused + 1)
    finally:
        stack.replace_workers()


def _checkpoints(stack, job) -> list[str]:
    rows = stack.rows(
        "SELECT c.checkpoint_id FROM checkpoints c JOIN generations g "
        "ON g.checkpoint_thread_id = c.thread_id WHERE g.id = CAST(:id AS uuid) ORDER BY 1",
        id=job["generationId"],
    )
    assert rows
    return [row["checkpoint_id"] for row in rows]


def _until(condition, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "it did not happen in time"
        time.sleep(0.1)


def test_jobs_outlive_the_api_and_the_setting_that_admitted_them(stack, room):
    """The API is replaced twice: by one whose broker is down, then by one that takes no jobs."""
    running, waiting = room, Room(stack)
    running.model(["Finished while nobody was looking."])
    gate = stack.world.gate("model", f"{running.case}:0")
    first = running.submit()
    gate.wait()
    waiting.model([[("place_order", {"text": waiting.case})], "Ordered."])
    second = waiting.person.follow(waiting.submit())
    assert second["phase"] == "waiting_for_approval"

    try:
        stack.restart_api(CELERY_BROKER_URL=NOWHERE)
        person = running.person.again()
        page = person.get("/messages/background", conversation_id=running.conversation)
        assert [job["generationId"] for job in page["items"]] == [first["generationId"]]
        gate.open()
        assert running.answer(person.follow(first))["content"].startswith("Finished while")
        unsent = Room(stack)
        unsent.model(["Found by the scan."])
        unsent.answer(unsent.person.follow(unsent.submit()))

        stack.restart_api(BACKGROUND_CHAT_ENABLED="false")
        body = running.person.submission(running.conversation, "x")
        refused = running.person.send("POST", "/messages/background", json=body)
        assert (refused.status_code, refused.json()["code"]) == (503, "background_unavailable")
        waiting.person.decide(second)
        assert waiting.person.follow(second, "finished")["status"] == "completed"
        assert waiting.effects() == [waiting.case]
    finally:
        stack.restart_api()


# --- approvals ----------------------------------------------------------------------------


def test_two_approved_writes_and_a_read_survive_the_worker_between_them(stack, room):
    first, second = f"{room.case} first", f"{room.case} second"
    room.model(
        [
            [
                ("place_order", {"text": first}),
                ("read_mail", {"text": room.case}),
                ("place_order", {"text": second}),
            ],
            "Both are ordered.",
        ]
    )
    job = room.submit()
    parked = room.person.follow(job)
    assert parked["phase"] == "waiting_for_approval"
    assert room.effects() == []

    gate = stack.world.gate("after-receipt", room.conversation)
    room.person.decide(parked)
    gate.wait()
    assert room.effects() == [first]
    room.kill_at(gate, job)

    ended = room.person.follow(job, "finished", "needs_review")
    assert ended["status"] == "completed"
    assert room.effects() == [first, second]
    room.answer(ended)
    results = stack.world.asked(room.case)[-1].results
    assert len(results) == 3
    assert "Read:" in "".join(results)


def test_a_rejected_write_is_not_made(room):
    room.model([[("place_order", {"text": room.case})], "Then not."])
    parked = room.person.follow(room.submit())

    room.person.decide(parked, "reject")

    ended = room.person.follow(parked, "finished")
    assert room.answer(ended)["content"] == "Then not."
    assert room.effects() == []


def test_a_decision_counts_once_and_only_for_what_was_shown(stack, room):
    room.model([[("place_order", {"text": room.case})], "Ordered."])
    parked = room.person.follow(room.submit())
    stale = room.person.command(
        "resume",
        {**parked, "version": parked["version"] - 1},
        interruptId=parked["pendingAction"]["interruptId"],
        decisions=[{"type": "approve", "toolCallId": "call-1"}],
    )
    assert (stale.status_code, stale.json()["code"]) == (409, "stale_command")
    assert room.effects() == []

    key = f"resume-{parked['generationId']}"
    tabs = [room.person, room.person.again()]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda tab: tab.decide(parked, idempotencyKey=key), tabs))

    room.answer(room.person.follow(parked, "finished"))
    assert room.effects() == [room.case]


def test_an_approval_that_comes_too_late_places_no_order(stack, room):
    room.model([[("place_order", {"text": room.case})], "Ordered."])
    parked = room.person.follow(room.submit())
    stack.run(
        "UPDATE hitl_interrupts SET expires_at = clock_timestamp() WHERE id = :id",
        id=parked["pendingAction"]["interruptId"],
    )

    with pytest.raises(AssertionError, match="INTERRUPT_EXPIRED"):
        room.person.decide(parked)

    ended = room.person.follow(parked, "finished")
    assert ended["terminalReason"] == "approval_expired"
    assert room.effects() == []


# --- the person's own computer ------------------------------------------------------------


SAVE = "client__files__save_file"


def _saving(room: Room) -> list:
    search = [("tool_search", {"select": [SAVE]})]
    return [search, [(SAVE, {"text": room.case})], "Saved."]


def test_a_computer_that_left_before_the_call_is_waited_for(stack, room):
    computer = room.computer(device_tool())
    room.model(_saving(room))
    gate = stack.world.gate("model", f"{room.case}:1")
    job = room.submit(deviceId=computer.id)
    gate.wait()
    computer.disconnect()
    _until(lambda: not _connected(room))
    gate.open()

    parked = room.person.follow(job)
    assert parked["phase"] == "waiting_for_device"
    assert parked["pendingAction"]["deviceId"] == computer.id
    assert room.effects() == []

    resume = {
        "interruptId": parked["pendingAction"]["interruptId"],
        "idempotencyKey": f"resume-device-{parked['generationId']}",
    }
    still_away = room.person.command("resume", parked, **resume)
    assert still_away.status_code == 409, still_away.text
    assert still_away.json()["code"] == "BACKGROUND_DEVICE_OFFLINE"
    assert room.person.job(parked) == parked

    computer.connect()
    back = room.person.command("resume", parked, **resume)
    assert back.status_code == 202, back.text
    ended = room.person.follow(parked, "finished", "needs_review")
    assert ended["status"] == "completed"
    assert room.answer(ended)["content"] == "Saved."
    assert room.effects() == [room.case]
    usage = room.person.get(f"/usage/conversations/{parked['conversationId']}")
    assert usage["totals"]["inputTokens"] > 0
    window = usage["latestContextWindow"]
    assert window["input_tokens"] > 0
    assert window["output_tokens"] > 0


def _connected(room: Room) -> list:
    return room.person.get("/device-runtime/connected-devices")["connected_devices"]


def test_a_short_break_in_the_connection_asks_nothing_of_the_person(stack, room):
    computer = room.computer(device_tool())
    room.model(_saving(room))
    gate = stack.world.gate("model", f"{room.case}:1")
    job = room.submit(deviceId=computer.id)
    gate.wait()
    computer.disconnect()
    _until(lambda: not _connected(room))
    gate.open()
    time.sleep(2)
    assert room.person.job(job)["phase"] == "working"

    computer.connect()

    ended = room.person.follow(job)
    assert (ended["phase"], ended["status"]) == ("finished", "completed")
    assert room.effects() == [room.case]


def test_a_computer_that_left_after_it_got_the_call_leads_to_a_review(stack, room):
    computer = room.computer(device_tool())
    room.model(_saving(room))
    computer.on_done = lambda _request: computer.disconnect() or False

    ended = room.person.follow(room.submit(deviceId=computer.id))

    assert ended["phase"] == "needs_review"
    assert room.effects() == [room.case]
    computer.on_done = lambda _request: None
    computer.connect()
    _settle()
    assert room.effects() == [room.case]
    assert room.person.job(ended) == ended


def test_a_computer_that_reconnected_is_approved_again(stack, room):
    computer = room.computer(device_tool())
    rule = {"scopeType": "tool", "scopeValue": "files::save_file", "toolOrigin": "client_mcp"}
    settings = f"/hitl/settings?deviceId={computer.id}"
    room.person.post(settings, items=[{**rule, "requireApproval": True}])
    room.model(_saving(room))
    first = room.person.follow(room.submit(deviceId=computer.id))
    assert first["phase"] == "waiting_for_approval"

    computer.disconnect()
    _until(lambda: not _connected(room))
    computer.connect()
    answered = room.person.command(
        "resume",
        first,
        interruptId=first["pendingAction"]["interruptId"],
        decisions=[{"type": "approve", "toolCallId": _shown_calls(room, first)[0]}],
    )
    assert answered.status_code == 202, answered.text
    second = room.person.follow(first)
    assert room.effects() == []
    assert second["phase"] == "waiting_for_approval"
    assert second["pendingAction"]["interruptId"] != first["pendingAction"]["interruptId"]

    room.person.decide(second)
    assert room.person.follow(second, "finished")["status"] == "completed"
    assert room.effects() == [room.case]


def _shown_calls(room: Room, job) -> list[str]:
    message = room.person.get(f"/messages/{job['assistantMessageId']}")
    requests = message["messageMetadata"]["interrupt"]["action_requests"]
    return [request["tool_call_id"] for request in requests]


# --- Stop and Continue --------------------------------------------------------------------


def test_a_stopped_job_that_no_worker_had_never_starts(stack, room):
    room.model(["Too late."])
    workers = list(stack.workers.values())
    for worker in workers:
        worker.freeze()
    try:
        job = room.submit()
        response = room.person.command("stop", job)
        assert response.status_code == 200, response.text
        ended = room.person.job(job)
        assert (ended["phase"], ended["status"]) == ("finished", "stopped")
    finally:
        for worker in workers:
            worker.thaw()
    _settle()
    assert room.person.job(job) == ended
    assert stack.world.asked(room.case) == []


def test_a_running_job_stops_while_the_model_is_still_silent(stack, room):
    room.model(["Too late."])
    gate = stack.world.gate("model", f"{room.case}:0")
    job = room.submit()
    gate.wait()

    response = room.person.command("stop", room.person.job(job))
    # 200 when the worker had already stopped by the time the request looked.
    assert response.status_code in (200, 202), response.text
    ended = room.person.follow(job)

    assert (ended["phase"], ended["status"]) == ("finished", "stopped")
    gate.open()
    _settle()
    assert room.person.job(job) == ended
    # Nothing had been said yet, so there is no reply, not even an empty one.
    assert [message["sender"] for message in room.person.history(room.conversation)] == [1]


def test_a_stopped_request_for_approval_can_no_longer_be_approved(room):
    room.model([[("place_order", {"text": room.case})], "Ordered."])
    parked = room.person.follow(room.submit())

    assert room.person.command("stop", parked).status_code == 200

    ended = room.person.job(parked)
    assert ended["phase"] == "finished"
    late = room.person.command(
        "resume",
        parked,
        interruptId=parked["pendingAction"]["interruptId"],
        decisions=[{"type": "approve", "toolCallId": "call-1"}],
    )
    assert late.status_code == 409
    _settle()
    assert room.effects() == []


def test_a_stop_during_a_write_does_not_pretend_that_nothing_happened(stack, room):
    room.model([[("send_mail", {"text": room.case})], "Sent."])
    gate = stack.world.gate("after-effect", room.case)
    job = room.submit()
    gate.wait()

    room.person.command("stop", room.person.job(job))
    gate.open()
    ended = room.person.follow(job)

    # The worker was cut off before it heard back, so it cannot know either.
    assert (ended["phase"], ended["status"]) == ("needs_review", "stopped")
    assert ended["continuationBlockReason"] == "mutation_outcome_unknown"
    assert ended["continuationAvailable"] is False
    _settle()
    assert room.effects() == [room.case]
    assert room.person.job(job) == ended


def test_a_stop_that_races_the_answer_leaves_one_outcome(stack):
    seen = set()
    for head_start in (None, 0.05, 0.03, 0.02, 0.01, 0.0):
        room = Room(stack)
        room.model(["The answer."])
        gate = stack.world.gate("model", f"{room.case}:0")
        job = room.submit()
        gate.wait()
        current = room.person.job(job)
        with ThreadPoolExecutor(1) as other_tab:
            stop = other_tab.submit(room.person.command, "stop", current)
            if head_start is None:
                assert stop.result().status_code == 200
            else:
                time.sleep(head_start)
            gate.open()
            ended = room.person.follow(job)

        said = [message["content"] for message in room.person.history(room.conversation)[1:]]
        assert (ended["status"], said) in [("completed", ["The answer."]), ("stopped", [])]
        assert room.person.job(job) == ended
        seen.add(ended["status"])
    # Accepted before the answer exists, Stop always wins. The others may go either way.
    assert "stopped" in seen


_SMALL_BUDGET = {
    "GENERATION_SOFT_MODEL_CALLS_PER_EPOCH": "4",
    "GENERATION_HARD_MODEL_CALLS_PER_EPOCH": "6",
    "GENERATION_AUTO_CONTINUE": "false",
}


def _five_letters(room: Room, ask):
    """More reading than one budget allows, and less than two."""
    if not ask.tools:
        return "As far as I got."
    return [("read_mail", {"text": f"{room.case} {ask.step}"})] if ask.earlier < 5 else "The rest."


def test_a_job_out_of_budget_goes_on_after_continue(stack, room):
    room.model(lambda ask: _five_letters(room, ask))
    stack.replace_workers(1, **_SMALL_BUDGET)
    try:
        parked = room.person.follow(room.submit())
        assert parked["phase"] == "waiting_to_continue"
        assert parked["continuationAvailable"] is True

        fields = {"continuationId": parked["continuationId"], "idempotencyKey": "continue-once"}
        tabs = [room.person, room.person.again()]
        replies = [tab.command("continue", parked, **fields).status_code for tab in tabs]
        assert replies == [202, 202]
        ended = room.person.follow(parked, "finished")
    finally:
        stack.replace_workers()

    assert (ended["status"], ended["terminalReason"]) == ("completed_partial", "continued")
    assert "The rest." in room.answer(ended)["content"]
