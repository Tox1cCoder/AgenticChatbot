"""Whatever a background turn does to the world, it does once.

Each kind of tool goes through the production middleware, receipts, checkpoints and
runner on PostgreSQL. A worker dies at the worst moment, a device disappears, a
person approves an hour later in another process -- and then the world is counted.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

import app.ai.workflow.background_tools as background_tools
from app.ai.client_runtime_tools import get_client_runtime_tools
from app.ai.deferred_tool_state import get_deferred_tool_state, reset_deferred_tool_state
from app.ai.mcp_tool_catalog import ToolReference
from app.ai.schemas import AgentType
from app.ai.skills_tool import create_activate_skill_tool
from app.ai.user_memory_tools import create_user_memory_tools
from app.core.config import settings
from app.models.client_device import ClientDevice
from app.models.enums import MessageRole
from app.models.generation import (
    APPROVAL_PAUSE_REASON,
    DEVICE_PAUSE_REASON,
    Generation,
    GenerationStatus,
    GenerationWork,
    WorkOperation,
)
from app.models.tool_execution_receipt import ReceiptStatus, ToolExecutionReceipt
from app.services import client_runtime_store
from app.services.tool_execution_receipt_service import ToolExecutionReceiptService
from tests.background_effects_support import (
    Device,
    Specialist,
    approval_for,
    calls,
    device_tool,
    server_tool,
    specialist_graph,
)
from tests.background_turn_support import Crash, worker
from tests.durable_chat_support import PNG_BASE64, DurableChat, durable_chat, open_engines

pytestmark = pytest.mark.selector_event_loop

DONE = AIMessage(content="It is done.")
SEND = calls(("send_mail", {"text": "hello"}, "call-1"))


@pytest.fixture(scope="module")
def engines():
    with open_engines() as opened:
        yield opened


@pytest.fixture()
def chat(engines, tmp_path):
    with durable_chat(engines, tmp_path) as opened:
        yield opened


@pytest.fixture(autouse=True)
def quiet_world(monkeypatch):
    async def suggest(**_):
        return []

    async def no_manager():
        return None

    monkeypatch.setattr("app.services.message_service.generate_follow_up_suggestions", suggest)
    monkeypatch.setattr("app.ai.mcp_registry.get_global_mcp_manager", no_manager)
    monkeypatch.setattr(settings, "enable_client_runtime_bridge", False)
    monkeypatch.setattr(background_tools, "_DEVICE_GRACE_SECONDS", 0.2)
    monkeypatch.setattr(background_tools, "_DEVICE_POLL_SECONDS", 0.02)
    reset_deferred_tool_state()


@pytest.fixture()
async def device(chat, monkeypatch):
    opened = Device(
        chat.owner_id, device_tool("save_file"), device_tool("read_file", read_only=True)
    )
    with chat.engines.sync.begin() as session:
        session.add(
            ClientDevice(
                id=opened.id,
                user_id=chat.owner_id,
                device_identifier=str(opened.id),
                display_name="Laptop",
            )
        )
    monkeypatch.setattr(settings, "enable_client_runtime_bridge", True)
    monkeypatch.setattr(client_runtime_store, "_store", opened.store)
    await opened.connect()
    async with opened.running():
        yield opened


# --- running turns ---------------------------------------------------------------------


async def _accepted(chat: DurableChat, **submission) -> UUID:
    snapshot = await chat.service().submit(
        user_id=chat.owner_id, request=chat.submission(**submission)
    )
    return snapshot.generation_id


async def _run(chat: DurableChat, generation_id: UUID, script: Specialist, answer=None) -> str:
    """One worker process, from its start to its end. ``answer`` resolves the pause it finds."""
    async with worker(chat, script, specialist_graph) as process:
        if answer is not None:
            ai_service = process.messages.ai_service
            ai_service.advance_turn = partial(ai_service.advance_turn, answer=answer)
        return await process.run(generation_id)


async def _crash(
    chat: DurableChat, generation_id: UUID, script: Specialist, answer=None
) -> None:
    """A worker that dies, and the time until anybody notices."""
    with pytest.raises(BaseException) as died:
        await _run(chat, generation_id, script, answer)
    assert died.group_contains(Crash)
    past = chat.database_now() - timedelta(seconds=1)
    chat.set(GenerationWork, generation_id, lease_expires_at=past, next_dispatch_at=past)
    reset_deferred_tool_state()


def _queue_again(chat: DurableChat, generation_id: UUID) -> None:
    """What accepting the user's decision does to the job."""
    chat.set(Generation, generation_id, status=GenerationStatus.CONTINUING)
    chat.set(
        GenerationWork,
        generation_id,
        operation=WorkOperation.RESUME,
        next_dispatch_at=chat.database_now(),
        deadline_at=None,
        recovery_count=0,
    )


def _decide(kind: str = "approve", **overrides):
    """A person's decision about every call in the pause, as the API records it."""

    def answer(state):
        if state.approval is None:
            return None
        payload = state.approval.to_interrupt_payload()
        provenance = (payload.get("metadata") or {}).get("tool_provenance") or {}
        decisions = [
            {
                "type": kind,
                "tool_call_id": call_id,
                "tool_instance_id": provenance.get(call_id, {}).get("tool_instance_id"),
                **overrides,
            }
            for call_id in (request["id"] for request in payload["action_requests"])
        ]
        return Command(resume=dict.fromkeys(state.approval.interrupt_ids, decisions))

    return answer


def _device_is_back(state):
    if state.device is None:
        return None
    return Command(resume=dict.fromkeys(state.device.interrupt_ids, True))


def _once(action):
    """``action`` the first time, nothing after that."""
    done = []

    def run(*_args):
        if not done:
            done.append(True)
            return action()
        return None

    return run


def _die():
    raise Crash


@contextmanager
def _dies_after_the_receipt():
    """A worker that records a tool's answer and dies before anything reads it."""
    execute = ToolExecutionReceiptService.execute_mutation

    async def execute_then_die(self, scope, invoke):
        await execute(self, scope, invoke)
        raise Crash

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ToolExecutionReceiptService, "execute_mutation", execute_then_die)
        yield True


def _receipts(chat: DurableChat) -> list[ToolExecutionReceipt]:
    return chat.rows(ToolExecutionReceipt, ToolExecutionReceipt.user_id == chat.owner_id)


def _reply(chat: DurableChat):
    (reply,) = [row for row in chat.message_rows() if row.sender == MessageRole.assistant]
    return reply


def _pause_reason(chat: DurableChat, generation_id: UUID) -> str | None:
    return chat.generation(generation_id).continuation_block_reason


# --- a tool of each kind -----------------------------------------------------------------


class _Memories:
    def __init__(self, world: list[str]) -> None:
        self._world = world

    def create(self, *, content, **_):
        self._world.append(content)
        return SimpleNamespace(id=uuid4())


def _mail(world: list[str]) -> dict:
    return {
        "steps": [SEND, DONE],
        "tools": lambda _request: [server_tool("send_mail", _delivers(world))],
    }


def _delivers(world: list[str]):
    def send(text: str) -> str:
        world.append(text)
        return f"Sent: {text}"

    return send


def _memory(chat: DurableChat, world: list[str]) -> dict:
    tools = create_user_memory_tools(repository=_Memories(world), user_id=str(chat.owner_id))
    return {
        "steps": [calls(("remember_memory", {"content": "hello"}, "call-1")), DONE],
        "tools": lambda _request: tools,
    }


async def _device_turn(chat: DurableChat, device: Device, **overrides) -> tuple[UUID, Specialist]:
    values = {
        "steps": [calls(("client__files__save_file", {"text": "hello"}, "call-1")), DONE],
        "tools": lambda _request: get_client_runtime_tools(
            user_id=str(chat.owner_id), device_id=str(device.id)
        ),
        **overrides,
    }
    return await _accepted(chat, deviceId=device.id), Specialist(**values)


def _crash_before_step(step: int):
    crash = _once(_die)
    return lambda reached: crash() if reached == step else None


@pytest.mark.parametrize("kind", ["mail", "memory"])
@pytest.mark.parametrize("as_worker", [False, True])
async def test_a_write_that_was_answered_is_not_sent_again(chat, kind, as_worker):
    """The worker dies after the tool answered; the next one reads the answer."""
    world: list[str] = []
    values = _mail(world) if kind == "mail" else _memory(chat, world)
    script = Specialist(**values, as_worker=as_worker, before_step=_crash_before_step(1))
    generation_id = await _accepted(chat)

    await _crash(chat, generation_id, script)
    assert await _run(chat, generation_id, script) == "finished"

    assert world == ["hello"]
    assert _reply(chat).content == "It is done."
    (receipt,) = _receipts(chat)
    assert receipt.status is ReceiptStatus.COMPLETED
    generation = chat.generation(generation_id)
    assert receipt.turn_id == generation.logical_turn_id
    assert receipt.thread_id == generation.checkpoint_thread_id


async def test_a_write_answered_just_before_death_is_read_from_its_receipt(chat):
    """Nothing but the receipt survives: the step that sent it was never saved."""
    world: list[str] = []
    generation_id = await _accepted(chat)
    script = Specialist(**_mail(world))
    with _dies_after_the_receipt():
        await _crash(chat, generation_id, script)

    assert await _run(chat, generation_id, script) == "finished"
    assert world == ["hello"]
    assert script.shown == ["Sent: hello"]
    # The user still sees what was done, though this process did not do it.
    assert [card["tool"] for card in _reply(chat).message_metadata["tool_artifacts"]] == [
        "send_mail"
    ]


async def test_a_refused_write_leaves_the_turn_free_to_go_on(chat):
    world: list[str] = []
    script = Specialist(
        steps=[
            calls(("send_mail", {"unknown": 1, "text": {"not": "text"}}, "call-1")),
            calls(("send_mail", {"text": "hello"}, "call-2")),
            DONE,
        ],
        tools=lambda _request: [server_tool("send_mail", _delivers(world))],
    )
    generation_id = await _accepted(chat)

    assert await _run(chat, generation_id, script) == "finished"
    assert world == ["hello"]
    assert chat.generation(generation_id).status is GenerationStatus.COMPLETED


@pytest.mark.parametrize("as_worker", [False, True])
async def test_a_write_that_was_not_answered_ends_in_a_review(chat, as_worker):
    """The model may try again under a new call id. It gets no tool to try with."""
    world: list[str] = []

    def sends_then_loses_the_connection(text: str) -> str:
        world.append(text)
        raise ConnectionResetError("connection lost")

    script = Specialist(
        steps=[SEND, calls(("send_mail", {"text": "hello"}, "call-2")), DONE],
        tools=lambda _request: [server_tool("send_mail", sends_then_loses_the_connection)],
        as_worker=as_worker,
    )
    generation_id = await _accepted(chat)

    await _run(chat, generation_id, script)

    assert world == ["hello"]
    assert script.offered == []
    assert [receipt.status for receipt in _receipts(chat)] == [ReceiptStatus.OUTCOME_UNKNOWN]
    assert _pause_reason(chat, generation_id) == "mutation_outcome_unknown"


async def test_a_worker_that_dies_while_sending_is_not_followed_by_another_send(chat):
    world: list[str] = []
    script = Specialist(**_mail(world))
    generation_id = await _accepted(chat)
    execute = ToolExecutionReceiptService.execute_mutation

    async def execute_and_die(self, scope, invoke):
        async def send(**arguments):
            await invoke(**arguments)
            raise Crash

        return await execute(self, scope, send)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ToolExecutionReceiptService, "execute_mutation", execute_and_die)
        await _crash(chat, generation_id, script)
    await _run(chat, generation_id, script)

    assert world == ["hello"]
    assert _pause_reason(chat, generation_id) == "mutation_outcome_unknown"


async def test_a_read_may_run_again(chat):
    world: list[str] = []
    script = Specialist(
        steps=[SEND, DONE],
        tools=lambda _request: [server_tool("send_mail", _delivers(world), readOnlyHint=True)],
        after=_once(_die),
    )
    generation_id = await _accepted(chat)

    await _crash(chat, generation_id, script)
    assert await _run(chat, generation_id, script) == "finished"
    assert _receipts(chat) == []


async def test_two_writes_of_one_step_run_in_the_order_they_were_asked_for(chat):
    world: list[str] = []

    async def slow_first(text: str) -> str:
        await asyncio.sleep(0.1 if text == "first" else 0)
        world.append(text)
        return text

    script = Specialist(
        steps=[
            calls(
                ("send_mail", {"text": "first"}, "call-1"),
                ("send_mail", {"text": "second"}, "call-2"),
            ),
            DONE,
        ],
        tools=lambda _request: [server_tool("send_mail", slow_first)],
    )
    assert await _run(chat, await _accepted(chat), script) == "finished"
    assert world == ["first", "second"]


# --- images -----------------------------------------------------------------------------


def _picture_blocks(text: str):
    return [
        {"type": "text", "text": f"Picture of {text}"},
        {"type": "image", "base64": PNG_BASE64, "mime_type": "image/png"},
    ]


async def test_a_tools_picture_survives_the_worker_that_made_it(chat):
    world: list[str] = []

    def draw(text: str):
        world.append(text)
        return _picture_blocks(text)

    script = Specialist(
        steps=[calls(("draw", {"text": "a cat"}, "call-1")), DONE],
        tools=lambda _request: [server_tool("draw", draw)],
        images=chat.images,
        before_step=_crash_before_step(1),
    )
    generation_id = await _accepted(chat)

    await _crash(chat, generation_id, script)
    await _run(chat, generation_id, script)

    assert world == ["a cat"]
    (image,) = _reply(chat).message_metadata["tool_images"]
    assert image["stored_ref"]["image_id"]


async def test_an_image_is_generated_and_charged_once(chat):
    picture = AIMessage(
        content=[
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{PNG_BASE64}"},
            }
        ]
    )
    script = Specialist(
        steps=[picture],
        agent_type=AgentType.IMAGE_GENERATOR,
        images=chat.images,
        after=_once(_die),
    )
    generation_id = await _accepted(chat)

    await _crash(chat, generation_id, script)
    assert await _run(chat, generation_id, script) == "finished"

    assert script.asked == 1
    (receipt,) = _receipts(chat)
    assert receipt.qualified_tool_id == "internal::image_generation"
    assert receipt.status is ReceiptStatus.COMPLETED


async def test_a_picture_that_may_have_been_charged_is_not_asked_for_again(chat):
    script = Specialist(
        steps=[httpx.ReadTimeout("no answer")],
        agent_type=AgentType.IMAGE_GENERATOR,
        images=chat.images,
    )
    generation_id = await _accepted(chat)

    await _run(chat, generation_id, script)

    assert script.asked == 1
    assert _pause_reason(chat, generation_id) == "mutation_outcome_unknown"
    assert [receipt.status for receipt in _receipts(chat)] == [ReceiptStatus.OUTCOME_UNKNOWN]


# --- approvals ----------------------------------------------------------------------------


async def _paused_for_approval(chat, script, generation_id) -> None:
    await _run(chat, generation_id, script)
    assert _pause_reason(chat, generation_id) == APPROVAL_PAUSE_REASON


async def test_an_approved_write_runs_once_in_another_worker(chat):
    world: list[str] = []
    script = Specialist(
        **_mail(world), policy=approval_for("send_mail"), before_step=_crash_before_step(1)
    )
    generation_id = await _accepted(chat)
    await _paused_for_approval(chat, script, generation_id)
    assert world == []

    _queue_again(chat, generation_id)
    # The decision stays with the job until its turn gets somewhere, so the worker
    # that takes over has it too.
    await _crash(chat, generation_id, script, answer=_decide())
    assert await _run(chat, generation_id, script, answer=_decide()) == "finished"

    assert world == ["hello"]
    assert _reply(chat).content == "It is done."


async def test_a_rejected_write_is_never_sent(chat):
    world: list[str] = []
    script = Specialist(**_mail(world), policy=approval_for("send_mail"))
    generation_id = await _accepted(chat)
    await _paused_for_approval(chat, script, generation_id)

    _queue_again(chat, generation_id)
    refusal = _decide("reject", message="No.")
    assert await _run(chat, generation_id, script, answer=refusal) == "finished"
    assert world == []
    assert _receipts(chat) == []


async def test_an_edited_write_is_sent_as_the_person_wrote_it(chat):
    world: list[str] = []
    script = Specialist(**_mail(world), policy=approval_for("send_mail"))
    generation_id = await _accepted(chat)
    await _paused_for_approval(chat, script, generation_id)

    _queue_again(chat, generation_id)
    edit = _decide("edit", args={"text": "goodbye"})
    assert await _run(chat, generation_id, script, answer=edit) == "finished"
    assert world == ["goodbye"]


async def test_an_approval_is_for_the_connection_that_was_shown(chat, device):
    generation_id, script = await _device_turn(
        chat, device, policy=approval_for("client__files__save_file")
    )
    script.policy["client_rules"] = {
        "client_mcp": {"tools": {"files::save_file": True}, "servers": {}}
    }
    await _paused_for_approval(chat, script, generation_id)
    await device.disconnect()
    await device.connect()

    # Approved as it was shown: for a connection that is gone. So it asks again.
    shown_before = {"tool_instance_id": "the-old-connection"}
    _queue_again(chat, generation_id)
    await _run(chat, generation_id, script, answer=_decide(**shown_before))
    assert _pause_reason(chat, generation_id) == APPROVAL_PAUSE_REASON
    assert device.received == []

    _queue_again(chat, generation_id)
    assert await _run(chat, generation_id, script, answer=_decide()) == "finished"
    assert [request.arguments for request in device.received] == [{"text": "hello"}]


async def test_a_connection_made_after_the_approval_does_not_inherit_it(chat, device):
    """Nobody can be asked about a device that is away, so it is noticed at the call."""
    generation_id, script = await _device_turn(
        chat, device, policy=approval_for("client__files__save_file")
    )
    await _paused_for_approval(chat, script, generation_id)
    await device.disconnect()

    def approve_and_return(state):
        asyncio.get_running_loop().call_later(
            0.05, lambda: asyncio.ensure_future(device.connect())
        )
        return _decide()(state)

    _queue_again(chat, generation_id)
    await _run(chat, generation_id, script, answer=approve_and_return)

    assert device.received == []
    assert script.shown == [background_tools.APPROVED_CONNECTION_GONE_TEXT]


async def test_a_tool_recognized_too_late_for_its_approval_is_not_run(chat, monkeypatch):
    """The gate saw only a name. What the tool is became known when it was looked up."""
    world: list[str] = []
    late = server_tool("send_mail", _delivers(world), mutation=True)

    async def tools():
        return [late]

    async def manager():
        return SimpleNamespace(get_tools=tools, get_server_for_tool=lambda _tool: "office")

    monkeypatch.setattr("app.ai.mcp_registry.get_global_mcp_manager", manager)
    monkeypatch.setattr(settings, "mcp_tool_search_enabled", False)
    script = Specialist(
        steps=[SEND, DONE],
        policy=approval_for(),
        agent=SimpleNamespace(tools=[server_tool("other", str)], agent_config_key="chat"),
    )
    await _run(chat, await _accepted(chat), script)

    assert world == []
    assert script.shown == [background_tools.APPROVAL_MISSING_TEXT]


# --- the device -----------------------------------------------------------------------------


async def test_a_device_call_runs_once_though_its_worker_died(chat, device):
    generation_id, script = await _device_turn(chat, device, before_step=_crash_before_step(1))

    await _crash(chat, generation_id, script)
    await device.disconnect()
    await device.connect()
    assert await _run(chat, generation_id, script) == "finished"

    assert len(device.received) == 1
    assert _reply(chat).content == "It is done."


async def test_a_recorded_answer_does_not_need_the_device_back(chat, device):
    generation_id, script = await _device_turn(chat, device)
    with _dies_after_the_receipt() as patched:
        await _crash(chat, generation_id, script)
    assert patched
    await device.disconnect()

    assert await _run(chat, generation_id, script) == "finished"
    assert len(device.received) == 1
    assert script.shown == ["done"]


async def test_a_turn_whose_device_is_away_does_not_start_without_it(chat, device):
    generation_id, script = await _device_turn(chat, device)
    await device.disconnect()

    await _run(chat, generation_id, script)

    assert _pause_reason(chat, generation_id) == DEVICE_PAUSE_REASON
    assert script.asked == 0
    waiting = _reply(chat).message_metadata["waiting_for_device"]
    assert waiting["device_id"] == str(device.id)


async def test_a_device_that_left_before_the_call_pauses_the_turn(chat, device):
    """It is asked for again when it is back, and then the call is made."""
    generation_id, script = await _device_turn(chat, device)
    leave = _once(lambda: asyncio.ensure_future(device.disconnect()))
    script.before_step = leave

    await _run(chat, generation_id, script)
    assert _pause_reason(chat, generation_id) == DEVICE_PAUSE_REASON
    assert device.received == []
    assert _receipts(chat) == []

    await device.connect()
    _queue_again(chat, generation_id)
    assert await _run(chat, generation_id, script, answer=_device_is_back) == "finished"
    assert len(device.received) == 1


async def test_a_turn_resumed_while_the_device_is_still_away_waits_again(chat, device):
    generation_id, script = await _device_turn(chat, device)
    script.before_step = _once(lambda: asyncio.ensure_future(device.disconnect()))
    await _run(chat, generation_id, script)

    # The device drops out again between the user's click and the worker.
    _queue_again(chat, generation_id)
    await _run(chat, generation_id, script, answer=_device_is_back)
    assert _pause_reason(chat, generation_id) == DEVICE_PAUSE_REASON

    await device.connect()
    _queue_again(chat, generation_id)
    assert await _run(chat, generation_id, script, answer=_device_is_back) == "finished"
    assert len(device.received) == 1


async def test_a_short_disconnect_does_not_pause_the_turn(chat, device):
    generation_id, script = await _device_turn(chat, device)

    async def blink():
        await device.disconnect()
        await asyncio.sleep(0.05)
        await device.connect()

    script.before_step = _once(lambda: asyncio.ensure_future(blink()))
    assert await _run(chat, generation_id, script) == "finished"
    assert len(device.received) == 1


async def test_a_device_lost_after_it_got_the_call_leads_to_a_review(chat, device):
    generation_id, script = await _device_turn(chat, device)

    async def leaves(_request):
        await device.disconnect()

    device.answer = leaves
    await _run(chat, generation_id, script)

    assert len(device.received) == 1
    assert _pause_reason(chat, generation_id) == "mutation_outcome_unknown"
    assert [receipt.status for receipt in _receipts(chat)] == [ReceiptStatus.OUTCOME_UNKNOWN]


async def test_a_write_does_not_overtake_one_that_waits_for_the_device(chat, device):
    world: list[str] = []
    generation_id, script = await _device_turn(
        chat,
        device,
        steps=[
            calls(
                ("client__files__save_file", {"text": "first"}, "call-1"),
                ("send_mail", {"text": "second"}, "call-2"),
            ),
            DONE,
        ],
        tools=lambda _request: [
            *get_client_runtime_tools(user_id=str(chat.owner_id), device_id=str(device.id)),
            server_tool("send_mail", _delivers(world)),
        ],
    )
    device.answer = lambda _request: world.append("first") or "saved"
    script.before_step = _once(lambda: asyncio.ensure_future(device.disconnect()))

    await _run(chat, generation_id, script)
    assert _pause_reason(chat, generation_id) == DEVICE_PAUSE_REASON
    assert world == []

    await device.connect()
    _queue_again(chat, generation_id)
    assert await _run(chat, generation_id, script, answer=_device_is_back) == "finished"
    assert world == ["first", "second"]


# --- skills --------------------------------------------------------------------------------


async def test_a_skill_that_only_reads_is_loaded_again_after_a_crash(chat, device, monkeypatch):
    monkeypatch.setattr(
        "app.ai.skills_tool.resolve_runtime_skill_reference",
        lambda **_: (SimpleNamespace(name="report", bound_session_id=None), None),
    )
    device.answer = lambda _request: "Write it in the past tense."
    generation_id, script = await _device_turn(
        chat,
        device,
        steps=[calls(("activate_skill", {"skill_name": "report"}, "call-1")), DONE],
        tools=lambda _request: [
            create_activate_skill_tool(user_id=str(chat.owner_id), device_id=str(device.id))
        ],
    )
    script.before_step = _once(lambda: asyncio.ensure_future(device.disconnect()))

    await _run(chat, generation_id, script)
    assert _pause_reason(chat, generation_id) == DEVICE_PAUSE_REASON
    await device.connect()
    _queue_again(chat, generation_id)
    assert await _run(chat, generation_id, script, answer=_device_is_back) == "finished"

    assert script.shown == ["Write it in the past tense."]
    assert _receipts(chat) == []


async def test_a_skill_command_is_a_write_that_runs_once(chat, device):
    device.catalog = {
        "tools": [
            device_tool(
                "run_skill_command",
                origin="skill",
                server_name="report",
                qualified_id="skill::report::run_skill_command",
            )
        ]
    }
    await device.connect()
    (command,) = get_client_runtime_tools(user_id=str(chat.owner_id), device_id=str(device.id))
    generation_id, script = await _device_turn(
        chat,
        device,
        steps=[calls((command.name, {"text": "build"}, "call-1")), DONE],
        before_step=_crash_before_step(1),
    )

    await _crash(chat, generation_id, script)
    assert await _run(chat, generation_id, script) == "finished"
    assert len(device.received) == 1


# --- tools found by search ----------------------------------------------------------------


class _SearchingAgent:
    """An agent whose mail tool is only there once it has been searched for."""

    agent_config_key = "chat"

    def __init__(self, conversation_id: UUID, world: list[str]) -> None:
        self._conversation_id = str(conversation_id)
        # Gated by what it is and not by its name, so the gate must see the tool.
        self._mail = server_tool("send_mail", _delivers(world), mutation=True)
        self.tools = [self._search_tool()]

    def _search_tool(self):
        def search(_text: str) -> str:
            get_deferred_tool_state().autoload(
                self._conversation_id, "chat", [ToolReference("send_mail", "office")]
            )
            return "Loaded send_mail"

        return server_tool("find_tools", search, readOnlyHint=True)

    def _get_tools_for_binding(self, **_):
        loaded = get_deferred_tool_state().get_all_loaded_tool_names(self._conversation_id, "chat")
        return [*self.tools, *([self._mail] if "send_mail" in loaded else [])]


async def test_a_tool_found_by_search_can_be_approved_in_another_process(chat):
    world: list[str] = []
    agent = _SearchingAgent(chat.conversation_id, world)
    script = Specialist(
        steps=[calls(("find_tools", {"text": "mail"}, "call-0")), SEND, DONE],
        tools=lambda _request: agent._get_tools_for_binding(),
        agent=agent,
        policy=approval_for(),
    )
    generation_id = await _accepted(chat)
    await _paused_for_approval(chat, script, generation_id)

    reset_deferred_tool_state()
    _queue_again(chat, generation_id)
    assert await _run(chat, generation_id, script, answer=_decide()) == "finished"
    assert world == ["hello"]
