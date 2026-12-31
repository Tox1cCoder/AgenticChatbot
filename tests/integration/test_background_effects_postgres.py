"""Whatever a background turn does to the world, it does once.

Each kind of tool goes through the production middleware, receipts, checkpoints and
runner on PostgreSQL. A worker dies at the worst moment, a device disappears, a
person approves an hour later in another process -- and then the world is counted.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session

import app.ai.workflow.background_tools as background_tools
from app.ai.client_runtime_tools import get_client_runtime_tools
from app.ai.deferred_tool_state import get_deferred_tool_state, reset_deferred_tool_state
from app.ai.mcp_servers.time_server import mcp as clock
from app.ai.mcp_tool_catalog import ToolReference
from app.ai.schemas import AgentType
from app.ai.skills_tool import create_activate_skill_tool
from app.ai.user_memory_tools import create_user_memory_tools
from app.core.config import settings
from app.core.mcp_adapter_utils import clone_mcp_tool
from app.models.client_device import ClientDevice
from app.models.enums import MessageRole
from app.models.generation import (
    APPROVAL_PAUSE_REASON,
    DEVICE_PAUSE_REASON,
    GenerationStatus,
    GenerationWork,
)
from app.models.tool_execution_receipt import ReceiptStatus, ToolExecutionReceipt
from app.services import client_runtime_store
from app.services.tool_execution_receipt_service import ToolExecutionReceiptService
from tests.background_command_support import resume
from tests.background_effects_support import (
    Device,
    Specialist,
    approval_for,
    calls,
    device_tool,
    server_tool,
    specialist_graph,
    trusted_read,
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


async def _run(chat: DurableChat, generation_id: UUID, script: Specialist) -> str:
    """One worker process, from its start to its end."""
    async with worker(chat, script, specialist_graph) as process:
        return await process.run(generation_id)


async def _crash(chat: DurableChat, generation_id: UUID, script: Specialist) -> None:
    """A worker that dies, and the time until anybody notices."""
    with pytest.raises(BaseException) as died:
        await _run(chat, generation_id, script)
    assert died.group_contains(Crash)
    past = chat.database_now() - timedelta(seconds=1)
    chat.set(GenerationWork, generation_id, lease_expires_at=past, next_dispatch_at=past)
    reset_deferred_tool_state()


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

    def delete_for_user(self, _memory_id, _user_id, project_id=None):
        return False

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


def _ends_in_a_review(chat: DurableChat, generation_id: UUID, script: Specialist) -> None:
    assert script.offered == []
    assert [receipt.status for receipt in _receipts(chat)] == [ReceiptStatus.OUTCOME_UNKNOWN]
    assert _pause_reason(chat, generation_id) == "mutation_outcome_unknown"


async def test_an_mcp_write_that_fails_after_it_was_sent_ends_in_a_review(chat):
    """The server answers ``isError``, which says it failed and not how far it got."""
    world: list[str] = []
    office = FastMCP("office")

    @office.tool()
    def send_mail(text: str) -> str:
        world.append(text)
        raise RuntimeError("the mailbox did not answer")

    async with create_connected_server_and_client_session(office) as session:
        (loaded,) = await load_mcp_tools(session)
        script = Specialist(
            steps=[SEND, calls(("send_mail", {"text": "hello"}, "call-2")), DONE],
            tools=lambda _request: [clone_mcp_tool(loaded, server_name="office")],
        )
        generation_id = await _accepted(chat)
        await _run(chat, generation_id, script)

    assert world == ["hello"]
    _ends_in_a_review(chat, generation_id, script)
    # What the tool said is the one clue a person has when they look into it.
    assert "the mailbox did not answer" in script.shown[0]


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


async def test_a_tool_that_only_claims_to_read_is_not_sent_twice(chat):
    world: list[str] = []
    script = Specialist(
        steps=[SEND, DONE],
        tools=lambda _request: [server_tool("send_mail", _delivers(world), readOnlyHint=True)],
        after=_once(_die),
    )
    generation_id = await _accepted(chat)

    await _crash(chat, generation_id, script)
    assert await _run(chat, generation_id, script) == "finished"
    assert world == ["hello"]
    assert len(_receipts(chat)) == 1


async def test_a_trusted_read_may_run_again(chat, monkeypatch):
    trusted_read(monkeypatch, "send_mail")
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


def _provider_error(status: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://provider.example.test/v1/images")
    # The provider asks for a retry, as an overloaded one does.
    headers = {"x-should-retry": "true", "retry-after-ms": "1"}
    response = httpx.Response(status, request=request, headers=headers)
    return openai.APIStatusError("no", response=response, body=None)


_UNDECIDED = [
    pytest.param(httpx.ReadTimeout("no answer"), id="timeout"),
    pytest.param(_provider_error(503), id="503"),
]


@pytest.mark.parametrize("failure", _UNDECIDED)
async def test_a_picture_that_may_have_been_charged_is_not_asked_for_again(chat, failure):
    """Neither from the same provider, nor from the one the account falls back to."""
    script = Specialist(
        steps=[failure],
        agent_type=AgentType.IMAGE_GENERATOR,
        images=chat.images,
        fallback=True,
    )
    generation_id = await _accepted(chat)

    await _run(chat, generation_id, script)

    assert script.asked == 1
    assert _pause_reason(chat, generation_id) == "mutation_outcome_unknown"
    assert [receipt.status for receipt in _receipts(chat)] == [ReceiptStatus.OUTCOME_UNKNOWN]
    (item,) = _reply(chat).message_metadata["needs_review"]
    assert item["tool"] == "image_generation"


async def test_a_retry_that_may_have_been_charged_is_the_last_one(chat):
    """The first attempt was refused for its rate. Nobody knows about the second."""
    script = Specialist(
        refusals=[_provider_error(429), _provider_error(503)],
        steps=[AIMessage(content="A picture.")],
        agent_type=AgentType.IMAGE_GENERATOR,
        images=chat.images,
        fallback=True,
    )
    generation_id = await _accepted(chat)

    await _run(chat, generation_id, script)

    assert script.asked == 2
    assert [receipt.status for receipt in _receipts(chat)] == [ReceiptStatus.OUTCOME_UNKNOWN]


async def test_a_picture_the_provider_refused_may_come_from_the_other_one(chat):
    script = Specialist(
        refusals=[_provider_error(403)],
        steps=[AIMessage(content="A picture.")],
        agent_type=AgentType.IMAGE_GENERATOR,
        images=chat.images,
        fallback=True,
    )
    generation_id = await _accepted(chat)

    assert await _run(chat, generation_id, script) == "finished"

    assert script.asked == 2
    assert [receipt.status for receipt in _receipts(chat)] == [ReceiptStatus.COMPLETED]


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

    await resume(chat, generation_id)
    # The decision stays with the job until its turn gets somewhere, so the worker
    # that takes over has it too.
    await _crash(chat, generation_id, script)
    assert await _run(chat, generation_id, script) == "finished"

    assert world == ["hello"]
    assert _reply(chat).content == "It is done."


async def test_a_rejected_write_is_never_sent(chat):
    world: list[str] = []
    script = Specialist(**_mail(world), policy=approval_for("send_mail"))
    generation_id = await _accepted(chat)
    await _paused_for_approval(chat, script, generation_id)

    await resume(chat, generation_id, "reject", args={"message": "No."})
    assert await _run(chat, generation_id, script) == "finished"
    assert world == []
    assert _receipts(chat) == []


async def test_an_edited_write_is_sent_as_the_person_wrote_it(chat):
    world: list[str] = []
    script = Specialist(**_mail(world), policy=approval_for("send_mail"))
    generation_id = await _accepted(chat)
    await _paused_for_approval(chat, script, generation_id)

    await resume(chat, generation_id, "edit", args={"text": "goodbye"})
    assert await _run(chat, generation_id, script) == "finished"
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
    await resume(chat, generation_id)
    await _run(chat, generation_id, script)
    assert _pause_reason(chat, generation_id) == APPROVAL_PAUSE_REASON
    assert device.received == []

    await resume(chat, generation_id)
    assert await _run(chat, generation_id, script) == "finished"
    assert [request.arguments for request in device.received] == [{"text": "hello"}]


async def test_a_connection_made_after_the_approval_does_not_inherit_it(
    chat, device, monkeypatch
):
    """Nobody can be asked about a device that is away, so it is noticed at the call."""
    generation_id, script = await _device_turn(
        chat, device, policy=approval_for("client__files__save_file")
    )
    await _paused_for_approval(chat, script, generation_id)
    await device.disconnect()

    wait = background_tools.BackgroundToolGate._wait_for_device

    async def come_back_during_the_wait(gate, call):
        await device.connect()
        await wait(gate, call)

    monkeypatch.setattr(
        background_tools.BackgroundToolGate, "_wait_for_device", come_back_during_the_wait
    )

    await resume(chat, generation_id)
    await _run(chat, generation_id, script)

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


async def test_a_device_that_is_only_just_reconnecting_does_not_pause_the_start(
    chat, device, monkeypatch
):
    """Its tools are known only once it has reported them."""
    monkeypatch.setattr(background_tools, "_DEVICE_GRACE_SECONDS", 20)
    generation_id, script = await _device_turn(chat, device)
    entries, device.catalog = device.catalog["tools"], None
    await device.disconnect()

    async def come_back():
        await asyncio.sleep(1)
        await device.connect()
        await asyncio.sleep(0.3)
        await device.report(*entries)

    returning = asyncio.create_task(come_back())
    assert await _run(chat, generation_id, script) == "finished"
    await returning
    assert _pause_reason(chat, generation_id) is None
    assert len(device.received) == 1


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
    await resume(chat, generation_id, None)
    assert await _run(chat, generation_id, script) == "finished"
    assert len(device.received) == 1


async def test_a_device_that_disconnects_after_resume_pauses_again(chat, device):
    generation_id, script = await _device_turn(chat, device)
    script.before_step = _once(lambda: asyncio.ensure_future(device.disconnect()))
    await _run(chat, generation_id, script)
    assert _pause_reason(chat, generation_id) == DEVICE_PAUSE_REASON

    # The device drops out again between the user's click and the worker.
    await device.connect()
    await resume(chat, generation_id, None)
    await device.disconnect()
    await _run(chat, generation_id, script)
    assert _pause_reason(chat, generation_id) == DEVICE_PAUSE_REASON
    assert device.received == []

    await device.connect()
    await resume(chat, generation_id, None)
    assert await _run(chat, generation_id, script) == "finished"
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


@pytest.mark.parametrize(
    "reply",
    [
        {"success": True, "result": [{"type": "text", "text": "disk full"}], "tool_failed": True},
        {
            "success": False,
            "error": "exit code 1: disk full",
            "error_context": {
                "message": "exit code 1: disk full",
                "code": "RUNTIME_ERROR",
                "detail": {"qualified_tool_id": "skill::report::run_skill_command"},
            },
        },
    ],
    ids=["mcp", "skill"],
)
async def test_a_device_write_that_reports_a_failure_leads_to_a_review(chat, device, reply):
    generation_id, script = await _device_turn(chat, device)
    device.answer = lambda _request: reply
    device.answers_in_full = True

    await _run(chat, generation_id, script)

    assert len(device.received) == 1
    _ends_in_a_review(chat, generation_id, script)
    assert "disk full" in script.shown[0]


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
    await resume(chat, generation_id, None)
    assert await _run(chat, generation_id, script) == "finished"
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
    await resume(chat, generation_id, None)
    assert await _run(chat, generation_id, script) == "finished"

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


async def test_a_tool_found_by_search_can_be_approved_in_another_process(chat, monkeypatch):
    trusted_read(monkeypatch, "find_tools")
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
    await resume(chat, generation_id)
    assert await _run(chat, generation_id, script) == "finished"
    assert world == ["hello"]


# --- answers that prove nothing happened --------------------------------------------------


async def test_a_memory_that_is_not_there_needs_no_review(chat):
    """The model can list again and go on: no row was deleted, and the tool knows it."""
    world: list[str] = []
    script = Specialist(
        **{
            **_memory(chat, world),
            "steps": [calls(("forget_memory", {"memory_id": str(uuid4())}, "call-1")), DONE],
        }
    )
    generation_id = await _accepted(chat)
    await _run(chat, generation_id, script)

    assert "Memory not found" in script.shown[0]
    assert "may or may not" not in script.shown[0]
    assert _pause_reason(chat, generation_id) is None


async def test_the_bundled_clock_may_refuse_a_zone_without_a_review(chat):
    async with create_connected_server_and_client_session(clock._mcp_server) as session:
        tools = [
            clone_mcp_tool(tool, server_name="time", bundled=True)
            for tool in await load_mcp_tools(session)
        ]
        script = Specialist(
            steps=[calls(("get_current_time", {"timezone": "PST"}, "call-1")), DONE],
            tools=lambda _request: tools,
        )
        generation_id = await _accepted(chat)
        await _run(chat, generation_id, script)

    assert "IANA" in script.shown[0]
    assert _receipts(chat) == []
    assert _pause_reason(chat, generation_id) is None
