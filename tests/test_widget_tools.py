"""What the widget tools promise the model: an owned, typed and current widget."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.tools import StructuredTool

from app.ai.agents.base_agent import _bind_widget_session_tools
from app.ai.mcp_servers.widgets_server import mcp
from app.ai.tool_execution import refused_arguments
from app.core.mcp_adapter_utils import clone_mcp_tool
from app.services import widget_runtime
from app.services.widget_runtime import InMemoryWidgetStore, WidgetStatus
from tests.tool_call_support import acall_tool, call_bundled_tool

CONVERSATION = "11111111-1111-4111-8111-111111111111"
ANOTHER = "22222222-2222-4222-8222-222222222222"
STATE = {"html": "<!doctype html><p>one</p>", "height": 420}
NEXT = {"html": "<!doctype html><p>two</p>", "height": 420}


@pytest.fixture
def store(monkeypatch) -> InMemoryWidgetStore:
    created = InMemoryWidgetStore()
    monkeypatch.setattr(widget_runtime, "_widget_store", created)
    return created


async def _tools(conversation_id: str | None = CONVERSATION) -> dict[str, Any]:
    """The widget tools as an agent has them, answered by the server in this process."""

    def served(tool: Any) -> StructuredTool:
        async def call(**arguments: Any) -> Any:
            failed, text = await call_bundled_tool(mcp, tool.name, arguments)
            if failed:
                raise ValueError(text)
            return text

        return StructuredTool(
            name=tool.name,
            description=tool.description or "",
            args_schema=tool.inputSchema,
            coroutine=call,
            metadata=tool.annotations.model_dump() if tool.annotations else None,
        )

    tools = [
        clone_mcp_tool(served(tool), server_name="widgets") for tool in await mcp.list_tools()
    ]
    return {tool.name: tool for tool in _bind_widget_session_tools(tools, conversation_id)}


async def _refused(name: str, args: dict[str, Any]) -> str:
    """What the model reads of a call that was refused before it was sent."""
    text, artifact = await acall_tool(
        (await _tools())[name], args, conversation_id=CONVERSATION
    )
    assert artifact["status"] == "error"
    assert artifact.get("rejected_before_effect") is True, text
    return text


# --- updating ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_update_of_the_current_version_is_applied(store):
    widget = await store.create(CONVERSATION, dict(STATE))

    failed, text = await call_bundled_tool(
        mcp, "widget_update", {"widget_id": widget.widget_id, "state": NEXT, "version": 1}
    )

    assert not failed, text
    assert json.loads(text)["version"] == 2
    assert (await store.get(widget.widget_id)).state == NEXT


@pytest.mark.parametrize("version", [1, 3, 99])
@pytest.mark.asyncio
async def test_an_update_of_another_version_changes_nothing(store, version):
    widget = await store.create(CONVERSATION, dict(STATE))
    await store.patch(widget.widget_id, {"caption": "typed by the reader"})

    failed, text = await call_bundled_tool(
        mcp, "widget_update", {"widget_id": widget.widget_id, "state": NEXT, "version": version}
    )

    assert failed
    assert "version_conflict" in text
    assert "version 2" in text and "widget_get_state" in text
    current = await store.get(widget.widget_id)
    assert (current.version, current.state["caption"]) == (2, "typed by the reader")


@pytest.mark.parametrize("version", [None, 0, -1])
@pytest.mark.asyncio
async def test_an_update_has_to_name_the_version_it_replaces(store, version):
    widget = await store.create(CONVERSATION, dict(STATE))
    args = {"widget_id": widget.widget_id, "state": NEXT}
    if version is not None:
        args["version"] = version

    failed, text = await call_bundled_tool(mcp, "widget_update", args)
    refused = refused_arguments(
        (await _tools())["widget_update"], {"name": "widget_update", "args": args}, CONVERSATION
    )

    assert failed and "version" in text
    assert refused is not None and "version" in refused
    assert (await store.get(widget.widget_id)).state == STATE


@pytest.mark.parametrize("tool", ["widget_update", "widget_close", "widget_get_state"])
@pytest.mark.asyncio
async def test_a_widget_that_does_not_exist_is_a_failed_call(store, tool):
    args: dict[str, Any] = {"widget_id": ANOTHER}
    if tool == "widget_update":
        args |= {"state": NEXT, "version": 1}

    failed, text = await call_bundled_tool(mcp, tool, args)

    assert failed
    assert "not_found" in text and ANOTHER in text


@pytest.mark.asyncio
async def test_a_closed_widget_can_be_read_but_not_changed(store):
    widget = await store.create(CONVERSATION, dict(STATE))
    await store.close(widget.widget_id)

    read_failed, read = await call_bundled_tool(
        mcp, "widget_get_state", {"widget_id": widget.widget_id}
    )
    failed, text = await call_bundled_tool(
        mcp, "widget_update", {"widget_id": widget.widget_id, "state": NEXT, "version": 2}
    )

    assert not read_failed
    assert (json.loads(read)["status"], json.loads(read)["state"]) == ("closed", STATE)
    assert failed and "closed" in text
    after = await store.get(widget.widget_id)
    assert (after.status, after.version, after.state) == (WidgetStatus.CLOSED, 2, STATE)


# --- before the call is sent ------------------------------------------------


@pytest.mark.parametrize("change", ["stale", "closed"])
@pytest.mark.asyncio
async def test_an_update_that_cannot_apply_is_refused_before_it_is_sent(store, change):
    """A write that failed after it was sent leaves a background turn waiting for review."""
    widget = await store.create(CONVERSATION, dict(STATE))
    if change == "closed":
        await store.close(widget.widget_id)
    else:
        await store.patch(widget.widget_id, {"caption": "newer"})

    text = await _refused(
        "widget_update", {"widget_id": widget.widget_id, "state": NEXT, "version": 1}
    )

    assert ("closed" if change == "closed" else "version 2") in text


@pytest.mark.asyncio
async def test_nobody_reaches_a_widget_whose_owner_cannot_be_checked(store, monkeypatch):
    async def unreachable(_widget_id: str) -> None:
        raise ConnectionError("redis://:secret@cache is down")

    monkeypatch.setattr(store, "get", unreachable)

    assert "secret" not in await _refused("widget_get_state", {"widget_id": ANOTHER})


@pytest.mark.parametrize(
    ("state", "problem"),
    [
        ({"html": ["<p>"], "height": 400}, "html"),
        ({"html": "", "height": 400}, "html"),
        ({"html": "<p>x</p>"}, "height"),
        ({"html": "<p>x</p>", "height": "tall"}, "height"),
        ({"html": "<p>x</p>", "height": "nan"}, "height"),
        ({"html": "<p>x</p>", "height": 5000}, "height"),
        ({"html": "<p>x</p>", "height": 400, "caption": {"a": 1}}, "caption"),
        ('{"html": "<p>', "one JSON object"),
        ("no object", "object"),
    ],
)
@pytest.mark.parametrize("tool", ["widget_create", "widget_update"])
@pytest.mark.asyncio
async def test_a_state_the_contract_refuses_is_never_sent(store, tool, state, problem):
    args = (
        {"initial_state": state}
        if tool == "widget_create"
        else {"widget_id": ANOTHER, "version": 1, "state": state}
    )

    refused = refused_arguments((await _tools())[tool], {"name": tool, "args": args}, CONVERSATION)
    failed, _ = await call_bundled_tool(mcp, tool, {"session_id": CONVERSATION, **args})

    assert refused is not None and problem in refused
    assert failed
    assert await store.list_by_session(CONVERSATION) == []


@pytest.mark.asyncio
async def test_a_state_sent_as_text_is_read_before_it_is_sent(store):
    tools = await _tools()

    text, artifact = await acall_tool(
        tools["widget_create"],
        {"session_id": CONVERSATION, "initial_state": json.dumps(STATE), "title": "One"},
    )

    assert artifact["status"] == "success", text
    (widget,) = await store.list_by_session(CONVERSATION)
    assert (widget.state, widget.title) == (STATE, "One")


# --- what comes back --------------------------------------------------------


@pytest.mark.asyncio
async def test_changing_a_widget_answers_with_its_descriptor_not_its_document(store):
    """The model has just written the document. It does not need to read it again."""
    _, made = await call_bundled_tool(
        mcp, "widget_create", {"session_id": CONVERSATION, "initial_state": STATE, "title": "One"}
    )
    widget_id = json.loads(made)["widget_id"]
    _, updated = await call_bundled_tool(
        mcp, "widget_update", {"widget_id": widget_id, "state": NEXT, "version": 1}
    )
    _, closed = await call_bundled_tool(mcp, "widget_close", {"widget_id": widget_id})

    assert json.loads(made) == {
        "marker": f"<!--rich:widget:{widget_id}-->",
        "widget_id": widget_id,
        "session_id": CONVERSATION,
        "title": "One",
        "status": "active",
        "version": 1,
    }
    assert json.loads(updated)["version"] == 2
    assert json.loads(closed)["status"] == "closed"
    assert "<!doctype" not in made + updated + closed


@pytest.mark.asyncio
async def test_the_list_describes_the_newest_widgets_of_this_conversation(store):
    for number in range(60):
        await store.create(CONVERSATION, dict(STATE), title=f"W{number}")
    await store.create(ANOTHER, dict(STATE), title="Someone else's")

    failed, text = await call_bundled_tool(
        mcp, "session_list_widgets", {"session_id": CONVERSATION}
    )
    listed = json.loads(text)

    assert not failed
    assert listed["total"] == 60
    assert len(listed["widgets"]) == 50
    assert "Someone else's" not in text and "<!doctype" not in text
    assert {"widget_id", "title", "status", "version"} <= set(listed["widgets"][0])


@pytest.mark.asyncio
async def test_the_model_is_not_asked_for_the_conversation_it_is_in():
    bound, unbound = await _tools(), await _tools(conversation_id=None)

    for name in ("widget_create", "session_list_widgets"):
        assert "session_id" not in bound[name].args_schema["properties"]
        assert "session_id" not in bound[name].args_schema.get("required", [])
        assert "session_id" in unbound[name].args_schema["properties"]


@pytest.mark.asyncio
async def test_a_bound_tool_is_sent_the_conversation_it_belongs_to(store):
    text, _ = await acall_tool((await _tools())["widget_create"], {"initial_state": STATE})

    assert json.loads(text)["session_id"] == CONVERSATION


@pytest.mark.parametrize("tool", ["widget_get_state", "widget_close"])
@pytest.mark.asyncio
async def test_a_widget_id_has_the_shape_of_one(tool):
    refused = refused_arguments(
        (await _tools())[tool], {"name": tool, "args": {"widget_id": "the oscillator"}}, None
    )

    assert refused is not None and "widget_id" in refused


@pytest.mark.asyncio
async def test_only_the_reads_say_that_they_read():
    reads = {
        tool.name
        for tool in await mcp.list_tools()
        if tool.annotations and tool.annotations.readOnlyHint
    }

    assert reads == {"widget_get_state", "session_list_widgets"}
