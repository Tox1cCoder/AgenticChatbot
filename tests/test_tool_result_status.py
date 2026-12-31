"""What a finished tool call says about itself, and how much of it is passed on."""

from __future__ import annotations

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import ToolMessage

from app.ai import tool_execution
from app.ai.tool_execution import execute_tool_calls
from app.ai.workflow.middleware import SpecialistToolScope, ToolExecutionMiddleware
from app.core.mcp_adapter_utils import FailedToolContent
from app.services.event_streaming import tool_state
from app.services.event_streaming.langchain_v3 import V3ProtocolTranslator

INTERNAL = {"tool_origin": "internal", "qualified_tool_id": "internal::lookup"}
CONVERSATION_ID, USER_ID = str(uuid4()), str(uuid4())
JSON_EXAMPLE = '{"error": "this is how the API reports a failure"}'


class _Tool:
    name = "lookup"

    def __init__(self, result, metadata=None):
        self.result = result
        self.metadata = metadata or {}

    async def ainvoke(self, args):
        return self.result


def _call(name="lookup"):
    return {"id": "call-1", "name": name, "args": {}}


async def _run(tool, **scope):
    return await execute_tool_calls(tool_calls=[_call()], tool_map={"lookup": tool}, **scope)


OUTCOMES = [
    pytest.param(
        _Tool({"result_status": "error", "message": "nothing could be read"}),
        "error",
        id="declared-failure",
    ),
    pytest.param(
        _Tool(FailedToolContent([{"type": "text", "text": "quota used up"}])),
        "error",
        id="mcp-failure",
    ),
    pytest.param(
        _Tool({"result_status": "partial", "results": [{"title": "kept"}]}),
        "partial",
        id="partial",
    ),
    pytest.param(
        _Tool({"result_status": "no_results", "results": []}), "no_results", id="nothing-found"
    ),
    pytest.param(_Tool(JSON_EXAMPLE), "success", id="json-example-in-text"),
    pytest.param(
        _Tool([{"type": "text", "text": '{"result_status": "error"}'}]),
        "success",
        id="outside-text-declares-nothing",
    ),
    pytest.param(
        _Tool('{"result_status": "error", "message": "no"}', INTERNAL),
        "error",
        id="own-tool-text",
    ),
    pytest.param(
        _Tool({"result_status": "wonderful", "results": []}), "success", id="unknown-value"
    ),
    pytest.param(
        _Tool({"result_status": {"code": "error"}}), "success", id="a-field-of-another-meaning"
    ),
]


@pytest.mark.parametrize(("tool", "expected_outcome"), OUTCOMES)
async def test_a_declared_outcome_reaches_the_artifact_and_the_message(tool, expected_outcome):
    outputs, artifacts, _ = await _run(tool)

    assert len(outputs) == len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact["tool_call_id"] == outputs[0]["tool_call_id"] == "call-1"
    assert artifact["result_status"] == expected_outcome
    assert artifact["render"]["result_status"] == expected_outcome

    scope = SpecialistToolScope(
        agent=None, agent_key="chat", conversation_id="c", user_id="u", device_id=None
    )
    scope.offer([tool])
    middleware = ToolExecutionMiddleware(scope=scope, tool_factory=lambda: None)
    message = await middleware.awrap_tool_call(
        SimpleNamespace(tool_call=_call(), state={}), None
    )
    assert message.status == ("error" if expected_outcome == "error" else "success")


async def test_a_declared_failure_keeps_the_details_the_model_needs():
    result = {"result_status": "error", "message": "none opened", "targets": [{"url": "a"}]}

    outputs, artifacts, _ = await _run(_Tool(result))

    assert json.loads(outputs[0]["content"]) == result
    assert artifacts[0]["error"] == "none opened"
    assert artifacts[0]["render"]["type"] == "error"
    assert artifacts[0]["reported_failure"] is True


async def test_a_failed_mcp_answer_names_what_failed():
    outputs, artifacts, _ = await _run(
        _Tool(FailedToolContent([{"type": "text", "text": "quota used up"}]))
    )
    assert outputs[0]["content"] == "quota used up"
    assert artifacts[0]["error"] == "quota used up"


async def test_a_call_that_raised_or_was_refused_is_an_error():
    class _Broken(_Tool):
        async def ainvoke(self, args):
            raise ValueError("bad input")

    _, raised, _ = await _run(_Broken(None))
    _, refused, _ = await execute_tool_calls(tool_calls=[_call("absent")], tool_map={})
    assert [raised[0]["result_status"], refused[0]["result_status"]] == ["error", "error"]


# --- size -------------------------------------------------------------------------------


class _FailingStore:
    threshold_chars = 100

    def offload_if_large(self, **_):
        raise OSError("disk is gone: /var/lib/secret-path")


@pytest.fixture
def small_limits(monkeypatch):
    monkeypatch.setattr(tool_execution.settings, "tool_result_offload_threshold_chars", 100)
    monkeypatch.setattr(tool_execution.settings, "tool_result_offload_preview_chars", 60)


LARGE_TEXT = "".join(f"[{index:04d}]" for index in range(200))
LARGE = [
    pytest.param(LARGE_TEXT, id="text"),
    pytest.param([{"type": "text", "text": LARGE_TEXT}], id="mcp-blocks"),
    pytest.param({"result_status": "success", "body": LARGE_TEXT}, id="structured"),
    pytest.param({"error": LARGE_TEXT}, id="error"),
]


@pytest.mark.parametrize("result", LARGE)
@pytest.mark.parametrize(
    ("store", "scope", "reason"),
    [
        (_FailingStore(), {}, "storage_failed"),
        (None, {}, "storage_unavailable"),
        (_FailingStore(), {"conversation_id": None}, "storage_unscoped"),
    ],
)
async def test_an_output_that_cannot_be_stored_is_still_cut(
    monkeypatch, small_limits, result, store, scope, reason
):
    monkeypatch.setattr(tool_execution, "_resolve_offload_service", lambda: store)

    outputs, artifacts, _ = await _run(
        _Tool(result), **{"conversation_id": CONVERSATION_ID, "user_id": USER_ID, **scope}
    )

    artifact = artifacts[0]
    assert artifact["output_truncated"] is True
    assert artifact["truncation_reason"] == reason
    assert "blob_id" not in artifact
    assert "blob_id" not in outputs[0]["content"]
    assert reason in outputs[0]["content"]
    assert outputs[0]["content"] == artifact["output"]
    everything = json.dumps([outputs, artifacts])
    assert "[0002]" in outputs[0]["content"]
    assert "[0199]" not in everything
    assert "secret-path" not in everything
    assert len(outputs[0]["content"]) < 500


async def test_switched_off_storage_is_named_as_the_reason(monkeypatch, small_limits):
    monkeypatch.setattr(tool_execution.settings, "tool_result_offload_enabled", False)
    _, artifacts, _ = await _run(
        _Tool(LARGE_TEXT), conversation_id=CONVERSATION_ID, user_id=USER_ID
    )
    assert artifacts[0]["truncation_reason"] == "storage_disabled"


async def test_a_stored_output_leaves_no_second_copy_in_the_render(monkeypatch, small_limits):
    class _Store:
        threshold_chars = 100

        def offload_if_large(self, *, output_text, **_):
            assert output_text == LARGE_TEXT
            return {"blob_id": "blob-1", "size_bytes": 1200, "output": "start [blob_id=blob-1]"}

    monkeypatch.setattr(tool_execution, "_resolve_offload_service", _Store)
    outputs, artifacts, _ = await _run(
        _Tool([{"type": "text", "text": LARGE_TEXT}]),
        conversation_id=CONVERSATION_ID,
        user_id=USER_ID,
    )
    assert artifacts[0]["blob_id"] == "blob-1"
    assert "truncation_reason" not in artifacts[0]
    assert outputs[0]["content"] == "start [blob_id=blob-1]"
    assert "[0199]" not in json.dumps([outputs, artifacts])


async def test_a_large_table_can_still_be_drawn(monkeypatch, small_limits):
    monkeypatch.setattr(tool_execution, "_resolve_offload_service", lambda: None)
    table = {"columns": ["n"], "rows": [[index] for index in range(100)]}

    outputs, artifacts, _ = await _run(_Tool(table))

    assert len(outputs[0]["content"]) < 500
    assert artifacts[0]["render"]["structured_content"] == table


async def test_a_widget_stays_mountable_when_its_state_is_large(monkeypatch, small_limits):
    monkeypatch.setattr(tool_execution, "_resolve_offload_service", lambda: None)

    class _Widget(_Tool):
        name = "widget_create"

    tool = _Widget(json.dumps({"widget_id": "w-1", "version": 1, "state": LARGE_TEXT}))
    _, artifacts, _ = await execute_tool_calls(
        tool_calls=[{**_call("widget_create"), "args": {"session_id": "s"}}],
        tool_map={"widget_create": tool},
    )
    assert json.loads(artifacts[0]["output"])["widget_id"] == "w-1"
    assert artifacts[0]["_rich_item_candidates"][0]["payload"]["widget_id"] == "w-1"


# --- the live trace ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"output": "Error: as quoted in the manual", "status": "success"}, "completed"),
        ({"output": "nothing opened", "status": "error"}, "error"),
        ({"output": "Error: from an older stream"}, "error"),
    ],
)
def test_the_trace_believes_the_message_before_its_text(data, expected):
    assert tool_state.resolve_tool_state(data) == expected


def test_the_stream_carries_the_status_of_the_paired_message():
    message = ToolMessage(content="nope", tool_call_id="call-1", name="lookup", status="error")
    events = list(
        V3ProtocolTranslator()._translate_values({"messages": [message]}, [], None)
    )
    end = next(event for event in events if event.type == "tool_execution_end")
    assert end.data["status"] == "error"
