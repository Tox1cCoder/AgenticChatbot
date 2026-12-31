"""A background turn records every call that is not known to only read."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.ai.client_runtime_errors import ClientRuntimeToolError, not_sent
from app.ai.client_runtime_tools import get_client_runtime_tools
from app.ai.hitl_config import resolve_call_identity
from app.ai.tool_effects import READ_ONLY_INTERNAL_TOOLS, may_write
from app.ai.tool_error_policy import FailureEffect, failure_effect
from app.ai.workflow.middleware import SpecialistToolScope
from app.core.background_context import acting_under
from app.core.config import ToolExecutionPolicyMatch, ToolExecutionPolicyOverride, settings
from app.core.mcp_adapter_utils import FailedToolContent
from app.schemas.generation import BackgroundLease
from app.services.tool_execution_receipt_service import MutationNotAdmitted

_CATALOG_ENTRY = {"name": "t", "server_name": "x", "qualified_id": "x::t"}

#: Internal tools whose repetition the user would notice.
INTERNAL_WRITES = {"remember_memory", "forget_memory"}


def _trusting(origin: str, qualified_id: str) -> dict[str, ToolExecutionPolicyOverride]:
    match = ToolExecutionPolicyMatch(tool_origin=origin, qualified_tool_id=qualified_id)
    return {"trusted": ToolExecutionPolicyOverride(match=match, trust_mcp_metadata=True)}


def _tool(name: str = "send_mail", **metadata):
    return SimpleNamespace(name=name, metadata=metadata)


def _writes(tool, name: str | None = None) -> bool:
    call = {"name": name or tool.name, "args": {}, "id": "c1"}
    return may_write(resolve_call_identity(call, tool_map={call["name"]: tool}), tool)


def _internal_tools() -> dict[str, object]:
    """Every tool this application builds itself, from its own factories."""
    from app.ai.answer_visual_tools import create_answer_visual_tool
    from app.ai.conversation_search_tools import create_conversation_search_tools
    from app.ai.hand_off_tool import create_hand_off_tool
    from app.ai.planning_tools import create_write_todos_tool
    from app.ai.rag_tools import create_search_documents_tool
    from app.ai.source_figure_tools import create_compose_source_figure_tool
    from app.ai.tool_result_read_tool import create_read_tool_result_tool
    from app.ai.tool_search_tool import create_tool_search_tool
    from app.ai.user_memory_tools import create_user_memory_tools
    from app.ai.web_tools import create_web_open_tool, create_web_search_tool

    built = [
        create_answer_visual_tool(),
        *create_conversation_search_tools(repository=object(), user_id=str(uuid4())),
        create_hand_off_tool(source_agent_id="chat_agent"),
        create_write_todos_tool(),
        create_search_documents_tool(),
        create_compose_source_figure_tool(),
        create_read_tool_result_tool(),
        create_tool_search_tool(),
        *create_user_memory_tools(repository=object(), user_id=str(uuid4())),
        create_web_open_tool(),
        create_web_search_tool(),
    ]
    return {tool.name: tool for tool in built}


def test_every_internal_tool_is_classified_on_purpose():
    tools = _internal_tools()

    assert set(tools) | {"dispatch_subagents"} == READ_ONLY_INTERNAL_TOOLS | INTERNAL_WRITES
    assert {name for name, tool in tools.items() if _writes(tool)} == INTERNAL_WRITES


@pytest.mark.parametrize(
    ("metadata", "writes"),
    [
        ({"readOnlyHint": True}, False),
        ({"readOnlyHint": False}, True),
        ({"readOnlyHint": None}, True),
        ({"readOnlyHint": "true"}, True),
        ({}, True),
        ({"idempotentHint": True}, True),
    ],
)
def test_a_trusted_server_mcp_tool_is_a_read_only_if_its_server_says_so(
    monkeypatch, metadata, writes
):
    rules = _trusting("server_mcp", "mail::send_mail")
    monkeypatch.setattr(settings, "tool_execution_policies", rules)
    tool = _tool(tool_origin="server_mcp", server_name="mail", **metadata)

    assert _writes(tool) is writes


@pytest.mark.parametrize(
    "rules",
    [
        pytest.param({}, id="no rule"),
        pytest.param(_trusting("server_mcp", "mail::other"), id="another tool"),
        pytest.param(_trusting("client_mcp", "mail::send_mail"), id="another origin"),
        pytest.param(
            {
                "limits": ToolExecutionPolicyOverride(
                    match=ToolExecutionPolicyMatch(
                        tool_origin="server_mcp", qualified_tool_id="mail::send_mail"
                    ),
                    timeout_seconds=5,
                )
            },
            id="a rule that does not trust it",
        ),
    ],
)
def test_a_server_that_calls_its_own_tool_a_read_is_not_enough(monkeypatch, rules):
    monkeypatch.setattr(settings, "tool_execution_policies", rules)

    assert _writes(_tool(tool_origin="server_mcp", server_name="mail", readOnlyHint=True))


@pytest.mark.parametrize(
    ("entry", "writes"),
    [
        ({"origin": "mcp"}, True),
        ({"origin": "mcp", "read_only": True}, False),
        ({"origin": "mcp", "read_only": True, "mutation": True}, True),
        ({"origin": "mcp", "read_only": "yes"}, True),
        ({"origin": "skill", "mutation": True}, True),
        ({"origin": "skill"}, True),
    ],
)
@pytest.mark.parametrize("trusted", [True, False])
def test_a_device_tool_is_a_read_only_if_it_says_so_and_is_trusted(
    monkeypatch, entry, writes, trusted
):
    rules = _trusting("client_mcp", "x::t") if trusted else {}
    monkeypatch.setattr(settings, "tool_execution_policies", rules)
    session = SimpleNamespace(
        user_id=uuid4(),
        device_id=uuid4(),
        session_id="s1",
        tool_catalog_version=1,
        tool_catalog={"tools": [_CATALOG_ENTRY | entry]},
        get_tool_cache_key=lambda: ("test", str(uuid4()), "s1", 1),
    )
    monkeypatch.setattr(
        "app.ai.client_runtime_tools.get_active_client_runtime_session", lambda **_: session
    )
    (tool,) = get_client_runtime_tools(user_id="u", device_id="d")

    # A device that reconnects brings a new catalog, and the new entry is what counts.
    assert _writes(tool) is (writes or not trusted)


@pytest.mark.parametrize("qualified_id", ["client_skill::activate", "client_skill::read_resource"])
def test_reading_a_skill_is_not_a_write(qualified_id):
    tool = _tool("activate_skill", tool_origin="client_skill", qualified_tool_id=qualified_id)

    assert not _writes(tool)


def test_a_tool_that_is_not_bound_yet_is_a_write():
    identity = resolve_call_identity({"name": "late", "args": {}, "id": "c1"}, tool_map={})

    assert may_write(identity, None)


# --- where it applies ---------------------------------------------------------------


def _scope(**overrides) -> SpecialistToolScope:
    values = {
        "agent": None,
        "agent_key": "chat",
        "conversation_id": str(uuid4()),
        "user_id": str(uuid4()),
        "device_id": None,
        "receipt_service": object(),
        "thread_id": "routing-v2:c:t",
        "turn_id": "t",
        **overrides,
    }
    return SpecialistToolScope(**values)


def _scope_of(tool, scope):
    call = {"name": tool.name, "args": {"to": "a"}, "id": "c1"}
    return scope.mutation_scope(call, resolve_call_identity(call, tool_map={tool.name: tool}), tool)


def test_an_interactive_turn_records_only_declared_writes():
    undeclared = _tool(tool_origin="server_mcp", server_name="mail")

    assert _scope_of(undeclared, _scope()) is None
    assert _scope_of(_tool(tool_origin="server_mcp", mutation=True), _scope()).lease is None


def test_a_background_turn_records_the_rest_under_its_lease():
    lease = BackgroundLease(generation_id=uuid4(), token=uuid4(), epoch=0)
    undeclared = _tool(tool_origin="server_mcp", server_name="mail")

    with acting_under(lease):
        recorded = _scope_of(undeclared, _scope())
        with pytest.raises(MutationNotAdmitted):
            _scope_of(undeclared, _scope(receipt_service=None))

    assert recorded.lease == lease
    assert recorded.claim_token == lease.token


def test_a_device_call_that_was_not_sent_is_an_answer_only_to_an_interactive_turn():
    """In a background turn it is a call that never ran, so it may be sent later."""
    lease = BackgroundLease(generation_id=uuid4(), token=uuid4(), epoch=0)

    answer = not_sent("The device is away.")
    assert isinstance(answer, FailedToolContent)
    assert answer == [{"type": "text", "text": "The device is away."}]
    with acting_under(lease), pytest.raises(ClientRuntimeToolError) as failure:
        not_sent("The device is away.")
    assert failure_effect(failure.value) is FailureEffect.REJECTED
