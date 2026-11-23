"""Unit tests for the graph public-event stream projector.

``GraphPublicStreamProjector`` is constructed directly here (no
``MultiAgentWorkflow`` involved) to pin the canonical v3 curation extracted
from ``app/ai/graph.py``. The projector now emits canonical ``V3StreamEvent``s
(the service layer no longer re-translates dicts). The tool-loop dependency
(``tool_end_events_from_node_state``) is injected as a fake to prove the
projector never reaches back into workflow internals.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from app.services.event_streaming.events import SubagentRef, make_event
from app.services.event_streaming.graph_public_projection import (
    GraphPublicStreamProjector,
    StreamProjectionContext,
)


def _no_tool_end_events(**_kwargs: Any) -> Iterator[dict[str, Any]]:
    return iter(())


def _make_projector(
    *,
    tool_end_events_from_node_state=None,
    suppress_internal_stream_chunks: bool = False,
) -> GraphPublicStreamProjector:
    return GraphPublicStreamProjector(
        tool_end_events_from_node_state=(tool_end_events_from_node_state or _no_tool_end_events),
        suppress_internal_stream_chunks=suppress_internal_stream_chunks,
    )


def _published_text(projector, ctx, events) -> str:
    return "".join(
        public.data["text"]
        for event in events
        for public in projector.map_event(event, ctx)
        if public.type == "message_delta"
    )


def test_canonical_message_deltas_are_incremental_and_never_deduplicated():
    """Canonical ``message_delta`` always means incremental text: the installed
    langchain-core bridge forwards each chunk's own slice. Repeated words are
    real text, not resent snapshots."""
    projector = _make_projector()
    ctx = StreamProjectionContext()
    events = [
        make_event("message_delta", sequence=i, run_id="run-1", data={"text": text})
        for i, text in enumerate(["ha", "ha", "!"], start=1)
    ]

    assert _published_text(projector, ctx, events) == "haha!"


def test_repeated_text_without_run_identity_is_preserved():
    projector = _make_projector()
    ctx = StreamProjectionContext()
    events = [
        make_event("message_delta", sequence=i, data={"text": text})
        for i, text in enumerate(["Hello", "Hello, world", "Hello, world"], start=1)
    ]

    assert _published_text(projector, ctx, events) == "HelloHello, worldHello, world"


def _tuple_chunk(chunk, *, node: str = "chat_agent"):
    return make_event(
        "state_snapshot",
        sequence=0,
        data={"kind": "messages_tuple", "chunk": chunk, "metadata": {"langgraph_node": node}},
    )


def test_legacy_tuple_chunks_preserve_repeated_text():
    from langchain_core.messages import AIMessageChunk

    projector = _make_projector()
    ctx = StreamProjectionContext()
    events = [
        _tuple_chunk(AIMessageChunk(content=text, id="lc_run--a"))
        for text in ["    ", "    ", "x", "x"]
    ]

    assert _published_text(projector, ctx, events) == "        xx"


def test_legacy_whole_message_is_an_explicit_snapshot_of_its_streamed_chunks():
    """A node-returned ``AIMessage`` re-states a message by id; only text that
    extends what that message already streamed is new."""
    from langchain_core.messages import AIMessageChunk

    projector = _make_projector()
    ctx = StreamProjectionContext()
    streamed = [
        _tuple_chunk(AIMessageChunk(content=text, id="lc_run--a")) for text in ["ha", " ", "ha!"]
    ]
    replay = _tuple_chunk(AIMessage(content="ha ha!", id="lc_run--a"))
    extension = _tuple_chunk(AIMessage(content="ha ha! Done.", id="lc_run--a"))
    other = _tuple_chunk(AIMessage(content="Validated answer.", id="validated-1"))

    assert _published_text(projector, ctx, streamed) == "ha ha!"
    assert _published_text(projector, ctx, [replay]) == ""
    assert _published_text(projector, ctx, [extension]) == " Done."
    assert _published_text(projector, ctx, [other]) == "Validated answer."


def test_legacy_subagent_chunks_preserve_repeated_text():
    from langchain_core.messages import AIMessageChunk

    projector = _make_projector()
    ctx = StreamProjectionContext()
    metadata = {
        "langgraph_node": "model",
        "purpose": "planning_subagent",
        "subagent_dispatch_id": "d1",
        "subagent_task_id": "t1",
        "subagent_agent": "search_agent",
    }
    events = [
        make_event(
            "state_snapshot",
            sequence=0,
            data={
                "kind": "messages_tuple",
                "chunk": AIMessageChunk(content=text, id="lc_run--w"),
                "metadata": metadata,
            },
        )
        for text in ["no", "no", "!"]
    ]

    deltas = [
        public.data["text"]
        for event in events
        for public in projector.map_event(event, ctx)
        if public.type == "subagent_message_delta"
    ]
    assert "".join(deltas) == "nono!"


def test_reasoning_from_separate_model_runs_has_paragraph_boundary():
    projector = _make_projector()
    ctx = StreamProjectionContext()

    first = list(
        projector.map_event(
            make_event(
                "reasoning_delta",
                sequence=1,
                run_id="research-1",
                data={"text": "**Checking models**\nThe first result is old."},
            ),
            ctx,
        )
    )
    second = list(
        projector.map_event(
            make_event(
                "reasoning_delta",
                sequence=2,
                run_id="research-2",
                data={"text": "**Searching for visuals**\nThe image is missing."},
            ),
            ctx,
        )
    )

    assert first[0].data["text"] == "**Checking models**\nThe first result is old."
    assert second[0].data["text"].startswith("\n\n**Searching for visuals**")
    assert "old.\n\n**Searching" in ctx.accumulated_thinking


def test_reasoning_after_a_web_tool_has_paragraph_boundary_without_run_id():
    projector = _make_projector()
    ctx = StreamProjectionContext()
    list(
        projector.map_event(
            make_event("reasoning_delta", sequence=1, data={"text": "The sources are old."}),
            ctx,
        )
    )
    list(
        projector.map_event(
            make_event(
                "tool_execution_end",
                sequence=2,
                tool_name="web_search",
                tool_call_id="search-1",
                data={"output": "{}"},
            ),
            ctx,
        )
    )
    resumed = list(
        projector.map_event(
            make_event(
                "reasoning_delta",
                sequence=3,
                data={"text": "**Searching for visuals**\nTry an image query."},
            ),
            ctx,
        )
    )

    assert resumed[0].data["text"].startswith("\n\n**Searching for visuals**")


def test_tool_call_available_dedupes_by_tool_call_id():
    projector = _make_projector()
    ctx = StreamProjectionContext()
    event = make_event(
        "tool_call_available",
        sequence=1,
        tool_call_id="call-1",
        tool_name="search_documents",
        data={"args": {"query": "x"}},
    )

    first = list(projector.map_event(event, ctx))
    second = list(projector.map_event(event, ctx))

    assert len(first) == 1
    emitted = first[0]
    assert emitted.type == "tool_call_available"
    assert emitted.tool_name == "search_documents"
    assert emitted.tool_call_id == "call-1"
    assert emitted.data == {"args": {"query": "x"}}
    assert second == []


def test_updates_tuple_tool_message_delegates_to_injected_callable():
    """A ``ToolMessage``-terminated node update must route through the
    injected ``tool_end_events_from_node_state`` callable rather than any
    workflow attribute — this is the tool-end → workflow injection seam. The
    injected callable still yields legacy ``tool_end`` dicts; the projector
    converts them to canonical ``tool_execution_end`` events."""
    seen_kwargs: dict[str, Any] = {}

    def fake_tool_end(*, node_state, last_state_values, emitted_tool_result_ids):
        seen_kwargs["node_state"] = node_state
        seen_kwargs["last_state_values"] = last_state_values
        seen_kwargs["emitted_tool_result_ids"] = emitted_tool_result_ids
        yield {
            "type": "tool_end",
            "name": "search_documents",
            "tool_call_id": "call-1",
            "result": "result text",
        }

    projector = _make_projector(tool_end_events_from_node_state=fake_tool_end)
    ctx = StreamProjectionContext()
    node_state = {
        "messages": [
            ToolMessage(content="result text", tool_call_id="call-1", name="search_documents"),
        ],
    }
    event = make_event(
        "state_snapshot",
        sequence=1,
        node="search_agent",
        data={"kind": "updates_tuple", "node_state": node_state},
    )

    events = list(projector.map_event(event, ctx))

    assert len(events) == 1
    emitted = events[0]
    assert emitted.type == "tool_execution_end"
    assert emitted.tool_name == "search_documents"
    assert emitted.tool_call_id == "call-1"
    assert emitted.data == {"output": "result text"}
    assert seen_kwargs["node_state"] is node_state
    assert seen_kwargs["last_state_values"] == node_state
    assert seen_kwargs["emitted_tool_result_ids"] is ctx.emitted_tool_result_ids


def test_values_snapshot_active_agent_change_emits_a_handoff_selection():
    """A transition after the initial route surfaces as ``cause=handoff``.

    ``emitted_initial_selection`` is what separates the turn's routing decision
    from every later accepted transition; without it a handoff would be
    reported as a fresh routing decision.
    """
    projector = _make_projector()
    ctx = StreamProjectionContext(
        last_emitted_agent="planning_agent", emitted_initial_selection=True
    )
    event = make_event(
        "state_snapshot",
        sequence=5,
        data={
            "kind": "values",
            "values": {"active_agent_id": "search_agent"},
            "new_messages": [],
            "active_agent_id": "search_agent",
        },
    )

    events = list(projector.map_event(event, ctx))

    assert len(events) == 1
    emitted = events[0]
    assert emitted.type == "agent_selected"
    assert emitted.agent == "search_agent"
    assert emitted.data == {
        "agent": "search_agent",
        "cause": "handoff",
        "reason": "handoff",
    }
    assert ctx.last_emitted_agent == "search_agent"

    # No re-emission once the agent has already been announced.
    repeat = list(projector.map_event(event, ctx))
    assert repeat == []


def test_first_selection_of_a_turn_is_reported_as_the_routing_decision():
    projector = _make_projector()
    ctx = StreamProjectionContext()
    event = make_event(
        "state_snapshot",
        sequence=1,
        data={
            "kind": "values",
            "values": {"active_agent_id": "planning_agent"},
            "new_messages": [],
            "active_agent_id": "planning_agent",
        },
    )

    [emitted] = list(projector.map_event(event, ctx))

    assert emitted.data["cause"] == "route"
    assert ctx.emitted_initial_selection is True


def test_internal_token_agents_suppress_public_tokens_on_selection():
    projector = _make_projector()
    ctx = StreamProjectionContext()
    event = make_event(
        "state_snapshot",
        sequence=1,
        data={
            "kind": "values",
            "values": {"active_agent_id": "image_generator_agent"},
            "new_messages": [],
            "active_agent_id": "image_generator_agent",
        },
    )

    list(projector.map_event(event, ctx))

    assert ctx.suppress_tokens is True


def test_updates_tuple_planning_agent_tool_calls_emit_node_complete():
    projector = _make_projector()
    ctx = StreamProjectionContext()
    node_state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"id": "call-1", "name": "write_todos", "args": {"todos": []}}],
            )
        ]
    }
    event = make_event(
        "state_snapshot",
        sequence=1,
        node="planning_agent",
        data={"kind": "updates_tuple", "node_state": node_state},
    )

    events = list(projector.map_event(event, ctx))

    assert len(events) == 2
    node_complete, tool_start = events

    # node_complete is carried as a state_snapshot with a legacy_type discriminator.
    assert node_complete.type == "state_snapshot"
    assert node_complete.node == "planning_agent"
    assert node_complete.data == {
        "node": "planning_agent",
        "tool_calls": [{"name": "write_todos", "id": "call-1", "args": {"todos": []}}],
        "legacy_type": "node_complete",
    }

    assert tool_start.type == "tool_call_available"
    assert tool_start.tool_name == "write_todos"
    assert tool_start.tool_call_id == "call-1"
    assert tool_start.data == {"args": {"todos": []}}


def test_planning_node_complete_also_derived_from_values_snapshot():
    """The v3 path has no per-node ``updates`` channel, so ``node_complete``
    for planning is best-effort derived from newly added messages in a
    ``values`` snapshot instead."""
    projector = _make_projector()
    ctx = StreamProjectionContext(last_emitted_agent="planning_agent")
    planning_ai_message = AIMessage(
        content="",
        tool_calls=[{"id": "call-2", "name": "write_todos", "args": {"todos": ["a"]}}],
    )
    event = make_event(
        "state_snapshot",
        sequence=2,
        data={
            "kind": "values",
            "values": {"active_agent_id": "planning_agent"},
            "new_messages": [planning_ai_message],
            "active_agent_id": "planning_agent",
        },
    )

    events = list(projector.map_event(event, ctx))

    node_complete = next(
        e
        for e in events
        if e.type == "state_snapshot" and e.data.get("legacy_type") == "node_complete"
    )
    assert node_complete.node == "planning_agent"
    assert node_complete.data == {
        "node": "planning_agent",
        "tool_calls": [{"name": "write_todos", "id": "call-2", "args": {"todos": ["a"]}}],
        "legacy_type": "node_complete",
    }
    tool_start_events = [e for e in events if e.type == "tool_call_available"]
    assert len(tool_start_events) == 1
    tool_start = tool_start_events[0]
    assert tool_start.tool_name == "write_todos"
    assert tool_start.tool_call_id == "call-2"
    assert tool_start.data == {"args": {"todos": ["a"]}}


def test_subagent_events_pass_through_unchanged():
    projector = _make_projector()
    ctx = StreamProjectionContext()
    subagent = SubagentRef(
        id="worker-a",
        name="search_agent",
        path=["planning_agent", "worker-a"],
        status="running",
    )
    event = make_event(
        "subagent_start",
        sequence=1,
        subagent=subagent,
        tool_call_id=None,
        tool_name=None,
        data={"task": "look this up"},
    )

    events = list(projector.map_event(event, ctx))

    assert len(events) == 1
    emitted = events[0]
    assert emitted.type == "subagent_start"
    assert emitted.data == {"task": "look this up"}
    assert emitted.subagent == subagent
    assert emitted.subagent.model_dump(mode="json") == {
        "id": "worker-a",
        "name": "search_agent",
        "path": ["planning_agent", "worker-a"],
        "status": "running",
    }


def test_suppress_internal_stream_chunks_drops_internal_message_chunk():
    """Internal (tagged) message chunks are dropped only when the injected
    ``suppress_internal_stream_chunks`` flag is on. Routed through the public
    ``map_event`` dispatcher (v1/v2 tuple fallback path: ``messages_tuple``)."""
    from types import SimpleNamespace

    chunk = SimpleNamespace(content="internal text", content_blocks=None)
    metadata = {"tags": ["internal"]}
    event = make_event(
        "state_snapshot",
        sequence=1,
        data={"kind": "messages_tuple", "chunk": chunk, "metadata": metadata},
    )

    suppressed_events = list(
        _make_projector(suppress_internal_stream_chunks=True).map_event(
            event, StreamProjectionContext()
        )
    )
    passthrough_events = list(
        _make_projector(suppress_internal_stream_chunks=False).map_event(
            event, StreamProjectionContext()
        )
    )

    assert suppressed_events == []
    assert [(e.type, e.data) for e in passthrough_events] == [
        ("message_delta", {"text": "internal text"})
    ]


# ----------------------------------------------------------------------
# provider retry notices
# ----------------------------------------------------------------------


def _custom(data):
    from app.services.event_streaming.langchain_v3 import V3ProtocolTranslator

    raw = {"type": "event", "method": "custom", "params": {"namespace": [], "data": data}}
    return list(V3ProtocolTranslator().translate(raw))


def test_a_scheduled_retry_reaches_the_public_stream_with_allowlisted_fields():
    events = _custom(
        {
            "type": "provider_retry",
            "attempt": 2,
            "max_attempts": 3,
            "delay_seconds": 1.5,
            "provider": "gemini",
            "error": "503 from https://provider.example/v1?key=secret",
        }
    )
    projector = _make_projector()
    public = [
        out for event in events for out in projector.map_event(event, StreamProjectionContext())
    ]

    assert [(event.type, event.data) for event in public] == [
        ("provider_retry", {"attempt": 2, "max_attempts": 3, "delay_seconds": 1.5})
    ]


def test_a_malformed_retry_notice_is_dropped():
    assert _custom({"type": "provider_retry", "attempt": "two", "max_attempts": 3}) == []


def test_the_tuple_fallback_translates_retry_notices_too():
    from app.services.event_streaming.langchain_v3 import _FALLBACK_TRANSLATOR

    events = list(
        _FALLBACK_TRANSLATOR._translate_custom(
            {"type": "provider_retry", "attempt": 2, "max_attempts": 3, "delay_seconds": 0.5}, []
        )
    )
    assert [(event.type, event.data["attempt"]) for event in events] == [("provider_retry", 2)]
