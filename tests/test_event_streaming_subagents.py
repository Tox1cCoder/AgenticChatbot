from __future__ import annotations

import asyncio

import pytest

from app.services.event_streaming.events import make_event
from app.services.event_streaming.subagents import (
    SubagentEventSink,
    rebind_subagent_event_sink,
    register_subagent_event_sink,
    resolve_subagent_event_sink,
    stream_with_subagent_events,
)


def test_sink_token_keeps_graph_state_checkpoint_serializable():
    """HITL interrupts persist graph state via msgpack — the sink itself must
    never enter state, only the registry token (regression: 'Type is not
    msgpack serializable: SubagentEventSink' broke every interrupt)."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    sink = SubagentEventSink()
    token = register_subagent_event_sink(sink)

    state_fragment = {"context": {"subagent_event_sink_token": token}}
    JsonPlusSerializer().dumps_typed(("state", state_fragment))

    assert resolve_subagent_event_sink(token) is sink


def test_resolve_sink_returns_none_for_dead_or_unknown_tokens():
    assert resolve_subagent_event_sink(None) is None
    assert resolve_subagent_event_sink("unknown") is None

    token = register_subagent_event_sink(SubagentEventSink())
    # The only strong reference was the local above — entry dies with it.
    assert resolve_subagent_event_sink(token) is None


def test_rebind_makes_dead_resume_token_resolve_to_live_sink():
    """On resume the persisted token's original weakref has died (its stream is
    gone), so it resolves to None. Rebinding the run's live sink under that SAME
    persisted token lets the checkpointed graph state resolve to a live sink
    without mutating the checkpoint (FR-IMG-008 resume parity)."""
    persisted_token = register_subagent_event_sink(SubagentEventSink())
    assert resolve_subagent_event_sink(persisted_token) is None  # weakref died

    live_sink = SubagentEventSink()
    rebind_subagent_event_sink(persisted_token, live_sink)
    assert resolve_subagent_event_sink(persisted_token) is live_sink


@pytest.mark.asyncio
async def test_stream_with_subagent_events_yields_sink_event_while_primary_blocked():
    sink = SubagentEventSink()
    gate = asyncio.Event()

    async def primary():
        yield make_event("message_delta", sequence=1, data={"text": "a"})
        await gate.wait()  # primary is blocked here while the subagent runs
        yield make_event("message_delta", sequence=2, data={"text": "b"})

    merged = stream_with_subagent_events(primary(), sink)
    first = await merged.__anext__()
    await sink.emit("subagent_start", task_id="w1", agent_name="search_agent", status="running")
    second = await merged.__anext__()  # must be the subagent event, not "b"
    gate.set()
    rest = [event async for event in merged]

    assert first.type == "message_delta"
    assert second.type == "subagent_start"
    assert [event.type for event in rest] == ["message_delta"]


@pytest.mark.asyncio
async def test_stream_with_subagent_events_propagates_primary_exception():
    """Graph exceptions (GraphRecursionError → auto-continue, anything else →
    terminal ``error`` event) must escape the merge, not die inside the pump."""
    sink = SubagentEventSink()

    class PrimaryBoom(RuntimeError):
        pass

    async def primary():
        yield make_event("message_delta", sequence=1, data={"text": "a"})
        raise PrimaryBoom("graph blew up")

    received = []
    with pytest.raises(PrimaryBoom):
        async for event in stream_with_subagent_events(primary(), sink):
            received.append(event.type)

    assert received == ["message_delta"]


@pytest.mark.asyncio
async def test_sink_remains_usable_for_next_auto_continue_round():
    """execute_request_stream reuses one sink across auto-continue rounds; a
    completed merge must not leave a stray close-sentinel behind that would
    kill the next round's live stream."""
    sink = SubagentEventSink()

    async def round_one():
        yield make_event("message_delta", sequence=1, data={"text": "round-1"})

    async def round_two():
        await sink.emit("subagent_start", task_id="w1", agent_name="search_agent", status="running")
        yield make_event("message_delta", sequence=2, data={"text": "round-2"})

    first = [e.type async for e in stream_with_subagent_events(round_one(), sink)]
    second = [e.type async for e in stream_with_subagent_events(round_two(), sink)]

    assert first == ["message_delta"]
    assert "subagent_start" in second
    assert "message_delta" in second
