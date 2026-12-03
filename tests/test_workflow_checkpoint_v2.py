"""Per-turn checkpoint identity, and cleanup that deletes only what it owns.

Every new turn gets its own thread, so append reducers stay turn-local and a
new turn can never load an earlier turn's state. Cleanup enumerates exact
thread IDs from durable metadata and validates their shape — deleting by an
unbounded prefix would take out threads belonging to other turns, including
ones still paused on a human decision.
"""

from __future__ import annotations

import pytest

from app.ai.workflow.state import (
    CHECKPOINT_THREAD_PREFIX,
    build_checkpoint_thread_id,
    parse_checkpoint_thread_id,
)
from app.services.checkpoint_retention_service import (
    is_v2_checkpoint_thread_id,
    owned_v2_thread_ids,
)

# ----------------------------------------------------------------------
# per-turn identity
# ----------------------------------------------------------------------


def test_each_turn_in_a_conversation_gets_its_own_thread():
    first = build_checkpoint_thread_id("conversation-1", "message-1")
    second = build_checkpoint_thread_id("conversation-1", "message-2")

    assert first == f"{CHECKPOINT_THREAD_PREFIX}:conversation-1:message-1"
    assert first != second


def test_a_v2_thread_id_round_trips_to_its_parts():
    thread_id = build_checkpoint_thread_id("conversation-1", "message-1")
    assert parse_checkpoint_thread_id(thread_id) == ("conversation-1", "message-1")


@pytest.mark.parametrize(
    "thread_id",
    [
        "conversation-1",
        "routing-v2:conversation-1",
        "routing-v2::message-1",
        "routing-v2:conversation-1:",
        "routing-v1:conversation-1:message-1",
        "routing-v2:conversation-1:message-1:extra",
        "",
    ],
)
def test_a_malformed_or_v1_thread_id_is_rejected(thread_id):
    with pytest.raises(ValueError):
        parse_checkpoint_thread_id(thread_id)
    assert is_v2_checkpoint_thread_id(thread_id) is False


def test_a_conversation_or_turn_id_containing_a_separator_is_rejected():
    """Otherwise two different turns could build the same thread id."""
    with pytest.raises(ValueError):
        build_checkpoint_thread_id("conversation:1", "message-1")
    with pytest.raises(ValueError):
        build_checkpoint_thread_id("conversation-1", "message:1")


# ----------------------------------------------------------------------
# owned-thread enumeration
# ----------------------------------------------------------------------


def test_owned_threads_are_enumerated_from_persisted_turn_ids():
    ids = owned_v2_thread_ids("conversation-1", ["message-1", "message-2"])
    assert ids == [
        "routing-v2:conversation-1:message-1",
        "routing-v2:conversation-1:message-2",
    ]


def test_owned_threads_skip_unusable_turn_ids_instead_of_guessing():
    ids = owned_v2_thread_ids("conversation-1", ["message-1", "", None, "bad:id"])
    assert ids == ["routing-v2:conversation-1:message-1"]


def test_owned_threads_are_empty_without_a_conversation():
    assert owned_v2_thread_ids("", ["message-1"]) == []
    assert owned_v2_thread_ids(None, ["message-1"]) == []


def test_owned_threads_deduplicate_repeated_turn_ids():
    ids = owned_v2_thread_ids("conversation-1", ["message-1", "message-1"])
    assert ids == ["routing-v2:conversation-1:message-1"]


def test_enumeration_never_produces_a_prefix_wildcard():
    """A prefix delete would reach turns this conversation does not own."""
    ids = owned_v2_thread_ids("conversation-1", ["message-1"])
    for thread_id in ids:
        assert "*" not in thread_id
        assert "%" not in thread_id
        assert is_v2_checkpoint_thread_id(thread_id)


# ----------------------------------------------------------------------
# a policy-selected entry stays in the current checkpoint structure
# ----------------------------------------------------------------------


def _policy_entry_values() -> dict:
    """Exactly what the route node writes when server policy chose Chat."""
    from app.ai.workflow.contracts import AgentTransition, RoutingDecision

    return {
        "routing_decision": RoutingDecision(
            agent_id="chat_agent", confidence=0.0, reason="automatic_chat"
        ),
        "routing_inventory_version": "v" * 64,
        "active_agent_id": "chat_agent",
        "agent_history": [
            AgentTransition(from_agent_id=None, to_agent_id="chat_agent", source="router")
        ],
    }


@pytest.mark.parametrize("key", ["routing_decision", "agent_history"])
def test_a_policy_entry_round_trips_through_the_production_serializer(key):
    """No new types: the allowlisted serializer restores the same classes."""
    from app.ai.checkpoint import _build_checkpoint_serializer

    serde = _build_checkpoint_serializer()
    value = _policy_entry_values()[key]

    assert serde.loads_typed(serde.dumps_typed(value)) == value


def test_a_router_written_checkpoint_still_decodes_beside_a_policy_one():
    """In-flight turns from before the policy keep their router decisions."""
    from app.ai.checkpoint import _build_checkpoint_serializer
    from app.ai.workflow.contracts import RoutingDecision

    serde = _build_checkpoint_serializer()
    older = RoutingDecision(
        agent_id="search_agent",
        confidence=0.83,
        reason="needs current sources",
        requires_web=True,
        research_mode="agentic",
    )

    assert serde.loads_typed(serde.dumps_typed(older)) == older


def test_the_policy_decision_is_set_once_like_a_router_decision():
    """A replayed entry is accepted; a second, different entry is a state error."""
    from app.ai.workflow.contracts import InvalidWorkflowStateUpdate, RoutingDecision
    from app.ai.workflow.state import set_routing_decision_once

    entry = _policy_entry_values()["routing_decision"]

    assert set_routing_decision_once(entry, entry) == entry
    with pytest.raises(InvalidWorkflowStateUpdate):
        set_routing_decision_once(
            entry, RoutingDecision(agent_id="search_agent", confidence=0.9, reason="router")
        )


def test_the_policy_entry_adds_no_state_channel():
    """Every key it writes is one a router decision already writes."""
    from app.ai.workflow.state import WorkflowState

    assert set(_policy_entry_values()) <= set(WorkflowState.__annotations__)
