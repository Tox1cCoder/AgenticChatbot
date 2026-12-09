from app.services.event_streaming.events import make_event
from app.services.event_streaming.graph_public_projection import (
    GraphPublicStreamProjector,
    StreamProjectionContext,
    flush_answer_text,
)


def _projector() -> GraphPublicStreamProjector:
    return GraphPublicStreamProjector(
        tool_end_events_from_node_state=lambda **kwargs: iter(()),
        suppress_internal_stream_chunks=True,
    )


def test_web_tool_switches_answer_stream_to_terminal_buffering() -> None:
    projector = _projector()
    context = StreamProjectionContext(user_text="What is the current release?")

    tool_events = list(
        projector.map_event(
            make_event(
                "tool_call_available",
                sequence=1,
                tool_call_id="call-1",
                tool_name="web_search",
                data={"args": {"query": "current release"}},
            ),
            context,
        )
    )
    answer_events = list(
        projector.map_event(
            make_event("message_delta", sequence=2, data={"text": "uncited draft"}),
            context,
        )
    )

    assert [event.type for event in tool_events] == ["answer_preview", "tool_call_available"]
    assert context.requires_web is True
    assert answer_events == []
    assert list(flush_answer_text(context)) == []


def test_non_web_answer_keeps_normal_streaming() -> None:
    events = list(
        _projector().map_event(
            make_event("message_delta", sequence=1, data={"text": "ordinary answer"}),
            StreamProjectionContext(),
        )
    )

    assert events[0].data["text"] == "ordinary answer"


def test_tool_capable_attempt_keeps_text_private_even_before_the_first_tool() -> None:
    projector = _projector()
    context = StreamProjectionContext(user_text="Search the web for the latest release.")
    events = [
        make_event(
            "message_delta", sequence=1, run_id="tool-round",
            data={"text": "Premature claim.", "answer_visibility": "private"},
        ),
        make_event(
            "tool_call_available", sequence=2, run_id="tool-round",
            tool_name="web_search", tool_call_id="search", data={"args": {}},
        ),
    ]

    published = [item for event in events for item in projector.map_event(event, context)]

    assert [item.type for item in published] == ["answer_preview", "tool_call_available"]
    assert "Premature claim" not in published[0].data["text"]


def test_first_web_lookup_announces_the_plan_once_in_the_users_language():
    context = StreamProjectionContext(user_text="Tìm kiếm giá vàng")
    first = make_event(
        "tool_call_available", sequence=1, tool_name="web_search", tool_call_id="w1",
        data={"args": {"query": "gold price"}},
    )
    second = first.model_copy(update={"sequence": 2, "tool_call_id": "w2"})
    projector = _projector()

    public = [item for event in (first, second) for item in projector.map_event(event, context)]

    assert [event.type for event in public] == [
        "answer_preview", "tool_call_available", "tool_call_available",
    ]
    assert public[0].data == {
        "operation": "replace",
        "phase": "progress",
        "text": "Tôi sẽ tìm giá vàng và đối chiếu thông tin từ các nguồn.",
    }
