"""A turn the server confirms stopped is not a failed send.

A Stop that lands elsewhere (another tab, another worker) ends the stream with a
``generation_status`` event carrying ``stopped``. The send path keyed its
outcome off ``complete`` and the pause offer, so a confirmed stop fell through
to "Failed to send message" while history held the saved partial.
"""

from __future__ import annotations

import pytest

from tests.test_demo_generation_controls import _import_demo


@pytest.mark.parametrize("status", ["stopped", "completed_partial"])
def test_a_committed_stop_is_recognised(monkeypatch, status):
    demo, _ = _import_demo(monkeypatch)

    assert demo.is_confirmed_stop_event({"type": "generation_status", "status": status})


@pytest.mark.parametrize(
    "event",
    [
        # Asked, not confirmed: the worker may still be running.
        {"type": "generation_status", "status": "stop_requested"},
        {"type": "generation_status", "status": "running"},
        # A pause offer is its own outcome.
        {"type": "continuation_available", "status": "stopped"},
        {"type": "generation_status"},
    ],
)
def test_anything_short_of_a_committed_stop_is_not(monkeypatch, event):
    demo, _ = _import_demo(monkeypatch)

    assert not demo.is_confirmed_stop_event(event)


def test_the_send_path_reloads_history_on_a_confirmed_stop(monkeypatch):
    """The saved partial, not the streamed text, is what the user is left with."""
    demo, _ = _import_demo(monkeypatch)
    source = demo.__loader__.get_source("demo")

    marker = "elif stopped:"
    assert marker in source, "the send path no longer branches on a confirmed stop"

    branch = source.split(marker, 1)[1].split('elif event_type != "error"', 1)[0]
    assert "load_messages_page(1)" in branch
    assert "st.rerun()" in branch
    assert "Failed to send message" not in branch
