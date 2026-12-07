"""A stream that ends with no outcome must redraw from history.

The lost-connection branch discards the provisional bubble and reloads
history, but history was already drawn earlier in the same script run. Without
a rerun the bubble stays blank and the saved answer appears only after the
next interaction. The failure toast is deferred to the rerun that shows it,
because a toast raised just before ``st.rerun()`` belongs to the run that is
being thrown away.
"""

from __future__ import annotations

import inspect

from tests.test_demo_generation_controls import _import_demo

LOST_BRANCH_MARKER = 'elif event_type != "error" and not interrupt_data:'


def _lost_connection_branch(demo) -> str:
    source = demo.__loader__.get_source("demo")
    assert LOST_BRANCH_MARKER in source, "the send path no longer has a lost-connection branch"
    return source.split(LOST_BRANCH_MARKER, 1)[1].split("\ndef ", 1)[0]


def test_the_lost_connection_branch_redraws_from_history(monkeypatch):
    demo, _ = _import_demo(monkeypatch)

    branch = _lost_connection_branch(demo)

    assert "load_messages_page(1)" in branch
    assert "st.rerun()" in branch, "without a rerun the reloaded history is never drawn"
    assert branch.index("load_messages_page(1)") < branch.index("st.rerun()")


def test_the_lost_connection_toast_is_deferred_to_the_rerun(monkeypatch):
    demo, _ = _import_demo(monkeypatch)

    branch = _lost_connection_branch(demo)

    assert "st.toast(" not in branch
    assert "_defer_toast(" in branch
    assert branch.index("_defer_toast(") < branch.index("st.rerun()")


def test_a_deferred_toast_shows_once_on_the_next_run(monkeypatch):
    demo, streamlit = _import_demo(monkeypatch)

    demo._defer_toast("Failed to send message", icon=":material/cancel:")
    assert streamlit.toasts == []

    demo._show_deferred_toast()
    demo._show_deferred_toast()

    assert streamlit.toasts == ["Failed to send message"]


def test_every_run_shows_a_pending_deferred_toast(monkeypatch):
    demo, _ = _import_demo(monkeypatch)

    assert "_show_deferred_toast()" in inspect.getsource(demo.main)
