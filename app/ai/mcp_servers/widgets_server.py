"""
Widgets MCP server — live UI widget tools for in-chat visual aids.

Runs as a stdio MCP server process. Uses the shared Redis-backed widget
runtime so that both this process and the main API server can read/write
the same widget state.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Annotated, Any

# Ensure the project root is on sys.path so `app.*` imports resolve
# when this file is launched as a subprocess by MCPManager.
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


from mcp.server.fastmcp import FastMCP  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402
from pydantic import BeforeValidator, Field, WithJsonSchema  # noqa: E402

from app.services.widget_contract import (  # noqa: E402
    MAX_WIDGET_HEIGHT,
    MIN_WIDGET_HEIGHT,
    coerce_widget_state_object,
    read_widget_state,
)
from app.services.widget_runtime import (  # noqa: E402
    WidgetVersionConflictError,
    get_widget_store,
)

logger = logging.getLogger(__name__)

mcp = FastMCP("widgets")

_MAX_LISTED_WIDGETS = 50
_READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

WidgetId = Annotated[str, Field(pattern=r"^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")]
SessionId = Annotated[str, Field(min_length=1, max_length=128)]


def _coerce_state_argument(raw: Any, *, field: str) -> Any:
    """Coerce one state argument, reporting when it did not arrive as an object.

    The declared schema below asks for an object, so a string here means the
    provider generated the state as text anyway. That is the path where a large
    ``html`` document can lose its closing quote, so it is worth seeing in the
    logs rather than only when the recovery ladder finally fails.
    """
    if isinstance(raw, str):
        logger.warning(
            "Widget %s arrived as a %d-character string rather than an object; coercing it back",
            field,
            len(raw),
        )
    return coerce_widget_state_object(raw, field=field)


def _coerce_initial_state(raw: Any) -> Any:
    return _coerce_state_argument(raw, field="initial_state")


def _coerce_state(raw: Any) -> Any:
    return _coerce_state_argument(raw, field="state")


# The advertised schema names the contract's own fields. A property-less
# ``{"type": "object"}`` reaches the provider as a bare OBJECT with nothing to
# constrain, and the model answers that by serializing the whole state into one
# string — which doubles the escaping on a large ``html`` document and, past
# some length, loses the closing quote. Declaring the fields lets the provider
# generate ``html`` as a native string. The BeforeValidator still repairs a
# stringified object, because a declared schema makes that slip rare, not
# impossible.
_STATE_SCHEMA = WithJsonSchema(
    {
        "type": "object",
        "description": ("The complete widget state as an object. Never a JSON-encoded string."),
        "properties": {
            "html": {
                "type": "string",
                "description": (
                    "The entire self-contained document: markup, inline CSS and inline JavaScript."
                ),
            },
            "height": {
                "type": "integer",
                "description": (
                    f"Iframe height in pixels, between {MIN_WIDGET_HEIGHT} and {MAX_WIDGET_HEIGHT}."
                ),
            },
            "caption": {
                "type": "string",
                "description": "Short caption in the language of the conversation.",
            },
        },
        "required": ["html", "height"],
        "additionalProperties": True,
    }
)
InitialWidgetState = Annotated[
    dict[str, Any], BeforeValidator(_coerce_initial_state), _STATE_SCHEMA
]
WidgetState = Annotated[dict[str, Any], BeforeValidator(_coerce_state), _STATE_SCHEMA]


@mcp.tool()
async def widget_create(
    session_id: SessionId,
    initial_state: InitialWidgetState,
    title: Annotated[str, Field(max_length=200)] = "",
) -> str:
    """Create a live HTML widget that appears inside the chat conversation.

    A live widget is a self-contained, sandboxed iframe micro-app — the one
    supported experience is HTML. Reach for it when a concept is easier to
    *show* than to describe: motion, changing variables, systems, physics, math,
    processes, or any "show how it works" explanation. Build something the reader
    can poke at, or use a static diagram for branching relationships a linear
    timeline cannot express:

    - animation or manipulable visual state
    - sliders or controls for the key parameters
    - live numeric readouts
    - canvas, SVG, or DOM diagrams/graphs when useful
    - labels and captions in the user's language
    - responsive inline CSS, with no auth assumptions and no cross-window
      requirements

    Vanilla JavaScript covers most widgets. When the subject genuinely calls for
    more, load one focused library from a public CDN with a plain
    `<script src="...">` tag — for example Matter.js for rigid-body physics,
    Three.js for a 3D scene, D3 for axes and scales over a dataset, Math.js for
    symbolic or matrix math, Anime.js for tweened motion. Prefer one library over
    three, and prefer a hand-drawn canvas over a library that only saves you a
    few lines.

    The iframe is sandboxed without same-origin privileges, so the document has
    no localStorage, sessionStorage, cookies, or access to the surrounding app,
    and it cannot call this app's APIs. Anything it needs must be inline or
    CDN-hosted. Guard startup — a `window.onerror` handler or a check that the
    library's global is defined — so a CDN that fails to answer leaves a readable
    message rather than an empty box.

    Copy the returned `marker` onto its own line near the paragraph it supports.

    Pass `initial_state` as one native object. Do not wrap it in Markdown or
    additional prose.

    The state contract is minimal and strict:

        {
          "html": "<!doctype html>...self-contained responsive HTML/CSS/JS...",
          "height": 620,
          "caption": "Optional short caption"
        }

    Use the literal keys `html` and `height`; aliases such as `document`,
    `content`, `srcdoc`, `min_height`, or `minHeight` are not accepted. `height`
    must be a number between 260 and 960. Creation fails with a clear error for an
    non-object state, empty html, or a missing, non-numeric, or out-of-range
    height.

    Example — "explain simple harmonic motion" (label it in the user's
    language): animate the oscillator position `x(t)`, draw a time graph of
    displacement, expose sliders for amplitude, angular frequency, and phase, add
    pause/reset controls, and show live values for time and displacement — all
    inside the single `html` document.

    Args:
        session_id: The conversation ID this widget belongs to.
        initial_state: Object with `{"html": "...", "height": 620,
            "caption": "..."}`. `caption` is optional. The whole experience —
            controls, animation, graphs — lives inside the `html` document.
        title: Optional short human-readable title for the widget.

    Returns:
        JSON object with the placement marker and the created widget's id, title,
        status and version.
    """
    store = get_widget_store()
    record = await store.create(
        session_id=session_id,
        initial_state=read_widget_state(initial_state, field="initial_state"),
        title=title or None,
    )
    return json.dumps(
        {"marker": f"<!--rich:widget:{record.widget_id}-->", **record.descriptor()}
    )


def _not_found(widget_id: str) -> ValueError:
    return ValueError(
        f"not_found: Widget {widget_id} does not exist. It may have expired; build a new one "
        "with widget_create."
    )


@mcp.tool()
async def widget_update(
    widget_id: WidgetId,
    state: WidgetState,
    version: Annotated[int, Field(ge=1)],
) -> str:
    """Replace the full state of an existing live HTML widget.

    Use this when the micro-app's data needs to change — for example after
    fetching new numbers to re-render inside the iframe. Pass the complete new
    state (`html`, `height`, and optionally `caption`); the widget keeps its
    original identity. The same minimal contract as `widget_create` applies.

    Args:
        widget_id: The widget to update (returned by widget_create).
        state: Object with the new complete widget state
            (`{"html": "...", "height": 620, "caption": "..."}`).
        version: The version this state replaces, from the last widget result. If the
            widget changed since, nothing is replaced: read it with widget_get_state and
            send the update again.

    Returns:
        JSON object with the widget's id, title, status and new version.
    """
    store = get_widget_store()
    new_state = read_widget_state(state, field="state")
    try:
        record = await store.update(widget_id, new_state, expected_version=version)
    except KeyError:
        raise _not_found(widget_id) from None
    except WidgetVersionConflictError as exc:
        raise ValueError(
            f"version_conflict: {exc}. Read the widget with widget_get_state, then update "
            f"version {exc.current_version}."
        ) from None
    return json.dumps(record.descriptor())


@mcp.tool(annotations=_READ)
async def widget_get_state(widget_id: WidgetId) -> str:
    """Read back the current state of a live widget.

    Call this on a follow-up turn to see what data the widget currently
    holds — including any changes the user may have made via the UI.

    Args:
        widget_id: The widget to inspect.

    Returns:
        JSON object with the widget's current record. A closed widget can still be read.
    """
    store = get_widget_store()
    record = await store.get(widget_id)
    if record is None:
        raise _not_found(widget_id)
    return json.dumps(record.to_dict(), default=str)


@mcp.tool()
async def widget_close(widget_id: WidgetId) -> str:
    """Close a live widget so it is no longer interactive.

    The widget will still be visible in message history but will stop
    accepting updates or user interactions.

    Args:
        widget_id: The widget to close.

    Returns:
        JSON object confirming the widget is closed.
    """
    store = get_widget_store()
    try:
        record = await store.close(widget_id)
    except KeyError:
        raise _not_found(widget_id) from None
    return json.dumps(record.descriptor())


@mcp.tool(annotations=_READ)
async def session_list_widgets(session_id: SessionId) -> str:
    """List the live widgets of a conversation session, newest first.

    Read one widget's document with widget_get_state.

    Args:
        session_id: The conversation/session ID.

    Returns:
        JSON object: `widgets`, each with its id, title, status and version, and the
        `total` number of widgets when that is more than are listed.
    """
    store = get_widget_store()
    records = await store.list_by_session(session_id)
    records.sort(key=lambda record: record.created_at, reverse=True)
    return json.dumps(
        {
            "widgets": [record.descriptor() for record in records[:_MAX_LISTED_WIDGETS]],
            "total": len(records),
        }
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
