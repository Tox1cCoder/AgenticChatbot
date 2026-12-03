"""Canonical v3 stream normalization for the graph boundary.

``MultiAgentWorkflow.execute_request_stream``/``resume_with_decisions_stream``
consume canonical ``V3StreamEvent``s from ``iter_v3_events_from_graph`` (either
the experimental v3 protocol or the v1/v2 tuple fallback — see
``langchain_v3.py``) and re-emit canonical ``V3StreamEvent``s. This module
holds the curation between those two canonical forms — message-delta dedup,
tool-call dedup, token suppression, and deriving handoff / node-complete /
tool-start signals from state snapshots — so it stays unit-testable
independently of the graph.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from ...ai.utils import coerce_response_text, make_json_safe, normalize_tool_call
from ...core.rich_response import RichMarkerStreamFilter
from ..rag_grounding import CitationStreamFilter
from .events import (
    ANSWER_ATTEMPT_KEY,
    ANSWER_VISIBILITIES,
    ANSWER_VISIBILITY_KEY,
    SubagentRef,
    V3StreamEvent,
    make_event,
)
from .text_chunks import ChunkMode, StreamKey, TextChunkAccumulator

# Planning nodes whose state carries user-visible progress. ``planning_package``
# is where a Planning turn's answer is assembled, so it is what completion is
# derived from. There is no parent-level tool stage to watch any more -- fan-out
# is real topology.
PLANNING_PROGRESS_NODES: frozenset[str] = frozenset(
    {"planning_agent", "planning_model", "planning_actions", "planning_package"}
)

# Bound to MultiAgentWorkflow._tool_end_events_from_node_state — stays on the
# workflow because it is a tool-loop helper shared with non-streaming code. It
# yields legacy ``tool_end`` dicts; the projector converts them to canonical
# ``tool_execution_end`` events.
ToolEndEventsFromNodeState = Callable[..., Iterator[dict[str, Any]]]


# Agents whose streamed model tokens are internal (an enhanced image prompt,
# not an answer). Their tokens are suppressed; the finalized response is the
# only content the client sees.
INTERNAL_TOKEN_AGENTS = frozenset({"image_generator_agent"})


@dataclass
class StreamProjectionContext:
    """Mutable per-stream accumulator state shared across continuation rounds.

    Holds everything the legacy public-event mapping needs while consuming
    canonical ``V3StreamEvent``s from ``iter_v3_events_from_graph``. Read back
    after the stream loop for terminal-response recovery.
    """

    last_emitted_agent: str | None = None
    emitted_initial_selection: bool = False
    suppress_tokens: bool = False
    internal_content_only: bool = True
    # Text chunk semantics are explicit (see text_chunks.py): canonical
    # ``message_delta`` is incremental; only a whole tuple-path ``AIMessage`` is
    # a snapshot. State is per model run, so a repair never dedupes against
    # the draft it replaces.
    text_chunks: TextChunkAccumulator = field(default_factory=TextChunkAccumulator)
    # Stands in for run identity when an upstream event carries none; advanced
    # at each model boundary (``message_start`` / ``message_end``).
    local_text_run: int = 0
    accumulated_thinking: str = ""
    last_reasoning_run_id: str | None = None
    reasoning_break_pending: bool = False
    last_state_values: dict[str, Any] | None = None
    current_tool_calls: dict[Any, dict[str, Any]] = field(default_factory=dict)
    emitted_tool_call_ids: set[str] = field(default_factory=set)
    emitted_tool_result_ids: set[str] = field(default_factory=set)
    # Web answers are held until terminal output validation. This flips before
    # the first web tool runs, so an uncited draft can never escape in deltas.
    requires_web: bool = False
    web_tool_completed: bool = False
    preview_started: bool = False
    preview_attempt_id: str | None = None
    # Answer visibility (see ``ANSWER_VISIBILITY_KEY``). ``live_attempt_id`` is
    # the one attempt whose text went out as ``message_delta``; any other
    # attempt after it is a retry or fallback and is withheld, which sets
    # ``answer_superseded`` so the saved response can reconcile the display.
    # ``answer_withheld`` records that some text was held back, so the terminal
    # path knows the validated answer still has to be published.
    live_attempt_id: str | None = None
    answer_superseded: bool = False
    answer_withheld: bool = False
    # Applies the server's citation rule to answer text as it arrives, using
    # the same helper the renderer uses on the finished answer. Per stream:
    # one turn's retrieved ids authorize that turn's citations and no other's.
    citation_filter: CitationStreamFilter = field(default_factory=CitationStreamFilter)
    # Same reason as the citation filter, for the other marker grammar: an
    # unresolvable rich marker used to be published verbatim and only removed
    # once the finished answer was rendered.
    rich_marker_filter: RichMarkerStreamFilter = field(default_factory=RichMarkerStreamFilter)


AnswerChannel = Literal["answer", "draft"]


def answer_attempt(metadata: Any) -> tuple[str, str] | None:
    """The runtime's visibility verdict and attempt identity for one model run.

    ``None`` when either is missing or unrecognized: text nobody vouched for is
    withheld, never published by default.
    """
    if not isinstance(metadata, dict):
        return None
    visibility = metadata.get(ANSWER_VISIBILITY_KEY)
    attempt_id = metadata.get(ANSWER_ATTEMPT_KEY)
    if visibility not in ANSWER_VISIBILITIES or not attempt_id:
        return None
    return str(visibility), str(attempt_id)


def _admit_answer_text(
    attempt: tuple[str, str] | None, ctx: StreamProjectionContext
) -> AnswerChannel | None:
    """Decide where this attempt's text may go, before anything consumes it.

    A web turn publishes its validated answer at the end, so until then its
    text is a draft at most, and only once evidence exists. Outside one, only
    an ``answer`` attempt streams -- and only the first: a later attempt is a
    retry or fallback whose text would be appended to a reply it replaces.
    """
    visibility, attempt_id = attempt or ("private", "")
    if visibility == "private":
        ctx.answer_withheld = True
        return None
    if ctx.requires_web:
        if ctx.web_tool_completed:
            return "draft"
        ctx.answer_withheld = True
        return None
    if visibility != "answer":
        ctx.answer_withheld = True
        return None
    if ctx.live_attempt_id is None:
        ctx.live_attempt_id = attempt_id
    elif ctx.live_attempt_id != attempt_id:
        ctx.answer_superseded = True
        ctx.answer_withheld = True
        return None
    return "answer"


def _publish_answer_text(
    delta: str, ctx: StreamProjectionContext, *, channel: AnswerChannel, attempt_id: str
):
    """Emit admitted answer text once both marker rules can be applied to it.

    A marker split across chunks would otherwise reach the reader half-judged,
    so the filters may hold a few characters back. Whatever they hold is
    released by ``flush_answer_text`` when the stream ends.
    """
    delta = ctx.rich_marker_filter.feed(delta)
    if not delta:
        return
    if channel == "draft":
        operation = (
            "replace"
            if not ctx.preview_started or attempt_id != ctx.preview_attempt_id
            else "append"
        )
        ctx.preview_started = True
        ctx.preview_attempt_id = attempt_id
        yield make_event("answer_preview", sequence=0, data={"operation": operation, "text": delta})
        return
    publishable = ctx.citation_filter.feed(delta)
    if publishable:
        yield make_event("message_delta", sequence=0, data={"text": publishable})


def publishes_answer_at_terminal(ctx: StreamProjectionContext) -> bool:
    """Whether the validated answer has to be published whole when the turn ends.

    True for a web turn, whose live text was a draft at most, and for a turn
    whose answer text was withheld with nothing streamed in its place. A turn
    that streamed an answer attempt keeps it; a superseded one is reconciled
    from the saved response instead of being appended to.
    """
    return ctx.requires_web or (ctx.answer_withheld and ctx.live_attempt_id is None)


def flush_answer_text(ctx: StreamProjectionContext):
    """Release any text the filters are still holding, in the same order."""
    if ctx.requires_web:
        return
    remainder = ctx.citation_filter.feed(ctx.rich_marker_filter.flush())
    remainder += ctx.citation_filter.flush()
    if remainder:
        yield make_event("message_delta", sequence=0, data={"text": remainder})


def _learn_turn_evidence(node_state: dict[str, Any], ctx: StreamProjectionContext) -> None:
    """Record the evidence ids this turn retrieved, as its tools report them.

    Retrieval completes before the answer is generated, which is the whole
    reason a citation can be judged mid-stream: by the time the first answer
    token arrives, the set of ids that could legitimately be cited is closed.
    """
    context = node_state.get("context")
    if not isinstance(context, dict):
        return
    for artifact in context.get("tool_artifacts") or ():
        if not isinstance(artifact, dict):
            continue
        evidence = artifact.get("rag_evidence")
        if not isinstance(evidence, dict):
            continue
        ctx.citation_filter.learn(
            str(record.get("evidence_id"))
            for record in evidence.get("records") or ()
            if isinstance(record, dict) and record.get("evidence_id")
        )


def _is_internal_stream_chunk(metadata: Any) -> bool:
    """Return True if this stream chunk originates from an internal (non-user-facing) LLM run.

    Checks, in priority order:
    1. The `tags` list for the 'internal' tag (set via RunnableConfig in generate_summary).
    2. The nested `metadata` dict's `internal` key (also set via RunnableConfig).
    """
    if not isinstance(metadata, dict):
        return False

    tags = metadata.get("tags") or []
    if "internal" in tags:
        return True

    nested_metadata = metadata.get("metadata") or {}
    return isinstance(nested_metadata, dict) and nested_metadata.get("internal") is True


def _is_internal_node_metadata(metadata: Any) -> bool:
    if not isinstance(metadata, dict):
        return False
    from .langchain_v3 import _is_internal_node, _node_from_metadata

    return _is_internal_node(_node_from_metadata(metadata), metadata=metadata)


def _run_text_key(run_id: Any, ctx: StreamProjectionContext) -> StreamKey:
    if run_id:
        return ("run", str(run_id))
    return ("local", str(ctx.local_text_run))


def _message_text_key(message: Any, ctx: StreamProjectionContext) -> StreamKey:
    message_id = getattr(message, "id", None)
    if message_id:
        return ("message", str(message_id))
    return ("local", str(ctx.local_text_run))


def _message_text_mode(message: Any) -> ChunkMode:
    """A whole ``AIMessage`` restates its text; a chunk carries only new text."""
    if isinstance(message, AIMessage) and not isinstance(message, AIMessageChunk):
        return "snapshot"
    return "delta"


def _thinking_from_non_standard_block(block: dict[str, Any]) -> str:
    """Return thought text from a ``non_standard``-wrapped provider block."""
    value = block.get("value")
    if not isinstance(value, dict) or value.get("type") not in {"thinking", "reasoning"}:
        return ""
    for key in ("thinking", "reasoning", "summary", "text"):
        candidate = value.get(key)
        if isinstance(candidate, str) and candidate:
            return candidate
    return ""


class GraphPublicStreamProjector:
    """Curates the graph's canonical v3 stream into the canonical v3 stream the
    service layer consumes.

    Both sides speak :class:`V3StreamEvent`; this projector owns the curation
    between them (answer-visibility enforcement, message-delta dedup, tool-call
    dedup, token suppression, and deriving handoff / node-complete / tool-start
    signals from state snapshots).

    ``tool_end_events_from_node_state`` stays injected rather than moved
    because it is a tool-loop helper shared with non-streaming workflow code
    (``MultiAgentWorkflow._tool_end_events_from_node_state``); it yields legacy
    ``tool_end`` dicts which this projector converts to ``tool_execution_end``.
    """

    def __init__(
        self,
        *,
        tool_end_events_from_node_state: ToolEndEventsFromNodeState,
        suppress_internal_stream_chunks: bool,
    ) -> None:
        self._tool_end_events_from_node_state = tool_end_events_from_node_state
        self._suppress_internal_stream_chunks = suppress_internal_stream_chunks

    def map_event(self, event: Any, ctx: StreamProjectionContext) -> Iterator[V3StreamEvent]:
        """Curate one canonical ``V3StreamEvent`` into the service-facing
        canonical stream.

        ``iter_v3_events_from_graph`` yields canonical events from either the
        experimental v3 protocol (clean ``message_delta`` / ``tool_call_available``
        / ``tool_execution_end`` / ``state_snapshot[kind=values]``) or the v1/v2
        tuple fallback (``state_snapshot[kind=messages_tuple|updates_tuple]``
        carrying raw chunks). Both converge here into the curated canonical
        stream the service/adapter layers consume. ``sequence=0`` is fine — the
        service layer re-stamps sequence numbers.
        """
        etype = event.type
        data = event.data or {}

        if etype == "message_delta":
            ctx.internal_content_only = False
            text = coerce_response_text(data.get("text", ""))
            if not text or ctx.suppress_tokens:
                return
            attempt = answer_attempt(event.metadata)
            channel = _admit_answer_text(attempt, ctx)
            if channel is None or attempt is None:
                return
            delta = ctx.text_chunks.consume(
                text, mode="delta", stream_key=_run_text_key(event.run_id, ctx)
            )
            if delta:
                yield from _publish_answer_text(delta, ctx, channel=channel, attempt_id=attempt[1])
            return

        if etype in {"message_start", "message_end"}:
            # A model boundary: the finished run's text state is no longer
            # needed, and an id-less next run must not share it.
            if etype == "message_end":
                ctx.text_chunks.discard(_run_text_key(event.run_id, ctx))
            if not event.run_id:
                ctx.local_text_run += 1
            return

        if etype == "reasoning_delta":
            ctx.internal_content_only = False
            text = data.get("text", "")
            if text:
                if ctx.accumulated_thinking and (
                    ctx.reasoning_break_pending
                    or (
                        ctx.last_reasoning_run_id is not None
                        and event.run_id is not None
                        and event.run_id != ctx.last_reasoning_run_id
                    )
                ):
                    text = "\n\n" + text.lstrip("\n")
                ctx.reasoning_break_pending = False
                if event.run_id is not None:
                    ctx.last_reasoning_run_id = event.run_id
                ctx.accumulated_thinking += text
                yield make_event("reasoning_delta", sequence=0, data={"text": text})
            return

        if etype == "tool_call_available":
            if event.tool_name in {"web_search", "web_open"}:
                ctx.requires_web = True
            yield from self._emit_tool_start_from_canonical(
                tool_call_id=event.tool_call_id,
                tool_name=event.tool_name,
                args=data.get("args", {}),
                ctx=ctx,
            )
            return

        if etype == "tool_execution_end":
            if event.tool_name in {"web_search", "web_open"}:
                ctx.requires_web = True
                ctx.web_tool_completed = True
            tool_call_id = event.tool_call_id
            dedupe_key = str(tool_call_id) if tool_call_id else None
            if dedupe_key and dedupe_key in ctx.emitted_tool_result_ids:
                return
            if dedupe_key:
                ctx.emitted_tool_result_ids.add(dedupe_key)
            if ctx.accumulated_thinking:
                ctx.reasoning_break_pending = True
            yield self._tool_execution_end_event(
                tool_call_id=tool_call_id,
                tool_name=event.tool_name,
                output=data.get("output"),
                render=data.get("render"),
            )
            return

        if etype == "state_snapshot":
            kind = data.get("kind")
            if kind == "messages_tuple":
                yield from self._map_legacy_message_chunk(
                    data.get("chunk"), data.get("metadata"), ctx
                )
            elif kind == "updates_tuple":
                yield from self._map_legacy_update_node(event.node, data.get("node_state"), ctx)
            elif kind == "values":
                yield from self._map_v3_values_snapshot(data, ctx)
            return

        if etype == "image_preview":
            # Early-delivery image previews bypass token suppression: the
            # suppressed image_generator tokens are the internal enhanced
            # prompt, whereas previews are user-facing by definition.
            yield make_event("image_preview", sequence=0, data=dict(data))
            return

        if etype in (
            "subagent_start",
            "subagent_end",
            "subagent_message_delta",
            "subagent_tool_call_available",
            "subagent_tool_execution_start",
            "subagent_tool_execution_end",
        ):
            yield make_event(
                etype,
                sequence=0,
                subagent=event.subagent,
                tool_call_id=event.tool_call_id,
                tool_name=event.tool_name,
                data=dict(data),
            )
            return

        # message_start/end, reasoning_start/end, tool_call_delta carry no
        # curated projection in this bridge.

    @staticmethod
    def _tool_execution_end_event(
        *,
        tool_call_id: Any,
        tool_name: Any,
        output: Any,
        render: Any,
    ) -> V3StreamEvent:
        """Build a canonical ``tool_execution_end`` event.

        ``render`` is only carried when present (mirroring the legacy dict
        shape); the service layer adds ``duration_ms`` and ``error``.
        """
        payload: dict[str, Any] = {"output": make_json_safe(output)}
        if render:
            payload["render"] = make_json_safe(render)
        return make_event(
            "tool_execution_end",
            sequence=0,
            tool_call_id=str(tool_call_id) if tool_call_id is not None else None,
            tool_name=tool_name or "unknown",
            data=payload,
        )

    def _emit_tool_start_from_canonical(
        self,
        *,
        tool_call_id: str | None,
        tool_name: str | None,
        args: Any,
        ctx: StreamProjectionContext,
    ) -> Iterator[V3StreamEvent]:
        if tool_call_id and tool_call_id in ctx.emitted_tool_call_ids:
            return
        if tool_call_id:
            ctx.emitted_tool_call_ids.add(tool_call_id)
        yield self._tool_start_event(tool_call_id=tool_call_id, tool_name=tool_name, args=args)

    @staticmethod
    def _tool_start_event(*, tool_call_id: Any, tool_name: Any, args: Any) -> V3StreamEvent:
        return make_event(
            "tool_call_available",
            sequence=0,
            tool_call_id=str(tool_call_id) if tool_call_id is not None else None,
            tool_name=tool_name or "unknown",
            data={"args": make_json_safe(args or {})},
        )

    @staticmethod
    def _agent_selected_event(agent: str, *, cause: str) -> V3StreamEvent:
        """One selection event per accepted route or handoff.

        ``cause`` distinguishes the turn's initial routing decision from a
        later accepted transition; the client needs both, and they must never
        be conflated.
        """
        return make_event(
            "agent_selected",
            sequence=0,
            agent=agent,
            data={"agent": agent, "cause": cause, "reason": cause},
        )

    @staticmethod
    def _selection_cause(ctx: StreamProjectionContext) -> str:
        return "handoff" if ctx.emitted_initial_selection else "route"

    @staticmethod
    def _node_complete_event(node_info: dict[str, Any]) -> V3StreamEvent:
        """Wrap a planning ``node_complete`` payload as a ``state_snapshot``.

        The ``legacy_type`` discriminator is how ``internal_sse`` / ``ai_sdk_v6``
        recover the ``node_complete`` public shape.
        """
        return make_event(
            "state_snapshot",
            sequence=0,
            node=node_info.get("node"),
            data={**node_info, "legacy_type": "node_complete"},
        )

    def _map_legacy_message_chunk(
        self, message_chunk: Any, metadata: Any, ctx: StreamProjectionContext
    ):
        """Reproduce the legacy ``stream_mode="messages"`` chunk handling."""
        if isinstance(message_chunk, ToolMessage):
            return
        if isinstance(metadata, dict):
            from .langchain_v3 import _subagent_ref_from_metadata

            subagent = _subagent_ref_from_metadata(metadata)
            if subagent is not None:
                yield from self._map_legacy_subagent_chunk(message_chunk, subagent, ctx)
                return
        if self._suppress_internal_stream_chunks and _is_internal_stream_chunk(metadata):
            return
        # Same structural backstop the v3 translator applies. It has to be
        # repeated here because this path does not go through the translator:
        # the tag above would cover the router, which is tagged, but not an
        # untagged internal call like the planning rubric grader.
        if _is_internal_node_metadata(metadata):
            return

        ctx.internal_content_only = False
        # The tuple path carries the model run's own metadata, so the runtime's
        # verdict is read straight off it rather than off a canonical event.
        attempt = answer_attempt(metadata)

        # A whole message restates its text, so it is consumed once as a
        # snapshot; a chunk's text blocks are each new text.
        whole_message = _message_text_mode(message_chunk) == "snapshot"
        if whole_message:
            yield from self._publish_legacy_text(
                message_chunk,
                coerce_response_text(getattr(message_chunk, "content", "")),
                ctx,
                attempt,
            )

        if hasattr(message_chunk, "content_blocks") and message_chunk.content_blocks:
            for block in message_chunk.content_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    if not whole_message:
                        yield from self._publish_legacy_text(
                            message_chunk, block.get("text", ""), ctx, attempt
                        )
                elif block_type == "thinking":
                    thinking_content = block.get("thinking", "") or block.get("text", "")
                    if thinking_content:
                        ctx.accumulated_thinking += thinking_content
                        yield make_event(
                            "reasoning_delta", sequence=0, data={"text": thinking_content}
                        )
                elif block_type == "reasoning":
                    reasoning_content = block.get("reasoning", "") or block.get("text", "")
                    if reasoning_content:
                        ctx.accumulated_thinking += reasoning_content
                        yield make_event(
                            "reasoning_delta", sequence=0, data={"text": reasoning_content}
                        )
                elif block_type == "non_standard":
                    # ``content_blocks`` wraps unrecognized provider blocks
                    # (Gemini's ``thinking`` among them). Without this branch a
                    # chunk that has any content_blocks skips the raw-content
                    # branch below and loses its thought summary entirely.
                    non_standard_thinking = _thinking_from_non_standard_block(block)
                    if non_standard_thinking:
                        ctx.accumulated_thinking += non_standard_thinking
                        yield make_event(
                            "reasoning_delta", sequence=0, data={"text": non_standard_thinking}
                        )
                elif block_type == "tool_call_chunk":
                    tool_index = block.get("index", 0)
                    tool_id = block.get("id")
                    tool_name = block.get("name")
                    tool_args = block.get("args", "")
                    if tool_index not in ctx.current_tool_calls:
                        ctx.current_tool_calls[tool_index] = {
                            "id": tool_id,
                            "name": tool_name,
                            "args": "",
                        }
                    if tool_args:
                        ctx.current_tool_calls[tool_index]["args"] += tool_args
                    if tool_name and not ctx.current_tool_calls[tool_index]["name"]:
                        ctx.current_tool_calls[tool_index]["name"] = tool_name
                    if tool_id and not ctx.current_tool_calls[tool_index]["id"]:
                        ctx.current_tool_calls[tool_index]["id"] = tool_id

        elif hasattr(message_chunk, "content") and isinstance(message_chunk.content, list):
            for part in message_chunk.content:
                if isinstance(part, dict):
                    part_type = part.get("type", "")
                    if part_type == "thinking":
                        thinking_content = part.get("thinking", "") or part.get("text", "")
                        if thinking_content:
                            ctx.accumulated_thinking += thinking_content
                            yield make_event(
                                "reasoning_delta", sequence=0, data={"text": thinking_content}
                            )
                    elif part_type == "reasoning":
                        reasoning_content = part.get("reasoning", "") or part.get("text", "")
                        if reasoning_content:
                            ctx.accumulated_thinking += reasoning_content
                            yield make_event(
                                "reasoning_delta", sequence=0, data={"text": reasoning_content}
                            )
                    elif part_type == "text" and not whole_message:
                        yield from self._publish_legacy_text(
                            message_chunk, part.get("text", ""), ctx, attempt
                        )
                elif isinstance(part, str) and part and not whole_message:
                    yield from self._publish_legacy_text(message_chunk, part, ctx, attempt)

        elif (
            hasattr(message_chunk, "content")
            and message_chunk.content
            and isinstance(message_chunk.content, str)
            and not whole_message
        ):
            yield from self._publish_legacy_text(
                message_chunk, coerce_response_text(message_chunk.content), ctx, attempt
            )

        if hasattr(message_chunk, "chunk_position") and message_chunk.chunk_position == "last":
            for tool_call in ctx.current_tool_calls.values():
                if tool_call["name"]:
                    tool_call_id = tool_call["id"]
                    if tool_call_id and tool_call_id in ctx.emitted_tool_call_ids:
                        continue
                    if tool_call_id:
                        ctx.emitted_tool_call_ids.add(tool_call_id)
                    try:
                        args = json.loads(tool_call["args"]) if tool_call["args"] else {}
                    except Exception:
                        args = tool_call["args"]
                    yield self._tool_start_event(
                        tool_call_id=tool_call_id, tool_name=tool_call["name"], args=args
                    )
            ctx.current_tool_calls = {}

    @staticmethod
    def _publish_legacy_text(
        message: Any,
        text: str,
        ctx: StreamProjectionContext,
        attempt: tuple[str, str] | None,
    ):
        if not text or ctx.suppress_tokens:
            return
        channel = _admit_answer_text(attempt, ctx)
        if channel is None or attempt is None:
            return
        delta = ctx.text_chunks.consume(
            text,
            mode=_message_text_mode(message),
            stream_key=_message_text_key(message, ctx),
        )
        if delta:
            yield from _publish_answer_text(delta, ctx, channel=channel, attempt_id=attempt[1])

    @staticmethod
    def _map_legacy_subagent_chunk(
        message_chunk: Any,
        subagent: SubagentRef,
        ctx: StreamProjectionContext,
    ):
        pieces: list[tuple[str, str]] = []
        for block in getattr(message_chunk, "content_blocks", None) or []:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                pieces.append(("text", block.get("text", "")))
            elif block_type in {"thinking", "reasoning"}:
                pieces.append(("reasoning", block.get(block_type, "") or block.get("text", "")))
        pieces = [(channel, text) for channel, text in pieces if text]
        if not pieces:
            text = coerce_response_text(getattr(message_chunk, "content", ""))
            pieces = [("text", text)] if text else []

        mode = _message_text_mode(message_chunk)
        if mode == "snapshot":
            # A whole message restates each channel once, in full.
            merged: dict[str, str] = {}
            for channel, text in pieces:
                merged[channel] = merged.get(channel, "") + text
            pieces = list(merged.items())

        message_key = _message_text_key(message_chunk, ctx)
        for channel, text in pieces:
            delta = ctx.text_chunks.consume(
                text,
                mode=mode,
                stream_key=("subagent", subagent.id, channel, *message_key),
            )
            if delta:
                yield make_event(
                    "subagent_message_delta",
                    sequence=0,
                    subagent=subagent,
                    data={"text": delta, "channel": channel},
                )

    def _map_legacy_update_node(
        self, node_name: Any, node_state: Any, ctx: StreamProjectionContext
    ):
        """Reproduce the legacy ``stream_mode="updates"`` per-node handling."""
        if isinstance(node_state, dict):
            if ctx.last_state_values is None:
                ctx.last_state_values = {}
            ctx.last_state_values.update(node_state)
            _learn_turn_evidence(node_state, ctx)
            decision = node_state.get("routing_decision")
            if bool(getattr(decision, "requires_web", False)):
                ctx.requires_web = True

            new_agent = node_state.get("active_agent_id")
            if isinstance(new_agent, str) and new_agent != ctx.last_emitted_agent:
                cause = self._selection_cause(ctx)
                ctx.last_emitted_agent = new_agent
                ctx.emitted_initial_selection = True
                ctx.suppress_tokens = new_agent in INTERNAL_TOKEN_AGENTS
                yield self._agent_selected_event(new_agent, cause=cause)

        if node_name in PLANNING_PROGRESS_NODES and isinstance(node_state, dict):
            node_info: dict[str, Any] = {"node": node_name}
            if node_name in ("planning_agent", "planning_model") and "messages" in node_state:
                messages = node_state.get("messages", [])
                if messages:
                    last_msg = messages[-1] if isinstance(messages, list) else messages
                    if (
                        isinstance(last_msg, AIMessage)
                        and hasattr(last_msg, "tool_calls")
                        and last_msg.tool_calls
                    ):
                        node_info["tool_calls"] = [
                            {
                                "name": normalized_tc.get("name"),
                                "id": normalized_tc.get("id"),
                                "args": make_json_safe(normalized_tc.get("args", {})),
                            }
                            for normalized_tc in (
                                normalize_tool_call(tc) for tc in last_msg.tool_calls
                            )
                        ]
            if node_name == "planning_actions":
                # ``planning_actions`` is where write_todos is applied, so it
                # is the node whose state carries a changed plan.
                todos = node_state.get("todos", [])
                if todos:
                    node_info["todos_count"] = len(todos)
                    node_info["current_task_index"] = node_state.get("current_task_index")
            yield self._node_complete_event(node_info)

        if isinstance(node_state, dict) and "messages" in node_state:
            messages = node_state["messages"]
            if messages:
                last_msg = messages[-1] if isinstance(messages, list) else messages
                if isinstance(last_msg, AIMessage):
                    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                        for tool_call in last_msg.tool_calls:
                            normalized_tool_call = normalize_tool_call(tool_call)
                            tool_call_id = normalized_tool_call.get("id")
                            if tool_call_id and tool_call_id not in ctx.emitted_tool_call_ids:
                                ctx.emitted_tool_call_ids.add(tool_call_id)
                                yield self._tool_start_event(
                                    tool_call_id=tool_call_id,
                                    tool_name=normalized_tool_call.get("name", "unknown"),
                                    args=normalized_tool_call.get("args", {}),
                                )
                elif isinstance(last_msg, ToolMessage):
                    for legacy_tool_end in self._tool_end_events_from_node_state(
                        node_state=node_state,
                        last_state_values=ctx.last_state_values,
                        emitted_tool_result_ids=ctx.emitted_tool_result_ids,
                    ):
                        if legacy_tool_end.get("name") in {"web_search", "web_open"}:
                            ctx.requires_web = True
                            ctx.web_tool_completed = True
                        yield self._tool_execution_end_event(
                            tool_call_id=legacy_tool_end.get("tool_call_id"),
                            tool_name=legacy_tool_end.get("name"),
                            output=legacy_tool_end.get("result"),
                            render=legacy_tool_end.get("render"),
                        )

    def _map_v3_values_snapshot(self, data: dict[str, Any], ctx: StreamProjectionContext):
        """Derive handoff / planning node_complete / tool_start from a v3 full-state
        ``values`` snapshot, since the v3 protocol has no per-node ``updates`` channel.

        Tool execution end and the per-token text are emitted from the dedicated
        canonical events (``tool_execution_end`` / ``message_delta``); only the
        state-derived signals are produced here.
        """
        values = data.get("values")
        new_messages = data.get("new_messages") or []
        active_agent_id = data.get("active_agent_id")

        if isinstance(values, dict):
            if ctx.last_state_values is None:
                ctx.last_state_values = {}
            ctx.last_state_values.update(values)
            decision = values.get("routing_decision")
            if bool(getattr(decision, "requires_web", False)):
                ctx.requires_web = True

        if isinstance(active_agent_id, str) and active_agent_id != ctx.last_emitted_agent:
            cause = self._selection_cause(ctx)
            ctx.last_emitted_agent = active_agent_id
            ctx.emitted_initial_selection = True
            ctx.suppress_tokens = active_agent_id in INTERNAL_TOKEN_AGENTS
            yield self._agent_selected_event(active_agent_id, cause=cause)

        # Best-effort planning node_complete derived from the newly added
        # messages. ``active_agent_id`` is the public agent id, never a node
        # name, so there is only one value to match.
        if active_agent_id == "planning_agent":
            planning_ai = next(
                (
                    msg
                    for msg in reversed(new_messages)
                    if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None)
                ),
                None,
            )
            if planning_ai is not None:
                node_info: dict[str, Any] = {"node": "planning_agent"}
                node_info["tool_calls"] = [
                    {
                        "name": normalized_tc.get("name"),
                        "id": normalized_tc.get("id"),
                        "args": make_json_safe(normalized_tc.get("args", {})),
                    }
                    for normalized_tc in (normalize_tool_call(tc) for tc in planning_ai.tool_calls)
                ]
                yield self._node_complete_event(node_info)

        # Tool-call availability also surfaces via the messages channel; dedupe
        # guards against double emission when both paths see the same call.
        for msg in new_messages:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tool_call in msg.tool_calls:
                    normalized_tool_call = normalize_tool_call(tool_call)
                    tool_call_id = normalized_tool_call.get("id")
                    if tool_call_id and tool_call_id not in ctx.emitted_tool_call_ids:
                        ctx.emitted_tool_call_ids.add(tool_call_id)
                        yield self._tool_start_event(
                            tool_call_id=tool_call_id,
                            tool_name=normalized_tool_call.get("name", "unknown"),
                            args=normalized_tool_call.get("args", {}),
                        )
