"""Canonical v3 stream normalization for the graph boundary.

``MultiAgentWorkflow.execute_request_stream``/``resume_with_decisions_stream``
consume canonical ``V3StreamEvent``s from ``iter_v3_events_from_graph`` (the
experimental v3 protocol -- see ``langchain_v3.py``) and re-emit canonical
``V3StreamEvent``s. This module
holds the curation between those two canonical forms — message-delta dedup,
tool-call dedup, token suppression, and deriving handoff / node-complete /
tool-start signals from state snapshots — so it stays unit-testable
independently of the graph.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.messages import AIMessage

from ...ai.utils import coerce_response_text, make_json_safe, normalize_tool_call
from ...core.rich_response import RichMarkerStreamFilter
from ..rag_grounding import CitationStreamFilter
from .events import (
    ANSWER_ATTEMPT_KEY,
    ANSWER_VISIBILITIES,
    ANSWER_VISIBILITY_KEY,
    V3StreamEvent,
    make_event,
)
from .text_chunks import StreamKey, TextChunkAccumulator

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
    user_text: str = ""
    web_progress_emitted: bool = False
    emitted_initial_selection: bool = False
    suppress_tokens: bool = False
    internal_content_only: bool = True
    # Text chunk semantics are explicit (see text_chunks.py): canonical
    # ``message_delta`` is incremental. State is per model run, so a repair
    # never dedupes against the draft it replaces.
    text_chunks: TextChunkAccumulator = field(default_factory=TextChunkAccumulator)
    # Stands in for run identity when an upstream event carries none; advanced
    # at each model boundary (``message_start`` / ``message_end``).
    local_text_run: int = 0
    accumulated_thinking: str = ""
    last_reasoning_run_id: str | None = None
    reasoning_break_pending: bool = False
    last_state_values: dict[str, Any] | None = None
    emitted_tool_call_ids: set[str] = field(default_factory=set)
    emitted_tool_result_ids: set[str] = field(default_factory=set)
    # Web answers are held until terminal output validation. This flips before
    # the first web tool runs, so an uncited draft can never escape in deltas.
    requires_web: bool = False
    web_tool_completed: bool = False
    preview_started: bool = False
    preview_attempt_id: str | None = None
    # Answer visibility (see ``ANSWER_VISIBILITY_KEY``). ``live_attempt_id`` is
    # the one attempt of the current execution epoch whose text went out as
    # ``message_delta``; any other attempt after it in that epoch is a retry or
    # fallback and is withheld, and the saved response reconciles the display.
    # A new epoch (an auto-continued turn) is not a retry, so it clears the
    # attempt and its answer may stream. ``answer_streamed`` records that some
    # answer text went out live in any epoch, and ``answer_withheld`` that some
    # was held back: together they tell the terminal path whether the validated
    # answer still has to be published, or would land after text already shown.
    execution_epoch: int = 0
    live_attempt_id: str | None = None
    answer_streamed: bool = False
    answer_withheld: bool = False
    # Applies the server's citation rule to answer text as it arrives, using
    # the same helper the renderer uses on the finished answer. The stream
    # learns no retrieved ids, so every evidence marker is dropped from live
    # text; the validated answer published at the end carries the citations.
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
        ctx.answer_streamed = True
    elif ctx.live_attempt_id != attempt_id:
        ctx.answer_withheld = True
        return None
    return "answer"


def _enter_execution_epoch(epoch: Any, ctx: StreamProjectionContext) -> None:
    """Open answer streaming for a new execution epoch.

    An auto-continued turn rolls into its next epoch inside the same stream.
    That epoch's answer is the turn going on, not a retry of the last epoch's,
    so it gets its own live attempt instead of being withheld behind it.
    """
    if isinstance(epoch, int) and epoch != ctx.execution_epoch:
        ctx.execution_epoch = epoch
        ctx.live_attempt_id = None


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
        data: dict[str, Any] = {"text": publishable}
        if ctx.live_attempt_id is not None:
            data["provisional"] = True
        yield make_event("message_delta", sequence=0, data=data)


def _web_progress_text(supplied: Any, tool_name: str) -> str:
    if isinstance(supplied, str):
        sentence = " ".join(supplied.split())
        if 0 < len(sentence) <= 180 and not re.search(r"[<>{}\[\]`]|https?://", sentence):
            return sentence
    if tool_name == "web_open":
        return "I’ll read the relevant sources to verify the details."
    return "I’ll search the web and compare what the sources say."


def publishes_answer_at_terminal(ctx: StreamProjectionContext) -> bool:
    """Whether the validated answer has to be published whole when the turn ends.

    True for a web turn, whose live text was a draft at most, and for a turn
    whose answer text was withheld -- as long as no answer text streamed live
    in any epoch. A turn that streamed an answer keeps it; when a retry or a
    later epoch replaced it, the saved response reconciles the display instead
    of being appended after text the user already saw.
    """
    if ctx.answer_streamed:
        return False
    return ctx.requires_web or ctx.answer_withheld


def flush_answer_text(ctx: StreamProjectionContext):
    """Release any text the filters are still holding, in the same order."""
    if ctx.requires_web:
        return
    remainder = ctx.citation_filter.feed(ctx.rich_marker_filter.flush())
    remainder += ctx.citation_filter.flush()
    if remainder:
        data: dict[str, Any] = {"text": remainder}
        if ctx.live_attempt_id is not None:
            data["provisional"] = True
        yield make_event("message_delta", sequence=0, data=data)


def _run_text_key(run_id: Any, ctx: StreamProjectionContext) -> StreamKey:
    if run_id:
        return ("run", str(run_id))
    return ("local", str(ctx.local_text_run))


class GraphPublicStreamProjector:
    """Curates the graph's canonical v3 stream into the canonical v3 stream the
    service layer consumes.

    Both sides speak :class:`V3StreamEvent`; this projector owns the curation
    between them (answer-visibility enforcement, message-delta dedup, tool-call
    dedup, token suppression, and deriving handoff / node-complete / tool-start
    signals from state snapshots).
    """

    def map_event(self, event: Any, ctx: StreamProjectionContext) -> Iterator[V3StreamEvent]:
        """Curate one canonical ``V3StreamEvent`` into the service-facing
        canonical stream.

        ``iter_v3_events_from_graph`` yields canonical events translated from
        the experimental v3 protocol (``message_delta`` / ``tool_call_available``
        / ``tool_execution_end`` / ``state_snapshot[kind=values]``). They are
        curated here into the canonical stream
        the service/adapter layers consume. ``sequence=0`` is fine — the
        service layer re-stamps sequence numbers.
        """
        etype = event.type
        data = event.data or {}

        if etype == "answer_preview" and data.get("phase") == "progress":
            # The server reads the page a message consists of. No tool call says so.
            ctx.requires_web = True
            ctx.web_tool_completed |= bool(data.get("completed"))
            yield from self._web_progress(None, "web_open", ctx)
            return

        if etype == "answer_preview":
            # Non-streaming providers can return an entire grounded draft at once.
            if not ctx.preview_started and not ctx.suppress_tokens and not ctx.answer_streamed:
                yield from _publish_answer_text(
                    data["text"], ctx, channel="draft", attempt_id="completed"
                )
            return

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
                status=data.get("status"),
            )
            return

        if etype == "state_snapshot":
            kind = data.get("kind")
            if kind == "values":
                yield from self._map_v3_values_snapshot(data, ctx)
            return

        if etype == "image_preview":
            # Early-delivery image previews bypass token suppression: the
            # suppressed image_generator tokens are the internal enhanced
            # prompt, whereas previews are user-facing by definition.
            yield make_event("image_preview", sequence=0, data=dict(data))
            return

        if etype == "provider_retry":
            # A status notice, already allowlisted by the translator. It is
            # published whatever the token suppression, because it is not text.
            yield make_event("provider_retry", sequence=0, data=dict(data))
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
        status: Any = None,
    ) -> V3StreamEvent:
        """Build a canonical ``tool_execution_end`` event.

        ``render`` is only carried when present (mirroring the legacy dict
        shape); the service layer adds ``duration_ms`` and ``error``.
        """
        payload: dict[str, Any] = {"output": make_json_safe(output)}
        if render:
            payload["render"] = make_json_safe(render)
        if status:
            payload["status"] = status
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
        if tool_name in {"web_search", "web_open"}:
            ctx.requires_web = True
            args = dict(args) if isinstance(args, dict) else {}
            progress = args.pop("progress_message", None)
            yield from self._web_progress(progress, tool_name, ctx)
        yield self._tool_start_event(tool_call_id=tool_call_id, tool_name=tool_name, args=args)

    @staticmethod
    def _web_progress(
        supplied: Any, tool_name: str, ctx: StreamProjectionContext
    ) -> Iterator[V3StreamEvent]:
        """Say once per turn what is being looked up."""
        if ctx.web_progress_emitted or not (ctx.user_text or supplied):
            return
        ctx.web_progress_emitted = True
        yield make_event(
            "answer_preview",
            sequence=0,
            data={
                "operation": "replace",
                "phase": "progress",
                "text": _web_progress_text(supplied, tool_name),
            },
        )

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
    def _agent_selected_event(
        agent: str, *, cause: str, degraded_reason: str | None = None
    ) -> V3StreamEvent:
        """One selection event per accepted route or handoff.

        ``cause`` distinguishes the turn's initial routing decision from a
        later accepted transition; the client needs both, and they must never
        be conflated. ``router_degraded`` marks an initial selection Chat made
        because the router failed, with the router's error code as the reason.
        """
        data: dict[str, Any] = {"agent": agent, "cause": cause, "reason": cause}
        if cause == "route" and degraded_reason:
            data["router_degraded"] = True
            data["router_degraded_reason"] = degraded_reason
        return make_event("agent_selected", sequence=0, agent=agent, data=data)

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
            _enter_execution_epoch(values.get("execution_epoch"), ctx)

        if isinstance(active_agent_id, str) and active_agent_id != ctx.last_emitted_agent:
            cause = self._selection_cause(ctx)
            ctx.last_emitted_agent = active_agent_id
            ctx.emitted_initial_selection = True
            ctx.suppress_tokens = active_agent_id in INTERNAL_TOKEN_AGENTS
            degraded_reason = (ctx.last_state_values or {}).get("router_degraded_reason")
            yield self._agent_selected_event(
                active_agent_id, cause=cause, degraded_reason=degraded_reason
            )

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
                    if tool_call_id:
                        yield from self._emit_tool_start_from_canonical(
                            tool_call_id=tool_call_id,
                            tool_name=normalized_tool_call.get("name", "unknown"),
                            args=normalized_tool_call.get("args", {}),
                            ctx=ctx,
                        )
