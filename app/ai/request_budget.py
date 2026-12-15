"""Full-request preflight budgeting and structure-safe emergency reduction."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from app.ai.token_counter import TokenCounter

BudgetAction = Literal[
    "proceed",
    "durable_requested",
    "emergency_compacted",
    "reduced",
    "error",
]


class ContextBudgetExceededError(RuntimeError):
    """Safe, content-free failure raised before an invalid provider request."""

    def __init__(self, code: str) -> None:
        self.code = str(code or "context_budget_exceeded")
        super().__init__(self.code)


@dataclass(frozen=True)
class RequestEnvelope:
    provider: str
    model: str
    system_messages: tuple[Any, ...]
    history_messages: tuple[Any, ...]
    current_messages: tuple[Any, ...]
    tools: tuple[Any, ...] = ()
    attachments: tuple[Any, ...] = ()
    authoritative_allowance: bool = False

    @property
    def messages(self) -> tuple[Any, ...]:
        return self.system_messages + self.history_messages + self.current_messages

    def with_history(self, history: Sequence[Any]) -> RequestEnvelope:
        return replace(self, history_messages=tuple(history))


@dataclass(frozen=True)
class BudgetConfig:
    max_input_tokens: int
    reserved_output_tokens: int
    safety_margin_tokens: int
    soft_ratio: float
    hard_ratio: float
    emergency_timeout_seconds: float

    def __post_init__(self) -> None:
        if self.max_input_tokens <= 0:
            raise ValueError("max_input_tokens_must_be_positive")
        if self.reserved_output_tokens < 0 or self.safety_margin_tokens < 0:
            raise ValueError("request_reserves_must_be_non_negative")
        if not 0 < self.soft_ratio < self.hard_ratio < 1:
            raise ValueError("request_budget_ratios_invalid")
        if self.emergency_timeout_seconds <= 0:
            raise ValueError("emergency_timeout_must_be_positive")
        if self.available_input_tokens <= 0:
            raise ValueError("available_input_must_be_positive")

    @property
    def available_input_tokens(self) -> int:
        return self.max_input_tokens - self.reserved_output_tokens - self.safety_margin_tokens


@dataclass(frozen=True)
class BudgetResult:
    action: BudgetAction
    envelope: RequestEnvelope
    input_tokens: int
    available_input_tokens: int
    usage_ratio: float
    count_strategy: str
    hard_input_tokens: int
    evidence_token_allowance: int
    durable_requested: bool = False
    emergency_compacted: bool = False
    removed_groups: int = 0
    condensed_tool_results: int = 0
    error_code: str | None = None


class RequestBudgetService:
    """Count the actual request and reduce only removable history structures."""

    def __init__(self, token_counter: TokenCounter) -> None:
        self.token_counter = token_counter

    async def preflight(
        self,
        envelope: RequestEnvelope,
        config: BudgetConfig,
        *,
        durable_request: Callable[[], Any] | None = None,
        emergency_compact: Callable[[tuple[Any, ...]], Sequence[Any] | Awaitable[Sequence[Any]]]
        | None = None,
    ) -> BudgetResult:
        if envelope.authoritative_allowance:
            count = await self._count_authoritative(envelope)
        else:
            count = self._count(envelope)
            ratio = count.input_tokens / config.available_input_tokens
            if ratio >= config.soft_ratio * 0.9:
                count = await self._count_authoritative(envelope)
        ratio = count.input_tokens / config.available_input_tokens
        if ratio < config.soft_ratio:
            return self._result("proceed", envelope, count, config)

        durable_requested = await self._request_durable(durable_request)
        if ratio < config.hard_ratio:
            return self._result(
                "durable_requested",
                envelope,
                count,
                config,
                durable_requested=durable_requested,
            )

        hard_limit = int(config.available_input_tokens * config.hard_ratio)
        # Candidate exploration is deliberately local. A provider count can be
        # an RPC, so invoking it once per history group amplifies latency and
        # quota consumption. The local strategies are conservative; reconcile
        # the one final candidate below with at most one additional native call.
        envelope, condensed, fixed_count = self._condense_fixed_input(envelope, hard_limit)
        if fixed_count.input_tokens > hard_limit:
            return self._result(
                "error",
                envelope,
                count,
                config,
                durable_requested=durable_requested,
                condensed_tool_results=condensed,
                error_code="context_budget_fixed_input_exceeded",
            )

        candidate = envelope
        compacted_candidate = False
        if emergency_compact is not None and envelope.history_messages:
            try:
                compacted_history = await asyncio.wait_for(
                    self._maybe_await(emergency_compact(envelope.history_messages)),
                    timeout=config.emergency_timeout_seconds,
                )
                candidate = envelope.with_history(compacted_history)
                compacted_count = self._count(candidate)
                if compacted_count.input_tokens <= hard_limit:
                    compacted_candidate = True
            except Exception:
                candidate = envelope

        if compacted_candidate:
            reduced = candidate
            removed = 0
        else:
            reduced, removed = self._reduce_to_limit(candidate, hard_limit=hard_limit)

        # One authoritative reconciliation of the single surviving candidate.
        reduced_count = await self._count_authoritative(reduced)
        if reduced_count.input_tokens <= hard_limit:
            action: BudgetAction = "emergency_compacted" if compacted_candidate else "reduced"
            return self._result(
                action,
                reduced,
                reduced_count,
                config,
                durable_requested=durable_requested,
                emergency_compacted=compacted_candidate,
                removed_groups=removed,
                condensed_tool_results=condensed,
            )
        return self._result(
            "error",
            reduced,
            reduced_count,
            config,
            durable_requested=durable_requested,
            removed_groups=removed,
            condensed_tool_results=condensed,
            error_code="context_budget_unreducible",
        )

    def _condense_fixed_input(
        self, envelope: RequestEnvelope, hard_limit: int
    ) -> tuple[RequestEnvelope, int, Any]:
        """Shrink completed tool rounds until the fixed input fits.

        History reduction cannot help a turn whose own tool rounds fill the
        window: they are current input. Rounds older than the newest two go
        through three stages, oldest first, stopping as soon as the request
        fits: keep the head of each result, keep only a reference to it, then
        drop the round whole, request and results together. Only then are the
        newest rounds condensed, never dropped. Each stage advances in a few
        steps rather than one per round, so a long turn costs a handful of
        local counts. Pairing is never broken. Returns the envelope, how many
        results changed, and the fixed-input count it ended on.
        """
        fixed_count = self._count(envelope.with_history(()))
        if fixed_count.input_tokens <= hard_limit:
            return envelope, 0, fixed_count
        original = tuple(envelope.current_messages)
        rounds = completed_tool_rounds(original)
        if not rounds:
            return envelope, 0, fixed_count
        older = max(0, len(rounds) - _RECENT_TOOL_ROUNDS_KEPT)
        current: list[Any] = list(original)
        candidate = envelope
        # Older rounds go first, through all three stages; the newest rounds
        # are shrunk only after every older round is gone, and never dropped.
        for keep_head, drop, scope in (
            (True, False, "older"),
            (False, False, "older"),
            (False, True, "older"),
            (True, False, "all"),
            (False, False, "all"),
        ):
            rounds = completed_tool_rounds(current)
            count = len(rounds) if scope == "all" else min(older, len(rounds))
            shrunk = current
            for stop in _shrink_steps(count, count):
                chosen = rounds[:stop]
                shrunk = (
                    drop_tool_rounds(current, chosen)
                    if drop
                    else condense_tool_rounds(current, chosen, keep_head=keep_head)[0]
                )
                candidate = replace(envelope, current_messages=tuple(shrunk))
                fixed_count = self._count(candidate.with_history(()))
                if fixed_count.input_tokens <= hard_limit:
                    return candidate, _changed_results(original, shrunk), fixed_count
            current = shrunk
            if drop:
                older = 0
        return candidate, _changed_results(original, current), fixed_count

    async def reserve_tool_result_envelopes(
        self,
        result: BudgetResult,
        *,
        assistant_message: Any,
        tool_messages: Sequence[Any],
    ) -> BudgetResult:
        """Reserve the exact fixed assistant/tool wrapper group before evidence packing."""
        envelope = replace(
            result.envelope,
            current_messages=(
                *result.envelope.current_messages,
                assistant_message,
                *tuple(tool_messages),
            ),
        )
        count = await self._count_authoritative(envelope)
        input_tokens = int(count.input_tokens)
        return replace(
            result,
            envelope=envelope,
            input_tokens=input_tokens,
            usage_ratio=input_tokens / result.available_input_tokens,
            count_strategy=str(getattr(count, "strategy", "unknown")),
            evidence_token_allowance=max(0, result.hard_input_tokens - input_tokens),
        )

    def _reduce_to_limit(
        self,
        envelope: RequestEnvelope,
        *,
        hard_limit: int,
    ) -> tuple[RequestEnvelope, int]:
        """Drop complete history groups until the local estimate fits.

        Every step counts locally. A provider count is an RPC, so counting once
        per candidate group would amplify latency and quota by the history
        length; the caller reconciles only the surviving candidate.
        """
        groups = _atomic_history_groups(envelope.history_messages)
        remaining_groups: list[_HistoryGroup | None] = list(groups)
        remaining = list(envelope.history_messages)
        removed = 0
        count = self._count(envelope)
        for index, group in enumerate(groups):
            if count.input_tokens <= hard_limit:
                break
            if not group.complete:
                continue
            remaining_groups[index] = None
            remaining = [
                message
                for retained_group in remaining_groups
                if retained_group is not None
                for message in retained_group.messages
            ]
            removed += 1
            candidate = envelope.with_history(remaining)
            count = self._count(candidate)
        return envelope.with_history(remaining), removed

    def _count(self, envelope: RequestEnvelope):
        return self.token_counter.estimate_request(
            provider=envelope.provider,
            model=envelope.model,
            messages=envelope.messages,
            tools=envelope.tools,
            attachments=envelope.attachments,
            reserved_output_tokens=0,
            safety_margin_tokens=0,
        )

    async def _count_authoritative(self, envelope: RequestEnvelope):
        count_request = getattr(self.token_counter, "count_request", None)
        if count_request is None:
            return self._count(envelope)
        try:
            return await count_request(
                provider=envelope.provider,
                model=envelope.model,
                messages=envelope.messages,
                tools=envelope.tools,
                attachments=envelope.attachments,
                reserved_output_tokens=0,
                safety_margin_tokens=0,
                authoritative=True,
            )
        except Exception:
            return self._count(envelope)

    @staticmethod
    async def _request_durable(callback: Callable[[], Any] | None) -> bool:
        if callback is None:
            return False
        try:
            value = callback()
            if inspect.isawaitable(value):
                await value
            return True
        except Exception:
            return False

    @staticmethod
    async def _maybe_await(value):
        if inspect.isawaitable(value):
            return await value
        return value

    @staticmethod
    def _result(
        action: BudgetAction,
        envelope: RequestEnvelope,
        count: Any,
        config: BudgetConfig,
        **kwargs,
    ) -> BudgetResult:
        return BudgetResult(
            action=action,
            envelope=envelope,
            input_tokens=int(count.input_tokens),
            available_input_tokens=config.available_input_tokens,
            usage_ratio=int(count.input_tokens) / config.available_input_tokens,
            count_strategy=str(getattr(count, "strategy", "unknown")),
            hard_input_tokens=int(config.available_input_tokens * config.hard_ratio),
            evidence_token_allowance=max(
                0,
                int(config.available_input_tokens * config.hard_ratio) - int(count.input_tokens),
            ),
            **kwargs,
        )


#: Completed tool rounds at the end of the request that are shrunk only when
#: nothing older is left to shrink, and never dropped.
_RECENT_TOOL_ROUNDS_KEPT = 2
#: How much of a condensed result's own text survives. Results usually lead
#: with what they found, so the head is the part worth keeping.
_CONDENSED_RESULT_CHARS = 400
_BLOB_ID_RE = re.compile(
    r"blob_id\W{1,4}([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)
_CONDENSED_PREFIX = "[Earlier tool result"


@dataclass(frozen=True)
class ToolRound:
    """One completed round: the requesting message and its results' positions."""

    request: int
    results: tuple[int, ...]


def completed_tool_rounds(messages: Sequence[Any]) -> list[ToolRound]:
    """Every completed tool round, oldest first.

    A round is an assistant message's tool calls and the results answering
    them. One with any call still unanswered is pending and is never listed,
    so shrinking can never touch the round the model is waiting on.
    """
    round_of: dict[str, int] = {}
    requests: list[tuple[int, set[str]]] = []
    results: list[list[int]] = []
    for position, message in enumerate(messages):
        role = _role(message)
        if role == "assistant" and _tool_calls(message):
            ids = {_call_id(call) for call in _tool_calls(message)}
            for call_id in ids:
                round_of[call_id] = len(requests)
            requests.append((position, ids))
            results.append([])
        elif role == "tool":
            index = round_of.get(_result_call_id(message))
            if index is not None:
                results[index].append(position)
    return [
        ToolRound(request=position, results=tuple(answered))
        for (position, ids), answered in zip(requests, results, strict=True)
        if answered and {_result_call_id(messages[p]) for p in answered} >= ids
    ]


def condense_tool_rounds(
    messages: Sequence[Any], rounds: Sequence[ToolRound], *, keep_head: bool = True
) -> tuple[list[Any], int]:
    """Replace the named rounds' result text with a bounded reference.

    ``keep_head`` keeps the start of each result; without it only the
    reference remains. Positions do not change, so rounds stay valid.
    """
    condensed_messages = list(messages)
    condensed = 0
    for tool_round in rounds:
        for position in tool_round.results:
            replacement = _condensed_result(condensed_messages[position], keep_head=keep_head)
            if replacement is not None:
                condensed_messages[position] = replacement
                condensed += 1
    return condensed_messages, condensed


def drop_tool_rounds(messages: Sequence[Any], rounds: Sequence[ToolRound]) -> list[Any]:
    """Remove the named rounds whole: the request and every result with it."""
    removed = {position for tool_round in rounds for position in tool_round.results}
    removed |= {tool_round.request for tool_round in rounds}
    return [message for position, message in enumerate(messages) if position not in removed]


def _shrink_steps(older: int, limit: int) -> list[int]:
    """How many rounds to shrink at each try: older rounds first, then the rest."""
    step = max(1, older // 8)
    stops = [*range(step, older, step), older, limit]
    return [stop for stop in dict.fromkeys(stops) if 0 < stop <= limit]


def _changed_results(original: Sequence[Any], final: Sequence[Any]) -> int:
    """How many tool results were condensed or dropped."""
    kept = {
        _result_call_id(message): _content_text(message)
        for message in final
        if _role(message) == "tool"
    }
    return sum(
        1
        for message in original
        if _role(message) == "tool"
        and kept.get(_result_call_id(message)) != _content_text(message)
    )


def _condensed_result(message: Any, *, keep_head: bool = True) -> Any | None:
    """A result reduced to a reference (and its head), or ``None`` if no smaller.

    Old content is presented as what it is -- an earlier result. An offloaded
    result keeps its ``blob_id`` so ``read_tool_result``, whose scoping and
    expiry still apply, can recover it. Nothing here invites calling the tool
    again: a repeat gets a new call id, and for a mutation no receipt could
    stop it performing the effect twice.
    """
    text = _content_text(message)
    blob = _BLOB_ID_RE.search(text)
    where = (
        f'The full result is stored: read it with read_tool_result, blob_id "{blob.group(1)}".'
        if blob
        else "Its full text is no longer in this request."
    )
    if keep_head:
        if text.startswith(_CONDENSED_PREFIX) or len(text) <= _CONDENSED_RESULT_CHARS * 2:
            return None
        summary = (
            f"{_CONDENSED_PREFIX}, condensed to fit the context window. {where}]\n"
            f"{text[:_CONDENSED_RESULT_CHARS]}..."
        )
    else:
        summary = f"{_CONDENSED_PREFIX}, omitted to fit the context window. {where}]"
        if len(summary) >= len(text):
            return None
    if isinstance(message, Mapping):
        return {**message, "content": summary}
    return message.model_copy(update={"content": summary})


def _content_text(message: Any) -> str:
    content = message.get("content") if isinstance(message, Mapping) else message.content
    if isinstance(content, str):
        return content
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return text
    return str(content)


def _call_id(call: Any) -> str:
    value = call.get("id") if isinstance(call, Mapping) else getattr(call, "id", None)
    return str(value or "")


def _result_call_id(message: Any) -> str:
    if isinstance(message, Mapping):
        return str(message.get("tool_call_id") or "")
    return str(getattr(message, "tool_call_id", "") or "")


@dataclass(frozen=True)
class _HistoryGroup:
    messages: tuple[Any, ...]
    complete: bool


def _atomic_history_groups(messages: Sequence[Any]) -> list[_HistoryGroup]:
    """Group complete turns without separating tool calls from their results."""
    groups: list[_HistoryGroup] = []
    current: list[Any] = []
    waiting_for_tool_completion = False
    for message in messages:
        role = _role(message)
        if role == "memory" and not current:
            groups.append(_HistoryGroup((message,), True))
            continue
        if role == "user" and current:
            groups.append(_HistoryGroup(tuple(current), _group_is_complete(current)))
            current = []
            waiting_for_tool_completion = False
        current.append(message)
        if role == "assistant":
            if _tool_calls(message):
                waiting_for_tool_completion = True
            else:
                waiting_for_tool_completion = False
                groups.append(_HistoryGroup(tuple(current), _group_is_complete(current)))
                current = []
        elif role == "tool":
            waiting_for_tool_completion = True
    if current:
        groups.append(
            _HistoryGroup(
                tuple(current),
                _group_is_complete(current) and not waiting_for_tool_completion,
            )
        )
    return groups


def _group_is_complete(messages: Sequence[Any]) -> bool:
    return (
        bool(messages)
        and _role(messages[0]) == "user"
        and _role(messages[-1]) == "assistant"
        and not _tool_calls(messages[-1])
    )


def _role(message: Any) -> str:
    if isinstance(message, Mapping):
        role = message.get("role") or message.get("type")
    else:
        role = getattr(message, "role", None) or getattr(message, "type", None)
    role_value = getattr(role, "value", role)
    aliases = {"human": "user", "ai": "assistant"}
    normalized = str(role_value or "").lower()
    return aliases.get(normalized, normalized)


def _tool_calls(message: Any) -> Any:
    if isinstance(message, Mapping):
        return message.get("tool_calls")
    return getattr(message, "tool_calls", None)
