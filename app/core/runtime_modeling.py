from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

# The shared entry of a per-message model request. Every other key of a
# request map names one agent.
ALL_AGENTS_KEY = "all"

# Keys of one provider/model entry. A request whose keys include any of these
# is a single entry (a custom agent's own definition), not a per-agent map.
MODEL_ENTRY_KEYS = frozenset(
    {
        "provider",
        "provider_type",
        "model",
        "temperature",
        "allow_custom_model",
        "reasoning_effort",
    }
)


def select_request_override(
    model_request: Mapping[str, Any] | None, agent_key: str
) -> Mapping[str, Any] | None:
    """Pick ``agent_key``'s entry from a per-message model request.

    Precedence is agent entry, then ``all``. An agent entry that is present but
    null means "no override for this agent": it falls through to the saved
    preference and deployment setting, not to ``all``. A single entry (one that
    carries provider/model keys itself) is returned unchanged; that is how a
    custom agent's own definition reaches the resolver.
    """
    if not isinstance(model_request, Mapping) or not model_request:
        return None
    if MODEL_ENTRY_KEYS.intersection(model_request):
        return model_request
    if agent_key in model_request:
        entry = model_request[agent_key]
        return entry if isinstance(entry, Mapping) and entry else None
    entry = model_request.get(ALL_AGENTS_KEY)
    return entry if isinstance(entry, Mapping) and entry else None


@dataclass
class RuntimeFallbackConfig:
    provider: str
    model: str
    temperature: float
    api_key: str
    key_source: str
    capabilities: dict[str, bool] = field(default_factory=dict)
    reasoning_effort: str | None = None
    context_window: dict[str, Any] | None = None


@dataclass
class ResolvedRuntimeModelConfig:
    agent_key: str
    provider: str
    model: str
    temperature: float
    api_key: str | None
    key_source: str
    source: str
    warnings: list[str] = field(default_factory=list)
    is_custom_model: bool = False
    capabilities: dict[str, bool] = field(default_factory=dict)
    provider_fallback: dict[str, Any] | None = None
    fallback_config: RuntimeFallbackConfig | None = None
    reasoning_effort: str | None = None
    context_window: dict[str, Any] | None = None


class StrictRuntimeResolutionError(RuntimeError):
    """Raised when strict runtime resolution cannot honor the request.

    Strict resolution (``allow_provider_fallback=False``) never substitutes a
    provider, model, or credential. Callers translate ``reason`` into their own
    typed error; they never parse the message text.
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail
