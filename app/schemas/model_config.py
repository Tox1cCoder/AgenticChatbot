"""Provider/model selection schemas shared by saved settings and per-message requests."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.core.runtime_modeling import ALL_AGENTS_KEY
from app.utils.case_conversion import to_camel_case as to_camel

# Agents a per-message request may address, besides ``all``. Runtime-only keys
# (router, canvas, image_generator) are included: ``all`` already reaches them,
# so naming one directly is no new capability.
MESSAGE_MODEL_AGENT_KEYS = (
    "router",
    "chat",
    "rag",
    "search",
    "planning",
    "canvas",
    "image_generator",
)


class AgentModelConfigPatch(BaseModel):
    """One agent's provider/model selection; unset fields keep their saved value."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    provider: str | None = Field(
        default=None,
        description="Provider to use for this agent",
        pattern="^(gemini|openai)$",
    )
    model: str | None = Field(
        default=None,
        description="Model identifier (provider-specific)",
    )
    temperature: float | None = Field(
        default=None,
        description="Sampling temperature",
    )
    allow_custom_model: bool | None = Field(
        default=None,
        description="Allow saving a non-catalog custom model identifier for this agent",
    )
    reasoning_effort: str | None = Field(
        default=None,
        description="Exact provider-native reasoning value, or null for Provider default",
        max_length=32,
    )


class MessageModelEntry(AgentModelConfigPatch):
    """A per-message entry: the saved-settings schema, with unknown fields refused."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


_ENTRY_FIELD_NAMES = frozenset(
    name
    for field_name, info in AgentModelConfigPatch.model_fields.items()
    for name in (field_name, info.alias)
    if name
)
_MAP_KEYS = frozenset({ALL_AGENTS_KEY, *MESSAGE_MODEL_AGENT_KEYS})


def normalize_message_model_request(value: Any) -> dict[str, Any] | None:
    """Return a per-message model request in its one shape: ``{agent_or_all: entry}``.

    A flat entry (``{"provider": ..., "model": ...}``) becomes ``{"all": entry}``.
    A per-agent map is kept, with each entry validated by the same schema the
    saved settings use. An explicit null agent entry is preserved: it means
    "use the saved or deployment setting for this agent". Mixing entry fields
    with agent keys is rejected, because neither reading of it is safe.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("modelConfig must be an object")
    if not value:
        return None

    keys = set(value)
    entry_keys = keys & _ENTRY_FIELD_NAMES
    map_keys = keys & _MAP_KEYS
    unknown = keys - _ENTRY_FIELD_NAMES - _MAP_KEYS
    if entry_keys and map_keys:
        raise ValueError(
            "modelConfig mixes provider/model fields with agent keys; send either "
            "one entry or a map of agent keys"
        )
    if unknown:
        raise ValueError(f"modelConfig has unknown keys: {', '.join(sorted(unknown))}")

    if entry_keys:
        value = {ALL_AGENTS_KEY: value}

    normalized: dict[str, Any] = {}
    for key, entry in value.items():
        if entry is None:
            normalized[key] = None
            continue
        patch = MessageModelEntry.model_validate(entry)
        normalized[key] = patch.model_dump(exclude_unset=True)
    return normalized
