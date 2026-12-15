"""Centralized response messages and helper functions."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from . import answer_visuals
from .config import settings
from .rich_response import (
    RICH_ITEMS_VERSION,
    RichDisplayPolicy,
    RichItemType,
    is_admitted_candidate,
    merge_rich_item_candidates,
    parse_inline_rich_references,
    validate_public_rich_item,
    validate_rich_references,
)

if TYPE_CHECKING:
    from ..schemas.workflow import WorkflowResponse

_logger = logging.getLogger(__name__)
_WIDGET_TOOLS = {"widget_create", "widget_update", "widget_get_state"}


# === Response Fallback Messages ===
NO_RESPONSE_GENERATED = "No response generated"

# === Error Messages ===
ERROR_NO_RESPONSE = "Error: No response generated"
REPLY_ONLY_CONFLICT_MESSAGE = (
    "This request needs Automatic mode. Switch to Automatic and resend it."
)
ERROR_RESPONSE_AFTER_RESUME = "Error: No response after resuming"

# === General Errors ===
UNKNOWN_ERROR = "Unknown error"

#: Display copy for typed workflow failures a user can act on.
_WORKFLOW_ERROR_DISPLAY_TEXT = {
    "routing_timeout": "The request took too long to route. Try again.",
    "routing_provider_unavailable": "The routing model is unavailable. Try again.",
    "routing_invalid_output": "The routing model couldn't classify this request. Try again.",
    "routing_target_unavailable": "The agent selected for this request is unavailable. Try again.",
    "response_mode_conflict": (
        "This request needs tools or another specialist. "
        "Switch to Automatic and send it again."
    ),
    "web_evidence_unavailable": "I couldn't verify this answer with a web source. Try again.",
}


def _extract_metadata_message(metadata: dict[str, Any] | None) -> str:
    """Derive displayable content from message metadata when body text is empty."""
    if not isinstance(metadata, dict):
        return ""

    for key in ("error", "message"):
        value = metadata.get(key)
        if isinstance(value, str):
            trimmed = value.strip()
            if trimmed:
                return trimmed

    interrupt_payload = metadata.get("interrupt")
    if isinstance(interrupt_payload, dict):
        interrupt_metadata = interrupt_payload.get("metadata")
        if isinstance(interrupt_metadata, dict):
            for key in ("message", "reason"):
                value = interrupt_metadata.get(key)
                if isinstance(value, str):
                    trimmed = value.strip()
                    if trimmed:
                        return trimmed

    return ""


def extract_response_content(
    response: WorkflowResponse | None,
    fallback: str = NO_RESPONSE_GENERATED,
) -> str:
    """Extract content from a service-owned workflow response with fallback."""
    if response and response.message:
        metadata: dict[str, Any] = {}
        if isinstance(getattr(response, "metadata", None), dict):
            metadata.update(response.metadata)
        if isinstance(getattr(response.message, "metadata", None), dict):
            metadata.update(response.message.metadata)

        content = normalize_message_content(response.message.content, metadata)
        if content:
            return content

    if response and response.error:
        code = response.error.get("code") if isinstance(response.error, dict) else None
        if code in _WORKFLOW_ERROR_DISPLAY_TEXT:
            return _WORKFLOW_ERROR_DISPLAY_TEXT[code]
        error_text = str(response.error).strip()
        if error_text:
            return error_text

    return fallback


def normalize_message_content(
    content: str | None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Normalize message content without injecting placeholder text."""
    if isinstance(content, str):
        trimmed = content.strip()
        if trimmed:
            return trimmed
    elif content is not None:
        rendered = str(content).strip()
        if rendered:
            return rendered

    return _extract_metadata_message(metadata)


def extract_live_widgets_from_artifacts(
    tool_artifacts: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Derive ``live_widgets`` metadata from widget tool artifacts.

    Scans tool artifacts for successful ``widget_create`` / ``widget_update``
    results and extracts the minimal metadata the frontend needs to mount
    each widget.
    """
    if not tool_artifacts:
        return []

    widgets_by_id: dict[str, dict[str, Any]] = {}

    for artifact in tool_artifacts:
        tool_name = artifact.get("tool") or artifact.get("tool_name")
        if tool_name not in _WIDGET_TOOLS:
            continue
        status = str(artifact.get("status") or "").strip().lower()
        if status in {"error", "failed", "rejected"}:
            continue
        if artifact.get("error"):
            continue
        raw_output = artifact.get("output")
        if raw_output in (None, ""):
            raw_output = artifact.get("tool_output")
        if raw_output in (None, ""):
            raw_output = artifact.get("result")
        if raw_output in (None, ""):
            continue

        try:
            parsed = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
        except (json.JSONDecodeError, TypeError):
            continue

        if not isinstance(parsed, dict):
            continue

        widget_id = parsed.get("widget_id")
        if not widget_id:
            continue

        widgets_by_id[str(widget_id)] = {
            "widget_id": widget_id,
            "session_id": parsed.get("session_id", ""),
            "title": parsed.get("title"),
            "status": parsed.get("status", "active"),
            "version": parsed.get("version", 1),
            "connection_endpoint": f"/widgets/{widget_id}/connection",
        }

    return list(widgets_by_id.values())


# ---------------------------------------------------------------------------
# Rich items finalization
# ---------------------------------------------------------------------------


def _widget_rich_item_from_live_widget(widget: dict[str, Any]) -> dict[str, Any]:
    """Build a public ``live_widget`` rich-item record from a live-widget entry."""
    widget_id = widget.get("widget_id")
    return {
        "id": f"widget:{widget_id}",
        "type": RichItemType.live_widget.value,
        "source": "widget_tool",
        "display_policy": RichDisplayPolicy.inline_or_append.value,
        "title": widget.get("title"),
        "payload": {
            "widget_id": widget_id,
            "session_id": widget.get("session_id", ""),
            "status": widget.get("status", "active"),
            "version": widget.get("version", 1),
            "connection_endpoint": widget.get(
                "connection_endpoint", f"/widgets/{widget_id}/connection"
            ),
        },
    }


def _is_image_candidate(candidate: dict[str, Any]) -> bool:
    """Both image shapes obey selected-only persistence.

    ``image_group`` must be included: it is an image candidate that happens to
    carry several cells, so omitting it lets an unplaced group persist, register
    protected references for cells nobody will see, and leak into public image
    projections.
    """
    return candidate.get("type") in {
        RichItemType.image.value,
        RichItemType.image_group.value,
    }


def _candidate_id(candidate: dict[str, Any]) -> str | None:
    value = candidate.get("id")
    return value if isinstance(value, str) and value else None


def _normalize_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Shallow-copy a candidate descriptor so finalized output is independent of
    the workflow-internal mutable list."""
    out = {key: value for key, value in candidate.items() if key not in {"_internal"}}
    # Drop temporary fields that should never reach the persisted registry.
    return out


def _canvas_rich_item_from_artifact(artifact: Any) -> dict[str, Any] | None:
    """Build a public ``canvas_artifact`` rich item from legacy canvas metadata.

    The legacy ``metadata["canvas_artifact"]`` field stays persisted for the
    Streamlit path; this promotion is what makes CanvasAgent output visible to
    AI SDK clients, whose wire projection scrubs the legacy field.
    """
    if not isinstance(artifact, dict):
        return None
    content = artifact.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    title = artifact.get("title")
    title = title if isinstance(title, str) and title.strip() else "Canvas"
    language = artifact.get("language")
    language = language if isinstance(language, str) and language.strip() else "html"
    payload: dict[str, Any] = {
        "language": language,
        "title": title,
        "content": content,
    }
    revision = artifact.get("revision")
    if isinstance(revision, int) and revision > 0:
        payload["revision"] = revision
    operation = artifact.get("operation")
    if operation in {"create", "update"}:
        payload["operation"] = operation

    return {
        "id": "canvas:main",
        "type": RichItemType.canvas_artifact.value,
        "display_policy": RichDisplayPolicy.inline_or_append.value,
        "title": title,
        "payload": payload,
    }


class _AnswerVisualBudget:
    """Per-answer count and byte ceilings for static answer visuals.

    Limits are read at call time so one answer is judged by one setting.
    """

    def __init__(self) -> None:
        self.count = 0
        self.total_bytes = 0

    def admit(self, item: dict[str, Any]) -> bool:
        if item.get("type") != RichItemType.answer_visual.value:
            return True
        size = len(json.dumps(item, ensure_ascii=False).encode())
        if (
            self.count >= answer_visuals.ANSWER_VISUAL_MAX_PER_ANSWER
            or self.total_bytes + size > answer_visuals.ANSWER_VISUAL_MAX_TOTAL_BYTES
        ):
            return False
        self.count += 1
        self.total_bytes += size
        return True


def _finalize_rich_items(
    *,
    content: str,
    candidates: list[dict[str, Any]],
    widget_items: list[dict[str, Any]],
    canvas_item: dict[str, Any] | None = None,
    conflicting_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Resolve the final ``rich_items`` registry and validation warnings.

    Args:
        content: The final assistant markdown.
        candidates: Transient ``_rich_item_candidates`` descriptors gathered
            during execution (already type-tagged dicts).
        widget_items: Public ``live_widget`` rich items derived from existing
            tool artifacts.
        canvas_item: Public ``canvas_artifact`` rich item derived from the
            legacy canvas metadata, when the response produced one.
        conflicting_ids: Ids an earlier merge already dropped because two
            sources supplied different records for them.

    Returns:
        A tuple ``(rich_items, warnings)`` where ``rich_items`` is the
        finalized public registry and ``warnings`` is the validation log.
    """
    referenced = parse_inline_rich_references(content)
    referenced_set = set(referenced)

    rich_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    warnings: list[dict[str, str]] = []

    def validated_public_item(item: dict[str, Any]) -> dict[str, Any] | None:
        item_id = str(item.get("id") or "")
        try:
            validated = validate_public_rich_item(
                item,
                selected_image_max_bytes=settings.rich_item_selected_image_max_bytes,
            )
        except Exception:
            warnings.append({"code": "invalid_rich_item", "id": item_id})
            return None
        return validated.model_dump(mode="json", exclude_none=True)

    # Widgets and canvas artifacts always persist (they are inline_or_append).
    always_persisted = list(widget_items)
    if canvas_item is not None:
        always_persisted.append(canvas_item)
    for item in always_persisted:
        item_id = item.get("id")
        if not item_id or item_id in seen_ids:
            continue
        public_item = validated_public_item(item)
        if public_item is None:
            continue
        rich_items.append(public_item)
        seen_ids.add(item_id)

    merged_candidates, conflicts = merge_rich_item_candidates(candidates)
    for conflict_id in [*(conflicting_ids or []), *conflicts]:
        warning = {"code": "conflicting_rich_item", "id": conflict_id}
        if warning not in warnings:
            warnings.append(warning)

    visual_budget = _AnswerVisualBudget()
    for candidate in merged_candidates:
        cand_id = _candidate_id(candidate)
        if cand_id is None or cand_id in seen_ids:
            continue
        if not is_admitted_candidate(candidate, referenced_set):
            continue
        public_candidate = validated_public_item(_normalize_candidate(candidate))
        if public_candidate is None:
            continue
        if not visual_budget.admit(public_candidate):
            warnings.append({"code": "answer_visual_limit", "id": cand_id})
            continue
        rich_items.append(public_candidate)
        seen_ids.add(cand_id)

    warnings.extend(validate_rich_references(content, rich_items))
    return rich_items, warnings


def _image_locator(payload: dict[str, Any]) -> str | None:
    """Return a stable locator (URL or short data digest) for an image record."""
    if not isinstance(payload, dict):
        return None
    url = payload.get("url") or payload.get("source_url")
    if isinstance(url, str) and url:
        return f"url::{url}"
    data = payload.get("data") or payload.get("b64_data")
    if isinstance(data, str) and data:
        return f"data::{data[:64]}"
    return None


def _payload_image_locators(payload: Any) -> set[str]:
    """Locators for an image payload and, for an ``image_group``, each cell."""
    locators: set[str] = set()
    locator = _image_locator(payload)
    if locator:
        locators.add(locator)
    cells = payload.get("items") if isinstance(payload, dict) else None
    if isinstance(cells, list):
        for cell in cells:
            cell_locator = _image_locator(cell) if isinstance(cell, dict) else None
            if cell_locator:
                locators.add(cell_locator)
    return locators


def _candidate_image_keys(candidates: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Return the ids and locators of every typed image candidate."""
    candidate_ids: set[str] = set()
    candidate_locators: set[str] = set()
    for candidate in candidates:
        if not _is_image_candidate(candidate):
            continue
        candidate_id = candidate.get("id")
        if isinstance(candidate_id, str) and candidate_id:
            candidate_ids.add(candidate_id)
        candidate_locators |= _payload_image_locators(candidate.get("payload") or {})
    return candidate_ids, candidate_locators


def _matches_candidate_image(
    image: Any, candidate_ids: set[str], candidate_locators: set[str]
) -> bool:
    if not isinstance(image, dict):
        return False
    candidate_id = image.get("rich_item_id") or image.get("id")
    if isinstance(candidate_id, str) and candidate_id in candidate_ids:
        return True
    locator = _image_locator(image)
    return bool(locator and locator in candidate_locators)


def _strip_rich_candidate_images_from_metadata_images(
    metadata: dict[str, Any],
    *,
    candidates: list[dict[str, Any]],
) -> None:
    """Keep typed rich images out of the legacy ``metadata["images"]`` gallery.

    Every typed candidate renders through ``rich_items`` when selected. Matching
    all candidate ids and cell locators avoids both selected duplicates and
    unselected leaks while leaving unrelated generated or user-owned entries.
    """
    images = metadata.get("images")
    if not isinstance(images, list) or not images:
        return

    candidate_ids, candidate_locators = _candidate_image_keys(candidates)
    kept = [
        image
        for image in images
        if not _matches_candidate_image(image, candidate_ids, candidate_locators)
    ]
    if kept:
        metadata["images"] = kept
    else:
        metadata.pop("images", None)


def _reuse_stored_ref(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Promote an early-persisted ``stored_ref`` descriptor to a reference entry.

    When an image was already persisted during generation, it carries a
    ``stored_ref`` descriptor. Terminal persistence reuses it verbatim instead of
    decoding and writing the bytes a second time, dropping the transient
    ``stored_ref`` and any inline bytes so the persisted entry is a clean
    reference."""
    stored = entry.get("stored_ref")
    if not isinstance(stored, dict):
        return None
    image_id = stored.get("image_id")
    url = stored.get("url")
    if not image_id or not url:
        return None
    merged = {
        key: value for key, value in entry.items() if key not in ("data", "b64_data", "stored_ref")
    }
    merged["image_id"] = image_id
    merged["url"] = url
    merged.setdefault("mime", stored.get("mime") or entry.get("mime"))
    return merged


def externalize_metadata_images(
    images: list[dict[str, Any]] | None,
    *,
    store: Any,
) -> list[dict[str, Any]] | None:
    """Replace inline base64 in ``metadata["images"]`` entries with storage
    references. ``store`` is a callable ``(*, mime, data_b64, name) -> ref``.
    Entries already carrying a ``stored_ref`` descriptor (persisted early during
    generation) reuse that reference without re-storing. Entries already carrying
    a ``url`` (or no inline bytes) are left untouched. A store failure keeps the
    original inline entry so the image is never lost."""
    if images is None:
        return None
    if not images:
        return list(images)
    out: list[dict[str, Any]] = []
    for entry in images:
        if not isinstance(entry, dict):
            continue
        reused = _reuse_stored_ref(entry)
        if reused is not None:
            out.append(reused)  # early-persisted — reuse descriptor, no re-store
            continue
        if store is None:
            out.append(entry)
            continue
        inline_b64 = entry.get("data") or entry.get("b64_data")
        if not inline_b64:
            out.append(entry)  # remote url or already a reference
            continue
        try:
            ref = store(
                mime=entry.get("mime") or entry.get("mime_type") or "image/png",
                data_b64=inline_b64,
                name=entry.get("name") or "image",
            )
        except Exception:
            _logger.warning(
                "Generated image externalization failed; keeping inline entry "
                "code=chat_image_store_failed"
            )
            out.append(entry)
            continue
        merged = {k: v for k, v in entry.items() if k not in ("data", "b64_data")}
        merged["image_id"] = ref["image_id"]
        merged["url"] = ref["url"]
        merged.setdefault("mime", ref.get("mime"))
        out.append(merged)
    return out


def build_bot_metadata(
    response: WorkflowResponse | None,
    persona: str | None = None,
) -> dict[str, Any]:
    """Build standard bot response metadata from a workflow response.

    For workflows that produced rich-item candidates, this also materializes
    the public ``rich_items`` registry, attaches ``rich_items_version``, and
    records validation warnings.
    """
    metadata: dict[str, Any] = {}

    if response and response.metadata:
        metadata = dict(response.metadata)

    if persona:
        metadata.setdefault("persona_used", persona)

    _merge_response_tool_artifacts(metadata, response)

    if response and response.metadata and "images" in response.metadata:
        metadata["images"] = response.metadata["images"]

    # Derive live_widgets from widget tool artifacts.
    live_widgets = extract_live_widgets_from_artifacts(metadata.get("tool_artifacts"))
    if live_widgets:
        metadata["live_widgets"] = live_widgets

    _drop_redundant_agent_fields(metadata)

    if not getattr(settings, "inline_rich_response_enabled", False):
        # Keep legacy attachment/widget metadata readable while rollout is
        # disabled, but never persist the internal candidate handoff field.
        metadata.pop("_rich_item_candidates", None)
        metadata.pop("_rich_item_conflicts", None)
        metadata.pop("_inline_rich_response_v1", None)
        metadata.pop("_presented_rich_image_ids", None)
        return metadata

    _attach_rich_items(metadata, response, live_widgets)
    return metadata


def _merge_response_tool_artifacts(
    metadata: dict[str, Any], response: WorkflowResponse | None
) -> None:
    if not (response and response.tool_artifacts):
        return
    existing_artifacts = metadata.get("tool_artifacts")
    if isinstance(existing_artifacts, list):
        merged_artifacts = list(existing_artifacts)
        for artifact in response.tool_artifacts:
            if artifact not in merged_artifacts:
                merged_artifacts.append(artifact)
        metadata["tool_artifacts"] = merged_artifacts
    else:
        metadata["tool_artifacts"] = list(response.tool_artifacts)


def _drop_redundant_agent_fields(metadata: dict[str, Any]) -> None:
    # Prefer the canonical ``agent`` field. Once it exists, drop the redundant
    # custom-agent compatibility fields so persisted messages carry one shape.
    # ``custom_agent_warnings`` is intentionally preserved (still useful when
    # selected client tools or skills are unavailable).
    if "agent" in metadata:
        for redundant_key in (
            "runtime_agent_id",
            "custom_agent_id",
            "custom_agent_name",
        ):
            metadata.pop(redundant_key, None)


def _pop_rich_item_candidates(
    metadata: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Consume the workflow-internal rich-item handoff fields.

    The transient ``_rich_item_candidates`` field is the workflow-internal
    handoff. It is consumed and removed here; it must never appear in the
    persisted assistant metadata. Returns the candidates, the ids an earlier
    merge dropped as conflicting, and whether the response declared itself
    inline-rich capable.
    """
    raw_candidates = metadata.pop("_rich_item_candidates", None)
    raw_conflicts = metadata.pop("_rich_item_conflicts", None)
    capable_response = bool(metadata.pop("_inline_rich_response_v1", False))
    metadata.pop("_presented_rich_image_ids", None)
    candidates: list[dict[str, Any]] = []
    if isinstance(raw_candidates, list):
        candidates = [c for c in raw_candidates if isinstance(c, dict)]
    conflicts: list[str] = []
    if isinstance(raw_conflicts, list):
        conflicts = [str(item_id) for item_id in raw_conflicts if item_id]
    return candidates, conflicts, capable_response


def _response_text(response: WorkflowResponse | None) -> str:
    message_obj = getattr(response, "message", None) if response is not None else None
    message_content = getattr(message_obj, "content", None) if message_obj is not None else None
    return message_content if isinstance(message_content, str) else ""


def _attach_rich_items(
    metadata: dict[str, Any],
    response: WorkflowResponse | None,
    live_widgets: list[dict[str, Any]],
) -> None:
    """Materialize ``rich_items`` and its warnings when the response has rich activity."""
    candidates, conflicts, capable_response = _pop_rich_item_candidates(metadata)

    widget_items = [_widget_rich_item_from_live_widget(widget) for widget in (live_widgets or [])]
    canvas_item = _canvas_rich_item_from_artifact(metadata.get("canvas_artifact"))

    # Only opt the message into the v1 contract when there is actual rich-item
    # activity. Legacy messages with neither markers nor candidates retain the
    # pre-feature shape so existing readers continue to function.
    content = _response_text(response)
    has_markers = bool(parse_inline_rich_references(content))
    has_v1_signal = (
        bool(candidates)
        or bool(conflicts)
        or has_markers
        or (capable_response and bool(widget_items or canvas_item))
    )

    if not has_v1_signal:
        return

    rich_items, warnings = _finalize_rich_items(
        content=content,
        candidates=candidates,
        widget_items=widget_items,
        canvas_item=canvas_item,
        conflicting_ids=conflicts,
    )

    metadata["rich_items_version"] = RICH_ITEMS_VERSION
    metadata["rich_items"] = rich_items
    metadata["rich_reference_warnings"] = warnings

    # Typed v1 images render exclusively through ``rich_items``. Strip their
    # legacy-gallery duplicates whether or not the model referenced them.
    _strip_rich_candidate_images_from_metadata_images(
        metadata,
        candidates=candidates,
    )
