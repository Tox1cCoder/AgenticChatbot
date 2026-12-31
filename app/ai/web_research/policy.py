"""Structural admission limits; search count remains model-driven."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .contracts import ResearchMode, VisualIntent, image_capacity, source_capacity
from .source_registry import canonicalize_public_url

_BARE_URL = re.compile(r"\s*https?://\S+\s*", re.IGNORECASE)


def bare_public_url(message: str) -> str | None:
    """The page a message consists of, when it is a link the web tools may open."""
    return canonicalize_public_url(message) if _BARE_URL.fullmatch(message or "") else None


def enforce_web_requirement(decision: object, message: str):
    """Require the web for a message that is nothing but a link.

    Worded requests are left to the model, which reads every language. A list
    of phrases here would route the languages it covers differently from the
    rest.
    """
    if bool(getattr(decision, "requires_web", False)) or not _BARE_URL.fullmatch(message or ""):
        return decision
    mode = getattr(decision, "research_mode", "none")
    return decision.model_copy(
        update={"requires_web": True, "research_mode": mode if mode != "none" else "quick"}
    )


@dataclass(frozen=True)
class ResearchLimits:
    #: Maximum text results requested in one search.
    max_sources: int
    max_page_opens: int
    max_model_images: int
    #: Stable citation records accumulated across distinct searches.
    max_total_text_sources: int = 64

    @classmethod
    def for_mode(
        cls,
        mode: ResearchMode,
        *,
        visual_intent: VisualIntent = "none",
    ) -> ResearchLimits:
        page_opens = {"none": 0, "quick": 2, "agentic": 4}[mode]
        return cls(
            max_sources=source_capacity(mode, "none"),
            max_page_opens=page_opens,
            max_model_images=image_capacity(mode, visual_intent),
            max_total_text_sources=0 if mode == "none" else 64,
        )


__all__ = ["ResearchLimits", "bare_public_url", "enforce_web_requirement"]
