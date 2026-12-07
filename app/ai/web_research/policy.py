"""Structural admission limits; search count remains model-driven."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import ResearchMode, VisualIntent, image_capacity, source_capacity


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


__all__ = ["ResearchLimits"]
