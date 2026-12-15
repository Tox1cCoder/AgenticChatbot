"""Structural admission limits; search count remains model-driven."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .contracts import ResearchMode, VisualIntent, image_capacity, source_capacity

_EXPLICIT_WEB_REQUEST = re.compile(
    r"\b(?:browse (?:the web|online)|search (?:the )?web|web search|look (?:it |this )?up|"
    r"check online|find (?:the )?latest|what(?:'s| is) the latest|tra cứu trực tuyến)\b",
    re.IGNORECASE,
)
_FRESH_FACT = (
    r"(?:news|weather|forecast|prices?|status|schedules?|laws?|regulations?|"
    r"standards?|(?:software )?versions?|release notes|exchange rates?|"
    r"prime ministers?|presidents?|governors?|mayors?)"
)
_CURRENT_FACT_REQUEST = re.compile(
    rf"\b(?:latest|current|today's|live|up-to-date)\s+(?:[\w-]+\s+){{0,2}}{_FRESH_FACT}\b"
    rf"|\b{_FRESH_FACT}\b(?:\s+[\w-]+){{0,4}}\s+(?:today|right now|this week)\b",
    re.IGNORECASE,
)
_PUBLIC_URL = re.compile(
    r"^\s*https?://[^\s]+\s*$|"
    r"\b(?:open|read|review|summarize|inspect|check|visit|go to|look at)\b[^\n]{0,100}https?://",
    re.IGNORECASE,
)
_LIVE_LOOKUP = re.compile(
    r"(?:^\s*(?:weather|forecast)\s+(?:in|for|at)\b|"
    r"\b(?:what(?:'s| is)|how(?:'s| is))\s+the\s+(?:weather|forecast)\b|"
    r"\bwho(?:'s| is)\s+the\s+(?:prime minister|president|governor|mayor)\s+of\b)",
    re.IGNORECASE,
)
_THAI_WEB_REQUEST = re.compile(
    r"(?:ค้นหา|ค้น|เสิร์ช)(?:ข้อมูล)?(?:บน|จาก)?(?:เว็บ|ออนไลน์)|"
    r"(?:สภาพอากาศ|พยากรณ์อากาศ)[^\n]{0,30}(?:วันนี้|พรุ่งนี้|ตอนนี้)"
)
_VIETNAMESE_WEB_REQUEST = re.compile(
    r"\b(?:tìm kiếm|tra cứu|tìm|kiểm tra)\s+(?:(?:thông tin|trực tiếp)\s+)?"
    r"(?:trên (?:web|mạng|internet)|giá (?:vàng|xăng)|tỷ giá|lãi suất|thời tiết|tin tức)\b",
    re.IGNORECASE,
)


def is_vietnamese_web_request(message: str) -> bool:
    return bool(_VIETNAMESE_WEB_REQUEST.search(message))


def enforce_web_requirement(decision: object, message: str):
    """Prevent an explicit web request from being downgraded by a router."""

    # Vietnamese text arrives composed or decomposed depending on the input
    # method; the patterns are written composed.
    text = unicodedata.normalize("NFC", message or "")
    requires_web = bool(
        _EXPLICIT_WEB_REQUEST.search(text)
        or _CURRENT_FACT_REQUEST.search(text)
        or _LIVE_LOOKUP.search(text)
        or _THAI_WEB_REQUEST.search(text)
        or is_vietnamese_web_request(text)
        or _PUBLIC_URL.search(text)
    )
    if bool(getattr(decision, "requires_web", False)) or not requires_web:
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


__all__ = ["ResearchLimits", "enforce_web_requirement", "is_vietnamese_web_request"]
