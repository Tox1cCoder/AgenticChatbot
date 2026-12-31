"""Brave's HTTP side, for tests of everything that searches images through it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from app.ai.web_research.providers import BraveImageSearchProvider

FIXTURES = Path(__file__).parent / "fixtures" / "web_research"
KEY = "brave-test-key"


def recorded(name: str) -> dict[str, Any]:
    """One of the stored answers."""
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def answer(*results: dict[str, Any]) -> dict[str, Any]:
    return {"type": "images", "query": {"original": "q"}, "results": list(results)}


def result(**overrides: Any) -> dict[str, Any]:
    """One image result, in the shape Brave sends."""
    return {
        "type": "image_result",
        "title": "One",
        "url": "https://t1.gg/en/news/one",
        "source": "t1.gg",
        "meta_url": {"hostname": "t1.gg"},
        "confidence": "high",
        "thumbnail": {
            "src": "https://imgs.search.brave.com/thumb/ELIDED",
            "width": 500,
            "height": 281,
        },
        "properties": {"url": "https://cdn.t1.gg/one.jpg", "width": 1200, "height": 675},
        **overrides,
    }


class Brave:
    """Answers with the replies in order, the last one again and again, and keeps what
    was asked. A reply is a body, a whole response, or an error to raise."""

    def __init__(self, *replies: Any) -> None:
        self.replies = replies or (answer(),)
        self.asked: list[httpx.Request] = []

    def provider(self, **options: Any) -> BraveImageSearchProvider:
        return BraveImageSearchProvider(
            KEY, transport=httpx.MockTransport(self._answer), **options
        )

    @property
    def calls(self) -> list[dict[str, str]]:
        return [dict(request.url.params) for request in self.asked]

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request)
        reply = self.replies[min(len(self.asked), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply)
