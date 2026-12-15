"""Resolve model-authored web grounding tokens against one turn session."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from app.core.answer_visuals import (
    ANSWER_VISUAL_MAX_ITEM_BYTES,
    ANSWER_VISUAL_MAX_PER_ANSWER,
    ResolvedEvidence,
    build_answer_visual,
)

_SEGMENT = re.compile(
    r"(?P<fence>^ {0,3}(?P<fence_mark>`{3,}|~{3,})[^\n]*\n.*?"
    r"^ {0,3}(?P=fence_mark)[ \t]*(?:\n|$))"
    r"|(?P<inline>(?P<tick>`+)[^\n]*?(?P=tick))"
    r"|(?P<indent>^(?: {4}|\t).*?$)"
    r"|(?P<visual><!--rich:visual:(?P<spec>\{.*?)(?:-->|\Z))"
    r"|(?P<token>\[\[(?P<kind>source|image):(?P<identifier>[^\]]*)\]\])",
    re.MULTILINE | re.DOTALL,
)
_MARKDOWN_LINK = re.compile(r"\[[^\]]*\]\((https?://[^)\s]+)\)")


@dataclass(frozen=True)
class GroundingResolution:
    text: str
    source_ids: tuple[str, ...]
    selected_image_ids: tuple[str, ...]
    rich_items: tuple[dict[str, Any], ...]
    warnings: tuple[dict[str, str], ...]


class GroundingParser:
    """One parser for terminal text and arbitrarily split streamed chunks."""

    def __init__(
        self,
        session: Any = None,
        *,
        max_warnings: int = 20,
        answer_visuals: bool = False,
        turn_key: str = "",
    ) -> None:
        self._session = session
        self._turn_key = turn_key
        self._answer_visuals = answer_visuals
        self._max_warnings = max(1, int(max_warnings))
        self._chunks: list[str] = []

    def feed(self, chunk: str) -> str:
        self._chunks.append(str(chunk or ""))
        return ""

    def flush(self) -> GroundingResolution:
        text = "".join(self._chunks)
        self._chunks.clear()
        return self.resolve(text)

    def resolve(self, text: str) -> GroundingResolution:
        source_ids: list[str] = []
        image_ids: list[str] = []
        rich_items: list[dict[str, Any]] = []
        warnings: list[dict[str, str]] = []
        sources = self._session.source_registry if self._session is not None else None
        evidence = (
            {
                source.source_id: ResolvedEvidence(title=source.title, url=str(source.url))
                for source in sources.records
            }
            if self._answer_visuals and sources is not None
            else {}
        )

        def warn(code: str, identifier: str) -> None:
            if len(warnings) < self._max_warnings:
                warnings.append({"code": code, "id": identifier[:64]})

        def replace(match: re.Match[str]) -> str:
            if match.group("visual") is not None:
                declaration = match.group("spec")
                if (
                    not self._answer_visuals
                    or len(declaration.encode("utf-8")) > ANSWER_VISUAL_MAX_ITEM_BYTES
                    or sum(item["type"] == "answer_visual" for item in rich_items)
                    >= ANSWER_VISUAL_MAX_PER_ANSWER
                ):
                    warn("inline_visual_unavailable", "")
                    return ""
                try:
                    item = build_answer_visual(
                        json.loads(declaration),
                        resolve_evidence=lambda ref: evidence.get(ref.id),
                        turn_key=(
                            self._session.scope.logical_turn_id
                            if self._session is not None
                            else self._turn_key
                        ),
                    )
                except ValueError:
                    warn("invalid_inline_visual", "")
                    return ""
                if any(existing["id"] == item["id"] for existing in rich_items):
                    return ""
                rich_items.append(item)
                for source_id in item["_internal"]["cited_source_ids"]:
                    if source_id not in source_ids:
                        source_ids.append(source_id)
                return f"<!--rich:{item['id']}-->"
            token = match.group("token")
            if token is None or sources is None:
                return match.group(0)
            kind = str(match.group("kind") or "")
            identifier = str(match.group("identifier") or "").strip()
            expected = r"S[1-9][0-9]*" if kind == "source" else r"I[1-9][0-9]*"
            if identifier != str(match.group("identifier") or "") or not re.fullmatch(
                expected, identifier
            ):
                warn("malformed_grounding_token", identifier)
                return ""

            if kind == "source":
                source = sources.resolve(identifier)
                if source is None:
                    warn("unknown_source_id", identifier)
                    return ""
                if identifier not in source_ids:
                    source_ids.append(identifier)
                # Numeric Markdown labels render as bare adjacent digits (e.g.
                # [1](...)[2](...) looks like "12"). A domain stays meaningful
                # independently of retrieval order and needs no reference list.
                domain = (urlsplit(str(source.url)).hostname or "source").removeprefix("www.")
                return f"([{domain}]({source.url}))"

            prepared = self._session.known_image(identifier)
            if prepared is None:
                warn("unknown_image_id", identifier)
                return ""
            if identifier in image_ids:
                return ""
            image_ids.append(identifier)
            rich_items.append(dict(prepared.rich_item))
            return f"<!--rich:{prepared.rich_item['id']}-->"

        resolved = _SEGMENT.sub(replace, str(text or ""))
        if sources is not None:
            for url in _MARKDOWN_LINK.findall(resolved):
                source = sources.resolve(url)
                source_id = str(getattr(source, "source_id", "") or "")
                if source_id and source_id not in source_ids:
                    source_ids.append(source_id)
        return GroundingResolution(
            text=resolved,
            source_ids=tuple(source_ids),
            selected_image_ids=tuple(image_ids),
            rich_items=tuple(rich_items),
            warnings=tuple(warnings),
        )


__all__ = ["GroundingParser", "GroundingResolution"]
