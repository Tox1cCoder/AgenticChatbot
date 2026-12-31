"""Thin provider adapters for canonical web research."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx
from tavily import AsyncTavilyClient
from tavily import errors as tavily_errors

from app.ai.tool_result_rendering import provider_result_text
from app.ai.web_query_contract import (
    NormalizedWebSearch,
    bare_host,
    host_matches,
    tavily_search_args,
)

from .contracts import (
    PageOpenFailure,
    PageOpenResult,
    ProviderImageCandidate,
    ProviderSource,
    ResearchRequest,
)
from .source_registry import canonicalize_public_url

logger = logging.getLogger(__name__)

_UNSAFE_CODE_CHARS = re.compile(r"[^a-z0-9_]+")
_RETRYABLE_CODES = frozenset(
    {
        "rate_limit",
        "rate_limited",
        "server_error",
        "timeout",
        "transport",
        "transport_error",
        "upstream",
    }
)


class ProviderFailure(RuntimeError):
    def __init__(
        self, code: str, *, provider: str, retryable: bool, retry_after_seconds: int | None = None
    ) -> None:
        self.code = code
        self.provider = provider
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds
        super().__init__(code)


#: One search. A slow one gives the turn's other sources a chance.
_TAVILY_SEARCH_SECONDS = 10


class TextSearchProvider(Protocol):
    name: str
    health_key: str

    async def search(
        self, request: NormalizedWebSearch, *, query_index: int
    ) -> tuple[ProviderSource, ...]: ...


class ImageSearchProvider(Protocol):
    name: str
    health_key: str

    async def search(self, request: ResearchRequest) -> tuple[ProviderImageCandidate, ...]: ...


class PageOpenProvider(Protocol):
    name: str
    health_key: str

    async def open(
        self, urls: Sequence[str], question: str, *, query_index: int
    ) -> PageOpenResult: ...


class ProviderResolver:
    """Configured provider order, with no runtime service lookup."""

    def __init__(
        self,
        *,
        text: Sequence[TextSearchProvider] = (),
        images: Sequence[ImageSearchProvider] = (),
        openers: Sequence[PageOpenProvider] = (),
    ) -> None:
        self.text = tuple(text)
        self.images = tuple(images)
        self.openers = tuple(openers)


def _datetime(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


async def _payload(tool: Any, args: dict[str, Any], *, provider: str) -> dict[str, Any]:
    try:
        result = await tool.ainvoke(args)
    except Exception as exc:
        raise ProviderFailure("transport_error", provider=provider, retryable=True) from exc
    text = provider_result_text(result, tool_name=provider)
    try:
        payload = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ProviderFailure("invalid_response", provider=provider, retryable=False) from exc
    if not isinstance(payload, dict):
        raise ProviderFailure("invalid_response", provider=provider, retryable=False)
    error = payload.get("error")
    if error:
        raw_code = str(payload.get("error_type") or "provider_error").strip().lower()
        # ResearchFailure.code is ``^[a-z0-9_]+$``; an unfiltered code would
        # raise a ValidationError out of the chain instead of a bounded failure.
        code = _UNSAFE_CODE_CHARS.sub("_", raw_code).strip("_")[:64] or "provider_error"
        # Both bundled servers state ``retryable`` explicitly, in a vocabulary
        # (``rate_limit``, ``upstream``, ``transport``) that differs from any
        # fixed code list; the declared flag is the authoritative signal.
        declared = payload.get("retryable")
        retryable = declared if isinstance(declared, bool) else code in _RETRYABLE_CODES
        reset = payload.get("retry_after_seconds")
        raise ProviderFailure(
            code,
            provider=provider,
            retryable=retryable,
            retry_after_seconds=reset if type(reset) is int and reset >= 0 else None,
        )
    return payload


#: How the Tavily SDK reports a refusal, as (code, whether asking again can help).
_TAVILY_REFUSALS: tuple[tuple[type[Exception], str, bool], ...] = (
    (tavily_errors.TimeoutError, "timeout", True),
    (tavily_errors.UsageLimitExceededError, "rate_limit", True),
    (tavily_errors.BadRequestError, "invalid_request", False),
    (tavily_errors.InvalidAPIKeyError, "authentication", False),
    (tavily_errors.ForbiddenError, "subscription", False),
    (httpx.TransportError, "transport_error", True),
)


def _tavily_failure(exc: Exception) -> ProviderFailure:
    """The kind of failure. What the provider said stays in ``__cause__``."""
    for kind, code, retryable in _TAVILY_REFUSALS:
        if isinstance(exc, kind):
            return ProviderFailure(code, provider="tavily", retryable=retryable)
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500:
        return ProviderFailure("upstream", provider="tavily", retryable=True)
    if isinstance(exc, (AttributeError, ValueError)):
        # The SDK reads the body as a JSON object without checking that it is one.
        return ProviderFailure("invalid_response", provider="tavily", retryable=False)
    return ProviderFailure("provider_error", provider="tavily", retryable=False)


def _rows(payload: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """The entries of a list in the answer that name a page."""
    rows = payload.get(key)
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict) and row.get("url")]


def _joined_passages(first: str, second: str) -> str:
    passages = f"{first}[...]{second}".split("[...]")
    return " [...] ".join(dict.fromkeys(filter(None, map(str.strip, passages))))


class TavilyTextSearchProvider:
    name = "tavily"

    def __init__(
        self,
        client: AsyncTavilyClient,
        *,
        health_key: str = "tavily:default",
        max_results: int = 10,
    ) -> None:
        self.client = client
        self.health_key = health_key
        self.max_results = max_results

    async def search(
        self, request: NormalizedWebSearch, *, query_index: int
    ) -> tuple[ProviderSource, ...]:
        args = tavily_search_args(request)
        args["max_results"] = min(args["max_results"], self.max_results)
        try:
            payload = await self.client.search(
                **args,
                auto_parameters=False,
                include_answer=False,
                timeout=_TAVILY_SEARCH_SECONDS,
            )
        except Exception as exc:
            raise _tavily_failure(exc) from exc
        records: dict[str, ProviderSource] = {}
        for rank, raw in enumerate(_rows(payload, "results"), start=1):
            url = canonicalize_public_url(str(raw["url"]))
            if url is None or len(url) > 4096:
                continue
            passage = str(raw.get("content") or "")
            if (known := records.get(url)) is not None:
                joined = _joined_passages(known.snippet or "", passage)
                records[url] = known.model_copy(update={"snippet": joined[:4000] or None})
                continue
            records[url] = ProviderSource(
                provider=self.name,
                url=url,
                title=str(raw.get("title") or "")[:500] or None,
                snippet=passage[:4000] or None,
                rank=rank,
                query_index=query_index,
                published_at=_datetime(raw.get("published_date")),
            )
        return tuple(records.values())


def _brave_renditions(raw: dict[str, Any]) -> tuple[str | None, str | None]:
    """Pick what to publish and what to fall back to, from one Brave result.

    Brave returns the page's own image (``original_image_url``) alongside its
    proxied thumbnail, which is capped near 500px on the long edge. The original
    is usually far larger and is the one worth publishing -- but not always: a
    Wikipedia page hands Brave a 250px rendition, and preferring it blindly
    would publish a smaller image than the proxy already offers. Compare the
    declared dimensions and take the larger, treating unknown dimensions as
    "no reason to switch".
    """

    thumbnail = raw.get("thumbnail_url") or None
    original = raw.get("original_image_url") or None
    if not original:
        return (thumbnail or raw.get("url") or raw.get("image_url"), None)
    if not thumbnail:
        return (original, None)

    original_edge = _longest_edge(raw.get("width"), raw.get("height"))
    thumbnail_edge = _longest_edge(raw.get("thumbnail_width"), raw.get("thumbnail_height"))
    if original_edge is None or (thumbnail_edge is not None and original_edge <= thumbnail_edge):
        return (thumbnail, original)
    return (original, thumbnail)


def _longest_edge(width: Any, height: Any) -> int | None:
    values = [value for value in (width, height) if isinstance(value, int) and value > 0]
    return max(values) if values else None


#: Results asked of Brave per call. Also the threshold below which a
#: domain-restricted search earns its one supplemental probe.
_BRAVE_IMAGE_COUNT = 10


def _brave_locale(locale: str | None) -> dict[str, str]:
    """Split a BCP-47 hint into Brave's own two arguments.

    Anything that is not a two-letter subtag is dropped rather than guessed:
    forwarding a bad ``country`` narrows the search to nothing.
    """

    parts = str(locale or "").replace("_", "-").split("-")
    args: dict[str, str] = {}
    if parts and len(parts[0]) == 2:
        args["search_lang"] = parts[0].lower()
    if len(parts) > 1 and len(parts[1]) == 2:
        args["country"] = parts[1].upper()
    return args


class BraveImageSearchProvider:
    name = "brave"

    def __init__(self, tool: Any, *, health_key: str = "brave:default") -> None:
        self.tool = tool
        self.health_key = health_key

    async def search(self, request: ResearchRequest) -> tuple[ProviderImageCandidate, ...]:
        query = str(request.image_query or request.query).strip()
        args: dict[str, Any] = {
            "query": query,
            "count": _BRAVE_IMAGE_COUNT,
            "safesearch": "strict",
        }
        args.update(_brave_locale(request.locale))
        payload = await _payload(self.tool, args, provider=self.name)

        # ``include_domains`` carries whatever the model typed -- often a full
        # URL. Normalize once here; every later comparison and the probe query
        # use the bare host, never the raw entry.
        allowed = tuple(
            dict.fromkeys(host for host in map(bare_host, request.include_domains) if host)
        )
        records = self._candidates(payload, allowed=allowed)

        if allowed and request.allow_image_domain_probe and len(records) < _BRAVE_IMAGE_COUNT:
            # The bare host, because ``host_matches`` accepts the apex and every
            # subdomain: probing ``site:www.t1.gg`` would ask Brave for strictly
            # less than the restriction actually allows.
            probe_host = allowed[0].removeprefix("www.")
            probe = {**args, "query": f"{query} site:{probe_host}"}
            try:
                extra = await _payload(self.tool, probe, provider=self.name)
            except ProviderFailure as exc:
                # The broad call already produced usable allowed-domain results;
                # losing the supplement must not lose them too.
                logger.warning(
                    "brave image domain probe failed provider=%s domain=%s code=%s",
                    self.name,
                    probe_host,
                    exc.code,
                )
            else:
                records.extend(self._candidates(extra, allowed=allowed))

        return _deduplicate_candidates(records)

    def _candidates(
        self, payload: dict[str, Any], *, allowed: tuple[str, ...]
    ) -> list[ProviderImageCandidate]:
        records: list[ProviderImageCandidate] = []
        for fallback_rank, raw in enumerate(payload.get("images") or (), start=1):
            if not isinstance(raw, dict):
                continue
            image_url, preview_url = _brave_renditions(raw)
            source_url = raw.get("source_url") or raw.get("page_url")
            if not image_url or not source_url:
                continue
            host = str(
                raw.get("source_domain") or urlsplit(str(source_url)).hostname or ""
            )
            if allowed and not any(host_matches(host, entry) for entry in allowed):
                # include_domains is a restriction, not a preference: a
                # disallowed result is dropped, never returned as a fallback.
                continue
            records.append(
                ProviderImageCandidate(
                    provider=self.name,
                    image_url=str(image_url),
                    preview_url=str(preview_url) if preview_url else None,
                    source_url=str(source_url),
                    title=str(raw["title"]) if raw.get("title") else None,
                    description=(
                        str(raw.get("description") or raw.get("alt_text") or "")[:1000] or None
                    ),
                    width=raw.get("width"),
                    height=raw.get("height"),
                    rank=max(1, int(raw.get("result_rank") or fallback_rank)),
                    published_at=_datetime(raw.get("published_at")),
                    confidence=str(raw["confidence"]).lower() if raw.get("confidence") else None,
                    source_domain=host or None,
                )
            )
        return records


def _deduplicate_candidates(
    records: Sequence[ProviderImageCandidate],
) -> tuple[ProviderImageCandidate, ...]:
    """Collapse the broad call and the probe on their overlap, first wins."""

    seen: set[tuple[str, str]] = set()
    unique: list[ProviderImageCandidate] = []
    for record in records:
        key = (
            canonicalize_public_url(record.source_url) or record.source_url,
            record.image_url,
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)
    return tuple(unique)


def _page_failure(raw: dict[str, Any]) -> PageOpenFailure:
    """A failed page with a code of ours. The provider's own words stay here."""
    said = str(raw.get("error") or "").lower()
    timed_out = "timeout" in said or "timed out" in said
    return PageOpenFailure(
        url=str(raw["url"])[:4096],
        code="timeout" if timed_out else "fetch_failed",
        retryable=timed_out,
    )


class TavilyPageOpenProvider:
    name = "tavily"

    def __init__(
        self,
        client: AsyncTavilyClient,
        *,
        health_key: str = "tavily:default",
        max_urls: int = 5,
        depth: str = "basic",
        text_format: str = "markdown",
        timeout: float = 20.0,
    ) -> None:
        self.client = client
        self.health_key = health_key
        self.max_urls = max_urls
        self.depth = depth
        self.text_format = text_format
        self.timeout = timeout

    async def open(
        self, urls: Sequence[str], question: str, *, query_index: int
    ) -> PageOpenResult:
        # Only the passages that answer the question. Without a question, the page.
        about = {"query": question, "chunks_per_source": 3} if question else {}
        try:
            payload = await self.client.extract(
                list(urls[: self.max_urls]),
                include_images=False,
                extract_depth=self.depth,
                format=self.text_format,
                timeout=self.timeout,
                **about,
            )
        except Exception as exc:
            raise _tavily_failure(exc) from exc
        return PageOpenResult(
            sources=tuple(
                ProviderSource(
                    provider=self.name,
                    url=str(raw["url"])[:4096],
                    title=str(raw.get("title") or "")[:500] or None,
                    snippet=str(raw.get("raw_content") or "")[:4000] or None,
                    rank=rank,
                    query_index=query_index,
                )
                for rank, raw in enumerate(_rows(payload, "results"), start=1)
            ),
            failed=(
                *map(_page_failure, _rows(payload, "failed_results")),
                *(
                    PageOpenFailure(url=url, code="page_open_limit", retryable=False)
                    for url in urls[self.max_urls :]
                ),
            ),
        )


def tavily_client(api_key: str) -> AsyncTavilyClient:
    return AsyncTavilyClient(api_key=api_key)


def tavily_providers(
    settings: Any, *, health_key: str, allowlist: Sequence[str]
) -> tuple[tuple[TavilyTextSearchProvider, ...], tuple[TavilyPageOpenProvider, ...]]:
    """Tavily's search and page reader, where the deployment and the agent allow them.

    A key is not consent: ``WEB_RESEARCH_TAVILY_ENABLED`` turns the provider off with
    the key still configured. An agent's allowlist keeps naming the provider, or one of
    its two operations by the name that operation has always had there.
    """
    api_key = getattr(settings, "tavily_api_key", "")
    if not api_key or not getattr(settings, "web_research_tavily_enabled", True):
        return (), ()
    client = tavily_client(api_key)

    def allowed(operation: str) -> bool:
        return not allowlist or bool({"tavily", operation} & set(allowlist))

    text = TavilyTextSearchProvider(
        client,
        health_key=health_key,
        max_results=getattr(settings, "tavily_search_max_results", 10),
    )
    opener = TavilyPageOpenProvider(
        client,
        health_key=health_key,
        max_urls=getattr(settings, "tavily_extract_max_urls", 5),
        depth=getattr(settings, "tavily_extract_default_depth", "basic"),
        text_format=getattr(settings, "tavily_extract_default_format", "markdown"),
        timeout=getattr(settings, "tavily_extract_timeout_seconds", 20.0),
    )
    return (
        (text,) if allowed("tavily_search") else (),
        (opener,) if allowed("tavily_extract") else (),
    )


__all__ = [
    "BraveImageSearchProvider",
    "ImageSearchProvider",
    "PageOpenProvider",
    "ProviderFailure",
    "ProviderResolver",
    "TavilyTextSearchProvider",
    "TavilyPageOpenProvider",
    "TextSearchProvider",
    "tavily_client",
    "tavily_providers",
]
