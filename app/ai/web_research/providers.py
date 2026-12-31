"""Thin provider adapters for canonical web research."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx
from tavily import AsyncTavilyClient
from tavily import errors as tavily_errors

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


def _brave_renditions(
    original: str | None, thumbnail: str | None, *, original_is_larger: bool
) -> tuple[str | None, str | None]:
    """Pick what to publish and what to fall back to, from one Brave result.

    Brave returns the page's own image alongside its proxied thumbnail, which is
    capped near 500px on the long edge. The original is usually far larger and is
    the one worth publishing -- but not always: a Wikipedia page hands Brave a 250px
    rendition, and preferring it blindly would publish a smaller image than the proxy
    already offers.
    """
    if original and thumbnail:
        return (original, thumbnail) if original_is_larger else (thumbnail, original)
    return original or thumbnail, None


def _longest_edge(width: Any, height: Any) -> int | None:
    return max(filter(None, (_pixels(width), _pixels(height))), default=None)


def _pixels(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


_BRAVE_IMAGES_URL = "https://api.search.brave.com/res/v1/images/search"
#: What a refusal's status means, as (code, whether asking again can help).
_BRAVE_REFUSALS = {
    400: ("invalid_request", False),
    401: ("authentication", False),
    403: ("subscription", False),
    404: ("invalid_request", False),
    422: ("invalid_request", False),
    429: ("rate_limit", True),
}


def _brave_refusal(response: httpx.Response) -> ProviderFailure:
    """The kind of refusal. What the provider said is not repeated."""
    status = response.status_code
    code, retryable = _BRAVE_REFUSALS.get(
        status, ("upstream", True) if status >= 500 else ("provider_error", False)
    )
    retry_after = None
    if status == 429:
        with contextlib.suppress(ValueError):
            if _object(_object(response.json()).get("error")).get("code") == "QUOTA_LIMITED":
                retryable = False
        if retryable:
            retry_after = _brave_reset_seconds(response.headers)
    return ProviderFailure(
        code, provider="brave", retryable=retryable, retry_after_seconds=retry_after
    )


def _brave_reset_seconds(headers: httpx.Headers) -> int | None:
    """When the longest of the used-up windows opens again."""
    try:
        remaining = [int(part) for part in headers["X-RateLimit-Remaining"].split(",")]
        resets = [int(part) for part in headers["X-RateLimit-Reset"].split(",")]
        waits = [reset for left, reset in zip(remaining, resets, strict=True) if left <= 0]
    except (KeyError, ValueError):
        return None
    return max(0, *waits) if waits else None


#: Results asked of Brave per call. Also the threshold below which a
#: domain-restricted search earns its one supplemental probe.
_BRAVE_IMAGE_COUNT = 10


#: The values Brave's image search accepts, as its own refusal lists them
#: (2026-12-31). Anything else is a 422 that loses the whole search.
_BRAVE_COUNTRIES = frozenset(
    {
        "AR", "AU", "AT", "BE", "BR", "CA", "CL", "DK", "FI", "FR", "DE", "GR", "HK", "IN", "ID",
        "IT", "JP", "KR", "MY", "MX", "NL", "NZ", "NO", "CN", "PL", "PT", "PH", "RU", "SA", "ZA",
        "ES", "SE", "CH", "TW", "TR", "GB", "US",
    }
)
_BRAVE_LANGUAGES = frozenset(
    {
        "ar", "eu", "bn", "bg", "ca", "zh-hans", "zh-hant", "hr", "cs", "da", "nl", "en", "en-gb",
        "et", "fi", "fr", "gl", "de", "el", "gu", "he", "hi", "hu", "is", "it", "ja", "kn", "ko",
        "lv", "lt", "ms", "ml", "mr", "nb", "pl", "pt-br", "pt-pt", "pa", "ro", "ru", "sr", "sk",
        "sl", "es", "sv", "ta", "te", "th", "tr", "uk", "vi",
    }
)


def _brave_locale(locale: str | None) -> dict[str, str]:
    """Split a BCP-47 hint into Brave's own two arguments.

    The locale only tunes the results, so a part Brave does not accept is left out.
    """

    tag = str(locale or "").replace("_", "-").lower()
    language, _, region = tag.partition("-")
    args: dict[str, str] = {}
    if accepted := next((name for name in (tag, language) if name in _BRAVE_LANGUAGES), None):
        args["search_lang"] = accepted
    if region.upper() in _BRAVE_COUNTRIES:
        args["country"] = region.upper()
    return args


class BraveImageSearchProvider:
    name = "brave"

    def __init__(
        self,
        api_key: str,
        *,
        health_key: str = "brave:default",
        max_count: int = _BRAVE_IMAGE_COUNT,
        timeout: float = 2.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self.health_key = health_key
        self.count = min(_BRAVE_IMAGE_COUNT, max_count)
        self.timeout = timeout
        self.transport = transport

    async def search(self, request: ResearchRequest) -> tuple[ProviderImageCandidate, ...]:
        query = str(request.image_query or request.query).strip()
        params: dict[str, Any] = {
            "q": query,
            "count": self.count,
            "safesearch": "strict",
            "spellcheck": True,
            **_brave_locale(request.locale),
        }
        results = await self._results(params)

        # ``include_domains`` carries whatever the model typed -- often a full
        # URL. Normalize once here; every later comparison and the probe query
        # use the bare host, never the raw entry.
        allowed = tuple(
            dict.fromkeys(host for host in map(bare_host, request.include_domains) if host)
        )
        records = self._candidates(results, allowed=allowed)

        if allowed and request.allow_image_domain_probe and len(records) < self.count:
            # The bare host, because ``host_matches`` accepts the apex and every
            # subdomain: probing ``site:www.t1.gg`` would ask Brave for strictly
            # less than the restriction actually allows.
            probe_host = allowed[0].removeprefix("www.")
            try:
                extra = await self._results({**params, "q": f"{query} site:{probe_host}"})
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

    async def _results(self, params: dict[str, Any]) -> list[Any]:
        headers = {"Accept": "application/json", "X-Subscription-Token": self._api_key}
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, transport=self.transport
            ) as client:
                response = await client.get(_BRAVE_IMAGES_URL, params=params, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderFailure("timeout", provider=self.name, retryable=True) from exc
        except httpx.TransportError as exc:
            raise ProviderFailure("transport", provider=self.name, retryable=True) from exc
        except httpx.RequestError as exc:
            # It answered, with something that cannot be read or followed.
            raise ProviderFailure(
                "invalid_response", provider=self.name, retryable=False
            ) from exc
        if not response.is_success:
            raise _brave_refusal(response)
        try:
            results = response.json().get("results", [])
        except (AttributeError, ValueError) as exc:
            raise ProviderFailure(
                "invalid_response", provider=self.name, retryable=False
            ) from exc
        if not isinstance(results, list):
            raise ProviderFailure("invalid_response", provider=self.name, retryable=False)
        return results

    def _candidates(
        self, results: list[Any], *, allowed: tuple[str, ...]
    ) -> list[ProviderImageCandidate]:
        records: list[ProviderImageCandidate] = []
        for rank, raw in enumerate(map(_object, results), start=1):
            try:
                record = self._candidate(rank, raw, allowed=allowed)
            except ValueError:
                # An address or a field outside every limit costs this result only.
                logger.info("%s returned an image result that cannot be used", self.name)
                continue
            if record is not None:
                records.append(record)
        return records

    def _candidate(
        self, rank: int, raw: dict[str, Any], *, allowed: tuple[str, ...]
    ) -> ProviderImageCandidate | None:
        image, thumbnail = _object(raw.get("properties")), _object(raw.get("thumbnail"))
        image_edge = _longest_edge(image.get("width"), image.get("height"))
        thumbnail_edge = _longest_edge(thumbnail.get("width"), thumbnail.get("height"))
        image_url, preview_url = _brave_renditions(
            _text(image.get("url")),
            _text(thumbnail.get("src")),
            # Unknown dimensions are no reason to leave the proxy.
            original_is_larger=image_edge is not None and image_edge > (thumbnail_edge or 0),
        )
        source_url = _text(raw.get("url"))
        if not image_url or not source_url:
            return None
        host = (
            _text(_object(raw.get("meta_url")).get("hostname"))
            or _text(raw.get("source"))
            or urlsplit(source_url).hostname
            or ""
        )
        if allowed and not any(host_matches(host, entry) for entry in allowed):
            # include_domains is a restriction, not a preference: a
            # disallowed result is dropped, never returned as a fallback.
            return None
        title = _text(raw.get("title"))
        return ProviderImageCandidate(
            provider=self.name,
            image_url=image_url,
            preview_url=preview_url,
            source_url=source_url,
            title=title[:500] if title else None,
            description=(title or host)[:1000] or None,
            width=_pixels(image.get("width")),
            height=_pixels(image.get("height")),
            rank=rank,
            confidence=(_text(raw.get("confidence")) or "").lower() or None,
            source_domain=host or None,
        )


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


def brave_providers(
    settings: Any, *, health_key: str, allowlist: Sequence[str]
) -> tuple[BraveImageSearchProvider, ...]:
    """Brave's image search, on the same terms as :func:`tavily_providers`."""
    api_key = getattr(settings, "brave_search_api_key", "")
    if not api_key or not getattr(settings, "web_research_brave_enabled", True):
        return ()
    if allowlist and "brave_image_search" not in allowlist:
        return ()
    return (
        BraveImageSearchProvider(
            api_key,
            health_key=health_key,
            max_count=getattr(settings, "brave_image_search_max_count", _BRAVE_IMAGE_COUNT),
            timeout=getattr(settings, "brave_image_search_timeout_seconds", 2.5),
        ),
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
    "brave_providers",
    "tavily_client",
    "tavily_providers",
]
