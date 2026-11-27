import json
import os
import sys
from pathlib import Path
from typing import Any

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent.parent.parent
sys.path.insert(0, str(project_root))

import contextlib  # noqa: E402

import httpx  # noqa: E402
from mcp.server.fastmcp import FastMCP  # noqa: E402

from app.core.config import settings  # noqa: E402

BRAVE_IMAGE_SEARCH_URL = "https://api.search.brave.com/res/v1/images/search"
SUPPORTED_SAFESEARCH = ("off", "strict")

mcp = FastMCP("Brave Image Search")


def _error(
    message: str,
    *,
    error_type: str,
    retryable: bool = False,
    status_code: int | None = None,
    retry_after_seconds: int | None = None,
) -> str:
    payload: dict[str, Any] = {
        "error": message[:300],
        "error_type": error_type,
        "provider": "brave_image_search",
        "retryable": retryable,
        "images": [],
        "total_results": 0,
    }
    if status_code is not None:
        payload["status_code"] = status_code
    if retry_after_seconds is not None:
        payload["retry_after_seconds"] = retry_after_seconds
    return json.dumps(payload)


def _guess_mime_from_url(url: str) -> str | None:
    lowered = url.lower().split("?", 1)[0]
    if lowered.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lowered.endswith(".webp"):
        return "image/webp"
    if lowered.endswith(".gif"):
        return "image/gif"
    if lowered.endswith(".png"):
        return "image/png"
    return None


def _classify_http_status(status_code: int) -> tuple[str, bool]:
    if status_code == 429:
        return "rate_limit", True
    if status_code >= 500:
        return "upstream", True
    if status_code == 401:
        return "authentication", False
    if status_code == 403:
        return "subscription", False
    if status_code in {400, 404, 422}:
        return "invalid_request", False
    return "provider_error", False


def _resolve_api_key() -> str | None:
    api_key = os.getenv("BRAVE_SEARCH_API_KEY")
    if not api_key:
        with contextlib.suppress(Exception):
            api_key = settings.brave_search_api_key
    return api_key or None


def _clamp_count(count: int | None) -> int:
    default_count = int(getattr(settings, "brave_image_search_default_count", 6) or 6)
    max_count = int(getattr(settings, "brave_image_search_max_count", 10) or 10)
    if count is None:
        count = default_count
    try:
        count = int(count)
    except (TypeError, ValueError):
        count = default_count
    return max(1, min(count, max_count))


def _resolve_safesearch(safesearch: str | None) -> tuple[str | None, str | None]:
    """Return ``(value, invalid)``. Exactly one element is non-None.

    ``None`` input falls back to the configured default. An unsupported explicit
    value is reported as ``invalid`` so the caller can return an argument error
    rather than forwarding it to Brave.
    """
    if safesearch is None:
        return str(getattr(settings, "brave_image_search_default_safesearch", "strict")), None
    value = str(safesearch).strip().lower()
    if value not in SUPPORTED_SAFESEARCH:
        return None, value
    return value, None


def _normalize_results(query: str, data: Any) -> dict[str, Any]:
    """Map raw Brave image results to the compact rich-pipeline shape.

    Brave distinguishes the page URL (``result.url``), the proxied thumbnail,
    and the direct image URL (``result.properties.url``). The thumbnail is the
    preferred renderable URL; entries without either image URL are skipped.
    """
    results = data.get("results") if isinstance(data, dict) else None
    query_data = data.get("query") if isinstance(data, dict) else None
    query_data = query_data if isinstance(query_data, dict) else {}
    extra = data.get("extra") if isinstance(data, dict) else None
    extra = extra if isinstance(extra, dict) else {}
    images: list[dict[str, Any]] = []
    if isinstance(results, list):
        for rank, result in enumerate(results, start=1):
            if not isinstance(result, dict):
                continue
            properties = result.get("properties")
            properties = properties if isinstance(properties, dict) else {}
            direct_url = properties.get("url")
            title = result.get("title")
            source = result.get("source")
            meta_url = result.get("meta_url")
            hostname = meta_url.get("hostname") if isinstance(meta_url, dict) else None
            source_domain = str(hostname or source or "").strip()
            thumbnail = result.get("thumbnail")
            thumbnail_url = thumbnail.get("src") if isinstance(thumbnail, dict) else None
            display_url = thumbnail_url or direct_url
            if not display_url:
                continue

            image: dict[str, Any] = {
                "url": str(display_url),
                "provider": "brave_image_search",
                "result_rank": rank,
                "confidence": str(result.get("confidence") or "").lower(),
            }
            mime_type = _guess_mime_from_url(str(display_url))
            if mime_type:
                image["mime_type"] = mime_type
            if result.get("url"):
                image["source_url"] = str(result["url"])
            if thumbnail_url:
                image["thumbnail_url"] = str(thumbnail_url)
            if direct_url:
                image["original_image_url"] = str(direct_url)
            if title:
                image["title"] = str(title)
            description = title or source_domain
            if description:
                image["description"] = str(description)
            if source_domain:
                image["source_domain"] = source_domain
            width = properties.get("width")
            height = properties.get("height")
            if isinstance(width, int):
                image["width"] = width
            if isinstance(height, int):
                image["height"] = height
            thumbnail_width = thumbnail.get("width") if isinstance(thumbnail, dict) else None
            thumbnail_height = thumbnail.get("height") if isinstance(thumbnail, dict) else None
            if isinstance(thumbnail_width, int):
                image["thumbnail_width"] = thumbnail_width
            if isinstance(thumbnail_height, int):
                image["thumbnail_height"] = thumbnail_height
            page_fetched = result.get("page_fetched") or result.get("crawl_time")
            if page_fetched:
                image["page_fetched"] = str(page_fetched)

            images.append(image)

    return {
        "query": query,
        "query_metadata": {
            "original": str(query_data.get("original") or query),
            "altered": query_data.get("altered"),
            "spellcheck_off": bool(query_data.get("spellcheck_off", False)),
            "show_strict_warning": bool(query_data.get("show_strict_warning", False)),
        },
        "safety": {
            "might_be_offensive": bool(extra.get("might_be_offensive", False)),
        },
        "provider": "brave_image_search",
        "images": images,
        "total_results": len(images),
    }


def brave_image_search(
    query: str,
    count: int | None = None,
    country: str | None = None,
    search_lang: str | None = None,
    safesearch: str | None = None,
) -> str:
    """Find real images of a subject using the Brave Image Search API.

    Use this when a visual reference would materially help the answer — e.g.
    "what does X look like", showcase/gallery requests, or article-style answers
    that benefit from inline photos. Returns normalized JSON with an ``images``
    array of direct, renderable image URLs and compact descriptions. Place only
    relevant returned images inline near the text they support.

    Args:
        query: What to find images of. Be specific.
        count: Number of images to return (clamped to a configured maximum).
        country: Optional 2-letter country code to localize results.
        search_lang: Optional language code for results.
        safesearch: Brave safesearch level — "off" or "strict" (default "strict").

    Returns:
        JSON string with ``query``, ``provider``, ``images`` (url, source_url,
        thumbnail_url, title, description, dimensions), and ``total_results``.
        On failure returns JSON with an ``error`` message so the answer can
        continue text-only.
    """
    api_key = _resolve_api_key()
    if not api_key:
        return _error(
            "BRAVE_SEARCH_API_KEY not configured. Set it in environment or config.py",
            error_type="configuration",
        )

    safesearch_value, invalid = _resolve_safesearch(safesearch)
    if invalid is not None:
        return _error(
            f"Unsupported safesearch '{invalid}'. Use one of {list(SUPPORTED_SAFESEARCH)}.",
            error_type="invalid_request",
        )

    params: dict[str, Any] = {
        "q": query,
        "count": _clamp_count(count),
        "safesearch": safesearch_value,
        "spellcheck": True,
    }
    if country:
        params["country"] = country
    if search_lang:
        params["search_lang"] = search_lang

    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": api_key,
    }
    timeout = float(getattr(settings, "brave_image_search_timeout_seconds", 2.5) or 2.5)

    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(BRAVE_IMAGE_SEARCH_URL, headers=headers, params=params)
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException:
        return _error(
            f"Brave image search timed out after {timeout}s.",
            error_type="timeout",
            retryable=True,
        )
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        error_type, retryable = _classify_http_status(status_code)
        retry_after_seconds = None
        if status_code == 429:
            with contextlib.suppress(ValueError, AttributeError):
                if (exc.response.json().get("error") or {}).get("code") == "QUOTA_LIMITED":
                    retryable = False
            if retryable:
                headers = exc.response.headers
                with contextlib.suppress(KeyError, ValueError):
                    remaining = map(int, headers["X-RateLimit-Remaining"].split(","))
                    resets = map(int, headers["X-RateLimit-Reset"].split(","))
                    retry_after_seconds = max(
                        (reset for left, reset in zip(remaining, resets, strict=True) if left <= 0),
                        default=None,
                    )
        return _error(
            f"Brave image search returned HTTP {status_code}.",
            error_type=error_type,
            retryable=retryable,
            status_code=status_code,
            retry_after_seconds=retry_after_seconds,
        )
    except httpx.TransportError as exc:
        return _error(
            f"Brave image search failed: {exc}",
            error_type="transport",
            retryable=True,
        )
    except Exception as exc:
        return _error(f"Brave image search failed: {exc}", error_type="provider_error")

    return json.dumps(_normalize_results(query, data))


mcp.tool()(brave_image_search)


if __name__ == "__main__":
    mcp.run(transport="stdio")
