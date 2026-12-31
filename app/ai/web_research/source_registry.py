"""Canonical public URLs and stable source IDs for one research session."""

from __future__ import annotations

import ipaddress
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

from .contracts import ProviderSource, SourceRecord

_TRACKING_KEYS = frozenset(
    {
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "msclkid",
        "ref_src",
    }
)


def canonicalize_public_url(url: str) -> str | None:
    """Return a stable public HTTP URL, or ``None`` for an unsafe shape."""

    try:
        parsed = urlsplit(str(url or "").strip())
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"} or not parsed.hostname:
            return None
        if parsed.username or parsed.password:
            return None
        host = parsed.hostname.encode("idna").decode("ascii").lower()
        if host == "localhost" or host.endswith((".localhost", ".local")):
            return None
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if host.replace(".", "").isdigit():
                return None
        else:
            if not address.is_global:
                return None
        port = parsed.port
    except (UnicodeError, ValueError):
        return None

    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    if ":" in host:
        host = f"[{host}]"
    netloc = host if port is None or default_port else f"{host}:{port}"
    # Escaped, so that an address and the escaped form pydantic gives it are one key.
    path = quote(parsed.path or "/", safe="/%:@!$&'()*+,;=~")
    if path != "/":
        path = path.rstrip("/") or "/"
    query = urlencode(
        sorted(
            (key, value)
            for key, value in parse_qsl(parsed.query, keep_blank_values=True)
            if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_KEYS
        ),
        doseq=True,
    )
    return urlunsplit((scheme, netloc, path, query, ""))


class SourceRegistry:
    def __init__(self, *, max_sources: int) -> None:
        self._max_sources = max(0, int(max_sources))
        self._by_url: OrderedDict[str, SourceRecord] = OrderedDict()

    @property
    def records(self) -> tuple[SourceRecord, ...]:
        return tuple(self._by_url.values())

    def admit(
        self,
        candidates: Sequence[ProviderSource],
        *,
        max_new_sources: int | None = None,
        refresh_existing: bool = False,
    ) -> tuple[SourceRecord, ...]:
        """Admit unknown candidates and return only what this call created.

        The delta, not the whole registry: a caller that needs every record
        reads :attr:`records`, while a caller reporting one operation needs to
        say what *that* operation found. Returning the registry made every tool
        result repeat the entire turn's evidence.
        """

        admitted: list[SourceRecord] = []
        for candidate in candidates:
            url = canonicalize_public_url(candidate.url)
            if url is None:
                continue
            existing = self._by_url.get(url)
            if existing is not None:
                # A page first discovered with an image has attribution, not
                # factual text. Its later text result must replace that metadata
                # without changing the citation identity or downgrading a read.
                if refresh_existing and existing.status != "opened":
                    self._by_url[url] = existing.model_copy(update={
                        "title": candidate.title or existing.title,
                        "snippet": candidate.snippet,
                        "provider": candidate.provider,
                        "query_index": candidate.query_index,
                        "published_at": candidate.published_at or existing.published_at,
                    })
                continue
            if len(self._by_url) >= self._max_sources:
                break
            if max_new_sources is not None and len(admitted) >= max(0, max_new_sources):
                break
            record = SourceRecord(
                source_id=f"S{len(self._by_url) + 1}",
                url=url,
                title=candidate.title,
                snippet=candidate.snippet,
                status="search_result",
                published_at=candidate.published_at,
                provider=candidate.provider,
                query_index=candidate.query_index,
            )
            self._by_url[url] = record
            admitted.append(record)
        return tuple(admitted)

    def resolve(self, source_id_or_url: str) -> SourceRecord | None:
        value = str(source_id_or_url or "").strip()
        if value.startswith("S"):
            return next(
                (record for record in self._by_url.values() if record.source_id == value),
                None,
            )
        url = canonicalize_public_url(value)
        return self._by_url.get(url) if url else None

    def mark_opened(self, source_id: str, *, snippet: str | None = None) -> SourceRecord:
        record = self.resolve(source_id)
        if record is None:
            raise KeyError(source_id)
        updated = record.model_copy(
            update={
                "status": "opened",
                "snippet": snippet if snippet is not None else record.snippet,
            }
        )
        key = next(url for url, known in self._by_url.items() if known is record)
        self._by_url[key] = updated
        return updated

    def restore(self, records: Iterable[SourceRecord]) -> None:
        """Take over another registry's records, with the IDs they already have."""
        self._by_url = OrderedDict(
            (canonicalize_public_url(str(record.url)) or str(record.url), record)
            for record in records
        )

    def import_records(self, records: Iterable[SourceRecord]) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for record in records:
            self.admit(
                (
                    ProviderSource(
                        provider=record.provider,
                        url=str(record.url),
                        title=record.title,
                        snippet=record.snippet,
                        rank=1,
                        query_index=record.query_index,
                        published_at=record.published_at,
                    ),
                )
            )
            imported = self.resolve(str(record.url))
            if imported is not None:
                if record.status == "opened" and imported.status != "opened":
                    self.mark_opened(imported.source_id)
                mapping[record.source_id] = imported.source_id
        return mapping


__all__ = ["SourceRegistry", "canonicalize_public_url"]
