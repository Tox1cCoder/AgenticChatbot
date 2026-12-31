"""Turn-scoped orchestration for provider-neutral web research."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import logging
import time
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import zip_longest
from typing import Any, TypeVar
from urllib.parse import urlsplit
from uuid import UUID

from app.ai.research_budget import ResearchBudget, normalize_query_tokens
from app.ai.web_query_contract import (
    WebSearchRequest,
    bare_host,
    host_matches,
    normalize_web_search,
)
from app.core.rich_response import (
    GENERIC_IMAGE_ALT_TEXT,
    ImageRichItem,
    RichItemType,
)
from app.core.source_figures import SourceFigureError
from app.services.web_image_service import downscale_for_model

from .contracts import (
    EvidenceStatus,
    ImageCandidateRecord,
    ImageSearchTarget,
    PageOpenFailure,
    PageOpenResult,
    PageOutcome,
    ProviderImageCandidate,
    ProviderSource,
    ResearchFailure,
    ResearchMode,
    ResearchRequest,
    ResearchScope,
    SourceRecord,
    VisualIntent,
    WebEvidenceBundle,
    normalize_target_text,
)
from .policy import ResearchLimits
from .providers import ProviderFailure, ProviderResolver
from .source_registry import SourceRegistry, canonicalize_public_url

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class PreparedImage:
    record: ImageCandidateRecord
    reference_id: UUID
    content: bytes
    rich_item: dict[str, Any]
    #: A downscaled rendition of ``content``, shown to the answer model instead
    #: of the publication bytes.
    preview: bytes
    preview_mime: str
    #: Identity of the catalog entry this was prepared from, so a recomputed
    #: window can retain it without refetching.
    catalog_key: tuple[str, str]


#: Operations that may ask a provider for one page, the first included.
_MAX_PAGE_ATTEMPTS = 2
#: Longest passage kept for a page, as ``SourceRecord.snippet`` allows.
_MAX_SNIPPET_CHARS = 4000


@dataclass
class PageReads:
    """What this turn asked one page, and how the last failed attempt ended."""

    questions: list[str] = field(default_factory=list)
    attempts: int = 0
    failure: PageOutcome | None = None

    def settles(self, question: str) -> bool:
        """Whether asking again would tell nothing new."""
        if self.failure is None:
            return normalize_target_text(question) in self.questions
        return not self.failure.retryable or self.attempts >= _MAX_PAGE_ATTEMPTS


def _unread(url: str, code: str, *, retryable: bool = False) -> PageOutcome:
    return PageOutcome(
        requested_url=url[:4096], status="failed", error_code=code, retryable=retryable
    )


def _operation_status(*, found: bool, failed: bool) -> EvidenceStatus:
    if found:
        return "partial" if failed else "success"
    return "failed" if failed else "empty"


@dataclass(frozen=True)
class ResearchCloseout:
    selected_candidate_ids: tuple[str, ...]


_CONFIDENCE_PRIORITY = {"high": 3, "medium": 2, "low": 1}

#: Provider attempts one research session may spend on batched image targets,
#: failed attempts included.
_MAX_IMAGE_TARGET_ATTEMPTS = 6
#: Leave slack for different transport times in Brave's one-second arrival window.
_IMAGE_TARGET_INTERVAL = 1.2
#: Seconds one batch may spend discovering, measured from the image branch start.
_IMAGE_TARGET_DEADLINE = 12.0
_RATE_LIMIT_CODES = frozenset({"rate_limit", "rate_limited"})

TargetCohort = tuple[ImageSearchTarget, tuple[ProviderImageCandidate, ...]]

#: Longest edge at which a candidate is worth showing at all. Below it a
#: candidate keeps its place in the catalog but loses the leading bucket.
_ADEQUATE_EDGE = 640


def _image_candidate_priority(
    candidate: ProviderImageCandidate,
    *,
    preferred: bool,
    targeted: bool = False,
) -> tuple[int, int, int, int, int]:
    """Order candidates by usable quality. Resolution adequacy dominates.

    ``preferred`` sits *below* adequacy on purpose. The provider filters a
    domain-restricted cohort strictly, so every candidate it produced is
    preferred; if the flag led, any candidate from a restricted search would
    outrank every candidate from an unrestricted one, and a 200x150 logo from
    the named site would displace a 4000x3000 photo. Provenance breaks ties
    between comparable images; it does not buy a small one a window slot.

    For a named target, prefer the provider's query ranking once an image is
    large enough. The inspected pixels still determine whether it matches
    the requested subject and visual form.
    """

    confidence = _CONFIDENCE_PRIORITY.get(str(candidate.confidence or "").lower(), 0)
    width = candidate.width or 0
    height = candidate.height or 0
    adequate = int(max(width, height) >= _ADEQUATE_EDGE)
    area = width * height
    order = (candidate.rank, -area) if targeted else (-area, candidate.rank)
    return (-adequate, -confidence, -int(preferred), *order)


def _host_allowed(candidate: ProviderImageCandidate, allowed: tuple[str, ...]) -> bool:
    """Whether the candidate's page sits on a domain the request named."""

    host = candidate.source_domain or urlsplit(candidate.source_url).hostname or ""
    return bool(allowed) and any(host_matches(host, entry) for entry in allowed)


def _normalized_locale(request: ResearchRequest) -> str:
    return " ".join(str(request.locale or "").casefold().split())


def _target_cache_key(request: ResearchRequest, target: ImageSearchTarget) -> str:
    """Identity of one target search: the query and every input Brave filters on.

    The query alone is not enough: an unrestricted cohort replayed for a
    domain-restricted request would serve pages the restriction excludes.
    """

    domains = ",".join(sorted({host for host in map(bare_host, request.include_domains) if host}))
    return "\x1f".join((normalize_target_text(target.query), domains, _normalized_locale(request)))


def _fetch_order(candidate: ProviderImageCandidate) -> tuple[str, ...]:
    """The renditions to try, best first, without repeating one URL."""

    urls = [candidate.image_url]
    if candidate.preview_url and candidate.preview_url != candidate.image_url:
        urls.append(candidate.preview_url)
    return tuple(urls)


class ProviderHealthRegistry:
    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown: timedelta = timedelta(seconds=30),
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown = cooldown
        self.now = now or (lambda: datetime.now(UTC))
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, datetime] = {}

    def is_open(self, health_key: str) -> bool:
        opened = self._opened_at.get(health_key)
        if opened is None:
            return False
        if self.now() - opened >= self.cooldown:
            # Pop rather than zero: keys are per user and device, so a zeroed
            # entry for every partition that ever failed would never be freed.
            self._opened_at.pop(health_key, None)
            self._failures.pop(health_key, None)
            return False
        return True

    def record_failure(self, health_key: str) -> None:
        count = self._failures.get(health_key, 0) + 1
        self._failures[health_key] = count
        if count >= self.failure_threshold:
            self._opened_at[health_key] = self.now()

    def record_success(self, health_key: str) -> None:
        self._failures.pop(health_key, None)
        self._opened_at.pop(health_key, None)


class WebResearchService:
    def __init__(
        self,
        *,
        resolver: ProviderResolver | None = None,
        now: Callable[[], datetime] | None = None,
        health: ProviderHealthRegistry | None = None,
        retry_backoff: Callable[[int], Awaitable[None] | None] | None = None,
        image_service: Any | None = None,
        max_candidate_pool: int = 8,
        max_candidate_catalog: int = 24,
        max_download_bytes: int = 20 * 1024 * 1024,
        max_model_bytes: int = 8 * 1024 * 1024,
        max_image_concurrency: int = 3,
        pending_image_ttl: timedelta = timedelta(minutes=15),
        metrics: Any | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.resolver = resolver or ProviderResolver()
        self.now = now or (lambda: datetime.now(UTC))
        self.health = health or ProviderHealthRegistry(now=self.now)
        self.retry_backoff = retry_backoff or (lambda _attempt: None)
        self.image_service = image_service
        self.max_candidate_pool = max(1, int(max_candidate_pool))
        self.max_candidate_catalog = max(1, int(max_candidate_catalog))
        self.max_download_bytes = max(1, int(max_download_bytes))
        self.max_model_bytes = max(1, int(max_model_bytes))
        self.max_image_concurrency = max(1, int(max_image_concurrency))
        self.pending_image_ttl = pending_image_ttl
        self.metrics = metrics
        #: Monotonic seconds and the matching sleep, for batched target pacing.
        self.clock = clock or time.monotonic
        self.sleep = sleep or asyncio.sleep

    def new_session(
        self,
        scope: ResearchScope,
        budget: ResearchBudget,
        *,
        mode: ResearchMode,
        resolver: ProviderResolver | None = None,
    ) -> WebResearchSession:
        return WebResearchSession(
            self, scope, budget, mode=mode, resolver=resolver or self.resolver
        )


class WebResearchSession:
    def __init__(
        self,
        service: WebResearchService,
        scope: ResearchScope,
        budget: ResearchBudget,
        *,
        mode: ResearchMode,
        resolver: ProviderResolver,
    ) -> None:
        self.service = service
        self.scope = scope
        self.budget = budget
        self.mode = mode
        self.resolver = resolver
        self.limits = ResearchLimits.for_mode(mode)
        # Two explicit quotas, never one shared pool: text results used to be
        # admitted first and return their full budget, which discarded every
        # image page before the model saw one.
        self._text_source_capacity = self.limits.max_total_text_sources
        self._image_catalog_capacity = self.service.max_candidate_catalog
        # Opens get headroom of their own. They are not counted against the
        # text quota, and without a reserve a saturated catalog silently
        # swallowed a deliberate read: admit dropped the URL, resolve returned
        # None, and the page never reached the model or the transcript.
        self.source_registry = SourceRegistry(
            max_sources=(
                self._text_source_capacity
                + self._image_catalog_capacity
                + self.limits.max_page_opens
            )
        )
        self._text_source_ids: set[str] = set()
        self._admitted_image_sources = 0
        self._image_only_source_ids: set[str] = set()
        self._publish_active_image_sources = False
        self._omitted_source_urls: set[str] = set()
        self._operation_index = 0
        self._snapshots_taken = 0
        #: Prepared images plus the latest provider cohort, ranked on demand.
        #: Insertion-ordered on purpose: equal priority tuples fall back to the
        #: order the providers returned them in.
        self._candidate_catalog: dict[tuple[str, str], ProviderImageCandidate] = {}
        #: The latest search's catalog keys, each mapped to the position of the
        #: cohort (target) that claimed it. A single-query search is cohort 0.
        self._latest_candidate_slots: dict[tuple[str, str], int] = {}
        #: The named target each batched candidate was requested for. Kept for
        #: prepared images, so a retained image keeps its label after the
        #: window moves on.
        self._candidate_targets: dict[tuple[str, str], ImageSearchTarget] = {}
        self._latest_image_targets: tuple[ImageSearchTarget, ...] = ()
        #: The latest image search's ``include_domains``. A restriction bounds
        #: the whole vision window, older retained candidates included.
        self._image_domains: tuple[str, ...] = ()
        self._preferred_candidate_keys: set[tuple[str, str]] = set()
        #: Catalog keys that were attempted and did not yield a usable image.
        #: Session-scoped, not per-search: a candidate that cannot be fetched
        #: will not become fetchable, and retrying it every search spends a
        #: provider round trip and counts the same loss twice.
        self._unusable_candidate_keys: set[tuple[str, str]] = set()
        # Inspected media remain selectable after leaving the active window.
        # Their bytes still count against the existing session limits.
        self._prepared_by_key: dict[tuple[str, str], PreparedImage] = {}
        self._next_candidate_index = 1
        self._latest_image_query: str | None = None
        self._latest_image_objective: str | None = None
        self.prepared_images: dict[str, PreparedImage] = {}
        self.reason_codes: set[str] = set()
        self._image_digests: set[str] = set()
        self._model_image_bytes = 0
        self._downloaded_image_bytes = 0
        self._omitted_image_count = 0
        self._closed = False
        #: Every page a slot was spent on, by address.
        self._pages: dict[str, PageReads] = {}
        #: The page the user's message consists of, once it was asked for.
        self.requested_page: PageOutcome | None = None
        self._visual_intent = "none"
        self._operation_lock = asyncio.Lock()
        #: Candidates whose pixels reached a vision-capable answer attempt. The
        #: server can verify presentation, not understanding.
        self._presented_candidate_ids: set[str] = set()
        self._figure_dependencies: dict[str, tuple[str, ...]] = {}
        #: Batched image-target accounting, session-wide: normalized queries
        #: already sent, their candidates when the call succeeded, and the
        #: provider attempts charged so far.
        self._attempted_target_queries: set[str] = set()
        self._target_results: dict[str, tuple[ProviderImageCandidate, ...]] = {}
        self._image_target_attempts = 0
        self._last_target_start: float | None = None
        #: (query tokens, scope) of partial batches whose text half completed.
        self._answered_text_searches: set[tuple[frozenset[str], tuple[Any, ...]]] = set()

    async def search(self, request: ResearchRequest) -> WebEvidenceBundle:
        async with self._operation_lock:
            bundle = await self._search(request)
        if self.service.metrics is not None:
            with suppress(Exception):
                self.service.metrics.record(
                    operation="search",
                    mode=self.mode,
                    outcome=(bundle.status if bundle.status in {"success", "partial"} else "error"),
                    visual_intent=bundle.visual_intent,
                )
            with suppress(Exception):
                for failure in bundle.failures:
                    self.service.metrics.record_failure(
                        operation=failure.operation, code=failure.code
                    )
        return bundle

    def import_sources(self, records: Sequence[SourceRecord]) -> dict[str, str]:
        """Restore carried citation records without resetting turn capacity.

        Carried records lack an image/text admission tag, so conservatively
        account for each as text evidence; never evict a previously citable ID.
        """
        mapping = self.source_registry.import_records(records)
        self._text_source_ids.update(mapping.values())
        return mapping

    def snapshot(self) -> dict[str, Any]:
        """The evidence and what it cost, as plain data for the checkpoint.

        ``revision`` orders the snapshots of one session: evidence is only ever added,
        so the later one holds everything the earlier one does.
        """
        self._snapshots_taken += 1
        return {
            "revision": self._snapshots_taken,
            "operation_index": self._operation_index,
            "sources": [
                record.model_dump(mode="json") for record in self.source_registry.records
            ],
            "image_only_source_ids": sorted(self._image_only_source_ids),
            "next_candidate_index": self._next_candidate_index,
            "pages": {
                url: {
                    **asdict(reads),
                    "failure": reads.failure.model_dump(mode="json") if reads.failure else None,
                }
                for url, reads in self._pages.items()
            },
            "requested_page": (
                self.requested_page.model_dump(mode="json") if self.requested_page else None
            ),
        }

    def restore(self, saved: Mapping[str, Any]) -> None:
        """Go on from another process's snapshot. Source IDs stay what they were.

        The images themselves are gone, but none of their IDs is given to another one.
        """

        def outcome(value: Any) -> PageOutcome | None:
            return PageOutcome.model_validate(value) if value else None

        self._snapshots_taken = int(saved["revision"])
        self._operation_index = int(saved["operation_index"])
        self._next_candidate_index = int(saved["next_candidate_index"])
        records = [SourceRecord.model_validate(record) for record in saved["sources"]]
        self.source_registry.restore(records)
        self._image_only_source_ids = set(saved["image_only_source_ids"])
        self._text_source_ids = {
            record.source_id for record in records
        } - self._image_only_source_ids
        self._pages = {
            url: PageReads(
                questions=list(reads["questions"]),
                attempts=int(reads["attempts"]),
                failure=outcome(reads["failure"]),
            )
            for url, reads in saved["pages"].items()
        }
        self.requested_page = outcome(saved["requested_page"])

    async def _search(self, request: ResearchRequest) -> WebEvidenceBundle:
        # Both image fields are optional in the model-facing tool schema. A
        # partially specified visual request should still reach image search.
        image_query = str(request.image_query or "").strip()
        targets = request.image_targets
        if targets:
            # One slot per named subject needs the widest window.
            request = request.model_copy(update={"visual_intent": "gallery"})
        elif image_query and request.visual_intent == "none":
            request = request.model_copy(update={"visual_intent": "figure"})
        elif request.visual_intent != "none" and not image_query:
            request = request.model_copy(update={"image_query": request.query})
        if self._visual_intent == "none" or request.visual_intent == "gallery":
            self._visual_intent = request.visual_intent
        self._operation_index += 1
        operation_index = self._operation_index
        query_request = WebSearchRequest(
            query=request.query,
            objective=request.objective,
            freshness=request.freshness,
            topic=request.topic,
            start_date=request.start_date,
            end_date=request.end_date,
            locale=request.locale,
            include_domains=list(request.include_domains),
            max_results=request.max_results,
        )
        normalized = normalize_web_search(
            query_request,
            now=self.service.now(),
            configured_max_results=self.limits.max_sources,
        )
        # Per-search result counts must not consume the entire turn's citation
        # store. Keep room for targeted follow-ups, but name genuine exhaustion.
        text_room = max(0, self._text_source_capacity - len(self._text_source_ids))
        if text_room:
            normalized = normalized.model_copy(
                update={"max_results": min(normalized.max_results, text_room)}
            )
        text_requests = [
            normalize_web_search(
                query_request.model_copy(update={"query": query}),
                now=self.service.now(),
                configured_max_results=normalized.max_results,
            )
            for query in request.text_queries
        ] or [normalized]
        quota_failures: tuple[ResearchFailure, ...] = ()
        if request.search_text and text_room == 0:
            quota_failures = (
                ResearchFailure(
                    operation="search",
                    provider="server",
                    code="source_quota_exhausted",
                    retryable=False,
                ),
            )
            if request.visual_intent == "none":
                # Nothing this operation could do would reach the model, so
                # the provider round trip is pure latency. A visual search
                # still runs: only the text half is exhausted.
                return self._bundle(
                    operation_index,
                    visual_intent=request.visual_intent,
                    failures=quota_failures,
                )

        search_scope = (
            normalized.freshness,
            normalized.start_date.isoformat() if normalized.start_date else None,
            normalized.end_date.isoformat() if normalized.end_date else None,
            ",".join(normalized.include_domains),
            request.visual_intent,
            request.image_query or "",
            normalized.topic,
            # Scalars, not a nested tuple: the budget persists scopes as JSON.
            *(normalize_target_text(target.query) for target in targets),
            # Brave answers per locale, and target results are cached per
            # locale, so a batch in another locale is a different search.
            *((_normalized_locale(request),) if targets else ()),
            *(("images_only",) if not request.search_text else ()),
            *(query.query for query in text_requests if request.text_queries),
        )
        text_key = (normalize_query_tokens(normalized.query), search_scope)
        refusal = self.budget.reserve_search(normalized.query, scope=search_scope)
        if refusal is not None:
            return self._bundle(
                operation_index,
                visual_intent=request.visual_intent,
                failures=(
                    ResearchFailure(
                        operation="search",
                        provider="server",
                        code=refusal,
                        retryable=False,
                    ),
                ),
            )

        text_task = (
            asyncio.gather(
                *(
                    self._call_chain(
                        self.resolver.text,
                        operation="search",
                        invoke=lambda provider, query=query: provider.search(
                            query, query_index=operation_index
                        ),
                    )
                    for query in text_requests
                )
            )
            # A resubmitted partial batch retries its images; its text
            # already reached the transcript.
            if request.search_text and text_room and text_key not in self._answered_text_searches
            else None
        )
        image_task: asyncio.Task[Any] | None = None
        if targets:
            image_task = asyncio.create_task(self._search_image_targets(request))
        elif request.visual_intent != "none":
            image_task = asyncio.create_task(
                self._call_chain(
                    self.resolver.images,
                    operation="image_search",
                    invoke=lambda provider: provider.search(request),
                )
            )
        try:
            text_results = await text_task if text_task is not None else ()
            image_result = await image_task if image_task is not None else ((), (), ())
        except BaseException:
            # Cancelled, or failed, while awaiting the text half: the image half
            # is not awaited yet and would keep calling its paid provider.
            for task in (text_task, image_task):
                if task is not None:
                    task.cancel()
            await asyncio.gather(
                *(task for task in (text_task, image_task) if task is not None),
                return_exceptions=True,
            )
            self.budget.release_search(normalized.query, scope=search_scope)
            raise

        text_records = tuple(
            record
            for cohort in zip_longest(*(result[0] for result in text_results))
            for record in cohort
            if record is not None
        )
        text_failures = tuple(failure for result in text_results for failure in result[1])
        text_providers = tuple(provider for result in text_results for provider in result[2])
        image_cohorts, image_failures, image_providers = image_result
        if not targets:
            image_cohorts = ((None, image_cohorts),)
        if self._batch_left_targets_open(request):
            # Counted as a search, but recorded under a scope the unchanged
            # batch never matches, so resubmitting it reaches the open targets.
            self.budget.record_search(
                normalized.query,
                "canonical_web_evidence",
                scope=(*search_scope, "image_targets_unfinished"),
            )
            self.budget.release_search(normalized.query, scope=search_scope)
            if text_task is not None and not any(f.retryable for f in text_failures):
                self._answered_text_searches.add(text_key)
        else:
            self.budget.record_search(
                normalized.query, "canonical_web_evidence", scope=search_scope
            )

        previous_source_ids = {record.source_id for record in self.source_registry.records}
        capacity_failures = self._merge_candidates(request, image_cohorts)
        # Admit image pages only when their images are usable. Raw provider
        # results outside the vision window must not exhaust follow-up quota.
        image_fetch_failures = await self._prepare_images()

        # Count valid unique pages, rather than payload positions. Already
        # admitted image/open pages can become text evidence without a new S#.
        text_candidates: list[ProviderSource] = []
        text_urls: set[str] = set()
        for candidate in text_records:
            url = canonicalize_public_url(candidate.url)
            record = self.source_registry.resolve(url) if url else None
            if not url or url in text_urls:
                continue
            if record is not None and record.source_id in self._text_source_ids:
                continue
            if len(text_candidates) >= min(normalized.max_results, text_room):
                continue
            text_urls.add(url)
            text_candidates.append(candidate)
        self.source_registry.admit(
            text_candidates, max_new_sources=text_room, refresh_existing=True
        )
        operation_text_ids: set[str] = set()
        for candidate in text_candidates:
            record = self.source_registry.resolve(candidate.url)
            if record is not None:
                self._text_source_ids.add(record.source_id)
                operation_text_ids.add(record.source_id)
        for candidate in text_records:
            record = self.source_registry.resolve(candidate.url)
            if record is None:
                # By distinct page: a provider that keeps returning the same
                # page past the quota lost one source, not one per search.
                self._omitted_source_urls.add(candidate.url)
            elif record.source_id in self._text_source_ids:
                # A page both a text search and an image cohort returned is a
                # text source: the image cohort merely got there first.
                self._image_only_source_ids.discard(record.source_id)

        return self._bundle(
            operation_index,
            operation_source_ids=tuple(
                record.source_id
                for record in self.source_registry.records
                if (
                    record.source_id not in previous_source_ids
                    or record.source_id in operation_text_ids
                )
            ),
            visual_intent=request.visual_intent,
            failures=(
                *text_failures,
                *image_failures,
                *quota_failures,
                *capacity_failures,
                *image_fetch_failures,
            ),
            providers=tuple(dict.fromkeys((*text_providers, *image_providers))),
            found=bool(text_records)
            or any(key in self._prepared_by_key for key in self._latest_candidate_slots),
        )

    async def open(self, source_ids_or_urls: Sequence[str], question: str) -> WebEvidenceBundle:
        async with self._operation_lock:
            bundle = await self._open(source_ids_or_urls, question)
        if self.service.metrics is not None:
            with suppress(Exception):
                self.service.metrics.record(
                    operation="open",
                    mode=self.mode,
                    outcome=(bundle.status if bundle.status in {"success", "partial"} else "error"),
                    visual_intent=bundle.visual_intent,
                )
        return bundle

    @property
    def page_opens_remaining(self) -> int:
        return max(0, self.limits.max_page_opens - len(self._pages))

    async def open_requested_page(self, url: str, *, timeout: float) -> None:
        """Read the page the user's message consists of, before anything is looked up."""
        try:
            async with asyncio.timeout(timeout):
                bundle = await self.open([url], "")
            self.requested_page = bundle.pages[0]
        except TimeoutError:
            self.requested_page = _unread(url, "timeout")

    async def _open(self, source_ids_or_urls: Sequence[str], question: str) -> WebEvidenceBundle:
        self._operation_index += 1
        operation_index = self._operation_index
        outcomes: dict[str, PageOutcome | None] = {}
        room = self.page_opens_remaining
        for value in source_ids_or_urls:
            asked = str(value or "").strip()
            record = self.source_registry.resolve(asked)
            url = canonicalize_public_url(str(record.url) if record else asked)
            if url is None:
                outcomes[asked] = _unread(asked or "(empty)", "invalid_source")
                continue
            if url in outcomes:
                continue
            reads = self._pages.get(url)
            if reads is not None and reads.settles(question):
                outcomes[url] = self._known_outcome(url, reads)
            elif reads is None and room == 0:
                outcomes[url] = _unread(url, "page_open_limit")
            else:
                room -= reads is None
                outcomes[url] = None

        pending = [url for url, outcome in outcomes.items() if outcome is None]
        providers: tuple[str, ...] = ()
        if pending and not self.resolver.openers:
            outcomes.update({url: _unread(url, "provider_unavailable") for url in pending})
        elif pending:
            read, providers = await self._read_pages(pending, question, operation_index)
            outcomes.update(read)

        pages = tuple(outcome for outcome in outcomes.values() if outcome is not None)
        self._note_requested_page(pages)
        unread = [page for page in pages if page.status == "failed"]
        return self._bundle(
            operation_index,
            operation_source_ids=tuple(
                dict.fromkeys(page.source_id for page in pages if page.source_id)
            ),
            failures=tuple(
                dict.fromkeys(
                    ResearchFailure(
                        operation="open",
                        provider=providers[-1] if page.requested_url in pending and providers
                        else "server",
                        code=page.error_code or "provider_error",
                        retryable=bool(page.retryable),
                    )
                    for page in unread
                )
            ),
            providers=providers,
            pages=pages,
            found=len(unread) < len(pages),
        )

    def _note_requested_page(self, pages: Sequence[PageOutcome]) -> None:
        """The user's own page counts as read as soon as any open has read it."""
        requested = self.requested_page
        if requested is None or requested.status != "failed":
            return
        for page in pages:
            if page.status != "failed" and page.requested_url == requested.requested_url:
                self.requested_page = page

    def _known_outcome(self, url: str, reads: PageReads) -> PageOutcome:
        if reads.failure is not None:
            return reads.failure.model_copy(update={"retryable": False})
        record = self.source_registry.resolve(url)
        return PageOutcome(
            requested_url=url, status="reused", source_id=record.source_id if record else None
        )

    async def _read_pages(
        self, urls: list[str], question: str, operation_index: int
    ) -> tuple[dict[str, PageOutcome], tuple[str, ...]]:
        """Ask the providers for ``urls``, and account for every one of them."""
        for url in urls:
            self._pages.setdefault(url, PageReads()).attempts += 1
        try:
            result, failures, providers = await self._call_chain(
                self.resolver.openers,
                operation="open",
                invoke=lambda provider: provider.open(urls, question, query_index=operation_index),
                retry_timeouts=False,
            )
        except asyncio.CancelledError:
            # Nobody is told by this call, so the next one has to know that it was made.
            for url in urls:
                reads = self._pages[url]
                if not reads.questions:
                    reads.failure = _unread(
                        url, "timeout", retryable=reads.attempts < _MAX_PAGE_ATTEMPTS
                    )
            raise
        if not isinstance(result, PageOpenResult):
            reason = failures[-1]
            result = PageOpenResult(
                failed=tuple(
                    PageOpenFailure(url=url, code=reason.code, retryable=reason.retryable)
                    for url in urls
                )
            )
        found = {canonicalize_public_url(source.url): source for source in result.sources}
        failed = {canonicalize_public_url(failure.url): failure for failure in result.failed}
        missing = [url for url in urls if url not in found and url not in failed]
        strangers = [url for url in found if url not in urls]
        if len(missing) == 1 and len(strangers) == 1:
            # One page asked for, one page returned under another address: a redirect.
            found[missing[0]] = found[strangers[0]]

        outcomes: dict[str, PageOutcome] = {}
        for url in urls:
            source = found.get(url)
            reads = self._pages[url]
            if source is not None and source.snippet:
                outcomes[url] = self._admit_page(url, source)
                reads.questions.append(normalize_target_text(question))
                reads.failure = None
                continue
            if source is not None:
                outcome = _unread(url, "no_content")
            elif (failure := failed.get(url)) is not None:
                outcome = _unread(url, failure.code, retryable=failure.retryable)
            else:
                outcome = _unread(url, "not_returned")
            if outcome.retryable and reads.attempts >= _MAX_PAGE_ATTEMPTS:
                outcome = outcome.model_copy(update={"retryable": False})
            outcomes[url] = outcome
            # A page that was read before stays read, whatever became of this question.
            if not reads.questions:
                reads.failure = outcome
        return outcomes, providers

    def _admit_page(self, url: str, source: ProviderSource) -> PageOutcome:
        """Make a page that was read evidence, under the address it was asked for."""
        self.source_registry.admit((source.model_copy(update={"url": url}),))
        record = self.source_registry.resolve(url)
        if record is None:
            return _unread(url, "source_quota_exhausted")
        snippet = source.snippet or ""
        if record.status == "opened" and record.snippet and record.snippet not in snippet:
            # Another question about a page already read. The new passages lead.
            snippet = f"{snippet}\n\n{record.snippet}"[:_MAX_SNIPPET_CHARS]
        self.source_registry.mark_opened(record.source_id, snippet=snippet)
        reached = canonicalize_public_url(source.url)
        return PageOutcome(
            requested_url=url,
            resolved_url=reached if reached != url else None,
            status="opened",
            source_id=record.source_id,
        )

    def _merge_candidates(
        self,
        request: ResearchRequest,
        cohorts: Sequence[tuple[ImageSearchTarget | None, Sequence[ProviderImageCandidate]]],
    ) -> tuple[ResearchFailure, ...]:
        """Fold one search's cohorts into the session catalog, bounded on both ends.

        A single-query search is one untargeted cohort. A batch is one cohort
        per named target, admitted round-robin -- each target's best candidate
        before any target's second -- so catalog capacity cannot be spent on
        one subject. A candidate two targets share is claimed by the first and
        the other target falls through to its next candidate.

        Over-supply stays a counter -- providers always return more than the
        intent's slots -- while a search that lost *every* candidate stays a
        failure the model is told about.
        """

        allowed = tuple(
            dict.fromkeys(host for host in map(bare_host, request.include_domains) if host)
        )
        visual = request.visual_intent != "none"
        if visual:
            self._latest_image_targets = request.image_targets
            self._latest_image_query = request.image_query
            self._latest_image_objective = request.objective
            self._image_domains = allowed
        populated = [(target, records) for target, records in cohorts if records]
        if not populated:
            if visual and allowed:
                # A restricted search that found nothing: the previous search's
                # candidates are not its results, and left in place they would
                # still rank as latest. An unrestricted empty search keeps them,
                # so a batch window keeps its per-target order.
                self._latest_candidate_slots.clear()
            return ()
        self._publish_active_image_sources = request.search_text
        targeted = bool(request.image_targets)
        self._latest_candidate_slots.clear()
        # Keep inspected/prepared candidates, not unexamined leftovers from
        # unrelated searches. Stable S# and I# references are never recycled.
        self._candidate_catalog = {
            key: candidate
            for key, candidate in self._candidate_catalog.items()
            if key in self._prepared_by_key
        }
        self._preferred_candidate_keys.intersection_update(self._candidate_catalog)
        self._candidate_targets = {
            key: target
            for key, target in self._candidate_targets.items()
            if key in self._candidate_catalog
        }

        queues: list[tuple[ImageSearchTarget | None, tuple[ProviderImageCandidate, ...]]] = []
        for target, records in populated:
            pooled = tuple(records)[: self.service.max_candidate_pool]
            self._omitted_image_count += len(records) - len(pooled)
            if targeted:
                pooled = tuple(
                    sorted(
                        pooled,
                        key=lambda candidate: _image_candidate_priority(
                            candidate, preferred=_host_allowed(candidate, allowed), targeted=True
                        ),
                    )
                )
            queues.append((target, pooled))

        if self._admit_round_robin(queues, allowed):
            return ()
        return (
            ResearchFailure(
                operation="image_search",
                provider=populated[0][1][0].provider,
                code="image_source_capacity",
                retryable=False,
            ),
        )

    def _admit_round_robin(
        self,
        queues: Sequence[tuple[ImageSearchTarget | None, tuple[ProviderImageCandidate, ...]]],
        allowed: tuple[str, ...],
    ) -> int:
        """Admit one candidate per target per round; return how many entered.

        A round advances each target past candidates it cannot use -- one
        another target already claimed, or one held under another subject --
        to its next eligible one. Advancing by raw depth instead let a shared
        top result cost a target its round, and with a full catalog, its slot.
        """

        entered = 0
        cursors = [0] * len(queues)
        advanced = True
        while advanced:
            advanced = False
            for slot, (target, pooled) in enumerate(queues):
                while cursors[slot] < len(pooled):
                    candidate = pooled[cursors[slot]]
                    cursors[slot] += 1
                    advanced = True
                    if self._admit_candidate(candidate, slot=slot, target=target, allowed=allowed):
                        entered += 1
                        break
        return entered

    def _admit_candidate(
        self,
        candidate: ProviderImageCandidate,
        *,
        slot: int,
        target: ImageSearchTarget | None,
        allowed: tuple[str, ...],
    ) -> bool:
        """Enter one candidate into the catalog for the latest search's ``slot``."""

        source_url = canonicalize_public_url(candidate.source_url)
        if source_url is None or (
            self.source_registry.resolve(source_url) is None
            and self._admitted_image_sources >= self._image_catalog_capacity
        ):
            self._omitted_image_count += 1
            return False
        key = (source_url, candidate.image_url)
        if key in self._latest_candidate_slots:
            # Already claimed by an earlier target in this search.
            return False
        held = self._candidate_targets.get(key)
        if (
            target is not None
            and held is not None
            and normalize_target_text(held.label) != normalize_target_text(target.label)
        ):
            # Retained under another subject, and labels never change: in this
            # slot it would be shown as the wrong subject. It stays held, and
            # this target falls through to its next candidate.
            return False
        if key not in self._candidate_catalog:
            if len(self._candidate_catalog) >= self._image_catalog_capacity:
                self._omitted_image_count += 1
                return False
            self._candidate_catalog[key] = candidate
        self._latest_candidate_slots[key] = slot
        if target is not None:
            # First request wins: a retained image keeps the target it was
            # shown under, even when a later batch finds it again.
            self._candidate_targets.setdefault(key, target)
        if _host_allowed(candidate, allowed):
            # The preference belongs to the request that produced this
            # candidate. Applying it globally would let a later search
            # naming another domain promote an unrelated older candidate.
            self._preferred_candidate_keys.add(key)
        return True

    def _ranked_catalog(
        self, *, exclude: Collection[tuple[str, str]] = ()
    ) -> list[tuple[tuple[str, str], ProviderImageCandidate]]:
        """Latest search first, in passes across its targets; then older images.

        Under a domain-restricted latest search, only allowed-domain
        candidates rank at all.

        Within one target, candidates are quality-ranked; pass ``n`` holds each
        target's ``n``-th best, in target order, so every target gets its first
        usable slot before any target gets a second. ``exclude`` drops keys
        *before* the passes are built, so a rejected candidate's target is
        represented by its next one. A single-query search is one target, so
        this reduces to the plain quality ranking.
        """

        def quality(
            item: tuple[tuple[str, str], ProviderImageCandidate],
        ) -> tuple[int, int, int, int, int]:
            return _image_candidate_priority(
                item[1],
                preferred=item[0] in self._preferred_candidate_keys,
                targeted=item[0] in self._candidate_targets,
            )

        by_target: dict[int, list[tuple[tuple[str, str], ProviderImageCandidate]]] = {}
        older: list[tuple[tuple[str, str], ProviderImageCandidate]] = []
        for item in self._candidate_catalog.items():
            if item[0] in exclude:
                continue
            if self._image_domains and not _host_allowed(item[1], self._image_domains):
                # A retained image from an earlier, wider search cannot answer
                # a restricted one. It stays held, never active.
                continue
            slot = self._latest_candidate_slots.get(item[0])
            if slot is None:
                older.append(item)
            else:
                by_target.setdefault(slot, []).append(item)
        passes: list[tuple[int, int, tuple[tuple[str, str], ProviderImageCandidate]]] = []
        for slot, group in by_target.items():
            group.sort(key=quality)
            if self._latest_image_targets:
                host_counts: dict[str, int] = {}
                ranked = []
                for item in group:
                    host = bare_host(item[1].source_url).removeprefix("www.")
                    repeats = host_counts.get(host, 0)
                    host_counts[host] = repeats + 1
                    score = quality(item)
                    ranked.append(((*score[:3], repeats, *score[3:]), item))
                group = [item for _score, item in sorted(ranked, key=lambda entry: entry[0])]
            passes.extend((depth, slot, item) for depth, item in enumerate(group))
        passes.sort(key=lambda entry: (entry[0], entry[1]))
        older.sort(key=quality)
        return [item for _depth, _slot, item in passes] + older

    async def _prepare_images(self) -> tuple[ResearchFailure, ...]:
        """Show the latest cohort, falling back to usable older candidates.

        Already-prepared candidates are retained without refetching and newly
        active ones are fetched. Previously inspected images remain held for
        composition, while unused, uninspected replacements can be released.
        """

        if self.service.image_service is None:
            return ()
        limit = ResearchLimits.for_mode(
            self.mode, visual_intent=self._visual_intent
        ).max_model_images
        if limit <= 0:
            await self._retain_active(())
            return ()

        failures: list[ResearchFailure] = []
        unusable = self._unusable_candidate_keys
        fetch_budget = self.service.max_candidate_pool
        while fetch_budget > 0:
            window = [key for key, _candidate in self._ranked_catalog(exclude=unusable)][:limit]
            missing = [key for key in window if key not in self._prepared_by_key]
            if not missing:
                break
            batch = missing[:fetch_budget]
            fetch_budget -= len(batch)
            batch_failures, rejected = await self._fetch_candidates(batch)
            failures.extend(batch_failures)
            if not rejected:
                break
            # A candidate that was attempted and did not become usable never
            # will be, so step past it -- for this pass and every later one.
            unusable |= rejected

        unprepared = self._candidate_catalog.keys() - self._prepared_by_key.keys()
        active = [key for key, _candidate in self._ranked_catalog(exclude=unprepared)]
        await self._retain_active(tuple(active[:limit]))
        return tuple(failures)

    async def _fetch_candidates(
        self, keys: Sequence[tuple[str, str]]
    ) -> tuple[list[ResearchFailure], set[tuple[str, str]]]:
        """Fetch, validate, and prepare one batch. Returns failures and losers.

        The loser set is every key that did not become a prepared image, for
        any reason -- unreachable, oversized, duplicate, or never attempted
        because the download budget ran out.
        """

        candidates = [(key, self._candidate_catalog[key]) for key in keys]
        download_lock = asyncio.Lock()
        next_candidate = 0
        reserved_bytes = 0
        outcomes: list[
            tuple[int, tuple[str, str], ProviderImageCandidate, Any, str | None, str]
        ] = []
        per_image_limit = max(
            1,
            int(
                getattr(
                    self.service.image_service,
                    "max_bytes",
                    self.service.max_download_bytes,
                )
            ),
        )

        async def fetch_worker() -> None:
            nonlocal next_candidate, reserved_bytes
            while True:
                async with download_lock:
                    remaining_bytes = (
                        self.service.max_download_bytes
                        - self._downloaded_image_bytes
                        - reserved_bytes
                    )
                    if next_candidate >= len(candidates) or remaining_bytes <= 0:
                        return
                    index = next_candidate
                    key, candidate = candidates[index]
                    next_candidate += 1
                    allowance = min(per_image_limit, remaining_bytes)
                    reserved_bytes += allowance
                image = None
                failure_code = None
                fetched_url = candidate.image_url
                # The publication rendition first; the provider's smaller copy
                # only if that one is unreachable, so hotlink protection costs
                # resolution rather than the whole candidate.
                for url in _fetch_order(candidate):
                    try:
                        image = await self.service.image_service.fetch_url(
                            url,
                            provider=candidate.provider,
                            max_bytes=allowance,
                        )
                    except Exception as exc:
                        failure_code = str(getattr(exc, "reason", "fetch_failed"))
                        continue
                    fetched_url = url
                    failure_code = None
                    break
                async with download_lock:
                    reserved_bytes -= allowance
                    if image is not None:
                        byte_size = len(image.content)
                        if byte_size > allowance:
                            image = None
                            failure_code = "size"
                        else:
                            self._downloaded_image_bytes += byte_size
                    outcomes.append((index, key, candidate, image, failure_code, fetched_url))

        await asyncio.gather(
            *(
                fetch_worker()
                for _ in range(min(self.service.max_image_concurrency, len(candidates)))
            )
        )
        self._omitted_image_count += len(candidates) - len(outcomes)
        failures: list[ResearchFailure] = []
        rejected = {key for key, _candidate in candidates}
        for _index, key, candidate, fetched, failure_code, fetched_url in sorted(
            outcomes, key=lambda outcome: outcome[0]
        ):
            source = self.source_registry.resolve(candidate.source_url)
            if failure_code is not None or fetched is None:
                self._omitted_image_count += 1
                failures.append(
                    ResearchFailure(
                        operation="image_fetch",
                        provider=candidate.provider,
                        code=(failure_code or "source_missing")[:64],
                        retryable=False,
                        source_id=source.source_id if source is not None else None,
                    )
                )
                continue

            byte_size = len(fetched.content)
            digest = hashlib.sha256(fetched.content).hexdigest()
            if digest in self._image_digests:
                self._omitted_image_count += 1
                continue
            preview = downscale_for_model(fetched)
            # Held previews, not active ones: during a replacement pass the
            # outgoing image is still held, so this is conservative by up to
            # one window. It fails safe -- the model is never sent more bytes
            # than the budget allows.
            if (
                self._downloaded_image_bytes > self.service.max_download_bytes
                or self._model_image_bytes + len(preview.content) > self.service.max_model_bytes
            ):
                self._omitted_image_count += 1
                continue

            if source is None:
                admitted = self.source_registry.admit(
                    (
                        ProviderSource(
                            provider=candidate.provider,
                            url=candidate.source_url,
                            title=candidate.title,
                            snippet=candidate.description,
                            rank=candidate.rank,
                            query_index=self._operation_index,
                            published_at=candidate.published_at,
                        ),
                    ),
                    max_new_sources=max(
                        0, self._image_catalog_capacity - self._admitted_image_sources
                    ),
                )
                self._admitted_image_sources += len(admitted)
                self._image_only_source_ids.update(record.source_id for record in admitted)
                source = self.source_registry.resolve(candidate.source_url)
                if source is None:
                    self._omitted_image_count += 1
                    failures.append(
                        ResearchFailure(
                            operation="image_search",
                            provider=candidate.provider,
                            code="image_source_capacity",
                            retryable=False,
                        )
                    )
                    continue

            persisted = await self.service.image_service.register(
                conversation_id=UUID(self.scope.conversation_id),
                user_id=UUID(self.scope.user_id),
                upstream_url=fetched_url,
                expected_mime=fetched.media_type,
                provider=candidate.provider,
                cached=fetched,
                expires_at=self.service.now() + self.service.pending_image_ttl,
            )
            # Never derived from len(prepared_images): with eviction that would
            # rebind a retired ID to different bytes.
            candidate_id = f"I{self._next_candidate_index}"
            self._next_candidate_index += 1
            delivery_url = f"/web-images/{persisted.id}"
            record = ImageCandidateRecord(
                candidate_id=candidate_id,
                source_id=source.source_id,
                delivery_url=delivery_url,
                mime_type=fetched.media_type,
                width=fetched.width,
                height=fetched.height,
                byte_size=byte_size,
                digest=digest,
                title=candidate.title,
                description=candidate.description,
                provider=candidate.provider,
                source_domain=candidate.source_domain,
            )
            rich_item = ImageRichItem(
                id=f"image:web:{persisted.id}",
                type=RichItemType.image,
                source="image_search",
                title=candidate.title,
                alt_text=str(candidate.description or candidate.title or GENERIC_IMAGE_ALT_TEXT),
                payload={
                    "url": delivery_url,
                    "mime_type": fetched.media_type,
                    "source_url": str(source.url),
                    "width": fetched.width,
                    "height": fetched.height,
                    "description": candidate.description,
                },
                provenance={
                    "provider": candidate.provider,
                    "source_id": source.source_id,
                },
            ).model_dump(mode="json", exclude_none=True)
            # ``key`` is absent by construction: it came from ``missing``,
            # which filters out anything already prepared. Overwriting here
            # would leak a reference and double-count ``_model_image_bytes``.
            self._prepared_by_key[key] = PreparedImage(
                record=record,
                reference_id=persisted.id,
                content=fetched.content,
                rich_item=rich_item,
                preview=preview.content,
                preview_mime=preview.media_type,
                catalog_key=key,
            )
            self._image_digests.add(digest)
            self._model_image_bytes += len(preview.content)
            rejected.discard(key)
        return failures, rejected

    async def _retain_active(self, keys: Sequence[tuple[str, str]]) -> None:
        """Rotate the vision window; retain inspected media until closeout."""

        keep = set(keys)
        evicted = [
            (key, prepared)
            for key, prepared in self._prepared_by_key.items()
            if key not in keep and prepared.record.candidate_id not in self._presented_candidate_ids
        ]
        for key, prepared in evicted:
            del self._prepared_by_key[key]
            self._image_digests.discard(prepared.record.digest)
            self._model_image_bytes -= len(prepared.preview)
        # Insertion order is priority order, so the evidence blocks and the
        # bundle both present the best candidates first.
        self.prepared_images = {
            self._prepared_by_key[key].record.candidate_id: self._prepared_by_key[key]
            for key in keys
        }
        released = [prepared.reference_id for _key, prepared in evicted]
        if released and self.service.image_service is not None:
            try:
                await self.service.image_service.release_references(
                    released,
                    user_id=UUID(self.scope.user_id),
                    conversation_id=UUID(self.scope.conversation_id),
                )
            except Exception:
                # A database write in the middle of a successful search must
                # not throw the search away. The state above is already
                # mutated, so the references leak either way; the periodic
                # expiry sweep is what actually reclaims them.
                logger.warning(
                    "web image reference release failed during eviction count=%d",
                    len(evicted),
                    exc_info=True,
                )

    @property
    def answer_sources(self) -> tuple[SourceRecord, ...]:
        """The published view for an answer that cited nothing image-only."""

        return self.published_sources()

    def published_sources(self, cited_source_ids: Sequence[str] = ()) -> tuple[SourceRecord, ...]:
        """Sources worth showing a reader.

        Include text and opened pages, cited pages, and active images from a
        combined search. Illustration-only candidates do not trigger a citation
        repair when the model leaves them out of the answer.

        The registry preserves previously offered image pages after their
        images leave the vision window. Explicitly cited pages remain published
        so references to retained images cannot produce dangling citations.
        """

        active = (
            {prepared.record.source_id for prepared in self.prepared_images.values()}
            if self._publish_active_image_sources
            else set()
        )
        cited = set(cited_source_ids)
        return tuple(
            record
            for record in self.source_registry.records
            if record.source_id not in self._image_only_source_ids
            or record.source_id in active
            or record.source_id in cited
            or record.status == "opened"
        )

    @property
    def latest_image_query(self) -> str | None:
        """The literal visual subject the most recent image search asked for."""

        return self._latest_image_query

    @property
    def latest_image_objective(self) -> str | None:
        return self._latest_image_objective

    @property
    def latest_image_targets(self) -> tuple[ImageSearchTarget, ...]:
        """The named targets of the most recent image search, when it was a batch."""

        return self._latest_image_targets

    def model_evidence_blocks(self) -> list[dict[str, Any]]:
        # Offering the pixels is what makes a candidate composable; a textual
        # ``I#`` label alone is not inspection.
        self._presented_candidate_ids.update(self.prepared_images)
        blocks: list[dict[str, Any]] = []
        for candidate_id, prepared in self.prepared_images.items():
            record = prepared.record
            head = (
                f"Image candidate {candidate_id}; source {record.source_id}; "
                f"{record.width}x{record.height}; "
                f"domain {record.source_domain or 'unknown'}."
            )
            target = self._candidate_targets.get(prepared.catalog_key)
            if target is None:
                label = f"{head} Select it only if its visible content supports the answer."
            else:
                label = (
                    f"{head}\nRequested subject: {target.label}. "
                    f"Requested visual: {target.query}. "
                    "Inspect the subject and use this image beside a passage it illustrates. "
                    "The query is a search hint; follow the user's visual requirements."
                )
            blocks.extend(
                (
                    {
                        "type": "text",
                        "text": label,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                f"data:{prepared.preview_mime};base64,"
                                f"{base64.b64encode(prepared.preview).decode('ascii')}"
                            ),
                            "detail": "low",
                        },
                    },
                )
            )
        for candidate_id, prepared in self._held_images().items():
            if candidate_id not in self.prepared_images:
                target = self._candidate_targets.get(prepared.catalog_key)
                requested = f" Requested subject: {target.label}." if target is not None else ""
                blocks.append(
                    {
                        "type": "text",
                        "text": (
                            f"Previously inspected image {candidate_id}; "
                            f"source {prepared.record.source_id}; "
                            f"title {(prepared.record.title or '')[:200]!r}.{requested} "
                            "Still available for selection or composition with current images "
                            "if its previously inspected content supports the answer."
                        ),
                    }
                )
        return blocks

    # -- composed figures ----------------------------------------------------

    def known_image(self, candidate_id: str) -> PreparedImage | None:
        """An active candidate or retained, previously inspected image."""
        return self._held_images().get(candidate_id)

    def figure_images(self, candidate_ids: Sequence[str]) -> list[PreparedImage]:
        """Resolve the candidates a figure may be composed from.

        Only candidates whose pixels reached a vision-capable attempt qualify,
        and only while the latest attempt could see images: a textual ``I#``
        label alone is not inspection.

        Raises:
            SourceFigureError: with a message the model can act on.
        """
        if not self._presented_candidate_ids:
            raise SourceFigureError("no image has been shown to you yet; inspect images first")
        images: list[PreparedImage] = []
        for candidate_id in candidate_ids:
            prepared = self.known_image(candidate_id)
            if prepared is None:
                raise SourceFigureError(f"unknown image {candidate_id}; use an offered I# id")
            if candidate_id not in self._presented_candidate_ids:
                raise SourceFigureError(
                    f"image {candidate_id} was not shown to you yet; inspect it before composing"
                )
            images.append(prepared)
        return images

    def pin_figure(self, figure_id: str, candidate_ids: Sequence[str]) -> None:
        """Keep a figure's media past later searches until the turn finishes."""
        self._figure_dependencies[figure_id] = tuple(candidate_ids)

    @property
    def figure_ids(self) -> frozenset[str]:
        return frozenset(self._figure_dependencies)

    def _held_images(self) -> dict[str, PreparedImage]:
        return {
            prepared.record.candidate_id: prepared for prepared in self._prepared_by_key.values()
        }

    async def finish(
        self,
        selected_candidate_ids: Sequence[str],
        *,
        selected_figure_ids: Sequence[str] = (),
    ) -> ResearchCloseout:
        """Keep the media the answer placed and release the rest, once each.

        A placed figure selects its dependencies; an invented or unplaced
        figure id selects nothing. Selected media stay pending until message
        persistence marks them selected; if that never happens the pending
        TTL reclaims them.
        """
        held = self._held_images()
        figure_candidates = [
            candidate_id
            for figure_id in selected_figure_ids
            for candidate_id in self._figure_dependencies.get(figure_id, ())
        ]
        selected = tuple(
            dict.fromkeys(
                candidate_id
                for candidate_id in (*selected_candidate_ids, *figure_candidates)
                if candidate_id in held
            )
        )
        kept_refs = {held[candidate_id].reference_id for candidate_id in selected}
        released_refs = list(
            dict.fromkeys(
                prepared.reference_id
                for prepared in held.values()
                if prepared.reference_id not in kept_refs
            )
        )
        scope = {
            "user_id": UUID(self.scope.user_id),
            "conversation_id": UUID(self.scope.conversation_id),
        }
        if released_refs:
            await self.service.image_service.release_references(released_refs, **scope)
        self._closed = True
        if self.service.metrics is not None:
            with suppress(Exception):
                self.service.metrics.record(
                    operation="finish",
                    mode=self.mode,
                    outcome="selected" if selected else "released",
                    visual_intent=self._visual_intent,
                )
        return ResearchCloseout(selected_candidate_ids=selected)

    async def abort(self) -> None:
        await self._close_releasing(self._held_images().values())

    async def suspend(self) -> None:
        """Close for an approval pause, keeping what a composed figure needs.

        The figure's descriptor is checkpointed on its tool message, so the
        resumed answer may still place it; its media stay pending, and the
        pending TTL reclaims them if the turn is never resumed. Everything
        else is released: a resumed run's fresh session cannot select it.
        """
        figure_media = {
            candidate_id
            for dependencies in self._figure_dependencies.values()
            for candidate_id in dependencies
        }
        await self._close_releasing(
            prepared
            for candidate_id, prepared in self._held_images().items()
            if candidate_id not in figure_media
        )

    async def _close_releasing(self, images: Iterable[PreparedImage]) -> None:
        if self._closed or self.service.image_service is None:
            return
        references = list(dict.fromkeys(prepared.reference_id for prepared in images))
        if references:
            await self.service.image_service.release_references(
                references,
                user_id=UUID(self.scope.user_id),
                conversation_id=UUID(self.scope.conversation_id),
            )
        self._closed = True
        if self.service.metrics is not None:
            with suppress(Exception):
                self.service.metrics.record(
                    operation="finish",
                    mode=self.mode,
                    outcome="released",
                    visual_intent=self._visual_intent,
                )

    async def _search_image_targets(
        self, request: ResearchRequest
    ) -> tuple[tuple[TargetCohort, ...], tuple[ResearchFailure, ...], tuple[str, ...]]:
        """Discover one cohort per named target, sequentially and within budget.

        Reuse completed targets and keep their cohorts when capacity runs out.
        Recover once from a short provider reset within the existing batch
        deadline and attempt allowance.
        """

        started = self.service.clock()
        cohorts: list[TargetCohort] = []
        failures: list[ResearchFailure] = []
        providers: list[str] = []
        stop_code: str | None = None
        stop_batch = False
        for target in request.image_targets:
            query_key = _target_cache_key(request, target)
            if query_key in self._attempted_target_queries:
                held = self._target_results.get(query_key)
                if held:
                    cohorts.append((target, held))
                continue
            for attempt in range(2):
                if self._image_target_attempts >= _MAX_IMAGE_TARGET_ATTEMPTS:
                    stop_code = "image_target_limit"
                    break
                remaining = await self._pace_target_start(started)
                if remaining <= 0:
                    stop_code = "image_target_deadline"
                    break
                outcome = await self._attempt_target(request, target, query_key, remaining)
                if outcome is None:
                    stop_code = "image_target_deadline"
                    break
                value, call_failures, used, invoked = outcome
                providers.extend(used)
                rate_limit = next(
                    (failure for failure in call_failures if failure.code in _RATE_LIMIT_CODES),
                    None,
                )
                if (
                    not value
                    and attempt == 0
                    and rate_limit is not None
                    and rate_limit.retryable
                    and rate_limit.retry_after_seconds is not None
                    and self._image_target_attempts < _MAX_IMAGE_TARGET_ATTEMPTS
                ):
                    wait = max(_IMAGE_TARGET_INTERVAL, rate_limit.retry_after_seconds)
                    if self.service.clock() - started + wait < _IMAGE_TARGET_DEADLINE:
                        await self.service.sleep(wait)
                        continue
                failures.extend(call_failures)
                if value:
                    cohorts.append((target, value))
                stop_batch = not invoked or (not value and rate_limit is not None)
                break
            if stop_code or stop_batch:
                break
        if stop_code is not None:
            failures.append(
                ResearchFailure(
                    operation="image_search",
                    provider="server",
                    code=stop_code,
                    retryable=False,
                )
            )
        return tuple(cohorts), tuple(failures), tuple(dict.fromkeys(providers))

    def _batch_left_targets_open(self, request: ResearchRequest) -> bool:
        """Whether a batch ended with targets a resubmission could still search.

        A target cut off by the deadline, a rate limit, or an open breaker is
        not marked attempted. Once the session's attempts are spent, nothing a
        resubmission does can search it, so the batch counts as finished.
        """

        if not request.image_targets or self._image_target_attempts >= _MAX_IMAGE_TARGET_ATTEMPTS:
            return False
        return any(
            _target_cache_key(request, target) not in self._attempted_target_queries
            for target in request.image_targets
        )

    async def _attempt_target(
        self,
        request: ResearchRequest,
        target: ImageSearchTarget,
        query_key: str,
        remaining: float,
    ) -> (
        tuple[
            tuple[ProviderImageCandidate, ...],
            tuple[ResearchFailure, ...],
            tuple[str, ...],
            bool,
        ]
        | None
    ):
        """One target through the provider chain. ``None`` means the deadline hit."""

        target_request = request.model_copy(
            update={
                "image_query": target.query,
                "image_targets": (),
                "allow_image_domain_probe": False,
            }
        )
        attempts_before = self._image_target_attempts
        self._attempted_target_queries.add(query_key)
        deadline = asyncio.timeout(remaining)
        try:
            async with deadline:
                value, failures, used = await self._call_chain(
                    self.resolver.images,
                    operation="image_search",
                    invoke=lambda provider: self._charged_target_call(provider, target_request),
                    attempts=1,
                )
        except BaseException as exc:
            # A deadline or a cancellation is not the provider's answer, so the
            # query stays askable; the slot it spent stays charged.
            self._attempted_target_queries.discard(query_key)
            if isinstance(exc, TimeoutError) and deadline.expired():
                return None
            raise
        invoked = self._image_target_attempts != attempts_before
        cohort = tuple(value or ())
        if not invoked or (not cohort and any(failure.retryable for failure in failures)):
            # No provider ran (every breaker open), or it failed transiently
            # (rate limit, timeout): either way the subject is still open.
            self._attempted_target_queries.discard(query_key)
        if cohort:
            self._target_results[query_key] = cohort
        return cohort, failures, used, invoked

    async def _pace_target_start(self, started: float) -> float:
        """Wait out the start spacing; return the deadline seconds left after it."""

        clock = self.service.clock
        if self._last_target_start is not None:
            wait = _IMAGE_TARGET_INTERVAL - (clock() - self._last_target_start)
            if wait >= _IMAGE_TARGET_DEADLINE - (clock() - started):
                return 0.0
            if wait > 0:
                await self.service.sleep(wait)
        return _IMAGE_TARGET_DEADLINE - (clock() - started)

    def _charged_target_call(
        self, provider: Any, request: ResearchRequest
    ) -> Awaitable[tuple[ProviderImageCandidate, ...]]:
        """Charge one attempt slot immediately before the provider is invoked."""

        self._image_target_attempts += 1
        self._last_target_start = self.service.clock()
        return provider.search(request)

    async def _call_chain(
        self,
        providers: Sequence[Any],
        *,
        operation: str,
        invoke: Callable[[Any], Awaitable[T]],
        attempts: int = 2,
        retry_timeouts: bool = True,
    ) -> tuple[T | tuple[Any, ...], tuple[ResearchFailure, ...], tuple[str, ...]]:
        failures: list[ResearchFailure] = []
        used: list[str] = []
        for provider in providers:
            name = str(provider.name)
            health_key = str(provider.health_key)
            used.append(name)
            if self.service.health.is_open(health_key):
                failures.append(
                    ResearchFailure(
                        operation=operation,
                        provider=name,
                        code="circuit_open",
                        retryable=True,
                    )
                )
                continue
            for attempt in range(attempts):
                try:
                    value = await invoke(provider)
                    self.service.health.record_success(health_key)
                    if value:
                        return value, tuple(failures), tuple(used)
                    break
                except ProviderFailure as exc:
                    failures.append(
                        ResearchFailure(
                            operation=operation,
                            provider=exc.provider,
                            code=exc.code,
                            retryable=exc.retryable,
                            retry_after_seconds=exc.retry_after_seconds,
                        )
                    )
                    if exc.retryable:
                        self.service.health.record_failure(health_key)
                    if not exc.retryable or attempt == attempts - 1:
                        break
                    if exc.code == "timeout" and not retry_timeouts:
                        # A second wait would outlast the time the tool call is given.
                        break
                    delayed = self.service.retry_backoff(attempt)
                    if inspect.isawaitable(delayed):
                        await delayed
        return (), tuple(failures), tuple(used)

    def _bundle(
        self,
        operation_index: int,
        *,
        operation_source_ids: tuple[str, ...] = (),
        visual_intent: VisualIntent | None = None,
        failures: tuple[ResearchFailure, ...] = (),
        providers: tuple[str, ...] = (),
        pages: tuple[PageOutcome, ...] = (),
        found: bool = False,
    ) -> WebEvidenceBundle:
        if visual_intent is not None and (
            self._visual_intent == "none" or visual_intent == "gallery"
        ):
            self._visual_intent = visual_intent
        return WebEvidenceBundle(
            status=_operation_status(found=found, failed=bool(failures)),
            mode=self.mode,
            visual_intent=self._visual_intent,
            operation_index=operation_index,
            sources=self.source_registry.records,
            pages=pages,
            images=tuple(prepared.record for prepared in self.prepared_images.values()),
            operation_source_ids=operation_source_ids,
            failures=failures,
            providers_used=providers,
            omitted_source_count=len(self._omitted_source_urls),
            omitted_image_count=self._omitted_image_count,
        )


__all__ = [
    "ProviderHealthRegistry",
    "PreparedImage",
    "ResearchCloseout",
    "WebResearchService",
    "WebResearchSession",
]
