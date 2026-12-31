"""Small, provider-neutral contracts for one turn's web evidence."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from app.ai.web_query_contract import Freshness, SearchTopic

ResearchMode = Literal["none", "quick", "agentic"]
VisualIntent = Literal["none", "figure", "comparison", "gallery"]
SourceStatus = Literal["search_result", "opened", "snippet_only"]
EvidenceStatus = Literal["success", "partial", "empty", "failed"]

_IMAGE_MIME_PATTERN = r"^image/(png|jpeg|webp|gif)$"
_DELIVERY_PATTERN = (
    r"^/web-images/[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-"
    r"[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$"
)


#: Text results requested per search, by research depth.
_TEXT_SOURCE_LIMITS: dict[str, int] = {"none": 0, "quick": 5, "agentic": 8}
#: Images the answer model may be shown, by the visual evidence it asked for.
_IMAGE_LIMITS: dict[str, int] = {"none": 0, "figure": 4, "comparison": 4, "gallery": 8}


def image_capacity(mode: ResearchMode, visual_intent: VisualIntent) -> int:
    """Images admissible for one mode and intent."""

    if mode == "none":
        return 0
    return _IMAGE_LIMITS[visual_intent]


def source_capacity(mode: ResearchMode, visual_intent: VisualIntent) -> int:
    """Per-search text ceiling plus that intent's image share.

    Only ``ResearchLimits.for_mode`` still calls this, and always with
    ``visual_intent="none"`` -- so in practice it returns the search ceiling. The
    session owns registry capacity now: a text quota, a candidate-catalog
    quota, and headroom for page opens, none of which this function can see.
    """

    return _TEXT_SOURCE_LIMITS[mode] + image_capacity(mode, visual_intent)


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ResearchScope(FrozenModel):
    conversation_id: str = Field(min_length=1, max_length=160)
    user_id: str = Field(min_length=1, max_length=160)
    logical_turn_id: str = Field(min_length=1, max_length=160)
    device_id: str | None = Field(default=None, max_length=160)


#: Entries one batched image request may name. One target is a waste of a batch
#: (``image_query`` already covers it); more than six outruns the gallery window.
MIN_IMAGE_TARGETS = 2
MAX_IMAGE_TARGETS = 6
TextQuery = Annotated[str, Field(min_length=3, max_length=400)]


class ImageSearchTarget(FrozenModel):
    """One answer entry that deserves its own image, and the search to find it."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    label: str = Field(min_length=1, max_length=100)
    query: str = Field(min_length=2, max_length=300)


def normalize_target_text(value: str) -> str:
    """Case-folded, whitespace-collapsed form used to compare target entries."""

    return " ".join(str(value).casefold().split())


def validate_image_request(
    targets: tuple[ImageSearchTarget, ...],
    image_query: str | None,
    *,
    visual_intent: VisualIntent,
    search_text: bool,
) -> None:
    """Shared by the research contract and the model-facing tool schema."""

    has_image_query = bool(str(image_query or "").strip())
    if not search_text and not (targets or has_image_query or visual_intent != "none"):
        raise ValueError("search_text=false requires image_query, image_targets, or visual_intent")
    if not targets:
        return
    if not MIN_IMAGE_TARGETS <= len(targets) <= MAX_IMAGE_TARGETS:
        raise ValueError(
            f"image_targets must hold {MIN_IMAGE_TARGETS} to {MAX_IMAGE_TARGETS} entries; "
            "use image_query for a single subject"
        )
    if has_image_query:
        raise ValueError("set image_query or image_targets, not both")
    for field in ("label", "query"):
        values = [normalize_target_text(getattr(target, field)) for target in targets]
        if len(values) != len(set(values)):
            raise ValueError(f"image_targets contains a duplicate {field}")


def validate_text_queries(queries: tuple[str, ...], *, search_text: bool) -> None:
    """Shared by the research contract and the model-facing tool schema."""

    if queries and not search_text:
        raise ValueError("text_queries requires search_text=true")
    if len({normalize_target_text(query) for query in queries}) != len(queries):
        raise ValueError("text_queries must be distinct")


class ResearchRequest(FrozenModel):
    query: str = Field(min_length=3, max_length=400)
    objective: str = Field(min_length=3, max_length=500)
    mode: ResearchMode = "quick"
    freshness: Freshness = "timeless"
    topic: SearchTopic = "general"
    max_results: int = Field(default=5, ge=1)
    start_date: date | None = None
    end_date: date | None = None
    locale: str | None = Field(default=None, max_length=32)
    include_domains: tuple[str, ...] = ()
    search_text: bool = True
    text_queries: tuple[TextQuery, ...] = Field(default=(), max_length=4)
    visual_intent: VisualIntent = "none"
    image_query: str | None = Field(default=None, max_length=300)
    image_targets: tuple[ImageSearchTarget, ...] = ()
    #: Server-internal. A batched target request is one provider attempt per
    #: target, so the image adapter's supplemental ``site:`` probe is skipped.
    allow_image_domain_probe: bool = True

    @model_validator(mode="after")
    def validate_images(self) -> ResearchRequest:
        validate_text_queries(self.text_queries, search_text=self.search_text)
        validate_image_request(
            self.image_targets,
            self.image_query,
            visual_intent=self.visual_intent,
            search_text=self.search_text,
        )
        return self


class ProviderSource(FrozenModel):
    provider: str = Field(min_length=1, max_length=64)
    url: str = Field(min_length=1, max_length=4096)
    title: str | None = Field(default=None, max_length=500)
    snippet: str | None = Field(default=None, max_length=4000)
    rank: int = Field(ge=1)
    query_index: int = Field(ge=1)
    published_at: datetime | None = None


class SourceRecord(FrozenModel):
    source_id: str = Field(pattern=r"^S[1-9][0-9]*$")
    url: HttpUrl
    title: str | None = Field(default=None, max_length=500)
    snippet: str | None = Field(default=None, max_length=4000)
    status: SourceStatus
    published_at: datetime | None = None
    provider: str = Field(min_length=1, max_length=64)
    query_index: int = Field(ge=1)


class ProviderImageCandidate(FrozenModel):
    provider: str = Field(min_length=1, max_length=64)
    #: The image to publish: the largest rendition the provider named.
    image_url: str = Field(min_length=1, max_length=4096)
    #: A smaller rendition of the same image, when the provider offers one. Used
    #: as the fetch fallback, so a hotlink-protected original still yields a
    #: candidate rather than nothing.
    preview_url: str | None = Field(default=None, max_length=4096)
    source_url: str = Field(min_length=1, max_length=4096)
    title: str | None = Field(default=None, max_length=500)
    description: str | None = Field(default=None, max_length=1000)
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    rank: int = Field(ge=1)
    published_at: datetime | None = None
    #: The provider's own relevance grading, carried verbatim and lowercased.
    #: Deliberately not an enum: Brave's vocabulary may grow, and the session
    #: ranking maps only the values it knows, treating the rest as unknown.
    confidence: str | None = Field(default=None, max_length=32)
    #: Host of the page the image was found on, for provenance comparison.
    source_domain: str | None = Field(default=None, max_length=253)


class ImageCandidateRecord(FrozenModel):
    candidate_id: str = Field(pattern=r"^I[1-9][0-9]*$")
    source_id: str = Field(pattern=r"^S[1-9][0-9]*$")
    delivery_url: str = Field(pattern=_DELIVERY_PATTERN)
    mime_type: str = Field(pattern=_IMAGE_MIME_PATTERN)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    byte_size: int = Field(ge=1)
    digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    title: str | None = Field(default=None, max_length=500)
    description: str | None = Field(default=None, max_length=1000)
    provider: str = Field(min_length=1, max_length=64)
    #: Normalized host of the page the image came from. Server-known and safe
    #: to show the answer model as a label, unlike the retrieved title.
    source_domain: str | None = Field(default=None, max_length=253)


class ResearchFailure(FrozenModel):
    operation: Literal["search", "open", "image_search", "image_fetch"]
    provider: str = Field(min_length=1, max_length=64)
    code: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    retryable: bool = False
    retry_after_seconds: int | None = Field(default=None, ge=0, exclude=True)
    source_id: str | None = Field(default=None, pattern=r"^S[1-9][0-9]*$")


class PageOpenFailure(FrozenModel):
    """One page a provider answered for without its content."""

    url: str = Field(min_length=1, max_length=4096)
    code: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    retryable: bool = False


class PageOpenResult(FrozenModel):
    """What a provider returned for one batch of pages: the read and the unread."""

    sources: tuple[ProviderSource, ...] = ()
    failed: tuple[PageOpenFailure, ...] = ()


class PageOutcome(FrozenModel):
    """What became of one page an open operation was asked for."""

    requested_url: str = Field(min_length=1, max_length=4096)
    #: Where the provider ended up, when that is another address.
    resolved_url: str | None = Field(default=None, max_length=4096)
    status: Literal["opened", "failed", "reused"]
    source_id: str | None = Field(default=None, pattern=r"^S[1-9][0-9]*$")
    error_code: str | None = Field(default=None, max_length=64, pattern=r"^[a-z0-9_]+$")
    retryable: bool | None = None


class WebEvidenceBundle(FrozenModel):
    #: How *this* operation went. ``sources`` is the whole turn's evidence, so
    #: it says nothing about the operation.
    status: EvidenceStatus
    mode: ResearchMode
    visual_intent: VisualIntent
    operation_index: int = Field(ge=1)
    sources: tuple[SourceRecord, ...] = ()
    images: tuple[ImageCandidateRecord, ...] = ()
    failures: tuple[ResearchFailure, ...] = ()
    providers_used: tuple[str, ...] = ()
    reused: bool = False
    #: The sources *this* operation newly contributed, as opposed to the whole
    #: turn's registry in ``sources``. Explicit rather than inferred from
    #: ``query_index``, because an opened page belongs to the operation that
    #: opened it even though it was admitted by an earlier search.
    operation_source_ids: tuple[str, ...] = ()
    #: One entry per distinct page an open operation was asked for, in order.
    pages: tuple[PageOutcome, ...] = ()
    omitted_source_count: int = Field(default=0, ge=0)
    omitted_image_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_membership_and_limits(self) -> WebEvidenceBundle:
        source_ids = [source.source_id for source in self.sources]
        image_ids = [image.candidate_id for image in self.images]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("duplicate source ID")
        if len(image_ids) != len(set(image_ids)):
            raise ValueError("duplicate image candidate ID")
        known_sources = set(source_ids)
        if len(self.operation_source_ids) != len(set(self.operation_source_ids)):
            raise ValueError("duplicate operation source ID")
        if not set(self.operation_source_ids).issubset(known_sources):
            raise ValueError("operation source ID is not in sources")
        for image in self.images:
            if image.source_id not in known_sources:
                raise ValueError(f"image {image.candidate_id} has unknown source {image.source_id}")

        # No source ceiling here. Runtime capacity is session-configured as a
        # text quota plus a candidate-catalog quota; duplicating a smaller
        # one-cohort limit in the contract would reject valid bounded sessions.
        # The registry is the stable citation store, not the published list.
        image_limit = image_capacity(self.mode, self.visual_intent)
        if len(self.images) > image_limit:
            raise ValueError(f"image limit for {self.visual_intent} is {image_limit}")
        return self


__all__ = [
    "EvidenceStatus",
    "ImageCandidateRecord",
    "ImageSearchTarget",
    "MAX_IMAGE_TARGETS",
    "MIN_IMAGE_TARGETS",
    "PageOpenFailure",
    "PageOpenResult",
    "PageOutcome",
    "ProviderImageCandidate",
    "ProviderSource",
    "ResearchFailure",
    "ResearchMode",
    "ResearchRequest",
    "ResearchScope",
    "SourceRecord",
    "SourceStatus",
    "VisualIntent",
    "WebEvidenceBundle",
    "image_capacity",
    "normalize_target_text",
    "source_capacity",
    "validate_image_request",
    "validate_text_queries",
]
