from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple
from uuid import UUID

import regex
from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from app.ai.tool_execution import apply_tool_output_offload, build_tool_artifact
from app.ai.tool_result_rendering import ResultStatus
from app.ai.utils import make_json_safe
from app.core.mcp_adapter_utils import invalid_input
from app.observability.rag import rag_metrics
from app.services.rag_evidence import EvidenceAssembler
from app.services.rag_retrieval import RetrievalScope

from ..core.rich_response import (
    ALLOWED_IMAGE_MIME_TYPES,
    RichDisplayPolicy,
    RichItemType,
)
from .rich_image_selection import apply_rich_image_selection
from .schemas import DocumentAction, SearchDocumentsInput
from .tool_error_policy import ToolErrorKind, ToolErrorSummary

logger = logging.getLogger(__name__)

_RAG_ACTION_TOOL_NAMES = {action.value for action in DocumentAction}

_GREP_SECONDS = 1.0
_MAX_MATCHES = 50
_MAX_MATCH_CHARS = 200


def fit_rag_tool_message_content(
    *,
    content: Any,
    allowance: int | None,
    token_counter: Any,
    provider: str,
    model: str,
    tool_call_id: Any,
    tool_name: Any,
) -> tuple[str, int, bool]:
    """Fit one result into its already-reserved empty ToolMessage wrapper.

    Returns ``(model_visible_text, tokens_consumed, omitted)``.

    ``allowance`` is the authoritative model-input remainder in tokens. Pass
    ``None`` when no authoritative allowance was propagated at all: that is an
    *unknown* budget, not a zero-token one, and bounding against zero would
    blank every tool result and starve the loop of its own evidence. In that
    case the result is charged but never replaced.

    A result that does not fit is replaced whole with a compact, constant-size
    JSON omission marker rather than truncated. Splitting JSON, tables, or image
    descriptors yields misleading fragments, and a blank ``ToolMessage`` is
    indistinguishable from an empty-but-successful result, so the model would
    simply call the tool again and spend more budget than the marker costs. The
    caller keeps the complete result in its artifact/blob; only model-visible
    content is bounded here.
    """

    text = str(content or "")

    def content_delta(candidate: str) -> int:
        count_messages = getattr(token_counter, "count_messages", None)
        if callable(count_messages):
            empty = ToolMessage(
                content="",
                tool_call_id=str(tool_call_id or ""),
                name=str(tool_name or "search_documents"),
            )
            actual = ToolMessage(
                content=candidate,
                tool_call_id=str(tool_call_id or ""),
                name=str(tool_name or "search_documents"),
            )
            try:
                empty_count = count_messages(
                    provider=provider,
                    model=model,
                    messages=(empty,),
                )
                actual_count = count_messages(
                    provider=provider,
                    model=model,
                    messages=(actual,),
                )
                return max(0, int(actual_count.tokens) - int(empty_count.tokens))
            except Exception:
                # Counters are duck-typed; one without a usable message-level
                # entry point is handled by the plain-text count below.
                logger.debug("Message-level token delta unavailable", exc_info=True)
        counted = token_counter.count_text(
            provider=provider,
            model=model,
            text=candidate,
        )
        return max(0, int(counted.tokens))

    consumed = content_delta(text)
    if allowance is None or consumed <= max(0, int(allowance)):
        return text, consumed, False

    omission = json.dumps(
        {
            "status": "omitted",
            "reason": "context_budget",
            "tool": str(tool_name or "search_documents"),
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return omission, content_delta(omission), True


def compact_rag_tool_error(
    *,
    error_type: str,
    message: str,
    hint: str,
    retryable: bool = False,
) -> str:
    """Render a compact JSON error payload for RAG document tool failures.

    Matches the model-facing contract produced by ``tool_error_policy`` so the
    model sees one consistent error shape across all tool surfaces.
    """
    summary = ToolErrorSummary(
        error_type=error_type,
        failure_retryable=retryable,
        message=message,
        hint=hint,
        attempts=1,
    )
    return json.dumps(
        summary.model_dict(policy_retry_allowed=True),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def canonicalize_rag_tool_call(tool_call: dict[str, Any]) -> dict[str, Any]:
    """Map direct RAG action tool calls onto the real search_documents tool.

    Some providers may emit enum values from the search_documents schema
    (for example ``grep_document``) as the function name. Those are not
    standalone tools; they are actions handled by search_documents.
    """
    tool_name = str(tool_call.get("name") or "").strip().lower()
    if tool_name not in _RAG_ACTION_TOOL_NAMES:
        return tool_call

    canonical = dict(tool_call)
    args = canonical.get("args")
    canonical_args = dict(args) if isinstance(args, dict) else {}
    canonical_args.setdefault("action", tool_name)
    canonical["name"] = "search_documents"
    canonical["args"] = canonical_args
    return canonical


def _coerce_uuid_text(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return str(UUID(str(value).strip()))
    except (TypeError, ValueError, AttributeError):
        return None


def _normalize_document_reference(value: Any) -> str:
    text = str(value or "").strip().strip("\"'`")
    text = re.sub(r"^\[\s*\d+\s*/\s*\d+\s*\]\s*", "", text)
    text = re.sub(r"^\[\s*(\d+)\s*\]\s*$", r"\1", text)
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    lowered = text.casefold()
    for prefix in ("document id:", "id:", "filename:", "name:"):
        if lowered.startswith(prefix):
            text = text[len(prefix) :].strip()
            break
    return " ".join(text.casefold().split())


def _tool_document_reference(tool_args: dict[str, Any]) -> Any:
    for key in ("document_id", "filename", "name", "document"):
        value = tool_args.get(key)
        if value:
            return value
    return None


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return min(maximum, max(minimum, parsed))


async def _resolve_document_reference(
    *,
    rag_agent: Any,
    document_ref: Any,
    conversation_id: str | None,
    user_id: str | None,
) -> str | None:
    uuid_text = _coerce_uuid_text(document_ref)
    if uuid_text is not None:
        return uuid_text
    if not conversation_id:
        return None

    requested = _normalize_document_reference(document_ref)
    if not requested or requested.isdigit():
        return None
    return await rag_agent.resolve_document_filename(
        requested,
        conversation_id=conversation_id,
        user_id=user_id,
    )


def _build_document_image_candidate(image: dict[str, Any]) -> dict[str, Any] | None:
    """Build a public rich-item candidate from a RAG document image record.

    Returns ``None`` for entries missing a stable id or whose MIME type is not
    in the inline-allowed raster set.
    """
    image_id = image.get("id")
    if not image_id:
        return None
    mime_type = image.get("mime_type") or "image/png"
    if mime_type not in ALLOWED_IMAGE_MIME_TYPES:
        return None
    payload: dict[str, Any] = {"mime_type": mime_type}
    data = image.get("data")
    url = image.get("url")
    if url:
        payload["url"] = str(url)
    elif data:
        payload["data"] = str(data)
    else:
        return None
    caption = image.get("caption")
    if caption:
        payload["description"] = str(caption)
    page = image.get("page_number")
    return {
        "id": f"image:document:{image_id}",
        "type": RichItemType.image.value,
        "source": "rag_document",
        "display_policy": RichDisplayPolicy.inline_only.value,
        "alt_text": str(caption or "Document figure"),
        "title": f"Page {page}" if page is not None else None,
        "payload": payload,
        "provenance": {
            "document_image_id": str(image_id),
            "page_number": page,
        },
    }


def register_document_image_candidates(
    *,
    context: dict[str, Any],
    images: list[dict[str, Any]],
) -> int:
    """Register RAG document images as public rich-item candidates in
    ``context["rich_item_candidates"]``. Returns the number of new entries.

    Candidate ids are derived from the document image row id so they remain
    stable across turns.
    """
    if not images:
        return 0
    existing: list[dict[str, Any]] = list(context.get("rich_item_candidates", []))
    seen_ids = {c.get("id") for c in existing if isinstance(c, dict)}
    added = 0
    for image in images:
        if not isinstance(image, dict):
            continue
        candidate = _build_document_image_candidate(image)
        if candidate is None:
            continue
        if candidate["id"] in seen_ids:
            continue
        existing.append(candidate)
        seen_ids.add(candidate["id"])
        added += 1
    if added:
        context["rich_item_candidates"] = existing
        apply_rich_image_selection(context)
    return added


def merge_agentic_images(
    *,
    context: dict[str, Any],
    new_images: list[dict[str, Any]],
    max_agentic_images: int,
) -> int:
    """Merge images into context['agentic_images'] with dedupe + size cap."""
    if not new_images:
        return 0

    existing = context.get("agentic_images") or []
    existing_ids = {img.get("id") for img in existing if isinstance(img, dict) and img.get("id")}

    added = 0
    for img in new_images:
        if not isinstance(img, dict):
            continue
        img_id = img.get("id")
        if img_id and img_id in existing_ids:
            continue
        existing.append(img)
        if img_id:
            existing_ids.add(img_id)
        added += 1
        if len(existing) >= max_agentic_images:
            break

    if len(existing) > max_agentic_images:
        existing = existing[-max_agentic_images:]

    context["agentic_images"] = existing
    return added


class DocumentActionResult(NamedTuple):
    """What one ``search_documents`` action produced.

    ``evidence`` carries the structured data the UI renders directly: chunks with
    their sources, document listings. Empty when the action has none.
    """

    text: str
    action: str
    evidence: dict[str, Any]
    result_status: ResultStatus


@dataclass(frozen=True)
class _DocumentCall:
    """One validated action, with the server-owned scope it may read in."""

    rag_agent: Any
    request: SearchDocumentsInput
    conversation_id: str
    user_id: str
    context: dict[str, Any]
    max_agentic_images: int

    @property
    def scope(self) -> dict[str, str]:
        return {"user_id": self.user_id, "conversation_id": self.conversation_id}


@dataclass
class _Found:
    text: str = ""
    result_status: ResultStatus = "success"
    evidence: dict[str, Any] = field(default_factory=dict)
    #: Passages that become a bounded evidence pack instead of ``text``.
    candidates: list[dict[str, Any]] = field(default_factory=list)
    repository: Any = None
    retrieval_scope: RetrievalScope | None = None


class _ActionFailedError(Exception):
    """A failure the model is told about, as its compact error text."""

    def __init__(self, kind: ToolErrorKind, message: str, hint: str) -> None:
        super().__init__(
            compact_rag_tool_error(error_type=kind.value, message=message, hint=hint)
        )


def _document_not_found() -> _ActionFailedError:
    # The same words for a missing document and for somebody else's.
    return _ActionFailedError(
        ToolErrorKind.NOT_FOUND,
        "That document was not found in this conversation, or has no readable content there.",
        "List available documents first, then use one by its exact id.",
    )


def _normalized_action(raw: Any) -> str:
    return str(getattr(raw, "value", raw) or "").strip().lower()


def _read_request(action: str, tool_args: dict[str, Any]) -> SearchDocumentsInput:
    """The action's operands, checked before anything is retrieved."""
    try:
        return SearchDocumentsInput.model_validate(
            {
                "action": action,
                "document_id": _tool_document_reference(tool_args),
                "query": tool_args.get("query"),
                "pattern": tool_args.get("pattern"),
                "page": _bounded_int(
                    tool_args.get("page"), default=1, minimum=1, maximum=1_000_000
                ),
                "page_size": _bounded_int(
                    tool_args.get("page_size"), default=10, minimum=1, maximum=25
                ),
                "start_chunk": _bounded_int(
                    tool_args.get("start_chunk"), default=0, minimum=0, maximum=1_000_000
                ),
                "max_chunks": _bounded_int(
                    tool_args.get("max_chunks"), default=8, minimum=1, maximum=20
                ),
            }
        )
    except ValidationError as exc:
        raise _ActionFailedError(
            ToolErrorKind.ARGUMENT,
            str(invalid_input(exc)),
            "Correct the named fields, then call search_documents again.",
        ) from None


async def _document_id(call: _DocumentCall) -> str:
    document_id = await _resolve_document_reference(
        rag_agent=call.rag_agent, document_ref=call.request.document_id, **call.scope
    )
    if not document_id:
        raise _document_not_found()
    return document_id


async def _chunk_window(call: _DocumentCall) -> tuple[str, dict[str, Any]]:
    document_id = await _document_id(call)
    window = await call.rag_agent.get_document_chunk_window(
        document_id,
        **call.scope,
        start_chunk=call.request.start_chunk,
        max_chunks=call.request.max_chunks,
    )
    if not window:
        raise _document_not_found()
    return document_id, window


async def _scan_all(call: _DocumentCall) -> _Found:
    text, shown = await call.rag_agent.scan_all_documents(
        call.conversation_id,
        user_id=call.user_id,
        page=call.request.page,
        page_size=call.request.page_size,
    )
    return _Found(text, "success" if shown else "no_results")


async def _list_documents(call: _DocumentCall) -> _Found:
    listing = await call.rag_agent.list_conversation_documents(
        call.conversation_id,
        user_id=call.user_id,
        page=call.request.page,
        page_size=call.request.page_size,
    )
    documents, page, total = listing["documents"], listing["page"], listing["total"]
    evidence: dict[str, Any] = {
        "pagination": {
            "page": page,
            "page_size": listing["page_size"],
            "total": total,
            "next_page": page + 1 if page * listing["page_size"] < total else None,
        }
    }
    header = f"AVAILABLE DOCUMENTS: Page {page} with {len(documents)} of {total} documents\n\n"
    if not documents:
        return _Found(f"{header}No documents found on this page", "no_results", evidence)

    evidence["documents"] = [
        {
            "rank": rank,
            "filename": document.get("filename"),
            "document_id": document.get("document_id"),
            "chunk_count": document.get("chunk_count"),
        }
        for rank, document in enumerate(documents, 1)
    ]
    lines = [
        f"{row['rank']}. {row['filename']} "
        f"(ID: {row['document_id']}, Chunks: {row['chunk_count']})\n"
        for row in evidence["documents"]
    ]
    return _Found(header + "".join(lines), evidence=evidence)


async def _read_document(call: _DocumentCall) -> _Found:
    document_id, window = await _chunk_window(call)
    document = {key: value for key, value in window.items() if key != "chunks"}
    document["document_id"] = document_id
    if call.request.document_id != document_id:
        document["requested_reference"] = call.request.document_id
    # The scoped window is already bounded. Do not expand its neighbors.
    candidates = [
        {
            **chunk,
            "document_id": document_id,
            "metadata": {"next_start_chunk": window.get("next_start_chunk")},
        }
        for chunk in window["chunks"]
    ]
    return _Found(evidence={"document": document}, candidates=candidates)


async def _grep_document(call: _DocumentCall) -> _Found:
    pattern = _compiled(call.request.pattern or "")
    _, window = await _chunk_window(call)
    matches = _matches(pattern, "\n\n".join(chunk["content"] for chunk in window["chunks"]))
    next_chunk = window.get("next_start_chunk")
    more = f"\n[next_start_chunk={next_chunk}]" if next_chunk is not None else ""
    if not matches:
        return _Found(f"No matches in this part of the document.{more}", "no_results")

    shown = [
        f"{number}. {match[:_MAX_MATCH_CHARS]}{'…' if len(match) > _MAX_MATCH_CHARS else ''}\n"
        for number, match in enumerate(matches[:_MAX_MATCHES], 1)
    ]
    rest = len(matches) - len(shown)
    if rest > 0:
        shown.append(f"\n... and {rest} more matches")
    return _Found("MATCHES in this part of the document:\n\n" + "".join(shown) + more)


def _compiled(pattern: str) -> Any:
    try:
        return regex.compile(pattern, regex.MULTILINE | regex.IGNORECASE)
    except regex.error:
        raise _ActionFailedError(
            ToolErrorKind.ARGUMENT,
            "pattern: is not a valid regular expression",
            "Escape special characters, or search for a plain word.",
        ) from None


def _matches(pattern: Any, text: str) -> list[str]:
    """Whole matches. The time limit is why this is not ``re``.

    A pattern can take practically forever on a short text, and the search holds up
    every other turn of this process.
    """
    try:
        found = pattern.finditer(text, timeout=_GREP_SECONDS)
        return [match.group(0) for match in found if match.group(0)]
    except TimeoutError:
        raise _ActionFailedError(
            ToolErrorKind.ARGUMENT,
            "pattern: took too long to match",
            "Use a simpler pattern without nested repetition.",
        ) from None


async def _search_chunks(call: _DocumentCall) -> _Found:
    document_id = await _document_id(call) if call.request.document_id else None
    results = await call.rag_agent._search(
        call.request.query,
        **call.scope,
        document_id=document_id,
        include_evidence_metadata=True,
    )
    if not results:
        return _Found("No search results found", "no_results")

    try:
        conversation_id: Any = UUID(str(call.conversation_id))
    except ValueError:
        conversation_id = call.conversation_id
    attached = await _attach_chunk_images(call, results)
    return _Found(
        evidence={"images_attached": attached} if attached else {},
        candidates=results,
        repository=getattr(getattr(call.rag_agent, "retriever", None), "chunk_repository", None),
        retrieval_scope=RetrievalScope(
            user_id=str(call.user_id), conversation_id=conversation_id
        ),
    )


async def _attach_chunk_images(call: _DocumentCall, results: list[dict[str, Any]]) -> int:
    try:
        images = await call.rag_agent._fetch_images_for_chunks(results, **call.scope)
        return merge_agentic_images(
            context=call.context,
            new_images=images,
            max_agentic_images=call.max_agentic_images,
        )
    except Exception:
        # Images are supplementary; the chunks still answer.
        logger.debug("search_chunks image attachment failed", exc_info=True)
        return 0


async def _view_images(call: _DocumentCall) -> _Found:
    images = await call.rag_agent.get_document_images(await _document_id(call), **call.scope)
    if not images:
        return _Found("No images were found for that document in this conversation.", "no_results")

    attached = merge_agentic_images(
        context=call.context, new_images=images, max_agentic_images=call.max_agentic_images
    )
    register_document_image_candidates(context=call.context, images=images)
    text = f"IMAGES ({len(images)} found, {attached} added to context):\n\n"
    for number, image in enumerate(images, 1):
        rich_id = f"(id: image:document:{image['id']}) " if image.get("id") else ""
        caption = image.get("caption") or "No caption"
        text += f"[{number}] {rich_id}Page {image.get('page_number', '?')}: {caption}\n"
    return _Found(text)


_ACTIONS: dict[DocumentAction, Callable[[_DocumentCall], Awaitable[_Found]]] = {
    DocumentAction.SCAN_ALL: _scan_all,
    DocumentAction.LIST_DOCUMENTS: _list_documents,
    DocumentAction.READ_DOCUMENT: _read_document,
    DocumentAction.SEARCH_CHUNKS: _search_chunks,
    DocumentAction.GREP_DOCUMENT: _grep_document,
    DocumentAction.VIEW_IMAGES: _view_images,
}


async def execute_search_documents_action(
    *,
    rag_agent: Any,
    conversation_id: str | None,
    tool_args: dict[str, Any],
    context: dict[str, Any],
    max_agentic_images: int,
    user_id: str | None = None,
    question: str = "",
    subquestions: tuple[str, ...] = (),
    evidence_max_tokens: int = 0,
    evidence_provider: str = "gemini",
    evidence_model: str = "gemini-2.5-flash",
    evidence_token_counter: Any | None = None,
    allocate_id: Callable[[], str] | None = None,
) -> DocumentActionResult:
    """Execute one search_documents action within the caller's own conversation."""
    action = _normalized_action(tool_args.get("action"))
    try:
        if action not in _RAG_ACTION_TOOL_NAMES:
            raise _ActionFailedError(
                ToolErrorKind.VALIDATION,
                "search_documents rejected the requested action.",
                "Use one of the supported document exploration actions from the tool schema.",
            )
        if not user_id or not conversation_id:
            raise _ActionFailedError(
                ToolErrorKind.VALIDATION,
                "search_documents requires authenticated user and conversation context.",
                "Retry within the authenticated conversation that owns the documents.",
            )
        request = _read_request(action, tool_args)
        found = await _ACTIONS[request.action](
            _DocumentCall(
                rag_agent=rag_agent,
                request=request,
                conversation_id=conversation_id,
                user_id=user_id,
                context=context,
                max_agentic_images=max_agentic_images,
            )
        )
        if found.candidates:
            pack = await EvidenceAssembler(
                token_counter=evidence_token_counter,
                provider=evidence_provider,
                model=evidence_model,
                repository=found.repository,
                metrics=rag_metrics,
                allocate_id=allocate_id,
            ).assemble_exact(
                question or request.query or "",
                found.candidates,
                subquestions=subquestions,
                max_tokens=evidence_max_tokens,
                scope=found.retrieval_scope,
            )
            found.evidence.update(pack.to_dict())
            found.text = found.evidence["tool_text"]
            if not found.evidence["records"]:
                # Passages were found, and the token budget had room for none.
                found.result_status = "partial"
    except _ActionFailedError as exc:
        return DocumentActionResult(str(exc), action, {}, "error")
    except Exception as exc:
        # Logged, not forwarded: a raw driver or vector-store message can carry
        # hosts, SQL, and internal ids the model has no use for.
        logger.warning("search_documents action %r failed", action, exc_info=True)
        text = compact_rag_tool_error(
            error_type=ToolErrorKind.UNKNOWN.value,
            message=f"search_documents {action} failed ({type(exc).__name__}).",
            hint="Try a different action, or answer from the evidence already gathered.",
        )
        return DocumentActionResult(text, action, {}, "error")

    return DocumentActionResult(found.text, action, found.evidence, found.result_status)


@dataclass(frozen=True)
class RagSearchToolOutcome:
    """One search_documents call's model-visible text, artifact, and cost."""

    public_text: str
    artifact: dict[str, Any]
    consumed_tokens: int
    evidence: dict[str, Any]


async def execute_rag_search_tool_call(
    *,
    rag_agent: Any,
    tool_call: dict[str, Any],
    conversation_id: Any,
    user_id: Any,
    context: dict[str, Any],
    question: str,
    max_agentic_images: int,
    allowance: int | None,
    remaining_allowance: int,
    evidence_token_counter: Any,
    evidence_provider: str,
    evidence_model: str,
    allocate_id: Callable[[], str] | None = None,
) -> RagSearchToolOutcome:
    """Run one ``search_documents`` call and package its result.

    Both RAG loops — the graph node and the Planning worker — used to carry
    their own copy of this: the evidence-pack-versus-offload branch, the budget
    arithmetic, the error parsing, and the artifact assembly. Two copies of
    token accounting is two places for a budget to drift, and the copies had
    already diverged on which tools an allowance may bound.

    An evidence pack reports its own token count and is never offloaded: it is
    already bounded by construction, and offloading it would strip the framing
    that makes a citation checkable.
    """
    tool_name = tool_call.get("name")
    tool_id = tool_call.get("id")
    tool_args = tool_call.get("args", {})

    result, _, evidence, result_status = await execute_search_documents_action(
        rag_agent=rag_agent,
        conversation_id=conversation_id,
        tool_args=tool_args,
        context=context,
        max_agentic_images=max_agentic_images,
        user_id=user_id,
        question=question,
        evidence_max_tokens=remaining_allowance,
        evidence_provider=evidence_provider,
        evidence_model=evidence_model,
        evidence_token_counter=evidence_token_counter,
        allocate_id=allocate_id,
    )

    failure = json.loads(result) if result_status == "error" else None

    if evidence.get("records") is not None:
        public_text, blob_info = result, None
        consumed_tokens = int(evidence.get("token_count") or 0)
        budget_omitted = False
    else:
        public_text, blob_info = apply_tool_output_offload(
            output_text=result,
            tool_call_id=tool_id,
            tool_name=tool_name,
            conversation_id=conversation_id,
            user_id=user_id,
        )
        public_text, consumed_tokens, budget_omitted = fit_rag_tool_message_content(
            content=public_text,
            allowance=allowance,
            token_counter=evidence_token_counter,
            provider=evidence_provider,
            model=evidence_model,
            tool_call_id=tool_id,
            tool_name=tool_name,
        )

    artifact = build_tool_artifact(
        tool_call_id=tool_id,
        tool_name=tool_name,
        tool_args=tool_args,
        output_text=public_text,
        error=result if failure else None,
        result_status=result_status,
    )
    if budget_omitted:
        artifact.update(
            {
                "model_output_omitted": True,
                "model_output_omitted_reason": "context_budget",
                "original_output_chars": len(str(result or "")),
            }
        )
    if failure:
        artifact["error_type"] = failure["error_type"]
        artifact["retryable"] = failure["retryable"]
    if blob_info:
        artifact.update(blob_info)
    if evidence:
        artifact["rag_evidence"] = make_json_safe(evidence)

    return RagSearchToolOutcome(
        public_text=public_text or "",
        artifact=artifact,
        consumed_tokens=int(consumed_tokens or 0),
        evidence=evidence,
    )
