"""Round-1 fix (finding 2): EvidenceAssembler's metrics kwarg was inert.

``execute_search_documents_action`` is the sole repo-wide construction site
for ``EvidenceAssembler``. Before this fix it passed no ``metrics``, so
``rag_stage_duration_seconds{stage="evidence_assembly"}`` and
``rag_evidence_pack_tokens`` never received a sample in production even
though the class itself already recorded them when given a metrics object
(pinned separately in tests/test_rag_evidence.py).
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.ai import rag_tool_actions


class _FakeRagAgent:
    """Minimal stand-in exposing only what this one action path calls."""

    def __init__(self) -> None:
        self.retriever = None

    async def _search(self, query, **scope):
        del query, scope
        return [{"document_id": str(uuid4()), "content": "hello", "chunk_id": str(uuid4())}]

    async def _fetch_images_for_chunks(self, *args, **kwargs):
        del args, kwargs
        return []


@pytest.mark.asyncio
async def test_execute_search_documents_action_wires_rag_metrics_into_evidence_assembler(
    monkeypatch,
):
    from app.observability.rag import rag_metrics

    captured_kwargs: dict = {}
    original_init = rag_tool_actions.EvidenceAssembler.__init__

    def _capturing_init(self, *args, **kwargs):
        captured_kwargs.update(kwargs)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(rag_tool_actions.EvidenceAssembler, "__init__", _capturing_init)

    await rag_tool_actions.execute_search_documents_action(
        rag_agent=_FakeRagAgent(),
        conversation_id=str(uuid4()),
        tool_args={"action": "search_chunks", "query": "revenue"},
        context={},
        max_agentic_images=0,
        user_id=str(uuid4()),
    )

    assert captured_kwargs.get("metrics") is rag_metrics


# ---------------------------------------------------------------------------
# A call is judged before anything is retrieved, and says what it achieved.
# ---------------------------------------------------------------------------

_DOCUMENT = "6a6f7b1e-0000-4000-8000-000000000001"


class _Documents:
    """One conversation's documents, as the RAG agent serves them."""

    def __init__(self, content="alpha 12\nbeta 34", images=(), found=()) -> None:
        self.content = content
        self.images = list(images)
        self.found = list(found)
        self.calls: list[tuple] = []

    async def resolve_document_filename(self, filename, **scope):
        self.calls.append(("resolve", filename))
        return _DOCUMENT if filename == "report.pdf" else None

    async def get_document_chunk_window(self, document_id, **scope):
        self.calls.append(("window", document_id))
        if document_id != _DOCUMENT:
            return None
        return {"chunks": [{"content": self.content}], "next_start_chunk": None}

    async def get_document_images(self, document_id, **scope):
        self.calls.append(("images", document_id))
        return self.images

    async def _search(self, query, *, document_id=None, **scope):
        self.calls.append(("search", document_id))
        return self.found

    async def scan_all_documents(self, conversation_id, **scope):
        self.calls.append(("scan",))
        return "DOCUMENT SCAN: Page 1 with 0 of 0 documents", 0

    async def list_conversation_documents(self, conversation_id, **scope):
        self.calls.append(("list",))
        return {"documents": [], "total": 0, "page": 1, "page_size": 10}


async def _run(agent, **args):
    from types import SimpleNamespace

    return await rag_tool_actions.execute_rag_search_tool_call(
        rag_agent=agent,
        tool_call={"id": "call-1", "name": "search_documents", "args": args},
        conversation_id=str(uuid4()),
        user_id=str(uuid4()),
        context={},
        question="",
        max_agentic_images=3,
        allowance=None,
        remaining_allowance=1000,
        evidence_token_counter=SimpleNamespace(
            count_text=lambda **counted: SimpleNamespace(tokens=len(counted["text"]))
        ),
        evidence_provider="test",
        evidence_model="test",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "said"),
    [
        ({"action": "read_document"}, "read_document requires document_id"),
        ({"action": "grep_document", "pattern": "x"}, "grep_document requires document_id"),
        ({"action": "grep_document", "document_id": _DOCUMENT}, "grep_document requires pattern"),
        ({"action": "grep_document"}, "document_id and pattern"),
        ({"action": "view_images", "document_id": " "}, "view_images requires document_id"),
        ({"action": "search_chunks", "query": ""}, "search_chunks requires query"),
        ({"action": "search_chunks", "query": ["a"]}, "query: "),
        ({"action": "grep_document", "document_id": _DOCUMENT, "pattern": "x" * 501}, "pattern: "),
    ],
)
async def test_a_malformed_call_is_refused_before_any_retrieval(args, said):
    agent = _Documents()

    outcome = await _run(agent, **args)

    assert outcome.artifact["status"] == "error"
    assert outcome.artifact["error_type"] == "argument"
    assert said in outcome.public_text
    assert agent.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("pattern", ["(", "sk-live-SECRET("])
async def test_an_invalid_pattern_is_refused_without_repeating_it(pattern):
    outcome = await _run(
        _Documents(), action="grep_document", document_id=_DOCUMENT, pattern=pattern
    )

    assert outcome.artifact["error_type"] == "argument"
    assert "not a valid regular expression" in outcome.public_text
    assert "SECRET" not in outcome.public_text


@pytest.mark.asyncio
async def test_a_pattern_that_backtracks_without_end_is_stopped():
    outcome = await _run(
        _Documents(content="a" * 5000 + "!"),
        action="grep_document",
        document_id=_DOCUMENT,
        pattern=r"(a|aa)+$",
    )

    assert outcome.artifact["error_type"] == "argument"
    assert "took too long" in outcome.public_text


@pytest.mark.asyncio
async def test_grep_shows_whole_matches_and_bounds_each():
    outcome = await _run(
        _Documents(content="total: 12\n" + "z" * 5000),
        action="grep_document",
        document_id="report.pdf",
        pattern=r"(total): \d+|z+",
    )

    assert outcome.artifact["result_status"] == "success"
    assert "total: 12" in outcome.public_text
    assert len(outcome.public_text) < 600


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["read_document", "grep_document", "view_images"])
async def test_a_document_of_another_conversation_reads_like_a_missing_one(action):
    foreign, missing = _Documents(), _Documents()

    answers = [
        (await _run(foreign, action=action, document_id=str(uuid4()), pattern="x")).public_text,
        (await _run(missing, action=action, document_id="sk-live-SECRET", pattern="x")).public_text,
    ]

    assert "SECRET" not in answers[1]
    if action != "view_images":
        assert answers[0] == answers[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args",
    [
        {"action": "scan_all"},
        {"action": "list_documents"},
        {"action": "search_chunks", "query": "revenue"},
        {"action": "grep_document", "document_id": _DOCUMENT, "pattern": "gamma"},
        {"action": "view_images", "document_id": _DOCUMENT},
    ],
)
async def test_an_empty_lookup_is_an_answer_and_not_a_failure(args):
    outcome = await _run(_Documents(), **args)

    assert outcome.artifact["status"] == "success"
    assert outcome.artifact["result_status"] == "no_results"


@pytest.mark.asyncio
async def test_a_match_that_starts_with_error_is_not_a_failed_call():
    images = [{"id": "i1", "data": "eA==", "mime_type": "image/png", "caption": "Error budget"}]

    outcome = await _run(_Documents(images=images), action="view_images", document_id=_DOCUMENT)

    assert outcome.artifact["status"] == "success"


@pytest.mark.asyncio
async def test_a_search_can_be_narrowed_to_one_document():
    agent = _Documents()

    await _run(agent, action="search_chunks", query="revenue", document_id="report.pdf")

    assert agent.calls == [("resolve", "report.pdf"), ("search", _DOCUMENT)]


@pytest.mark.asyncio
async def test_a_search_in_an_unknown_document_does_not_widen_to_all_of_them():
    agent = _Documents()

    outcome = await _run(agent, action="search_chunks", query="revenue", document_id="other.pdf")

    assert outcome.artifact["error_type"] == "not_found"
    assert ("search", None) not in agent.calls


def test_the_bound_tool_has_no_result_of_its_own():
    """The document graph runs the call. A generic executor must not report it as done."""
    from app.ai.rag_tools import create_search_documents_tool

    with pytest.raises(Exception, match="document"):
        create_search_documents_tool().invoke({"action": "list_documents"})
