"""Tests for shared tool search scoring logic (Phase 2)."""

from __future__ import annotations

from collections import Counter

import pytest

from app.ai.tool_search_scoring import (
    build_query_tokens,
    rank_and_filter,
    score_tool,
)

# ---------------------------------------------------------------------------
# score_tool: basic scoring contracts
# ---------------------------------------------------------------------------


def test_exact_name_match_scores_highest():
    doc_freq: Counter = Counter()
    s = score_tool(
        tool_name="search",
        description="Web search tool.",
        arg_names=["query"],
        query_lower="search",
        query_tokens={"search"},
        doc_freq=doc_freq,
        total_docs=1,
    )
    assert s >= 100.0


def test_zero_overlap_scores_zero_without_name_signal():
    """A query with no token overlap and no name match must score 0."""
    doc_freq: Counter = Counter({"banana": 1, "fruit": 1})
    s = score_tool(
        tool_name="execute_shell",
        description="Run shell commands on the host machine.",
        arg_names=["command"],
        query_lower="banana",
        query_tokens={"banana"},  # 'banana' not in tool tokens
        doc_freq=doc_freq,
        total_docs=5,
    )
    # 'banana' does not appear in tool_name, description, or arg_names
    assert s == 0.0


def test_description_presence_no_bonus():
    """Removing the +0.1 description bonus: two tools with identical names but
    one has a description should NOT differ solely because of the bonus."""
    doc_freq: Counter = Counter()
    s_with_desc = score_tool(
        tool_name="unique_tool_xyz",
        description="Some description present here.",
        arg_names=[],
        query_lower="unique_tool_xyz",
        query_tokens={"unique", "tool", "xyz"},
        doc_freq=doc_freq,
        total_docs=1,
    )
    s_no_desc = score_tool(
        tool_name="unique_tool_xyz",
        description="",
        arg_names=[],
        query_lower="unique_tool_xyz",
        query_tokens={"unique", "tool", "xyz"},
        doc_freq=doc_freq,
        total_docs=1,
    )
    # Both should have the same base name score (100 for exact match)
    # Any difference must come from token overlap (description tokens),
    # NOT from the removed +0.1 bonus
    # With no description tokens matching query tokens, scores must be equal
    assert s_with_desc == s_no_desc


# ---------------------------------------------------------------------------
# build_query_tokens: stopword filtering
# ---------------------------------------------------------------------------


def test_build_query_tokens_filters_stopwords():
    _, tokens = build_query_tokens("search the web for news")
    # 'the', 'for' are stopwords
    assert "the" not in tokens
    assert "for" not in tokens
    # 'search', 'web', 'news' are meaningful
    assert "search" in tokens


def test_build_query_tokens_falls_back_when_all_stopwords():
    """If query is entirely stopwords, fall back to raw tokens."""
    query_lower, tokens = build_query_tokens("to be or not to be")
    assert len(tokens) > 0


# ---------------------------------------------------------------------------
# rank_and_filter: threshold enforcement
# ---------------------------------------------------------------------------


class _FakeTool:
    def __init__(self, name: str):
        self.tool_name = name


def test_rank_and_filter_excludes_below_threshold():
    scored = [
        (_FakeTool("strong_tool"), 5.0),
        (_FakeTool("weak_tool"), 0.1),
        (_FakeTool("zero_tool"), 0.0),
    ]
    result = rank_and_filter(scored, min_relevance_score=0.5)
    names = [t.tool_name for t, _ in result]
    assert "strong_tool" in names
    assert "weak_tool" not in names
    assert "zero_tool" not in names


def test_rank_and_filter_empty_when_all_below_threshold():
    scored = [
        (_FakeTool("a"), 0.3),
        (_FakeTool("b"), 0.4),
    ]
    result = rank_and_filter(scored, min_relevance_score=0.5)
    assert result == []


def test_rank_and_filter_sorts_descending():
    scored = [
        (_FakeTool("low"), 1.0),
        (_FakeTool("high"), 50.0),
        (_FakeTool("mid"), 10.0),
    ]
    result = rank_and_filter(scored, min_relevance_score=0.0)
    names = [t.tool_name for t, _ in result]
    assert names == ["high", "mid", "low"]


# ---------------------------------------------------------------------------
# Phase 2 integration: loading does not depend on score thresholds
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_weak_result_above_the_discovery_floor_still_loads(monkeypatch):
    """Score decides which results return, never which returned results load."""
    from app.ai.mcp_tool_catalog import ToolDescriptor
    from app.ai.tool_search_tool import _execute_tool_search
    from tests.tool_search_fakes import FakeServerCatalog, install_search_world, loaded_names

    banana = ToolDescriptor(
        tool_name="banana_tool",
        server_name="exotic_server",
        description="A tool about bananas.",
        arg_names=[],
        required_arg_names=[],
        schema_fingerprint="fp-banana",
    )
    world = install_search_world(monkeypatch, server=FakeServerCatalog([banana]))
    monkeypatch.setattr("app.ai.tool_search_tool.settings.mcp_tool_search_min_relevance_score", 0.5)
    monkeypatch.setattr("app.ai.tool_search_tool.settings.mcp_tool_search_autoload_top_k", 3)

    monkeypatch.setattr("app.ai.tool_search_tool.settings.mcp_tool_search_debug_scores", True)
    result = await _execute_tool_search(query="banana")

    assert [r["tool_name"] for r in result["results"]] == ["banana_tool"]
    assert result["debug_scores"][0]["confidence"] == "low"
    assert result["results"][0]["is_loaded"] is True
    assert loaded_names(world) == ["banana_tool"]


def test_a_zero_relevance_floor_is_honoured():
    from app.ai.mcp_tool_catalog import ToolDescriptor
    from app.ai.tool_search_scoring import rank_tool_candidates

    unrelated = ToolDescriptor("zzz", "srv", "", [], [], "fp-zzz")

    assert rank_tool_candidates(query="banana", candidates=[unrelated]) == []
    assert [
        item.tool.tool_name
        for item in rank_tool_candidates(
            query="banana", candidates=[unrelated], min_relevance_score=0.0
        )
    ] == ["zzz"]


def test_exact_tool_name_query_is_the_high_confidence_top_result():
    """Searching a tool by its exact/near-exact name ranks it first, at high confidence."""
    from app.ai.mcp_tool_catalog import ToolDescriptor
    from app.ai.tool_search_scoring import rank_tool_candidates

    tools = [
        ToolDescriptor(
            tool_name="tavily_search",
            server_name="tavily",
            description="Search the web for current news and information.",
            arg_names=["query", "max_results"],
            required_arg_names=["query"],
            schema_fingerprint="fp-tavily",
        ),
        ToolDescriptor(
            tool_name="vector_store_search",
            server_name="rag",
            description="Search an internal vector store of documents.",
            arg_names=["query"],
            required_arg_names=["query"],
            schema_fingerprint="fp-vector",
        ),
    ]

    ranked = rank_tool_candidates(query="tavily_search", candidates=tools)

    assert ranked[0].tool.tool_name == "tavily_search"
    assert ranked[0].confidence == "high"


@pytest.mark.parametrize(
    "query",
    ["client__skill_take100__run_skill_command", "+client__skill_take100__run_skill_command"],
)
def test_skill_command_named_exactly_outranks_the_shell_tool(query):
    """A search for a skill command tool's exact name ranks that tool first.

    Every skill command tool is named ``client__skill_<name>__run_skill_command``,
    and "run" + "command" read as a shell intent that lifts Desktop Commander's
    start_process close behind it; the full-name boost keeps the named tool on top.
    """
    from app.ai.mcp_tool_catalog import ToolDescriptor
    from app.ai.tool_search_scoring import rank_tool_candidates

    tools = [
        ToolDescriptor(
            tool_name="client__skill_take100__run_skill_command",
            server_name="skill:take100",
            description="Run a command bundled with the take100 skill. argv[0] must be one "
            "of: 'scripts/attendance.py', 'scripts/take100.py'.",
            arg_names=["argv", "cwd"],
            required_arg_names=["argv"],
            schema_fingerprint="fp-skill",
        ),
        ToolDescriptor(
            tool_name="client__desktop_commander__start_process",
            server_name="desktop_commander",
            description="Start a shell command or local process.",
            arg_names=["command", "timeout_ms", "shell"],
            required_arg_names=["command", "timeout_ms"],
            schema_fingerprint="fp-dc",
        ),
    ]

    ranked = rank_tool_candidates(query=query, candidates=tools)

    assert ranked[0].tool.tool_name == "client__skill_take100__run_skill_command"
    assert ranked[0].confidence == "high"


def test_single_generic_name_token_match_is_not_high_confidence():
    """A one-token generic name match is a weaker signal than a specific name.

    Covering a single common name token (e.g. query "search" vs a tool literally
    named "search") must not rank as a high-confidence match on its own.
    """
    from app.ai.mcp_tool_catalog import ToolDescriptor
    from app.ai.tool_search_scoring import rank_tool_candidates

    tools = [
        ToolDescriptor(
            tool_name="search",
            server_name="generic",
            description="A generic search tool.",
            arg_names=["query"],
            required_arg_names=["query"],
            schema_fingerprint="fp-generic-search",
        ),
    ]

    ranked = rank_tool_candidates(query="search", candidates=tools)

    assert ranked[0].tool.tool_name == "search"
    assert ranked[0].confidence != "high"


def test_score_metadata_marks_weak_description_only_matches_low_confidence():
    from app.ai.mcp_tool_catalog import ToolDescriptor
    from app.ai.tool_search_scoring import rank_tool_candidates

    tools = [
        ToolDescriptor(
            tool_name="get_config",
            server_name="desktop_commander",
            description="Configuration includes blocked shell commands.",
            arg_names=[],
            required_arg_names=[],
            schema_fingerprint="fp-config",
        ),
        ToolDescriptor(
            tool_name="start_process",
            server_name="desktop_commander",
            description="Start a terminal process.",
            arg_names=["command", "timeout_ms", "shell"],
            required_arg_names=["command"],
            schema_fingerprint="fp-process",
        ),
    ]

    ranked = rank_tool_candidates(query="run shell command", candidates=tools)

    assert ranked[0].tool.tool_name == "start_process"
    assert ranked[0].confidence == "high"
    assert ranked[1].tool.tool_name == "get_config"
    assert ranked[1].confidence in {"low", "medium"}


def test_web_url_query_prefers_extract_over_search():
    from app.ai.mcp_tool_catalog import ToolDescriptor
    from app.ai.tool_search_scoring import rank_tool_candidates

    tools = [
        ToolDescriptor(
            "tavily_search", "tavily", "Search the web broadly.", ["query"], ["query"], "fp1"
        ),
        ToolDescriptor(
            "tavily_extract",
            "tavily",
            "Extract page content from known URLs.",
            ["urls"],
            ["urls"],
            "fp2",
        ),
        ToolDescriptor(
            "tavily_crawl", "tavily", "Crawl a bounded site section.", ["url"], ["url"], "fp3"
        ),
    ]

    ranked = rank_tool_candidates(
        query="extract this URL https://example.com/pricing", candidates=tools
    )

    assert ranked[0].tool.tool_name == "tavily_extract"
    assert ranked[0].confidence == "high"


def test_site_structure_query_prefers_map_over_crawl():
    from app.ai.mcp_tool_catalog import ToolDescriptor
    from app.ai.tool_search_scoring import rank_tool_candidates

    tools = [
        ToolDescriptor(
            "tavily_map", "tavily", "Discover URLs on a website.", ["url"], ["url"], "fp-map"
        ),
        ToolDescriptor(
            "tavily_crawl",
            "tavily",
            "Crawl pages and return content.",
            ["url"],
            ["url"],
            "fp-crawl",
        ),
    ]

    ranked = rank_tool_candidates(query="map the docs site and list API pages", candidates=tools)

    assert ranked[0].tool.tool_name == "tavily_map"
