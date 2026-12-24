# Branch Integration Implementation Plan

> **For agentic workers** — Use superpowers:executing-plans to implement this plan task-by-task. Checkboxes track future work.

**Goal** — Preserve useful behavior from eight branches without replaying obsolete implementations.

**Architecture** — Keep the current workflow, receipt schema, conversation list API and skill error policy. Integrate independently testable changes through small commits based on `Thai-Postgre-FastAPI` at `0d281db6`. Evaluate retrieval separately from production model selection.

**Tech stack** — Git, pytest, LangChain, SQLAlchemy, PostgreSQL, Alembic and Streamlit.

## Global constraints

Keep the eight worktrees intact. No history rewrites, blanket conflict resolutions, new compatibility layers or changes to applied migrations. Prefer existing framework operations. Treat “slop” as avoidable complexity, duplicated behavior or unjustified assumptions. Authorship cannot be inferred from a diff.

## Decision record · 24 December 2026

All eight simulated merges conflicted. Counts below are conflicting paths from `git merge-tree --write-tree --name-only --no-messages HEAD <tip>`. History counts compare each added or modified non-Markdown file with the same path and exact Git blob in the latest 1,500 target commits. Later edits can supersede a match. Zero matching blobs alone says little about behavior.

| Branch and tip | Conflicts | Historical matches | Decision and evidence |
|---|---:|---:|---|
| fix/refactor-remediation · 613ca1d2 | 15 | 49/49 | Retire after backup. Generation, MCP and planning landed in smaller changes including 58a463a6, f2ee28a8 and 7f97290a. Replaying the combined commit would reopen unrelated areas. |
| feat/per-subject-inline-web-images · 2869bdf0 | 12 | 38/39 | Retire. Against cfe76a46 the only difference under app, tests and demo.py is a trailing blank line in test_web_research_tool_session.py. Preserve subsequent short-answer work in 47e9e1ad. |
| fix/provider-widget-trace-repair · 42768724 | 5 | 7/7 | Retire. App, demo and tests match 638a0577 exactly. Keep today's widget contracts. |
| feat/generation-guardrails · 6ffae9f4 | 1 | 1/3 | Keep one test idea. app/ai/focused_tool_result.py is identical today. Existing tests cover signs, versions, months and short tails. |
| production-routing-root-fix · b59f97ea | 40 | 0/43 | Reject wholesale. Dispatch and receipts have successors a45cf03c, a1878ef6 and 3380a729. Revision b8c9d0e1f2a3 differs under the same ID. Preserve later migration corrections 1f3debf1, approval checks 694ad0b1 and citation changes f657cf42. |
| feature/uncapped-skill-terminal-errors · db447c8e | 11 | 4/17 | Skip. Current execution already preserves long errors, falls back on blank stderr and redacts secrets. The branch's bare read() buffers entire streams and its stderr-or-stdout choice misses whitespace-only stderr. Current chunk accumulation also remains unbounded. |
| feature/conversation-search-status-refactor · c09ba599 | 10 | 0/14 | Consider contextual snippets only. Ranking, pagination and expanded live status exist. Avoid copying the projection dataclass, one-call status wrapper or old migration. |
| rag-multilingual-gpu-hardening · 5f4cea55 | 18 | 0/61 | Keep evaluation material for independent review. All 300 v2 rows await human review. corpus.py fixes an exact language histogram. rag_reranker.py only accepts LAMAR-600m on CUDA with BF16. These assumptions restrict deployment. |

## Integration sequence

### 1. Preserve history before retiring anything

- [ ] Recheck `git status -sb`, `git worktree list` and each worktree's status. The reviewed target is three commits ahead of origin. Only remediation, images and guardrails have matching named heads on origin. TKAI has none of the eight names.
- [ ] From the repository root, create and verify a local backup. Stop if a tip has moved or a worktree contains changes. Bundles omit uncommitted files.

```powershell
git bundle create ../chatbot-before-integration-20261224.bundle --branches
git bundle verify ../chatbot-before-integration-20261224.bundle
git bundle list-heads ../chatbot-before-integration-20261224.bundle
```

- [ ] Compare the eight listed tips and target with this table. Mark the three fully duplicated branches as superseded in the review. Leave removal, publishing and worktree cleanup for a separate decision.
- [ ] Create a topic branch with `git switch -c review/sync-trace 0d281db6` from a clean checkout. Use the latest accepted target instead if it has advanced and repeat the comparison.

### 2. Integrate synchronous trace coverage first

- [ ] In `tests/test_tool_trace_parenting.py`, parameterize the existing async test over `sync` using `@pytest.mark.parametrize("sync", [False, True])`. Accept `sync: bool` in its signature. Keep the callback and exact parent ID assertion. Replace the product construction with the following inside the test.

```python
    async def product(query: str) -> str:
        return await provider.ainvoke({"query": query})

    def sync_product(query: str) -> str:
        return provider.invoke({"query": query})

    tool = StructuredTool.from_function(
        func=sync_product if sync else None,
        coroutine=None if sync else product,
        name="product_tool",
        description="Calls one provider.",
    )
```

- [ ] Run `python -m pytest -q tests/test_tool_trace_parenting.py tests/test_focused_tool_result.py` in the project environment. Both variants should pass. An isolated synchronous variant already passed against this target. No production change is warranted.
- [ ] Run `git diff --check` and `git commit -m "test: verify synchronous provider trace ancestry" -- tests/test_tool_trace_parenting.py`. Merge this topic after review and CI.

### 3. Close routing and terminal-error branches by behavior

- [ ] Run `python -m pytest -q tests/test_planning_execution_graph.py tests/test_rag_execution_graph.py tests/test_tool_execution_receipt_service.py tests/integration/test_tool_execution_receipt_repository_postgres.py -rs` against an isolated test database. Require actual execution of the PostgreSQL cases. Check replay, uncertain outcomes and owner isolation before retiring routing. For any failure, reproduce it in a current test before changing the current receipt service. Never replace b8c9d0e1f2a3.
- [ ] Run `python -m pytest -q tests/client_backend/test_skill_execution_engine.py tests/test_tool_error_policy.py tests/test_tool_execution_recovery.py -rs`. Require long stderr, stdout fallback, redaction and rejection of mismatched identities. Retire the branch if green. Track bounded memory separately if large outputs are required. Replacing the reader with another unbounded read cannot solve it.

### 4. Decide on contextual conversation snippets separately

- [ ] Inspect `git show c09ba599:tests/test_conversation_search.py` for the bounded snippet and locale cases. Current `tests/test_conversation_search.py` covers the project search tool. Keep it intact. Use `tests/test_demo_conversation_manager.py` and `tests/client_backend/test_conversation_routes.py` for the manager.
- [ ] Reproduce with a conversation containing an older matching message followed by unrelated text. Check whether the manager shows why it matched. Skip this topic if latest-message previews are the desired behavior.
- [ ] If approved, use a separate topic. Extend the existing page query in `app/repositories/conversation.py` with a scoped SQLAlchemy correlated subquery for the newest matching live message. Keep count and pagination unchanged. Return optional match context through `app/schemas/conversation.py` and `app/services/conversation_service.py`. Render at most 200 characters as plain text in `demo.py`. Preserve the database match even if Python casing differs.
- [ ] Verify literal % and _, locale-sensitive text, cross-owner exclusion, deleted messages, stable second pages and unchanged unfiltered results. Run `python -m pytest -q tests/test_demo_conversation_manager.py tests/client_backend/test_conversation_routes.py tests/test_demo_live_ui_state.py`. Require a dedicated PostgreSQL check of the list query before merging.
- [ ] **Block the branch migration.** Its revision f9a0b1c2d3e4 already belongs to `app/alembic/versions/f9a0b1c2d3e4_add_web_image_references.py`. Only propose trigram indexes if representative EXPLAIN ANALYZE results justify them. Generate a fresh revision from the current Alembic head and verify a single head.

### 5. Evaluate multilingual retrieval independently

- [ ] Compare `git diff HEAD...5f4cea55 -- eval/rag/fixtures eval/rag/corpus_manifest_v2.jsonl eval/rag/golden_v2.jsonl`. Review labels and spans before scoring. Retain the v2 files as a separate candidate dataset and keep review status honest.
- [ ] In a data-only topic, validate fixture hashes, unique IDs, referenced spans and abstentions using `app/evaluation/rag/corpus.py` and `tests/test_rag_evaluation_contracts.py`. Store dataset-specific counts in the manifest. Avoid freezing one dataset's proportions into the general validator.
- [ ] Run `python -m pytest -q tests/test_rag_evaluation_contracts.py tests/test_rag_evaluation_metrics.py tests/test_rag_release_gates.py tests/test_rag_reranker.py`. Compare current and candidate retrieval on identical reviewed examples by language, recall, ranking, abstention and p95 latency. Keep the current deployment if there is no demonstrated improvement.
- [ ] Keep CUDA experiments separate. Require testing on target hardware, a working existing CPU path and a reviewed model configuration before changing `app/services/rag_reranker.py` or `app/core/config.py`. Leave the old RAG loop and GPU-only loader out.

## Release and rollback

- [ ] Integrate one approved topic at a time. Run `git diff --check`, the relevant tests above and the repository CI suite. Reject unexpected schema changes or lost test coverage. Record the accepted commit for each topic. Revert that topic's squash commit if it regresses. Handle schema rollback separately on a tested database copy.

## Verification already performed

The main checkout and all eight linked worktrees were clean before the review. Both remotes were queried by branch name. Git merge simulations left the index and worktrees untouched. A combined run across 22 current test files passed 601 tests and skipped 25 with no dedicated TEST_DATABASE_URL configured. A separate temporary synchronous trace probe passed. No branch-tip runtime suite, migration rehearsal or GPU benchmark was run. No branch was merged, deleted or pushed.

## Outcome · 24 December 2026

- Retired: the worktrees of `fix/refactor-remediation`, `feat/per-subject-inline-web-images`, `fix/provider-widget-trace-repair`, `production-routing-root-fix` and `feature/uncapped-skill-terminal-errors`. The branches remain locally and on origin.
- Integrated: the synchronous trace test and the matching-message excerpt in conversation search, without a migration.
- The v2 retrieval dataset stays on `rag-multilingual-gpu-hardening`. Its labels are unreviewed, point only at whole pages, and cover eight one-page translations of one text.
- The product and its evaluation gates name no language. Datasets choose which languages they sample.
