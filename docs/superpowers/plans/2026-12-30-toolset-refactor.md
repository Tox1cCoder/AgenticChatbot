# Toolset refactor implementation plan

> Implement in the order below. Each task has a regression test, a verification command and its own reviewable change. [Design and full inventory](../specs/2026-12-30-toolset-refactor-design.md)

**Goal**

Make tool selection, inputs, execution and results agree across the chat, background, diagnostic and device paths.

**Architecture**

Keep LangGraph and the existing LangChain tool and control paths. Replace faulty implementations within the current schemas, result accumulator, catalog, execution policy, and provider adapters. Use typed boundaries and one canonical source of truth for each policy and result.

**Tech stack**

Python 3.13, Pydantic v2, JSON Schema, LangChain, LangGraph, MCP, Tavily Python SDK, HTTPX, PostgreSQL, Redis, Celery and Streamlit.

## Constraints and release sequence

- Keep durable support for approved MCP, device and skill actions. Preserve the existing receipt lifecycle, task fences, Stop and reconnect behavior. An unknown effect requires reconciliation.
- Reuse the current execution policy, artifact projections and storage. Remove superseded paths as each slice lands. Keep saved history readable through its existing public trace envelope.
- Tests use scripted providers and separate PostgreSQL/Redis instances. No automated test uses production accounts or calls a real mutating integration.
- Release A is Tasks 1–2. Release B is Tasks 3–5. Release C is Tasks 6–8. Each boundary can be deployed independently after its checks pass. Task 9 verifies the integrated rollout.
- Exact limits for new fields are set below. Preserve stricter limits already enforced by existing configuration, model providers or authorization policy.

## Task 1 — Make result status and bounds dependable

**Files**

`app/ai/tool_execution.py`, `app/ai/tool_result_rendering.py`, `app/services/tool_result_preview.py`, `tests/test_tool_execution_rendering.py`, `tests/test_tool_result_rendering.py`, `tests/test_tool_result_preview.py`.

**Contract**

Add `result_status` to the existing artifact. Values are `success`, `partial`, `no_results` and `error`. Preserve framework `ToolMessage.status` as `success` or `error`. A tool’s declared output or actual MCP failure determines the status. The existing failure-effect field separately answers whether an action may have happened.

- [ ] Add a scripted tool execution test for a declared failed result, a partial with usable rows, an empty successful lookup, and ordinary text containing a JSON example with an `error` field. Assert one paired result and the intended trace status in each case. Use the existing renderer fixtures and the existing MCP `FailedToolContent` test path. At the artifact assertion use `assert artifact["result_status"] == expected_outcome`, and separately assert that `ToolMessage.status` is `error` only for the failed call.
- [ ] Inject an offload service whose write raises `OSError`. Submit a preview larger than `settings.tool_result_offload_threshold_chars`. Assert a bounded preview, a machine-readable truncation reason, and no blob ID. Check both model content and artifact render content to catch a second full copy.
- [ ] Replace status selection in the existing result accumulator. Read declared built-in outcomes and typed MCP failure data before rendering. Keep the existing generic scalar/opaque text path. Match between model and trace with `tool_call_id` and reuse existing JSON/text preview code. Apply the output limit through the existing projection even when offload is disabled or fails, and preserve protected refs.
- [ ] Run `python -m pytest -q tests/test_tool_execution_rendering.py tests/test_tool_result_rendering.py tests/test_tool_result_preview.py tests/test_tool_result_blob_service.py tests/test_ai_sdk_wire_fixtures.py`. All saved stream and artifact fixtures should still parse.

## Task 2 — Fix exact-URL retrieval and preserve partial evidence

**Files**

`app/ai/web_tools.py`, `app/ai/web_query_contract.py`, `app/ai/web_research/contracts.py`, `app/ai/web_research/providers.py`, `app/ai/web_research/service.py`, `app/ai/web_research/policy.py`, `app/ai/workflow/middleware.py`, `app/ai/workflow/specialists.py`, `app/ai/mcp_servers/tavily_server.py`, `app/ai/prompts.py`, and existing web test files.

**Contract**

One `open` operation has one typed outcome per requested unique target. In the existing contract module define the URL-result fields `requested_url`, `resolved_url` when known, `status` from `opened`/`failed`/`reused`, optional `source_id`, and optional bounded `error_code`/`retryable`. Keep passing evidence as `SourceRecord` with stable `S#` IDs, and carry operation status alongside the existing cumulative registry.

- [ ] Extend `tests/test_tavily_server.py` and `tests/test_web_research_service.py` with an SDK timeout, a partial result for two URL targets, an all-failed extract following a successful search, and URLs differing only by a meaningful query parameter. Assert `timeout` survives classification, every requested URL has an outcome, accumulated evidence does not change the new operation’s status, and the URLs stay distinct. Reuse `tests/fixtures/web_research/tavily_extract_partial.json`.
- [ ] In `tests/test_required_web_streaming.py` script a bare public URL for which search would return an unrelated article, but the opener returns the requested content. Assert the first provider operation is an open of the exact canonical URL and the requested source is cited. In `tests/integration/test_background_recovery.py` add the same scenario and resume a checkpoint after the open; assert the existing result is reused. Add a client-only case that performs no server provider call.
- [ ] In `WebOpenInput` use a bounded list of strings, each validated as an exact `S#` or supported HTTP(S) URL. `WebResearchSession.open` resolves IDs and canonicalizes before budgeting. Look up repeat opens in existing session evidence before spending a slot; retain the failed outcome where a repeated request is ineligible. Do not charge the same target twice within one turn. A genuinely new provider retry is accounted under the existing retry/time policy.
- [ ] For a bare URL, carry the validated target into the session from the existing current-user request path. In the existing web evidence middleware open it before the first inference, once per turn, only when server web tools are permitted. Apply the same cancellation, lease checks, time and page budgets as normal opens. Reuse the existing evidence checkpoint/carry path on recovery. Emit the existing web progress/evidence events; do not synthesize an unpaired `ToolMessage` for a call the model did not make.
- [ ] Preserve the existing provider-classified `error_type` in the temporary bundled adapter. Change page-open normalization to return successes and failed targets together. If the provider fails the whole batch, map its safe reason to each target. Keep the registry as the one URL canonicalizer and stop collapsing distinct query parameters. Project the outcome as `result_status` plus per-target evidence.
- [ ] Tighten `ProductWebSearchInput` in place. Remove model-supplied `mode`, preserve server mode and existing progress projection, and validate independent text queries, image-only requests, and mutual exclusion between a single image query and image targets. Update tool descriptions and research prompts to start with requested URLs and keep follow-up suggestions visibly separate.
- [ ] Run `python -m pytest -q tests/test_tavily_server.py tests/test_web_research_service.py tests/test_web_research_tool_session.py tests/test_web_search_retrieval_repair.py tests/test_web_tool_binding.py tests/test_required_web_streaming.py tests/test_web_research_continuation.py`, then run the isolated recovery case in Task 9.

## Task 3 — Cut bundled Tavily over to the installed SDK

**Files**

`app/ai/web_research/providers.py`, `app/ai/workflow/specialists.py`, `app/ai/mcp_integration.py`, `app/ai/mcp_config.json`, `app/core/config.py`, `.env.example`, `app/ai/tool_selection.py`, `docs/operations/web-research-rollout.md`, `tests/test_web_research_active_path_inventory.py`, `tests/test_web_research_config.py`, `tests/test_web_research_service.py`.

**Contract**

The existing Tavily search and page-open adapters consume the pinned `AsyncTavilyClient` (or their normal fake in tests) and yield Task 2 results. The provider receives only bounded, public requests and existing approved credentials. No default Tavily MCP subprocess remains after cutover.

- [ ] Add SDK fakes for search, extract, timeout, rate limit, auth failure and partial extract. Assert operation params, per-URL status, retained date/domain options and no transmitted raw exception in model output. Test `web_research_enabled=false`, client-only scope and a disabled Tavily provider independently.
- [ ] Record existing consumers of bundled `tavily_search`, `tavily_extract`, `tavily_map` and `tavily_crawl` in the release notes. Migrate built-in web search/open to `AsyncTavilyClient` in the existing provider classes. Preserve the default enabled behavior with a `WEB_RESEARCH_TAVILY_ENABLED` provider setting and the existing global/scope gates. Before replacing a deployment’s MCP entry, carry an explicit disabled state to that setting and review customized Tavily endpoints/credentials for parity. A credential being present is insufficient to re-enable capture or retrieval.
- [ ] Remove the default Tavily stdio registration, the bundled transport and its redundant normalization once consumers are cut over. Keep explicitly configured external MCP via the existing manager. Deployments that actually need independent Tavily map/crawl can use official MCP; leave them outside standard `web_open`. The app resolves identity by exact existing provider/tool scope.
- [ ] Run `python -m pytest -q tests/test_web_research_active_path_inventory.py tests/test_web_research_config.py tests/test_web_research_service.py tests/test_web_tool_binding.py tests/test_tool_search_runtime_exclusions.py tests/test_mcp_registry.py`. Update tests that asserted the removed bundled route to assert its absence and the preserved product behavior.

## Task 4 — Align discovery, trust and durable dispatch

**Files**

`app/ai/tool_search_tool.py`, `app/ai/tool_selection.py`, `app/ai/deferred_tool_binding.py`, `app/ai/hitl_config.py`, `app/ai/tool_effects.py`, `app/ai/tool_execution_policy.py`, `app/ai/workflow/middleware.py`, `app/ai/workflow/background_tools.py`, `tests/test_tool_selection.py`, `tests/test_tool_effects.py`, `tests/test_tool_search_output_contract.py`, `tests/integration/test_background_effects_postgres.py`.

- [ ] Add fixtures for two identical display names across origins; a scope-restricted custom agent; a selected tool whose catalog version changed; and one unavailable catalog while another returns results. Assert authorized exact binding, scopes and stable aliases. Mixed `query` plus `select` or `server_name` plus `select` is a typed invalid argument rather than silently changing modes. Preserve `query` plus `server_name` for scoped discovery.
- [ ] Add a fake MCP capability labeled read-only with no exact application trust rule and a confirmed read with an exact rule. Assert the first remains protected by the durable receipt/approval boundary and the second executes within its existing allowance. Repeat for a changed device tool instance after approval.
- [ ] Validate inputs in existing `ToolSearchInput` and emit existing `ToolSearchOutput` fields. Use the current selection snapshot and exact capability identity for inventory, search, bind, and call. Delete duplicate name/policy checks only when the fixtures show the canonical path covers every caller. Do not build a new catalog.
- [ ] Apply existing execution-policy trust at `may_write`/receipt admission. For an external catalog hint to permit read handling, require exact server-owned authorization for its origin and qualified ID in the applicable scope. Keep already established read-only built-ins and read-only skill resource operations. For approved persistent actions keep original receipt key, deadline, reconnect fence and uncertainty behavior.
- [ ] Run `python -m pytest -q tests/test_tool_selection.py tests/test_tool_search_output_contract.py tests/test_deferred_tool_binding.py tests/test_tool_effects.py tests/test_tool_execution_policy.py tests/test_client_mcp_mutation_approval.py` and the isolated PostgreSQL effect cases in Task 9.

## Task 5 — Align the MCP tester, server adapters and device boundary

**Files**

`app/services/mcp_service.py`, `app/api/mcp.py`, `app/schemas/mcp.py`, `app/core/mcp_adapter_utils.py`, `app/ai/client_runtime_tools.py`, `app/schemas/runtime_protocol.py`, `client_backend/api/mcp.py`, `client_backend/services/runtime_bridge.py`, and existing MCP/device tests.

- [ ] In `tests/test_mcp_service_redaction.py` provide a fake tool with a required integer and a manager spy. Call the tester with that field missing. Assert a bounded HTTP validation error and zero invocations. Test ambiguous names, untrusted mutations, and a synthetic exception containing a secret-like string. The full exception must be absent from the public response.
- [ ] In `tests/client_backend/test_mcp_tool_execution_api.py` and `tests/client_backend/test_runtime_bridge_dispatch.py` test corrupt schema arguments, stale catalog/session/instance and a valid scoped read. Only the valid capability should reach the fake local MCP server. Check both MCP structured failure and device transport failure are classified correctly.
- [ ] Replace warn-and-continue validation in the existing server test service. Use the existing Pydantic and `jsonschema.validators.validator_for` facilities where appropriate; never resolve arbitrary remote schema references. Reject invalid or unsupported schemas and sanitize field paths before emitting the error. Replace the untyped sidecar execute payload with a small Pydantic request matching its existing supported fields. Keep local-session and admin scopes.
- [ ] Reuse bound identity and the current execution policy for diagnostic reads; reject diagnostics for effects. Validate the advertised schema on the server and revalidate the current scoped binding at the device boundary. Carry typed outcomes over the current bridge envelope, retaining media bounds and the distinction between an MCP tool failure and a transport failure.
- [ ] Run `python -m pytest -q tests/test_mcp_api_security.py tests/test_mcp_service_redaction.py tests/test_mcp_adapter_utils.py tests/client_backend/test_mcp_tool_execution_api.py tests/client_backend/test_runtime_bridge_dispatch.py tests/test_client_tool_isolation.py tests/test_client_runtime_heartbeat.py`.

## Task 6 — Repair document, Planning, history, memory and skill contracts

**Files**

`app/ai/schemas.py`, `app/ai/rag_tools.py`, `app/ai/rag_tool_actions.py`, `app/ai/workflow/rag_execution.py`, `app/ai/planning_tools.py`, `app/ai/todo_actions.py`, `app/ai/workflow/planning_execution.py`, `app/ai/conversation_search_tools.py`, `app/ai/user_memory_tools.py`, `app/ai/skills_tool.py`, `client_backend/services/skill_runtime/resources.py`, `client_backend/services/skill_runtime/execution.py`.

- [ ] In `tests/test_rag_tool_actions.py` and `tests/test_planning_execution_graph.py` assert missing action operands are paired validation failures before any retrieval or plan state write. Add explicit empty plan replacement, duplicate IDs, a full plan that rejects an add without changing the items, invalid document ownership, unbounded grep input, and a recognized task counted exactly once after resume. Verify the existing control tests for dispatch and handoff.
- [ ] Tighten the existing flat action schemas with Pydantic validators and existing caps. Use explicit required fields from the design. Reuse the current RAG executor and Planning reducer. Check the planning capacity and duplicate ID constraints before modifying the plan list. Make schema-only callables fail closed if routed to generic execution, and use their graph executors to return the actual validated result, never a placeholder acknowledgement.
- [ ] In `tests/test_user_memory_tools.py`, `tests/test_conversation_search.py` and `tests/test_skills_tool.py` add scoped missing/ambiguous reference, expired skill binding, and invalid resource tests. Check that failure does not echo private input, and data from another project or device does not appear in excerpts.
- [ ] Replace string-only memory and conversation outcomes using their existing repositories and shared status projection from Task 1. Keep exact lookup IDs and bounded excerpt data. In the skill runtime, keep activation and resource retrieval read-only. Enforce exact command schema, bundle version and approved effect at the current dispatch point.
- [ ] Run `python -m pytest -q tests/test_rag_tool_actions.py tests/test_rag_execution_graph.py tests/test_planning_execution_graph.py tests/test_planning_answers_every_tool_call.py tests/test_base_agent_dynamic_handoff.py tests/test_user_memory_tools.py tests/test_conversation_search.py tests/test_skills_tool.py tests/client_backend/test_skill_dispatch.py tests/test_read_tool_result_binding.py`.

## Task 7 — Tighten widgets, utilities, and authored artifacts

**Files**

`app/ai/mcp_servers/widgets_server.py`, `app/ai/mcp_servers/time_server.py`, `app/ai/mcp_servers/calculator_server.py`, `app/ai/answer_visual_tools.py`, `app/ai/source_figure_tools.py`, `app/ai/workflow/recorded_generation.py`, `app/ai/agents/base_agent.py`, their existing tests, and a new `tests/test_time_server.py`.

- [ ] Add regression cases in widget tests for an unowned widget, stale and absent update versions, invalid typed state and closed-widget reads. Assert no state change on conflict. In calculator tests cover finite arithmetic, overflow, divide-by-zero and an unsupported complex power; in the new time-tool test cover an invalid requested zone, omitted zone and a configured time zone.
- [ ] Validate structured widget state and inject the owned session in the existing binding. Remove blind overwrite for updates and retain the existing version-conflict mechanism. Return bounded typed descriptors/errors through MCP. Use `math.isfinite` with Python arithmetic and `zoneinfo` with typed output. Add replay-safe classification for built-in read utilities through Task 4 policy.
- [ ] Extend artifact tests so validated visual/figure results reference only current, authorized source or image IDs and offloading doesn’t expose private intermediate content. Keep Canvas finalization and image generation on their existing paths. Confirm an ambiguous image 503 still creates one review item and does not auto-repeat the provider attempt.
- [ ] Run `python -m pytest -q tests/test_widget_contract.py tests/test_widget_state_coercion.py tests/test_widget_conversation_isolation.py tests/test_calculator_server.py tests/test_time_server.py tests/test_answer_visual_tools.py tests/test_source_figure_composition.py tests/test_canvas_specialist_rendering.py tests/test_provider_resilience.py`, then run the recovery image case in Task 9.

## Task 8 — Remove obsolete provider paths and verify catalog shape

**Files**

`app/ai/mcp_servers/brave_image_search_server.py`, `app/ai/web_research/providers.py`, `app/ai/workflow/specialists.py`, `app/ai/mcp_config.json`, `docs/operations/web-research-rollout.md`, `tests/test_web_research_active_path_inventory.py`, `tests/test_web_image_service.py`, `tests/test_web_image_relevance_regressions.py`.

- [ ] Replay existing Brave fixtures through the approved current adapter and an HTTPX mock. Compare exact preserved fields, locale, safe-search, candidates, image attribution, byte validation and no-output failure. Test that disabled/no-key configuration makes zero provider calls.
- [ ] If the adapter’s deployed consumers are only the built-in image session, replace its bundled stdio hop with HTTPX in the existing provider adapter. Keep the provider’s configured cap, timeout, status handling and domain checks. Migrate provider enable/disable behavior at cutover as in Task 3, then remove the bundled wrapper. If independent consumers need the MCP capability, retain that deliberate MCP integration and remove any duplicate attempt to provide both transports to product chat.
- [ ] Inspect the final inventory from server config and from a connected staging sidecar. Compare allowed origins, callable names, argument schemas and enabled flags against the design matrix. Remove unused aliases or diagnostic registrations only after references and behavior are checked. Preserve the core identity and graph controls.
- [ ] Run `python -m pytest -q tests/test_web_research_active_path_inventory.py tests/test_web_image_service.py tests/test_web_research_images.py tests/test_web_image_relevance_regressions.py tests/test_web_published_source_scope.py tests/test_web_tool_output_privacy.py`. Verify normal discovery cannot select raw provider tools as a shortcut around the research session.

## Task 9 — Verify and release in place

- [ ] Collect the baseline and updated results for the same scripted prompts in Thai and English. Include bare URL, URL with a question, partial extract, web search, RAG, Planning, tool discovery collision, offloaded result, visible widget, device reconnect and an approved fake mutation. Record first useful result, calls made, status, output bytes and model tokens in the test run.
- [ ] Run PostgreSQL tests using a disposable database specified by `TEST_DATABASE_URL` and an isolated Redis specified by `TEST_REDIS_URL`. Use `python -m pytest -q -rs tests/integration/test_background_recovery.py tests/integration/test_background_effects_postgres.py tests/integration/test_background_commands_postgres.py tests/integration/test_planning_worker_resume_postgres.py tests/integration/test_tool_execution_receipt_repository_postgres.py tests/integration/test_tool_result_blob_repository_postgres.py`. Expect the applicable process cases to execute without a skip; include Linux prefork and a Windows smoke run.
- [ ] Verify report invariants. Every exact URL attempted has an outcome, every model tool call is paired once, invalid inputs send zero actions, budgets cap previews without a blob store, and a crash or disconnect around a possible write produces zero repeat effects. Compare the launcher and sidecar health, logs, authorized calls and model/provider usage reports.
- [ ] Stage API, chat worker, Celery Beat and the matching sidecar. Smoke-test Compose against a public extract, one controlled MCP integration and one controlled skill. Use an authorized Reddit integration only if Reddit-thread coverage is part of the release. Record provider-specific failures and retain direct comparisons with known public pages.
- [ ] Before a breaking tool-schema cutover, stop accepting new background work through the existing switch and let affected accepted work drain or stop cleanly. Preserve existing persisted history and receipts. Deploy the reviewed components at the same revision, validate startup, and reopen admission. For rollback after work has been accepted, keep its ownership and receipts intact and drain before switching revisions. No task requires a new database schema.
