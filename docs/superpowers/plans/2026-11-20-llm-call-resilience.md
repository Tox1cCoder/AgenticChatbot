# LLM Call Resilience Implementation Plan

> Use `superpowers:executing-plans` to implement this plan task by task. Run each task's focused tests before committing it locally. Status as of 2026-11-27 is below; the only open item is the example env file edit.

**Goal**

Recover from transient model failures within a predictable routing time budget. Route to an eligible Chat agent when the router cannot decide, and end a broken answer stream with a retryable error once answer text has started.

**Architecture**

Use one shared retry loop from `RoutingService.route()`, `RuntimeModelMiddleware.awrap_model_call()`, and `BaseAgent._ainvoke_with_retries()`. Put the streaming guard where the existing specialist middleware owns both retries and recovery. Configure network timeouts in the existing model constructors, preserve the router’s separate deadline, and project retry notices and terminal errors through the existing stream.

**Stack**

Python 3.11+, Pydantic, LangChain, LangGraph, HTTPX, the OpenAI and Gemini adapters, and pytest. The review reproduced behavior in the local Python 3.13 environment with LangChain Core 1.6.3, OpenAI 2.54.0, and Google Gen AI 2.23.0. The project’s dependency declarations govern supported installs.

## Follow-up (2026-12-15)

The example environment now matches the shared retry policy and router defaults on this branch. The settings contract, provider resilience, and routing deadline suites passed all 81 selected tests. The December integration combines this policy with per-attempt answer visibility and keeps typed errors for Reply only and document-scoped turns.

## Status (2026-11-27)

Branch `feat/llm-call-resilience` in `.worktrees/llm-call-resilience`, base `80d9bc9b`. Not merged or pushed.

| Item | Result |
| --- | --- |
| Tasks 1–7 | Implemented `128fff4`..`80034111`. |
| Example env file | **Pending: blocked for the agent.** The global secrets guard refuses agent Read/Edit of the example env file. Edit to apply: replace its three retired lines `OPENAI_REQUEST_TIMEOUT_SECONDS=60`, `PROVIDER_RETRY_ATTEMPTS=3`, and `PROVIDER_RETRY_DELAY_SECONDS=1.0` (lines 61–63) with `LLM_REQUEST_TIMEOUT_SECONDS=600.0`, `LLM_CONNECT_TIMEOUT_SECONDS=5.0`, and `LLM_MAX_RETRIES=2`. Next to `ROUTING_ATTEMPT_TIMEOUT_SECONDS=6.0` (line 341), add `ROUTING_TIMEOUT_SECONDS=15.0` and `ROUTING_MAX_ATTEMPTS=2`. `test_provider_resilience_settings_are_documented_and_retired_ones_are_gone` pins this and fails until the edit lands. |
| Routing runbook | The metric table entry said `routing_timeout` meant latency past 8 s. It now describes the 15 s budget, the 6 s attempt cap, and degradation to Chat (`d6fd32fc`). |
| Compatibility smoke (Task 1) | Run for real in a scratch Python 3.11.14 venv with the frozen pins: langchain-core 1.5.0, langchain 1.3.14, langgraph 1.2.9, langchain-openai 1.4.0, langchain-google-genai 4.3.1, google-genai 2.13.0, openai 2.46.0, httpx 0.28.1, pydantic 2.13.4. Test tooling was pytest 9.0.3 and pytest-asyncio 1.4.0, because the frozen 1.3.0 cannot load the repository's conftest hook. Across eight resilience modules, the first run had 5 failures, all version-bound test fixtures: the 4.4-only `_aclassified_stream`, `delattr` on the already-absent `ModelError`, and the 1.6-only `ModelRateLimitError`. After `5b545ab6`: 188 passed, 1 skipped on the frozen set, and 189 passed on the current `.venv`. |
| Typed errors per path | Fresh turn, Resume, internal SSE, AI SDK, and AI-service allowlist were already covered. Continue lost status and code when the resumed stream *raised* a typed `CustomHTTPException`. Fixed in `19edc1f0` and tested for both the projected `error` event and the raised exception, each ending with the generation row `failed`. Persistence keeps the established failure history: the generation row is `failed` with terminal reason `stream_exception` or `stream_error`, and the stored assistant message is "Error generating response: …". The error code is not persisted, because the generation row has no column for it. |
| Review of `19edc1f0` | A fresh review found no defect in the change. Deferred minors on adjacent Resume paths are listed in the ledger. |
| Focused union + Ruff | 597 passed. Two known failures: the example env contract above, and the pre-existing home-path check on `README.md` and an October spec. Ruff clean. |
| Full suite | 30 failed, 7264 passed, 455 skipped, 8 errors (`.venv`, no `-x`). The failure set is identical to the run recorded after the final-review fixes (29 failed, 8 errors: environment, credential, and DB-dependent tests in a worktree without its own env file), plus the one intentional example-env contract test. |

### Isolated live acceptance, 2026-11-27

Setup: this worktree's API served on `127.0.0.1:8010` from the `agents` interpreter (Python 3.11). It was started from the main repository root, so Settings' working-directory `.env` fallback loaded the configured credentials, and it shared the local Postgres, Redis, and Qdrant. Provider HTTPS went through a local CONNECT proxy, set with `HTTPS_PROXY` for that process only, which can stall, refuse, or cut tunnels by host without decrypting TLS. Router: Gemini (`generativelanguage.googleapis.com`). Answer: OpenAI (`api.openai.com`). Recordings are in `.codex_logs/resilience-*.json`.

| Scenario | Result |
| --- | --- |
| Normal routing | Router decided at 4.22 s. First token at 12.35 s, complete at 15.84 s. No retries. |
| Stalled router (all Gemini tunnels held) | Attempt 1 at 0.13 s. The retry started at 6.59 s (6 s cap plus backoff). `chat_agent` was selected at 12.59 s, within the 15 s budget. The server logged `Router failed with routing_timeout; degrading turn … to chat_agent`. The answer completed at 21.44 s. The pre-change budget (8 s total) would have failed with `routing_timeout`, per the offline simulation in the ledger. |
| `Search the web for the latest review of the Steam Deck OLED.` under the stall | `chat_agent` at 12.56 s. The checkpointed decision was `requires_web: true`, `research_mode: quick`, reason `router unavailable (routing_timeout)`. Chat handed off to `search_agent`, which ran `web_search`. Completed at 44.42 s. |
| `Tìm trên web các đánh giá mới nhất về Steam Deck OLED.` under the stall | `chat_agent` at 12.63 s. Same decision fields as the English request. `hand_off` to `search_agent`, then `web_search`. Completed at 64.52 s. |
| OpenAI tunnel cut right after the first public answer token | First token at 70.75 s after reasoning. Terminal `error` at 70.80 s with status 503 and `provider_stream_interrupted`. The streamed partial tokens stayed in place. No new OpenAI tunnel opened (no retry, no fallback, no replay). Generation `failed`. The stored message is the established "Error generating response: …". |
| Stop while a retry is scheduled (new OpenAI tunnels refused) | `provider_retry` arrived at 1.89 s (attempt 2 of 3, 0.404 s delay). Stop returned 200, generation `stopped` with `user_requested`. No further OpenAI tunnel and no fallback call. As already documented, the stream ends without a terminal event after Stop. |

## Review evidence and implementation scope

- The original failure used a six-second first attempt and an eight-second total routing budget. The second attempt had about two seconds left. The [routing service](../../../app/ai/workflow/routing.py) already tracks separate attempt and total limits.
- A sandboxed v3 graph replay emitted `Hel` from the primary model. The proposed `on_llm_new_token` guard stayed false, and the existing [recovery middleware](../../../app/ai/workflow/middleware.py) called the fallback, which emitted `Recovered`. The native protocol delivered both deltas through `on_stream_event` and the app’s v3 translator.
- A real Gemini `GoogleRateLimitError` created by the installed adapter had retry headers on its chained cause. OpenAI 2.54.0 rejected a response containing both `Retry-After: 3600` and `x-should-retry: true`. [OpenAI SDK source](https://raw.githubusercontent.com/openai/openai-python/v2.54.0/src/openai/_base_client.py)
- The current explicit-web helper recognized English and missed `Tìm trên web các đánh giá mới nhất`. The [inventory](../../../app/ai/workflow/inventory.py) distinguishes an existing agent from an enabled and attached agent.
- The focused baseline was **102 passing tests**. The stream and SDK behavior above came from separate offline probes.

The background design is `~/claude-assistant/knowledge/plans/llm-call-resilience.md`. Use the decisions and verification steps in this file for implementation. The shared retry loop covers the router, answer-specialist calls, and calls through `BaseAgent._ainvoke_with_retries()`. Auxiliary title, suggestions, token counting, compaction internals, document processing, and image-generation calls keep their existing policies.

## Settings and behavior

| Scope | Decision |
| --- | --- |
| OpenAI HTTP | Default to `httpx.Timeout(600.0, connect=5.0)`. The 600 seconds configure read, write, and pool timeouts; reads are bounded per chunk. |
| Gemini HTTP | Pass 600 seconds through the existing LangChain timeout field. The adapter converts it to milliseconds and the SDK transport determines the timeout semantics. The independent five-second connect setting applies to OpenAI in this change. |
| Router | Default to 15 seconds total, six seconds per attempt, and at most two attempts. Keep `ROUTING_TIMEOUT_SECONDS`, `ROUTING_ATTEMPT_TIMEOUT_SECONDS`, and `ROUTING_MAX_ATTEMPTS`. Apply the smaller of the routing attempt cap and the application retry limit. |
| Application retries | Default to two retries per provider, first delay 0.5 seconds, exponential backoff capped at eight seconds before jitter. Use `1 - 0.25 * random()` for jitter. |
| Retry headers | Parse milliseconds, seconds, and HTTP dates. A finite delay over 120 seconds stops retries before an override is considered. A valid delay must fit any remaining routing budget. |
| Permanent failures | Context overflow goes to its existing compaction path. Authentication, authorization, missing model, and invalid request errors are permanent for the same provider, including HTTP 400/401/403/404 with an override header. This permanent-status rule is an application choice. |
| Transport ownership | Keep SDK retries at zero on the covered paths, including the alternative provider. Propagate Stop and other cancellation immediately. |
| Public stream | Retry before answer output. A provider failure after answer text starts ends the stream with `provider_stream_interrupted` and status 503. Retrying the turn is a user action. |

Keep `llm_request_timeout_seconds` (600.0), `llm_connect_timeout_seconds` (5.0), and `llm_max_retries` (2) as the only new settings. Replace `OPENAI_REQUEST_TIMEOUT_SECONDS`, `PROVIDER_RETRY_ATTEMPTS`, and `PROVIDER_RETRY_DELAY_SECONDS` in the example configuration after migrating their call sites. Existing router overrides continue to take effect. Keep `routing_timeout` as an active error code.

## Task 1. Implement the shared retry policy

**Files**
Create `app/ai/provider_resilience.py` and `tests/test_provider_resilience.py`. Modify `app/core/config.py`.

- [x] Add failing tests for real SDK exceptions with wrapped causes. Cover Gemini 429 with headers on `__cause__`, wrapped transport timeouts, HTTP 408/409/429/5xx, permanent 400/401/403/404, and a 503 with `x-should-retry: false`. For `429 + Retry-After: 3600 + x-should-retry: true`, assert zero retries. Include seconds, milliseconds, a future HTTP date, a malformed value, and nonfinite input. A generic client exception and an invalid URL must be raised after one attempt.
- [x] Implement `is_retryable(exc: BaseException) -> bool` and the private header parser in the shared module. Walk a bounded chain of `__cause__` and `__context__` links for HTTP metadata, using the first available response and guarding against cycles. Read headers case-insensitively. Check cancellation and context overflow first, then permanent errors and the 120-second ceiling, then the override header, HTTP status, the optional LangChain classification, and concrete transport exceptions. Match transient connection, timeout, and remote protocol failures by type, including the HTTPX types already available in the project. If handling optional aiohttp types, import them only when installed.
- [x] Access `langchain_core.exceptions.ModelError` through an optional lookup. Use HTTP and transport classification on versions without the type. Keep the existing context-overflow detector. Exercise the compatibility branch with a missing `ModelError` attribute and run the import and retry-policy smoke test with the project’s pinned LangChain Core 1.5.0 on its supported Python version. [Dependency declarations](../../../pyproject.toml) · [Frozen Windows environment](../../../requirements.txt)
- [x] Implement `async call_with_retry(call, *, max_retries, retry_on=is_retryable, retry_result=None, deadline=None, on_retry=None)`. Take a zero-argument async callable and return its result. For each attempt, return a result accepted by `retry_result` immediately. For a rejected result or eligible exception with attempts remaining, prefer the parsed retry delay and otherwise compute backoff with jitter. Return the last rejected result or re-raise the last exception when the budget or attempt limit is spent. Keep retry arithmetic and sleeping in this function.
- [x] Read `deadline` as an absolute `asyncio.get_running_loop().time()` value. If the next delay consumes the remaining time, surface the current outcome before sleeping. The router owns the active-attempt cancellation in Task 3. Invoke `on_retry(next_attempt, max_attempts, delay_seconds)` only when the retry will be scheduled. Catch `Exception` so `CancelledError` propagates during the call and backoff.

- [x] Test zero retries, exact attempt counts, the last exception and last failed result, cancellation during the call and sleep, and the deadline refusing a retry whose header delay would consume it. Verify rate limits with visible text are covered by Task 4. Add the three settings with positive timeout validation and a retry range of 0–10.
- [x] Run `.venv/Scripts/python.exe -m pytest tests/test_provider_resilience.py -q`. Use mocked delays and a blocked coroutine for cancellation. Preserve the existing per-attempt usage API.

## Task 2. Configure timeouts in the existing model constructors

**Files**
`app/ai/model_factory.py`, `app/ai/agent_config.py`, `app/ai/agents/base_agent.py`, `app/core/config.py`, `.env.example`, and `tests/test_model_factory_runtime.py`.

- [x] Test OpenAI connect/read/write/pool timeouts and Gemini timeout conversion in the actual request options passed to the SDK. Test the existing legacy Gemini factory, caller timeout overrides, and a single SDK attempt under a simulated 503. Keep these tests offline.
- [ ] Set provider-specific defaults in `_create_openai_model()` and `_create_gemini_model()`. Forward `create_model(timeout=...)` to the Gemini constructor as well as OpenAI. Use an explicit `is None` check for the default. Give OpenAI overrides the existing HTTPX timeout or numeric form and pass Gemini a numeric value in seconds. Set the same Gemini default in `create_langchain_model()`. Keep `max_retries=0` for these clients. Remove the redundant timeout argument passed by `BaseAgent` and retire the old OpenAI setting after all readers are migrated. Document the three new `LLM_*` settings in `.env.example`.
- [x] Run `.venv/Scripts/python.exe -m pytest tests/test_model_factory_runtime.py tests/test_model_usage_client_retry_config.py tests/test_production_readiness_contract.py -q`. Assert field names and units from request options so an ignored constructor argument cannot pass the test.

## Task 3. Give the router a bounded retry budget

**Files**
`app/ai/workflow/routing.py`, `app/core/config.py`, `.env.example`, [the routing runbook](../../operations/routing-v2-rollout.md), `tests/test_routing_service.py`, `tests/test_routing_attempt_deadline.py`, and `tests/test_routing_startup_validation.py`.

- [x] Extend the existing deadline tests. Cover a first attempt that reaches its cap and a second that succeeds within the total budget, a stalled router that returns a typed timeout, and a `Retry-After` delay longer than the remaining budget. Use scaled-down real timers or an injected monotonic clock with controlled awaits. Preserve the existing tests for default and explicitly configured router reasoning effort.
- [x] In `RoutingService.route()`, calculate the absolute total deadline and call the shared loop with `max_retries=min(routing_max_attempts - 1, llm_max_retries)`. Wrap each complete attempt, including parsing and live target validation, in `asyncio.timeout(min(per_attempt_cap, remaining))`. Enforce the overall bound around the shared loop with `asyncio.timeout_at(deadline)`. Preserve Stop cancellation. Leave `_invoke_recorded()` inside the attempt so usage counts actual provider calls.
- [x] Retry invalid structured output and typed target errors according to the existing routing validation behavior, within the same budget. Keep `_record_schema_invalid()` and `_record_target_race()` at the attempt boundary. Carry the actual attempt count into existing success and failure diagnostics. Use `routing_timeout` for deadline expiry, `routing_invalid_output` for invalid structure, `routing_target_unavailable` for target failure, and `routing_provider_unavailable` for terminal provider failures. Keep structured router output private and keep the SDK client timeouts separate from the router budget.
- [ ] Change the default routing total from eight to 15 seconds and document the proposed defaults and override behavior. Update [.env.example](../../../.env.example) and the runbook. Run `.venv/Scripts/python.exe -m pytest tests/test_routing_attempt_deadline.py tests/test_routing_service.py tests/test_routing_startup_validation.py tests/test_workflow_error_contract.py -q`.

## Task 4. Guard answer recovery and carry a typed terminal error

**Files**
`app/ai/workflow/middleware.py`, `app/ai/provider_resilience.py`, `app/ai/graph.py`, `app/services/ai_service.py`, `app/services/message_service.py`, [the answer streaming contract](../../frontend/answer-streaming.md), and the tests below.

- [x] Add a failing integration test with a compiled `chat_agent` subgraph, a model that yields `Hel` then raises a transient error, and a configured fallback. Consume `iter_v3_events_from_graph()` through `GraphPublicStreamProjector`. Assert one primary attempt, zero fallback calls, one copy of the partial text, one terminal 503/`provider_stream_interrupted`, and an error finish. Use a fake async provider that yields chunks through the framework’s native protocol without calling `on_llm_new_token` itself. Cover the tuple fallback path and web-answer previews after a successful web tool.
- [x] Put the shared retry loop inside `RuntimeModelMiddleware.awrap_model_call()`, where a single guard covers attempts, compaction, and fallback. Install a scoped inherited callback for the model call. Handle native `on_stream_event` text deltas and ordinary `on_llm_new_token` text chunks. Track the active run and honor the existing internal-call tags. Reasoning, tool-call arguments, and empty chunks leave retries available. Record the first nonempty answer-class text synchronously at the producer callback, before consumer scheduling or publication filtering. This conservatively also protects answer text that the projector temporarily buffers. Reset the callback context in `finally`.
- [x] Check the guard before same-provider retry and before the existing recovery branches. On a committed provider interruption, raise a sanitized `CustomHTTPException(503, "The provider connection was interrupted. Retry the answer.", "provider_stream_interrupted")` chained from the original error. Before commitment, preserve one context compaction and one eligible provider fallback, each under the same guard. Give the fallback its own retry limit. Keep control-flow and budget exceptions on their current paths. Keep the existing middleware stack and run its preflight, usage recording, and execution accounting on every provider attempt.
- [x] Carry the terminal error through existing owners. In `_stream_failure_event()` project the recognized typed error as `error`, `status_code`, and `error_code`. In `AIService._map_workflow_stream()` preserve those allowlisted fields. In the fresh-turn message-service path, keep the terminal error distinct from `bot_response` and use the existing failure settlement with its error status and code, so the generation row ends failed and the message stream emits `error`. Preserve the fields through the corresponding Resume and Continue error paths. Keep the established failure-history behavior and preserve the partial live text through termination. Wire metadata uses the existing `data-stream-error` plus strict AI SDK `error` frame and `finishReason: "error"`. Internal SSE already has fields for status and code.
- [x] Add tests for reasoning-only and tool-fragment failures before text, a pre-text primary that exhausts three attempts and a fallback that gets its own attempts, and a fallback that fails after its own first text. Assert context-overflow compaction occurs once before text, usage is recorded per provider attempt, and Stop triggers neither retry nor fallback. Verify both SSE adapters and failure settlement, including a resumed turn.
- [x] Run `.venv/Scripts/python.exe -m pytest tests/test_specialist_middleware.py tests/test_langchain_v3_dependency_probe.py tests/test_graph_stream_projection.py tests/test_model_usage_workflow_instrumentation.py tests/test_message_service_event_streaming.py tests/test_routing_v2_continuation_streaming.py tests/test_internal_sse_stream_contract.py tests/test_ai_sdk_v6_stream_contract.py -q`.

## Task 5. Degrade routing to eligible Chat and preserve explicit web intent

**Files**
`app/ai/workflow/graph_builder.py`, `app/ai/workflow/contracts.py`, `app/ai/web_research/policy.py`, `tests/test_production_workflow_graph.py`, `tests/test_web_research_policy.py`, and `tests/test_workflow_end_to_end.py`.

- [x] Extend the route-node tests for provider failure, router deadline, invalid structured output, and failed resolution of the nominated node. Cover missing, disabled, and detached Chat separately. Assert missing runtime wiring still finalizes a typed error and that cancelling the turn stays cancellation.
- [x] In `make_route_node()`, use the same success-state update for normal and degraded routes after resolving an eligible target. Check `inventory.is_routable("chat_agent")` before resolving the Chat node. Treat missing inventory, router, or context builder as wiring failures. Catch `KeyError` at the inventory node lookups. If Chat is ineligible or its node cannot resolve, preserve the original typed routing error. Record accepted degradation as `AgentTransition(source="router_degraded")` and preserve the rest of the route state, including inventory version and executing phase. Verify the existing public `agent_selected` event.
- [x] Apply `enforce_web_requirement()` to the already-built `routing_context.message` when constructing the degraded decision. Extend the shared policy’s explicit request detection with Vietnamese phrases such as `tìm trên web`, `tìm trên mạng`, and `tra cứu trực tuyến`, including case-insensitive matching. Test `Search the web for the latest review` and `Tìm trên web các đánh giá mới nhất` as `requires_web=True` with `research_mode="quick"`. Include a non-search sentence that mentions the web and respects the existing policy. Preserve the router’s failure metrics and log the selected degradation with the original error code.
- [x] Run `.venv/Scripts/python.exe -m pytest tests/test_production_workflow_graph.py tests/test_web_research_policy.py tests/test_workflow_end_to_end.py tests/test_checkpoint_serializer.py -q`.

## Task 6. Migrate the legacy retry loop

**Files**
`app/ai/agents/base_agent.py`, `app/core/config.py`, `.env.example`, `tests/test_provider_generation_failure_is_retried.py`, and `tests/test_model_usage_workflow_instrumentation.py`.

- [x] Keep tests for an HTTP 200 response with a failed-generation marker. Add cases for terminal 401 after one call, configured zero retries, cancellation, and returning the last failed result after exhaustion. Verify a failed result followed by a permanent exception surfaces that exception.
- [x] Replace the loop in `_ainvoke_with_retries()` with `call_with_retry()` and use `_failed_generation_reason()` as the failed-result predicate. Keep its signature, recorder-less invocation, and existing usage operation across attempts. For legacy callers that publish model output, bind the Task 4 guard around the enclosing model invocation and check it for both exception and result retries. Ensure `_invoke_turn_with_fallbacks()` and `_invoke_turn_with_overflow_retry()` also honor the guard so the enclosing reasoning-summary, compaction, and provider recovery branches cannot replay committed text. Test that any such caller propagates the same typed failure through its public boundary. Retire the old retry settings and update existing tests that monkeypatch them.
- [x] Run `.venv/Scripts/python.exe -m pytest tests/test_provider_generation_failure_is_retried.py tests/test_model_usage_workflow_instrumentation.py tests/test_rag_agent.py tests/test_planning_agent_rubric.py tests/test_graph_tool_budget.py -q`.

## Task 7. Report a scheduled retry through the existing stream

**Files**
`app/ai/workflow/middleware.py`, `app/services/event_streaming/events.py`, `app/services/event_streaming/langchain_v3.py`, `app/services/event_streaming/graph_public_projection.py`, `app/services/event_streaming/internal_sse.py`, `app/services/event_streaming/ai_sdk_v6.py`, `demo.py`, and `docs/frontend/answer-streaming.md`.

- [x] Use the existing `_stream_writer()` at the answer-recovery call site to publish `provider_retry` with `attempt`, `max_attempts`, and `delay_seconds`. Translate it through the custom channel, including the tuple fallback, and allowlist those fields. Keep the internal SSE event and emit a transient `data-provider-retry` in AI SDK. Display the delay and attempt count in Streamlit’s active stream status for fresh turns and its existing Resume/Continue paths. Keep router internals private.
- [x] Test a scheduled retry, a cancelled wait, rejected extra fields, both SSE projections, and the status update. Check that failed attempts followed by a terminal error still use the error path in Task 4. Run `.venv/Scripts/python.exe -m pytest tests/test_graph_stream_projection.py tests/test_internal_sse_stream_contract.py tests/test_ai_sdk_v6_stream_contract.py tests/test_demo_stream_rendering.py tests/test_ai_sdk_wire_fixtures.py -q`.

## Task 8. Verify release behavior

- [x] Run `.venv/Scripts/python.exe -m pytest -q -x` and `.venv/Scripts/python.exe -m ruff check app tests demo.py`. Record the tested package versions. Run the compatibility smoke test against the frozen dependency set from Task 1.
- [ ] Sweep for obsolete `openai_request_timeout_seconds`, `provider_retry_attempts`, and `provider_retry_delay_seconds` references; verify `ROUTING_*` remains documented. Check the active model and router/legacy call sites to confirm there is one retry loop per covered provider call.
- [x] In an isolated test environment, measure normal routing and fallback with the same test model. Verify a stalled router selects Chat within the routing budget when Chat is eligible. Send one English and one Vietnamese explicit web request under degradation and inspect the resulting decision. Simulate a dropped answer stream after public text and verify no restart, a failed terminal state, and the typed retryable error. Check that Stop during backoff prevents another provider call.
- [x] Record baseline and updated routing timing, retry counts, and stream outcomes in the implementation handoff. Use the focused tests to distinguish offline contract verification from the isolated live results.
