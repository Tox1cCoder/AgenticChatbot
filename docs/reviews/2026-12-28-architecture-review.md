# Chat architecture review · 28 December 2026

Reviewed `Thai-Postgre-FastAPI` at `633266e0` against the [middleware plan](../superpowers/plans/2026-12-07-langchain-langgraph-middleware.md), [long-session roadmap](../superpowers/plans/2026-12-10-long-session-tool-harness-roadmap.md) and [integration record](../superpowers/plans/2026-12-24-branch-integration.md). This review covers chat execution, tool effects, streams, search and packaging. It makes no runtime changes.

**Fix the receipt lifecycle before expanding automatic execution.** Keep LangGraph as the parent workflow and LangChain `create_agent` for specialists. The highest-risk failures occur between the model loop, tool dispatch and database commits. A new orchestration layer would leave those failures in place.

## 1. Prevent duplicate actions

The following four probes used simulated actions. The first two exercised the production repository on a migrated PostgreSQL database. The other two used the scripted model and receipt fixture in [Planning mutation tests](../../tests/test_planning_mutation_safety.py).

| Priority | Reproduction and observed result | Required behavior |
|---|---|---|
| P0 | Reject a call, retry successfully, then replay the same key. The successful callback ran **twice** and the row remained `failed`. [Service](../../app/services/tool_execution_receipt_service.py#L165) · [Repository](../../app/repositories/tool_execution_receipt.py#L135) | One caller atomically reclaims a confirmed rejection. Persist its result and return it on replay. |
| P0 | Supply a valid owner and a missing conversation. The foreign-key failure entered the duplicate-key handler. The callback ran **once without a receipt**. [Reservation](../../app/repositories/tool_execution_receipt.py#L76) · [Missing row](../../app/repositories/tool_execution_receipt.py#L104) | Only a committed reservation permits execution. Propagate unrelated database errors. Stop on an owner mismatch or missing scope. |
| P0 | Lose the response to `send_report(m1)`. Have the model request the same action in its next round as `m2`. Both calls ran before Planning received the uncertainty flag. [Dispatch](../../app/ai/workflow/middleware.py#L729) · [Parent check](../../app/ai/workflow/planning_execution.py#L835) | After the first unknown outcome, block subsequent writes immediately and finish with a reconciliation message. Already dispatched concurrent calls need separate reconciliation. |
| P1 | Start a fresh public specialist with an outstanding receipt for its task. It issued zero receipt queries and omitted the unknown flag. This simulates fresh middleware after resume. [Public outcome](../../app/ai/workflow/specialists.py#L1030) · [Worker check](../../app/ai/workflow/specialists.py#L685) | Reconcile durable state for public and delegated runs before another mutation and before deciding whether to [continue](../../app/ai/workflow/continuation.py#L291). Verify with an actual pause and resume. |

**Use one database decision for the right to execute.** The service retries a failed row while the repository only completes reserved rows. Use [SQLAlchemy PostgreSQL upserts](https://docs.sqlalchemy.org/en/20/dialects/postgresql.html#insert-on-conflict-upsert) targeting `execution_key`, with an owner-scoped conditional update from `failed` to `reserved` and `RETURNING`. Commit before calling the provider. If no row returns, inspect the existing owned receipt. A missing row must never imply a fresh claim. Surface a zero-row completion as an unresolved outcome unless a recorded result proves completion.

Only definite rejection should become retryable. The [generic exception branch](../../app/services/tool_execution_receipt_service.py#L244) assumes every unexpected failure means the provider rejected the action. Preserve uncertainty after dispatch. Also close the [missing identity path](../../app/ai/workflow/middleware.py#L249), where a recognized mutation can currently run as an ordinary tool.

Use the existing [LangChain middleware hooks](https://docs.langchain.com/oss/python/langchain/middleware/custom) to restrict the next offer and enforce the decision at execution. Keep tool-call and result pairing intact. The [provider callback](../../app/ai/workflow/middleware.py#L747) accepts and discards keyword arguments, including the [idempotency key](../../app/services/tool_execution_receipt_service.py#L265). No production tool declaring this capability was found. Keep it disabled until a provider-bound test proves delivery.

Add the first two cases to the [PostgreSQL suite](../../tests/integration/test_tool_execution_receipt_repository_postgres.py), including two simultaneous retries. Revise its [foreign-owner expectation](../../tests/integration/test_tool_execution_receipt_repository_postgres.py#L249), which currently permits an unrecorded effect. The [unit test](../../tests/test_tool_execution_receipt_service.py#L197) checks only the first retry.

## 2. Bound long turns and detect stalled streams

**P1 · Planning still gives workers independent budgets.** [Worker requests](../../app/ai/workflow/specialists.py#L305) carry no execution budget. Each [accountant](../../app/ai/workflow/specialists.py#L1159) starts fresh. [Collection](../../app/ai/workflow/planning_execution.py#L1150) increments task and wave counts without charging model or tool calls. Keep the native call limits. Allocate each worker a share before fan-out, reserve a final answer, and merge actual usage once per dispatch and task using the existing [result reducer](../../app/ai/workflow/state.py#L76). Test two parallel workers, retry, resume and a second wave under one small cap.

The [production scope resolver](../../app/ai/graph.py#L1412) also always returns an empty tuple, meaning inherited specialist access. The narrower allowlist tests exercise a policy production never supplies. Make inheritance and zero permitted tools distinct before introducing read-only background work. Exercise the real resolver with a deferred tool refresh.

**P1 · An idle upstream can appear healthy forever.** The [server](../../app/services/event_streaming/ai_sdk_v6.py#L47) emits comments every 15 seconds. The [sidecar](../../client_backend/services/server_api.py#L405) assumes silence is normal and disables its read timeout, while its [downstream stream](../../client_backend/api/messages.py#L218) keeps emitting local heartbeats. For AI SDK routes, use an [HTTPX read timeout](https://www.python-httpx.org/advanced/timeouts/) covering several heartbeat intervals. Map a stall to the existing incomplete-stream error. Test a silent open socket, a long tool call with heartbeats, and a lost terminator after finish. Keep internal streams separate until their heartbeat contract is verified.

Avoid automatic POST replay. [Initial submission](../../app/api/ai_sdk.py#L620) generates a new ID on each request. [Continue](../../app/api/ai_sdk.py#L821) already passes an idempotency key. Add an owner-scoped submission key before reconnect retries. For work that must survive host replacement, the [startup reaper](../../app/services/generation_reaper.py#L61) still needs a durable lease with a version check to prevent a stale producer from committing.

## 3. Repair deployment and error contracts

| Priority | Evidence | Smallest fix and verification |
|---|---|---|
| P1 | [Hatch](../../pyproject.toml#L114) ships only `app` and `client_backend`. Importing the extracted wheel outside the checkout failed on [shared.skills.commands](../../client_backend/services/local_skills_registry.py#L21). The [server](../../app/ai/client_runtime_tools.py#L14) needs the same package. | Include `shared` in the [wheel packages](https://hatch.pypa.io/latest/config/build/#packages). Smoke-test imports from a clean installation outside the source tree. |
| P1 | [Requirements](../../requirements.txt#L275) and [Conda](../../environment.yml#L307) pin pytest-asyncio 1.3.0. Collection aborted with an unknown [loop factory hook](../../tests/conftest.py#L138). | Align both with the [dev minimum](../../pyproject.toml#L101). Run collection in the frozen environment as well as checking dependency resolution. |
| P1 | [Search](../../app/repositories/conversation.py#L22) lowercases input in Python and fields in PostgreSQL. With libc `C`, `ÉTÉ` became `ÉtÉ` and `ПОГОДА` stayed uppercase. Both searches missed existing messages. | Apply the same supported [Unicode-aware collation](https://www.postgresql.org/docs/17/collation.html) and SQL casing to terms, fields and [snippet positioning](../../app/repositories/conversation.py#L125). Preserve literal wildcard escaping. Verify on the Compose PostgreSQL 17 image as well as native deployments. |
| P2 | [HTTP handlers](../../app/utils/exception_handler.py#L32) dropped `Allow` on a real 405 and `Retry-After` on a synthetic 429. A synthetic structured 409 became a 500 because [message](../../app/schemas/responses/api_response.py#L20) requires a string. | Keep the domain handler. Consolidate the other two under [Starlette HTTPException](https://fastapi.tiangolo.com/tutorial/handling-errors/#fastapis-httpexception-vs-starlettes-httpexception), forward headers and put structured details in the error field. Test the envelope with FastAPI TestClient. |

## 4. Remove redundant code after the correctness fixes

- [Server](../../app/services/event_streaming/ai_sdk_v6.py#L105) and [sidecar](../../client_backend/api/messages.py#L86) duplicate the queue drain loop. Pilot [FastAPI native SSE](https://fastapi.tiangolo.com/tutorial/server-sent-events/) on the server with a yielding endpoint and `ServerSentEvent(raw_data="[DONE]")`. Preserve the Vercel header, byte ceiling, cancellation, Stop and one terminal event. FastAPI's 15-second ping differs from the sidecar's two seconds. If those contracts require custom handling, share one bounded helper.
- Remove the unused [specialist compaction callback](../../app/ai/workflow/middleware.py#L331) and its test-only branch. The [production builder](../../app/ai/workflow/middleware.py#L1127) never supplies it. Preserve RAG overflow recovery, provider-specific preflight and the guard against retrying published text.
- Replace the global [startup client registry](../../app/main.py#L66) and cleanup after a bare [lifespan yield](../../app/main.py#L326) with [AsyncExitStack](https://docs.python.org/3/library/contextlib.html#contextlib.AsyncExitStack). Register cleanup as resources open. Verify partial startup failure and exceptional shutdown, keeping generation cleanup ahead of database disposal.
- Treat the December 7 instruction to route every turn through the model as historical. The [current default](../../app/core/config.py#L459) and [entry node](../../app/ai/workflow/graph_builder.py#L134) agree with the README. Test both values of `route_all_turns`. Keep the application's approval identity checks and provider fallback policy.

## Verification

Used Windows Python 3.13.7 with temporary dependency overrides for LangChain 1.5.2, LangGraph 1.2.25 and related pinned packages. The checkout's virtual environment had LangChain 1.4.0 and LangGraph 1.2.11. The focused and integration runs also used the pinned Google and OpenAI adapters. Other dependencies came from the existing environment.

| Check | Result |
|---|---|
| `python -m pytest -q -m "not live_provider"` | 7,896 passed, 470 skipped, 13 deselected and six Redis delivery failures with the configured Redis unavailable. All six passed in the isolated integration runs. |
| Focused specialist, planning, receipt and resilience tests | 246 passed. The four additional probes in section 1 exposed missing guarantees and are separate from these counts. |
| `python -m pytest -q tests/integration` with isolated Redis 8 and migrated PostgreSQL 18 | 257 passed and two search failures with libc `C`. All 259 passed with `PG_UNICODE_FAST`. Only the database locale provider changed between those runs. |
| Wheel, collection and HTTP probes | Reproduced the missing package, frozen plugin mismatch and error-envelope issues independently. |

No live model calls, production database writes or deployed reconnect tests were performed. Stream stalls, worker accounting and lifecycle cleanup were assessed by tracing the implementation. The temporary probes were run outside the checkout.
