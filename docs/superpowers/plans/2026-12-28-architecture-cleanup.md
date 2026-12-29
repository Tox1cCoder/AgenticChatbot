# Architecture cleanup implementation plan

> For agentic workers, use `superpowers:executing-plans` one task at a time or `superpowers:subagent-driven-development` with review between tasks. Checkboxes track future changes.

**Goal** Fix the remaining [review findings](../../reviews/2026-12-28-architecture-review.md) without adding another transport, retry loop or lifecycle manager.

**Architecture** Preserve the [durable chat design](../specs/2026-12-28-durable-chat-design.md). Background work uses JSON commands and persisted snapshots. Interactive chat keeps the existing public stream contracts. [Release 1](2026-12-28-durable-chat.md) owns the packaging fixes, recovery and tool safety.

**Tech stack** Python 3.11+, FastAPI 0.139.2, Starlette 1.3.1, HTTPX 0.28.1, Pydantic 2, SQLAlchemy 2, PostgreSQL 14+, LangChain 1.5.2 and LangGraph 1.2.25.

## Global constraints

Use one reviewable change per task. Tasks 1–4 are independent. Task 5 follows 1 and 4. Run each listed check against its new cases before implementing, then rerun after the change. A skipped database or wire test gives no evidence. Review `git diff --check` and commit only that task's files. The wire checks alone are also prerequisites for release 1. These refactors can ship separately.

## 1. Detect silent AI SDK connections

**Modify** `client_backend/services/server_api.py`, `client_backend/api/messages.py`, `client_backend/core/config.py`, `.env.client.example` and `tests/client_backend/test_sse_keepalive.py`.

- [ ] Replace `test_stream_sse_uses_extended_read_timeout`. It currently checks the client default without inspecting the actual stream request. Use `httpx.MockTransport` to capture `request.extensions["timeout"]["read"]`. Assert 60 seconds for chat, resume and Continue with `require_done=True`, and preserve internal stream behavior. Simulate a read timeout before headers and after a partial answer. Use a real loopback fixture for an open socket with no bytes, since MockTransport does not enforce timeouts.
- [ ] Use a validated positive sidecar setting for AI SDK inactivity, default 60 seconds for the 15-second server heartbeat. In `stream_sse` set the read argument as shown. Retain the connection, pool and write bounds. Map timeout to `ServerStreamIncompleteError(path)` for AI SDK only. Keep media and internal streams unchanged. Never reissue a POST.

```python
read = client_settings.ai_sdk_idle_seconds if require_done else None
# For the AI SDK ReadTimeout branch
raise ServerStreamIncompleteError(path) from exc
```

- [ ] Test repeated server comments during a long call, a stalled socket despite downstream comments, clean cancellation, missing terminator after finish, and timeout before finish. Require at most one error and exactly one proxy terminator for a connected client. Update stale comments describing a silent server. See [HTTPX timeout semantics](https://www.python-httpx.org/advanced/timeouts/).
- [ ] Run `python -m pytest -q tests/client_backend/test_sse_keepalive.py tests/client_backend/test_server_api.py tests/test_internal_sse_stream_contract.py`.

## 2. Preserve HTTP semantics with one exception handler

**Modify** `app/utils/exception_handler.py`, `app/schemas/responses/api_response.py` and `tests/test_exception_handler.py`.

- [ ] Add this regression plus a structured 409, missing route, validation failure and a domain exception with a code. Verify a 401 challenge also survives.

```python
def test_http_headers_survive():
    from fastapi import HTTPException
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/limit")
    def limit():
        raise HTTPException(429, "Slow down", headers={"Retry-After": "60"})

    client = TestClient(app)
    assert client.get("/limit").headers["Retry-After"] == "60"
    assert "GET" in client.post("/limit").headers["Allow"]
```

- [ ] Keep the domain and validation handlers. Register one [Starlette HTTPException handler](https://fastapi.tiangolo.com/tutorial/handling-errors/#fastapis-httpexception-vs-starlettes-httpexception) for framework exceptions and forward `exc.headers`. Preserve the original status and existing 404 code behavior. For non-string detail use a stable human message and `error={"detail": jsonable_encoder(exc.detail)}`. Align the documented error type. Preserve empty bodies on bodyless responses.
- [ ] Run `python -m pytest -q tests/test_exception_handler.py tests/test_generation_control_api.py`. Require no 500 for structured detail, unchanged domain envelopes and a real 405 with `Allow`.

## 3. Make conversation search independent of database defaults

**Modify** `app/repositories/conversation.py`, `tests/integration/test_conversation_search_snippet_postgres.py` and `README.md`.

- [ ] Use isolated UTF-8 databases on PostgreSQL 14, 17 and 18, including libc `C`. Run the existing French and Cyrillic cases, then add title-only, matching count, ranking, full-width snippet, literal percent, underscore and backslash cases. Confirm count, both page readers and snippet lookup agree.
- [ ] Keep the PostgreSQL 14 floor. Check actual collation availability once per database. Prefer [`pg_c_utf8` on PostgreSQL 17+](https://www.postgresql.org/docs/17/collation.html). On older servers use a verified deterministic [ICU root collation](https://www.postgresql.org/docs/14/collation.html) such as `und-x-icu`. Where neither is available, verify the default locale against the mixed-case fixtures. If it fails, expose a specific search configuration error and document how to provision a Unicode locale. Leave unfiltered lists available.
- [ ] Strip input in Python and apply identical SQL expressions to title, content and parameter. Use a fixed server-side collation selection. Never take a collation name from the user. Use literal `strpos` comparisons for equality of position, prefix and containment so SQL expression parameters need no wildcard escaping.

```python
term = func.lower(literal(search.strip()).collate(collation))
body = func.lower(Message.content.collate(collation))
position = func.strpos(body, term)
matches = position > 0
```

- [ ] Preserve exact title equality, existing ranking and stable pagination. Center snippets on original text. Test case mappings that change length, including repeated dotted capital I before the match. For expanding locales use original-character offsets derived from the original string when the folded lengths differ. Never load the whole message into the client. Verify owner, project and deletion filters and compare query plans on representative data before proposing indexes.
- [ ] Run `python -m pytest -q -rs tests/integration/test_conversation_search_snippet_postgres.py tests/test_demo_conversation_manager.py` per database and report the actual locale, collation and version used.

## 4. Simplify shutdown, provider recovery and routing documentation

### 4a. Own startup resources in the lifespan

**Modify** `app/main.py` and `tests/test_main_lifespan_shutdown.py`.

- [ ] Use the existing `lifespan_with` fixture to fail startup after the first allocation and raise during the lifespan body. Update the old repeated-shutdown test to exercise the public context manager after removing the private registry.

```python
async def test_exception_in_lifespan_still_closes(lifespan_with):
    container = _Container()
    lifespan_with(container)
    with pytest.raises(RuntimeError, match="abort"):
        async with main.lifespan(main.app):
            raise RuntimeError("abort")
    assert (container.bus.closed, container.qdrant.closed, container.checkpoint.closed) == (1, 1, 1)
```

- [ ] Use [`contextlib.AsyncExitStack`](https://docs.python.org/3/library/contextlib.html#contextlib.AsyncExitStack) in the real lifespan. Register engine disposal first and each acquired client's cleanup before setup can fail. Use `callback` for synchronous close and `push_async_callback` for async cleanup. Preserve independent logging and the primary exception. Register owned foreground terminalization last so it runs first. Exclude background jobs. Cancel and await the cleanup task. No callback should instantiate a new dependency.
- [ ] Run `python -m pytest -q tests/test_main_lifespan_shutdown.py tests/test_generation_reaper_startup.py tests/test_generation_stop_delivery.py`.

### 4b. Remove unreachable recovery behavior

**Modify** `app/ai/workflow/middleware.py`, `tests/test_specialist_middleware.py`, `tests/test_model_unavailable.py` and `README.md`.

- [ ] Pin the production stack's overflow behavior. Assert an eligible fallback receives its own preflight and that a committed answer permits zero retries. Check `rg -n "compact_messages=|_compact_messages" app tests` before removal.
- [ ] Remove the unused constructor parameter, assignment, specialist-only compaction branch and tests that inject the absent production callback. Keep the actual RAG overflow handler, provider selection, attempt visibility, usage and approval hooks. Preserve direct chat by default and model routing with `route_all_turns=True`. Document which historical recommendation was superseded.
- [ ] Run `python -m pytest -q tests/test_specialist_middleware.py tests/test_model_unavailable.py tests/test_answer_stream_guard.py tests/test_rag_execution_graph.py tests/test_reply_only_mode.py tests/test_workflow_end_to_end.py`.

## 5. Remove duplicated SSE queue draining

**Modify** `app/api/ai_sdk.py`, `app/services/event_streaming/ai_sdk_v6.py`, `client_backend/api/messages.py`, `tests/test_ai_sdk_wire_fixtures.py` and `tests/test_ai_sdk_v6_stream_contract.py`.

- [ ] Capture the current direct and sidecar wire fixtures. Add slow consumers, disconnect with a full queue, producer context cleanup, Stop after first text, interrupt, terminal exception, maximum encoded frame and final history parity. Measure first answer separately from first activity.
- [ ] Pilot a yielding FastAPI endpoint using [native SSE](https://fastapi.tiangolo.com/tutorial/server-sent-events/). Let the existing adapter project typed application events. Yield structured data and one `ServerSentEvent(raw_data="[DONE]")`. Preserve the Vercel header, byte limit after serialization and cancellation. Never pass already-framed `data:` strings into a second encoder. Preserve the two-second proxy heartbeat.
- [ ] Adopt the native path only with parity on all three routes and both origins. If any required contract fails, discard the pilot and move the identical bounded drain routine to `shared/streaming.py` with `drain_one_at_a_time(queue, producer, interval, heartbeat)`. Keep each adapter's terminal policy. Ship only one implementation of the drain routine.
- [ ] Run the wire checks and `python -m pytest -q tests/test_generation_stop_delivery.py tests/test_ai_sdk_resume_continue_capabilities.py tests/client_backend/test_sse_keepalive.py`. Revert the transport change independently if the SDK rejects frames or saved history diverges.

## Wire and release checks

Run from the repository root. Use a fresh temporary fixture directory. Generated streams must come from this checkout. The Node test uses the pinned AI SDK parser.

```powershell
$env:AI_SDK_FIXTURE_DIR = Join-Path $env:TEMP ("chat-wire-" + [guid]::NewGuid())
python -m pytest -q tests/test_ai_sdk_wire_fixtures.py tests/test_ai_sdk_v6_stream_contract.py
npm --prefix tests/ai_sdk_wire ci
npm --prefix tests/ai_sdk_wire test
git diff --check
```

Require a nonempty manifest, all direct and proxy parser cases passing, one terminal event per connected stream, no dangling producer and no regression in first-answer latency under identical fixtures. Record the tested revisions and measurements. Roll back only the failing task and rerun its checks.
