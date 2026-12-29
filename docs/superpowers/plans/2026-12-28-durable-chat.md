# Durable background chat implementation plan

> For agentic workers, use `superpowers:executing-plans` for one task at a time, or `superpowers:subagent-driven-development` for independently reviewed tasks. Checkboxes record future work.

**Goal** Ship durable, reconnectable chat with every authorized tool category in release 1, including approved writes and device skills.

**Architecture** [Design and lifecycle](../specs/2026-12-28-durable-chat-design.md) · [Review evidence](../../reviews/2026-12-28-architecture-review.md) · [Separate cleanup](2026-12-28-architecture-cleanup.md). PostgreSQL is the authority. Celery delivers work. LangGraph resumes the same thread. LangChain applies policy at each attempt. Reuse the same graph and answer validation for interactive and background requests.

**Tech stack** Python 3.11+, FastAPI 0.139.2, SQLAlchemy 2, Alembic, PostgreSQL 14+, Redis 7+, Celery 5, LangChain 1.5.2, LangGraph 1.2.25, langgraph-checkpoint-postgres 3.2.1, pytest-asyncio 1.4+.

## Global constraints

- Baseline `633266e0`. Keep `BACKGROUND_CHAT_ENABLED=false` until every release gate passes. The switch controls admission only. Preserve interactive request and stream formats, Stop/Continue semantics, stable checkpoint identity, receipt keys and tool authorization.
- Work in an isolated environment. Set `TEST_DATABASE_URL` to a disposable database distinct from the app database, and `TEST_REDIS_URL` to a disposable Redis instance. Point migrations and the test worker at those same isolated services in separate processes. Never set the app's `DATABASE_URL` to the test URL in the pytest process. Keep tracing disabled and use deterministic model and tool doubles.
- For each task, add its regression cases, run the listed check before implementation and record the expected failure. Make the change, run the same check again and require all relevant cases to execute. Review `git diff --check`, then commit just that task's files using its title. Keep changes to applied migrations out of the diff.
- Order work as 1 → 2 → 3 → 4 → 5 → 6. Tasks 7 and 8 build on 6. Task 9 requires 4 and 6. Task 10 joins 7–9. Task 11 verifies the complete system. These are increments of one release. Do not enable a reduced tool set as the final release.
- Paths are relative to the repository root. Test snippets use existing fixtures where named. New tests and interface sketches describe contracts to implement.

## 1. Make the release environment reproducible

**Modify** `pyproject.toml`, `requirements.txt`, `environment.yml` and `scripts/verify_frozen_requirements.py`. **Add** `tests/test_distribution_contract.py`.

- [ ] Parse the Hatch package list with `tomllib`. Assert `{"app", "client_backend", "shared"} <= set(packages)`. Assert both frozen files agree on `pytest-asyncio==1.4.0`. Reproduce missing `shared` and the unknown loop factory hook.
- [ ] Include `shared` and align the frozen pins. Run actual collection in a frozen Windows environment. Build the wheel and install it into a clean non-editable environment with runtime dependencies. From outside the checkout run the import check below. Ensure neither an editable installation nor `PYTHONPATH` supplies the modules.
- [ ] Verify the installed framework versions against the design. The original checkout had older LangChain and LangGraph versions.

```powershell
python -m pytest -q tests/test_distribution_contract.py
python -m pytest --collect-only -q tests/test_tool_execution_receipt_service.py
uv build --wheel
# In the separate environment with the new wheel installed
python -I -c "import shared.skills.commands, client_backend.api.skill_errors, app.ai.client_runtime_tools"
```

## 2. Establish the migration and storage invariants

**Modify** `app/models/generation.py`, `app/models/tool_execution_receipt.py`, `app/schemas/generation.py`, `app/schemas/message.py` and `app/database/base.py`. **Create** one revision in `app/alembic/versions/` via `python -m alembic revision -m "durable background generations"`, and `tests/integration/test_background_schema_postgres.py`.

- [ ] Seed an old foreground row, command and receipt before upgrading. Assert after upgrade that their IDs, statuses and keys are unchanged. Attempt two active generations for one conversation and expect the existing unique index to reject the second.
- [ ] Implement the design's storage table. Use UUIDs for reply ID, expected head message ID and lease token, timezone-aware timestamps, JSONB for bounded options and counters, text for encrypted pending decisions, and nullable 64-character hex digests. Keep the expected head as a comparison value, never a deletion-blocking FK. Add `operation` values `start`, `resume` and `continue`. Use `next_dispatch_at=NULL` for parked work. Add nullable `interrupt_id`, `pause_reason` and `pending_checkpoint_id` to identify a pending operation. Add `resume` to `generation_command_action`. Do not use the new enum value until the migration has committed.
- [ ] Derive new response fields via explicit projection, with defaults for old rows. No internal options or tokens in the API. Add the partial index below and a due-time index on work rows with non-null `next_dispatch_at`.
- [ ] Include receipt `operation_digest` and `claim_token` in this revision. Reuse the existing `artifact_ref`. Allow a pending operation to reference multiple nested interrupts via an ordered JSON list of IDs alongside the primary interrupt ID. Never store a raw credential or a serialized runtime object.
- [ ] Upgrade a fresh database and one from the previous head. Verify a single head, schema parity and the old active-turn constraint. Use forward repair for the PostgreSQL enum. Never drop work during rollback.

```python
Index("uq_generation_submission", "user_id", "conversation_id", "submission_key",
      unique=True, postgresql_where=text("submission_key IS NOT NULL"))
```

```powershell
python -m alembic heads
python -m alembic upgrade head
python -m alembic check
python -m pytest -q tests/integration/test_background_schema_postgres.py tests/integration/test_generation_repository_postgres.py
```

## 3. Make the right to execute a write atomic

**Modify** `app/repositories/tool_execution_receipt.py`, `app/services/tool_execution_receipt_service.py`, `app/ai/tool_error_policy.py`, `app/ai/tool_execution.py` and `app/ai/workflow/middleware.py`. **Tests** below.

- [ ] Add the following case to the existing PostgreSQL module. Define `MutationRejected` in the service as the explicit definite-rejection exception, replacing the middleware-private equivalent. Also test missing conversation, mismatched owner, changed tool/args, two simultaneous reclaims, database outage and zero-row completion. Replace the two foreign-owner expectations that currently accept a phantom reservation.

```python
async def test_successful_reclaim_is_replayed(seeded):
    repo, user, conversation, _, _, sessions = seeded
    service = ToolExecutionReceiptService(repository=repo)
    scope = _scope(user, conversation)
    effects = []

    async def reject():
        raise MutationRejected("rejected before send")

    async def send():
        effects.append("sent")
        return NormalizedToolResult(content="sent")

    with pytest.raises(MutationRejected):
        await service.execute_mutation(scope, reject)
    for _ in range(2):
        assert (await service.execute_mutation(scope, send)).content == "sent"
    assert effects == ["sent"]
    assert _row(sessions, execution_key(scope)).status == ReceiptStatus.COMPLETED
```

- [ ] Keep `areserve(*, scope, key) -> ReceiptRecord`. Lock the owned conversation for admission and, for background jobs, lock generation then work before the receipt decision. Use one consistent lock order wherever these rows intersect. In the same transaction inspect this turn's unresolved receipts, matching by user, conversation, thread and turn. A re-read of a completed identical key never sends. Use the [PostgreSQL insert API](https://docs.sqlalchemy.org/en/20/dialects/postgresql.html#insert-on-conflict-upsert) for new or positively rejected keys. Conceptual predicate for mapped table `R = ToolExecutionReceipt` and insert `stmt` follows.

```python
claim = stmt.on_conflict_do_update(
    index_elements=[R.execution_key],
    where=and_(R.user_id == scope.user_id, R.conversation_id == scope.conversation_id,
               R.qualified_tool_id == scope.tool_id, R.status == ReceiptStatus.FAILED,
               R.error_code == "rejected_before_effect",
               R.operation_digest == scope.operation_digest),
    set_={"status": ReceiptStatus.RESERVED, "error_code": None, "updated_at": func.now()},
).returning(R.id)
```

- [ ] Compute `operation_digest` from canonical approved arguments and resolved tool, device and instance identity. Include the matching field on `MutationExecutionScope`. Keep the original execution key. Verify the same identity on replay. Missing legacy fingerprints never authorize automatic re-execution. Return fresh only after a returned row and successful commit. On no row, read owned state, deny invisible/mismatched rows and propagate unrelated failures. Keep the session closed during external I/O.
- [ ] Return a typed busy result for a still-active reservation. Never turn a concurrent winner's row into unknown. Track the reserving background lease UUID on the receipt with a nullable `claim_token` in task 2. On expired ownership, stop on an unmatched reservation. Serialize writes in proposal order within one batch. Allow other workers to wait outside the transaction up to the existing tool deadline. Refuse a second dispatch on expiry.
- [ ] Carry a server-originated `rejected_before_effect` marker only for confirmed refusal. Generic exceptions, transport loss after send and ambiguous error artifacts block replay. Preserve interrupts and cancellation. On a failed terminal update re-read the matching receipt, otherwise surface uncertainty. Keep the tested provider-key service interface, but force the production capability off until a real adapter passes a key-through-dispatch test. Disable inner automatic mutation retries except proven pre-send failures.

```powershell
python -m pytest -q tests/test_tool_execution_receipt_service.py tests/integration/test_tool_execution_receipt_repository_postgres.py tests/test_tool_error_policy.py tests/test_tool_execution_recovery.py tests/test_specialist_middleware.py
```

## 4. Admit each submission once and expose reconnectable status

**Create** `app/repositories/background_generation.py` and `app/services/background_generation.py`. **Modify** `app/api/messages.py`, `app/interfaces/message_service_interface.py`, `app/services/message_service.py`, `app/repositories/message.py`, `app/repositories/generation.py`, `app/core/container.py`, `app/core/config.py`, `.env.example` and the task 2 schemas. **Add** `tests/integration/test_background_submission_postgres.py` and `tests/test_background_api.py`.

- [ ] Build an authenticated request fixture using two users, an owned conversation, a fixed key and deterministic text. Send two concurrent copies. Assert one generation ID, one user row and one work row. Change the text, attachment ID or response mode under that key and require `409`. Repeat after completion and after a simulated missing HTTP response. Verify another user sees `404` and no new messages.
- [ ] Add `BackgroundSubmit` using the existing message validation, fixed user role and key length. Implement `BackgroundGenerationService.submit(*, user_id: UUID, request: BackgroundSubmit) -> GenerationSnapshot` and repository methods for owned lookup and recent jobs. Fingerprint normalized semantic inputs excluding the key and transport metadata. Persist durable upload references before acceptance and clean unreferenced staged objects on failure.
- [ ] Inside the short coordinator hold, re-read owned key before active contention, enforce access, lock conversation and insert with one shared session. Extract session-taking helpers from existing committing repository methods. Use the created user message ID as logical turn and `build_checkpoint_thread_id` for checkpoints. Reserve a separate reply UUID. Set `producer_token=NULL`, `status=starting` and due time to database now. Treat the work row as a durable dispatch intent. Publish only after commit. Broker outages leave work due.
- [ ] Guard foreground creation, stream creation, Continue and approval resume before their first write. Register the new static routes before `/{message_id}`. Extend owned GET and recent list, default 20 jobs, maximum 100, ordered by creation time and ID. Keep active job exclusion on deletion and fork. Verify no foreground message leaks during queue wait.
- [ ] Test kill-switch behavior. With admission disabled, reject only new keys with `503 background_unavailable`. Still resolve owned duplicate keys and serve status, Stop and decisions for previously accepted jobs. Validate the following request through both HTTP origins.

```json
{"conversationId":"00000000-0000-4000-8000-000000000001","content":"Review the uploaded report","idempotencyKey":"send-intent-0001","responseMode":"auto"}
```

```powershell
python -m pytest -q tests/test_background_api.py tests/integration/test_background_submission_postgres.py tests/test_generation_control_api.py tests/test_message_generation_lifecycle.py
```

## 5. Deliver jobs and fence the producer

**Create** `app/workers/chat.py`, `app/services/background_runner.py`, `tests/integration/test_background_lease_postgres.py` and `tests/test_chat_worker.py`. **Modify** the background repository, `app/workers/celery_app.py`, `app/workers/start_worker.py`, `compose.yaml`, `app/services/generation_reaper.py` and `app/repositories/generation.py`.

- [ ] Race two claims, expire the first lease in SQL, then claim on another worker. Assert old renewals, new tool reservations and settlement fail. Heartbeats leave the public version unchanged. Simulate loss before publish, Beat overlap, duplicate delivery and exhausted recovery.
- [ ] Define immutable `BackgroundLease(generation_id: UUID, token: UUID, epoch: int)`. Implement `claim(generation_id: UUID) -> BackgroundLease | None`, `renew(lease: BackgroundLease) -> bool` and `dispatch_due(limit: int = 100) -> int`. Lock generation then work. Use database time, a fresh token on takeover, 10-second renewals, 45-second leases, a 15-second scan and the design's recovery/deadline limits. Count takeovers only. Set next dispatch to lease expiry on renew. Increment public version only for lifecycle changes. A stale token never clears a replacement lease.
- [ ] Register tasks `app.workers.chat.run_generation` on `chat` and `app.workers.chat.reconcile_generations` on `summary`. Beat wakes the latter. Claim due batches with `skip_locked`, commit short deferrals and enqueue IDs. A task must claim independently of a scan's deferral timestamp. No Celery automatic replay of a failed graph. Redis redelivery re-enters only through claim.
- [ ] Require a non-null scheduling intent and active status before claiming. On the first claim move `starting` or `continuing` to `running`. On takeover keep the epoch. Handle `stop_requested` without starting the graph. Use short lock transactions in the design's order. A scan locking only work rows cannot subsequently lock generations in that transaction.
- [ ] Use a dedicated prefork worker on Linux and solo on Windows with selector-loop support. Initialize async dependencies after fork. Use one event loop per worker child, `asyncio.Runner` and `AsyncExitStack` for pool ownership. Run graph and heartbeat in a task group, cancel on ownership loss and stop renewal when graph finishes. Override inherited summary time limits and configure the chat hard limit beyond the execution deadline. Wire native startup, Compose, health checks, shared upload storage and Redis runtime dispatch. Exclude background rows from both PID reaper operations.
- [ ] Test graceful shutdown, forced worker death, missed publish, broker reconnection and absence of the device bridge. No active background job can depend on a particular API process.

```powershell
python -m pytest -q tests/integration/test_background_lease_postgres.py tests/test_chat_worker.py tests/test_celery_task_routing.py tests/test_start_worker.py tests/test_generation_reaper_startup.py
docker compose config --quiet
```

## 6. Resume checkpoints and publish one result

**Modify** `app/ai/checkpoint.py`, `app/ai/graph.py`, `app/services/ai_service.py`, `app/services/message_service.py`, the runner and background repository, `app/services/checkpoint_retention_service.py`. **Add** `tests/integration/test_background_checkpoint_postgres.py`.

- [ ] First prove that the pinned saver can write through a caller-owned psycopg transaction. Inject an exception after delegated `aput` and `aput_writes`. Assert rollback leaves neither checkpoint nor pending writes. Verify a nested Planning worker uses the same guard. Block activation if this test fails.
- [ ] Bind the guard to the background graph instance at runtime. For each save, open one pool connection and transaction, lock generation then work, verify token, status, database expiry, thread and epoch, then delegate to `AsyncPostgresSaver(conn, serde=existing_serde)`. Never implement the saver SQL locally. Keep cleanup and retention away from active and paused threads. No credential, lease or live client enters graph state.
- [ ] Extract the initial request builder and final projection from the existing execution paths. Reuse `_prepare_turn_runtime_context` and `_resume_runtime_context`. Classify interrupts before ordinary pending nodes. Use this invocation contract after checking the recovery table in the design.

```python
# graph_input is initial state once, None on crash recovery, or an addressed Command.
result = await graph.ainvoke(graph_input, config=config, context=runtime, durability="sync")
snapshot = await graph.aget_state(config)
```

- [ ] Split answer preparation from persistence. Skip duplicate user creation, lifecycle allocation, socket cancellation and title tasks. Stage media by deterministic references. In one transaction verify the current lease, version and allowed status, persist or update only the reserved reply and its plan/resource links, set `assistant_message_id`, advance lifecycle, clear work and commit. A failed fence rolls back all writes. Run cache invalidation, optional summaries and notifications after commit. A terminal checkpoint requires settlement only.
- [ ] Inject process loss before first checkpoint, mid-wave, after the final checkpoint and just after commit. Assert one input, one reply, no completed sibling replay and no stale checkpoint. Test a Stop winning immediately before final commit.
- [ ] Also test a resumed operation with a missing checkpoint. Refuse initial-state reconstruction. Never let a generic exception handler retry an operation from the beginning. After each successful pause, update the expected conversation head and clear the lease atomically.

```powershell
python -m pytest -q tests/integration/test_background_checkpoint_postgres.py tests/test_checkpoint_serializer.py tests/test_workflow_checkpoint_v2.py tests/test_checkpoint_retention_v2_threads.py tests/integration/test_planning_worker_resume_postgres.py
```

## 7. Apply the same safety decision to every tool path

**Modify** `app/ai/workflow/middleware.py`, `specialists.py`, `planning_execution.py`, `rag_execution.py` and `continuation.py` in that directory, `app/ai/graph.py`, `app/ai/tool_execution.py`, `app/ai/agents/image_generator_agent.py` and `app/services/client_runtime_store.py`. **Add** `tests/integration/test_background_effects_postgres.py`.

- [ ] Put this regression in `tests/test_planning_mutation_safety.py`. It must fail on the baseline with both IDs recorded. Also run a public specialist with a fresh middleware and a repository reporting an outstanding receipt. Require the public response to carry the flag.

```python
async def test_unknown_write_stops_the_next_round(monkeypatch):
    calls = _mutating_tool_that_drops_its_response(monkeypatch)
    model = scripted_model([
        AIMessage(content="", tool_calls=[{"name": "send_report", "args": {}, "id": i}])
        for i in ("m1", "m2")
    ] + [AIMessage(content="Check the report status.")])
    factory = _specialist_factory(
        model, tools=[send_report],
        receipt_service=ToolExecutionReceiptService(repository=ReceiptLedger()),
    )
    task = _worker_task()
    result = await factory.invoke_worker(_worker_request(task), task=task)
    assert calls == ["m1"]
    assert result.mutation_outcome_unknown
```

- [ ] Add `turn_has_unresolved_mutation(*, user_id: UUID, conversation_id: UUID, thread_id: str, turn_id: str) -> bool`. Use it on recovery and before settlement, including timeout and partial results. Block new writes during an unreadable ledger. Distinguish active in-flight work from a lost producer using task 3's claim token. Consult the atomic admission check again before dispatch. Keep a fast local flag, suppress tools on the next model request and reject forced calls before approval. Every refused call gets one paired `ToolMessage`. Keep `GraphBubbleUp` intact.
- [ ] Trace bound server functions, deferred MCP, device tools, skills, memory writes, canvas and custom agents to their last dispatch point. Verify each effect has exactly one receipt owner. Use native tool-call IDs where persisted. For direct image generation or any effect without one, split preparation and execution into graph nodes. Persist a server-issued operation ID and arguments in a synchronous checkpoint before calling the provider. Include handoffs and worker subgraphs. Store owner-scoped artifact references and replay them without charging or sending again.
- [ ] Guard writes in the inner tool runner against shadow retries. Carry job identity through runtime context into delegated workers and Redis device dispatch. Reject stale sessions before send. A closed device before send creates a device interrupt, while loss after send blocks continuation. Keep pure todo transformations in graph state and persist plan changes in task 6's transaction.
- [ ] Run one success, refusal, ambiguous response and forced redelivery per tool category with local fake adapters. Verify provider call counts and history after approval resume, lease takeover and a new call ID. A tool whose effect cannot be correlated blocks release until its adapter is covered.

```powershell
python -m pytest -q tests/test_planning_mutation_safety.py tests/test_specialist_subgraph_execution.py tests/test_worker_approval_gated_tools.py tests/test_workflow_continuation.py tests/test_image_generation_providers.py tests/client_backend/test_skill_execution_engine.py tests/integration/test_background_effects_postgres.py
```

## 8. Park and resume approvals, device waits, Continue and Stop

**Modify** `app/api/messages.py`, `app/api/ai_sdk.py`, `app/schemas/message.py`, `app/services/generation_control_service.py`, `app/services/message_service.py`, `app/repositories/generation.py`, `app/repositories/hitl_interrupt.py` and the background service, repository and runner. **Add** `tests/integration/test_background_commands_postgres.py`.

- [ ] Race two approval decisions, Stop against approval, Stop against finalization and Continue against a new foreground turn. Kill the worker between command commit and checkpoint consumption. Require one accepted decision, no second epoch and no decision leaking into a new interrupt.
- [ ] Store pending interrupt metadata, reserved reply reference when materialized, `continuable` status, block reason and cleared lease atomically. Never point `assistant_message_id` at a nonexistent row. Maintain existing approval expiry and redaction. A budget pause gets a single-use continuation ID. Device waits require explicit reconnect and revalidation. An uncertain write gets no resume/continue capability.
- [ ] Park only real waits. For unresolved effects save a review message and terminalize as `completed_partial` or `stopped`, with continuation disabled. Persist the block reason even when the model fails to synthesize. On a device wait use the resume route with the saved device interrupt ID and no inferred approval.
- [ ] Accept JSON controls from the design. Validate ownership, pending action, expected public version, command fingerprint, conversation head, policy and effective device/tool identity. Reuse the existing interrupt validators and resume addressing. Extract session-based command claim, transition and result persistence so they commit with the pending operation. Protect accepted decisions with the project's configured Fernet storage pattern. Bind the stored payload to generation, thread, checkpoint and interrupt IDs, then clear it on consumption or expiry.
- [ ] A repeat after commit returns the recorded command result. If the checkpoint advanced past the pending interrupt, recover current state without resending the decision. On catalog or instance change, invalidate approval and request a new one. Never silently retarget another device. Reject legacy streaming control routes for these jobs before a command claim.

| Current state | Accepted action | Atomic outcome |
|---|---|---|
| Starting without lease | Stop | Stopped, remove scheduling intent |
| Running or continuing | Stop | Stop requested, deny further effects, signal cancellation after commit |
| Stop requested with expired lease | Recovery | Settle stopped, preserve uncertainty, no graph resume |
| Approval or device pause | Valid addressed decision | Running, queue resume for same epoch, consume pending claim once |
| Budget pause | Continue | Continuing, rotate continuation ID, advance epoch once, queue work |
| Paused | Stop | Invalidate pending approvals and any decision, keep existing partial |
| Terminal or blocked | Duplicate command | Replay recorded result only. Refuse incompatible new commands |

- [ ] Test a worker that never receives Redis Stop. Renewals must observe durable Stop state and cancel work. Settle Stop with its own guarded transaction even though normal answer publication is forbidden. Confirm snapshots, history and Redis delivery agree.

```powershell
python -m pytest -q tests/integration/test_background_commands_postgres.py tests/integration/test_generation_control_races_postgres.py tests/integration/test_generation_stop_bus_redis.py tests/test_interrupt_resume_addressing.py tests/test_generation_stop_delivery.py tests/test_generation_transport_parity.py
```

## 9. Bound parent and delegated execution together

**Modify** `app/ai/workflow/execution_budget.py`, `execution_budget_middleware.py`, `contracts.py`, `state.py`, `planning_execution.py`, `specialists.py`, `rag_execution.py` and `middleware.py` there, plus `app/ai/graph.py`, `app/ai/checkpoint.py`, `app/ai/provider_resilience.py` and the background repository. **Add** `tests/integration/test_background_budget_postgres.py`.

- [ ] Add `split_allowance(remaining: int, workers: int) -> tuple[int, ...]`. Pin ordering, no overbooking and a zero tool allowance. Validate `workers > 0`. After charging the parent's dispatch decision, subtract one final model slot before dividing. Test five remaining model calls, two workers and one tool call.

```python
def test_worker_split_reserves_the_parent_answer():
    assert split_allowance(5 - 1, 2) == (2, 2)
    assert split_allowance(1, 2) == (1, 0)

def split_allowance(remaining: int, workers: int) -> tuple[int, ...]:
    if remaining < 0 or workers < 1:
        raise ValueError("invalid allowance")
    each, extra = divmod(remaining, workers)
    return tuple(each + int(i < extra) for i in range(workers))
```

- [ ] Add optional integer limits to `WorkerTask` and deltas to `WorkerResult`. Keep old checkpoints readable. Add explicit `scope_mode` values `inherit`, `allowlist` and `none`. Missing mode with existing IDs means allowlist. Missing mode without IDs means inherited scope. Derive restrictions from authenticated agent, device, project, user controls and remaining quota. Pass them through `_bounded_parent_scope` and RAG requests. Enforce at offer, refresh and execution. Zero means no tools even though the current settings model requires positive limits.
- [ ] Create worker reservations during validation before `Send`. Pass the already-charged budget into `_decide` so the dispatch does not calculate from stale state. Reject an unfundable wave with a paired response. Use existing result uniqueness by dispatch/task. At collection charge actual usage once and release unused capacity. Never refund uncertain usage. Include timeout and partial workers. Keep the existing hard framework limits.
- [ ] For background jobs atomically debit counters under the lease before each dispatched model attempt, fallback, retry or tool invocation, including router, grading, planning, RAG and image calls. Preserve one parent synthesis slot. Record per-epoch calls and cumulative turn calls separately. Set the initial turn ceiling to the configured per-epoch soft limits for background work, with no automatic refill on Continue. Retain existing interactive epoch behavior. A depleted turn ends with a validated partial and no unusable Continue offer. Treat checkpoint counts as projections of durable charges, never add the same worker usage twice.
- [ ] Exercise two waves, approval resume, recovery after debit, duplicate collection, fallback, zero tools and old serialized worker tasks. Verify private worker evidence and message pairing survive.
- [ ] Check the remaining turn quota before automatic rollover or a manual Continue. A worker or epoch limit may leave room in the parent. A depleted turn never opens another epoch. Record the exhausted counter and publish the validated partial without requesting another provider call if no slot remains.

```powershell
python -m pytest -q tests/test_execution_budget.py tests/test_execution_budget_middleware.py tests/test_planning_worker_fanout.py tests/test_planning_loop_budget.py tests/test_rag_execution_graph.py tests/test_checkpoint_serializer.py tests/integration/test_background_budget_postgres.py
```

## 10. Deliver the client experience

**Modify** `client_backend/api/messages.py`, `client_backend/services/server_api.py`, `demo.py`, `app/ui/hitl_recovery.py` and `docs/frontend/AI_SDK_FE_CONTRACT.md`. **Add** `docs/api/background-generations.md` and `tests/client_backend/test_background_routes.py`.

- [ ] Test an accepted POST whose response disappears, a new browser session with empty Streamlit state, two active tabs and a conversation switch. Assert both tabs find the same ID, polling issues no new submission and terminal history renders once.
- [ ] Forward JSON status and error codes transparently. Keep the submission key stable through a transport retry. Use a fresh key only for a new explicit send. Offer background mode only when supported. On a lost response list owned jobs first. Never automatically retry an unkeyed legacy chat POST.
- [ ] Reuse `generation_controls`, `refresh_generation_snapshot` and approval rendering. Use a Streamlit fragment polling only active jobs, starting at two seconds with a ten-second cap. Restore pending jobs on conversation open. Show queued, working, device required, approval, review and terminal states. Explain that closing the browser leaves work running and local tools require the sidecar. Stop polling settled jobs. Reload saved messages by ID.
- [ ] Document JSON examples for submit, polling, reconnect, approval, rejection, device recovery, Stop and Continue. Pin existing direct and proxied interactive stream contracts.

```powershell
python -m pytest -q tests/client_backend/test_background_routes.py tests/client_backend/test_server_api.py tests/test_demo_generation_controls.py tests/test_demo_stop_generation.py tests/test_ai_sdk_v6_stream_contract.py
```

## 11. Prove recovery before switching on admission

**Create** `tests/integration/test_background_recovery.py` and `docs/operations/background-generations.md`. **Modify** `README.md`, `app/main.py` and `app/observability/streaming.py`.

- [ ] Build a deterministic process-level harness using disposable PostgreSQL, Redis, Beat, two chat workers, one API and a fake provider/device that independently records accepted effects. Use barriers at the named failure windows. Terminate only test-owned processes. Reopen through a fresh API process with no shared Python state.
- [ ] Run the matrix below. Record generation/message IDs, claimed epoch, status, count of accepted external effects and final history. Add bounded metrics for queue age, expired leases, refused stale writes, recovery attempts, blocked effects and command conflicts. Keep per-user and per-job identifiers out of metric labels.
- [ ] Document settings, isolated migration commands, supported worker pools, device requirements, recovery inspection and rollback. Disable acceptance during any missing prerequisite. Verify accepted jobs survive disabling the flag. Do not downgrade schema while pending work exists.

## Release gates

| Fault or action | Required evidence |
|---|---|
| Same POST twice, lost acknowledgement, broker unavailable at commit | One user row and one generation. Beat eventually delivers it. |
| Close browser, restart API, open another session | Running work stays active. Same saved reply is discoverable without resubmission. |
| Kill worker during inference, then restart it after takeover | Successor resumes. Old token cannot save checkpoint, reserve effect or publish. |
| Kill after provider accepts write, before recording success | One accepted effect, visible reconciliation requirement and zero automatic repeats. |
| Kill after receipt commit, before tool checkpoint | Same result and artifact reference replayed, one accepted effect. |
| Two approved writes plus parallel reads | Writes respect admission order, reads remain parallel, no sibling replay. |
| Device disappears before or after send | Before send waits for device. After send blocks ambiguous replay. A changed device requires fresh approval. |
| Stop queued, running, paused, or racing completion | One committed outcome, no orphaned active row, no false success. |
| Memory, canvas, images, documents, web, custom agents, server and client MCP, skills, nested planning | At least one end-to-end run in each category. Every mutating adapter passes all effect fault cases. |
| Budget exhaustion, stale approval, owner mismatch, request conflict | Bounded work and correct public errors with no unauthorized execution. |

```powershell
python -m pytest -q -rs tests/integration
python -m pytest -q -m "not live_provider"
python -m ruff check app client_backend shared tests demo.py
git diff --check
```

Require executed PostgreSQL and Redis cases, no unexplained skips or regressions and successful interactive parser checks from [the cleanup plan](2026-12-28-architecture-cleanup.md#wire-and-release-checks). Roll out to the test cohort first. Disable new submissions on duplicated effects, writes by stale owners, jobs stuck beyond two scan intervals after expiry, or missing final history. Keep the recovery consumer and JSON controls serving admitted jobs.
