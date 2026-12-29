# Durable chat and safe tool execution

**Proposed design · 28 December 2026 · baseline `633266e0`**

[Architecture review](../../reviews/2026-12-28-architecture-review.md) · [Release 1 implementation](../plans/2026-12-28-durable-chat.md) · [Independent cleanup](../plans/2026-12-28-architecture-cleanup.md)

## Release decision

**Release 1 includes durable background execution with all tool categories.** A user can start a task, close the browser, return from another session, answer an approval, stop work, and retrieve one saved answer. Server tools, document research, planning, images, custom agents, MCP, device tools and skills retain their normal permissions. Background execution grants no new access. The existing interactive chat and AI SDK streams remain the default.

A remote worker cannot run a local command on a disconnected device. Show which device is needed and let the user reconnect. A lost acknowledgement after dispatch requires reconciliation. Never represent that action as safely unsent.

| Approach | Trade-off |
|---|---|
| **Use PostgreSQL generations, Celery delivery and LangGraph checkpoints** | Recommended. Reuses the deployed stack. Requires explicit ownership checks at three write boundaries. |
| Launch a task inside FastAPI | Simple disconnect handling, but process loss drops pending work. Fails the release requirement. |
| Move to a separate workflow service | Adds a deployment and a second lifecycle to reconcile with existing Stop, approval and history records. Reconsider only if the current stack fails measured reliability goals. |

## What owns each decision

```mermaid
flowchart LR
  U[Demo or API client] -->|submit, inspect, approve, stop| A[FastAPI via optional sidecar]
  A -->|atomic acceptance| D[(PostgreSQL)]
  A -.->|after commit| Q[Celery chat queue]
  B[Celery Beat recovery scan] --> D
  B --> Q
  Q --> W[Chat worker]
  W -->|claim and renew| D
  W --> G[Existing LangGraph workflow]
  G -->|synchronous checkpoints| D
  G --> P[Tool policy and receipts]
  P --> D
  P --> T[Server and provider tools]
  P --> R[Redis device bridge]
  R --> S[Connected sidecar and skills]
```

PostgreSQL owns acceptance, lifecycle, ownership, receipts and saved answers. Redis carries Celery messages, Stop notifications and device requests. The task body contains a generation ID only. LangGraph owns progress and interrupts. A worker recreates clients, credentials and runtime dependencies from current authorized configuration. No token replay log, second agent loop or new scheduler.

## User and API contract

- Add an explicit **Run in background** control, initially opt-in. The sidecar forwards the same authenticated JSON contract. Keep existing streaming endpoints unchanged.
- `POST /messages/background` accepts a user message with conversation ID, text, supported attachments or references, response mode, device context and a required `idempotencyKey` of 8–160 characters. Generate the key once per send intent. Persist ownership, the normalized request fingerprint, user message, generation and work metadata together. Acknowledge only after commit. Return `202` with the current public snapshot, stable generation ID and polling URL. A repeat with the same owner, conversation, key and inputs returns the same identity, including after completion. Changed inputs return `409`. A different key while active gets the existing turn conflict with zero additional messages.
- `GET /messages/generations/{id}?conversation_id=…` remains authoritative. Add `GET /messages/background?conversation_id=…` for recent owned jobs, including paused and completed work, newest first with bounded pagination. Use the same public projection. Return `404` across owners. Poll active work every 2 seconds, backing off to 10 seconds. Reload saved history on completion. Reconnection recovers status and committed content. It does not replay partial token streams.
- Use existing `POST /messages/stop`. Add `POST /messages/background/{id}/resume` and `/continue` returning `202`. Reuse decision, interrupt, continuation, version and idempotency validation. Legacy stream resume routes must refuse a background generation before claiming it. Return a machine-readable conflict and the JSON control route. Persist an accepted command and its scheduling intent atomically. A duplicate returns its recorded result. A changed decision under the same key conflicts.
- Expose `executionMode`, `phase`, `updatedAt`, a redacted `pendingAction` with an interrupt reference when applicable, and existing lifecycle fields. No lease tokens, provider receipts, raw tool output, secrets or checkpoint payloads. Suggested phases are queued, working, waiting for approval, waiting for device, needs review and finished. Derive them from stored facts. Never infer success from HTTP 200, a missing socket or a Celery acknowledgement.

## Storage and concurrency

Use one additive Alembic revision and the existing [generation model](../../../app/models/generation.py). Add nullable background-only fields or their one-to-one extension as specified below. Retain the active-conversation partial unique index, logical turn ID, checkpoint thread format and command table.

| Record | Proposed additions and constraints |
|---|---|
| `generations` | Nullable `submission_key`, `submission_digest` and `reserved_reply_id`. A non-null key identifies background work. Partial unique index on user, conversation and key. Reserve the reply UUID separately because `assistant_message_id` references a row that only exists after persistence. |
| `generation_work` | One row per background generation, primary key and cascading FK `generation_id`. Store bounded JSON options and durable attachment references, expected conversation head, pending operation and protected decision reference, `lease_token` UUID, `lease_expires_at`, `next_dispatch_at`, `recovery_count`, `deadline_at` and usage counters. Index due work. Clear pending payloads after consumption. |
| `generation_commands` and `hitl_interrupts` | Reuse Stop and Continue. Add an approval command action and request fingerprint. Store accepted decisions only in protected server storage until the checkpoint consumes them. Record exact pending interrupt IDs. Only one resolution wins. |
| `tool_execution_receipts` | Keep statuses and execution keys. Add nullable `operation_digest` for normalized approved arguments and resolved identity, and `claim_token` for the reserving background lease. Reuse `artifact_ref` for bounded replay and `error_code` to distinguish proven rejection from legacy ambiguous failures. |

**Acceptance.** Use the existing conversation coordinator for short admission sections. Check for the same key before testing active contention. Lock the owned conversation, recheck, then insert all records in one SQLAlchemy transaction. Handle duplicate-key races by rolling back the whole transaction and rereading the owned key. Every foreground entry point must check for an active background job before writing the user message. Block deletion or fork of an active generation through existing lifecycle checks. Snapshot effective input references and validate ownership again on execution. A later turn may supersede a pause. Refuse stale resumes when the conversation head changed.

**Delivery.** Publish after commit. A periodic scan with `FOR UPDATE SKIP LOCKED` picks committed due jobs and expired leases, advances the next dispatch time in a short transaction and republishes IDs. Failure between any two steps is recoverable on a later scan. Queue duplication is normal. Use [Celery late acknowledgements](https://docs.celeryq.dev/en/stable/userguide/tasks.html) and existing worker-loss settings. PostgreSQL decides who may run.

**Ownership.** Lock in this order whenever multiple records are involved — owned conversation, generation, work, then receipt or command. Omit locks for records outside the operation. Claim only scheduled, active work with an absent or expired lease. Assign a fresh UUID and expiry using database time. Heartbeats never change public `version`. Renew only an unexpired matching token. Cancel the local graph on renewal loss. Check token, expiry, lifecycle and epoch inside each transaction that writes a checkpoint, reserves an effect or publishes a result. Refuse stale owners even when cancellation is delayed. Release locks before external calls. Keep the host/PID reaper for foreground work only.

**Progress without a socket.** A first claim moves `starting` to `running`. A resumed operation moves `continuing` to `running` without advancing its epoch again. An approval or device wait uses `continuable` with a specific block reason, no scheduled delivery and no live lease. Record the current conversation head at pause. An unresolved write ends as `completed_partial` with a saved review message, or `stopped` if Stop won. Persist the reason in both cases. The review state has no executable resume action.

**Proposed operating defaults.** Renew every 10 seconds, expire after 45 seconds, scan every 15 seconds, permit three automatic ownership recoveries per operation, cap active execution at 30 minutes per operation and retain submission identity for the lifetime of the generation. Approval expiry follows the existing interrupt policy. Stop, public version changes, approved resumes and ordinary duplicate deliveries do not spend recovery attempts. Excess recovery or time ends in a typed failure or a validated partial. An uncertain write always takes precedence.

## Recovery and durable publication

Use the same per-turn thread and [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence) with synchronous durability. Keep the strict serializer. A background-only saver adapter delegates to `AsyncPostgresSaver` on the same psycopg connection and transaction as the lease check for both `aput` and `aput_writes`, including nested graphs. Fail closed if a lease is missing. Exercise this against the pinned checkpointer before enabling the worker.

| Observation after claim | Worker action |
|---|---|
| Initial operation with no checkpoint or prior effects | Build the initial input from the accepted message and options. A resume or Continue without its checkpoint is a recovery failure. |
| Unfinished checkpoint with no pending interrupt | Restore authorized runtime context, invoke with `None` and the same thread. Never append the user input again. |
| Pending interrupt | Persist its presentation and release the lease. Only an accepted command for exactly those IDs may supply [`Command(resume=…)`](https://docs.langchain.com/oss/python/langgraph/interrupts). A consumed decision cannot answer a subsequent pause. |
| Validated final checkpoint without a saved answer | Read the final result and run settlement only. |
| Missing required state, changed identity, or an undecided effect | Stop automatic recovery. Report the specific block and retain evidence. Never regenerate an action to repair missing state. |
| Terminal generation | Acknowledge delivery without touching the graph. |

Build a single background settlement transaction. Recheck ownership, then write the assistant message at the reserved UUID, persist associated plan and resource references, advance status and clear the lease together. Publish notifications and schedule optional enrichment only after commit. A continuation updates its own reserved reply. A committed Stop wins over later completion. A queued Stop needs no delivery to terminate. A running Stop blocks new dispatches, cancels the local worker through the existing bus and settles even if that worker disappears. An outstanding write remains visible for reconciliation. Shut down a worker by relinquishing or expiring its lease, never by simulating a user Stop.

## All tools, safe replay and approval

**Guarantee.** Accepted submissions and published answers have stable identities. External effects cannot be guaranteed exactly once across an acknowledgement loss. Prefer a visible pause to an automatic duplicate.

1. Apply the existing identity, authorization, device and human approval checks at offer time and at execution. Persist the tool call and effective approved arguments before dispatch. Keep the execution scope stable across claims. Never use the lease token in the receipt key. Verify the argument fingerprint on replay and refuse changed semantics.
2. Serialize mutation admission per logical turn in a short database transaction. Permit one outstanding write per turn. Parallel reads continue. Sequence sibling writes in stable proposal order within a tool batch. Queue a conflicting worker behind the first with a bounded wait outside the transaction. An active reservation cannot be declared lost by another caller. On takeover, a reservation from a departed attempt without proof of completion stops further writes across every task. Check again after acquiring admission.
3. Only a fresh committed reservation or an atomic reclaim of a positively rejected call can authorize dispatch. Replay completed results before considering any new write. No callback on missing identity, unavailable receipt service, ownership conflict, failed commit or ambiguous legacy failure. Disable generic metadata-based provider retries until a specific adapter proves it actually delivers the key. Permit the existing proven pre-send recovery only.
4. Record a known provider result, including references needed to restore artifacts. On timeout, disconnected device after send, crash or unexpected error after dispatch, preserve `reserved` or `outcome_unknown`. A late confirmed completion can settle its own still-reserved row by exact identity. It cannot publish an answer, start a new call or clear a newer owner's pause. Do not rewrite an adjudicated unknown automatically.
5. Suppress further tool offers, reject forced calls before execution, pair every pending call with feedback and produce a clear review message. Use `continuation_block_reason=mutation_outcome_unknown` and disable Continue. Show tool, time and a safe description. Require the user to check the external system before starting a fresh explicit request. Release 1 provides no blind retry button.
6. Persist human decisions against their original interrupt, tool instance, device session and catalog version. Revalidate after time away. A disconnected device before dispatch enters a recoverable device pause. Reconnect requires a matching authorized device and a fresh approval if identity changed. Never move a local operation to another machine. Ensure Redis-backed runtime dispatch works across processes.
7. Audit paths outside the specialist middleware. Internal planning updates belong to graph state and final settlement. Chargeable image calls, writes via MCP, skills, memory, canvas and delegated agents need a durable boundary before execution. Persist stable identities before effectful nodes run. A completed action whose checkpoint cannot be matched must route to review. Tool availability across every category is a release test.

## Work limits and rollout

Use existing LangChain call ceilings and [LangGraph reducers](https://docs.langchain.com/oss/python/langgraph/graph-api) for worker results. Reserve one final parent answer. Divide the remaining model and tool allowance across workers in dispatch order, including RAG. Reject a wave if each worker cannot receive one model call. Never replace a zero tool allowance with an inherited tool set. Check durable background counters before provider attempts, retries, fallback and tool execution. A crash may consume unused capacity. It cannot restore spent capacity. Keep thread and turn totals across Continue. Resume does not grant another allowance.

Deploy migrations, compatible readers, the chat worker and Beat before enabling submissions. Gate new acceptance with `BACKGROUND_CHAT_ENABLED=false` by default. Verify queue health, shared storage, cross-process device routing, checkpoint writes and crash recovery. Roll out to a test cohort including writes. Disable new admission first during rollback. Keep workers and control routes available to drain or pause existing jobs. Preserve all receipts and checkpoints. Never roll an older worker onto pending new work.

Release 1 must pass all [delivery gates](../plans/2026-12-28-durable-chat.md#release-gates). The [cleanup plan](../plans/2026-12-28-architecture-cleanup.md) covers foreground stream timeouts, HTTP responses, search, SSE simplification, lifespan and obsolete code. Packaging and test dependency corrections are release prerequisites.
