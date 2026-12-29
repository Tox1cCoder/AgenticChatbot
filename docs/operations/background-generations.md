# Background generations operations guide

A background generation is a chat message answered by a Celery worker, with no
client connected. For the client side, see the
[API guide](../api/background-generations.md).

PostgreSQL holds every job, its owner and its answer. A Celery message only says
that a job may be ready. Losing one delays the job until the next scan.

New submissions are off by default. Interactive chat does not use any of this.

## What it needs

| Part | Why |
|---|---|
| PostgreSQL at the current schema | Jobs, leases, tool receipts and checkpoints. |
| Redis | The Celery broker, Stop signals and calls to devices. |
| A chat worker on the `chat` queue | Runs the jobs. |
| Celery Beat, and a worker on the `summary` queue | Beat asks every 15 seconds for a scan, and the summary worker makes it. The scan finds jobs whose message or worker was lost. |
| The same settings and code on the API and the workers | A worker rebuilds agents, credentials and tools from its own configuration. |
| Shared file storage | A worker reads uploads the API stored under `CHAT_IMAGES_STORAGE_PATH`. |

Leave `BACKGROUND_CHAT_ENABLED=false` while any of these is missing. The API does
not check them for you: it would accept jobs that nothing runs.

## Settings

| Variable | Default | Purpose |
|---|---:|---|
| `BACKGROUND_CHAT_ENABLED` | `false` | Take new submissions. Read by the API at startup. |
| `CELERY_CHAT_CONCURRENCY` | `2` | Jobs run at once by one chat worker. Always 1 on Windows. |
| `ENABLE_LANGGRAPH_CHECKPOINTS` | `true` | Required. A chat worker refuses to start work without it. |
| `MODEL_ENCRYPTION_KEY` | generated | Also encrypts an accepted approval until the worker has used it. |
| `ENABLE_CLIENT_RUNTIME_BRIDGE` | `true` | When on, a chat worker needs Redis at startup to reach devices. |
| `GENERATION_*_PER_EPOCH`, `GENERATION_TOTAL_EPOCHS_PER_TURN`, `GENERATION_AUTO_CONTINUE` | see [config.py](../../app/core/config.py) | The call budgets, shared with interactive chat. A job's totals are fixed when it is accepted. |

These limits are constants in the code:

| Limit | Value |
|---|---|
| Lease, renewed every 10 seconds | 45 seconds |
| Recovery scan | every 15 seconds |
| Automatic takeovers per operation | 3 |
| Active time per operation, not counting time without a worker | 30 minutes |
| Wait for a device before pausing | 15 seconds |

An operation is one start, resume or continue. Time spent waiting for a person
does not count. When the time is up, the database refuses new model calls, new
writes, checkpoints and the answer, even if the worker has not noticed yet. The
result of a write that was already sent is still recorded.

## Worker pools

| Platform | Pool | Jobs at once |
|---|---|---|
| Linux | `prefork` | `CELERY_CHAT_CONCURRENCY` per worker |
| Windows | `solo` | 1 per worker. Start more workers for more. |

Do not run the `chat` queue with `threads`, `gevent` or `eventlet`. A job owns the
event loop of its process. `python -m app.workers.start_worker` and
[compose.yaml](../../compose.yaml) choose the right pool.

To start only a chat worker on Linux:

```bash
export CELERY_WORKER_CANCEL_LONG_RUNNING_TASKS_ON_CONNECTION_LOSS=false
celery -A app.workers.celery_app worker --queues=chat --pool=prefork \
  --concurrency=2 --max-tasks-per-child=200 --time-limit=1920 --soft-time-limit=1860
```

A worker told to stop hands its job back, and another takes it over at once. This
does not count as a takeover. It first waits for a write that was already sent, so
give it time to leave: 60 seconds in Compose.

## Devices

A job uses tools on the user's computer only when it was submitted with a
`deviceId`, normally through the sidecar.

- If the device is away when the job starts or when one of its tools is needed, the
  job waits 15 seconds and then pauses as `waiting_for_device`. It keeps no worker
  and does not expire. A job that has not started needs the device even if it would
  not use it: which tools it has is only known while it is connected.
- If the device drops after it was sent a write, the outcome is unknown. The job
  ends in `needs_review`.
- Update the sidecars before you turn background work on. An older one does not say
  that an MCP tool answered with an error, and the job takes the write as done.
- An approval counts for one connection. After a reconnect the job asks again.

## Turn it on

1. Back up PostgreSQL.
2. Try the migration on a copy first. Set `DATABASE_URL` for that one process, so
   that it cannot reach the live database:

   ```bash
   DATABASE_URL=postgresql://user@localhost:5432/chatbot_copy alembic upgrade head
   DATABASE_URL=postgresql://user@localhost:5432/chatbot_copy alembic check
   ```

   In PowerShell, open a new window, set `$env:DATABASE_URL`, run the commands and
   close the window.
3. Deploy the API with `BACKGROUND_CHAT_ENABLED=false`. It migrates the database at
   startup.
4. Deploy the chat worker, the summary worker and Beat.
5. Open `/metrics/background-generations` and check that both sources are available.
6. Set `BACKGROUND_CHAT_ENABLED=true` for a test group's API and restart it.
7. Submit a job, close the client, and read the answer from another browser.

## Watch it

`GET /metrics/background-generations` is a Prometheus page. It needs no login, like
the other metrics pages, so keep it off the public network. It has no user,
conversation or job IDs.

| Metric | Meaning |
|---|---|
| `background_generation_queue_age_seconds` | How long the oldest waiting job has waited. |
| `background_generation_jobs{phase}` | Jobs that are not finished. `needs_review` counts every job a write with an unknown outcome has ended. |
| `background_generation_expired_leases` | Jobs whose worker is gone and that nobody has taken over yet. |
| `background_generation_expired_lease_age_seconds` | How long ago the oldest of those leases ran out. |
| `background_generation_recoveries_total` | Takeovers from a lost worker. |
| `background_generation_stale_writes_refused_total` | Runs ended because a replaced worker tried to write. The write was refused. |
| `background_generation_command_conflicts_total{code}` | Sends and commands refused with a `409`. |
| `background_generation_metrics_available{source}` | `0` when PostgreSQL or Redis could not be read. Its metrics are then left out. |

The three counters live in Redis and start again from zero when it is flushed.
Counting is best effort, so treat them as trends.

Turn off new submissions when you see one of these, and look into it before you
turn them on again:

| Sign | Likely cause |
|---|---|
| `expired_lease_age_seconds` above 30 | Beat, the summary worker or the chat worker is not running. |
| `queue_age_seconds` keeps growing | Too few chat workers, or none. |
| The same change was made twice | A tool wrongly says that it only reads. See the [tool policy](tool-execution-policy.md). |
| A finished job has no saved message | A defect. Keep the rows and report it. |

A few `stale_writes_refused` after a machine slept or lost its network are normal.

## Look at one job

Workers log a job ID with each outcome, and never the message. To see a job:

```sql
SELECT g.status, g.version, g.execution_epoch, g.terminal_reason,
       g.continuation_block_reason, w.operation, w.pause_reason,
       w.lease_expires_at, w.next_dispatch_at, w.recovery_count, w.deadline_at
FROM generations g JOIN generation_work w ON w.generation_id = g.id
WHERE g.id = '<generation id>';
```

| What you see | What it means |
|---|---|
| `lease_expires_at` in the future | A worker is running it. |
| `lease_expires_at` in the past, status `running` | Its worker is lost. The next scan starts a takeover. |
| `next_dispatch_at` set, no lease | It waits for a worker. |
| `next_dispatch_at` empty, status `continuable` | It waits for a person, as `pause_reason` says. |
| `terminal_reason` is `recovery_exhausted` | It lost its worker four times. Look for a crash in the worker's log. |

To see its writes:

```sql
SELECT qualified_tool_id, status, error_code, created_at, completed_at
FROM tool_execution_receipts
WHERE turn_id = (SELECT logical_turn_id FROM generations WHERE id = '<generation id>');
```

`reserved` and `outcome_unknown` mean that nobody knows whether the write happened.

Do not edit a lease, a receipt or a status by hand. That can repeat a write. To end
a job, use Stop.

### A job that needs a review

The outcome of a write is unknown: it was sent, and no answer came back, or the tool
answered with an error. An error does not say how far the tool got, so a background
job treats an MCP result marked `isError` or a skill command that failed as a write
that may have happened. Nothing repeats it, neither the scan nor Continue. Check the
system the tool changes, for example the outbox. Then tell the user, who can ask
again if it did not happen.

A picture counts as a write, because it is charged. After a timeout or any 5xx from
the provider, a 503 for overload included, the job asks neither that provider again
nor the fallback. Look for `internal::image_generation` in the receipts, and compare
its time with the provider's usage page. Interactive chat still retries a 503.

## Turn it off

Set `BACKGROUND_CHAT_ENABLED=false` and restart the API. New submissions get a
`503`. Jobs already accepted go on, and can be read, approved, continued and
stopped. **Keep the chat worker, the summary worker and Beat running** until this
returns `0`:

```sql
SELECT count(*) FROM generation_work w JOIN generations g ON g.id = w.generation_id
WHERE g.status NOT IN ('stopped', 'completed', 'completed_partial', 'failed');
```

A paused job can wait for days. Its owner can stop it.

## Roll back

Turning it off is usually enough: interactive chat does not depend on it.

An earlier release cannot start on the newer schema, because it does not know the
revision. To go back to one:

1. Turn it off, and wait for the count above to reach `0`. Never downgrade the
   schema while a job is unfinished. The migration refuses to.
2. Stop the API, the workers and Beat, and back up PostgreSQL.
3. With the **current** release, run `alembic downgrade c4f1a7b9d2e6`. This deletes
   the job records and their submission keys. Conversations and saved messages stay.
4. Deploy the earlier release.
