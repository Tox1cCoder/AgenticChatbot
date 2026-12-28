# Sample Chatbot

Sample Chatbot is a multi-agent chat application built with FastAPI and LangGraph.
Use the Streamlit demo to ask questions about uploaded documents, research the web,
or work through a task plan. You can also connect your own client through the
HTTP API or the Vercel AI SDK streaming interface.

[Quick start](#quick-start) · [Architecture](#architecture) · [Native development](#native-development) · [Configuration](#configuration) · [API guide](#api-guide) · [Device tools](#device-tools-and-skills) · [Testing](#testing) · [Troubleshooting](#troubleshooting)

## Quick start

Use Docker Compose 2.24 or later with Linux containers to run the complete
development stack. The default document parser runs on the CPU. You need a
Gemini API key for the default chat and embedding configuration.

### 1. Configure the demo

From the repository root, create `.env` from [`.env.example`](.env.example).
If you already have a `.env` file, edit it in place.

**PowerShell**

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

**macOS or Linux**

```bash
test -e .env || cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env` and keep `ENVIRONMENT=development`. Leave the
database and service URLs as supplied. [Compose](compose.yaml) overrides them
with internal addresses. Keep credentials out of version control.

### 2. Start the services

```sh
docker compose up -d --build
docker compose ps
```

The first build downloads PyTorch and the document processing dependencies.
The API applies database migrations before the workers start. Wait for the
`api`, `sidecar`, and `demo` services to report `healthy`.

### 3. Send a message

Open the [Streamlit demo](http://127.0.0.1:8501), choose **Sign Up**, and
select **Create Account** after filling in the form. Existing users can choose
**Sign In**. Select **New Chat** and try “Explain how a vector search works
in two sentences.” A streamed reply confirms that the demo can reach the model.

| Local service | What to check |
| --- | --- |
| [API health](http://127.0.0.1:8000/health) | The API responds with `"status": "healthy"` and build details. |
| [Dependency health](http://127.0.0.1:8000/health/all) | Check Celery, Redis, and Qdrant individually if the overall status is `degraded`. |
| [Server API docs](http://127.0.0.1:8000/docs) | Explore authentication, chat, documents, and model settings. |
| [Sidecar API docs](http://127.0.0.1:8100/docs) | Explore device sessions, local tools, and skill installation. |

### Manage the stack

| Task | Command |
| --- | --- |
| Follow API logs | `docker compose logs -f api` |
| Inspect document processing | `docker compose logs -f mineru worker-parse worker-index` |
| Apply changes to `.env` or restart a stopped stack | `docker compose up -d` |
| Rebuild after code or dependency changes | `docker compose up -d --build` |
| Stop services and keep data | `docker compose down` |

**Data loss warning.** `docker compose down -v` deletes the stack's named
volumes, including databases, uploads, model caches, and the sidecar profile
and workspace. The stack uses separate storage from native installations and
the Redis-only helper.

## Architecture

The [Streamlit demo](demo.py) connects to the [sidecar](client_backend/),
which handles local sessions and forwards chat requests to the [server](app/).
Clients that only need server features can connect directly to the API.

```mermaid
flowchart LR
    Demo[Streamlit demo] --> Sidecar[Device sidecar]
    Client[API client] --> API[FastAPI and LangGraph]
    Sidecar -->|HTTP and WebSocket| API
    Sidecar --> Tools[Local tools and skills]
    API --> DB[(PostgreSQL)]
    API --> Redis[(Redis)]
    API --> Index[(Qdrant)]
    Redis --> Workers[Celery workers]
    Workers --> Parser[MinerU]
    Workers --> DB
    Workers --> Index
```

- **Chat and planning.** [Routing](app/ai/workflow/routing.py) sends ordinary
  chat directly to the chat agent by default. Specialist agents handle document
  retrieval, web research, image generation, planning, and canvas editing. A
  planning agent can delegate independent tasks and combine the results.
- **History and memory.** PostgreSQL stores conversations, plans, tool approvals,
  and workflow checkpoints. [Conversation compaction](docs/operations/conversation-compaction.md)
  combines a summary with recent turns. Memories saved within a project are
  available across its conversations. Memories saved outside a project are global
  to the user.
- **Document retrieval.** Celery workers parse and index uploads. PostgreSQL
  stores the text, page references, and image captions. Qdrant returns matching
  chunk IDs so the agent can look up the source material in PostgreSQL.
- **Device tools.** The sidecar publishes its tool and skill catalogs over an
  authenticated device session. [Custom agents](docs/frontend/CUSTOM_AGENTS_FE_CONTRACT.md)
  use the requesting device's capabilities. If a tool is missing, the agent can
  continue with the remaining tools.

**Device access.** In Compose, shell commands, local Model Context
Protocol (MCP) servers, and skills run as an unprivileged user inside the Linux
container. The workspace is `$HOME/workspace` and installed skills live under
`$HOME/profile/skills`. Use the native sidecar for access to host resources.

See the [documentation index](docs/README.md) for contracts, runbooks and design history.

## Native development

Use this setup to run the Python services from a checkout. You need Python 3.11
or later, PostgreSQL 14 or later, Redis 7 or later, and Qdrant. Run the
commands from the repository root. Stop the full Compose stack first if you
plan to reuse its published ports.

Create the PostgreSQL database with UTF-8 encoding. Conversation search ignores
case in every script, whatever locale the database has: it uses the built-in
`pg_c_utf8` collation on PostgreSQL 17 or later, and ICU's `und-x-icu` before
that. On a server that has neither (PostgreSQL 14 to 16 built without ICU), the
locale of the database has to do it, so create it with a Unicode one:

```sql
CREATE DATABASE chatbot TEMPLATE template0 ENCODING 'UTF8'
  LC_COLLATE 'en_US.UTF-8' LC_CTYPE 'en_US.UTF-8';
```

If none of the three works, a search fails with HTTP 503 and the error code
`search_unavailable`. Lists without a search are not affected.

### Install the application

**PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the [development and demo dependencies](pyproject.toml) and the
binary Psycopg driver in the activated environment.

```sh
python -m pip install -e ".[dev,demo]" "psycopg[binary]>=3.3.1,<4"
```

The [requirements file](requirements.txt) and [Conda environment](environment.yml)
capture a Windows Python 3.11 environment with CUDA 13.0. For that GPU setup,
run `python scripts/verify_frozen_requirements.py` on Windows with Python 3.11
to check dependency resolution.

### Configure the services

1. Create `.env` as described in the [quick start](#quick-start). Set
   `DATABASE_URL` to a database your PostgreSQL user can migrate, for example
   `postgresql://chatbot:password@127.0.0.1:5432/chatbot`.
2. Copy [`.env.client.example`](.env.client.example) to `.env.client` if you
   need a new sidecar configuration. Set `CLIENT_WORKSPACE_ROOTS` to the
   absolute paths you want local filesystem tools to access, separated by commas.
3. Start Redis and Qdrant. If you need local instances, these Docker commands
   match the example connection settings. The full Compose stack keeps its
   database ports private.

```sh
docker compose -f docker-compose.redis.yml up -d redis
docker run -d --name chatbot-qdrant -p 127.0.0.1:6333:6333 -v chatbot-qdrant-data:/qdrant/storage qdrant/qdrant:v1.20.0
```

If you change `REDIS_PASSWORD`, update `REDIS_URL`, `CELERY_BROKER_URL`, and
`CELERY_RESULT_BACKEND` to match. To restart the existing Qdrant container,
use `docker start chatbot-qdrant`.

### Run the processes

Activate the virtual environment in each terminal. Start the API first and
wait for [its health check](http://127.0.0.1:8000/health) to pass. Run each
remaining command in a separate terminal.

| Process | Command |
| --- | --- |
| API | `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir app --reload-dir shared` |
| Parse, index, summary, and chat workers | `python -m app.workers.start_worker` |
| Celery Beat for scheduled maintenance and background chat recovery | `python -m celery -A app.workers.celery_app beat --loglevel=info` |
| Sidecar | `kani-client-backend run --config .env.client` |
| Demo | `python -m streamlit run demo.py` |

On Windows, keep `--reload` in the development command so Uvicorn uses an
event loop compatible with asynchronous Psycopg connections. The demo defaults
to `CHATBOT_API_BASE_URL=http://127.0.0.1:8100`. For Windows Desktop Commander
in workspace mode, follow the [sandbox setup instructions](docs/frontend/SANDBOX_FE_CONTRACT.md)
to configure the restricted account.

### Document parsing with MinerU

For PDFs and other rich documents, install MinerU separately or point
`MINERU_API_URL` at an existing service. To use the same pipeline version as
the [Docker image](Dockerfile), run the following in a dedicated environment.

```sh
python -m pip install "mineru[pipeline]==3.4.4"
mineru-api --host 127.0.0.1 --port 8765
```

Set `MINERU_API_URL=http://127.0.0.1:8765` in the application's `.env` and
restart the workers. The optional [Windows launch script](scripts/start_mineru_service.ps1)
binds to all interfaces by default. Use the command above for loopback access.
When the URL is blank, the worker needs a local MinerU executable for each
parse. Plain text and Excel files use separate loaders.

## Configuration

Use [server settings](app/core/config.py) and [sidecar settings](client_backend/core/config.py)
for the complete list of variables and defaults. Compose reads `.env` for the
server and workers and optionally reads `.env.client` for the sidecar. Explicit
values in `compose.yaml` take precedence over those files.

| Goal | Settings |
| --- | --- |
| Change a published port | `COMPOSE_API_PORT` (8000), `COMPOSE_SIDECAR_PORT` (8100), `COMPOSE_DEMO_PORT` (8501). All bind to `127.0.0.1`. |
| Set local database passwords | Set `COMPOSE_POSTGRES_PASSWORD` and `REDIS_PASSWORD` before first startup. Use letters, digits, hyphens, or underscores in these connection URLs. Changing the PostgreSQL variable later leaves the password in the volume unchanged. |
| Enable web and image search | Set `TAVILY_API_KEY` for web retrieval and `BRAVE_SEARCH_API_KEY` for image search. |
| Choose models | Set `CHAT_AGENT_MODEL`, `RAG_AGENT_MODEL`, or `SEARCH_AGENT_MODEL` to Gemini model IDs that `GET /model-config/options` lists. A retired ID (for example `gemini-3-pro-preview`) is not replaced: the Models tab warns and each call fails with the provider's model-unavailable error. Use `PATCH /model-config` for per-user overrides. A message's `modelConfig` applies per agent: its own entry, then `all`, then the saved setting, then these variables. |
| Configure routing | `ROUTE_ALL_TURNS=false` sends ordinary chat straight to the chat agent; `true` asks the routing model about every new turn. The default replaced the [December 7 plan](docs/superpowers/plans/2026-12-07-langchain-langgraph-middleware.md), which had the model route every turn. Leave `ROUTER_PROVIDER` unset so the router uses a provider the account has configured. Setting it pins every account to that provider: an account without it cannot route (`routing_provider_unavailable`). `ROUTER_MODEL` must be a model of that provider. |
| Adjust worker concurrency | `CELERY_PARSE_CONCURRENCY`, `CELERY_INDEX_CONCURRENCY`, `CELERY_WORKER_CONCURRENCY`, and `CELERY_CHAT_CONCURRENCY` control the parse, index, summary, and chat workers respectively. |
| Answer messages after the client disconnects | Off by default. Set `BACKGROUND_CHAT_ENABLED=true` once the chat worker and Celery Beat run. See the [operations guide](docs/operations/background-generations.md) and the [API guide](docs/api/background-generations.md). |
| Enable LangSmith tracing | Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and optionally `LANGSMITH_PROJECT`. Review the [analytics settings](#model-usage-analytics) before production use. |

### Providers and agent settings

Use `POST /providers` to store a Gemini, OpenAI, or Anthropic key for the
signed-in user. Check `GET /model-config/options` for the models available to
each agent. Chat supports Gemini and OpenAI. Use `POST /model-config/reset` to
restore the default agent settings.

<details>
<summary>Memory, planning, and tool settings</summary>

| Setting | Default | Effect |
| --- | --- | --- |
| `ENABLE_USER_MEMORY_TOOLS` | `true` | Allow explicit memory operations and recall saved facts. |
| `USER_MEMORY_MAX_PROMPT_ITEMS` | `20` | Limit saved memories included in a turn. Set to zero to omit them while keeping memory tools available. |
| `ENABLE_CONVERSATION_SEARCH_TOOLS` | `true` | Let the agent search and read past conversations within the user's scope. |
| `PLANNING_RUBRIC_ENABLED` | `true` | Evaluate proposed plans against the request and return feedback for revision. |
| `PLANNING_RUBRIC_MAX_ITERATIONS` | `3` | Limit grading passes independently of the planning loop. |
| `MAX_HANDOFF_DELEGATION_DEPTH` | `5` | Limit agent handoffs within a turn. |
| `MCP_TOOL_SEARCH_AUTOLOAD_TOP_K` | `3` | Load up to this many eligible tools per search. |
| `MCP_TOOL_SEARCH_LOADED_TOOLS_TTL_MINUTES` | `30` | Expire unused tools after this many minutes. |
| `ENABLE_HUMAN_IN_THE_LOOP` | `true` | Enable approval checks on tool calls. |
| `HITL_APPROVAL_TIMEOUT_MINUTES` | `30` | Set the time limit for pending approvals. |

</details>

### Signing and encryption keys

`SECRET_KEY` signs tokens. `MODEL_ENCRYPTION_KEY` is a Fernet key that
protects per-user provider credentials stored through `POST /providers`.
[Key resolution](app/core/server_secrets.py) checks the environment first,
then the `server_secrets` table. On a new installation, the server generates
and stores any missing keys.

Protect database backups as secrets when using generated keys. To manage
keys outside the database, configure the same values for every API process
and worker. Changing the signing key invalidates existing sessions.
**Keep the original encryption key while encrypted credentials exist.**
If the key is missing, startup fails to prevent the creation of an unusable
replacement.

### Database migrations

The API upgrades the application schema at startup. The single Alembic head
is currently `982084d26c1d`. Run `alembic heads` to inspect the revision or
`alembic upgrade head` to migrate separately. LangGraph manages its own
checkpoint tables in `CHECKPOINT_SCHEMA` (default `public`).

> **Upgrading an older database?** The original `6c6598a9eb26` migration
> could drop LangGraph checkpoint tables and `mcp_oauth_tokens`. If it may
> have run, inspect these tables before upgrading and take a verified backup.
> The `b5c6d7e8f9a0` repair cannot reconstruct deleted checkpoint or MCP OAuth data.
> Restore the affected tables from a pre-upgrade backup when available.
> Without checkpoint data, paused workflows lose their resume state. If OAuth
> rows cannot be recovered, users must reauthenticate affected MCP servers.

The repair also converts approval enum labels to lowercase. Stop API and
worker processes that write approvals before applying it. Deploy code that
persists `DecisionType.value`. Rolling back to a release that writes uppercase
labels requires a compatible backport or a restore from backup.

### Model usage analytics

The dashboard reports tokens, requests, images, and coverage. It does not calculate or track monetary cost.
By default, cleanup retains 90 days of raw events and 730 days of minute rollups.

- **Clients** can check `/usage/capabilities`, open `/usage/dashboard`, or
  query `/usage/conversations/{conversation_id}` for an owned conversation.
- **Operators** can monitor `/health/model-usage` and `/metrics/model-usage`.

See the [operations runbook](docs/operations/model-usage-analytics.md) and
[AI SDK usage contract](docs/frontend/TOKEN_USAGE_AI_SDK_FE_CONTRACT.md).

<details>
<summary>Model usage defaults and validation rules</summary>

The defaults below come from `app/core/config.py::Settings`.

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_USAGE_TRACKING_ENABLED` | `true` | Record provider attempts and rollups |
| `MODEL_USAGE_UI_ENABLED` | `true` | Expose usage analytics endpoints and UI |
| `MODEL_USAGE_RAW_RETENTION_DAYS` | `90` | Raw-event retention |
| `MODEL_USAGE_ROLLUP_RETENTION_DAYS` | `730` | Minute-rollup retention |
| `MODEL_USAGE_RECONCILE_MINUTES` | `2880` | Trailing reconciliation window |
| `MODEL_USAGE_RECONCILE_CHUNK_MINUTES` | `60` | Maximum transaction span |
| `MODEL_USAGE_CLEANUP_BATCH_SIZE` | `5000` | Rows deleted per cleanup batch |
| `MODEL_USAGE_RETRY_MAX_ATTEMPTS` | `5` | Failed-write retry limit |
| `MODEL_USAGE_RETRY_BASE_SECONDS` | `10` | Exponential retry base delay |
| `MODEL_USAGE_USER_HASH_SECRET` | `blank` | Key for hashing user identifiers |
| `MODEL_USAGE_HEALTH_LOOKBACK_MINUTES` | `60` | Health snapshot lookback |
| `MODEL_USAGE_HEALTH_UNATTRIBUTED_DEGRADED_RATIO` | `0.1` | Degraded unattributed-attempt threshold |
| `MODEL_USAGE_HEALTH_ROLLUP_LAG_DEGRADED_MINUTES` | `2` | Degraded rollup-lag threshold |
| `MODEL_USAGE_HEALTH_ROLLUP_LAG_UNHEALTHY_MINUTES` | `5` | Unhealthy rollup-lag threshold |
| `MODEL_USAGE_HEALTH_FAILURE_WINDOW_SECONDS` | `300` | Shared failure-health window |
| `MODEL_USAGE_FAILURE_STORE_TTL_SECONDS` | `900` | Redis failure-bucket TTL |
| `MODEL_USAGE_FAILURE_STORE_TIMEOUT_SECONDS` | `0.25` | Redis timeout for failure tracking |

When adjusting these values, observe the following constraints.

- The reconcile window must be shorter than raw retention, and rollup retention must be at least raw retention.
- The failure-store TTL must cover the health window plus 60 seconds.
- The unhealthy rollup lag must be at least degraded rollup lag.
- MODEL_USAGE_USER_HASH_SECRET must be set in production when LangSmith tracing is enabled.
- All retention, reconciliation, cleanup, retry, lookback, failure-window, and TTL integers must be positive.
- The unattributed ratio must be between 0 and 1, and rollup lag thresholds must be nonnegative.
- The failure window cannot exceed 3600 seconds.
- The failure-store TTL must be between 60 and 86400 seconds.
- The failure-store timeout must be positive.

</details>

## API guide

Use the [server OpenAPI documentation](http://127.0.0.1:8000/docs) for request
and response schemas or import the [Postman collection](docs/api/chatbot-api.postman_collection.json)
for HTTP examples. The [sidecar](http://127.0.0.1:8100/docs) has its own session
and device endpoints. The paths below target the server unless marked otherwise.

### Stream a chat response

1. Create a user with `POST /auth/signup` or use an existing account. Call
   `POST /auth/login` with your email and password. Use `data.accessToken` as
   the token in `Authorization: Bearer <token>` on subsequent server requests.
2. Send `{"title":"First chat"}` to `POST /ai/conversations` and save the
   returned `data.id` as the conversation ID.
3. Send a request like the following to `POST /api/chat/{conversation_id}`
   with `Content-Type: application/json`.

```json
{
  "messages": [
    {
      "id": "user-1",
      "role": "user",
      "parts": [{ "type": "text", "text": "How does vector search work?" }]
    }
  ],
  "responseMode": "auto"
}
```

The response uses server-sent events (SSE) with the
`x-vercel-ai-ui-message-stream: v1` header. Preserve that header through
proxies. Apply `data-answer-reconcile` to replace draft text with the saved
answer. Use `responseMode: "answer_only"` for a reply without tools. If the
stream reports `response_mode_conflict`, offer the user Automatic mode.

| Task | Endpoint |
| --- | --- |
| Read AI SDK message history | `GET /ai/conversations/{conversation_id}/messages` |
| Use the native message format | `POST /messages/` or `POST /messages/stream` |
| Stop generation | `POST /messages/stop` |
| Continue a paused generation | `POST /ai/continue` or `POST /messages/continue` |
| Submit an approval decision | `POST /ai/resume-interrupt` or `POST /messages/resume-interrupt` |
| [Fork a conversation](docs/frontend/fork-conversation.md) | `POST /conversations/{conversation_id}/fork` |
| [Create or list task plans](docs/api/task-plans.md) | `POST` or `GET` on `/conversations/{conversation_id}/task-plans` |

See the [AI SDK integration guide](docs/frontend/ai-sdk-chat-handoff-2026-12-09.md)
for request flags and error handling, the [streaming guide](docs/frontend/answer-streaming.md)
for event ordering, and the [continuation contract](docs/frontend/CONTINUE_AI_SDK_FE_CONTRACT.md)
for retries and version checks.

### Upload and search documents

Send `POST /documents/uploads` as multipart form data with a `conversation_id`
and one or more `files` fields. The API checks filenames case-insensitively
within the conversation and returns results in input order.

| HTTP status | Meaning |
| --- | --- |
| `201` | All files were accepted for processing. |
| `207` | Some files were accepted. Check `data.files` before retrying rejected files. |
| `409` | All files were duplicates. |
| `400` | No files were accepted and at least one failed a check other than duplicate detection. |

Track processing through `GET /documents/task/{task_id}` or check
`GET /documents/{document_id}`. Once indexing finishes, ask a question in
the same conversation. The agent can use `search_documents` to search chunks,
read pages, and inspect extracted images.

<details>
<summary>Change the embedding model or vector dimension</summary>

The default configuration uses `gemini-embedding-2`, 3,072 dimensions, and
the `documents_gemini_embedding_2_3072` collection. A different embedding
space needs a new `QDRANT_COLLECTION_NAME`. Set `RAG_EMBEDDING_PROVIDER`,
`RAG_EMBEDDING_MODEL`, and `RAG_EMBEDDING_DIMENSION` together. Restart the API
and workers with matching settings.

Run the [reindexing script](scripts/reindex_embeddings.py) in an environment
that can reach PostgreSQL and Qdrant. It reuses existing chunks, so the
original documents do not need to be parsed again.

```sh
python scripts/reindex_embeddings.py --dry-run
python scripts/reindex_embeddings.py --all --continue-on-error
```

Review failures and compare the new collection's point count with the number
of indexed chunks before retiring the old collection. Consult the
[RAG rollout runbook](docs/rag-rollout-runbook.md) before enabling optional
retrieval features.

</details>

### Review tool calls and resume work

When a tool requires approval, the workflow pauses and returns an interrupt.
Present the pending calls to the user, then submit one decision per call
through the resume endpoint. An approval decision and a request to continue
a paused generation use different endpoints.

If the stream reports `INTERRUPT_ALREADY_RESOLVED` or `INTERRUPT_CONFLICT`,
read `GET /hitl/interrupts/{interrupt_id}` once without caching. Never replay
the decision automatically. Restore the form for `pending`, show a manual
status check for `resolving`, and refresh history for `resolved`. A failed
or expired interrupt requires a new message.

See the [approval settings guide](docs/frontend/SKILLS_MCP_HITL_FE_CONTRACT.md)
for per-tool rules and the [tool execution policy](docs/operations/tool-execution-policy.md)
for deadlines, retries, and cancellation.

### Render rich responses and live widgets

Set `inlineRichResponseV1` to `true` on AI SDK chat, resume, and continuation
requests. Use the same flag when retrieving history. Match standalone
`<!--rich:<id>-->` markers to `metadata.rich_items`. Only append unreferenced
items with the `inline_or_append` policy. Follow the [rich image guide](docs/frontend/rich-image-rendering.md)
and [visuals and figures contract](docs/frontend/answer-visuals-and-figures-contract.md)
for media loading and placement.

Render widget HTML in a sandboxed iframe. Call
`POST /widgets/{widget_id}/connection` to obtain a short-lived token and open
the returned WebSocket URL. To resolve an action, call
`POST /widgets/{widget_id}/actions/{action_key}` and send the returned
`content` through the chat stream. See the [widget integration guide](docs/frontend/live-widgets-frontend-integration.md).

## Device tools and skills

The server loads shared MCP tools from [its registry](app/ai/mcp_config.json).
Only users listed in `ADMIN_USER_IDS` can change the server registry or test
tools directly through its API. Registering a stdio server through the API
also requires `MCP_ALLOW_API_STDIO=true`.

The sidecar manages the current device's MCP servers and skills. It registers
the device, maintains a WebSocket at `/device-runtime/{device_id}/connect`,
and republishes its catalogs after reconnecting.

- **Tool discovery.** `tool_search` can browse available servers, find tools
  by purpose, or load a tool by name. See the [tool search contract](docs/frontend/tool-search-contract.md)
  and [MCP access controls](docs/mcp-api-security.md).
- **Local access.** Keep `CLIENT_TRUST_CHECKS_ENABLED=true`. The demo reads
  the launch token from the sidecar profile. Native clients need to follow
  the [sidecar trust and workspace rules](docs/frontend/SANDBOX_FE_CONTRACT.md).
- **Skill storage.** Each skill has a `SKILL.md` file with YAML front matter.
  By default, native installations use a per-user directory in the profile.
  Setting `CLIENT_SKILLS_ROOT` changes where the sidecar scans, installs,
  updates, and removes skills. Use a dedicated writable directory.
- **Execution.** Review setup code and commands before approval. Executable
  skills run with the sidecar user's permissions. Skill credentials stay in
  the local profile. The [skill runtime guide](docs/skill-runtime.md) covers
  setup, permissions, credentials, and troubleshooting.

### Install a skill from a ZIP

Use the **sidecar** for every step. Uploading a ZIP previews its contents
without running setup code.

1. Send `POST /skills/uploads` and review the preview. The default limits
   are 25 MiB compressed, 100 MiB expanded, 50 MiB per file, 2,000 entries,
   a 200:1 compression ratio, 20 path components, and 240 path characters.
2. Send `POST /skills/uploads/{uploadId}/install` with `expectedSourceHash`
   from the preview. Include `approveSetup` for a Python build and
   `replaceSourceHash` when replacing an existing skill.
3. Poll `GET /skills/installations/{operationId}` with backoff. Check the
   operation's `state` even on HTTP `200`. A `catalogSyncStatus` of `pending`
   means the local installation is waiting for the server catalog to update.

The [installation contract](docs/frontend/SKILL_INSTALLATION_FE_CONTRACT.md) covers
multi-skill archives, cancellation, update conflicts, and catalog versions.

## Testing

Run the full suite from an activated development environment.

```sh
python -m pytest
```

For a narrower check, choose the area you changed.

| Area | Command |
| --- | --- |
| Routing | `python -m pytest tests/test_router.py` |
| Tool discovery | `python -m pytest tests/test_tool_search_accuracy.py tests/test_unified_tool_search.py` |
| Widgets | `python -m pytest tests/test_widget_contract.py tests/test_widget_runtime.py tests/test_widgets_api.py` |
| Sidecar | `python -m pytest tests/client_backend` |

The [live server integration tests](tests/client_backend/test_live_server_integration.py)
are opt-in. Point them at a disposable API instance. For example, in a
dedicated PowerShell session, run the following commands.

```powershell
$env:RUN_LIVE_SERVER_TESTS = "1"
$env:LIVE_SERVER_TEST_URL = "http://127.0.0.1:8000"
python -m pytest tests/client_backend/test_live_server_integration.py
```

### Package the Windows sidecar

Run `pwsh -File scripts/build-client-backend-bundle.ps1` to generate
`dist/client-backend-bundle/`. Launch `start-client-backend.bat` or
`.\start-client-backend.ps1` from that directory. The launcher manages its
own virtual environment. See the [bundle instructions](scripts/client-backend-bundle/README.client_backend.md)
for prerequisites and configuration.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| A published port is in use | Change the matching [Compose port setting](#configuration), run `docker compose up -d`, and open the new URL. |
| The API is healthy but chat fails | Check `GEMINI_API_KEY` in `.env`. The default embedding provider needs this server key even when you configure a different chat provider. Recreate the affected containers with `docker compose up -d`. |
| A document stays in processing | Check [Celery health](http://127.0.0.1:8000/health/celery) and the parse and index logs. The first MinerU parse downloads model weights. Allow internet access and raise `COMPOSE_MINERU_TIMEOUT` above 900 seconds if needed. |
| The reranker download times out | In a native installation, run `python scripts/download_reranker.py` to populate the cache or set `ENABLE_RERANKING=false`. |
| A stream stalls behind a proxy | Disable response buffering for SSE and check that the proxy forwards keepalives. |
| A device tool is unavailable | Check `GET /device-runtime/connected-devices`. For native installs, run `kani-client-backend doctor --config .env.client` and check the active profile. |
| Stored provider keys cannot be decrypted | Restore the original `MODEL_ENCRYPTION_KEY` or the corresponding `server_secrets` record. See [signing and encryption keys](#signing-and-encryption-keys). |
