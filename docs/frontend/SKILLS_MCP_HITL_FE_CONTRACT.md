# Skills, MCP Servers, and HITL Settings — Frontend Contract

Companion to [AI_SDK_FE_CONTRACT.md](AI_SDK_FE_CONTRACT.md), which owns the
chat stream, interrupts-during-chat, and message history. This document owns
the management surfaces: skills, MCP servers, and HITL approval settings.

## The Two Backends

The FE talks to exactly two HTTP surfaces. Knowing which one owns a resource
answers most questions in this document.

| Surface | Base | Owns |
|---|---|---|
| **Device sidecar** (local `client_backend`) | the FE's local sidecar URL | Skills (install, readiness, secrets, toggle), device-local MCP servers, auth/local session, chat proxying |
| **Canonical server** (via sidecar proxy or direct) | server URL | Conversations, chat stream, HITL settings, server-side MCP servers, device registry |

Rules that follow from this split:

- **Skills are device-local.** A skill exists only on the device whose sidecar
  installed or scanned it. There is **no** canonical endpoint that lists skill
  bundles across devices. Two machines each see only their own `GET /skills`.
- The sidecar **proxies** selected canonical routes (`/hitl/settings`,
  `/hitl/interrupts/{id}`, `/providers`, `/model-config`, `/users/{id}`) so the
  FE can use one base URL. Proxied responses are byte-identical to the
  canonical response; query parameters pass through unchanged.
- The canonical server knows each device's **catalog** (tool/skill names and
  descriptions synced by that device's sidecar) but never bundle contents,
  secrets, or file paths.

## Response Envelopes

Both backends use the same envelope:

```json
{ "success": true, "code": "OPTIONAL_ERROR_CODE", "message": "...", "data": {}, "error": null }
```

| Rule | Detail |
|---|---|
| `success` / `message` / `data` / `error` | Always present. |
| `code` | Canonical server only, and only when a stable machine-readable code exists (errors). Absent otherwise — never `null` on the wire from the canonical server; the sidecar never sends it. |
| Casing | `data` payload keys are camelCase on FE-facing endpoints (`masterEnabled`, `scopeValue`, `totalCount`, `sourceHash`). Snake-case request equivalents are accepted where documented. |
| Sidecar install/setup errors | HTTP 4xx with `detail: {"code": "<SKILL_*>", "message": "..."}` (FastAPI detail object), not the envelope. Codes are listed in [docs/skill-runtime.md](../skill-runtime.md#errors). |

Endpoints that are **not** FE-facing (sidecar↔server protocol; do not build UI
on them): `POST /client-devices/register`, `POST /client-devices/heartbeat`,
`PUT /client-devices/{id}/tool-catalog`, `PUT /client-devices/{id}/skill-catalog`,
`WS /device-runtime/...`.

## Skills (Device Sidecar)

All routes require the sidecar local session (`Authorization: Bearer
<localSessionToken>` from the sidecar login response).

Browser ZIP installation has its own dedicated document:
[`SKILL_INSTALLATION_FE_CONTRACT.md`](SKILL_INSTALLATION_FE_CONTRACT.md) covers the
upload/operation lifecycle, guarded updates, the full error-code table, polling
policy, and catalog cache rules. The path-based `install` routes below remain for
local tooling; a browser has no trustworthy filesystem path to send.

| Endpoint | Purpose |
|---|---|
| `GET /skills` | List this device's skills with readiness. |
| `GET /skills/{name}` | One skill, including its `content` (SKILL.md body). |
| `PATCH /skills/{name}/toggle?enabled=` | Enable/disable a skill on this device. |
| `POST /skills/reload` | Rescan configured skill roots. |
| `POST /skills/install/preview` | Inspect a bundle without copying/executing. Returns `sourceHash`. |
| `POST /skills/install` | Install a bundle (`sourcePath`, optional `expectedSourceHash`, `approveSetup`). |
| `POST /skills/{name}/setup` | Prepare the Python runtime. Requires `approveSetup: true` + exact `expectedSourceHash`. |
| `POST /skills/uninstall` | Remove an installed bundle. |
| `GET /skills/installed` | Installed bundles (device-local paths included). |
| `POST /skills/uploads` | Upload one skill ZIP for validation and preview. |
| `DELETE /skills/uploads/{uploadId}` | Discard a staged upload. |
| `POST /skills/uploads/{uploadId}/install` | Start a new install or guarded update. |
| `GET /skills/installations/{operationId}` | Poll installation state. |
| `DELETE /skills/installations/{operationId}` | Cancel before the commit boundary. |
| `POST /skills/{name}/secrets` | Bind a secret. Body `{"name": "ENV_NAME", "value": "..."}`. |
| `GET /skills/{name}/secrets` | Configured secret **names** only. |
| `DELETE /skills/{name}/secrets/{secretName}` | Remove one binding. |

### Skill summary shape

`GET /skills` → `data`:

```json
{
  "skills": [
    {
      "name": "cli-anything-google-calendar",
      "description": "…",
      "enabled": true,
      "folderPath": "C:\\…\\skills\\installed",
      "sourceHash": "abc…64 hex chars",
      "commandCapable": true,
      "runtimeStatus": "ready",
      "setupStatus": "not_applicable"
    }
  ],
  "totalCount": 1,
  "enabledCount": 1
}
```

| Field | Rules |
|---|---|
| `runtimeStatus` | `ready`, `not_ready`, or `instruction_only`. Only `ready` skills publish a command tool. |
| `setupStatus` | `not_applicable`, `ready`, `setup_required`, `failed`, or `stale`. Drive the "Set up" button from `setup_required` / `stale`. |
| `commandCapable` | Convenience: `runtimeStatus === "ready"`. |
| `sourceHash` | Echo as `expectedSourceHash` on `POST /skills/{name}/setup`. |
| `folderPath` | Device-local path. Display only; never send to the canonical server. |

`GET /skills/{name}` adds `content` (the SKILL.md body).

### Secrets

- Values are **write-only**: stored encrypted, injected into the skill's child
  process as environment variables at execution, redacted from command output,
  and never returned by any endpoint. `GET` returns names only:
  `{"secrets": [{"name": "GOOGLE_CALENDAR_ACCESS_TOKEN", "configured": true}]}`.
- The store strips surrounding whitespace on save and rejects blank values
  with HTTP 400 (`secret value must not be empty or whitespace-only`).
- Secret names must be valid environment-variable identifiers
  (`[A-Za-z_][A-Za-z0-9_]*`); anything else is HTTP 400.
- Secrets are **per skill, per device, per user profile**. Configuring a
  secret on one machine does nothing on another machine.
- UX guidance: never render a secret value after submission; treat an expired
  upstream credential (e.g. an OAuth 401 in a skill's command error) as
  "reconfigure this secret", not as a runtime failure.

### How skills reach the chat

FE does not call skill commands directly. The flow is: the sidecar syncs a
per-device catalog → the chat turn (with the request's `deviceId`) binds that
device's tools → the model calls `activate_skill`, then the published command
tool (`client__skill_<name>__run_skill_command`). Approval is gated through
the HITL interrupt flow in the AI SDK contract. A chat turn without a
`deviceId` binds **no** client tools or skills.

## MCP Servers

Two independent inventories with the same route shapes:

| Inventory | Base | Visibility |
|---|---|---|
| Server-side MCP | canonical `/mcp/*` | Shared by every client of the account/server. |
| Device-local MCP | sidecar `/mcp/*` | This device only; reaches chat via the device catalog like skills. |

Routes (both): `GET /servers`, `GET /servers/{name}`, `POST /servers`,
`POST /servers/from-url`, `DELETE /servers/{name}`,
`PATCH /servers/{name}/toggle?enabled=`, `GET /tools?serverName=`,
`GET /tools/{toolName}`, `POST /tools/{toolName}/execute`. The sidecar
inventory also has `GET /sandbox` and `PUT /sandbox` (Sandbox mode, below).

`POST /tools/{toolName}/execute` runs only a tool known to read, else `403`. Sidecar tools
carry `readOnly` (what their server says) and `trustedRead` (it is also listed in the sidecar's
`CLIENT_TRUSTED_READ_TOOLS`). Only a tool with `trustedRead: true` runs, so a client can leave
the form out for the others. Arguments the tool's schema refuses are `422`. A failed call is
`success: false` with `errorCategory`: `tool_failure` when the tool itself reported it (its
answer is in `result`), otherwise how the call broke. `result` is the tool's content, or
`{"content": [...], "structuredContent": {...}}` when it also sent typed data.

`GET /mcp/servers` → `data`:

```json
{
  "servers": [
    { "name": "desktop_commander", "transport": "stdio", "enabled": true,
      "description": "…", "toolCount": 12, "running": true, "error": null,
      "config": {} }
  ],
  "totalCount": 1,
  "enabledCount": 1
}
```

`running` and `error` (both also on `GET /mcp/servers/{name}`) tell you whether
an **enabled** server actually started:

- `running: true` — the server is up. `toolCount` is live and `error` is `null`.
- `running: false` with a non-null `error` — enabled but not started, and
  `error` says why; render the reason rather than treating it as a crash. The
  common case is Desktop Commander under the sandbox: with
  `CLIENT_SANDBOX_MODE=workspace`, if this profile's sandbox account is not set up or
  the runtime cannot be prepared, Desktop Commander stays **off** — it never
  falls back to the user's full rights — and `error` explains what to do (for
  example, run `sandbox setup`). Show it as "off — <reason>".
- `enabled: false` — the operator disabled it; `running` is `false` and `error`
  is `null`.

### Sandbox mode (device-local switch)

The complete route, state, error, and cross-device behavior is in [Sandbox Frontend Contract](SANDBOX_FE_CONTRACT.md).

Desktop Commander can run either as the signed-in user or as an isolated
Windows account with write access granted to a managed workspace. Two routes on
the sidecar read and set this per device:

- `GET /mcp/sandbox` → `data`: `{ "mode": "off" | "workspace", "accountReady": bool }`
- `PUT /mcp/sandbox` with `{ "mode": "off" | "workspace" }` → same `data` shape.
  An unknown `mode` is HTTP 422. Setting it restarts Desktop Commander under the
  new identity, so its `running`/`toolCount` in `GET /mcp/servers` change on the
  next read; refetch the server list after a successful `PUT`.

`mode` is `workspace` when the sandbox is on. `accountReady` is `false` when the
profile's sandbox account has not been set up (`python -m client_backend sandbox
setup`); surface that as "sandbox on, but not set up" — with `workspace` and
`accountReady:false`, Desktop Commander stays **off** and its server row carries
the reason in `error`. The switch is per device and is not synced to the user's
other machines. `CLIENT_SANDBOX_MODE` remains the default when no device switch
has been set. The managed workspace's location and the account itself stay
operator-managed (env var and the `sandbox` CLI); the FE only reads and flips
`mode`.

`GET /mcp/tools` → `data`:

```json
{
  "tools": [
    { "name": "start_process", "description": "…", "argsSchema": {},
      "serverName": "desktop_commander" }
  ],
  "totalCount": 12,
  "serversCount": 1
}
```

In chat, client-side tools appear to the model as
`client__<server>__<tool>`; skills' command tools use the reserved server name
`skill_<skill-name-with-underscores>`. Those `skill_*` server names also
appear as HITL scope values (below).

## HITL Settings (Canonical, proxied by the sidecar)

Approval policy for tool execution. Editable rules belong to one authenticated
user **and one client device**. Global-tool policy is read-only and controlled
by server configuration.

| Endpoint | Purpose |
|---|---|
| `GET /hitl/settings` | Read this sidecar device's editable policy plus read-only global state. |
| `POST /hitl/settings` | Upsert rules: `{"items": [{"scopeType", "scopeValue", "toolOrigin", "requireApproval"}]}`. |
| `DELETE /hitl/settings?scopeType=&scopeValue=&toolOrigin=` | Remove one device rule. Snake-case params also accepted. |
| `GET /hitl/interrupts/{interruptId}` | Interrupt lifecycle — documented in the AI SDK contract. |

`GET /hitl/settings` through the sidecar → `data`:

```json
{
  "deviceId": "device-uuid",
  "masterEnabled": true,
  "globalTools": [],
  "servers": [
    { "scopeType": "server", "scopeValue": "desktop-commander",
      "toolOrigin": "client_mcp", "requireApproval": true }
  ],
  "tools": [
    { "scopeType": "tool",
      "scopeValue": "skill::cli-anything-google-calendar::run_skill_command",
      "toolOrigin": "client_skill", "requireApproval": true }
  ]
}
```

| Field | Rules |
|---|---|
| `deviceId` | Authoritative device cache boundary. It is stamped by the local sidecar and echoed by the server. |
| `masterEnabled` | Server-level HITL kill switch (read-only here). When false, no approvals are enforced regardless of rules. |
| `globalTools` | Server-configured always-require-approval tool names (read-only here). |
| `scopeType` | `server` (rule covers every tool of that server name) or `tool` (one tool; overrides its server rule). |
| `scopeValue` | Server scope: an MCP server name or a skill's `skill_<name>` catalog server name. Tool scope: a qualified id (`server::tool`, `skill::<name>::run_skill_command`) or bare tool name. |
| `toolOrigin` | Required rule provenance: `client_mcp` or `client_skill`. Other origins are not user-editable. |
| `requireApproval` | The explicit decision for that scope. |

FE behavior:

- Call settings routes through the local sidecar. The sidecar removes stale
  `deviceId`/`device_id` query values and stamps its registered device.
- Key query caches by response `deviceId`; discard a mismatched cached response.
- Skills remain in `tools` because HITL approves their executable tool calls.
  Group `toolOrigin: client_skill` entries under Skills in the UI.
- Send `toolOrigin` on every POST item and DELETE request. Upsert identity is
  `(deviceId, toolOrigin, scopeType, scopeValue)` for the authenticated user.
- Do not render edit controls for `masterEnabled` or `globalTools`.
- A blank machine correctly receives empty `servers` and `tools` arrays even
  when another machine owned by the same user has configured rules.
- Deployment resets legacy account-wide editable rules once because they have
  no reliable device owner. Clear legacy HITL query caches at the same time.
- Approval-at-runtime (the `data-interrupt` flow, decisions, resume) is owned
  by [AI_SDK_FE_CONTRACT.md](AI_SDK_FE_CONTRACT.md#human-in-the-loop).

## Cross-Device Semantics (read this before filing "leak" bugs)

| Data | Scope | Where another device sees it |
|---|---|---|
| Skill bundles, readiness, secrets | Device | Never. |
| Device tool/skill catalog | Device (synced to server per device) | Only its names/descriptions, and only in that device's own chat turns. |
| Editable HITL rules | User + device + origin | Never; another device receives only its own rules. |
| Global HITL policy | Server configuration | Read-only `masterEnabled` / `globalTools` on every device. |
| Custom agents and their saved tool/skill refs | **User (account-wide)** | Agent definitions everywhere; client tool refs bound to another device are skipped at run time and reported via `custom_agent_warnings`. |
| Conversations, messages | User | Everywhere. |

## Error Codes Quick Reference

| Code | Endpoint family | Meaning |
|---|---|---|
| `HITL_DEVICE_REQUIRED` | HITL settings | Sidecar device context is missing. |
| `HITL_DEVICE_NOT_FOUND` | HITL settings | Device is unknown or not owned by the authenticated user. |
| `HITL_DEVICE_RUNTIME_UNAVAILABLE` | POST /hitl/settings | Active device catalog is unavailable for validation. |
| `HITL_TOOL_ORIGIN_INVALID` | POST/DELETE /hitl/settings | Origin is not `client_mcp` or `client_skill`. |
| `HITL_TARGET_UNAVAILABLE` | POST /hitl/settings | Target is absent from the active device catalog. |
| `HITL_SCOPE_PARAMS_REQUIRED` | DELETE /hitl/settings | Missing `toolOrigin`, `scopeType`, or `scopeValue`. |
| `INTERRUPT_NOT_FOUND` | GET /hitl/interrupts/{id} | Unknown or foreign interrupt. |
| `SKILL_INSTALL_INVALID` | sidecar /skills | Bad bundle source/structure/hash (HTTP 400; 404 on uninstall). |
| `SKILL_INSTALL_CONFLICT` | sidecar /skills/install | Bundle already installed (HTTP 409). |
| `SKILL_SETUP_REQUIRED` / `SKILL_SETUP_FAILED` / `SKILL_RUNTIME_STALE` | sidecar /skills | Setup lifecycle; re-preview to obtain a fresh `sourceHash`. |
