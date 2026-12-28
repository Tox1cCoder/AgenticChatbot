# Background generations

A background generation answers a chat message without a connection to hold it.
The client sends the message, gets a job ID, and can close. The work runs on a
worker, and the answer is saved in the conversation.

Interactive chat and the AI SDK streams are unchanged and remain the default.
Background work is a separate, opt-in set of JSON routes. It streams no tokens.

All routes need the usual `Authorization: Bearer <jwt>` header. They are the same
on the server and on the local sidecar. Go through the sidecar when the work may
need tools on the user's computer: it adds the ID of its own device and replaces
any `deviceId` the client sends.

| Route | Purpose |
|---|---|
| `GET /messages/background/capabilities` | Whether new background work is taken. |
| `POST /messages/background` | Submit a message. |
| `GET /messages/background?conversation_id=…` | Recent jobs in a conversation, in any state. |
| `GET /messages/generations/{generationId}?conversation_id=…` | The current state of one job. |
| `POST /messages/background/{generationId}/resume` | Answer an approval request, or say a device is back. |
| `POST /messages/background/{generationId}/continue` | Go on with an answer that ran out of budget. |
| `POST /messages/stop` | Stop a job. |

Responses use the standard envelope: `success`, `message`, `data`, and `code` on
an error. The examples below show `data` unless they show the envelope.

## Is it available?

```http
GET /messages/background/capabilities
```

<!-- schema: BackgroundCapabilities -->
```json
{ "enabled": true }
```

Offer background work only when `enabled` is `true`. An older server answers with
a `404` or `422`; treat that as `false`. When `enabled` is `false`, new messages are
refused, but jobs already accepted keep running and can be read and controlled.

## Submit

```http
POST /messages/background
Content-Type: application/json
```

<!-- schema: BackgroundSubmit -->
```json
{
  "conversationId": "00000000-0000-4000-8000-000000000001",
  "content": "Review the uploaded report",
  "idempotencyKey": "send-6f0c1f0a-5a50-4d0e-9d58-3a1f5d6c2b11",
  "responseMode": "auto"
}
```

The body is that of `POST /messages/stream` plus `idempotencyKey` (8 to 160
characters). Make one key per message the user sends, and keep it until you know
what became of that message.

`202` means the message and the job are stored. It says nothing about the answer.

<!-- schema: BackgroundJobResponse -->
```json
{
  "generationId": "33333333-3333-4333-8333-333333333333",
  "logicalTurnId": "9d1f7c52-0d0b-4b7e-8d5a-0f6a6f4c1e20",
  "conversationId": "00000000-0000-4000-8000-000000000001",
  "status": "starting",
  "version": 1,
  "executionEpoch": 0,
  "continuationId": null,
  "continuationAvailable": false,
  "continuationBlockReason": null,
  "assistantMessageId": null,
  "terminalReason": null,
  "executionMode": "background",
  "phase": "queued",
  "updatedAt": "2026-12-28T10:00:00Z",
  "pendingAction": null,
  "statusUrl": "/messages/generations/33333333-3333-4333-8333-333333333333?conversation_id=00000000-0000-4000-8000-000000000001"
}
```

| Status | `code` | Meaning |
|---|---|---|
| `202` | | Accepted now, or accepted before under the same key. |
| `404` | `CONVERSATION_NOT_FOUND`, `ATTACHMENT_NOT_FOUND` | It does not exist or belongs to someone else. |
| `409` | `conversation_turn_conflict` | Another turn is running in this conversation. Nothing was stored. |
| `409` | `idempotency_key_conflict` | The key was used for a different message, device or option. |
| `422` | `INVALID_ATTACHMENT` or a validation error | The request cannot be used as it is. |
| `503` | `background_unavailable` | New background work is off. Nothing was stored. |

### When the reply is lost

A timeout, a dropped connection, or a `5xx` other than `background_unavailable`
does not say whether the message was accepted. Then:

1. Read `GET /messages/background` for the conversation.
2. Send the same body again with the **same key**. The server returns the job the
   first request created, or creates it now. It never creates two.
3. Do not make a new key unless the user sends a new message.

Two answers to that second request need care. `idempotency_key_conflict` means the
first request was accepted, because nobody else has the key; the sidecar's device
may have connected in between. `conversation_turn_conflict` may mean the first
request is still being stored, so ask again later.

Do not repeat `POST /messages/stream` or `POST /messages` this way. They carry no
key, and a repeat is a second message.

## Follow a job

```http
GET /messages/generations/{generationId}?conversation_id={conversationId}
```

The response has the shape shown above, without `statusUrl`. Read `phase`:

| `phase` | Meaning | Poll? |
|---|---|---|
| `queued` | Accepted. No worker holds it at the moment. | yes |
| `working` | A worker is running it. | yes |
| `waiting_for_approval` | A tool needs the user's decision. | no |
| `waiting_for_device` | A tool needs a device that is not connected. | no |
| `waiting_to_continue` | The budget ran out. The partial answer is saved. | no |
| `needs_review` | It ended, and a tool may have made a change that could not be confirmed. | no |
| `finished` | It ended. | no |

Start polling after 2 seconds and slow down to every 10. Treat a phase you do not
know as `working`. A failed poll changes nothing, so keep the last state.

`version` goes up with every change of state. Ignore a response with a lower
version than the one you have. A job can go from `queued` to `working` and back
without a new version, for example after a worker is lost.

When a job stops running, read the saved message by ID with
`GET /messages/{assistantMessageId}` and replace your copy. The same message holds a
pause, a partial answer and the final answer in turn, so key it by ID to show it
once.

`status` and `terminalReason` say how a `finished` job ended:

| `status` | `terminalReason` | Meaning |
|---|---|---|
| `completed` | `completed` | Answered. |
| `completed_partial` | `continued` | Answered, after one or more Continues. |
| `completed_partial` | `turn_budget_exhausted` | The whole budget was used. No Continue. |
| `completed_partial` | `stopped_partial` | Stopped while it was parked. |
| `stopped` | `stopped` | Stopped while it was running or queued. |
| `failed` | a code such as `approval_expired`, `deadline_exceeded` or `recovery_exhausted` | No answer. The saved message says so. |

### After a reload, or in another browser

```http
GET /messages/background?conversation_id={conversationId}&limit=20
```

<!-- schema: BackgroundJobPage -->
```json
{
  "items": [
    {
      "generationId": "33333333-3333-4333-8333-333333333333",
      "logicalTurnId": "9d1f7c52-0d0b-4b7e-8d5a-0f6a6f4c1e20",
      "conversationId": "00000000-0000-4000-8000-000000000001",
      "status": "running",
      "version": 2,
      "executionEpoch": 0,
      "executionMode": "background",
      "phase": "working",
      "statusUrl": "/messages/generations/33333333-3333-4333-8333-333333333333?conversation_id=00000000-0000-4000-8000-000000000001"
    }
  ],
  "nextBefore": null
}
```

Jobs come newest first, up to 100 at a time. Pass `nextBefore` as `before` for the
next page. Read this list whenever a conversation is opened: it needs nothing from
the client's own storage. What was streamed or generated before the reload is not
replayed. The saved message is the answer.

## Commands

Every command carries:

| Field | Value |
|---|---|
| `conversationId` | The job's conversation. |
| `expectedVersion` | The `version` the user was looking at. |
| `idempotencyKey` | One per command. A key made from the action, job ID and version is enough. |

A command is refused if the job has moved on since that version, so a decision
cannot land on a question the user did not see. After any refusal or lost reply,
read the job again and show its present state. Repeating a command with its key
returns the recorded result.

| Status | `code` | Meaning |
|---|---|---|
| `202` | | Accepted. The job is queued again. |
| `404` | `GENERATION_NOT_FOUND` | No such job for this user and conversation. |
| `409` | `stale_command` | The job has a newer version. |
| `409` | `illegal_transition` | The job is not waiting for this. |
| `409` | `continuation_unavailable` | There is nothing to continue, or the offer was used. |
| `409` | `conversation_moved_on` | Newer messages were added. The job can only be stopped. |
| `409` | `conversation_turn_conflict` | Another turn is running. Try again after it. |
| `409` | `idempotency_key_conflict` | The key was used for a different command. |
| `410` | `INTERRUPT_EXPIRED` | The approval request expired. The job has ended. |

The streaming routes (`/messages/resume-interrupt`, `/messages/continue` and their
`/ai/…` forms) refuse a background job with `background_control_required` and name
the route to use.

### Approve or reject

A job in `waiting_for_approval` says which request is open:

<!-- schema: PendingActionResponse -->
```json
{
  "kind": "approval",
  "interruptId": "b0f7a9c4d2e14f7f",
  "interruptIds": ["b0f7a9c4d2e14f7f"],
  "toolNames": ["send_email"],
  "deviceId": null,
  "expiresAt": "2026-12-29T10:00:00Z"
}
```

It never contains arguments. Show those from the saved message
(`assistantMessageId`), where `messageMetadata.interrupt.action_requests` lists each
call. Check that `messageMetadata.interrupt.interrupt_id` equals `interruptId` before
you ask the user. If they differ, your copy of the message is old, so read it again.

```http
POST /messages/background/{generationId}/resume
```

<!-- schema: BackgroundResumeRequest -->
```json
{
  "conversationId": "00000000-0000-4000-8000-000000000001",
  "interruptId": "b0f7a9c4d2e14f7f",
  "expectedVersion": 4,
  "idempotencyKey": "resume-33333333-3333-4333-8333-333333333333-4",
  "decisions": [{ "type": "approve", "toolCallId": "call_1" }]
}
```

Send one decision for every pending call, all together. To reject:

<!-- schema: BackgroundResumeRequest -->
```json
{
  "conversationId": "00000000-0000-4000-8000-000000000001",
  "interruptId": "b0f7a9c4d2e14f7f",
  "expectedVersion": 4,
  "idempotencyKey": "resume-33333333-3333-4333-8333-333333333333-4",
  "decisions": [{ "type": "reject", "toolCallId": "call_1" }]
}
```

`edit` with `args` works where the request allows it. A rejected call is not run,
and the job goes on without it.

An approval covers the call that was shown, on the connection it was shown for. If
the device or MCP server reconnected since, the job asks again.

### Bring a device back

`waiting_for_device` means that a tool needs the device in
`pendingAction.deviceId`. Start the sidecar on that device, then resume without
decisions:

<!-- schema: BackgroundResumeRequest -->
```json
{
  "conversationId": "00000000-0000-4000-8000-000000000001",
  "interruptId": "device:33333333-3333-4333-8333-333333333333",
  "expectedVersion": 3,
  "idempotencyKey": "resume-33333333-3333-4333-8333-333333333333-3"
}
```

This approves nothing. If the device is still away, the job waits again. If a
device drops while a tool on it may already be making a change, the job does not
wait for it. It ends in `needs_review`.

### Continue

`waiting_to_continue` comes with `continuationAvailable: true` and a
`continuationId` that works once:

```http
POST /messages/background/{generationId}/continue
```

<!-- schema: BackgroundContinueRequest -->
```json
{
  "conversationId": "00000000-0000-4000-8000-000000000001",
  "continuationId": "44444444-4444-4444-8444-444444444444",
  "expectedVersion": 5,
  "idempotencyKey": "continue-33333333-3333-4333-8333-333333333333-5"
}
```

### Stop

```http
POST /messages/stop
```

<!-- schema: StopGenerationRequest -->
```json
{
  "conversationId": "00000000-0000-4000-8000-000000000001",
  "generationId": "33333333-3333-4333-8333-333333333333",
  "expectedVersion": 2,
  "idempotencyKey": "stop-33333333-3333-4333-8333-333333333333-2"
}
```

`202` with `data.status` `stop_requested` means a worker still holds the job. Keep
polling until it has ended. `200` means it is over. Stop does not undo what a tool
has already done. If a write was on its way, the job has `status` `stopped` and
`phase` `needs_review`.

## Changes that may have happened

When a worker is lost or a connection drops during a call that writes, sends or
deletes something, the server cannot know whether the change was made. It does not
repeat the call. The job ends in `needs_review`, and the saved message lists the
tools under `messageMetadata.needs_review`:

```json
[{ "tool": "send_email", "started_at": "2026-12-28T10:02:11+00:00" }]
```

Tell the user to check the result before they ask for it again. Do not offer
Continue or an automatic retry.
