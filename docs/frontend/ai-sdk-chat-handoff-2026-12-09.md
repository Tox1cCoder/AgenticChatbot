# AI SDK chat changelog and frontend handoff

December 9, 2026

## What changed

- **Automatic web research** shows a short progress sentence in the user’s language before the first web tool input. The answer takes its place in the same assistant bubble. History stores the answer without the progress sentence.
- **Reply only** is an optional per-message mode for plain chat. It disables tools and streams the answering model’s text as it arrives. Automatic remains the default and handles research, actions, and specialist routing.
- **Final text reconciliation** also applies to plain chat. A retry or final formatting pass can replace already streamed text with the saved answer.
- **Model picker** responses include documented reasoning levels for more OpenAI and Gemini models, including `xhigh` for Gemini 4 Neon and Hydrogen. Read the selected model’s descriptor from the API.

## Endpoints and request payloads

Use the existing authenticated server or sidecar origin. The direct API uses the existing bearer token. Streaming endpoints return `text/event-stream` with `x-vercel-ai-ui-message-stream: v1`.

| Endpoint | Request and integration change |
| --- | --- |
| `POST /api/chat/{conversationId}` | Preferred AI SDK chat endpoint. Add optional `responseMode`. Existing `messages` and rendering flags still work. |
| `POST /ai/chat/{conversationId}` | Alias with the same payload and stream behavior. |
| `POST /ai/resume-interrupt` | Approval resume. Send `threadId`, `conversationId`, `interruptId`, `decisions`, and the applicable rendering flags. The original turn supplies its response mode. |
| `POST /ai/continue` | Continue a paused generation. Send `conversationId`, `generationId`, `continuationId`, `expectedVersion`, `idempotencyKey`, and the applicable rendering flags. The original turn supplies its response mode. |
| `GET /ai/conversations/{conversationId}/messages` | Read `data.messages` as AI SDK `UIMessage` history. Send the same rich rendering flags as query parameters when enabled. Example `?page=1&limit=25&inlineRichResponseV1=true`. |
| `POST /messages/stop` | Existing JSON stop endpoint. Send `conversationId`, `generationId`, `expectedVersion`, and `idempotencyKey`. On HTTP `202`, read `GET /messages/generations/{generationId}?conversation_id={conversationId}` until the server confirms the outcome. |
| `GET /model-config/options` | Existing model catalog with enriched `reasoningControl` descriptors and saved `agentConfig`. |
| `PATCH /model-config` | Existing per-agent model settings endpoint. Send the selected provider-native `reasoningEffort`, or `null` to restore Provider default. |

### Chat request

Send the usual UI message list with the new user message in `parts`. Existing custom transports may supply a latest `message` instead.

```json
{
  "messages": [
    {
      "id": "client-user-1",
      "role": "user",
      "parts": [{ "type": "text", "text": "Tìm kiếm giá vàng" }]
    }
  ],
  "responseMode": "auto"
}
```

| Field | Values and behavior |
| --- | --- |
| `responseMode` | Optional. `auto` or omitted uses Automatic. `answer_only` selects Reply only. |
| `streamWebAnswerV1` | Optional, defaults to `false`. Set to `true` to receive grounded web drafts as SDK text deltas. The initial progress sentence arrives with either setting. |
| `inlineRichResponseV1` | Existing opt-in for inline rich items. |
| `answerVisualsV1`, `sourceFiguresV1` | Existing opt-ins for inline visuals and composed figures. Each requires `inlineRichResponseV1`. |

If Reply only is unavailable because the turn requires research or specialist routing, the stream emits `data-stream-error` with `errorCode: "response_mode_conflict"` and `statusCode: 409`, followed by the standard `error` part and an error finish. The HTTP response has already opened as SSE, so read the stream part to detect this conflict. Let the user switch to Automatic. The rejected user message remains in history. For an invalid mode value, the direct server returns HTTP `422` before opening a stream. The sidecar can forward that validation failure as a stream error with `statusCode: 422`.

### Resume and Continue requests

Use the approval identifiers returned by `data-interrupt`. Its `data.threadId` becomes `threadId`, and its `data.interrupt.interrupt_id` becomes `interruptId`. Send the original `conversationId` and the decision for each approved or rejected `toolCallId`. For Continue, read `generation_id`, `continuation_id`, and `version` from `data-generation` with `phase: "continuation_available"` and send them as `generationId`, `continuationId`, and `expectedVersion`. Use a fresh `idempotencyKey` for each user action and reuse it on a transport retry of that action. Carry `streamWebAnswerV1` and the rich rendering flags on these requests if the UI enabled them on chat.

## Render progress and replace it in the same bubble

Keep a temporary overlay scoped to the current request and the assistant `messageId` from `start`. Create the assistant bubble when the progress overlay arrives, even when it has no SDK text yet. Keep tool and source parts in their existing UI.

For “Tìm kiếm giá vàng”, the following excerpt shows the sequence. It omits lifecycle and source frames and uses placeholder final text.

```text
data: {"type":"start","messageId":"m-1"}
data: {"type":"start-step"}
data: {"type":"text-start","id":"t-1"}
data: {"type":"data-answer-preview","data":{"operation":"replace","text":"Tôi sẽ tìm giá vàng và đối chiếu thông tin từ các nguồn."},"transient":true}
data: {"type":"tool-input-start","toolCallId":"w-1","toolName":"web_search"}
data: {"type":"tool-input-available","toolCallId":"w-1","toolName":"web_search","input":{"query":"giá vàng hôm nay"}}
data: {"type":"tool-output-available","toolCallId":"w-1","output":{"sources":[{"source_id":"S1","url":"https://example.com/sample"}]}}
data: {"type":"data-answer-preview","data":{"operation":"clear"},"transient":true}
data: {"type":"text-delta","id":"t-1","delta":"…nội dung tổng hợp và nguồn…"}
data: {"type":"text-end","id":"t-1"}
data: {"type":"finish-step"}
data: {"type":"finish"}
data: [DONE]
```

| Part | UI handling |
| --- | --- |
| `data-answer-preview` `{ operation, text? }` | Handle in `useChat({ onData })`. `replace` sets the overlay, `append` extends it, and `clear` removes it. The same event carries research progress and later drafts. No flag or separate event is needed to display progress. |
| `text-delta` `{ id, delta }` | Append through the SDK normally. Render SDK text when the overlay clears. With `streamWebAnswerV1: true`, early text may be a grounded draft. |
| `data-answer-reconcile` `{ messageId, content }` | Replace that assistant message’s visible text with `content` and clear the overlay. An empty `content` explicitly clears prior text. Support this in both modes. The server sends it when reconciliation is needed. |
| `data-stream-error` `{ statusCode?, errorCode? }` and `error` `{ errorText }` | Read the code from the custom part and the display message from `error`. Clear temporary text on failure and recover from history and generation status. |
| `data-generation` | Keep the generation snapshot for Stop and Continue. Opening a new chat request creates a new turn. Use `/ai/resume-interrupt` or `/ai/continue` for the existing turn where applicable. |

The display precedence is `reconciledContent ?? previewText ?? sdkText`. Use a null check so an empty reconciled string still clears the bubble. Ignore events for an older request after the user starts another turn. Save and copy the reconciled answer when present. If a stream ends before its outcome, reload history and generation status. The SSE keepalive is a `: keepalive` comment.

## Populate and save reasoning levels

Read `data.providers[].models[]` from `GET /model-config/options`. The relevant fragment for Gemini 4 Neon is:

```json
{
  "id": "gemini-4-neon",
  "providerType": "gemini",
  "supportsReasoning": true,
  "reasoningControl": {
    "supported": true,
    "parameterName": "thinking_level",
    "displayLabel": "Thinking level",
    "levels": ["low", "medium", "high", "xhigh"],
    "defaultLevel": "high",
    "source": "official_registry"
  }
}
```

Offer Provider default (`null`) and the exact entries in `reasoningControl.levels`. Use `displayLabel` for the control. Read the saved value from `data.agentConfig[agentKey].reasoningEffort`. An empty level list means the selector has only Provider default. `defaultLevel` describes the provider’s default. Persist the selection through model settings for `chat`, `rag`, `search`, or `planning`.

```json
{
  "chat": {
    "provider": "gemini",
    "model": "gemini-4-neon",
    "reasoningEffort": "xhigh"
  }
}
```

Send `{ "chat": { "reasoningEffort": null } }` to clear the selection. Omitting the field leaves the saved setting in place. An unsupported value returns HTTP `400`.

## Frontend acceptance checks

Backend wire fixtures passed with the `ai@6.0.0` parser for direct and sidecar responses. Run these checks in the frontend’s own UI.

1. Submit “Tìm kiếm giá vàng” in Automatic. A Vietnamese progress line appears before the first web tool card. The answer takes over that bubble. The line stays out of the saved answer, copy, and reload.
2. Repeat with `streamWebAnswerV1: true`. Any grounded draft appears after research, and the reconciled text matches history.
3. Send a plain explanation in Reply only and confirm that text arrives progressively. Send a required research prompt in the same mode and confirm the typed conflict clears the busy state.
4. Stop or interrupt a turn during research. Confirm that the temporary line disappears when the stream settles and that resuming uses the original turn.
5. Select a model with a documented level such as Gemini 4 Neon. Confirm that `xhigh` is selectable, saves through `PATCH /model-config`, and can be cleared with `null`.

Further details are in the [answer streaming contract](answer-streaming.md), [AI SDK event catalog](../../plans/AI_SDK_FE_CONTRACT.md), and [reasoning settings contract](../../plans/REASONING_LEVEL_FE_CONTRACT.md).
