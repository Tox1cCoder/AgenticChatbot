# Chatbot retest · Five concurrent users

**18 December 2026 · 11:38–11:47 Bangkok · Build `c9703a43` · Local development API**

**Recommendation — Hold release.** Three of the first five requests failed with the deployed model settings. All five returned text when a second process ran the same build with Gemini configured for routing and retrieval. One of those replies claimed to save a fact without writing it. Correct the deployment first, then verify the actions behind each answer.

## What changed for the five users

Each row compares the same opening prompt. Times run from submission to stream completion or failure. A 503 here was reported inside an HTTP 200 stream.

| User task | Existing settings | Temporary settings | Outcome with temporary settings |
|---|---:|---:|---|
| Vietnamese café arithmetic | 7.13 s | 6.77 s | Correctly answered 12 in one sentence. |
| Save workshop details and calculate groups | 503 in 1.12 s | 8.83 s | Calculated four groups. No memory write occurred. |
| Count books in a chat with uploads | 503 in 1.13 s | 5.98 s | Correctly answered 84. |
| Chart bike rentals | 14.00 s | 12.98 s | Saved bars of 8, 14 and 6. Total 28. |
| Research the first moon landing | 503 in 1.10 s | 13.43 s | Returned July 20, 1969, Armstrong and Aldrin, with a NASA link. |

The five calls with temporary settings overlapped for 5.98 seconds and finished in **13.43 seconds** overall. Sequential execution spanned 56.84 seconds. Conversation history and model output varied between runs. This sample cannot establish a load limit.

## Test results

| Check | Result |
|---|---|
| Automated suite | **8,384 passed, 0 failed, 15 skipped, 13 deselected** in 485.82 seconds on Python 3.13.7 and a disposable PostgreSQL database. |
| Existing configuration, 11 selected prompts | 4 replies, 6 routing failures and 1 expected Reply only conflict. |
| Temporary configuration, all 37 streaming prompts | 32 uninterrupted replies, 3 approval pauses, 1 expected conflict and 1 interrupted stream. All 32 matched saved text and recorded no routing fallback. |
| Latency for those 32 replies | Median first text **7.26 s** and median finish **9.59 s**. The longest reply took 33.87 s for planning. |
| Account separation | All five users could read their own chats. All five cross-account chat reads returned 403. Another account’s workbook returned 403 and image returned 404. |

The 11 selected prompts overlap with the 37-prompt replay. Approval decisions, native API requests, serial controls and diagnostic follow-ups are separate. A completed reply measures delivery. It does not confirm that a requested action took place.

### Deployment difference

The existing server pinned `ROUTER_PROVIDER=openai` while the test accounts had only Gemini available. It also selected the retired `gemini-3-pro-preview` retrieval model. The existing sidecar reported the earlier build `a2bc9ba1`.

The comparison used a separate API process and fresh development sidecar at `c9703a43`. These settings applied only to that process.

```dotenv
ROUTER_PROVIDER=gemini
ROUTER_MODEL=gemini-3.5-flash-lite
RAG_AGENT_MODEL=gemini-3.5-flash-lite
```

Treat these values as a record of what worked during the test. Before deployment, verify availability against the account’s catalog and restart both services on the intended build.

## Findings to address

### Live failures

1. **Unverified memory saves.** The combined save-and-calculate request missed the write in both concurrent and serial runs. A follow-up retrieved the fact from conversation history. Calling `remember_memory` explicitly worked. Keep the write tool available for mixed requests and confirm success only after a successful write. Verify recall in a fresh project chat with history search disabled.
2. **Stop still looks like a failure.** All three stops returned 200 and persisted `stopped` with reason `user_requested`. Each stream emitted `stream_incomplete`. In `app/services/message_service.py:2180` cancellation persists the partial and returns before the status event at line 2323. Test a real cancellation through the SDK adapter. A writable stream should receive the committed status once, while unexplained disconnections should still surface an error.
3. **Planning still fails grading.** Both new plans recorded `grader_error` because `criteria` was a string instead of a list. Use the existing `PlanningRubricEvaluation` schema in `app/ai/planning_rubric.py` for structured output. The outing prompt asked to mark tasks done and to simulate execution. Four tasks changed to completed. Repeat with an unambiguous “preview only, leave saved tasks unchanged” request before classifying this as a dry-run defect.
4. **Missing requested outputs.** The first fox image request produced a description. A follow-up delivered a JPEG. The two-flower comparison returned links without photos. The library answer used both documents but omitted per-file citations. Verify actual attachments and source references before reporting completion.

### Isolated code checks

These cases used test doubles. They identify risks without demonstrating an actual cross-account disclosure or external provider call.

| Risk | Evidence | Recommended regression check |
|---|---|---|
| Project memory becomes account-wide | A failed project lookup reached `create(project_id=None)` and reported success. `tests/test_user_memory_tools.py:138` currently expects that behavior. | In `app/ai/user_memory_tools.py:79–103` abort a scoped save on lookup failure. Assert zero writes. Preserve intentional global saves. |
| Provider switch retains the previous model | With an empty destination catalog, strict resolution paired OpenAI with a Gemini-only test model. | In `app/services/model_config_service.py:892–915` remove cross-provider reuse of the prior model. Reject an unresolved pair before calling the adapter. |

## Verified improvements

- **Custom agents** — Both previously rejected model choices saved and updated. The attached editor ran under its own agent ID and followed its format instruction.
- **Documents** — Flat and nested model overrides returned 201. Mixed shapes returned 422. The retired model produced a sanitized `503 model_unavailable` without saving an error as an answer. With temporary defaults, the library answer correctly calculated 11:00, yellow gate, ORBIT-627 and return to room 18 by 12:20. The workbook total was 45.
- **Memory deletion** — After an explicit save, deletion by full UUID succeeded. A fresh listing was empty. The repeated request left it empty.
- **Device tools** — Two approved Windows skill runs returned 47. Rejection cancelled without retry. All three decisions resolved. The WebSocket access log omitted the session query value.
- **Media and editing** — The delivered JPEG counted once in usage. A fresh chat identified the orange origami fox. The tulip image loaded and canvas revision 2 changed the menu to Saturday and lemon.

## Release checks

- [ ] Repeat all five opening prompts on the deployed defaults. Require correct outputs and an actual saved workshop memory.
- [ ] Reproduce both isolated edge cases with regression tests. Require no unintended global write or invalid provider/model pair.
- [ ] Verify a confirmed stop, valid rubric output and a preview that leaves task state unchanged.
- [ ] Check the files, citations, widget controls and saved partial response in Streamlit.

The live replay used Python 3.11.14. The suite excluded opt-in live-provider tests and skipped some server, image, archive and platform checks. Streamlit controls, PDF parsing, other live providers and real attendance actions were outside the replay. Temporary services, uploads and the test database were cleaned up. Synthetic accounts, conversations and usage records remain in development.

[Earlier comparison, original console excerpts and full prompt log](./chatbot-simulation-2026-12-18.md)
