# Chatbot fixes and live retest · 22 December 2026

**Five concurrent users passed on the restarted API.** All five streams completed in 11.73 seconds and overlapped for 7.56 seconds. Each answer matched saved history. The API and device client remain running in the background on ports 8000 and 8100. The main remaining concern is arithmetic reliability.

## Results

| Opening request on port 8000 | Finish | Verified outcome |
|---|---:|---|
| Café arithmetic in Vietnamese | 7.56 s | 12 remaining |
| Save workshop details and calculate groups | 9.13 s | Four groups. A fresh project chat recalled Saffron-392 and 16 seats. Deletion left the list empty. |
| Count books in a conversation with uploads | 8.08 s | Just 84 |
| Rental chart | 8.74 s | 8, 14 and 6, total 28. One successful chart call. |
| Moon landing research | 11.72 s | July 20, 1969, Armstrong and Aldrin, with a NASA link |

The [37 original prompts](./chatbot-simulation-2026-12-18.md#prompt-log) were replayed on isolated local processes during development. The second replay produced **32 complete replies, three approval pauses, one intentional Stop and one expected Reply only conflict**. All 32 matched saved text with zero degraded routes. Median first text was 6.63 s and median finish was 9.94 s. The five-user run above and focused follow-ups were separate checks after fixes.

| Feature | Evidence |
|---|---|
| Stop and planning | One stopped event, 77 characters saved, partial visible in Streamlit. Rubric satisfied. An explicit preview left four tasks pending. The later request to mark tasks done completed all four. |
| Documents | Cold-start library response cited both files for all four claims. PDF returned room 81, level 3 and OPAL-901 with page 1. Workbook search returned scoped evidence after the ORM fix. |
| Images and editing | First request delivered a 1024 × 1024 JPEG, counted once. Vision identified the origami fox. Both labeled flower photos and the tulip downloaded. Canvas revision 2 contained Saturday and lemon. |
| Client actions | Two approved commands returned 47. Rejection cancelled without retry. All decisions resolved. The generated widget passed plus, minus and reset in an offline browser. Nine final Streamlit history views rendered without an app error. |
| Access and overrides | All five cross-account reads returned 403. The workbook returned 403 and the image 404. Two custom agents saved and updated. The attached editor ran under its own ID. Flat and nested overrides returned 201, mixed shape 422. |

## Filtered server and client output

| Signal observed | Change and retest |
|---|---|
| HTTP 200 with `503 routing_provider_unavailable` | Removed the local OpenAI pin and changed local retrieval to `gemini-3.5-flash-lite`. Restarted the parent API process. Five successful requests with no model overrides. Model recommendations now follow deployment settings. Strict switches reject missing destination models. |
| `answer_without_evidence` and zero IDs | Read and search now share evidence assembly and turn-wide IDs. Retrieval loads missing provider limits before budgeting. Streamlit renders records, filenames and single-page references. |
| `TypeError: 'MetaData' object is not iterable` | The workbook search had read SQLAlchemy schema metadata. It now reads chunk data. A new workbook returned two search records and no tool error. Historical failures remain visible in old messages. |
| Four fixed-sampling warnings and chart validation retries | Both Gemini setup paths use the adapter’s sampling rule. The chart schema explains how to attribute user-supplied numbers. Neither warning recurred in the deployed opening run. |
| Repeated client connection tracebacks and duplicate startup warnings | Transient retries log once per outage type. Login waits once for the handshake. Port 8100 reached healthy, loaded citations and streamed 84. Signing out restored the original disconnected state, reported as degraded. |
| Intentional negative checks | The replay caught `409 response_mode_conflict` inside HTTP 200. The restarted client rejected an unauthenticated status probe with 401. No unexpected errors appeared in the restarted services’ captured output. |

## Limits and follow-up

- **Arithmetic remains model-dependent.** One workbook answer correctly listed 35 and 40 but summed them to 85. After the prompt change, two checks returned 75. Tool discovery found no calculator and the deployed response used document search alone. For guaranteed totals, expose the existing calculator to retrieval and validate computed results before publication.
- The full suite passed **8,407 tests** with 15 skipped and 13 deselected in 467.10 s on disposable PostgreSQL. The final focused run passed **421** with 3 skips and 2 warnings. The counts overlap. Some focused Windows runs printed an access-violation diagnostic while importing PyArrow 24. The full run and live services did not emit it. The live environment uses the pinned PyArrow 22. Skips include opt-in provider/server checks and platform-dependent filesystem tests.
- Live calls used Gemini. Other providers were tested with doubles. Five users establish functional overlap only. The device commands used a print-only test skill.

Six uploads, 74 chats, two custom agents, the project, the temporary skill and its approval rule were removed through the app. Synthetic accounts, usage records and soft-deleted data may remain. Background logs use the prefix `.codex_logs/restart-20261222-101557-` with separate API and client output and error files.
