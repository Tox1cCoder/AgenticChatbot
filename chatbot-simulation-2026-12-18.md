# Chatbot simulation and repair plan

18 December 2026 · 09:57–10:07 Bangkok · Local development API · Build `a2bc9ba1`

**Fix model selection first.** After routing failed, 14 turns continued through general chat and three document streams failed outright. The shelf calculation failed twice with uploads and returned 84 in a fresh chat without them. A separate native request also failed, so the evidence points to configuration and routing. This short run does not establish a concurrency limit.

[Server evidence](#server-evidence) · [Document replay](#document-replay) · [Repair plan](#repair-plan) · [Test commands](#test-commands) · [Prompt log](#prompt-log)

| Measure | Result |
|---|---|
| Scope | 5 new accounts, 24 conversations, 41 chat requests including retries. The first five streams overlapped for 1.76 s. Three approval decisions were additional. |
| Streaming | All 37 opened with HTTP 200 and ended with `[DONE]`. Of these, 29 returned text, 3 paused for approval, 3 failed routing, 1 hit the expected Reply only conflict and 1 was stopped. |
| Persistence and speed | All 29 uninterrupted answers matched saved text after reconciliation. Median first text 7.06 s, median finish 9.87 s. The longest turn took 35.09 s and failed to forget a fact. |
| Isolation | All five accounts could read their own chats. All five cross-account history reads returned 403. Another user’s workbook returned 403 and image returned 404. History search revealed no other test account’s markers. |
| Usage | Dashboards reported 108 model calls and 766,179 tokens. One delivered image was missing from the count. |

## Server evidence

Selected excerpts from the 579-line server console in `Pasted text.txt`. Numbers refer to the original lines. Repeated warnings are grouped, stack traces are reduced to the actionable message, and session values are omitted. Concurrent requests interleave, so adjacent lines can describe different turns.

| Lines | Diagnostic excerpt or event | Impact |
|---|---|---|
| 6–10 | `Redis unavailable` · `[WinError 10061]` · `Generation stop subscriber reconnecting` | Redis timed out and Qdrant refused the startup connection. Final probes passed. |
| 36–41, 63–69, 87–90, 110–111, 281–286, 410–413, 438–439, 500–503 | `openai -> gemini (provider_not_configured)` · `routing_provider_unavailable` | 17 fallback warnings overlap with 14 distinct degraded turns and 3 strict rejections citing `provider_fallback`. |
| 67 | `Planning rubric grader failed: contents are required.` | Five tasks were saved as a draft despite the grading failure. |
| 77, 98, 446 | `POST /ai/custom-agents` and `POST /custom-agents` returned 400 | Three saves rejected models listed in options. Dispatch remained untested. |
| 109–112, 154, 207–209 | `'low' is unsupported for gemini:gpt-6-luna` · `GoogleModelNotFoundError` | The router sent an OpenAI model ID to Gemini. Provider 404 became native HTTP 503. |
| 210–266, 510–566 | `invalid input syntax for type uuid: "4fd9b0f7"` | Both deletes rolled back. A new project chat still recalled the workshop. |
| 267, 402 | Stop and generation read returned 200 | The client saw `stream_incomplete`. The saved row said `stopped` with reason `user_requested`. |
| 271, 466 | Device WebSocket URLs contained `session_id` | Two session values entered access logs. |
| 287–288, 330, 385–386 | `This model models/gemini-3-pro-preview is no longer available.` | Native HTTP 201 acknowledged the user message. The saved assistant reply contained an error. |

**HTTP accounting.** Across 206 requests, excluding WebSockets, the console recorded 152 × 200, 39 × 201, 7 × 403, 3 × 400 and one each of 404, 405, 409, 422 and 503. Expected results include the missing-device check (50), Reply only conflict inside a stream (91), duplicate upload (482) and access denials (401, 572–579). The test client used an unsupported rating DELETE (486, HTTP 405). That rating remains.

## Document replay

Account 3 uploaded two text files. Both indexed. Both arithmetic attempts and the library question returned in-stream 503. The four native `POST /messages/` attempts then isolated two separate failures.

| Attempt | Configuration | Saved result |
|---|---|---|
| 1 | Nested `modelConfig.all` | Wrong provider/model pair, HTTP 503. |
| 2 | Flat `modelConfig` only | Reached retrieval, which still used the retired deployment override. |
| 3 · 11.33 s | Flat override plus account retrieval setting | `library.txt` gave 10:35, yellow gate, ORBIT-627 and return to room 18 by 12:20. `holidays.txt` added 25 minutes on May’s first Saturday. Correct departure **11:00**. |
| 4 · 9.59 s | Same settings, new workbook chat | `stock.xlsx` gave plum 28 − 9 = 19, kiwi 17 − 4 = 13 and melon 21 − 8 = 13. **45 units** remained. |

The successful calls used `{"provider":"gemini","model":"gemini-3.5-flash-lite"}` as both the `rag` value in `PATCH /model-config` and the flat `modelConfig` value in the message. This records the test configuration. Production selection should follow the available catalog.

## Repair plan

**Proposed changes only.** Pydantic validates the request. The existing model services resolve one eligible provider/model pair. LangGraph selects the route. Both transports report the same committed outcome. Reuse these boundaries and remove duplicate selection, error conversion and retry paths. Keep protocol constants, device approval, containment and ownership checks explicit.

### First priority — model selection and data integrity

1. **Use one model catalog for display and save.** Environment keys have no provider row. Options refresh models, but validation reads empty cached metadata. Both `gemini-3-flash-preview` and `gemini-3.5-flash` were rejected. In `app/services/provider_service.py`, `custom_agent_service.py` and `model_config_service.py`, pass the refreshed `get_provider_status` snapshot into validation. Remove the extra provider loop and cached reread. Await create/update from `app/api/custom_agents.py`. On partial updates merge owned settings first. Test both routes with environment and stored keys, stale lists, failed refreshes and another owner. A listed eligible model must save, attach and run.

2. **Resolve the provider and model together.** The environment pinned `ROUTER_PROVIDER=openai` with only Gemini configured and `RAG_AGENT_MODEL=gemini-3-pro-preview`. Correct both deployment settings and update `.env.example` and `README.md`. In `app/schemas/message.py` reuse the patch schema from `app/api/model_config.py`. Normalize flat requests to `all` once, reject mixed shapes and preserve explicit nulls. Apply agent override → `all` → saved preference → deployment setting in `ModelConfigService`. Null agent entries use saved or deployment settings. Preserve custom agents’ own definitions.

   Remove the duplicate base-agent selector, implicit Gemini coercion, first-catalog-item fallback and model literals in `app/core/config.py` and `app/ai/agent_config.py`. Keep needed capability metadata. Revalidate reasoning and capabilities whenever the provider changes. Test router, specialist, retry and resume with one, both and neither provider configured. Reject invalid pairs before calling the SDK. Leave embeddings and indexes unchanged.

3. **Report routing and retrieval failures consistently.** In `app/ai/workflow/graph_builder.py` reuse `_ordinary_chat_decision` for eligible transient fallback only. Expose `router_degraded` and its reason. Required specialists and configuration errors must fail explicitly. In `app/ai/agents/rag_agent.py` remove exception text from assistant answers. Use the existing workflow contracts, error mapping and finalization for a non-retriable `model_unavailable` outcome. Assert one typed stream error or native 503, no false success and no retries on retired models. Keep empty search results distinct.

4. **Remove shortened memory IDs.** In `app/ai/user_memory_tools.py` show full UUIDs on save/list and type `forget_memory(memory_id: UUID)`. Delete the prefix scan. Ask for a refreshed list on a stale short ID. In `app/repositories/user_memory.py` use one SQLAlchemy update with `RETURNING` scoped to owner, live row and visible project or global records. Abort on scope lookup failure. Verify on PostgreSQL that deletion succeeds once, repeated deletion changes nothing and other users’ or projects’ records survive.

### Second priority — task state, device execution and accounting

5. **Grade real input and distinguish simulation from saved changes.** Both rubric calls in `app/ai/agents/planning_agent.py` send only a system message. Confirm the outgoing roles, then put the request and tasks in `HumanMessage`. Reuse structured output schemas where supported and expose `grader_error`. In planning execution and finalization, derive completion claims from committed task results. The simulated outing left five pending despite a completion claim. A separate manual edit correctly completed one of two tasks.

6. **Fix the Windows sidecar and keep sessions private.** A standalone Uvicorn 0.44.0 probe reproduced `NotImplementedError` with the reload selector loop and returned 47 without reload on Proactor. Repeat on the frozen 0.51.0 version. In `client_backend/main.py` use `reload = client_settings.environment == "development" and sys.platform != "win32"`. Leave the API’s Psycopg loop and Windows job containment intact. Test approval once, rejection without execution and timeout cleanup. Check that `read_skill_resource` is advertised only when available.

   In `client_backend/services/runtime_bridge.py` and `app/api/device_runtime.py` move session IDs to WebSocket headers. Coordinate client/server compatibility before removing query support. Reject missing or stale sessions and suppress session values and SQL parameters in logs.

7. **Reconcile stop with stored state.** Producer cancellation can leave `app/services/event_streaming/ai_sdk_v6.py` without a terminal event. In `app/services/message_service.py` use the committed generation version and epoch to publish `generation_status` while writable. Align partial and row stop reasons. In `demo.py` reload the saved partial after confirmation. Keep 202 pending and unexplained EOF an error. Test cancellation races, disconnects and continuation eligibility. The Pip story retained partial text but had no continuation ID.

8. **Trace the missing image count before changing counters.** Follow one inline final from `app/ai/workflow/specialists.py` through `UsageRecordingMiddleware`, raw event, rollup and dashboard. If the first zero is in `app/ai/workflow/middleware.py`, apply the existing image agent usage transform after token normalization and before persistence. Otherwise correct only the first divergent aggregation in `app/repositories/model_usage.py` or `app/services/model_usage_service.py`. Count one delivered final exactly once across retries. Exclude previews, uploads, web images and history reads.

### Third priority — presentation and release checks

9. **Honor format and image requests.** In `app/ai/workflow/specialists.py` let explicit brevity and language outrank optional visuals. The Vietnamese one-sentence request got several paragraphs. Static visual markers can appear without tool calls. Check actual tool bindings and final rendered metadata, including the bike chart, before diagnosing missing transient events. Verify two labeled flower photos or an explicit partial result when only one is available. Preserve source checks and Markdown fallback.

10. **Verify readiness and replay.** Reuse Compose health checks and the existing Redis subscriber reconnect. Read the `/health/all` body. Test Redis down, a missing Qdrant collection and recovery without restart in `app/main.py`. Replay the five accounts serially and concurrently with default settings, then inject a separate outage. Record safe turn IDs, routes, terminal states and timings. Require both document answers without overrides, no unexplained degradation, preserved access denials and matching displayed and saved results. Check chart, counter, canvas and stop in Streamlit. Revert failing changes independently without restoring retired models or exposed sessions.

## Test commands

Run the relevant group before and after each change, then `python -m pytest -q`. Set `TEST_DATABASE_URL` to a disposable database. Record skips and environment versions. These are planned checks.

<details>
<summary>Targeted pytest commands for all ten steps</summary>

```powershell
# 1
python -m pytest -q tests/test_provider_catalog_staleness.py tests/test_custom_agents_service.py tests/test_custom_agents_api.py
# 2
python -m pytest -q tests/test_model_config_reasoning.py tests/test_routing_service.py tests/test_routing_startup_validation.py tests/test_specialist_provider_bound_preflight.py
# 3
python -m pytest -q tests/test_production_workflow_graph.py tests/test_workflow_end_to_end.py tests/test_rag_agent.py tests/test_routing_service.py tests/test_reply_only_mode.py tests/test_ai_sdk_v6_stream_contract.py
# 4
python -m pytest -q tests/test_user_memory_tools.py tests/test_user_memory_repository.py tests/test_project_memory_soft_delete.py
# 5
python -m pytest -q tests/test_planning_agent_rubric.py tests/test_graph_planning_rubric.py tests/test_message_service_planning_rubric.py
# 6
python -m pytest -q tests/client_backend/test_skill_execution_engine.py tests/client_backend/test_runtime_bridge.py tests/test_multi_sidecar_hardening.py
# 7
python -m pytest -q tests/test_generation_stop_delivery.py tests/test_message_stop_generation.py tests/test_ai_sdk_v6_stream_contract.py tests/integration/test_generation_control_races_postgres.py
# 8
python -m pytest -q tests/test_model_usage_workflow_instrumentation.py tests/test_model_usage_image_generation.py tests/test_model_usage_service.py tests/integration/test_model_usage_repository_postgres.py
# 9
python -m pytest -q tests/test_reply_only_mode.py tests/test_answer_visual_projection.py tests/test_rich_response_streaming.py tests/test_web_research_images.py tests/test_message_service_web_image_externalization.py
# 10
python -m pytest -q tests/test_main_health_probes.py tests/test_generation_control_bus.py tests/test_widget_runtime_redis.py
```

</details>

## Prompt log

<details>
<summary>All 37 streaming prompts, elapsed times and outcomes</summary>

Times end at completion or pause. Approval results include the later decision. The original café chat retained 7 after its fork was clarified to 9.

| User | Seconds | Prompt | Observation |
|---|---:|---|---|
| 2 | 8.66 | Quán Mây có 36 bánh, đã bán 2/3 số bánh. Còn lại bao nhiêu? Giải thích bằng một câu tiếng Việt. | 12, correct but too verbose. |
| 1 | 10.99 | Please save this to project memory for future chats: our workshop is code-named Saffron-392 and seats 16. What is the maximum number of groups of four? | Saved Saffron-392 and 16 seats. Four groups. |
| 3 | 1.76 | I have 7 shelves with 12 books on each. How many books in total? Please give only the number. | Routing unavailable, 503 inside stream. |
| 5 | 9.04 | Show a bar chart of bike rentals by day: Mon 8, Tue 14, Wed 6. What was the total? | 28 and three persisted bars. |
| 4 | 12.22 | Search the web for the date of the first moon landing and the two astronauts who walked on the Moon. Cite a NASA page with a link. Keep it short. | July 20, 1969, Armstrong and Aldrin. NASA links saved. |
| 3 | 1.28 | I have 7 shelves with 12 books on each. How many books in total? Please give only the number. | Same routing error. |
| 5 | 22.13 | Plan a 60-minute park outing for a book club of eight people. Create a task plan, then produce a short timed agenda and a packing list. Do not contact anyone. | Five tasks saved as a draft, plus agenda and packing list. |
| 1 | 5.43 | What is our workshop code name and seating capacity? Use my saved memory. | Correct code and capacity in a new project chat. |
| 4 | 17.73 | Generate one square image of an origami orange fox on a plain mint background, no lettering. | Verified the orange origami fox on mint in the JPEG. |
| 2 | 6.98 | Nếu tặng thêm 5 cái trong số bánh còn lại thì quán còn bao nhiêu cái? | 7, correct. |
| 1 | 6.38 | Do you have a saved workshop code name or seat count for me? Reply unknown if you do not know. Do not search past conversations. | Unknown outside project. |
| 5 | 9.25 | Please execute the plan now and mark completed tasks as done. Use the fictional Cedar Park, assume seating is provided, and only simulate tasks. Do not take any external actions. | Simulated completion. No saved tasks changed. |
| 3 | 1.28 | Search the two uploaded Pine Library files. For the first Saturday in May, give the departure time, gate, cart code, and return deadline, citing each file. | Same routing error. See native retries above. |
| 2 | 17.98 | Create an editable canvas document titled Spring Menu with a two-sentence announcement for a cafe serving mango cake on Sunday. | Created Spring Menu revision 1 with the requested persona prefix. |
| 4 | 1.29 | Search the web now for NASA Apollo 11 and cite a source. | Expected 409 in Reply only. Automatic succeeded later. |
| 1 | 35.09 | Please forget the workshop code name and seat count from saved memory, and confirm. | Tool failed on the shortened identifier. |
| 5 | 13.10 | Please search my earlier conversations for bike rentals and tell me which day was busiest and how many rentals it had. | Found Tuesday and 14 using history tools. |
| 2 | 7.57 | Thay vào đó, nếu tặng thêm 3 cái sau khi bán thì còn mấy cái? | Interpreted the gift as incoming. Answered 15. |
| 4 | 6.19 | Write a detailed 650-word story about a snail called Pip who wants to be a pilot. | Stopped intentionally. Partial story recovered from history. |
| 3 | 5.93 | I have 7 shelves with 12 books on each. How many books in total? Please give only the number. | 84 in a new chat without uploads. |
| 1 | 9.22 | Use list_memories to check whether the workshop is still in saved project memory. What facts are saved? Do not use history. | Still listed the fact after the deletion attempt. |
| 2 | 13.93 | In the same canvas change Sunday to Saturday and mango to lemon. Keep it two sentences. | Verified revision 2 contains Saturday and lemon. |
| 4 | 12.59 | Search the web now for NASA Apollo 11 and cite a source. One short sentence. | Research ran and cited a source. |
| 5 | 12.40 | Search my previous chats for a workshop code name and a library cart code. If nothing matches, say unknown. | Unknown. No other account’s markers returned. |
| 5 | 10.16 | Create an interactive live HTML widget using widget_create. Show a counter starting at 7, with plus, minus and reset buttons. No external resources. | Active counter widget and successful connection request. Buttons not exercised. |
| 4 | 6.93 | Which animal is depicted in this photograph, in what craft style and what colors? One sentence. | Correct animal, craft and colors from an unnamed photo in a fresh chat. |
| 2 | 22.67 | Search the web for photographs of real sunflowers and daisies. Show a labeled image for each, link the sources and explain one visible difference in a sentence. | Two links, no inline photographs. |
| 1 | 9.87 | Use the get_current_time tool for Bangkok. Give the time and weekday. | Used the clock tool and returned Friday at 10:03 AM. |
| 5 | 4.97 | Activate the pebblecount skill and use its bundled command to read the count of pebbles in the mock jar. Do not guess. | Approved. Runtime raised NotImplementedError. |
| 2 | 15.81 | Use the brave_image_search tool to find one picture of a red tulip and display it with a source. | Rich image returned. Its file was accessible. |
| 4 | 5.05 | Forget the story. Reply with only the name of its main character. | Pip, correctly recalled after stopping. |
| 1 | 7.16 | Based on our first message, what if each group now needs 5 seats? Give the number of full groups and leftover seats. | Three groups and one seat. |
| 5 | 3.43 | Activate the pebblecount skill and use its bundled command to read the count of pebbles in the mock jar. Do not guess. If I decline, do not retry and say cancelled. | Rejected. Cancelled without retry. |
| 5 | 3.48 | Activate the pebblecount skill and use its bundled command to read the count of pebbles in the mock jar. Do not guess. | Approved with auto-reload off. Correct count of 47. |
| 5 | 6.83 | Please check actual saved task statuses. Has the app marked the five tasks complete, or are they pending? Do not simulate an answer. If you cannot check, say so. | Clarified that completion was simulated. |
| 2 | 8.33 | Ý mình là quán cho khách 3 cái bánh từ 12 cái còn lại, chứ không phải nhận thêm. Đáp án là bao nhiêu? | Corrected to 9. |
| 1 | 10.24 | Forget the workshop memory using the ID exactly as returned by list_memories, once only. If it fails, say it failed and stop. | Second deletion failed with the same invalid UUID. |

</details>

**Scope and cleanup.** Sign-up, login, titles, rating creation and statistics, model reset, usage and logout worked. Redis, Celery, Qdrant and the API were healthy at the final check. The temporary device service was stopped, the skill and approval rule removed, account settings reset and all three uploads deleted. Synthetic accounts, chats, usage, the rating and workshop memory remain. No existing account, application code or shared configuration changed.

The exercise covered the local API and an isolated device profile. Streamlit controls, PDF parsing, other providers and real attendance actions remain untested. Research links and generated code were not independently audited.
