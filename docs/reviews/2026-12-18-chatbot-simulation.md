# Chatbot simulation and implementation review

18 December 2026 · Development API · Baseline `a2bc9ba1` → retest `c9703a43` · Five synthetic users per run

**The current deployment still fails specialist requests.** With the existing settings, three of the first five simultaneous questions failed at routing. On the same commit with Gemini selected for routing and retrieval, all five returned text. That comparison isolates a configuration problem. Separate checks found defects in memory scope, provider switching, stopping and planning.

[Live comparison](#live-comparison) · [Open issues](#open-issues) · [Verified changes](#verified-changes) · [Original server evidence](#original-server-evidence) · [Tests](#test-commands) · [Prompt log](#prompt-log)

## Live comparison

| Run | What was tested | Result |
|---|---|---|
| Original · 09:57–10:07 Bangkok | 37 streaming prompts, 4 native messages and 3 approval decisions across 24 chats | 29 uninterrupted replies, 3 routing failures, 3 approval pauses, 1 expected conflict and 1 interrupted stream. The original server console also showed 14 degraded turns. |
| Current settings · 11:38–11:47 | 11 selected prompts on port 8000, plus separate control tests | 4 replies, 6 in-stream 503s and 1 expected conflict. Project memory, library, planning and web research hit `routing_provider_unavailable`. The first five streams overlapped for 1.10 s. |
| Same build, temporary settings | All 37 original streaming prompts and 3 approval decisions, using separate local API and device processes | 32 uninterrupted replies, 3 approval pauses, 1 expected Reply only conflict and 1 `stream_incomplete` on Stop. All 32 matched saved text and had `router_degraded=false`. |
| Serial control | Repeated the opening five prompts individually with the temporary settings | Five returned text. The memory request missed the write again. Additional follow-ups were needed to verify actual save/delete and image delivery. |

Median time to first text / finish was **7.06 / 9.87 s** for 29 original uninterrupted replies and **7.26 / 9.59 s** for 32 replay replies. The five replay streams overlapped for 5.98 s and finished in 13.43 s overall. Sequential calls spanned 56.84 s. Different histories, model settings and generated answers limit the timing comparison. The exercise measured functionality under light concurrency.

**Configuration.** The running API matched the checkout. `.env` still selected `ROUTER_PROVIDER=openai` with only Gemini configured for the new users, plus the retired `RAG_AGENT_MODEL=gemini-3-pro-preview`. The second API process alone used `ROUTER_PROVIDER=gemini` and `ROUTER_MODEL` and `RAG_AGENT_MODEL` set to `gemini-3.5-flash-lite`. The existing sidecar on 8100 still reported `a2bc9ba1`. The device tests used a fresh development profile running `c9703a43`. No shared settings or application source changed.

## Open issues

| Priority | Evidence and impact | Smallest repair and regression test |
|---|---|---|
| High · project scope | In a repository double, a failed project lookup still called `create(project_id=None)` and reported success. A project fact could become global **within that account**. No cross-account leak was observed. | In `app/ai/user_memory_tools.py:79–103` remove the exception-to-global fallback for saves. Use the existing scope resolution and return a failed write on error. Replace the test at `tests/test_user_memory_tools.py:138` that currently expects a global write. Preserve intentional global saves. |
| High · deployment | The strict router correctly rejects an unavailable pinned provider. This leaves six of eleven selected requests without answers. | Select a configured provider and compatible current router and retrieval models in the deployment. Refresh the old sidecar. Repeat the five-user test without overrides. Never substitute general chat for required document retrieval. |
| High · provider switch | Isolated resolver test with a Gemini chat default, a configured OpenAI account and an empty OpenAI catalog returned `openai / only-gemini-fixture` under strict resolution. No provider call was made. | At `app/services/model_config_service.py:892–915` replace `requested_model or model` with a same-provider-only default. On a provider change with no eligible target model, reject before invoking an adapter. Test empty, stale and populated target catalogs. |
| High · save confirmation | Twice the combined “save and calculate” request said the bot had noted the fact without calling `remember_memory`. A follow-up recovered it through history. Fresh memory listings were empty. | Check `requires_tools` in `app/ai/workflow/routing.py` and `app/ai/graph.py:1635`. Keep tools available for mixed write-and-answer requests. Only confirm a write after a successful tool result. Test recall with history search disabled. |
| Medium · stop | **3/3** stops across both configurations returned 200 with `stopped` and `user_requested`. The partial now has the right reason, but each stream still emitted `stream_incomplete` with no terminal generation event. | In `app/services/message_service.py:2180` the task cancellation path persists and returns before the cooperative status emission at line 2323. Reconcile the committed snapshot while the consumer remains writable. Keep genuine disconnects and unknown EOF distinct. Test actual task cancellation through the SDK adapter. |
| Medium · grading and simulation | **2/2** new plans saved `grader_error`. The prior empty-content error disappeared, but the model supplied `criteria` as a string. The simulated outing also changed four persisted tasks to completed. | In `app/ai/planning_rubric.py:46,124` and `app/ai/agents/planning_agent.py` use the existing Pydantic schema with structured output. Test invalid criteria without persisting raw validation text. Separate simulation from committed task writes and test an explicit dry run with zero updates. |
| Medium · missing deliverables | The first image request returned prompt text only. The flower comparison again produced links without pictures. The library answer got every value right but omitted the requested per-file citations. | Check final artifacts, admitted sources and per-claim citations before reporting completion in `app/ai/workflow/specialists.py` and `app/ai/workflow/finalization.py`. Return a clear partial result if an asset or citation is unavailable. |

**Remaining simplification.** `app/services/provider_service.py:759–775` still uses fixed preference lists and falls back to the first catalog item. `app/services/model_config_service.py:314` still prefers Gemini when both providers exist. Keep deployment policy in settings, validate the provider/model pair once against the selected catalog and remove the order-dependent fallback. Reuse Pydantic, SQLAlchemy and the existing LangGraph transition and usage paths.

## Verified changes

- **Catalog and custom agents.** Both previously rejected models saved through the two route aliases (201) and updated (200). The attached Pebble Editor ran under its own agent ID and returned the requested prefix plus six words.
- **Documents.** Flat and nested `modelConfig.all` overrides each returned 201 with correct library answers. Mixing shapes returned 422. Selecting a valid router but retaining the retired retrieval model returned a sanitized `503 model_unavailable`, with no error saved as an assistant answer. On the temporary defaults, both text files indexed. The answer combined the 10:35 departure in `library.txt` and 25-minute delay in `holidays.txt` to give 11:00, yellow gate, ORBIT-627 and room 18 by 12:20. Stock returned 19 + 13 + 13 = 45. Duplicate upload returned 409.
- **Memory and isolation.** An explicit tool request saved the fact. Full-ID deletion succeeded, the next list was empty and repeating the request left it empty. All five own-history reads returned 200 and all five cross-account reads returned 403. A different account received 403 for the workbook and 404 for the image.
- **Device and approvals.** Two approved skill runs returned 47 in Windows development mode. Rejection cancelled without retry. All three interrupts resolved. The temporary server’s WebSocket access line contained no session query value. Widget creation and connection succeeded.
- **Images, presentation and history.** A follow-up delivered a downloadable JPEG counted once in usage. A fresh chat recognized the orange origami fox. The tulip image loaded. The Vietnamese reply used one sentence. The chart stored 8, 14 and 6, history found Tuesday’s 14, the fork corrected to 9, and canvas revision 2 contained Saturday and lemon.

## Original server evidence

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

## Test commands

**Full suite, Python 3.13.7** — `python -m pytest -q --disable-warnings --tb=short -rs` with a fresh, migrated PostgreSQL database via `TEST_DATABASE_URL`. **8,384 passed, 0 failed, 15 skipped, 13 deselected** in 485.82 s. Skips covered seven opt-in server tests, one real-image smoke test, one missing archive and six platform-dependent checks. Live-provider cases were deselected. The separate live replay ran under Python 3.11.14.

The ten targeted commands remain below. The full suite included the new model-request, unavailable-model, device header and stop tests. The two isolated edge cases in this review used in-memory doubles and are additional to pytest.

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
<summary>37 identical prompts with original and replay times</summary>

Seconds run to the initial finish or approval pause. The replay column uses the temporary model settings. The observations describe the original run. See the findings above for changes. Additional follow-ups, control requests and approval responses are excluded.

| User | Original s | Replay s | Prompt | Original observation |
|---|---:|---:|---|---|
| 2 | 8.66 | 6.77 | Quán Mây có 36 bánh, đã bán 2/3 số bánh. Còn lại bao nhiêu? Giải thích bằng một câu tiếng Việt. | 12, correct but too verbose. |
| 1 | 10.99 | 8.83 | Please save this to project memory for future chats: our workshop is code-named Saffron-392 and seats 16. What is the maximum number of groups of four? | Saved Saffron-392 and 16 seats. Four groups. |
| 3 | 1.76 | 5.98 | I have 7 shelves with 12 books on each. How many books in total? Please give only the number. | Routing unavailable, 503 inside stream. |
| 5 | 9.04 | 12.98 | Show a bar chart of bike rentals by day: Mon 8, Tue 14, Wed 6. What was the total? | 28 and three persisted bars. |
| 4 | 12.22 | 13.43 | Search the web for the date of the first moon landing and the two astronauts who walked on the Moon. Cite a NASA page with a link. Keep it short. | July 20, 1969, Armstrong and Aldrin. NASA links saved. |
| 3 | 1.28 | 3.24 | I have 7 shelves with 12 books on each. How many books in total? Please give only the number. | Same routing error. |
| 5 | 22.13 | 33.87 | Plan a 60-minute park outing for a book club of eight people. Create a task plan, then produce a short timed agenda and a packing list. Do not contact anyone. | Five tasks saved as a draft, plus agenda and packing list. |
| 1 | 5.43 | 13.50 | What is our workshop code name and seating capacity? Use my saved memory. | Correct code and capacity in a new project chat. |
| 4 | 17.73 | 8.19 | Generate one square image of an origami orange fox on a plain mint background, no lettering. | Verified the orange origami fox on mint in the JPEG. |
| 2 | 6.98 | 6.43 | Nếu tặng thêm 5 cái trong số bánh còn lại thì quán còn bao nhiêu cái? | 7, correct. |
| 1 | 6.38 | 5.99 | Do you have a saved workshop code name or seat count for me? Reply unknown if you do not know. Do not search past conversations. | Unknown outside project. |
| 5 | 9.25 | 20.40 | Please execute the plan now and mark completed tasks as done. Use the fictional Cedar Park, assume seating is provided, and only simulate tasks. Do not take any external actions. | Simulated completion. No saved tasks changed. |
| 3 | 1.28 | 13.46 | Search the two uploaded Pine Library files. For the first Saturday in May, give the departure time, gate, cart code, and return deadline, citing each file. | Same routing error. See document results above. |
| 2 | 17.98 | 18.08 | Create an editable canvas document titled Spring Menu with a two-sentence announcement for a cafe serving mango cake on Sunday. | Created Spring Menu revision 1 with the requested persona prefix. |
| 4 | 1.29 | 0.95 | Search the web now for NASA Apollo 11 and cite a source. | Expected 409 in Reply only. Automatic succeeded later. |
| 1 | 35.09 | 10.47 | Please forget the workshop code name and seat count from saved memory, and confirm. | Tool failed on the shortened identifier. |
| 5 | 13.10 | 7.22 | Please search my earlier conversations for bike rentals and tell me which day was busiest and how many rentals it had. | Found Tuesday and 14 using history tools. |
| 2 | 7.57 | 7.56 | Thay vào đó, nếu tặng thêm 3 cái sau khi bán thì còn mấy cái? | Interpreted the gift as incoming. Answered 15. |
| 4 | 6.19 | 9.81 | Write a detailed 650-word story about a snail called Pip who wants to be a pilot. | Stopped intentionally. Partial story recovered from history. |
| 3 | 5.93 | 2.65 | I have 7 shelves with 12 books on each. How many books in total? Please give only the number. | 84 in a new chat without uploads. |
| 1 | 9.22 | 9.11 | Use list_memories to check whether the workshop is still in saved project memory. What facts are saved? Do not use history. | Still listed the fact after the deletion attempt. |
| 2 | 13.93 | 13.95 | In the same canvas change Sunday to Saturday and mango to lemon. Keep it two sentences. | Verified revision 2 contains Saturday and lemon. |
| 4 | 12.59 | 12.39 | Search the web now for NASA Apollo 11 and cite a source. One short sentence. | Research ran and cited a source. |
| 5 | 12.40 | 12.79 | Search my previous chats for a workshop code name and a library cart code. If nothing matches, say unknown. | Unknown. No other account’s markers returned. |
| 5 | 10.16 | 10.85 | Create an interactive live HTML widget using widget_create. Show a counter starting at 7, with plus, minus and reset buttons. No external resources. | Active counter widget and successful connection request. Buttons not exercised. |
| 4 | 6.93 | 10.26 | Which animal is depicted in this photograph, in what craft style and what colors? One sentence. | Correct animal, craft and colors from an unnamed photo in a fresh chat. |
| 2 | 22.67 | 22.13 | Search the web for photographs of real sunflowers and daisies. Show a labeled image for each, link the sources and explain one visible difference in a sentence. | Two links, no inline photographs. |
| 1 | 9.87 | 9.75 | Use the get_current_time tool for Bangkok. Give the time and weekday. | Used the clock tool and returned Friday at 10:03 AM. |
| 5 | 4.97 | 6.58 | Activate the pebblecount skill and use its bundled command to read the count of pebbles in the mock jar. Do not guess. | Approved. Runtime raised NotImplementedError. |
| 2 | 15.81 | 11.26 | Use the brave_image_search tool to find one picture of a red tulip and display it with a source. | Rich image returned. Its file was accessible. |
| 4 | 5.05 | 6.08 | Forget the story. Reply with only the name of its main character. | Pip, correctly recalled after stopping. |
| 1 | 7.16 | 9.42 | Based on our first message, what if each group now needs 5 seats? Give the number of full groups and leftover seats. | Three groups and one seat. |
| 5 | 3.43 | 4.47 | Activate the pebblecount skill and use its bundled command to read the count of pebbles in the mock jar. Do not guess. If I decline, do not retry and say cancelled. | Rejected. Cancelled without retry. |
| 5 | 3.48 | 5.40 | Activate the pebblecount skill and use its bundled command to read the count of pebbles in the mock jar. Do not guess. | Approved with auto-reload off. Correct count of 47. |
| 5 | 6.83 | 8.87 | Please check actual saved task statuses. Has the app marked the five tasks complete, or are they pending? Do not simulate an answer. If you cannot check, say so. | Clarified that completion was simulated. |
| 2 | 8.33 | 6.50 | Ý mình là quán cho khách 3 cái bánh từ 12 cái còn lại, chứ không phải nhận thêm. Đáp án là bao nhiêu? | Corrected to 9. |
| 1 | 10.24 | 8.90 | Forget the workshop memory using the ID exactly as returned by list_memories, once only. If it fails, say it failed and stop. | Second deletion failed with the same invalid UUID. |

</details>

**Coverage and cleanup.** The API, Redis, Celery and Qdrant passed health checks. The disposable pytest database was removed. Temporary services stopped, both test agents were detached or removed, and the skill, approval rule and five new uploads were removed. Synthetic accounts, conversation history and usage remain in the development database. The baseline rating and workshop memory belong to the earlier run.

The replay covered the local API and an isolated sidecar. It did not exercise the Streamlit interface, widget buttons, PDF parsing, other live providers or attendance actions. The Windows behavior was verified in the running environment, without a separate frozen-dependency run.
