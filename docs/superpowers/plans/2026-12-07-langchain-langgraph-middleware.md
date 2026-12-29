# Answer-first harness follow-up

> Superseded in part: ordinary chat goes straight to Chat again by default. `ROUTE_ALL_TURNS=true`
> restores the model routing of every turn that this plan calls for.

This plan follows the [answer-first harness implementation plan](2026-12-03-answer-first-chat-harness.md) on `feat/answer-first-chat-harness`. The current routing requirement supersedes that plan's proposed Automatic shortcut. The LLM makes content-based routing decisions in every language. Explicit user controls such as Reply only, authorization, and checkpoint resumption remain workflow constraints.

## Design

| Concern | Owner |
| --- | --- |
| Content-based routing and whether evidence is needed | The existing LLM router and specialist prompts. Keep the same mechanism for English, Vietnamese, Japanese, Thai, and other languages. |
| Tool availability and authorization | The existing deferred-tool factory, worker scope, and approval policy. The framework gives authorization the first `after_model` hook. |
| Exact request preflight and metering | Count after evidence injection, live tool binding, and worker filtering. Record usage around inference inside the fallback loop. |
| Limits | Keep the framework's hard call caps and the existing execution budget shared with Planning and RAG. |
| Streaming and durable lifecycle | Keep the attempt's publication rule, final output validation, existing checkpoints, and mutation receipts. |

The specialist subgraphs use LangChain `create_agent` middleware and the parent uses LangGraph node policies. The native LangChain limits are already in use. Keep the application's provider fallback because user credentials, capabilities, and usage attribution change together. Keep tool execution and approval in their current owners because they resolve asynchronous device and MCP identity, emit application approval events, and record mutation receipts. Native tool retry handles raised exceptions, while the application also interprets structured tool outcomes. LangGraph node retry can replay the specialist at its graph boundary. Keep the existing context compaction, including RAG's overflow recovery. [LangChain middleware reference](https://docs.langchain.com/oss/python/langchain/middleware/built-in) · [LangGraph fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)

## Implementation and verification

- [x] Reproduce the stale tool-list count in `tests/test_specialist_middleware.py`. Verify that the preflight and provider see the same live, authorized tools for primary and fallback requests and that local rejection produces no inference usage record.
- [x] Reorder the existing middleware in `app/ai/workflow/middleware.py`. Keep the soft execution budget outside tool execution and run token preflight after request shaping. A preflight rejection can consume an execution budget slot, but inference usage starts only when the prepared request reaches the provider. Remove the unused specialist compaction callback and attach synthesis guidance to every applicable attempt so the fallback receives it too.
- [x] Verify the original plan against the revised routing requirement. Automatic uses the LLM, web-required answers require admitted evidence, and Reply only can answer benign mentions of freshness without searching. Cover first text, draft replacement, terminal event and history agreement, deferred tools, Stop, Continue, approvals, and receipt replay.
- [x] Upgrade the embedded runtime to LangChain 1.5.2, LangChain Core 1.9.2, LangGraph 1.2.25, and PostgreSQL checkpointer 3.2.1. Sync the core, checkpoint, prebuilt, protocol, and SDK packages in `pyproject.toml`, `requirements.txt`, and `environment.yml`. Keep the existing Google and OpenAI model adapters. Windows Python 3.11 pip and Linux Python 3.12 project dependency resolution passed. [LangChain 1.5.2](https://pypi.org/project/langchain/1.5.2/) · [LangGraph releases](https://github.com/langchain-ai/langgraph/releases)
- [x] Remove the standalone `langgraph-api` and `langgraph-runtime-inmem` packages from the application lock. The application runs the embedded graph through FastAPI. The previous server pin conflicted with the Windows cryptography pin. Update Google Auth to meet the existing Google Gen AI adapter's resolved dependency and certifi to meet the new core's requirement.
- [x] Use the upgraded LangChain bridge for Gemini thought blocks. Remove the local normalizer and verify incremental reasoning, the provider thought signature, and ordinary answer text. Keep automatic SDK tool execution off. Keep Gemini's configured reasoning effort for routing and omit the unused thought summary from its structured decision request. [LangChain Core release notes](https://github.com/langchain-ai/langchain/releases/tag/langchain-core%3D%3D1.9.0)
- [x] Update `scripts/verify_answer_streaming_contract.py` so it measures time to first activity and first answer independently, can exercise either response mode, and fails on a typed chat error.
- [x] Verify PostgreSQL lifecycle coverage and the actual AI SDK parser. The upgraded runtime passed 81 PostgreSQL cases and 39 parser cases. A disposable PostgreSQL schema also passed a paused approval checkpoint exchange in both directions between `f976fdf6` on the old pins and this worktree on the new pins. The smoke graph used the production serializer, persisted a routing decision, and verified the same message IDs after resume.
- [x] Run the full offline suite against the upgraded framework and frozen AnyIO and Pydantic versions. It passed 7,442 cases, skipped 455, and deselected the 11 opt-in live cases. A subsequent 108-case regression run passed after the private router stopped asking for Gemini thought summaries. The isolated runtime reused the development environment's other packages. The Windows pip check separately resolved the complete frozen requirements.
- [x] Run the opt-in tests using the configured Gemini key. All 11 cases passed on the pre-upgrade runtime. The upgraded run passed eight cases and returned three routing timeouts. All three passed when rerun after the private router stopped requesting thought summaries. The reruns covered English Automatic streaming, Japanese Reply only streaming, and Vietnamese current-fact routing.

## Review follow-up

A whole-branch review of `ae166d29` found three regressions, now fixed with tests that failed first:

- A `requires_web` route held every answering agent to web citations. RAG, custom agents, Planning without a searching worker, and Chat with research disabled failed with `web_evidence_unavailable`. The policy now applies only when the answering specialist had a web research session (`OutcomeProvenance.web_research_available`).
- Reply only refuses on the router's tool or agent choice, but the router never saw the response mode. The routing context now carries `response_mode`, and in `answer_only` the router prefers Chat without tools when it is uncertain.
- A budget refusal carried from an earlier epoch suppressed the forced-synthesis instruction in the next one. Refusals are now tracked per invocation.
- `CustomAgent` read its spec before assigning it when no default Gemini key existed.

Deferred: `web_evidence_unavailable` ends the turn without an assistant message after tools may have run. A retry repeats side effects, as any validation failure already did before this change.

## Release verification

- Measure p50 and p95 first public activity and first answer against the base revision using the same provider, models, and multilingual prompts via both HTTP origins. The release check requires a faster first answer for direct chat and acceptable grounding, tool, and specialist outcomes on the reviewed scenario set. The verifier needs a designated server URL, bearer token, and conversation ID for each origin.
- Verify the deployed external AI SDK UI against a real stream. Use representative paused production workflow fixtures to verify cutover and rollback. The local cross-version smoke covers an approval checkpoint with the app's serializer.

Run the live Gemini contract tests with `python -m pytest -q -m live_provider --show-capture=no tests/live`. They use the configured Gemini credential and a 30-second test deadline to isolate semantic routing from release latency. The web case uses a real model and a fixed source returned by a test search provider. Some calls timed out under the eight-second production routing deadline during local live verification.

For each HTTP origin, set the designated test account's `ANSWER_STREAM_VERIFY_URL`, `ANSWER_STREAM_VERIFY_TOKEN`, and `ANSWER_STREAM_VERIFY_CONVERSATION_ID`. Run `python scripts/verify_answer_streaming_contract.py --origin direct`, then run it with `--origin sidecar` and the sidecar settings. Use `--response-mode answer_only` with a self-contained prompt supplied through `ANSWER_STREAM_VERIFY_PROMPT`. Use `--save-wire` to capture a stream for the checked-in AI SDK parser tests. Use separate equivalent conversations for the base and candidate so earlier runs do not change the routing context.
