# Answer-first Chat and Agent Harness Implementation Plan

> **For agentic workers** Use `superpowers:executing-plans` to implement this plan task by task. Each task has a verification checkpoint.

**Goal** Give users a fast first response and make the existing workflow the single runtime for model calls, tools, approvals, and durable turn completion.

**Architecture** Keep the LangGraph parent graph, specialist subgraphs, and `MessageService`. Replace stream-time guessing with an explicit publication rule for each model attempt, then replace the mandatory model router with one graph entry that uses server-owned policy and the existing Chat specialist loop.

**Tech stack** Python, FastAPI, LangGraph, LangChain, PostgreSQL checkpoints, Redis generation control, Streamlit, and AI SDK v6 SSE.

## Design

“Answer first” means the chatbot starts responding promptly after the user submits a message. A direct answer starts with the answer itself. When the assistant needs to research, read files, run a tool, or wait for approval, the UI shows the actual activity and presents the answer when it is ready.

| Turn | First visible response | Answer publication |
| --- | --- | --- |
| Direct answer in a known answer-only round | First meaningful answer text | Stream from the first nonempty delta. Complete through output validation and save under the reserved assistant message ID. |
| Automatic chat with tools available | Generation status, then tool activity if a tool is chosen | If the model can emit text and later request a tool in the same round, withhold that text. Publish the validated answer at completion or stream a later, explicitly answer-only round. |
| Web or document research | Research or retrieval activity | Scope evidence to this turn. Preserve existing grounded draft rules, citations, source visibility, and reconciliation. |
| Approval, Stop, or budget limit | The existing lifecycle state or approval request | Drop provisional content on failure or Stop. A validated partial may be saved and continued under the existing lifecycle rules. |

An automatic, tool-capable round may finish in one model call and still publish its answer at the end of that call. One-call token streaming is guaranteed for the answer-only path. The first release exposes a **Reply only** option for plain chat so users on every supported provider can choose that behavior. Automatic stays the default for existing callers. Reply only uses the same Chat specialist with an empty effective tool list. When an explicit request conflicts with mandatory grounding or project policy, return a typed conflict before calling the model and tell the user to use Automatic. Resume and Continue always use the mode and policy recorded for the turn.

### Runtime ownership

| Component | Responsibility |
| --- | --- |
| `app/api/ai_sdk.py`, `app/api/messages.py`, `app/services/message_service.py` | Accept a turn, resolve request and project policy, allocate stable IDs, and own persisted messages and generation lifecycle. |
| `app/ai/workflow/graph_builder.py`, `app/ai/workflow/state.py` | Choose and record the initial route once. Keep `resolve_transition` as the only specialist handoff and `finalize` as the only path to `END`. |
| `app/ai/workflow/specialists.py`, `app/ai/workflow/middleware.py` | Own the model/tool loop, attempt visibility, deferred tools, budgets, and approvals. Existing RAG and Planning graph nodes keep their specialized checkpoint boundaries. |
| `app/services/event_streaming/langchain_v3.py`, `graph_public_projection.py` | Translate provider and graph events into canonical events, then decide what can be published. |
| `app/services/event_streaming/ai_sdk_v6.py`, `internal_sse.py`, `demo.py` | Render activity and answer separately. Reconcile the displayed answer with the saved assistant message. |

### Global constraints

- Replace behavior in the existing entry points, middleware, projector, and adapters. Use one checkpointed graph and one tool execution path.
- Keep provider overrides, history and context compaction, device and project scoping, approval checks, tool receipts, budgets, and output validation in their current owners.
- Keep existing message IDs, turn IDs, endpoint URLs, SSE envelope, and `streamWebAnswerV1` negotiation. Add only the optional request mode for Reply only. Keep heartbeat and progress outside the answer and outside saved history.
- Preserve support for persisted history and in-flight or paused checkpoints. Keep current decision and transition fields readable until the applicable checkpoint retention window ends or those turns have drained.
- Treat model output as data. Answer visibility is set by the runtime after tool and policy resolution. Missing visibility or attempt identity defaults to withholding live answer text.

## Implementation

### 1. Fix publication in the existing stream path

**Files** `app/ai/workflow/middleware.py`, `app/ai/workflow/specialists.py`, `app/ai/graph.py`, `app/services/event_streaming/langchain_v3.py`, `app/services/event_streaming/graph_public_projection.py`. Extend `tests/test_required_web_streaming.py`, `tests/test_web_answer_preview_stream.py`, and `tests/test_internal_node_streams_stay_private.py`.

- [ ] Add a regression test that sends text before a tool call from the same model attempt. Assert that it emits zero `message_delta` and `answer_preview` events for that text while still emitting the tool event. Start with this fixture in `tests/test_required_web_streaming.py`.

  ```python
  projector = GraphPublicStreamProjector(
      tool_end_events_from_node_state=lambda **_: [],
      suppress_internal_stream_chunks=True,
  )
  context = StreamProjectionContext()
  events = [
      make_event("message_delta", sequence=1, run_id="m1", data={"text": "Premature claim."}),
      make_event("tool_call_available", sequence=2, run_id="m1", tool_name="web_search",
                 tool_call_id="w1", data={"args": {"query": "fixture"}}),
  ]
  public = [item for event in events for item in projector.map_event(event, context)]
  assert [item.type for item in public] == ["tool_call_available"]
  ```

- [ ] Run `python -m pytest -q tests/test_required_web_streaming.py`. The new case should fail because the current projector publishes the first delta. Add cases for known answer rounds, required web before evidence, and handoff or worker text staying out of the parent answer.
- [ ] Set `answer_visibility` on model-attempt metadata in the existing execution path. Use `"answer"` for a trusted answer-only round with no unresolved evidence requirement, `"draft"` for a round admitted by existing grounded preview rules, and `"private"` for tool decisions and internal rounds. Keep structured RAG model output private through the grounded response renderer. Carry the value and attempt identity through canonical translation, including the currently supported tuple path. Verify propagation with a real compiled graph and a deterministic streaming model. Recreate visibility from checkpointed policy on Resume and Continue. Synchronous and streaming entry points both finish through the existing validation path.
- [ ] Enforce the decision in the projector before appending text or feeding marker filters. Keep existing citation and rich-marker filters for admitted text. Withhold private and unattributed text and let the existing terminal path emit the validated result for a tool-capable round that ends with an answer. Treat an attempt that fails after publishing text as replaceable. If a retry or fallback starts after public text, withhold its deltas and reconcile once from the saved response. On Stop, error, or incomplete EOF, clear provisional text and let existing lifecycle recovery determine what was saved.
- [ ] Run `python -m pytest -q tests/test_required_web_streaming.py tests/test_web_answer_preview_stream.py tests/test_internal_node_streams_stay_private.py tests/test_routing_v2_continuation_streaming.py tests/test_no_unvalidated_response_recovery.py`. Check that grounded draft support still follows its existing capability and evidence rules.

### 2. Deliver the first-response UX through the normal clients

**Files** `app/api/ai_sdk.py`, `app/schemas/message.py`, `app/schemas/workflow.py`, `app/services/message_service.py`, `app/ai/graph.py`, `app/ai/workflow/specialists.py`, `app/services/event_streaming/ai_sdk_v6.py`, `app/services/event_streaming/internal_sse.py`, `app/observability/streaming.py`, `demo.py`, `docs/frontend/answer-streaming.md`. Extend the existing wire and lifecycle tests. Edit `client_backend/api/messages.py` or `client_backend/services/server_api.py` only if a proxy parity test proves a field is dropped.

- [ ] Add direct and proxied wire fixtures. Use the event barrier pattern in `test_first_text_reaches_the_client_before_the_source_completes` to assert that Reply only emits text while the answering model call is still open. For Automatic, assert activity precedes a delayed tool result and the final text equals persisted history. Assert one terminal outcome and one assistant message ID, including when a provider retry, Stop, or approval pause interrupts the stream.
- [ ] Add `response_mode: Literal["auto", "answer_only"] = "auto"` to the existing user message and workflow request types. Accept `responseMode` on AI SDK Chat and `response_mode` on the internal message endpoint. Populate it in the existing workflow request conversion and checkpoint the resolved mode in `WorkflowState`. Put the first-turn route choice for Reply only inside the existing graph entry, after enforcing server policy and before invoking the router provider. Use `_specialist_request_for` and the existing `disable_tools` setting for eligible Chat requests. Ensure both the initial and refreshed tool lists are empty. Approval Resume and Continue requests supply no new mode. Assert that omitted mode preserves the Automatic behavior and that Reply only invokes the requested provider once on the successful path.
- [ ] Render progress from `run_start`, tool events, and generation lifecycle events that already reach the clients. Show “Working” on acceptance and concrete status on observed actions, such as “Searching the web” after a search starts. Use the existing adapter reconciliation part when visible text differs from the saved message. Preserve the current terminal error shape and make the visible state recoverable from history after a lost connection.
- [ ] Add a separately labeled first-activity observation beside the current first-answer metric in `app/observability/streaming.py`. Count a public activity frame, never an SSE keepalive. Keep bounded operation labels and exclude prompts, IDs, and content. Document the two latency measures and the Reply only option in the existing frontend contract.
- [ ] Run `python -m pytest -q tests/test_ai_sdk_wire_fixtures.py tests/test_ai_sdk_v6_stream_contract.py tests/test_ai_sdk_assistant_ui_compat.py tests/test_ai_sdk_resume_continue_capabilities.py tests/test_internal_sse_stream_contract.py tests/test_demo_rich_capabilities.py tests/test_message_generation_lifecycle.py tests/test_message_stop_generation.py tests/test_message_stream_cancellation.py tests/test_streaming_metrics.py`. Run the real SDK parser under **Release verification**. Verify the external AI SDK UI against the updated contract on its own checkout or deployed test instance.

### 3. Replace mandatory model routing for Automatic chat

**Files** `app/ai/workflow/graph_builder.py`, `app/ai/workflow/runtime_context.py`, `app/ai/workflow/routing.py`, `app/ai/workflow/contracts.py`, `app/ai/workflow/state.py`, `app/ai/graph.py`, `app/ai/web_research/policy.py`. Extend `tests/test_production_workflow_graph.py`, `tests/test_workflow_end_to_end.py`, `tests/test_project_route_execution.py`, `tests/test_agent_transitions.py`, and `tests/test_workflow_checkpoint_v2.py`.

- [ ] Add a graph test with a router stub that raises if called. An unambiguous general chat turn should enter Chat directly, validate successfully, and keep the same assistant ID. Add cases with explicit web requirements, a document-scoped project, a planning turn, active canvas, an attached custom agent, and an unavailable target. Assert expected execution or typed failure as well as route call counts. Test both `execute_request` and `execute_request_stream`.
- [ ] Replace the unconditional `RoutingService.route()` call inside `make_route_node()`. First resolve eligible targets from the existing inventory and enforce project scope and explicit web requirements. Preserve the specialist path when authoritative context determines it, such as a plan action tied to a known plan. Carry `requires_web` and `research_mode` into the persisted decision before running any model. Send eligible Reply only requests to Chat. For the first Automatic cohort, send turns with no unresolved document, project, planning, canvas, custom-agent, or attachment routing decision to Chat, which can use tools or hand off. Keep the existing router for turns outside that cohort during migration. A focused comparison should expand eligibility by scenario, never by assuming an attachment or an attached agent selects a target. A required but unavailable capability returns the existing typed error.
- [ ] Write the initial decision and routing inventory version once, using the current checkpoint structure. Keep `AgentTransition.source="router"` for the entry node, including server policy selections, so older checkpoints and readers can decode it. Keep the initial `agent_selected` wire shape and existing final metadata. For policy selections, write a server-authored reason and use `0.0` as the compatibility value for the existing confidence field. Distinguish policy selections from provider-backed decisions in the routing metrics. Retain the existing handoff resolver and budgets for model-directed moves.
- [ ] For the direct path, assert zero router provider calls, one Chat provider call for an unambiguous no-tool reply, one finalizer outcome, and no call to the router after an approval or continuation. For Automatic handoffs, assert the initial decision stays set, tool results are paired, and only authorized targets are reachable. Run `python -m pytest -q tests/test_production_workflow_graph.py tests/test_workflow_end_to_end.py tests/test_project_route_execution.py tests/test_agent_transitions.py tests/test_workflow_checkpoint_v2.py tests/test_routing_v2_continuation_streaming.py tests/test_workflow_auto_continue.py`.
- [ ] Compare the current router and the candidate using the same reviewed scenarios. The existing `scripts/evaluate_routing.py` exercises `RoutingService.route()` only. Use it for the old-router baseline. For the candidate, exercise the normal workflow entry and compare which tools and specialists actually completed the task, since starting in Chat and handing off can be correct. Include ambiguous, multilingual, and context-dependent follow-ups, and compare policy violations, task correctness, provider calls per turn, and latency. Expand the policy-based path only after this comparison. Remove the model-backed branch when its remaining cohort passes the same checks.

### 4. Remove redundant execution code and narrow stream fallback

**Files** `app/ai/agents/chat_agent.py`, `app/ai/agents/search_agent.py`, `app/services/event_streaming/langchain_v3.py`, `app/services/event_streaming/graph_public_projection.py`, `app/ai/workflow/tool_loop.py`, `app/ai/graph.py`, `tests/test_routing_legacy_removal.py`. Remove router-only settings and startup wiring from `app/core/config.py` and `app/ai/graph.py` after Task 3 retires the model router. Search for other consumers before touching them.

- [ ] Inventory direct Chat and Search callers. Move coverage for retry, usage recording, and multimodal history onto the existing production specialist path. Then delete `ChatAgent.process_message`, `SearchAgent.process_message`, their private call chains, and imports proven unused. Keep specialist definitions, model configuration keys, and shared `BaseAgent` operations with live callers. Run `python -m pytest -q tests/test_specialist_subgraph_execution.py tests/test_specialist_middleware.py tests/test_base_agent_image_history.py tests/test_model_usage_direct_sdk.py tests/test_provider_generation_failure_is_retried.py tests/test_tool_execution_recovery.py tests/test_routing_legacy_removal.py`.
- [ ] Add a regression runnable whose supported `astream_events` raises during startup and whose tuple iterator records whether it was entered. Assert the error reaches the normal failure path, with zero tuple invocations. Replace exception-driven fallback for the production compiled graph with one explicit v3 path. Keep any required compatibility path selected before starting the graph. After compiled-graph coverage replaces tuple-only doubles and supported versions pass, delete the unused tuple mapper and its consumers. Recheck each `ToolLoopMixin` method independently. Its rich-candidate lifting has a live caller even if legacy tool-end reconstruction is removed.
- [ ] Verify `tests/test_langchain_v3_dependency_probe.py`, `tests/test_internal_node_streams_stay_private.py`, and `tests/test_ai_sdk_wire_fixtures.py` on the production pins and the supported dependency floor. Update `tests/test_routing_legacy_removal.py` to verify the removed production paths stay out of the application. Keep offline evaluation/report code with active consumers.

## Release verification

- [ ] Use a Python test environment with `pytest-asyncio>=1.4.0`. For the real SDK parser on Windows, generate fresh fixtures and check each command exits successfully before running the next.

  ```powershell
  $env:AI_SDK_FIXTURE_DIR = Join-Path ([System.IO.Path]::GetTempPath()) ('answer-first-wire-' + [guid]::NewGuid().ToString('N'))
  & .venv/Scripts/python.exe -m pytest -q tests/test_ai_sdk_wire_fixtures.py
  npm --prefix tests/ai_sdk_wire ci
  npm --prefix tests/ai_sdk_wire test
  ```

- [ ] Run `python -m pytest -q tests/integration/test_generation_turn_release_postgres.py tests/integration/test_generation_control_races_postgres.py tests/integration/test_generation_approval_remediation_postgres.py tests/integration/test_tool_execution_receipt_repository_postgres.py tests/integration/test_planning_worker_resume_postgres.py` with the configured test database. Require executed cases for pause, Stop, concurrent Continue, and approved mutations. Confirm that resume preserves completed checkpointed work and tool receipts prevent repeated side effects.
- [ ] Run the existing live stream verifier against a designated test account through direct and sidecar origins. Compare baseline and candidate on the same provider, model, prompts, and traffic shape. Report p50 and p95 time to first activity and first answer, plus model calls per turn. Require lower first-answer latency for the direct cohort and no regression in grounding, tool outcomes, or specialist behavior for the tested cohorts. The checked-in routing manifest is currently unapproved. Review the scenario labels before using the comparison as a release gate.
- [ ] Before a cutover that removes a checkpoint node, drain or resolve pending turns that still point to it. Retain existing node keys and state readers during the transition. Roll back by deploying the previous artifact after checking the pending-turn states it can read.

## Review baseline

The initial review ran 228 targeted tests in `.venv` and reproduced the text-before-tool publication in a synthetic projector sequence. The two v3 dependency probes passed directly on LangGraph 1.2.4. That environment's `pytest-asyncio` 1.3.0 could not collect the broader suite. Live-provider latency and routing quality have yet to be measured.

The design borrows the public pattern of a model/tool loop with runtime-owned permissions and streamed progress. [Codex agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/) · [Codex App Server](https://openai.com/index/unlocking-the-codex-harness/) · [How Claude Code works](https://code.claude.com/docs/en/how-claude-code-works)
