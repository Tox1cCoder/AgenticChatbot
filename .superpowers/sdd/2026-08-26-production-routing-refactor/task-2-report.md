# Task 2 Report — Shared RAG Execution and Scoped Workers

Commit: `e9b5d48 refactor: unify rag and planning worker execution`

## Implementation

- Replaced the linear, per-build RAG adapter with `RagExecutionGraph`, a
  once-compiled LangGraph topology that owns private message, evidence,
  artifact, and image channels. It validates every draft, performs one bounded
  regeneration, and packages an explicit abstention when the regenerated draft
  is still invalid.
- Preserved `RagExecutionGraphFactory` as a compatibility adapter only: it now
  returns the same graph object and never compiles a second topology.
- Added `RagAgentExecutionRuntime` and constructed one graph on
  `MultiAgentWorkflow`. The graph and `PlanningWorkerRuntime` share that exact
  object. `invoke_rag_execution()` maps its private result to a public
  `ResponseOutcome` with server-owned grounding, evidence, artifact, and image
  provenance. The parent RAG node now invokes that public mapper, with no
  parent-level `rag_tools` stage.
- Added `PlanningWorkerRuntime.run(task, state, writer)`, plus canonical
  `build_worker_request()`. Workers receive their objective as a human message;
  authenticated identity, allowed tools, parent context, HITL policy, custom
  definitions, attachments, and task position remain server-owned request data.
- Resolved attached custom worker definitions immediately before specialist
  compilation. Both worker boundaries re-raise `GraphBubbleUp`, map limits,
  timeouts, and unavailable agents in order, and preserve dispatch/task/position
  on every failure.
- Enforced `allowed_tool_ids` in specialist scope construction, the tool map,
  approval middleware, and execution middleware. RAG workers likewise refuse
  any tool call not explicitly present in their issued scope.
- Routed the existing Planning dispatcher through `PlanningWorkerRuntime` when
  the production workflow is present. It derives live tool identities before
  task creation and preserves the legacy dispatcher only for compatibility
  harnesses that do not supply the scoped runtime.

## Files changed

- `app/ai/workflow/rag_execution.py`
- `app/ai/workflow/planning_execution.py`
- `app/ai/workflow/specialists.py`
- `app/ai/workflow/middleware.py`
- `app/ai/workflow/runtime_context.py`
- `app/ai/workflow/graph_builder.py`
- `app/ai/planning_subagents.py`
- `app/ai/graph.py`
- `tests/test_rag_execution_graph.py`
- `tests/test_planning_execution_graph.py`
- `tests/test_specialist_tool_pipeline.py`
- `tests/test_planning_subagents.py`
- `tests/test_production_workflow_graph.py`
- `tests/test_workflow_end_to_end.py`

The additional routing, dispatcher, middleware, and end-to-end files are
needed to put the new components on the production route and enforce scope at
the runtime boundary, rather than merely carrying authority in request extras.

## TDD evidence

### RED

```powershell
$env:LANGSMITH_TRACING='false'
$env:GEMINI_API_KEY='test-only-not-a-real-key'
& 'C:\Users\ADMIN\Documents\Code Practice\Sample Chatbot\.venv\Scripts\python.exe' -m pytest -q tests/test_rag_execution_graph.py tests/test_planning_execution_graph.py
```

Output: `4 failed, 43 passed`. The failures showed a fresh RAG run object on
each factory build, no regeneration/abstention, no packaged records, and an
empty specialist worker message.

```powershell
$env:LANGSMITH_TRACING='false'
$env:GEMINI_API_KEY='test-only-not-a-real-key'
& 'C:\Users\ADMIN\Documents\Code Practice\Sample Chatbot\.venv\Scripts\python.exe' -m pytest -q tests/test_rag_execution_graph.py::test_top_level_rag_maps_the_shared_graph_result_to_an_outcome
```

Output: `AttributeError: 'MultiAgentWorkflow' object has no attribute
'invoke_rag_execution'`. The public projection did not exist before this task.

### GREEN

```powershell
$env:LANGSMITH_TRACING='false'
$env:GEMINI_API_KEY='test-only-not-a-real-key'
& 'C:\Users\ADMIN\Documents\Code Practice\Sample Chatbot\.venv\Scripts\python.exe' -m pytest -q tests/test_rag_execution_graph.py tests/test_rag_tool_loop_finalization.py tests/test_worker_rag_grounding.py tests/test_rag_grounding.py tests/test_planning_execution_graph.py tests/test_worker_approval_gated_tools.py tests/test_custom_agents_planning.py tests/test_specialist_tool_pipeline.py
```

Final output: `183 passed in 10.24s`.

```powershell
& 'C:\Users\ADMIN\Documents\Code Practice\Sample Chatbot\.venv\Scripts\python.exe' -m ruff check app/ai/workflow/rag_execution.py app/ai/workflow/specialists.py app/ai/workflow/planning_execution.py app/ai/workflow/runtime_context.py app/ai/workflow/middleware.py app/ai/workflow/graph_builder.py app/ai/planning_subagents.py app/ai/graph.py tests/test_rag_execution_graph.py tests/test_planning_execution_graph.py tests/test_specialist_tool_pipeline.py tests/test_planning_subagents.py tests/test_production_workflow_graph.py tests/test_workflow_end_to_end.py
```

Final output: `All checks passed!`; `git diff --check` also completed with no
whitespace errors.

## Self-review

- Checked that RAG topology compilation is constructor-owned and that no
  production Planning/RAG callsite invokes `.build()`.
- Checked the graph's `messages` reducer and append-only record reducers keep
  request state per invocation while keeping topology shared.
- Checked invalid grounding takes only one regeneration edge and packages the
  second invalid result as a server-authored abstention.
- Checked public output and worker output both retain evidence, artifacts, and
  images from server-produced records.
- Checked worker objectives remain out of system instructions, custom workers
  resolve from request state, and tool identities are checked before approval
  and execution.
- Checked `GraphBubbleUp` precedes all normalization paths and all produced
  worker failures include dispatch/task/position identity.
- Reviewer findings about unwired public RAG and Planning workers were
  addressed: RAG is a subgraph specialist and Planning's live dispatcher now
  constructs canonical scoped worker tasks before execution.

## Concerns

- The RAG graph intentionally compiles without `checkpointer=True`: this
  LangGraph version rejects that setting for a standalone root graph
  (`RuntimeError: checkpointer=True cannot be used for root graphs`). Its
  private run state is consequently not resumed independently of the parent
  workflow; the shared topology remains compiled once for process lifetime.
- The legacy Planning tool schema is retained for backwards-compatible model
  prompts. Its production execution now builds the canonical scoped
  `WorkerTask`; a later contract cleanup can remove the compatibility schema.

---

## Fix round 1 — atomic production safety cutover

### Implementation

- Replaced public RAG root invocation with one checkpointed nested child graph:
  `rag_agent -> rag_execution -> rag_publish`. `RagExecutionGraph` is compiled
  once with `checkpointer=True`; the removed factory and `.ainvoke()` harness
  can no longer make it a standalone root graph. Test harnesses now create a
  checkpointed parent explicitly, matching production inheritance.
- Made all RAG channels private (`rag_*`) so the child never reads or writes
  the parent conversation transcript. Planning RAG workers use a second
  checkpointed wrapper that receives a canonical `WorkerTask` and emits only a
  typed `WorkerResult`.
- Removed generic RAG tool fallbacks (`ToolNode`, static allowlisting, raw
  executor fallback). A tool call now requires runtime authorization and an
  authenticated executor. The runtime resolves a qualified identity for every
  public and worker call, fails closed for missing identities, re-resolves it
  immediately before execution, and executes with that final resolved map.
- Routed RAG authorization through the shared tool map, HITL payload/decision
  helpers, and standard tool executor. Gated calls now interrupt before the
  batch executes; checkpoint resume supplies the approval decision to the
  nested node.
- Made `dispatch_subagents` a control-schema-only tool. `PlanningLoopMixin`
  intercepts and atomically validates its sole control call before generic
  tool execution. It resolves each task's authenticated scope, and the outer
  workflow emits one `Send` for each accepted task. Invalid dispatches produce
  zero sends.
- Added the production outer topology:
  `planning_dispatch -> Send(planning_worker|planning_rag_worker) ->
  planning_collect -> planning_agent`. Every `Send` carries the bounded
  authenticated request scope (identity, persona, attachments, context, and
  custom definitions). Both worker edges converge on collection, preventing a
  partial collection from racing a sibling worker.
- Removed the live `PlanningWorkerRuntime` RAG root path and the old
  executable planning-tool map path. The residual `planning_subagents.py`
  compatibility harness has no production importer/caller; it remains only
  because older isolated tests still exercise it and is explicitly deferred to
  the later residual-module deletion task.
- Stopped request-scoped custom definitions from mutating the shared
  `SpecialistFactory` registry. Public and worker invocation pass a local
  `definition_override` instead.
- Re-raised `GraphBubbleUp` before `RuntimeModelMiddleware`'s broad recovery
  path and replaced production node-name pause allowlists with pending
  checkpoint interrupts for resume validation and recovery.

### Files changed in this fix round

- `app/ai/graph.py`
- `app/ai/workflow/graph_builder.py`
- `app/ai/workflow/middleware.py`
- `app/ai/workflow/planning_execution.py`
- `app/ai/workflow/planning_loop.py`
- `app/ai/workflow/rag_execution.py`
- `app/ai/workflow/specialists.py`
- `app/ai/workflow/state.py`
- `tests/test_rag_execution_graph.py`
- `tests/test_worker_rag_grounding.py`
- `tests/test_worker_approval_gated_tools.py`
- `tests/test_planning_worker_fanout.py`
- `tests/test_planning_execution_graph.py`
- `tests/test_production_workflow_graph.py`
- `tests/test_hitl_interrupt_payload_recovery.py`
- `tests/test_routing_legacy_removal.py`
- `tests/test_specialist_middleware.py`
- `tests/test_specialist_tool_pipeline.py`

### TDD evidence

#### RED

```powershell
$env:LANGSMITH_TRACING='false'
$env:GEMINI_API_KEY='test-only-not-a-real-key'
& 'C:\Users\ADMIN\Documents\Code Practice\Sample Chatbot\.venv\Scripts\python.exe' -m pytest -q tests/test_worker_rag_grounding.py -x
```

Output: `1 failed in 5.12s`. The new real nested-worker test exposed that the
shared renderer appends a server-source block rather than preserving the old
isolated-loop exact string. A second focused run exposed normalized evidence
record shape (`1 failed, 1 passed in 3.64s`). Assertions were corrected to
test the production invariants (grounded source identity and no unknown
citation), rather than stale compatibility formatting.

#### GREEN

```powershell
$env:LANGSMITH_TRACING='false'
$env:GEMINI_API_KEY='test-only-not-a-real-key'
& 'C:\Users\ADMIN\Documents\Code Practice\Sample Chatbot\.venv\Scripts\python.exe' -m pytest -q tests/test_rag_execution_graph.py tests/test_worker_rag_grounding.py tests/test_worker_approval_gated_tools.py tests/test_planning_worker_fanout.py tests/test_planning_execution_graph.py tests/test_production_workflow_graph.py -x
```

Output: `81 passed in 10.44s`.

```powershell
$env:LANGSMITH_TRACING='false'
$env:GEMINI_API_KEY='test-only-not-a-real-key'
& 'C:\Users\ADMIN\Documents\Code Practice\Sample Chatbot\.venv\Scripts\python.exe' -m pytest -q tests/test_routing_legacy_removal.py -x
```

Output: `29 passed in 23.99s`.

```powershell
$env:LANGSMITH_TRACING='false'
$env:GEMINI_API_KEY='test-only-not-a-real-key'
& 'C:\Users\ADMIN\Documents\Code Practice\Sample Chatbot\.venv\Scripts\python.exe' -m pytest -q tests/test_hitl_interrupt_payload_recovery.py tests/test_specialist_middleware.py tests/test_specialist_tool_pipeline.py -x
```

Output: `32 passed in 24.43s`.

```powershell
$env:LANGSMITH_TRACING='false'
$env:GEMINI_API_KEY='test-only-not-a-real-key'
& 'C:\Users\ADMIN\Documents\Code Practice\Sample Chatbot\.venv\Scripts\python.exe' -m pytest -q tests/test_custom_agents_planning.py -x
```

Output: `7 passed in 20.85s`.

```powershell
& 'C:\Users\ADMIN\Documents\Code Practice\Sample Chatbot\.venv\Scripts\python.exe' -m ruff check app/ai/graph.py app/ai/workflow/graph_builder.py app/ai/workflow/middleware.py app/ai/workflow/planning_execution.py app/ai/workflow/planning_loop.py app/ai/workflow/rag_execution.py app/ai/workflow/specialists.py app/ai/workflow/state.py tests/test_rag_execution_graph.py tests/test_worker_rag_grounding.py tests/test_worker_approval_gated_tools.py tests/test_planning_worker_fanout.py tests/test_planning_execution_graph.py tests/test_production_workflow_graph.py tests/test_hitl_interrupt_payload_recovery.py tests/test_routing_legacy_removal.py tests/test_specialist_middleware.py tests/test_specialist_tool_pipeline.py tests/test_custom_agents_planning.py
```

Output: `All checks passed!`; `git diff --check` also passed.

### Self-review

- Verified no live production workflow import references
  `PlanningSubagentDispatcher` or `create_dispatch_subagents_tool`; Planning
  control cannot reach `execute_tool_calls`.
- Verified `Send.arg` includes authenticated scope, no task truncation occurs,
  and both ordinary and RAG workers flow to a join-style collection node.
- Verified RAG has no factory, root invocation, generic `ToolNode`, static
  allowed-call fallback, or raw executor fallback.
- Verified RAG worker/public HITL pauses come from pending checkpoint
  interrupts and that resume no longer trusts node-name allowlists.
- Verified custom definitions remain invocation-local and `GraphBubbleUp`
  escapes model recovery.

### Concerns

- The environment intermittently prints a Windows `pyarrow` access-violation
  traceback while importing optional sentence-transformer dependencies. The
  focused pytest processes still exited successfully with the pass counts
  above; this is pre-existing environment noise, not a test failure.
- `app/ai/planning_subagents.py` and the old isolated-worker routine remain
  as unimported compatibility/test residuals. No production topology reaches
  them; removal is deferred by the stated later cleanup because older test
  modules still import them.
