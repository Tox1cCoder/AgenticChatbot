# Provider Widget and Trace Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore automatic native-object widget calls, provider-native reasoning choices, and thinking-only execution traces while removing obsolete widget coercion and the Streamlit selector-state warning.

**Architecture:** The model-facing widget contract is object-only and every active writer uses it. Provider output uses `thinking_summary` as the canonical public trace key. Streamlit seeds selector keys before widgets are instantiated and lets widget state, rather than duplicate defaults, own the selected value.

**Tech Stack:** Python 3.10+, FastAPI, MCP/FastMCP, LangChain, Streamlit, pytest, Ruff.

---

### Task 1: Enforce the native widget-state contract

**Files:**
- Modify: `app/ai/mcp_servers/widgets_server.py`
- Modify: `tests/test_widget_runtime.py`

- [ ] **Step 1: Write failing direct-contract tests**

Replace string-success assertions with tests that call `widget_create` and `widget_update` using JSON strings and assert the error identifies the native-object contract:

```python
with pytest.raises(ValueError, match="initial_state must be an object"):
    await widgets_server.widget_create(session_id="conv", initial_state=json.dumps(_VALID_HTML_STATE))
```

Keep the quote-heavy dictionary test as the positive path and add the equivalent update-string test.

- [ ] **Step 2: Run the focused test to verify it fails**

Run: `python -m pytest -q tests/test_widget_runtime.py::TestWidgetToolHtmlContract`

Expected: FAIL because the current coercion accepts serialized JSON and Python-style literals.

- [ ] **Step 3: Remove legacy invocation coercion**

Delete `ast` and `_coerce_widget_state`. Pass `initial_state` and `state` directly to `validate_html_widget_state`, whose existing validation rejects non-dictionaries. Update docstrings to state that callers must provide an object.

- [ ] **Step 4: Run the focused test to verify it passes**

Run: `python -m pytest -q tests/test_widget_runtime.py::TestWidgetToolHtmlContract`

Expected: PASS, including the large quote-heavy native-object state.

### Task 2: Persist final public thinking under the trace key

**Files:**
- Modify: `app/ai/agents/base_agent.py`
- Modify: `tests/test_runtime_model_overrides.py`

- [ ] **Step 1: Write a failing metadata regression test**

Add a minimal test of the response-metadata construction seam that requires public Gemini thinking to be present under `thinking_summary` and asserts that `thinking` is absent. Use a structured `{"type": "thinking", "thinking": "..."}` block and assert the public summary is preserved.

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest -q tests/test_runtime_model_overrides.py -k thinking_summary`

Expected: FAIL because `BaseAgent` currently writes `metadata["thinking"]`.

- [ ] **Step 3: Make the key canonical**

Change the final-response writer from `metadata["thinking"] = thinking` to `metadata["thinking_summary"] = str(thinking).strip()`. Only write the key for non-empty public content. Do not alter reasoning-summary extraction or surface provider signatures.

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest -q tests/test_runtime_model_overrides.py -k thinking_summary tests/test_thinking_summary_extraction.py tests/test_demo_live_ui_state.py`

Expected: PASS; a thinking-only persisted message reaches the existing trace renderer.

### Task 3: Eliminate duplicate prompt guidance and selector-state warning

**Files:**
- Modify: `app/ai/prompts.py`
- Modify: `demo.py`
- Modify: `tests/test_demo_model_reasoning_controls.py`
- Modify: `tests/test_widget_runtime.py`

- [ ] **Step 1: Write failing source/AST regression tests**

Add tests that assert the chat prompt has exactly one native widget-state rule and that `render_models_view` constructs the catalog-model selectbox without an `index=` default while session state is initialized before construction.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest -q tests/test_demo_model_reasoning_controls.py tests/test_widget_runtime.py -k 'prompt or selector or model'`

Expected: FAIL because the prompt repeats the state instruction and the selectbox receives `index=` while its keyed session value is explicitly set.

- [ ] **Step 3: Make state ownership unambiguous**

Retain one short prompt rule: `Pass widget initial_state/state as one native object; never serialize it as a JSON string.` Remove the redundant example/rule.

In `render_models_view`, compute `model_options`, initialize `model_cfg_model_select_<agent>` before the `st.selectbox` only when its current value is invalid, and call the selectbox with `key=` and `options=` only—no `index=`. This prevents Streamlit from receiving both a widget default and an API-assigned value.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest -q tests/test_demo_model_reasoning_controls.py tests/test_widget_runtime.py -k 'prompt or selector or model'`

Expected: PASS.

### Task 4: Verify catalog controls and remove obsolete compatibility tests

**Files:**
- Modify: `tests/test_provider_reasoning_metadata.py`
- Modify: `tests/test_demo_model_reasoning_controls.py`

- [ ] **Step 1: Write catalog-to-UI regression coverage**

Add a test with a cached `gemini-3.6-flash` catalog entry missing `reasoning_control`; normalize it through `ProviderService._normalize_catalog_metadata`, then assert the Streamlit helper returns `[None, "minimal", "low", "medium", "high"]`.

- [ ] **Step 2: Run the catalog/UI suites**

Run: `python -m pytest -q tests/test_provider_reasoning_metadata.py tests/test_demo_model_reasoning_controls.py tests/test_reasoning_controls.py`

Expected: PASS. This protects cached catalogs and provider aliases without duplicating a client compatibility table.

- [ ] **Step 3: Remove obsolete string-widget compatibility assertions**

Delete tests asserting successful `initial_state=json.dumps(...)`, Python-literal fallback, and legacy string update behavior. Preserve renderer/history tests that only read persisted artifacts.

### Task 5: Full verification and controlled restart

**Files:**
- Verify: `app/ai/mcp_servers/widgets_server.py`
- Verify: `app/ai/agents/base_agent.py`
- Verify: `demo.py`

- [ ] **Step 1: Run the complete targeted regression suite**

Run: `.\.venv\Scripts\python.exe -m pytest -q tests/test_widget_runtime.py tests/test_reasoning_controls.py tests/test_provider_reasoning_metadata.py tests/test_demo_model_reasoning_controls.py tests/test_demo_live_ui_state.py tests/test_thinking_summary_extraction.py tests/test_runtime_model_overrides.py tests/test_graph_stream_projection.py tests/test_graph_streaming_tool_events.py`

Expected: all tests pass.

- [ ] **Step 2: Run static checks**

Run: `.\.venv\Scripts\python.exe -m ruff check app/ai/mcp_servers/widgets_server.py app/ai/agents/base_agent.py app/ai/prompts.py demo.py tests/test_widget_runtime.py tests/test_runtime_model_overrides.py tests/test_demo_model_reasoning_controls.py tests/test_provider_reasoning_metadata.py`

Expected: no lint violations.

- [ ] **Step 3: Commit the repair branch**

Run: `git add app/ai/mcp_servers/widgets_server.py app/ai/agents/base_agent.py app/ai/prompts.py demo.py tests/test_widget_runtime.py tests/test_runtime_model_overrides.py tests/test_demo_model_reasoning_controls.py tests/test_provider_reasoning_metadata.py && git commit -m "fix: restore native widget and thinking traces"`

- [ ] **Step 4: Restart and probe the local services**

Start the API, sidecar, and Streamlit from this branch using the project’s normal commands. Probe `/health` on ports 8000 and 8100 and verify each returns a non-empty `build_sha`; load the Models page and verify the chat catalog-model selector creates without the Session State warning; send an interactive-concept request and confirm `widget_create.initial_state` is an object and a thinking-only response opens the trace panel.
