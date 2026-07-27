# Provider Widget and Trace Repair Design

## Scope

Repair the production regressions in the existing provider-native reasoning,
live-widget, and streaming-trace work without broad unrelated refactoring.

## Root Causes

- The running API and sidecar can serve code older than the checkout. Their
  health responses lacked build identity, so the Models UI, prompt assembly,
  and catalog endpoints continued to expose prior behavior.
- Final Gemini thinking is recorded as `metadata["thinking"]` in the base-agent
  response while persistence and Streamlit render `thinking_summary`. A
  thinking-only response therefore has no persisted trace panel.
- The widget contract correctly advertises an object, but a stale prompt/schema
  process can still lead the model to serialize `initial_state` as a string.
  The server then rejects it before widget creation.
- The Models page updates a selectbox's session-state key after the selectbox
  has been created, which Streamlit reports as a default/session-state warning.

## Design

1. Make the widget tool contract strictly native-object only at every active
   model-facing boundary. Remove legacy string and Python-literal coercion from
   `widget_create` and `widget_update`; malformed calls fail with an explicit
   object-contract error. Keep historical message rendering compatibility in
   renderer-only readers where it is needed to display existing records.
2. Persist a provider-neutral public thought summary under the single canonical
   `thinking_summary` metadata key. The base agent extracts only public
   Gemini thinking blocks, never signatures or private reasoning, and the
   workflow preserves that key through terminal persistence.
3. Keep provider-native reasoning controls enriched on catalog reads and model
   syncs, and add endpoint/UI regression tests for descriptors passed in both
   snake_case and camelCase forms.
4. Initialize and reconcile Streamlit model selector state before the widget
   is constructed. Do not assign to an instantiated widget key.
5. Remove duplicated widget instructions from the main prompt, retaining one
   concise native-object rule plus schema validation as the source of truth.
6. Restart the API, sidecar, and Streamlit only after automated verification;
   confirm their health endpoints expose the current build identity and that
   catalog endpoints include reasoning descriptors.

## Testing

- Regression test that final Gemini `thinking` content is returned as
  `thinking_summary` and renders a thinking-only execution trace.
- Regression test that widget tool schemas have object properties and reject
  serialized state at the direct contract boundary.
- Regression test for native object binding through the conversation wrapper.
- Regression test for Streamlit's selector state helper, ensuring it never
  writes an instantiated widget key.
- Targeted test suites, Ruff, and service health/catalog probes after restart.

## Non-Goals

- Reconstructing prior private chain-of-thought.
- Accepting string widget state in new tool invocations.
- Broad codebase cleanup outside the paths touched by these failures.
