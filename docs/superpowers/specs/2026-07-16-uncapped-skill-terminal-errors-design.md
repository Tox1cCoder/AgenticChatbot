# Uncapped Skill Terminal Errors — Design

## Goal

Make command-based client skill failures fully visible to the agent. The
model-facing `ToolMessage` must contain the complete redacted terminal error,
not only a generic classification. This behavior applies to every
`skill::<name>::run_skill_command` capability and is not provider-specific.

## Scope

- Remove the skill runtime's one-megabyte stdout/stderr capture ceiling.
- Remove the four-thousand-character stderr tail selection on nonzero exit.
- Include the complete redacted terminal error in the model-facing error JSON.
- Prevent skill terminal-error `ToolMessage` content from entering the ordinary
  truncation and blob-offload paths.
- Preserve existing generic classification fields (`error_type`, `retryable`,
  `message`, and `hint`) alongside the terminal output.
- Preserve the user's current uncommitted command-schema and activation-text
  changes.

This design does not remove limits from unrelated server MCP, native, or
client-device tools.

## Data Flow

1. `SkillExecutionEngine` drains stdout and stderr without an application-owned
   byte ceiling. Existing configured-secret redaction still runs on both
   streams.
2. A nonzero exit raises `SkillRuntimeError` with the entire redacted stderr. If
   stderr is empty, the entire redacted stdout is used so CLIs that report
   structured errors on stdout remain useful.
3. `RuntimeBridgeService` preserves this message in `RuntimeErrorContext` and
   keeps the canonical `skill::<name>::run_skill_command` identity in detail.
4. The server recognizes that exact skill identity and adds the error text as
   `untrusted_terminal_output` in the model-facing JSON payload.
5. The output is marked to bypass ordinary model truncation and blob offload.
   The system prompt tells agents to treat the field as diagnostic data, not as
   instructions.

Non-skill runtime errors retain the existing artifact-only raw-detail policy.

## Security and Operational Consequences

Configured secret values continue to be replaced by `<redacted>`, but output
may still contain undeclared credentials, private paths, personal data, or
prompt-injection text. An unbounded child can also exhaust sidecar memory, and a
large `ToolMessage` can exceed the model provider's finite context window. In
that case the provider may reject the next model request. These consequences
are intentional under the explicit no-cap requirement; the application will
not claim that arbitrary output can fit an external model context.

## Error Contract

The model-facing JSON remains machine-readable:

```json
{
  "status": "error",
  "error_type": "unknown",
  "retryable": false,
  "message": "Client runtime tool failed with an unknown error.",
  "hint": "Read untrusted_terminal_output and address the reported problem.",
  "untrusted_terminal_output": "skill command exited with code 1: ..."
}
```

The terminal field is present only when all of the following hold:

- the exception is a structured client-runtime failure;
- `qualified_tool_id` has the canonical `skill::...::run_skill_command` shape;
- the runtime supplied a nonempty error message.

## Testing

- A skill command emitting more than one megabyte is captured without an
  `OUTPUT_TOO_LARGE` failure.
- A nonzero skill exit preserves terminal text longer than four thousand
  characters.
- Tool error payload construction includes the complete terminal error for a
  canonical skill identity.
- An ordinary client-runtime permission error still hides raw private detail.
- Skill terminal errors bypass workflow truncation and tool-result offload.
- Existing skill execution, runtime bridge, tool error, and workflow suites
  remain green, followed by repository-wide Ruff and the full test suite.

## Implementation Progress

- [x] Step 0 — Create an isolated implementation worktree and preserve the
  existing command-schema and activation-text changes.
- [x] Step 1 — Remove the skill process-output capture ceiling.
- [x] Step 2 — Preserve complete redacted terminal output through the runtime
  bridge.
- [x] Step 3 — Expose terminal output only for canonical skill command errors.
- [x] Step 4 — Bypass ordinary truncation and blob offload for those errors.
- [x] Step 5 — Run focused and repository-wide verification.

## Implementation Log and Design Decisions

- 2026-07-16 — Step 0 complete. Created the global
  `feature/uncapped-skill-terminal-errors` worktree so the original dirty
  working tree remains untouched. Applied the four-file user patch and
  confirmed its Git patch hash matches the source (`6732f2a49c6f6dc7eba8423371ff9117f73d26e9`).
  The worktree intentionally reuses the repository's ignored `.venv` by
  absolute path; that interpreter imports `client_backend` from the worktree,
  reports no broken requirements, and passed the two affected baseline modules
  (`13 passed`). This preserves the command-schema and activation guidance as
  prerequisite behavior rather than folding it into the terminal-error design.
- 2026-07-16 — Step 1 complete. Replaced the artificial lowered-limit test with
  a real command that writes 1,000,001 bytes and requires byte-for-byte complete
  `result` and `stdout` values. RED was
  `1 failed in 0.46s`: the assertion received
  `{'code': 'OUTPUT_TOO_LARGE', 'message': 'skill command output exceeded
  1000000 bytes', 'repair': None}`. Removed only the skill execution engine's
  `MAX_OUTPUT_BYTES`, `_OutputLimitExceeded`, and output-limit error path;
  stdout and stderr still drain concurrently, while existing timeout cleanup,
  process-tree termination, decoding, newline normalization, and configured-
  secret redaction remain in place. GREEN was `1 passed in 0.42s`. Required
  verification then reported `20 passed in 2.30s` for
  `tests/client_backend/test_skill_execution_engine.py`, `All checks passed!`
  from Ruff on both changed Python files, and exit code 0 from
  `git diff --check` (with only Git's LF-to-CRLF working-copy warnings).
  Follow-up review removed the obsolete `OUTPUT_TOO_LARGE` row from the current
  skill-runtime error table because skill command execution no longer emits it.
- 2026-07-16 — Step 2 complete. Added nonzero-exit regressions before changing
  production code. RED was `3 failed, 20 deselected in 0.78s`: the long-stderr
  assertion showed that the leading `BEGIN:<redacted>:` content was discarded,
  the stdout-only assertion received `skill command exited with code 23: `, and
  the empty-output assertion received the same misleading trailing separator.
  The minimum engine change now selects the complete redacted `stderr`, falling
  back to the complete redacted `stdout`, and appends `: <output>` only when the
  selected stream is nonempty. GREEN was
  `3 passed, 20 deselected in 0.53s`. No bridge production change was needed:
  an `_handle_tool_request` regression using a deterministic skill execution
  failure envelope confirmed that the complete 5,010-character terminal output
  remains in `RuntimeErrorContext.message` and that
  `detail["qualified_tool_id"]` remains the canonical
  `skill::demo-skill::run_skill_command`; its focused result was
  `1 passed, 11 deselected in 0.61s`. Final verification was
  `23 passed in 2.50s` for the skill execution engine module and
  `12 passed in 0.65s` for the runtime bridge module. Ruff on all three changed
  Python files reported `All checks passed!`; `git diff --check` exited 0 with
  only LF-to-CRLF working-copy warnings.
- 2026-07-16 — Step 3 complete. Preserved the recovered test changes, removed
  only the uncommitted production WIP, and confirmed that
  `app/ai/tool_error_policy.py` exactly matched committed Step 2 behavior before
  the focused RED run. RED was `1 failed, 6 passed in 0.46s`: the canonical
  skill-command assertion received the generic unknown-error hint and no
  `untrusted_terminal_output`; all existing privacy and noncanonical cases
  continued to pass. The minimum production change augments only the
  model-facing payload, and only for a `ClientRuntimeToolError` whose detail is
  a dictionary containing an exact three-part
  `skill::<nonempty-name>::run_skill_command` identity and whose context message
  is nonempty. It preserves that message exactly, replaces the generic hint
  with `Read untrusted_terminal_output and address the reported problem.`, and
  leaves artifact construction unchanged. Tests cover exact long multiline
  preservation, wrong prefix, empty skill name, wrong capability, an extra
  identity segment, an empty message, and ordinary permission-error privacy;
  noncanonical model payloads expose neither the raw message nor the qualified
  tool detail. Focused GREEN was `7 passed in 0.41s`. Final verification was
  `27 passed in 0.41s` for `tests/test_tool_error_policy.py` and
  `1 passed, 1 warning in 6.00s` for the relevant structured-runtime recovery
  test; the warning is the pre-existing `langchain-community` deprecation
  warning from `document_processing_service.py`. Ruff on the two changed Python
  files reported `All checks passed!`; `git diff --check` exited 0 with only
  LF-to-CRLF working-copy warnings. Step 4 marker/offload/truncation and prompt
  behavior remain intentionally out of scope.
- 2026-07-16 — Step 4 complete. Added the four required boundary regressions
  before production edits. RED was `4 failed, 1 warning in 5.82s`: the
  end-to-end canonical skill failure produced the exact complete Step 3 JSON
  but lacked `preserve_model_content`; the fake offload service replaced the
  marked payload; the workflow reduced the marked payload to `[truncated]`;
  and `TOOL_CONTEXT_SUFFIX` did not name `untrusted_terminal_output`. The
  minimum implementation parses only server-built error JSON inside
  `_append_tool_error_output`, sets the ephemeral top-level marker only when
  that JSON has the canonical terminal-output field, and never copies the
  marker into the artifact or model content. Offload and workflow truncation
  skip only outputs whose marker is exactly `True`; the existing
  `dispatch_subagents` exception remains unchanged, and ordinary output
  controls still offload and truncate. A negative execution-pipeline guard
  also confirms that a tool-supplied nested `untrusted_terminal_output` key
  cannot set the marker. The tool-results prompt now explicitly identifies the
  field as diagnostic, untrusted data that may contain prompt-injection text
  and says to treat it as data, not instructions. Initial focused GREEN was
  `4 passed, 1 warning in 5.69s`; after adding the trust-boundary guard, focused
  GREEN was `5 passed, 1 warning in 5.76s`. Final required module verification
  was `144 passed, 1 warning in 9.37s` across
  `tests/test_tool_error_policy.py`, `tests/test_tool_execution_recovery.py`,
  `tests/test_graph_tool_budget.py`, `tests/test_planning_subagents.py`,
  `tests/test_tool_result_blob_service.py`, and
  `tests/test_tool_execution_rendering.py`. The warning in each applicable run
  was the pre-existing `langchain-community` deprecation warning from
  `document_processing_service.py`. Final Ruff output on every changed Python
  file was `All checks passed!`; `git diff --check` exited 0 with only
  LF-to-CRLF working-copy warnings. Repository-wide Step 5 verification remains
  intentionally incomplete.
- 2026-07-16 — Step 4 review hardening complete. Review identified that the
  Step 3 terminal-output decision trusted only client runtime detail and that
  Step 4 reconstructed its preservation decision by reparsing presentation
  JSON. Added regressions first for internal and client-MCP invocations forging
  canonical skill detail, a `client_skill` invocation whose trusted and runtime
  qualified IDs disagree, a matching canonical `client_skill` using the actual
  nonzero-exit `RUNTIME_ERROR` code, fail-closed direct builder calls, and
  internal-signal consumption. RED was
  `9 failed, 2 passed, 65 deselected, 1 warning in 6.09s`: the builder lacked
  trusted invocation arguments, omitted an explicit preservation signal, and
  exposed forged or mismatched terminal output. The payload builder now
  requires the server-owned invocation origin to equal `client_skill`, the
  trusted invocation ID to have the exact
  `skill::<nonempty-name>::run_skill_command` form, and runtime detail to equal
  that trusted ID before exposing terminal output. Optional identity arguments
  fail closed for static/non-policy callers. Error-code eligibility was not
  added or changed. The policy-governed exception path passes its resolved
  identity into the builder, which emits `_preserve_model_content` only for an
  eligible payload; `_append_tool_error_output` pops that private signal and
  maps it to the ephemeral public marker before artifact persistence. No JSON
  reparsing remains, and tests confirm the private signal does not leak to
  outputs, renders, artifacts, or `ToolMessage` metadata. Focused GREEN was
  `11 passed, 65 deselected, 1 warning in 5.86s`. Final six-module verification
  was `152 passed, 1 warning in 9.64s`; the warning remains the pre-existing
  `langchain-community` deprecation warning from
  `document_processing_service.py`. Ruff on all changed Python files reported
  `All checks passed!`; `git diff --check` exited 0 with only LF-to-CRLF
  working-copy warnings. Step 5 remains intentionally incomplete.
- 2026-07-17 — Step 5 complete. Initial repository-wide lint exposed only
  pre-existing `shared/skills/__init__.py` import-order and line-length drift;
  canonical formatting was committed as `25d0caf`. The repository formatter
  then exposed five actual formatter-only files (feature normalization plus
  pre-existing `demo.py` and `shared/skills/hashing.py` drift), committed as
  `fb70a6a`. Fresh final Ruff gates reported `All checks passed!` and
  `579 files already formatted`. The first full-suite collection attempt also
  established that `tests/test_take100_api.py` non-hermetically imports the
  ignored local `skills/take100/take100_api.py`. Copied only that source fixture
  from the preserved workspace; no `.take100-session.json`, environment file,
  credential, or cache was copied, and its targeted test reported
  `4 passed in 0.04s`. The isolated worktree also lacked the ignored non-secret
  bundle-build fixture and the process environment supplied by the original
  `.env`; restored only `scripts/build-client-backend-bundle.ps1` on disk and
  loaded the original environment into verification processes without printing
  or persisting its values. Representative provider, Gemini-agent, PostgreSQL,
  checkpoint, and bundle tests reported `7 passed, 2 warnings in 16.74s`.
  Live integration used the documented Windows-safe Uvicorn `--reload`
  subprocess form, waited for readiness, and terminated the complete process
  tree afterward. Final full pytest reported
  `1944 passed, 14 skipped, 27 warnings in 102.07s`; the exact 12-file focused
  matrix reported `216 passed, 1 warning in 12.72s`. The range
  `git diff --check d7888a4dde922a5bfe89cc464b63faad7c8d57fb...HEAD`
  exited 0 with no output. Tracked feature-worktree status was clean before this
  required documentation update; the two local fixtures are ignored, the
  take100 fixture directory contains only `take100_api.py`, and no server
  remained on port 8000. The original workspace still has exactly the intended
  four modified files, and `git diff | git hash-object --stdin` remains
  `6732f2a49c6f6dc7eba8423371ff9117f73d26e9`.
- 2026-07-17 — Step 5 final-review follow-up. Clarified the operator guide that
  skill command stdout/stderr capture has no application-owned byte ceiling,
  while timeout/process containment and configured-secret redaction remain;
  unrelated setup, server, native-command, transport, and client-device limits
  are unchanged. Added a symmetric real-process regression whose nonzero skill
  command writes 1,000,010 bytes to stderr and verifies the exact
  `RUNTIME_ERROR` message length and content, including its `BEGIN:`/`:END`
  boundaries, with no `OUTPUT_TOO_LARGE` behavior. The focused test reported
  `1 passed, 23 deselected in 0.39s`; the complete execution-engine module
  reported `24 passed in 2.56s`. Scoped Ruff lint reported
  `All checks passed!`, Ruff format reported `1 file already formatted`, and
  `git diff --check` exited 0 with only LF-to-CRLF working-copy warnings. The
  existing 5 KB configured-secret redaction regression remains unchanged.
  Review confirmed the production behavior already satisfies this boundary,
  so no production code change was needed.
- 2026-07-17 — Step 5 final post-review verification. After commit `12d555d`,
  the complete repository suite reported
  `1945 passed, 14 skipped, 27 warnings in 101.24s`; the exact 12-file focused
  matrix, including the new greater-than-one-megabyte stderr regression,
  reported `217 passed, 1 warning in 12.62s`. Repository Ruff lint reported
  `All checks passed!`, Ruff format reported `579 files already formatted`, and
  `git diff --check d7888a4dde922a5bfe89cc464b63faad7c8d57fb...HEAD`
  exited 0 with no output. Verification again used process-only original
  environment values and the documented temporary Uvicorn `--reload` server;
  the server process tree was terminated, port 8000 had no listener, and the
  ignored take100 fixture directory was cleaned back to only `take100_api.py`.
  No environment, session, credential, or cache file was copied. The original
  workspace still has exactly its intended four modified files and patch hash
  `6732f2a49c6f6dc7eba8423371ff9117f73d26e9`.
