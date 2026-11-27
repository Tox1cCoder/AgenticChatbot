# Per-Subject Inline Web Images Implementation Plan

> Use the repository's implementation and verification workflows when executing this plan. Tasks 1–3 are implemented on `feat/per-subject-inline-web-images` (see Status). Live acceptance is not passed.

**Goal**  
Give readers a relevant, source-backed image next to each answer entry where seeing that subject helps them recognize it or understand a visible difference.

**Architecture**  
Extend `web_search` with an optional ordered list of image targets. Run one Tavily text search and one bounded Brave Image Search per target. Reserve the first candidate slots across targets and use the existing pixel inspection, `I#` selection, citations, and protected image delivery.

**Stack**  
Python, Pydantic, LangChain, LangGraph, Tavily, Brave Image Search, and pytest.

## Status (2026-11-27)

| Item | Result |
| --- | --- |
| Tasks 1–3 | Implemented in `6a75df6d`..`9efc0048`. The newer uncommitted image, grounding, and streaming work from the main working folder was carried in `e1435544`. |
| Restricted follow-up defect | Fixed in `9dc47623` and `bf540ef7`. After an unrestricted image search, a follow-up with `include_domains` showed older off-domain images as active previews, and a restricted search that found nothing still counted them. The latest search's domains now bound the ranked catalog. A restricted search that finds nothing clears the previous search's latest slots. Inspected off-domain images stay held under their original `I#`; uninspected ones are released. Regressions use `create_web_search_tool()`: a restricted follow-up with eligible results, one with zero eligible results, retained inspected images, and selection plus publication afterwards. |
| Review follow-up | A fresh review found that `9dc47623` also cleared the latest slots after an *unrestricted* image search that found nothing. A batch window then lost its per-target order and triggered new downloads. Fixed in `bf540ef7`: only a restricted empty search clears them. |
| Focused matrix (Task 3 command) | 289 passed. The wider 23-module image/streaming set: 461 passed after `bf540ef7`. Ruff clean. |
| Fixture evaluation | `scripts.evaluate_web_research`: passed, 2/2 cases (no target cases in `eval/web_research/cases.json`). |
| Live acceptance | **Not passed.** The model requested `image_targets` without being asked in 3 of 3 runs, but it targeted pairs, groups, or game covers instead of one image per character (see below). |

## Diagnosis

- [The specialist](../../../app/ai/workflow/specialists.py) binds Tavily for text and Brave for images. [The image adapter](../../../app/ai/web_research/providers.py) requests 10 results for a single query. [The research session](../../../app/ai/web_research/service.py) takes up to eight per search by default and orders them by quality signals. [The evidence contract](../../../app/ai/web_research/contracts.py) allows four pixel previews for `figure` and `comparison`, and six for `gallery`.
- In the November 18 replay, a broad Resident Evil query returned 10 Brave candidates. The four previews included Jill Valentine, Jake Muller, and a candidate from an ending explainer. Queries that specified Leon, Jill, and Claire and their games surfaced useful alternatives alongside fan art or cosplay. Four searches exposed 16 distinct previews over the turn, and all 16 scripted selections survived grounding and answer finalization. This measured the pipeline with supplied queries and selections. The live model's decisions for the original prompt are an implementation acceptance check.
- The [answer prompt](../../../app/ai/prompts.py) and [evidence message](../../../app/ai/web_research/model_context.py) both favor one clear image. The evidence message supplies only the latest visual target. Separate targets need separate retrieval and labels so the model can match the right pixels to each answer entry.

## Design choices

1. **Batch named targets through `web_search`.** One tool call can gather factual sources and deliver one candidate per subject in the first inspection pass. The server can enforce coverage, provider budgets, and partial failures.
2. **Guide the model to repeat the existing single-target call.** This is a small prompt change, with additional text searches and tool rounds. Earlier targets compete with the latest search for the active window.
3. **Request more results for a broad query.** This increases the supply of candidates for the same query. Coverage still depends on which subjects appear in the results and survive the ranking.

Use the first approach. The proposed defaults are **two to six targets in one batch, up to six batched provider attempts per research session, and four or six previews under the existing intent limits**. Multi-target requests use the six-preview window. A single-target request continues to use `image_query` and its existing intent behavior. Subjects beyond the first batch can still be explained in prose. The six-target limit controls discovery work in this path.

## Implementation footprint

| Existing code | Change in place |
| --- | --- |
| `create_web_search_tool()` and `WebResearchSession._search()` | Pass the ordered targets through the current tool and run the image batch alongside the single text task. |
| `WebResearchSession._call_chain()` and `BraveImageSearchProvider.search()` | Use the current provider invocation, failure handling, and health accounting. Set one attempt and skip the supplemental domain probe for batched requests. |
| `WebResearchSession._merge_candidates()` and `_ranked_catalog()` | Admit and rank candidates across subjects before giving a subject extra slots. This is where the coverage defect is corrected. |
| `WebResearchSession._prepare_images()` | Continue using its fetch and validation loop. Apply the subject ordering to eligible candidates after a rejected fetch. |
| `model_evidence_blocks()` and `inject_latest_web_evidence()` | Attach the requested target to the existing preview and retained evidence labels. Keep the current grounding and renderer. |

Add one request data type, `ImageSearchTarget`, and one private orchestration method, `_search_image_targets()`. Its responsibility is scheduling requests, accounting for attempts, and keeping completed results if the deadline is reached. Reuse the existing session, provider adapter, candidate catalog, and media lifecycle throughout.

## Constraints

- A target represents an answer entry with a visual purpose. For a character, use the name, game or edition where relevant, and the desired visual form. The same contract applies to products, buildings, or interface elements.
- Use actual pixels to confirm the target, relevant version, and visual form. Prefer an in-game image or official art when illustrating canonical appearance. A fan render, cosplay image, collage, or logo only qualifies when it serves the requested purpose.
- Keep the current image validation, cumulative download and preview byte budgets, protected references, deduplication, and source registry. Every selected web image stays tied to its source. Respect text-only requests.
- Use the existing inline placement and client projection. The acceptance check is an image beside its relevant section in reading order. A side-by-side portrait and prose component would be a separate presentation change.
- Keep target labels, queries, candidate URLs, and previews in the model/tool request or private evidence context. Project aggregate outcomes and bounded failure codes in tool results and metrics. The selected image and citation use the existing public contract.

## Task 1. Add bounded target retrieval to the research session

**Files**  
`app/ai/web_research/contracts.py`, `app/ai/web_research/providers.py`, `app/ai/web_research/service.py`  
Tests in `tests/test_web_research_contracts.py`, `tests/test_web_research_providers.py`, and `tests/test_web_research_service.py`.

- [x] Add failing contract tests for valid six-target input, seven targets, missing or blank fields, duplicate labels or queries, and simultaneous `image_query` and `image_targets`. Preserve the existing single-target tests.
- [x] Add `ImageSearchTarget` with trimmed `label` (1–100 characters) and `query` (2–300 characters) to the research contracts. Add `image_targets: tuple[ImageSearchTarget, ...] = ()` to `ResearchRequest`. Require 2–6 entries when populated and reject a simultaneous nonblank `image_query`. Reject repeated labels or queries using Unicode case folding and collapsed whitespace. Exact matching after normalization allows queries that differ only by a meaningful character name or version.
- [x] Add failing service tests for `_search_image_targets(request)` using a recording image provider, a fake clock, and a cancellable provider call. A six-target batch must make six provider attempts in supplied order. A second batch containing an already-attempted query and new queries may only use remaining slots. Assert that deadline and rate-limit outcomes preserve completed cohorts and that cancellation propagates.
- [x] Implement `_search_image_targets(request: ResearchRequest)` on the session. Keep a set of attempted normalized batch queries and charge a slot immediately before each provider invocation, including failed attempts. Skip an already-attempted query. If a new target cannot start because the six-attempt budget is spent, return `image_target_limit` with the evidence collected so far. Use one Brave request in flight per batch, at least one second between request starts, and a 12-second discovery deadline measured from the start of the image branch. Use the provider chain with one attempt per target and stop on `rate_limit`. On deadline, return `image_target_deadline` and the completed cohorts. Preserve resolver health accounting and cancellation propagation.
- [x] Pass each target to the existing provider as a request copy with `image_query=target.query`, `image_targets=()`, and an internal `allow_image_domain_probe=False` flag. Keep strict domain filtering and locale forwarding. Default the flag to true so existing single-query callers continue to get the supplemental domain probe.

`_search_image_targets()` returns ordered `(ImageSearchTarget, tuple[ProviderImageCandidate, ...])` pairs plus the existing failure and provider tuples. Task 2 calls it under the existing session operation lock.

- [x] Run the three test modules above. Check that successful and partial retrieval stay within the provider budget.

## Task 2. Allocate preview slots across targets

**Files**  
`app/ai/web_research/service.py`, `app/ai/web_research/model_context.py`  
Tests in `tests/test_web_image_capacity_and_resolution.py`, `tests/test_web_image_relevance_regressions.py`, and `tests/test_web_research_model_context.py`.

- [x] Add a deterministic six-target regression using the existing scripted providers and image-service stubs. Target A returns eight large candidates and B through F each return one smaller valid candidate. Assert that the first six pixel blocks cover A through F, in order. Add cases where B's first URL fails and its next valid candidate fills B's slot, where B has no valid candidate and the spare slot goes to a useful alternative, and where two targets return identical image bytes and only one reference is registered. Assert that catalog capacity, byte limits, fetch concurrency, and source quotas still hold. Verify that a prior inspected image retains its original `I#` and target after a later search.
- [x] Dispatch a populated target list from `_search()` to `_search_image_targets()` alongside the single existing text task. Use `gallery` capacity, and include the normalized target queries in the search deduplication scope. Append the queries as separate string elements because `ResearchBudget` serializes the scope as scalar values. Verify one text call per batch, preservation of text sources when the image branch is partial, and release of the search reservation when either branch is cancelled. Reuse held evidence keyed to an already-attempted query where available.
- [x] Update `_merge_candidates()` to admit the cohorts from one batch together and `_ranked_catalog()` to order their eligible candidates in passes across targets. Apply the existing per-cohort pool limit and quality ordering within each cohort. Reuse canonical source-plus-image keys and the existing byte-digest checks. Give each target its first usable slot before allocating extra candidates, within configured capacity. Exclude rejected candidates before building each ranking pass so an affected target's next candidate can fill its slot within the remaining fetch budget. Let previous usable images fill spare slots under the current retention rules. For a candidate shared across targets, allocate it once and allow the other target to use its next candidate.
- [x] Record the originating target on the session's private candidate bookkeeping. In `model_evidence_blocks()`, preserve it in labels for both active previews and previously inspected images, retaining their original `I#` and `S#`. Label example.

  ```text
  Image candidate I4; source S9; 760x1000; domain example.test.
  Requested subject: Jill Valentine. Requested visual: Resident Evil 3 remake in-game portrait.
  ```

- [x] Show the per-candidate requested target for batched evidence and keep the single `IMAGE TARGET` instruction for legacy evidence. Require the model to check that the pixels match the label. Assert labels stay attached to the right pixels when a window is replaced. Reuse the existing middleware that replaces earlier evidence messages on retries.
- [x] Run the three test modules above. Confirm six target labels reach the model with validated pixels and that the existing single-photo, close-up, settings-screen, and retained-image regressions pass.

## Task 3. Teach the model when to use targets and verify publication

**Files**  
`app/ai/prompts.py`, `app/ai/web_tools.py`, `app/ai/web_research/model_context.py`, [the web research runbook](../../operations/web-research-rollout.md)  
Tests in `tests/test_web_research_tool_session.py`, `tests/test_web_research_model_context.py`, `tests/test_web_research_images.py`, and `tests/test_web_grounding.py`.

- [x] Accept `image_targets: tuple[ImageSearchTarget, ...] = ()` on `ProductWebSearchInput` and forward it through the tool coroutine as `ResearchRequest.image_targets`. Apply the same validation at the tool boundary. Exercise `create_web_search_tool().ainvoke()` to verify ordered forwarding and rejection of invalid input before provider work. Assert that the projected result contains aggregate outcomes and excludes the target list, image IDs, and delivery URLs.
- [x] Use a named-target call like this in the tool fixture and the guidance review.

  ```json
  {
    "query": "Resident Evil iconic characters and how Code Veronica relates to Resident Evil 1",
    "objective": "Explain the relationship and illustrate distinct character profiles",
    "visual_intent": "gallery",
    "image_targets": [
      {"label": "Leon S. Kennedy", "query": "Resident Evil 4 remake Leon S. Kennedy in-game portrait"},
      {"label": "Jill Valentine", "query": "Resident Evil 3 remake Jill Valentine in-game portrait"},
      {"label": "Claire Redfield", "query": "Resident Evil 2 remake Claire Redfield in-game portrait"}
    ]
  }
  ```

- [x] Update the shared answering prompt and tool descriptions. For list or comparison entries where individual images improve recognition or explanation, request one target per useful entry in answer order. This applies to implicit visual needs. Use one useful image for a single subject and `image_query` for one targeted or group image. For a batch, prefer one verified image per useful entry, place `[[image:I#]]` beside that entry with a supporting `[[source:S#]]`, and omit an entry's image if a suitable candidate is unavailable. Keep this guidance consistent in the private evidence message.
- [x] Add a pipeline test with six valid targets using the real tool wrapper, session, model-evidence injection, and grounding/publication helpers, with scripted providers and answer text. Assert six independently placed image markers, correct source IDs, and no duplicate image. Add a variant with one intentionally unselected candidate and one unsupported target. Assert that both sections still render as text, the unused media is released at closeout, and raw provider candidates remain private. Exercise inline-rich output and the existing AI SDK compatibility projection.
- [x] Add the new limits, rate-limit and deadline outcomes, and per-subject diagnosis steps to the runbook. Inspect the existing web-research and rich-image telemetry for operation outcomes and record the live evaluation's coverage and timing. Use aggregate counts in the evaluation report.
- [x] Run the focused matrix and fixture-based evaluation.

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/test_web_research_contracts.py tests/test_web_research_tool_session.py tests/test_web_research_providers.py tests/test_web_research_service.py tests/test_web_image_capacity_and_resolution.py tests/test_web_image_relevance_regressions.py tests/test_web_research_model_context.py tests/test_web_research_images.py tests/test_web_grounding.py tests/test_web_tool_output_privacy.py tests/test_source_figure_lifecycle.py tests/test_rich_placement.py tests/test_demo_rich_response.py -q
  $webResearchReport = Join-Path ([System.IO.Path]::GetTempPath()) 'sample-chatbot-web-research-eval.json'
  .\.venv\Scripts\python.exe -m scripts.evaluate_web_research --cases eval/web_research/cases.json --output $webResearchReport
  ```

## Live acceptance

Use a designated test account and the normal chat UI with inline-rich support. For the first case, run the exact Vietnamese prompt in three fresh conversations on the baseline and three after the change, using the same model and settings. Keep the question unchanged so it measures the model's decision to request images proactively.

| Prompt or scenario | Passing behavior |
| --- | --- |
| `các nhân vật tiêu biểu của series RE, và veronica có phải RE1 k` | The answer explains how Code: Veronica relates to RE1. At least two of three updated runs show at least four correct, distinct character images beside the relevant profiles, including runs where the model chooses its own list. If a run contains an image for the wrong character, count that run as a failure. Scripted tests require all six when suitable candidates exist. |
| Compare the visible façades of three named buildings | Images pair with the correct buildings and show their façades. |
| Find an image of one exact control in a settings screen | The selected image shows the requested control and product version if specified. A single request stays on the legacy path. |
| The Resident Evil question with an explicit text-only constraint | The answer includes prose and sources as appropriate. There is no image-provider call or image marker. |
| One target has an unreachable image URL or the provider starts rate-limiting | Healthy targets and the factual answer render. The missing image is omitted. |

For each live run, record the number of useful entries, requested targets, Brave requests, topics represented by the model's inspected previews, correctly placed images, incorrect placements, and total answer time. Verify fresh streaming output and reopened history on the supported client. The fixture checks establish the selection and delivery contract. The live check establishes whether the configured model makes the intended choices.

### Results, 2026-11-27 (updated code only)

Normal application path: the Streamlit frontend's `SidecarSession` (launch token), the sidecar's `/auth/restore` from locally stored credentials, then `/messages/stream` with `inlineRichResponseV1`, `answerVisualsV1`, and `sourceFiguresV1` on. The account's configured models and settings were left unchanged. Each run used a fresh conversation. Raw recordings are in `.codex_logs/live-re-acceptance-{1,2,3,text-only}.json`.

| Run | Requested targets | Brave requests (one per target) | Images placed | Correct placements | Incorrect | First preview / total | History reload |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RE 1 | 2: RE1 cover, Code: Veronica cover | 2 | 1 composed figure (two covers) | 1 figure (correct labels) | 0 | 65.0 s / 78.8 s | same marker |
| RE 2 | 3: "Leon và Claire", "Chris và Jill", "Code Veronica" | 3 | 2 pair images | 2 (Chris + Jill RE1 art; Leon + Claire RE2 key art, checked visually) | 0 | 28.1 s / 46.0 s | same markers |
| RE 3 | 2: main-character group, Code: Veronica cover | 2 | 1 cover | 1 (Code: Veronica section) | caption names the right-hand figure "Steve Burnside"; the pixels show an R.P.D. S.T.A.R.S. vest, which reads as Chris | 57.3 s / 70.3 s | same marker |
| RE text-only (`… Chỉ trả lời bằng chữ, không cần hình ảnh.`) | none | 0 | 0 | — | — | — / 34.9 s | no marker |

- RE prompt: 0 of 3 runs show at least four distinct character images. **Fails** the "2 of 3" gate. The model proactively requested targets and placed what it selected beside the right section, but it chose pairs, groups, or covers instead of one target per profile.
- Text-only row: **passes**. No image-provider call and no marker. The model answered from its own knowledge without a web search.
- The public stream does not show which topics the inspected previews covered. That column needs the private trace.
- Baseline runs were not repeated. The running app serves the main working folder, which already contains the feature. The November 18 replay in Diagnosis is the only baseline.
- Still pending: the façade, settings-screen, and unreachable/rate-limit rows, and a second batch of RE runs once guidance favors one target per profile.
