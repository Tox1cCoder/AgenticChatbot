# Web research rollout

Canonical web research is controlled by `WEB_RESEARCH_ENABLED`. Keep the flag
enabled only after the focused web matrix, non-live suite, and deterministic
evaluation pass.

## Tavily

`web_search` and `web_open` call Tavily through its Python SDK, inside the API and
worker processes. There is no Tavily MCP server any more.

| Setting | Default | Effect |
|---|---|---|
| `WEB_RESEARCH_TAVILY_ENABLED` | `true` | `false` keeps Tavily off even with a key configured. Image search is separate. |
| `TAVILY_API_KEY` | empty | Without a key, Tavily is off. |
| `TAVILY_SEARCH_MAX_RESULTS` | `10` | Highest number of results one search may ask for. |
| `TAVILY_EXTRACT_MAX_URLS` | `5` | Highest number of pages in one request. Further pages are reported as `page_open_limit`. |
| `TAVILY_EXTRACT_DEFAULT_DEPTH`, `TAVILY_EXTRACT_DEFAULT_FORMAT`, `TAVILY_EXTRACT_TIMEOUT_SECONDS` | `basic`, `markdown`, `20` | How pages are read. |

`WEB_RESEARCH_ENABLED`, the agent allowlists and the client-only scope apply as before.
In a non-empty `CHAT_AGENT_ALLOWED_TOOLS` or `SEARCH_AGENT_ALLOWED_TOOLS`, `tavily` allows
both operations, `tavily_search` allows searching and `tavily_extract` allows opening pages.
With Tavily off, both tools report `provider_unavailable`.

### Upgrading from the bundled Tavily server

Do these before the new version starts:

1. Look at the `tavily` entry in the deployed `app/ai/mcp_config.json`. If
   `enabledByDefault` is `false`, or the entry was removed, set
   `WEB_RESEARCH_TAVILY_ENABLED=false`. Otherwise the key alone would switch Tavily on.
2. If the entry had its own `env`, `command` or `url`, compare it with the settings above. The
   app now uses only `TAVILY_API_KEY` from its settings and `https://api.tavily.com`. The SDK
   still honours the `TAVILY_HTTP_PROXY` and `TAVILY_HTTPS_PROXY` environment variables. A
   deployment that must use another endpoint has no equivalent setting: keep Tavily off there.
3. If you merge a customized `mcp_config.json`, delete the entry. Its script no longer exists.

Who used the bundled server's tools, and what replaces them:

| Tool | Used by | Now |
|---|---|---|
| `tavily_search` | `web_search`, raw provider diagnostics | `web_search` through the SDK |
| `tavily_extract` | `web_open`, raw provider diagnostics | `web_open` through the SDK |
| `tavily_map`, `tavily_crawl` | Models that found them with `tool_search`, on the server or a device | Removed. Add Tavily's official MCP server if you need them. |

The name `tavily` is no longer reserved, so an official server can use it. Its
`tavily_search` and `tavily_extract` stay hidden from ordinary agents, as before. The app no
longer copies `TAVILY_API_KEY` into the environment of MCP servers. Give a server its own key
in its `env`.

`TAVILY_SEARCH_DEFAULT_MAX_RESULTS`, `TAVILY_SEARCH_DEFAULT_DEPTH`,
`TAVILY_SEARCH_AUTO_PARAMETERS`, `TAVILY_MAP_*` and `TAVILY_CRAWL_*` are gone. They only
affected direct calls to the bundled server, and are ignored if still set.

Device bundles built from this version have no Tavily server either. A device's saved
on/off choice for it is ignored.

## Brave image search

`web_search` looks for images by calling Brave's API itself. There is no Brave MCP server
any more. Without Brave, answers have no web images; text search is not affected.

| Setting | Default | Effect |
|---|---|---|
| `WEB_RESEARCH_BRAVE_ENABLED` | `true` | `false` keeps Brave off even with a key configured. |
| `BRAVE_SEARCH_API_KEY` | empty | Without a key, Brave is off. |
| `BRAVE_IMAGE_SEARCH_MAX_COUNT` | `20` | Lowers the 10 results one search asks for. |
| `BRAVE_IMAGE_SEARCH_TIMEOUT_SECONDS` | `2.5` | How long one request may take. |

In a non-empty agent allowlist, `brave_image_search` allows it. Safe search is always `strict`.

Before upgrading from the bundled server, look at the `brave_image_search` entry in the
deployed `app/ai/mcp_config.json`. If it is switched off or was removed, set
`WEB_RESEARCH_BRAVE_ENABLED=false`; otherwise the key alone would switch Brave on. If you merge
a customized file, delete the entry. The only user of the server was `web_search`: its tool was
hidden from every agent, and still is when another server offers one with that name.
`BRAVE_SEARCH_API_KEY` is no longer copied into the environment of MCP servers.
`BRAVE_IMAGE_SEARCH_DEFAULT_COUNT` and `BRAVE_IMAGE_SEARCH_DEFAULT_SAFESEARCH` never reached
`web_search`; they are gone and are ignored if still set.

## Evidence and publication

The answer model receives only MIME-validated, dimension-checked image bytes,
downscaled to a 512px preview for selection; the full-size rendition is what
gets published. Candidate metadata is private. A web image is published only
when the model selects its `I#` token; no token means no image. Web-answer text
remains buffered until completion validation, with transient draft text visible during generation.
Selected images retain their source-page attribution without requiring a
separate prose citation. Factual research still requires a citation to admitted
text evidence; image attribution does not satisfy that policy.

Prepared image labels and pixels are sent on every answer-model attempt,
including fallback. Model-name rules and cached `supports_vision` flags do not
filter web evidence. A provider that rejects image inputs uses the existing
provider error handling.

Chat and search proactively request visual evidence when seeing the subject
helps with recognition, layout, or visible differences, even when the factual
answer is already known. Select distinct useful views beside the passages they
explain after inspecting their pixels. A source-page link alone does not display an image.
Text-only requests, irrelevant candidates, and answers without a useful visual
remain text-only.

Chat and Search can author static visuals in the final model call using a
single-line `<!--rich:visual:{...}-->` declaration. The content uses the existing
`AnswerVisualSpec` schema. Grounding validates the content, resolves admitted
evidence, and replaces it with a server-issued marker and the usual public
descriptor. Stream filters withhold the declaration. Invalid or unavailable
declarations are removed. Terminal reconciliation replaces the streamed prose
with the compiled placement, including Chat turns that never searched the web
and clients receiving Markdown fallbacks. The existing authoring tool remains
executable for checkpointed calls. Requests retain the existing capability flags.

Use `text_queries` for up to four independent factual questions on one
`web_search` call. Retrieval runs concurrently with image discovery. Source
admission alternates among the text result sets within the existing per-search
source limit, keeping partial results when one query fails. The original
`query` field continues to support single searches. Image-only requests use
`search_text=false`.

Search and opened excerpts share a 12,000-character budget, with at most 3,000
characters per source. Short image descriptions leave their unused share for
the factual passages. If a text result matches an image page already in the
registry, its factual excerpt replaces the attribution description under the
same source ID and is returned in that operation's evidence. Opened passages
are retained rather than overwritten by a subsequent search snippet.

## Image discovery

Brave image search forwards the model's locale as `country` and `search_lang`,
and treats `include_domains` as a restriction: a disallowed-domain result is
dropped, never returned as a fallback. Every entry is normalized to a bare host
first, because the model routinely writes a full URL where a domain was asked
for.

When a domain-restricted search returns fewer than the requested count of
allowed results, the adapter makes **one** supplemental `site:<first allowed
domain>` probe and merges the results, deduplicated by canonical source URL
plus image URL. One probe, not one per domain: Brave's image endpoint has a
2.5s timeout (`brave_image_search_timeout_seconds`) and the free tier allows
roughly one request per second, while the whole tool call shares a 30s soft
timeout with the parallel Tavily text search. Four sequential probes would
spend up to 10s and risk HTTP 429. Worst case is now two calls and ~5s. A
failed probe is logged at warning level with provider, domain and code, and
leaves the already-returned allowed-domain results intact. A batched target
request (below) never makes the probe.

## Named image targets

For an answer with several entries that each gain from their own picture, the
model passes `image_targets` to `web_search` instead of `image_query`: 2-6
`{label, query}` entries in answer order. Labels and queries are trimmed and
must be distinct after case folding and whitespace collapsing; a single
subject or one group image uses `image_query`. The server runs one Brave
Image Search per target and runs the optional Tavily text search alongside
them. Pass `search_text=false` when the tool is only gathering illustrations.
Image pages still receive source IDs, and a later factual search can use the
same query. A turn that leaves the illustrations unused can finish without
inventing a reason to cite them.

| Limit | Value | Outcome when hit |
|---|---|---|
| Targets per batch | 2-6 | Tool input rejected before any provider call |
| Batched Brave attempts per research session | 6, failed attempts included | `image_search`/`image_target_limit`; completed cohorts kept |
| Start spacing | 1 request in flight with 1.2 seconds between starts | Waits count toward the deadline |
| Discovery deadline | 12s from the image branch start | `image_search`/`image_target_deadline`; an in-flight call is cancelled, completed cohorts kept |
| Rate limit | Brave `rate_limit` | Retry that target once if the reported reset fits the remaining time and attempts. Keep completed cohorts when the batch ends. |
| Active vision window | `gallery` (8) | Batches always use the gallery window; existing download, byte, and fetch limits still apply |

Each target normally takes one attempt. A target the session already sent
with the same allowed domains and locale is not sent again; its held cohort is
reused. A change of `include_domains` or `locale` searches the target afresh,
because Brave filters on both and a cached unrestricted cohort would carry
pages the restriction excludes. The batch's normalized target queries (and
its locale) join the search deduplication scope, so a completed batch is
refused as `duplicate_query` but a batch naming other subjects is not. A batch
that ended with targets still searchable (cut off by the deadline, a rate
limit, or open breakers, with session attempts left) counts as a search but
does not block an unchanged resubmission: that retry searches only the open
targets, reuses the held cohorts, and skips the text call when the first
attempt's text completed.

Cohorts are admitted round-robin -- each round admits every target's next
*eligible* candidate, so a candidate another target already claimed in this
search, or one retained under a different subject, is stepped past within the
same round rather than costing the target its turn at catalog capacity. They
are ranked in passes across targets, so the first six previews cover up to six
targets in order before any target gets a second slot. A rejected fetch or a
duplicate digest is excluded before ranking, so that target's next candidate
fills its slot within the per-search fetch budget
(`web_research_max_candidate_pool`). Spare slots go to a target's next
candidate, then to older usable images.

Each candidate label carries `Requested subject` and `Requested visual`, and
retained images keep the subject they were first shown under together with
their original `I#` and `S#`. A batch replaces the single `IMAGE TARGET` line
with an `IMAGE TARGETS` instruction: check the pixels against the label,
place distinct useful images beside the passages they explain, and omit an entry's image when none
matches. Target labels, queries, candidate URLs and previews stay in the
private evidence message; the tool result reports only aggregate counts and
failure codes.

### Diagnosing a missing per-subject image

1. Tool result `failures`: `image_target_limit` (session spent its six
   attempts), `image_target_deadline` (12s elapsed), or `rate_limit` (Brave
   refused) each end the batch; later targets were never searched. In
   aggregate, `web_research_failures_total{operation="image_search",code=...}`
   counts them (codes outside a fixed set collapse to `other`). A target cut
   off by the deadline, a rate limit, or a cancellation is searched again
   when the same batch is resubmitted or a later batch names it; one the
   provider answered (even with nothing) is not re-sent for the same domains
   and locale.
2. `image_fetch` failures and `omitted_image_count`: the target's candidates
   were found but none could be fetched or validated.
3. `image_candidate_count` below the number of targets with no failures: a
   target returned nothing, or every candidate it returned was claimed by an
   earlier target in the batch or is already held under another subject.
4. Everything present but no marker: the model judged the pixels did not match
   the label. That is the intended outcome for a wrong-subject candidate.

## Capacity: catalog, window, registry

Three bounds, deliberately distinct:

| Bound | Setting | Default | What it limits |
|---|---|---|---|
| Per-cohort candidate cap | `web_research_max_candidate_pool` | 8 | Candidates taken from one image search |
| Session catalog | `web_research_max_candidate_catalog` | 24 | Prepared candidates plus the latest search cohort |
| Active vision window | derived from `visual_intent` | 4 (6 for `gallery`) | Images whose pixels reach the answer model |

Text sources and image pages hold **separate** quotas: up to 64 text sources
per turn (5 per search, 8 agentic), plus up to
`web_research_max_candidate_catalog` image pages. Image pages are admitted only
for successfully prepared images, before text admission. Unused raw image
results do not consume citation capacity needed by follow-up searches.

The latest image-search cohort leads the active window, with quality ranking
within that cohort. Older usable images fill spare slots or replace failed
fetches. Previously inspected images remain selectable and composable across
searches with their original `I#`, source and protected media reference. The
evidence message includes text reminders for retained images outside the
window; only active images send pixels again. Retained previews still count
against the model-byte limit, and downloads remain cumulative. Finish releases
all unused media; abort releases all media; an approval pause keeps only
composed-figure dependencies. Uninspected old catalog leftovers are dropped.

`omitted_image_count` counts candidates the session will **never** offer the
model: beyond the per-cohort cap, past catalog capacity, source page
unadmittable, fetch or validation failed, or a duplicate digest. A candidate
held in the catalog but outside the current window is *not* omitted.

## Three views of the source registry

| View | Audience | Contents |
|---|---|---|
| `source_registry.records` | Grounding and `model_context` | Every admitted `S#`, so any token the model was offered resolves |
| `bundle.operation_source_ids` | The tool result | Only what *that* operation newly contributed |
| `session.answer_sources` | The reader | Text pages, opened pages, and image pages backing an active image |

The registry preserves image pages after their images leave the active window,
so their previously offered source IDs still resolve. The published list also
includes any page explicitly cited in the answer.

Tool-result snippets are bounded by source status: 1,200 characters for a
search result, 3,000 for a page the model deliberately opened. The worst case
for one operation (an agentic open of 4 pages) is 12,000 characters, under
`tool_result_offload_threshold_chars` (16,000), so a deep read stays in the
transcript instead of being offloaded to a blob.

A search snippet now lives only in the tool transcript; the synthetic evidence
message carries the `S#` mapping without repeating it. A deliberately opened
page is protected by a 1,500-character excerpt in that message, but a search
snippet is not, so text evidence depends on tool messages surviving later
trimming or summarisation.

### When a search adds nothing

Both web tools report `page_opens_remaining` for the current turn. Use it
to prioritize pages that address gaps in the search evidence.

The text quota is **per turn**, not per search. Once it is full, a further
`web_search` cannot admit anything, so the session refuses it before spending a
provider round trip and reports
`failures: [{operation: "search", code: "source_quota_exhausted"}]` with
`status: partial`. A visual search still runs — only the text half is
exhausted, and the image cohort has its own quota.

This exists because an empty delta reported as `status: success, failures: []`
is indistinguishable from a provider that genuinely found nothing. Between
2026-09-17 and 2026-09-22 it was reported exactly that way, and the observed
result was a model that reworded and re-searched up to eight times and then
answered citing nothing, which `WebEvidencePolicy` rejects as
`missing_web_citation`. If you see that failure together with a long run of
`web_search` calls, check the quota signal first.

## Ordering within a search cohort

Within a cohort, candidate ordering starts with resolution adequacy (640px longest
edge), provider confidence, and requested-domain provenance. For named targets,
preview slots also favor different source domains and higher provider rank over
additional pixels. Single-query searches use pixel area before provider rank.
Adequacy leads and provenance sits below it, so a small logo from the named
site cannot displace a large photo from elsewhere.

Nothing in this ordering can tell a team photo from a roster infographic, and a
larger graphic will outrank a smaller photo. Matching the requested *visual
form* is the answer model's job, asked for by the single `IMAGE TARGET` line
prepended to the image blocks with the literal `image_query` (or, for a batch,
by each candidate's `Requested subject` label). Do not add a
visual taxonomy to the ranking to compensate;
`tests/test_web_image_relevance_regressions.py` holds a negative control that
fails if one is introduced.

There is no answer-time fallback that publishes provider links as images.
Publication still requires a validated, model-selected candidate.

The Streamlit transport forwards `answer_preview` operations to the active rich
renderer. Draft text appears while a web answer is being generated, then the
validated text replaces it. Previews never enter the saved partial answer or
approval context. Send, resume, and Continue use the same replacement behavior;
an error clears a visible draft.

## What to inspect when images look wrong

- `brave image domain probe failed` at warning level — the supplemental
  `site:` probe was refused or timed out; broad-call results still stand.
- `omitted_image_count` on the tool result — candidates permanently lost.
- `new_source_count` vs `total_source_count` — an empty `sources` list with a
  non-zero total is a search that returned only pages the turn already knew.
- `image_fetch` failures carry the rejection reason per candidate; an
  `image_search`/`image_source_capacity` failure means a whole cohort was lost.

Monitor bounded operation outcomes together with the existing rich-image,
model, and routing telemetry. Do not add
queries, URLs, titles, user IDs, tenant IDs, or exception text as metric labels.
Scrape `/metrics/web-research`. The existing ten-minute expiry cleanup worker releases
expired pending references; keep its cadence shorter than the configured TTL
and alert when it stops running.

Release check:

```powershell
.venv\Scripts\python.exe -m pytest `
  tests/test_web_research_contracts.py `
  tests/test_web_source_registry.py `
  tests/test_web_research_policy.py `
  tests/test_web_research_providers.py `
  tests/test_web_research_service.py `
  tests/test_web_research_images.py `
  tests/test_web_image_capacity_and_resolution.py `
  tests/test_web_research_tool_session.py `
  tests/test_web_research_model_context.py `
  tests/test_web_grounding.py `
  tests/test_web_source_streaming.py `
  tests/test_web_tool_output_privacy.py `
  tests/test_web_research_output_policy.py `
  tests/test_required_web_streaming.py `
  tests/test_web_research_continuation.py `
  tests/test_web_research_worker_remap.py `
  tests/test_web_research_active_path_inventory.py `
  tests/test_web_research_config.py `
  tests/test_web_research_metrics.py `
  tests/test_web_research_evaluation.py `
  tests/test_web_query_contract.py `
  tests/test_web_published_source_scope.py `
  tests/test_web_image_relevance_regressions.py `
  -q -p no:cacheprovider

# Supplemental deterministic contract scorer; not an end-to-end substitute.
.venv\Scripts\python.exe scripts/evaluate_web_research.py `
  --cases eval/web_research/cases.json `
  --output output/audits/web-research-eval.json
```

Rollback by disabling `WEB_RESEARCH_ENABLED`, or one provider with
`WEB_RESEARCH_TAVILY_ENABLED=false` or `WEB_RESEARCH_BRAVE_ENABLED=false`. Raw Tavily and Brave tools remain excluded from
ordinary agent binding.
