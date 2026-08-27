# `vendor/` — provenance and every delta from the product

`vendor/app/**` is the Sagitra multi-agent review pipeline, copied from
`claude-latex` at the commit in [`vendor/SOURCE_COMMIT`](vendor/SOURCE_COMMIT)
(branch `review-benchmark`). The product repo itself is **untouched** — no
migration, no schema change, no code change.

**8 of 15 files are byte-identical to the product.** The 7 that differ are
listed below. `python -m src.verify_vendor` re-derives this by diffing every
vendored file against `git show <sha>:backend/<path>`, and **fails** if a file
differs without being documented here, or is documented but turns out identical.

```
python -m src.verify_vendor                              # check all
python -m src.verify_vendor --diff app/review/pipeline.py  # inspect one
```

Verbatim: `app/review/agents/{novelty,soundness,rigor,clarity}.py`,
`app/review/review_logger.py`, and the three `__init__.py` files.

---

## 1. `app/config.py` — replaced by a shim

**Not a copy.** The product's config is ~420 lines spanning auth, S3, Postgres,
billing, rate limits and the editor/research agents, and it **raises at import
time** if `JWT_SECRET` is unset or under 32 bytes, or `ADMIN_PASSWORD` is the
public default (`config.py:77-109`, fired by `settings = Settings()` at `:418`).
Importing it would mean satisfying production auth config to run a benchmark.

The shim exposes exactly the **15 attributes the review path reads** — derived by
grepping every `settings.<attr>` access across the vendored modules — and nothing
else, so a setting we overlooked raises `AttributeError` loudly instead of
silently defaulting. Values come from `config.yaml`'s `vendor:` block plus
`OPENROUTER_API_KEY` / `OPENALEX_MAILTO`.

`use_existing_cache` is a **constant `False`**, not a default: see §2.

## 2. `app/review/pipeline.py` — no-IO variant

Every computation is unchanged. The four specialists, `digest_benchmarks`,
`deduplicate_findings`, `_compute_overall_score`, `_score_deduplicated`,
`run_meta_reviewer`, `calibrate_score`, `_verdict_from_score` and
`_assign_ids_and_sort` are all as shipped. What was removed:

| Removed | Why it cannot change the review |
|---|---|
| `redis.asyncio` connection, publishes, `aclose` | publish-only; no consumer in-process |
| Six `AsyncSessionLocal` blocks | each is `db.get(Review, id)` → mutate columns → `commit`; a pure write sink |
| `publish_event` body → in-memory list | all 26 call sites are awaited for effect only, and every downstream consumer is `if on_event:`-guarded with a `None` default |
| Knowledge-base build | inside `try/except`, ran *after* the result was complete and persisted; powers the review chatbot. Also the sole reason `numpy`/`rank_bm25`/`openai` would need vendoring |
| `record_usage` billing loop | in `finally`, each call already `except: pass`. `TokenTracker.usage_payload()` carries strictly more |
| `await asyncio.sleep(1.5)` | "wait for frontend WebSocket to connect" — pure latency |
| Cache read **and** write | see below |

`run_review_pipeline` now **returns** a `ReviewOutcome` (findings, strengths,
dimension_scores, meta, benchmarks, tracker, events) instead of `None`.

**On the cache.** `_cache_slug` keys only on `slug(topic + venue)`, so two
different papers submitted to the same venue collide, and a hit returns a
*previous paper's* review having made zero LLM calls. In a benchmark that is
silent contamination of both the overlap metric and the cost table, so the path
is deleted outright rather than left behind a flag that could be flipped back on.

## 3. `app/review/agents/base.py` — real token counts

`get_llm()` passes `stream_usage=True`; `TokenTracker.track()` also reads
LangChain's `usage_metadata`; `stream_llm` keeps the usage-bearing chunk
explicitly instead of assuming it is the last one. Adds `usage_payload()`.

**Why it matters:** all four specialist agents stream, and streamed chunks carry
usage only in `usage_metadata`, only when `stream_usage` is on. Without this each
specialist records `0/0` — so a per-review cost figure omits the bulk of the
work. This is a measurement fix; generated content is unaffected.

> This is also a **live bug in the product**: `token_usage` rows and the
> credit accounting derived from them are undercounting review cost today.

### 3b. `safe_parse_json` — recover structurally incomplete responses

Adds `_close_unterminated()`, tried after the existing repairs: it closes
containers the model left open and drops a half-written trailing token. It only
ever appends closers and truncates — it never invents a value, so a recovered
object contains exactly what the model wrote. Genuine garbage still returns
`{}` / `[]` as before. The extraction step no longer gives up when the closing
brace is missing entirely (a response cut at the token limit).

**Why it matters — measured on run `20260822-153833`.** The meta-reviewer
returned `iclr_rating: 5`, `iclr_decision: "reject"`, a 949-char summary, 4
strengths and 5 weaknesses. Its `weaknesses` array was never closed. Every
existing repair assumes balanced delimiters, so the entire object was discarded
and `MetaRecommendation` fell back to defaults: **empty summary, no strengths,
no weaknesses, null rating**. The same run lost the dedup merge the same way
(`15 → 0 strengths`, saved only by the fallback-to-originals guard).

With the repair, all six fields parse from that exact stored response.

> This is also a **live bug in the product**. A single missing bracket from the
> model silently ships a review with an empty summary and no listed strengths or
> weaknesses. It is not rare: it hit two of the three large-JSON stages in one
> run.

For the benchmark specifically, discarding the rating makes metrics 7 and 8
unmeasurable for the multi-agent system while the single-agent baseline — whose
score arrives in a tiny separate JSON object that is trivially parseable — is
unaffected. That asymmetry is a harness artifact, not an architectural
difference, so it had to go.

## 4. `app/review/agents/meta_reviewer.py` + 5. `app/review/schemas.py` — scoring

**The prompt is now opt-in, and `vendor` is the default.** `SYSTEM_PROMPT` was
renamed `VENDOR_SYSTEM_PROMPT` and restored to the product's text
**byte-for-byte** — `src.selftest` asserts that equality on every run.
`ICLR_SYSTEM_PROMPT` is derived from it by splicing back two blocks
(`_ICLR_JSON_FIELDS`, `_ICLR_RULES`), so the shared text has exactly one
definition and the selftest checks that removing the two blocks reproduces the
vendor prompt exactly. `meta_system_prompt()` picks between them from
`vendor.meta_prompt` in config.yaml.

Under the default (`"vendor"`) the meta-reviewer is asked nothing it would not
be asked in production, and the paper's 1–10 score is derived instead:

```
iclr = 1 + (sagitra − 1) × (10 − 1) / (5 − 1) = 1 + (sagitra − 1) × 9/4
```

Two scores come out of this, reported side by side and never blended — see
`src/sagitra_runner.py`:

* **meta** — the product's own 0–5 `overall`, rescaled. Post-synthesis,
  post-calibrator: the number the product ships.
* **agents** — the four specialists' dimension scores averaged, then rescaled.
  Bypasses the meta-reviewer entirely, so it shows what the panel concluded
  before synthesis could move it.

`iclr_rating` / `iclr_decision` remain as nullable additive fields, populated
only under `meta_prompt: "iclr"`. A third additive field, `overall_raw`, holds
`overall` from before the calibrator overwrote it in place — otherwise the
calibrator's contribution is unrecoverable from the result.

**Why not just ask for 1–10 always:** `overall` is hard-clamped to `[1.0, 4.5]`,
so the rescaled score tops out at **8.875** and can never say "clear accept".
That ceiling is a real property of the product. Rescaling makes it visible;
asking the model for a fresh 1–10 rating hides it behind a benchmark-only prompt
that production never runs. Both variants stay measurable, so the choice is a
config line rather than a fork.

### 5b. `benchmark_fetch.py` — never cite the paper under review

Adds `is_paper_under_review()` / `drop_self_retrievals()`, applied at the two
points every candidate passes through: `_llm_filter_papers` (passes 1–4) and the
venue pass's own dedup loop. Candidates are dropped **before** the LLM filter, so
the model cannot select the paper and we do not pay to have it considered. Each
drop is printed and written to the review log with its reason.

**Why it matters — measured on run `20260822-153833`.** Pass 1 searches the
paper's exact title. Every ICLR submission is public on OpenReview and indexed by
Scholar, so the top hit *is* the submission — and the LLM filter accepted it as
benchmark **PL1 of its own review**, linking to the paper's own proceedings page.
The novelty agent was then asked whether the work was novel while holding a copy
of the work. Replayed against the 30 stored benchmarks from that run, the block
removes exactly that one and keeps the other 29.

Detection is layered, because Scholar mangles titles:

| Layer | Catches |
|---|---|
| normalized title equality (case, accents, punctuation folded) | the common case |
| ellipsis-truncated prefix | `"Neon: Negative Extrapolation From Self-Training Improves Imag…"` |
| `rapidfuzz.ratio ≥ 92` | dropped leading word, minor rewording |
| abstract-opening similarity ≥ 90 | renamed between preprint and submission |

A prefix match counts **only** with a visible ellipsis. Plenty of genuine prior
work has a title that is a prefix of the paper's — "Scaling Laws for Neural
Language Models" under "…Revisited" agrees on 80% of its length — and dropping
the key related work would make the novelty agent call a paper novel for the
wrong reason. `src.selftest` pins 6 blocked shapes and 5 that must survive.

### 5c. `schemas.py` — parse tolerance on two model-authored fields

**Parsing only. No change to what any agent is asked or how any score is
computed.** Two fields were strict enough that a single off-type value from the
model discarded every finding the agent had produced:

| Field | Was | Now | What the model actually emitted |
|---|---|---|---|
| `AtomicFinding.line` | `int \| None` | `int \| str \| None` | `"Table 1 and fine-tuning results"` |
| `relatedBenchmarks[i]` | `str` | coerced via `str()` | `1` instead of `"PL1"` |

**Why it had to change — measured on run `full50-20260827-170520`.** Pydantic
rejects the whole object on one bad field, so `rigor` and `soundness`
respectively returned nothing, `run_agent_with_events` recorded them in
`failed_agents`, and `sagitra_runner` then refused — correctly — to store a
three-agent review as a four-agent result. **Two of the first four papers lost
their entire multi-agent arm.** Their single-agent arm succeeded, so the loss was
asymmetric: MA would have been scored on a systematically easier subset than SA,
which no post-hoc correction can undo.

Neither widening invents data. `line` is written from model output and rendered,
never read arithmetically, so keeping the prose locator is lossless. The only
reader of `relatedBenchmarks` is `review_logger.py:180`, which does
`", ".join(...)` — coercion is precisely what that call already assumes.

The four specialist agent files stay **byte-identical to the product**; the
findings recovered here are ones they had already generated and that strict
validation was throwing away.

`src/controls.py:self_hit_audit` verifies the result **by a different signal** —
the OpenReview forum id in the benchmark's link, which is our `paper_id`. A check
that re-ran the same predicate would report zero whether or not the blocker
works. `run_pilot.py` fails the run loudly if it ever finds a leak.

> This is a **live product bug** as well: Sagitra will currently cite an author's
> own submission back at them as related work, and reach its public record —
> reviews, scores, decision — while reviewing it.

## 5c. The four specialist agents — retrieval-context ablation

Two lines change in each of `novelty.py`, `soundness.py`, `rigor.py`,
`clarity.py`: the system and user prompts are built by
`base.agent_system_prompt()` / `base.agent_user_prompt()` instead of inline.
**No prompt text is edited.** Both helpers are identity functions unless the
ablation is active, and `src.selftest` asserts byte-equality with the product's
prompts on the control arm every run.

| `vendor.agent_context` | Pipeline | Agent prompt |
|---|---|---|
| `"digest"` (default) | retrieve → digest → CONTEXT | shipped, byte-identical |
| `"none"` | retrieval and digest **skipped** | no CONTEXT block; citation protocol removed |

Selected per call via `review_paper(agent_context=...)` and held in a
`ContextVar`, so both arms can run in one invocation and concurrent papers on
different threads cannot leak one arm's setting into the other's agents (the
selftest runs both arms in parallel threads and checks this).

**Why the citation rules leave with the context.** The agents are told "EVERY
body field MUST cite at least one benchmark paper inline using the exact IDs
from context". With no context that is unsatisfiable — the model either
fabricates IDs or spends its output apologising, and the arm would then differ
from the control by *prompt coherence* rather than by *retrieval*. That is a
confound, not an ablation. The same demand also appears inside the JSON schema
(`"body": "...MUST cite benchmarks inline as [PL1], [PG3]..."`,
`"relatedBenchmarks": ["PG3", "PL1"]`), so those clauses are scrubbed too and
`relatedBenchmarks` stays in the schema but empties. Every other field
description, the role line and the output rules are untouched.

### 5d. The four agents — self-reported dimension score (opt-in)

`vendor.agent_self_score: true` splices one field and one rule into each agent's
system prompt: `"dimension_score": <number 1.0-5.0>`. Purely additive — the
selftest asserts every line of the shipped prompt survives the splice.

**Why.** The shipped per-agent number is not a judgement.
`_score_agent_simple` computes `2.5 + weights(strengths) - weights(weaknesses)`,
clamped to `[1.0, 4.5]`, *after* the model has finished, and the model never
sees it. Its own docstring says "used for live display only". Consequences,
measured on the pilot:

* the score is a **count of severity adjectives**, so an agent that writes five
  careful findings scores lower than one that writes two lazy ones;
* choosing `critical` over `major` moves the final ICLR score by **1.8 points**,
  on what the agent experiences as a wording decision;
* the agents are never told a score exists, that its ceiling is 4.5, or that
  ICLR grades 1-10 — `score`/`rating`/`scale` appear **zero times** in all four
  agent files.

Both numbers are now stored per agent and metric 8 reports them as separate
score variants, `agents` (formula) and `agents_llm` (self-reported), rescaled
against their own bounds — `[1.0, 4.5]` for the clamped formula, `[1.0, 5.0]`
for the self-report, which can use its full scale. The run therefore *measures*
which tracks human ratings rather than assuming.

**Cost.** With this on, the control arm is "the product plus one output field",
not the product byte-for-byte. Asking for a holistic score may also shift how
the agent labels severities — that is exactly what the side-by-side comparison
is there to expose, but it means `S-MA-allDS` numbers are not comparable across
runs with the flag in different states. `agent_self_score` is recorded per
review.

**Why retrieval is skipped rather than run and discarded.** The retrieved papers
reach the agents *only* through the digest → CONTEXT path, and the meta-reviewer
never receives them, so under the ablation nothing consumes them. Skipping keeps
the arm honest about cost and saves the SerpAPI quota (~27 searches per paper)
for the arm that uses it.

## 6. `app/review/benchmark_fetch.py` — OpenAlex replaces Google Scholar

`_search_google_scholar` → `_search_openalex`, returning the **identical dict
shape**, so `_normalize_paper`, the LLM relevance filters and the PL/PG/PM/NL
bucketing are unchanged. All seven call sites updated.

- **No per-key quota.** SerpAPI is 250 searches/key; this study needs ~500+.
  OpenAlex's polite pool is ~100k/day and needs no key.
- **Abstracts inline** as an inverted index, so the Semantic Scholar pass becomes
  a gap-filler rather than a hop every paper makes.
- **Venue filtering** via `_resolve_source_id()` + `filter=locations.source.id:`.
  OpenAlex has **no `display_name` filter on `/works`** — every such form returns
  HTTP 400 — so the venue name must be resolved through `/sources` first.
  `locations` not `primary_location`, because an ICLR paper's primary location is
  usually arXiv or OpenReview (26 vs 199 hits on a sample query). An unresolvable
  venue degrades to unrestricted search rather than failing.
- **`api_key` deliberately not sent.** The `OPENALEX_API_KEY` in the product's
  `.env` returns **HTTP 401 on every request** while the same request keyless
  returns 200. Only `mailto` is sent.
- **Concurrency lock** added around the polite-pool throttle: the product serves
  one review per process, but the benchmark reviews papers concurrently, and the
  bare `_last_openalex_call` global races.

## 7. `app/review/venue_lookup.py` — wrong-venue bug fix

`_multi_score` includes `fuzz.token_set_ratio`, which returns **100 whenever one
string's token set is a subset of the other's**, and `WRatio` scores such subsets
~90 — both above the 85 cutoff. So a short database entry that happens to appear
inside a long conference name wins outright:

| Query | Matched | Actually is |
|---|---|---|
| International Conference on Learning **Representations** | *Representations* | a humanities journal — Cultural Studies, Gender Studies, Q2 |
| International Conference on **Machine Learning** | *Machine Learning* | the Springer journal, not the conference |
| Neural Information Processing Systems | Advances in NeurIPS | correct |

This is not cosmetic. `format_venue_profile()` feeds the result into the context
of **all four specialists and the meta-reviewer**, so the system is told it is
reviewing for a moderate-expectation humanities journal and calibrates its
standards accordingly. Left unfixed it would systematically weaken every
multi-agent review in this study — biasing the headline result *against* Sagitra.

The fix requires comparable token counts between query and candidate
(`min/max >= 0.5`), which rejects the degenerate subset match while preserving
genuine ones. Regression-checked against NeurIPS, JMLR, Nature and TPAMI.

**Consequence to report in the paper:** ICLR is genuinely absent from SCImago
(which indexes journals, not this conference), so the honest result is no match
and the generic persona. Sagitra's venue-calibration feature is therefore inert
for this dataset — a limitation, not a defect.

> Also a **live bug in the product** for any ICLR or ICML submission.

---

## Dependency footprint

The review path needs only: `langchain-core`, `langchain-openai`, `pydantic`,
`httpx`, `rapidfuzz`, plus `pyyaml`/`python-dotenv` for the shim.

Not needed, and therefore not vendored: `sqlalchemy`, `psycopg`, `redis`,
`fastapi`, `uvicorn`, `alembic`, `numpy`, `rank-bm25`, `boto3`, `langgraph`,
`arq`, `slowapi`, `reportlab`, `bcrypt`, `python-jose`.

## Data files

`vendor/data/scimagojr_2025.csv` (11 MB) is required — `venue_lookup` reads it at
import, and a missing file degrades **silently** to the generic persona.
`core_cs_rankings.json` is loaded by the product at import but never called on
the review path, so it is omitted.

---

## Addendum — changes made while validating the pilot run

**`app/review/pipeline.py`** — `ReviewOutcome` gains `log_path`, the
ReviewLogger transcript for that run. The logger names files
`{venue-slug}-{timestamp}.log`, which collides when every paper in a study is
submitted to the same venue; exposing the path lets the harness file each
transcript under its paper.

**`app/review/agents/base.py`** — two log lines hardcoded the fallback model as
`"Sonnet 5"` while the code actually used `settings.fallback_model`. With the
all-DeepSeek profile those messages claimed Sonnet had produced responses that
DeepSeek produced. Misreporting which model generated a response is not
acceptable in a transcript the experiment relies on, so the messages now
interpolate the real value.

### Observed during the run, not changed

DeepSeek returns **empty completions** on a noticeable fraction of the
benchmark-filter and keyword-extraction calls. The pipeline handles this
correctly — `invoke_with_fallback` retries on `fallback_model`, which under the
all-DeepSeek profile is DeepSeek itself — but each retry doubles that call's
token cost and adds latency (filter calls of 26s and 100s were observed). This
is production behaviour and is deliberately left alone; `run_pilot.py` counts
and prints the retries per paper so the effect on cost is visible rather than
hidden.

---

## Addendum 2 — the reasoning-model incompatibility

`deepseek/deepseek-v4-flash-0731` is a **reasoning model** (confirmed against
OpenRouter's `/api/v1/models`). Its thinking tokens count against `max_tokens`
but are never returned in `content`. The pipeline's utility calls were written
for a non-reasoning model and cap at 256–1024 tokens, so the model spends the
whole budget thinking and returns an empty string.

Measured on the real benchmark-filter prompt, 6 attempts each:

| `max_tokens` | reasoning | empty | median latency | output tokens |
|---|---|---|---|---|
| 256 | on | **6/6** | — | `finish_reason=length` |
| 512 | on | 5/6 | — | `finish_reason=length` |
| 1024 | on | 2/6 | — | mixed |
| 2048 | on | 3/6 | — | mixed |
| 4096 | on | 1/6 | 12.5s | 70 – 4096 |
| 256 | **off** | **0/6** | **5.1s** | **2 – 33** |

**In production this is invisible**, because `fallback_model` is Sonnet: every
failed DeepSeek utility call is silently rescued by a Sonnet call. So the
shipped system is not really "DeepSeek for the light calls" — it is "DeepSeek
fails, Sonnet does the work", at Sonnet prices. That is a live cost issue in the
product, independent of this benchmark, and it is why a production review
finishes in 5–6 minutes while an all-DeepSeek one stalls.

### Change

`get_llm()` gains a `reasoning: bool = True` parameter (sends
`extra_body={"reasoning": {"enabled": False}}` when off), and every hardcoded
`max_tokens` in the review path is replaced by a single `DEFAULT_MAX_TOKENS =
100_000`.

The cap is deliberately far above any plausible response. `max_tokens` is a
ceiling, not a reservation: an unused ceiling costs nothing, whereas a low one
silently truncates a review mid-sentence — which is exactly the failure this
whole section is about. The model's own limit is 393,216 completion tokens
(OpenRouter `/api/v1/models`), so 100k stays comfortably inside it. Verified
live: both a reasoning-off utility call and a reasoning-on agent call succeed at
this ceiling with `finish_reason=stop`.

| Stage | reasoning | why |
|---|---|---|
| 4 specialists, dedup merge, meta-reviewer | **on** | this is the actual reviewing |
| benchmark filter, keyword extraction, query reformulation, digest, score calibrator | **off** | mechanical: pick indices, list keywords, emit a number |

`invoke_with_fallback` and `stream_llm` now propagate both the cap and the
reasoning flag into the fallback client, so a retry cannot silently re-enable
reasoning on a call that could not afford it.

Verified through the real code path — 8 consecutive `_llm_filter_papers` calls:
**0 fallbacks, 2.6s median, 108 total output tokens**, against roughly a third
failing and stalls to 90s before the change.

---

## Addendum 3 — live event streaming

`run_review_pipeline` takes an optional `event_hook(event)`, invoked from
`publish_event` for every progress event as it is emitted (wrapped in a bare
`except` — a broken display must never abort a review).

**Why.** In the product these events go to Redis and drive the live UI: the
retrieval progress, each paper found, each agent starting and finishing.
Addendum 1 replaced the Redis publish with an append to a list, which preserves
the *data* but not the *liveness*. The pipeline's own `print()` calls are much
coarser — one before a long LLM call and one after — so a terminal run appears
frozen through exactly the stages that take longest. The hook restores the
streaming without reintroducing any IO dependency.

The harness renders these events with `make_event_printer()` in `run_pilot.py`
and stamps every output line with elapsed time, so a working stage is
distinguishable from a hung one.

---

## Addendum 4 — reference abstracts no longer truncated

Reference ("benchmark") papers are never fetched in full text; their abstract is
the only content the system has about them. Two caps were discarding most of it:

| Cap | Location | Origin |
|---|---|---|
| `abstract[:400]` in `digest_benchmarks` | `agents/base.py` | **product source** — present at `SOURCE_COMMIT` |
| 1,500 chars in `_reconstruct_abstract` | `benchmark_fetch.py` | introduced with the OpenAlex swap |

Both removed; abstracts now flow whole.

**Why the 400 mattered most.** The specialists never see reference abstracts
directly — `format_context_for_agent` gives them the LLM-written *digest* plus a
citation table of `[PL1] "title" (authors, venue year)`. The digest is therefore
the only channel through which any retrieved paper's content reaches a reviewer,
and it was reading ~2 sentences of a typical 1,200-1,800 char abstract: the
opening claim, never the results or limitations. Sampled 5 real OpenAlex records
for "denoising diffusion probabilistic models" — 866, 935, 1,235, 1,322 and
7,906 chars — all five truncated under the old cap.

The 1,500 cap was latent rather than harmful in the product, because the
SerpAPI/Scholar snippets it replaced were short anyway; it would have started
discarding real content now that OpenAlex supplies full abstracts.

### Still true, and not changed here

`_llm_filter_papers` judges candidate relevance from **title, authors, venue,
year and citation count only** — the abstract is fetched and stored but never
shown to the filter. So relevance is decided before any abstract is read. Left
as-is because it is product behaviour and was not part of this request, but it
is the likeliest reason the filter rejects so many candidates outright.

---

## Addendum 5 — OpenAlex latency

`_OPENALEX_TIMEOUT` lowered from 30.0 to 12.0, and `app/config.py` now warns at
import when `OPENALEX_MAILTO` is unset.

In the first pilot roughly a third of OpenAlex calls returned in exactly 31–32s
— a 30s client timeout followed by a fast retry — and retrieval consumed 876s,
**52% of the entire review**. The cause was an empty `OPENALEX_MAILTO`: without
a contact address requests are served from the anonymous pool, where they stall.
With the mailto set, 8 consecutive live calls had a **1.4s median, 2.7s max, and
zero stalls**. The shorter timeout keeps the retry cheap if it happens anyway,
and the startup warning stops the failure being silent.

---

## Addendum 6 — Google Scholar restored as the search backend

`search_backend` config switch: `"google_scholar"` (default) or `"openalex"`.
All seven search call sites now go through a `_search()` dispatcher, so both
backends return the identical dict shape and nothing downstream changed.

**Why revert to Scholar.** Its `source:"<venue>"` operator is a real venue-aware
filter. OpenAlex has no equivalent on `/works` — every `display_name` filter form
returns HTTP 400, so venue filtering there requires resolving a source id first,
and it matches far less. Measured live on ICLR: `model collapse
source:"International Conference on Learning Representations"` returned 10 ICLR
papers, while the unfiltered query returned Nature, NeurIPS and ACL. In the
OpenAlex pilot the equivalent venue pass returned **0**.

**The ICLR search term** is `f'{query} source:"{venue}"'` with `venue` from
`config.yaml`'s `sagitra.venue`, i.e.
`source:"International Conference on Learning Representations"`.

**Quota, and why it was dropped in the first place.** Retrieval issues **27
searches per review** (counted from a stored transcript: 14 venue-filtered, 13
not), so one 250-search SerpAPI key covers about **9 papers** and a 100-paper run
needs ~2,700 searches. `SCHOLAR_SERP_API_KEYS` takes a comma-separated list and
rotates on exhaustion; when every key is spent the run says so and returns no
results rather than silently degrading — a review built on zero retrieved papers
still looks like a successful review.

**Abstract enrichment had to change with it.** Scholar returns ~187-char
snippets, not abstracts. `_enrich_with_abstracts` previously fired only when the
abstract was *empty*, which under OpenAlex was correct, but under Scholar would
have left every reference paper at snippet length — silently undoing Addendum 4.
It now fires whenever the abstract is under `_ABSTRACT_SNIPPET_MAX` (400 chars).
Verified: 185/192/191/186/187 chars in, 185/852/1247/1037/187 out (two had no
Semantic Scholar title match and stay at snippet length).

---

## Addendum 7 — remaining truncations removed

A full audit of every `[:N]` slice in the data path (log formatting excluded)
found two more that changed what the agents reason over:

| Removed | Where | Why it mattered |
|---|---|---|
| `abstract[:2000]` (x2) | `pipeline.py:_extract_abstract` | this abstract is all the keyword extractor, the query reformulator and every relevance filter see of the paper under review, so cutting it degrades which reference papers are found at all |
| `f.fix[:200]` | `agents/base.py:deduplicate_findings` | dedup decides which findings merge and which survive; a clipped fix means merging on partial evidence, and the surviving finding can carry the truncated text |

Also removed in the harness: the annotation sheet clipped `verbatim` to 280
chars and the matcher rationale to 200 — an annotator judging whether two points
mean the same thing was doing it on a partial quote, and that judgement becomes
the instrument's reported F1.

### Verified end to end, on the real oral paper

```
PDF text extracted            : 137,162 chars / 44,095 tokens
 -> multi-agent sees          : 137,162 chars   (paper_excerpt = latex, no slice)
 -> single-agent sees         : 138,968 chars   (paper_token_budget: null)
 -> paper abstract for search :   2,237 chars   (was capped at 2000)
```

### What remains, and why it is not truncation

`keywords[:5]`, `method_keywords[:3]`, `tags[:4]` and `authors[:3] + "et al."`
cap *how many items* are used, not the length of any text. The first two also
set how many searches each pass issues, so raising them multiplies SerpAPI
quota consumption — a cost decision, not a fidelity one. Left as the product
has them.

---

## Addendum 8 — transcript truncation removed

`review_logger.py` clipped each finding's `body` and `fix` to 200 chars with an
ellipsis when writing the agent transcript. That transcript is the record used
to verify what an agent actually produced, so the audit trail stopped exactly
where a finding's reasoning becomes specific. Both are now written in full.

This is the eighth documented delta; `review_logger.py` was previously verbatim.

### Enforcement

`python -m src.audit_truncation` scans `vendor/app/review/**` and `src/*.py` for
slices that shorten text on its way to a model or a human judge, and checks
`data.paper_token_budget` is null. Count limits (`keywords[:5]`) and log
formatting are allow-listed individually with a stated reason. The selftest
fails on any offender, and every run prints the audit result before its summary —
so a reintroduced truncation is visible in the run that it affected, rather than
discovered afterwards.
