# Implementing the Sagitra Multi-Agent Review Evaluation PRD

Status: **implemented**, pending credentials and the DeepSeek price in §6.
Companions: `PRD_multi_agent_review_evaluation.md` (spec), `README.md` (how to
run), `VENDOR_DIFF.md` (what differs from the product and why).

---

## Context

The PRD asks whether Sagitra's multi-agent reviewer overlaps real ICLR reviewer
concerns better than a single-agent LLM reviewer, and at what cost.

The harness was first built to drive Sagitra over HTTP against a running
backend. It now **vendors** the pipeline instead. That decision removed five
blockers at once:

| Blocker (HTTP approach) | After vendoring |
|---|---|
| Alembic migration touching a live DB | gone — no DB |
| Postgres + Redis running | gone |
| Account with the `deep_review` entitlement | gone — no auth |
| Credits for ~250 reviews + raised monthly cap | gone — no billing path |
| Two backends on two ports, polled over HTTP | gone — in-process call |

It also removes the cache-collision hazard, the 1.5s-per-review WebSocket sleep,
and HTTP polling. `claude-latex` is left **completely pristine** — `git status`
clean, no migration, no schema change.

The cost is drift: `vendor/` is a snapshot. Mitigated by pinning the source
commit, documenting all seven deltas in `VENDOR_DIFF.md`, and shipping
`src/verify_vendor.py`, which byte-diffs every vendored file against
`git show <sha>:backend/<path>` and **fails on undocumented drift in either
direction**. That is a stronger reproducibility claim than "we called the running
server", not a weaker one.

---

## 1. Systems

**Comparison A — 100 papers, both on `deepseek/deepseek-v4-flash-0731`**

| ID | Architecture | Model |
|----|--------------|-------|
| `S-MA-allDS` | multi-agent: 4 specialists → dedup → meta-reviewer → calibrator | DeepSeek at **every** stage |
| `S-SA-Liang-DS` | single-agent, Liang's published prompt | DeepSeek |

One model, one variable: architecture. This is exactly PRD §3.2's Table 1
skeleton. Scoping to two systems also **removed a confound** rather than dodging
one: the four-system roster existed only because the shipped product is a
DeepSeek+Sonnet hybrid, which needed bracketing by both constituent models.

`validate_config` refuses to run if any vendored stage model differs from
`sagitra_model`, so the same-model property cannot silently drift.

**Deferred:** `S-SA-Liang-GPT`, `S-SA-Liang-Claude`, `S-MA-prod`, and
Comparison B / Tables 5–6. All stay registered; enabling them is a config change
plus a generation run, not new code. `tables.py` prints an explicit "deferred"
notice rather than rendering empty tables.

---

## 2. The vendored pipeline

`vendor/` mirrors the backend's directory depth, so every
`Path(__file__).parents[2]` idiom resolves identically and imports stay
`from app.review...` — which is what makes the files byte-comparable against the
source. **8 of 15 files are verbatim.** The 7 that differ:

| File | Change |
|---|---|
| `app/config.py` | **shim**, not a copy — the original raises at import without `JWT_SECRET`/`ADMIN_PASSWORD`. Exposes exactly the 15 settings the review path reads; hard-wires `use_existing_cache=False` |
| `app/review/pipeline.py` | Redis, six Postgres write blocks, knowledge-base build, `record_usage` loop, WebSocket sleep and the cache all removed; returns a `ReviewOutcome`. No computation changed |
| `app/review/agents/base.py` | `stream_usage=True` + `usage_metadata` parsing, so the four streaming specialists report real tokens instead of `0/0` |
| `app/review/agents/meta_reviewer.py` | additive `iclr_rating` / `iclr_decision` |
| `app/review/schemas.py` | the two nullable fields backing them |
| `app/review/benchmark_fetch.py` | OpenAlex replaces SerpAPI; concurrency lock on the polite-pool throttle |
| `app/review/venue_lookup.py` | **bug fix** — see below |

### Three bugs found while vendoring

Each was found by running the code, not by reading it. All three are **live in
the product**:

1. **Specialist token counts were always zero.** Streamed chunks carry usage only
   in `usage_metadata`, and only with `stream_usage=True`. The product's
   `token_usage` table and its credit accounting are undercounting review cost by
   the bulk of the work.
2. **`OPENALEX_API_KEY` returns HTTP 401 on every request** while the same
   request keyless returns 200.
3. **Venue lookup matched the wrong venue.** `token_set_ratio` returns 100 for
   any subset match, so *"International Conference on Learning Representations"*
   resolved to ***Representations*, a humanities journal** (Cultural Studies,
   Gender Studies, Q2), and ICML to the Springer journal *Machine Learning*. That
   profile is fed to all four specialists and the meta-reviewer, so the system
   calibrates to the wrong standards. Left unfixed it would have biased this
   study's headline result **against** Sagitra.

Also found and fixed while building the OpenAlex adapter: OpenAlex has **no
`display_name` filter on `/works`** (every form 400s — the venue must be resolved
via `/sources` first), and `locations.source.id` beats `primary_location.source.id`
199 hits to 26 because ICLR papers' primary location is usually arXiv.

---

## 3. Harness

Layout per PRD §13, plus `sagitra_runner.py`, `cost.py`, `verify_vendor.py`,
`selftest.py`, `smoke_vendor.py`. Every stage is idempotent and resumable, keyed
by `paper_id`; failures are reported loudly, never skipped, because a system
missing papers has a different denominator from its comparator.

Fairness rules the code enforces — one frozen instrument at temperature 0;
threshold 7 with greedy one-to-one matching; Sagitra's structured findings
serialized to Liang-format prose so the *same* extractor sees both systems; the
**whole paper to both systems, with nothing truncated anywhere** (enforced by
`src.audit_truncation`, which fails the run on any `[:N]` slice in the data
path); fixed counting direction, A = the system and B = one individual human
reviewer; and USD computed only as tokens × `config.yaml` prices. See README for
the full list.

### The eight metrics

1 precision, 2 recall, 3 F1 on the overlap layer; 4 validity-adjusted precision
and 5 validity rate of extras, both reported at **tau = 3.0 and tau = 4.0**; 6
Krippendorff's ordinal alpha describing the judge panel, reported once; 7
balanced accuracy and 8 score MAE on the paper-level decision. Metric 8 is the
only lower-is-better number. Every per-system cell is a mean with a 95% bootstrap
CI over papers — and because metric 7 is pooled from confusion counts rather than
averaged per paper, its bootstrap resamples PAPERS and rebuilds those counts
inside each iteration.

**The validity panel** (`src/judge.py`) is three models from three different
families — `google/gemini-3.7-flash`, `openai/gpt-5.6-luna`, `z-ai/glm-5.2` —
none of which generated the reviews under test; `validate_config` refuses to run
otherwise. Each judge rates every system point 1–5 for whether it is a real flaw
in the paper, independent of whether a human raised it. **Ratings are stored raw
and never thresholded at write time**, so both tau columns come from one round of
calls. Points with no rating are reported as unjudged, never folded into
`FP_invalid` — missing data and junk are different claims. A point is judged once
per (paper, system, point), not once per reviewer, since validity does not depend
on which reviewer we happen to be comparing against.

---

## 4. Verification performed

| Check | Result |
|---|---|
| `verify_vendor` | 15 files, 7 documented deltas, 8 verbatim — no undocumented drift |
| `validate_config` guards | same-model violation, `sa_ds_model` mismatch and tier-2 placeholders each fire correctly when injected |
| `selftest` (synthetic, no spend) | recovers planted precision (±0.12), planted validity rate at both taus, and planted decision accuracy; F1 lands between P and R; adjusted precision never falls below raw; both taus agree on a fixture built clear of them; alpha = 0.79 on agreeing judges; planted unjudged point surfaces as missing data; paired F1 separation +0.245, CI excludes 0, p≈1e-7; shuffle collapses; self-hit audit catches planted contaminations; all tables render with no retired metric names |
| Vendored pipeline imports standalone | no Postgres, Redis, auth or FastAPI |
| SCImago CSV loads; venue fix | no wrong matches, NeurIPS/JMLR/Nature/TPAMI preserved |
| OpenAlex adapter (live API) | shape-compatible, venue filter genuinely restricts, unresolvable venue degrades gracefully |
| `TokenTracker` | counts both streamed and non-streamed usage shapes |
| `claude-latex` | `git status` clean — pristine |
| `pyflakes` on `src/` | clean; every CLI fails with a clear message when data is missing |

**Not yet run:** `smoke_vendor.py` — one real paper end to end (~$0.03). It needs
`OPENROUTER_API_KEY`. This is the only check that exercises the vendored pipeline
against live models, and it asserts specifically that all four specialists report
non-zero tokens, per-stage usage sums to the total, an `iclr_rating` comes back
in range, retrieval fills more than one bucket, and every finding survives
serialization.

---

## 5. Known limitations to state in the paper

- **Venue calibration is inert for ICLR.** SCImago indexes journals; ICLR is
  absent, so the generic persona applies. Honest behaviour, and better than the
  pre-fix humanities-journal match.
- **Sampling is not pinned.** The product sets no temperature (LangChain's 0.7
  default). Pinning it would be benchmark-tuning, so `controls --variance`
  measures the run-to-run noise floor and reports it beside the between-system gap.
- **Sagitra is evaluated as a vendored snapshot**, not a live service, at the
  commit in `vendor/SOURCE_COMMIT` with the seven deltas in `VENDOR_DIFF.md`.

---

## 6. Still needed

**Blocking**
1. `OPENREVIEW_USERNAME` / `OPENREVIEW_PASSWORD` — anonymous queries 403.
2. `OPENROUTER_API_KEY` — now the **only** LLM credential; it covers the vendored
   pipeline, the Liang baseline and the extractor/matcher.
3. `OPENALEX_MAILTO` — not a secret; polite pool, ~100k requests/day.
4. DeepSeek per-million input/output prices in `config.yaml`.
5. ~2–3 hours of annotation at the instrument-validation gate (~60 reviews,
   ~120 pairs) — PRD §7/§8/§10.3, and the answer to "DeepSeek grades its own
   output".

**No longer needed:** Sagitra account, `deep_review` entitlement, credits,
monthly caps, running backends, Postgres, Redis, SerpAPI keys, GPT/Claude model
strings and prices.

**Confirm:** budget well under $10, a few hours' wall clock.

**First real command:** `python -m src.collect --scan` — reports ICLR 2026 counts
per stratum **without writing anything**, so 20/20/20/40 can be confirmed
available before freezing.

---

## 7. Out of scope

Per PRD §16: no fine-tuning, no multi-venue generality, no production-readiness
or human-parity claims, no dataset beyond the frozen 100 (+20 when Comparison B
is run). No changes to `claude-latex`.
