# sagitra-review-multiagentic

Evaluation harness for `PRD_multi_agent_review_evaluation.md`: does Sagitra's
multi-agent reviewer overlap real ICLR reviewer concerns better than a
single-agent LLM reviewer, and at what cost?

The multi-agent system itself is **vendored** into [vendor/](vendor/) — copied
from `claude-latex` at a pinned commit and run in-process. No server, no
Postgres, no Redis, no auth, no credits. Every delta from the product is
documented in [VENDOR_DIFF.md](VENDOR_DIFF.md) and machine-checked by
`python -m src.verify_vendor`.

## Systems

**Comparison A — 100 papers, both on `deepseek/deepseek-v4-flash-0731`**

| ID | Architecture | Model |
|----|--------------|-------|
| `S-MA-allDS` | multi-agent — 4 specialists → dedup → meta-reviewer → calibrator | DeepSeek at **every** stage |
| `S-MA-noCtx` | **ablation** — the same pipeline with no retrieved-literature context reaching the agents | DeepSeek at every stage |
| `S-SA-Liang-DS` | single-agent, Liang et al.'s published prompt | DeepSeek |

One model, one variable: **architecture**. `validate_config` refuses to run if
any vendored stage model differs from `sagitra_model`, so the same-model property
cannot silently drift.

**Ablation — retrieval context.** `S-MA-noCtx` is `S-MA-allDS` with retrieval,
the digest and the agents' CONTEXT block removed, plus the citation protocol
those rules exist to support (leaving it in would demand citations from a
context that does not exist — a prompt-coherence confound, not an ablation).
Everything else is identical: same model, same paper, same dedup, same
meta-reviewer, same calibrator. `./run_pilot.py` runs both arms per paper by
default; `--arm S-MA-allDS` runs just one.

**Comparison B — deferred.** `S-SA-Liang-GPT` / `S-SA-Liang-Claude` (and the
shipped DeepSeek+Sonnet hybrid `S-MA-prod`) stay registered in the code; enabling
them is a `config.yaml` change plus a generation run, not new code.

## The eight metrics

| # | Metric | Definition | Direction |
|---|--------|-----------|-----------|
| 1 | Precision | `TP / (TP + FP)` | higher |
| 2 | Recall | `TP / (TP + FN)` | higher |
| 3 | F1 | harmonic mean of 1 and 2 | higher |
| 4 | Validity-adjusted precision | `(TP + FP_valid) / (TP + FP_valid + FP_invalid)` | higher |
| 5 | Validity rate of extras | `FP_valid / (FP_valid + FP_invalid)` | higher |
| 6 | Krippendorff's α (ordinal) | inter-judge agreement — **reported once, describes the panel** | higher |
| 7 | Balanced accuracy | `(TPR + TNR) / 2` on the accept/reject decision | higher |
| 8 | Score MAE | mean `|system rating − human mean rating|` | **lower** |

Metric 8 is the only lower-is-better number anywhere in the output.

**Metrics 7–8 are reported once per score variant, never blended.** Sagitra
scores 1–5 and ICLR scores 1–10, so the product's scores are rescaled linearly
with both ends anchored: `iclr = 1 + (sagitra − 1) × 9/4` (1→1, 3→5.5, 5→10).

| Variant | Where the 1–10 score comes from |
|---|---|
| `meta` | the product's own 0–5 `overall`, rescaled — post-synthesis, post-calibrator, the number it ships |
| `agents` | the four specialists' dimension scores averaged, then rescaled — bypasses the meta-reviewer |
| `direct` | the model asked outright for a 1–10 ICLR rating. The single-agent baseline's only variant; for the multi-agent system it exists only under `vendor.meta_prompt: "iclr"` |

Accept when the rescaled score is ≥ `sagitra.decision_threshold` (6.0 — ICLR's
own boundary, fixed from the rubric, never tuned on outcomes). The calibrator
clamps `overall` to [1.0, 4.5], so the rescaled `meta` score tops out at **8.875**
and can never say "clear accept"; rescaling makes that ceiling visible rather
than removing it.

Metrics 1–3 are the overlap layer, counted per human reviewer and averaged over
that paper's reviewers. Metrics 4–5 answer the objection that precision punishes
thoroughness: a three-model panel rates every system point 1–5 for whether it is
a real flaw in the paper, *independently of whether a human raised it*, so extra
points the judges confirm stop counting as errors. Metric 6 says whether that
panel is worth believing — below α = 0.67 the output says so in the table and
tells you not to trust 4 and 5. Metrics 7–8 are the paper-level decision layer
and share nothing with the point counts.

Every per-system cell is a mean with a 95% bootstrap CI over papers. A point
with no stored judgement is reported as unjudged, never silently folded into
`FP_invalid` — missing data and junk are different things.

## Setup

```bash
git clone https://github.com/krishnaAiGen/sagitra-review-multiagentic.git
cd sagitra-review-multiagentic
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env      # fill in
.venv/bin/python -m src.validate_config
```

`vendor/data/scimagojr_2025.csv` (11 MB) ships in the repo — `venue_lookup.py`
reads it at import and degrades **silently** if it is missing, so it is tracked
rather than copied in by hand.

### The PDFs are not in the repo

The 50 submission PDFs are 442 MB (largest single file 48 MB), past what
GitHub should hold. Copy them to the server separately, after cloning:

```bash
scp -r data/pdfs/ user@server:/path/to/sagitra-review-multiagentic/data/
```

Then confirm the clone is complete — this checks the frozen paper set against
what is actually on disk and names anything missing:

```bash
.venv/bin/python -m src.validate_config
.venv/bin/python -m src.selftest     # full pipeline on fixtures, no keys, no spend
```

## Running the review + comparison

One script does everything and logs every step:

```bash
./run_pilot.py                  # all frozen papers, both systems
./run_pilot.py --limit 2        # just the first 2
./run_pilot.py --resume <id>    # continue an interrupted run
./run_pilot.py --skip-analysis  # generate reviews only
```

Progress prints to the terminal as each paper goes through. Everything is saved
under `runs/<timestamp>/`:

```
RUN.log                          full transcript of the terminal output
SUMMARY.md                       the side-by-side comparison
papers/<paper_id>/
  multiagent_transcript.log      every step: which papers retrieval pulled,
                                 each agent's system+user prompt, each raw
                                 response, findings, meta prompt/response,
                                 per-stage token counts
  multiagent_result.json         findings / strengths / scores / meta
  multiagent_review.md           serialized prose (what the extractor sees)
  multiagent_usage.json          per-call tokens by stage
  singleagent_prompt.txt         the exact prompt sent, verbatim
  singleagent_response_raw.txt   the raw completion
  singleagent_transcript.log     both, with a header
  human_reviews.md               the real ICLR reviews
results/                         points, matches, metrics, tables
```

### Stopping and restarting

Analysis runs **after every paper**, not only at the end, so Ctrl-C leaves each
finished paper with its metrics, `result.json` and `metadata.json` already on
disk — not just raw transcripts. The run then prints exactly how to continue:

```bash
./run_pilot.py --resume 20260822-153833   # or bare --resume for the latest run
```

`--resume` keeps everything already generated and reviews only what is missing.
Running **without** `--resume` starts fresh and deliberately discards the
selected papers' reviews *and* everything derived from them — that is what makes
a run reproducible, but it is not what you want after an interrupt.

`--no-analyze-each` skips the per-paper passes if you would rather have the
wall-clock; an interrupt then leaves transcripts with no metrics until you
re-run with `--resume`.

## Pipeline stages (what run_pilot.py calls)

```bash
python -m src.verify_vendor       # vendor/ matches the product where it should
python -m src.selftest            # full pipeline on synthetic fixtures — no keys, no spend

python -m src.collect --scan      # ICLR 2026 counts per stratum, no writes
python -m src.collect --pilot 4   # 4-paper dry run (a true subset of the 100)
python -m src.collect             # the full stratified 100, FROZEN

python -m src.decompose --human            # extract points from human reviews
python -m src.validate_instruments --make  # -> annotation/*.csv  (you annotate)
python -m src.validate_instruments --score # extraction F1, matcher F1   <-- HARD GATE

python -m src.smoke_vendor        # one real paper through the vendored pipeline, ~$0.03
python -m src.generate --tier1    # S-MA-allDS + S-SA-Liang-DS on all 100 papers

python -m src.decompose --all
python -m src.match --all         # includes the human-vs-human ceiling
python -m src.judge --all         # 3-model validity panel, raw 1-5 ratings
python -m src.metrics             # the eight metrics
python -m src.controls --all      # shuffle, self-hit audit, variance
python -m src.stats               # 95% bootstrap CIs over papers
python -m src.cost --by-stage
python -m src.tables              # -> results/tables/RESULTS.md
```

Every stage is **idempotent and resumable**, keyed by `paper_id`. Crashing at
paper 70 never costs the first 70 — re-run and it picks up the remainder.
Failures are reported loudly, never skipped, because a system missing papers has
a different denominator from its comparator.

## The rules the code enforces

- **One frozen instrument.** The same extractor and matcher (temperature 0) score
  every system, every human review, the ceiling pairs and the shuffle pairs.
- **Threshold 7, one-to-one.** A match is retained only at similarity ≥ 7, and
  each point on either side participates in at most one retained match (greedy by
  similarity, deterministic tie-breaks), so one vague point cannot absorb several
  opposing points.
- **Same instrument for structured and prose reviews.** Sagitra emits structured
  findings; feeding those to the extractor would be a *different* instrument.
  `sagitra_runner.serialize_review` renders them into Liang-format prose with one
  fixed template, and that goes through the shared extractor. Extraction straight
  from the structured findings is kept as a robustness check.
- **Nothing is truncated, anywhere.** Both systems receive the whole paper
  (`data.paper_token_budget: null`), so architecture is the only difference
  between them. `python -m src.audit_truncation` scans `vendor/app/review/**` and
  `src/*.py` for any `[:N]` slice in the data path and fails the run if one
  appears; the selftest runs it first, before anything else.
- **Fixed direction.** A = the system's points, B = ONE individual human
  reviewer's, averaged over that paper's reviewers. TP and FP are counted on A,
  FN on B — so precision is `|A ∩ B| / |A|` and recall is `|A ∩ B| / |B|`.
  Reviewers are never merged into one pooled B.
- **A paper is never its own benchmark.** Retrieval searches the paper's exact
  title, and every ICLR submission is public on OpenReview and indexed — so the
  top hit is the submission itself. `benchmark_fetch.drop_self_retrievals`
  removes it before the LLM filter sees it, matching on normalized title,
  ellipsis-truncated prefix, fuzzy title similarity and abstract opening.
  `controls.self_hit_audit` then verifies by a *different* signal (the
  OpenReview forum id in the link), and the run fails loudly on a leak.
- **A judge never grades its own homework.** The validity panel is three models
  from three different families, none of which generated the reviews under test.
  Enforced in `validate_config.py`, before any review is paid for.
- **Ratings are stored raw.** Each judge's 1-5 rating is written unthresholded,
  and `tau` is applied afterwards in the metric layer — so metrics 4 and 5 are
  reported at every tau in `judges.tau_values` from ONE round of judge calls.
- **Cost from one place.** USD is always tokens × the per-million prices in
  `config.yaml`, never hand-estimated and never read from the product's own
  pricing table.
- **Point counts and decision counts never mix.** TP/FP/FN are weakness points;
  TP_d/TN_d/FP_d/FN_d are papers. Metrics 7 and 8 use each system's own ICLR
  1–10 rating and accept/reject, from an identical scoring instruction.
- **Balanced accuracy resamples papers, not paper-level accuracies.** It is
  pooled from confusion counts, so its bootstrap rebuilds those counts inside
  every iteration; resampling per-paper values would be a different statistic.

## Known limitations, to state in the paper

- **Venue calibration is inert for ICLR.** Sagitra profiles the target venue from
  SCImago, which indexes journals — ICLR is absent, so the generic persona
  applies. (Before the fix in VENDOR_DIFF.md §7 it matched the *humanities
  journal* "Representations" instead.)
- **Sampling is not pinned.** The product sets no temperature, so LangChain's 0.7
  default applies. Pinning it would be benchmark-tuning, so `controls --variance`
  measures the run-to-run noise floor instead and reports it beside the
  between-system gap.

## Layout

```
config.yaml   every DECIDE/DEFAULT value, prices, and the vendored model map
prompts/      generate_liang.txt, extract.txt, match.txt  (verbatim, PRD App. A)
              scoring_block.txt — the identical 1–10 instruction every system gets
vendor/       the Sagitra pipeline at a pinned commit; see VENDOR_DIFF.md
src/
  common.py               config, resumable JSONL stores, OpenRouter client
  validate_config.py      the invariants above
  verify_vendor.py        vendor/ drift check against the product
  collect.py              OpenReview pull, stratify, freeze
  sagitra_runner.py       runs vendor/ in-process + findings→prose serializer
  baselines.py            Liang prompt on OpenRouter
  generate.py cost.py     orchestration + token/dollar accounting
  decompose.py match.py   the frozen instruments
  judge.py                3-model validity panel (metrics 4-6), raw ratings
  metrics.py              the eight metrics, and nothing else
  controls.py             shuffle, contamination, self-hit audit, variance
  stats.py tables.py      bootstrap CIs, paired tests, tables, aspect figure
  validate_instruments.py annotation sheets + F1 scoring
  selftest.py             synthetic end-to-end dry run
  smoke_vendor.py         one real paper through the vendored pipeline
data/ results/ annotation/
```

## Still needed

`.env`: `OPENREVIEW_USERNAME` / `OPENREVIEW_PASSWORD` (anonymous queries 403),
`OPENROUTER_API_KEY`, `SCHOLAR_SERP_API_KEYS`, `OPENALEX_MAILTO`.

`config.yaml`: per-million input/output prices for DeepSeek **and for the three
judge models** — the panel is three calls per system point, so it is a real line
item and `src.cost` reports `None` rather than guessing when a price is unset.

Plus ~2–3 hours of annotation at the instrument-validation gate.
