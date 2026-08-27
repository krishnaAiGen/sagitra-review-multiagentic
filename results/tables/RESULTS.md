# Results — Metrics Specification

ICLR 2026 · 4 of 50 frozen papers analysed {'oral': 10, 'poster': 20, 'reject': 20} · seed 42 · matcher threshold 7 · 1000 bootstrap resamples over papers

Extractor and matcher: `deepseek/deepseek-v4-flash-0731` — one frozen instrument, applied identically to human reviews and to both systems.

Every cell is a mean with a 95% bootstrap CI over papers.

## Metrics 1-3 — overlap with human reviewers

Counted against each human reviewer separately and averaged over that paper's reviewers. TP and FP are counted on the system's point list, FN on the human's.

| System | Points raised | Human points | 1 Precision | 2 Recall | 3 F1 |
|---|---|---|---|---|---|
| *Human reviewer (inter-reviewer agreement)* | 4.0 | — | 0.194 [0.170, 0.235] | 0.194 [0.170, 0.235] | 0.168 [0.128, 0.224] |
| S-SA-Liang-DS, single-agent | 6.5 | 4.0 | 0.229 [0.062, 0.417] | 0.402 [0.125, 0.679] | 0.250 [0.065, 0.431] |
| **S-MA, Sagitra multi-agent** | 8.2 | 4.0 | 0.202 [0.125, 0.325] | 0.414 [0.160, 0.723] | 0.260 [0.133, 0.442] |
| S-MA-noCtx (ablation: no retrieval context) | 10.8 | 4.0 | 0.148 [0.104, 0.215] | 0.413 [0.250, 0.576] | 0.200 [0.139, 0.275] |

The first row is the same three metrics with one human reviewer standing in for the system: each of a paper's reviewers is scored leave-one-out against the others, over 21 reviewer pairs, through the same extractor and matcher at the same threshold.

It is a **reference level, not a bound** — every system here scores above it, which is possible because a system can cover more of what any single reviewer raises than a second reviewer does. Read the absolute numbers against it rather than against 1.0: this metric rewards agreement with ONE arbitrary other reviewer, and two experts on the same paper largely write about different things.

Two things it does not say. Precision and recall are identical there by construction, since averaging over both directions of every unordered pair is symmetric — it is one number, not two. And agreement is not correctness: two reviewers can agree and both be wrong, or disagree and both be right, so nothing in this row speaks to whether human reviews are good. Only metrics 4-5 point at that.

## Metrics 4-5 — validity-adjusted, at 3 thresholds

The judge panel rates every system point 1-5 for whether it is a real flaw in the paper, independently of whether a human raised it. Raw ratings are stored once and `tau` applied afterwards, so all 3 blocks below come from a SINGLE round of judging — adding a threshold costs nothing and re-judges nothing.

Several thresholds are reported because one would let an arbitrary choice decide the ranking. Read them together: if a system leads at one tau and trails at another, that is a fact about the panel's rating distribution, not about the system.

`Precision_adj` gives credit for extra points the judges confirm are real. `Validity rate` is the fraction of a system's *extra* points that are legitimate — N/A when a system raised nothing beyond the human.

**tau = 3** — valid when the three judges' mean rating is at least 3

| System | 4 Precision_adj | 5 Validity rate of extras |
|---|---|---|
| S-SA-Liang-DS, single-agent | 0.424 [0.163, 0.658] | 0.288 [0.092, 0.458] |
| **S-MA, Sagitra multi-agent** | 0.511 [0.344, 0.768] | 0.410 [0.206, 0.686] |
| S-MA-noCtx (ablation: no retrieval context) | 0.449 [0.333, 0.651] | 0.337 [0.174, 0.596] |

**tau = 3.5** — valid when the three judges' mean rating is at least 3.5

| System | 4 Precision_adj | 5 Validity rate of extras |
|---|---|---|
| S-SA-Liang-DS, single-agent | 0.322 [0.119, 0.525] | 0.125 [0.000, 0.309] |
| **S-MA, Sagitra multi-agent** | 0.286 [0.156, 0.436] | 0.111 [0.000, 0.222] |
| S-MA-noCtx (ablation: no retrieval context) | 0.290 [0.181, 0.422] | 0.158 [0.024, 0.326] |

**tau = 4** — valid when the three judges' mean rating is at least 4

| System | 4 Precision_adj | 5 Validity rate of extras |
|---|---|---|
| S-SA-Liang-DS, single-agent | 0.272 [0.087, 0.435] | 0.050 [0.000, 0.099] |
| **S-MA, Sagitra multi-agent** | 0.255 [0.141, 0.436] | 0.075 [0.000, 0.175] |
| S-MA-noCtx (ablation: no retrieval context) | 0.190 [0.156, 0.225] | 0.047 [0.000, 0.094] |

## Metric 6 — judge agreement (reported once, describes the panel)

**Krippendorff's alpha (ordinal) = 0.331** over 102 judged points — WEAK — do not trust metrics 4/5.

Judges: `xiaomi/mimo-v2.5`, `openai/gpt-5.6-luna`, `z-ai/glm-5.2`

> **alpha < 0.67.** The panel's ratings are noisy, so metrics 4 and 5 above should not be trusted until the rubric is tightened or a judge replaced (spec Part 10).

## Metrics 7-8 — decision layer

Computed across papers against the real ICLR outcome, accept as the positive class. These are paper-level decision counts and share nothing with the point counts above.

Sagitra scores 1-5, ICLR scores 1-10, so the product's scores are rescaled linearly with both ends anchored:

```
iclr = 1 + (sagitra - 1) x (10 - 1) / (5 - 1) = 1 + (sagitra - 1) x 9/4
```

Three variants, reported separately and never blended:

- **direct** — the model was asked outright for a 1-10 ICLR rating. The only variant the single-agent baseline has; for the multi-agent system it exists only under `vendor.meta_prompt: "iclr"`.
- **meta** — the product's own 0-5 `overall`, rescaled. Post-synthesis, post-calibrator: the number the product ships.
- **agents** — the four specialists' dimension scores averaged, then rescaled. Bypasses the meta-reviewer entirely.

Accept when the rescaled score is at least 6 — ICLR's own boundary, fixed from the rubric and never tuned on outcomes.

| System | Score variant | Mean score (1-10) | 7 Balanced accuracy | 8 Score MAE (lower better) | TP_d/TN_d/FP_d/FN_d | Emitted a decision |
|---|---|---|---|---|---|---|
| S-SA-Liang-DS, single-agent | `direct` | — | 0.667 [0.000, 1.000] | 1.04 [0.75, 1.38] | 1/1/0/2 | 4/4 |
| **S-MA, Sagitra multi-agent** | `meta` | 5.24 | 0.667 [0.000, 1.000] | 1.01 [0.60, 1.45] | 1/1/0/2 | 4/4 |
| **S-MA, Sagitra multi-agent** | `agents` | 4.86 | 0.667 [0.000, 1.000] | 1.40 [0.66, 2.14] | 1/1/0/2 | 4/4 |
| **S-MA, Sagitra multi-agent** | `agents_llm` | 4.66 | 0.500 [0.500, 0.500] | 0.01 [0.01, 0.01] | 0/1/0/0 | 1/4 |
| S-MA-noCtx (ablation: no retrieval context) | `meta` | 3.83 | 0.500 [0.000, 0.500] | 2.21 [1.36, 3.12] | 0/1/0/3 | 4/4 |
| S-MA-noCtx (ablation: no retrieval context) | `agents` | 4.39 | 0.667 [0.000, 1.000] | 1.77 [0.63, 2.98] | 1/1/0/2 | 4/4 |
| S-MA-noCtx (ablation: no retrieval context) | `agents_llm` | 5.92 | 0.250 [0.000, 0.500] | 0.83 [0.09, 1.56] | 1/0/0/1 | 2/4 |

**Metric 8 is the only lower-is-better number in this document.**

> The calibrator clamps `overall` to [1.0, 4.5], so the rescaled `meta` score cannot exceed **8.875** and can never say "strong accept". Rescaling makes that ceiling visible; it does not remove it. A linear map also preserves ordering but not calibration — Sagitra's 3/5 and a reviewer's 5.5/10 are not claims about the same thing.

## F1 by outcome stratum

| System | Oral | Poster | Reject |
|---|---|---|---|
| S-SA-Liang-DS, single-agent | 0.000 | 0.371 | 0.260 |
| **S-MA, Sagitra multi-agent** | 0.272 | 0.133 | 0.499 |
| S-MA-noCtx (ablation: no retrieval context) | 0.233 | 0.139 | 0.289 |

## Paired comparison on metric 3 (F1)

| Comparison | Mean difference | 95% CI | p (Wilcoxon) | CI excludes 0 |
|---|---|---|---|---|
| S-MA-allDS vs S-SA-Liang-DS | +0.009 | [-0.237, +0.256] | 1 | no |
