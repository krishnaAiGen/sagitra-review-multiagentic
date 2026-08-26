# PRD: Evaluating Sagitra's Multi-Agent Peer Review System vs Single-Agent Baselines

**Target venue:** NeurIPS workshop, AI for Science track
**Owner:** Krishna
**System under test:** Sagitra multi-agent reviewer
**Document status:** v1, ready to execute or hand to Claude Code

---

## 0. How to use this document

This is an executable specification. Each numbered section is a work item. Sections 4 through 12 are the experimental core. Section 14 gives the exact execution order. Where a decision is left to you, it is marked **DECIDE**. Where a value is a recommended default, it is marked **DEFAULT** and can be changed in one place, namely the config in Appendix B.

The single most important rule for this whole project: every system is measured with the **same decomposition prompt, the same matcher, and the same threshold**, on the **same papers**. Any deviation invalidates the comparison.

---

## 1. Objective and scope

**Primary claim to establish:** On real ICLR reviews, the Sagitra multi-agent reviewer produces reviews whose concerns overlap human reviewer concerns more closely than a single-agent LLM reviewer does, and additionally reaches human decisions and scores that single-agent pipelines do not attempt.

**Secondary claim:** Sagitra approaches or exceeds the human-versus-human overlap ceiling, namely the natural agreement rate between two human reviewers on the same paper.

**Explicitly in scope:**
- A controlled **same-model** comparison, namely Comparison A, of the multi-agent architecture versus single-agent baselines, all on DeepSeek, on a small stratified ICLR sample.
- A **cross-model cost-effectiveness** comparison, namely Comparison B, of Sagitra-on-DeepSeek versus single-agent GPT and Claude, framed as a cost result.
- Weakness-overlap as the primary metric, plus decision and score agreement as a differentiating axis, plus tokens and dollars per review.
- Reuse of the Liang et al. single-agent pipeline and prompt as the single-agent baseline, run on your own dataset as S-SA-Liang-DS.

**Explicitly out of scope:** see Section 16. Do not let scope creep beyond this.

---

## 2. Success criteria, definition of done

The experiment is complete when all of the following exist:

1. A frozen dataset of ICLR papers with human reviews, stored per the schema in Section 5.
2. Generated reviews from all systems on every paper, stored and versioned, with per-call token counts.
3. Decomposed weakness-point sets for all human and all generated reviews.
4. Results tables, per Section 11, with the primary metric, secondaries, the decision/score axis, and the token/cost tables, every metric cell carrying a confidence interval.
5. A passing shuffle control and a passing contamination check, per Section 10.
6. All overlap tables stratified by acceptance outcome.

The **primary result is publishable** if, in Comparison A on the same DeepSeek model, Sagitra beats both single-agent DeepSeek baselines on the primary metric with separated confidence intervals, and the shuffle control confirms paper-specificity. The **investor headline** is the Comparison B cost result, namely Sagitra-on-DeepSeek matches or beats single-agent GPT and Claude at a fraction of the dollar cost per review.

---

## 3. Systems under test

### 3.1 Naming glossary, read this first

These abbreviations appear in every table. Do not confuse them.

- **MA** = **Multi-Agent**. This is the Sagitra system, namely many role-specialized agents that interact. There is exactly one MA system.
- **SA** = **Single-Agent**. One LLM, one call, no agents, no roles. There is one single-agent method, namely Liang's prompt, run on different models.
- **S-** prefix = "System", just a label prefix.
- The model suffix, namely `-DS` for DeepSeek, `-GPT`, or `-Claude`, says which LLM backs that row.
- **Liang** = SA using the published four-section Liang et al. prompt. This is the single, citable single-agent baseline; you do not write your own prompt.

Plain-language version for anyone reading a table: **MA is our system, SA-Liang is the single-agent baseline using Liang's published prompt. If MA beats SA-Liang, the multi-agent architecture is doing real work.**

### 3.2 The core design decision, same model everywhere for the fair test

Sagitra runs on **DeepSeek**, so the scientifically clean comparison must run the single-agent baselines on **the same DeepSeek model**. This isolates architecture, namely the only difference between MA and SA is the multi-agent design, not the underlying model. A cross-model comparison, namely Sagitra-on-DeepSeek versus single-agent-on-GPT, would be confounded and a reviewer would reject the claim, because two things change at once.

We therefore run **two separate comparisons**, and they must never be blurred:

**Comparison A, the controlled architecture test. Same model, DeepSeek, everywhere. This is the primary scientific claim.**

| ID | System | Architecture | Model | Purpose |
|----|--------|--------------|-------|---------|
| **S-MA** | Sagitra multi-agent | Multi-agent | DeepSeek | The system under test. |
| **S-SA-Liang-DS** | Single-agent, Liang prompt | Single-agent | DeepSeek | The single-agent baseline, using Liang et al.'s published prompt. |

Any gap in Comparison A is attributable to architecture alone, because the model is held constant and the prompt is a fixed, published, citable one. This is what makes the multi-agent claim defensible.

**Why one single-agent baseline, not two.** Rather than writing a custom single-agent prompt, use Liang et al.'s published four-section prompt as the single-agent baseline. It removes busywork, gives a stronger and more citable baseline than a self-written prompt, and keeps the comparison to one clean axis, namely multi-agent versus single-agent on the same model. Beating this strong baseline implies beating a naive prompt, so a separate generic row is unnecessary for a workshop paper.

**Comparison B, the cost-effectiveness story. Cross-model. This is the investor headline, framed as a cost result, not a model-superiority result.**

| ID | System | Architecture | Model | Purpose |
|----|--------|--------------|-------|---------|
| **S-SA-Liang-GPT** | Single-agent, Liang prompt | Single-agent | GPT | Frontier reference. |
| **S-SA-Liang-Claude** | Single-agent, Liang prompt | Single-agent | Claude | Frontier reference. |

The claim in Comparison B is **not** "DeepSeek beats GPT-4." It is "our multi-agent design on a low-cost model matches or exceeds single-agent frontier models at a fraction of the cost." State it exactly that way. This is a system-level and economic point, not a model-quality point.

### 3.3 Confirm the exact DeepSeek model string

**DECIDE and record the exact model identifier you call.** DeepSeek's public line is typically named DeepSeek-V3 and DeepSeek-R1; "Flash" is a Gemini tier, so if you are calling something labeled DeepSeek Flash, confirm the real API model string before it goes in the paper, because reviewers check model names. Record it in the config as `sagitra_model` and reuse the identical string for the DeepSeek single-agent rows.

### 3.4 Per-step model map, which model does what

The **generator** model varies by system, per the tables above. Everything else in the pipeline, namely decomposition and matching, uses **one single fixed model applied identically to every system**, because the measuring instrument must not vary across the systems it scores. Set these once in the config:

| Pipeline step | Config key | Which model | Rule |
|---------------|-----------|-------------|------|
| Review generation, S-MA | `sagitra_model` | DeepSeek | The production Sagitra model string. |
| Review generation, S-SA-Liang-DS | `sa_ds_model` | DeepSeek, same string as `sagitra_model` | Same model as Sagitra, isolates architecture. |
| Review generation, S-SA-Liang-GPT | `sa_gpt_model` | GPT | Cross-model cost reference only. |
| Review generation, S-SA-Liang-Claude | `sa_claude_model` | Claude | Cross-model cost reference only. |
| Decomposition, extraction of points | `extractor_model` | DeepSeek, one fixed string, frozen | Identical for all systems, human and generated reviews alike. |
| Matching of point sets | `matcher_model` | DeepSeek, one fixed string, frozen | Identical for all systems. |

**Recommendation for the extractor and matcher:** use **DeepSeek** here too, to keep cost low. This is safe because these steps only measure, they do not compete, so they do not need a frontier model. Use one fixed DeepSeek string and use the **same** model for both steps if convenient. What matters is that it is frozen and identical across every system. Do not use a system's own generator instance to grade itself in an ad-hoc way; use the one shared frozen extractor and matcher for everyone.

**Required guard, because DeepSeek both generates and grades.** Since DeepSeek writes the S-MA and DeepSeek-SA reviews and also extracts and matches points, there is a mild self-evaluation risk. Neutralize it two ways: first, the extractor and matcher operate only on already-written review text, namely they pull and align points rather than judging quality, so they are not scoring their own output favorably; second, and non-negotiable, run the human-validation check in Sections 7 and 8 and report the DeepSeek extractor and matcher F1 against human annotators. If that matcher F1 lands near Liang's 0.82, the choice is fully defensible and you state so in the paper. If it comes back low, switch the extractor and matcher to a stronger frozen model, since a weak measuring instrument invalidates every number regardless of cost.

---

## 4. Data collection

**Source:** OpenReview API, ICLR.

**Year selection, contamination-critical.** Prefer the most recent ICLR year available with public reviews and decisions, namely 2025 or later, so the reviews post-date the training cutoff of the models powering all systems. **DECIDE** the exact year, then record it. Do not silently mix years.

**Sample size, two-tier by budget and comparison.** This is a deliberate two-stage design, not a shortcut. Run the full 100 papers on DeepSeek for the primary science, and a 20-paper subset of those same papers on the expensive frontier models for the cost probe.

**Tier 1, Comparison A, full 100 papers, DeepSeek only.** This is the primary result and it must be at full size. **DEFAULT** stratification, chosen to protect the accept-versus-reject contrast that carries the result:

| Stratum | Papers | Rationale |
|---------|--------|-----------|
| Accept, Oral | 20 | Strongest papers, hardest to critique, lowest expected overlap. |
| Accept, Spotlight | 20 | Mid-tier accepted. |
| Accept, Poster | 20 | Standard accepted. |
| Reject | 40 | Highest expected overlap, and the class where a reviewer earns its keep. Weighted heavier because the signal is strongest here. |

At roughly $0.18 to $0.28 per million tokens for DeepSeek, all three DeepSeek systems across 100 papers cost single-digit to low-double-digit dollars, so there is no reason to shrink this tier.

**Tier 2, Comparison B, 20-paper subset, GPT and Claude.** Running GPT and Claude on all 100 papers would cost on the order of $100 or more, which is not justified for a secondary comparison. So draw a **20-paper subset from the frozen 100**, stratified 5 oral, 5 spotlight, 5 poster, 5 reject, and run the two frontier single-agent systems on only those. Also record the DeepSeek systems' numbers on this **same 20-paper subset**, so the cross-model comparison is apples-to-apples on identical papers.

**Statistical consequence you must respect.** With 20 papers the confidence intervals are wide, so Comparison B can support a **parity-at-lower-cost** claim, namely "Sagitra-on-DeepSeek reaches overlap comparable to or exceeding single-agent GPT and Claude at a fraction of the cost," but it cannot support a **significance** claim of superiority. Do not claim Sagitra significantly beats GPT-4 on 20 papers; a reviewer will reject that. Parity plus a large cost gap is the intended and defensible story.

**Future work line to include in the paper.** State explicitly that full-scale frontier-model evaluation is left to future work, namely "we validate the cost-efficiency comparison on a 20-paper subset and leave 100-paper frontier evaluation to future work." This preempts the "why only 20" question by answering it first.

Sampling within each stratum is random, with a fixed random seed recorded in the config. The 20-paper Tier 2 subset is drawn from the frozen 100 with the same seed, so it is reproducible and a true subset.

**Minimum fields to pull per paper:** paper ID, title, decision/outcome tier, full parsed paper text, and every human review with its full text and, where available, the reviewer's numeric rating.

**Parsing:** extract title, abstract, figure and table captions, and main body text. **DEFAULT** input budget of roughly 6,500 tokens of paper text for the single-agent generators, matching Liang, so the baseline is faithful. Sagitra may consume the full paper if its architecture supports it, and that difference should be **stated as an architectural advantage**, not hidden.

**Freeze the dataset** before generating any reviews. No paper is added or removed after generation begins.

---

## 5. Data schema and storage

Store everything as flat, versioned files, namely JSON or JSONL, in a data directory. Suggested records:

**Paper record**
- `paper_id`
- `title`
- `year`
- `outcome` : one of oral, spotlight, poster, reject
- `avg_human_score` : mean of the human numeric ratings, if present
- `paper_text` : parsed input text
- `human_reviews` : list of review objects

**Human review object**
- `review_id`
- `reviewer_index`
- `review_text`
- `numeric_rating` : nullable

**Generated review object** stored per system
- `paper_id`
- `system_id` : one of S-MA, S-SA-Liang-DS, S-SA-Liang-GPT, S-SA-Liang-Claude
- `model` : the exact model string used for this system
- `input_tokens`, `output_tokens` : token counts for this generation, needed for the cost tables
- `review_text`
- `predicted_decision` : accept or reject, nullable if the system does not emit one
- `predicted_score` : nullable

**Decomposed points object** stored per review, human or generated
- `source_id` : review_id or system_id plus paper_id
- `role` : human or system
- `points` : list of `{point_id, summary, verbatim, polarity}` where polarity is weakness or strength

Everything keyed by `paper_id` so any join is trivial. Keep raw model outputs alongside parsed outputs so nothing is lost.

---

## 6. Review generation pipeline

For every paper, generate one review from each system.

**Rules:**
- Same paper text budget for the two single-agent systems.
- Same model temperature and generation settings across the single-agent systems, recorded in config.
- For S-MA, call Sagitra exactly as it runs in production. Do not tune it specially for this benchmark, because a benchmark-tuned system is not the product you are claiming to investors.
- Capture, where the system emits it, a **decision** and a **numeric score**, needed for the Layer 3 metrics. If a single-agent baseline does not emit a score, prompt it to, using an identical scoring instruction across systems so the comparison stays fair.
- **Log input and output token counts for every generation call**, including all internal agent and discussion calls for S-MA, since the cost tables in Section 11 depend on total tokens per review. For the multi-agent system, sum tokens across all its internal calls to get the true per-review token cost.

Store all generated reviews before moving to decomposition. Generation and evaluation are separate stages.

---

## 7. Review decomposition pipeline

Convert every review, human and generated, into a set of atomic points.

**Primary unit: weaknesses.** Follow Liang, namely extract the criticism and reason-for-rejection points, because these are the actionable, discriminating content. Extract strengths too and tag them, but weaknesses are the primary metric.

**Method:** a single fixed LLM extractor, using the extraction prompt in Appendix A.2, which returns JSON where each key is a point ID and the value holds a concise summary plus the exact verbatim wording. **DECIDE** the extractor model, then freeze it. The same extractor processes human and generated reviews without exception.

**Output:** per review, a list of points with `summary`, `verbatim`, and `polarity`.

**Pipeline validation, required.** Before trusting the extractor, sample roughly 50 to 100 reviews, have a human check the extracted points, and report extraction precision, recall, and F1 against the human judgment. Liang reported an extraction F1 near 0.968. You want a comparable number. This validates the instrument, it is not the experimental result.

---

## 8. Matching pipeline

For a given paper, match the point set of one review against another.

**Matcher:** a single fixed LLM matcher, using the matching prompt in Appendix A.3, which takes two point lists and returns matched pairs each with a similarity rating from 5 to 10 and a rationale.

**Threshold:** retain a match only if similarity is **7 or above**, matching Liang. Record this threshold in config so it is identical everywhere.

**One-to-one constraint:** each point on either side may participate in at most one retained match, so a single vague point cannot absorb several opposing points and inflate the score. Resolve conflicts greedily by highest similarity.

**Matcher validation, required.** Sample matched and non-matched pairs, have humans judge them, and report matcher precision, recall, and F1. Liang reported a matcher F1 near 0.824. Report yours. Again, this validates the instrument.

**Fairness rule, non-negotiable:** the exact same matcher model and threshold score every system, namely S-MA, S-SA-Liang-DS, S-SA-Liang-GPT, and S-SA-Liang-Claude. State this once in the paper.

---

## 9. Metrics

Three layers. Report all three. Do not collapse them into one blended number.

### Layer 1, content overlap, the primary result

**Definition of A and B, read before computing anything.** For a single paper, A and B are each a **set of weakness points** decomposed from one review of that paper.

- A point is one atomic weakness, extracted per Section 7.
- A point in A is **in A ∩ B** if it has a retained match, namely matcher similarity **7 or above**, to some point in B. Enforce one-to-one matching, so each point on either side is used at most once.
- **|A|** is the count of points in A. Hit rate is **not symmetric**, namely |A ∩ B| / |A| and |A ∩ B| / |B| differ, so the direction must be fixed and stated.

**Fixed direction for the primary metric:**
- **A = the system's review**, namely S-MA or a baseline.
- **B = one individual human reviewer's review** for the same paper.
- A paper has several human reviewers, so compute the hit rate against **each** reviewer separately, then average over reviewers. This matches Liang's "overlap with an individual reviewer" figure.

With this fixing:

- **Hit rate** = |A ∩ B| / |A|. This is the primary metric. It reads: of the weaknesses the system raised, what fraction a real human reviewer also raised. It is precision-like, namely it penalizes the system for raising points no human cared about.
- Also compute the **reverse direction**, namely A = human, B = system, which is recall-like, namely of the human's weaknesses, what fraction the system caught. Report both, headline the system-to-human direction.
- Worked check: if the system raised 8 weakness points and 5 matched the human's, hit rate = 5 / 8 = 0.625. Flipping to A = human with 7 points gives 5 / 7 = 0.714, a different number, which is why direction is fixed.
- **Primary headline number:** weakness hit rate, system-to-individual-human-reviewer, so it is directly comparable to Liang's 39.23%.
- Also report the **at-least-one-reviewer** version, where **B is the union of all reviewers' points** for the paper, namely the fraction of system points matched by any human reviewer, comparable to Liang's 77.18%. Keep this clearly separate from the individual-reviewer number, since merging the two inflates the result.

**Secondary Layer 1 metrics**, for robustness, reported once to show the conclusion is not metric-dependent. Same A and B, namely system points and individual-human points:
- Jaccard index = |A ∩ B| / |A ∪ B|
- Szymkiewicz–Simpson = |A ∩ B| / min[|A|, |B|]
- Sørensen–Dice = 2|A ∩ B| / [|A| + |B|]
- Aspect-matched **precision, recall, F1**, using true positives as matched pairs, false positives as unmatched system points, false negatives as unmatched human points.

### Layer 2, semantic similarity, supporting evidence

- **BERTScore F1**, computed section-by-section, namely weaknesses to weaknesses, not whole review to whole review.
- **Sentence-embedding cosine similarity**, section-level.

Layer 2 is a backstop. A high Layer 2 with a low Layer 1 means the reviews sound alike but do not raise the same issues, which is itself a reportable diagnostic.

### Layer 3, decision and score agreement, your differentiator

This is the axis Liang never touched. It uses clean ground truth, namely the real ICLR decision and rating.

- **Accept/reject prediction** against the real outcome: accuracy, **balanced accuracy**, F1, and AUC. Balanced accuracy is mandatory because the sample is reject-weighted and plain accuracy misleads.
- **Score prediction** against the real average rating: **mean absolute error**, defined as MAE = [1/N] · Σ |score_system − score_human|.

For every metric across all layers, report a **95% confidence interval**, via bootstrap over papers.

---

## 10. Experimental controls

All three are required. A workshop reviewer will look for them.

**10.1 Shuffle control, paper-specificity.** Re-run Layer 1 matching for each system with reviews paired against the **wrong** papers, namely a different paper from the same year and stratum. Overlap must collapse, the way Liang's dropped from 39% to under 4%. Report the shuffled number beside the real number for every system. A system whose overlap does not collapse is producing generic boilerplate and its real number is meaningless.

**10.2 Contamination check.** Because a model may have memorized old ICLR reviews or decisions, confirm the shuffle collapse holds, and prefer recent papers per Section 4. If overlap does not collapse under shuffle, treat it as suspected leakage and move to a more recent ICLR year.

**10.3 Pipeline validation.** The extraction F1 and matcher F1 from Sections 7 and 8, proving the measuring instrument is reliable independent of which system it scores.

---

## 11. Result tables, skeletons to fill

**Reminder for whoever fills these, including Claude Code:** MA = the Sagitra multi-agent system, SA = a single-agent baseline. `-DS` = DeepSeek, `-GPT` = ChatGPT, `-Claude` = Claude. Tables 1 through 4 are the primary science and use **only DeepSeek systems**, so architecture is the only variable. Tables 5 and 6 are the cross-model cost story. Every cell in a metric table is a mean with a 95% interval unless noted.

### Comparison A tables, same model DeepSeek, architecture is the only variable

**Table 1, primary result, weakness hit rate, system-to-individual-human, by stratum.**

| System | Model | Oral | Spotlight | Poster | Reject | Overall |
|--------|-------|------|-----------|--------|--------|---------|
| Human vs Human ceiling | — | | | | | |
| S-SA-Liang-DS | DeepSeek | | | | | |
| **S-MA, Sagitra** | DeepSeek | | | | | |

**Table 2, robustness across overlap metrics, overall.**

| System | Model | Hit rate | Jaccard | Dice | Szymkiewicz–Simpson | BERTScore F1 |
|--------|-------|----------|---------|------|---------------------|--------------|
| S-SA-Liang-DS | DeepSeek | | | | | |
| **S-MA** | DeepSeek | | | | | |

**Table 3, decision and score agreement.**

| System | Model | Balanced accuracy | AUC | Score MAE |
|--------|-------|-------------------|-----|-----------|
| S-SA-Liang-DS | DeepSeek | | | |
| **S-MA** | DeepSeek | | | |

**Table 4, shuffle control, real vs shuffled hit rate.** Both systems are required, namely S-SA-Liang-DS and S-MA, since the control defends the systems whose real numbers you lean on.

| System | Model | Real | Shuffled | Collapse confirmed |
|--------|-------|------|----------|--------------------|
| S-SA-Liang-DS | DeepSeek | | | |
| **S-MA** | DeepSeek | | | |

### Comparison B tables, cross-model cost-effectiveness story

**Table 5, quality vs cost, the investor headline.** This puts the frontier single-agent systems next to Sagitra-on-DeepSeek. **Run on the 20-paper Tier 2 subset only**, and report the DeepSeek systems on that same 20-paper subset so the comparison is apples-to-apples. Frame the takeaway as **parity at lower cost**, namely Sagitra on cheap DeepSeek reaches overlap comparable to or exceeding naive frontier-model reviews at a fraction of the dollar cost. Do not claim significance on 20 papers. Report intervals so the parity framing is visible.

| System | Model | Papers | Weakness hit rate, overall | Tokens per review | Cost per review, USD |
|--------|-------|--------|----------------------------|-------------------|----------------------|
| S-SA-Liang-GPT | GPT | 20 | | | |
| S-SA-Liang-Claude | Claude | 20 | | | |
| S-SA-Liang-DS | DeepSeek | 20 | | | |
| **S-MA, Sagitra** | DeepSeek | 20 | | | |

**Table 6, cost detail, same-model honesty check.** Multi-agent systems usually consume **more** tokens than a single call, since several agents and rounds each cost tokens. So on tokens alone Sagitra may look worse than a single DeepSeek call; the advantage lives in dollars, because DeepSeek's per-token price is low. Report both and lead with dollars per review.

| System | Model | Input tokens | Output tokens | Total tokens | USD per review |
|--------|-------|--------------|---------------|--------------|----------------|
| S-SA-Liang-DS | DeepSeek | | | | |
| **S-MA** | DeepSeek | | | | |
| S-SA-Liang-GPT | GPT | | | | |
| S-SA-Liang-Claude | Claude | | | | |

Compute USD per review from the recorded input and output token counts times the per-token input and output prices set in the config, so the cost is reproducible and not hand-estimated.

**Optional Figure, aspect emphasis.** Following Liang's Figure 3, plot the log frequency ratio of each review aspect, namely novelty, added experiments, clarity, reproducibility, versus humans, for S-MA and the single-agent DeepSeek baseline. Liang found single-agent GPT-4 under-raises novelty by roughly 10x. If a dedicated Sagitra agent closes that gap, this figure shows it directly and is a strong visual for both reviewers and investors.

---

## 12. Statistical analysis

- **Confidence intervals:** bootstrap over papers, 1,000 resamples, 95% intervals on every reported metric.
- **Significance:** for the primary claim, test S-MA against each single-agent baseline with a paired test over papers, since every system saw the same papers. Report the p-value.
- **Cell sizes:** flag any stratum with fewer than 20 papers as low-power and never lead with its point estimate alone.
- **No single blended headline** without the stratified breakdown beside it, because a reject-heavy sample inflates aggregate overlap.

---

## 13. Repository structure and deliverables

```
repo/
  config.yaml            # all DECIDE/DEFAULT values in one place
  data/
    papers/              # frozen paper records
    reviews_human/
    reviews_generated/   # per system
    points/              # decomposed points
  src/
    collect.py           # OpenReview pull + parse + freeze
    generate.py          # all systems -> reviews
    decompose.py         # extractor
    match.py             # matcher + threshold + one-to-one
    metrics.py           # Layer 1, 2, 3
    controls.py          # shuffle + contamination
    stats.py             # bootstrap CIs + paired tests
    tables.py            # emit Tables 1-4 + aspect figure
  results/
    tables/
    figures/
  prompts/
    generate_liang.txt      # Appendix A.1, the single-agent baseline prompt
    extract.txt             # Appendix A.2
    match.txt               # Appendix A.3
  README.md
```

**Deliverables:** the frozen dataset, all generated reviews, all decomposed points, the four results tables with intervals, the shuffle and validation numbers, and the optional aspect figure.

---

## 14. Execution order, step by step

Hand this ordered list to Claude Code or follow it directly.

1. Fill `config.yaml` with every **DECIDE** value, namely ICLR year, DeepSeek model string, GPT and Claude models, extractor and matcher models, per-token prices, seed, thresholds.
2. Run `collect.py`: pull the stratified 100 papers from OpenReview, parse text, store human reviews and ratings, mark the 20-paper cross-model subset, then **freeze**.
3. Validate the extractor and matcher on a human-checked sample, record extraction F1 and matcher F1. Do this before generating, so the instrument is trusted.
4. Run `generate.py`: for the three DeepSeek systems, generate on all 100 papers; for the two frontier systems, GPT and Claude, generate on the 20-paper subset only. Capture decisions, scores, and per-call token counts, summing internal calls for S-MA.
5. Run `decompose.py` on every human and generated review, tagging weakness vs strength.
6. Run `match.py` for each system against each paper's human reviews, threshold at 7, enforce one-to-one.
7. Run `metrics.py`: Layer 1 primary and secondaries, Layer 2, Layer 3, plus per-review token and dollar cost.
8. Run `controls.py`: shuffle control for every DeepSeek system, confirm collapse; log contamination status.
9. Run `stats.py`: bootstrap intervals and paired significance tests for Comparison A; intervals only, no significance claim, for the 20-paper Comparison B.
10. Run `tables.py`: emit Tables 1 through 6 and the aspect figure.
11. Read the primary result against the definition of done in Section 2.

---

## 15. Risks and mitigations

| Risk | Impact | Mitigation |
|------|--------|-----------|
| Data contamination from old ICLR years | Inflates every system, invalidates the claim | Use recent ICLR year, rely on shuffle collapse as the leakage test |
| Uneven or thin strata | Aggregate number becomes meaningless | Fixed stratification, per-stratum reporting, intervals, flag low-power cells |
| Different matcher or threshold across systems | Comparison invalid | One frozen matcher and threshold for all systems, stated once |
| Benchmark-tuning Sagitra | Result does not reflect the real product | Call Sagitra exactly as it runs in production |
| Strength-overlap masking the real signal | Advantage hidden behind generic matches | Weakness-overlap is primary, strengths secondary |
| Single-agent baseline reproduced unfaithfully | Reference number drifts from Liang's 39.23% | Use Liang's exact prompts, same paper-text budget |
| Overclaiming significance on the 20-paper cross-model set | Reviewer rejects the cost claim | Claim parity at lower cost only, report intervals, state 20-paper limit and future work |
| Multi-agent token cost looks bad on same-model tokens | Weakens the cost story if led with tokens | Lead with dollars per review, not token count; DeepSeek price makes dollars favorable |
| DeepSeek both generates and grades, self-evaluation risk | Reviewer questions the measurement | Extractor and matcher only align text not judge quality; report matcher F1 vs humans near Liang's 0.82; escalate to a stronger frozen grader if F1 is low |

---

## 16. Out of scope, and claims discipline

**Out of scope for this paper:** replacing human reviewers, production-readiness claims, multi-venue or multi-discipline generality, fine-tuning any model, and any dataset larger than needed for a clean workshop result.

**Claims discipline, important for the investor narrative.** Keep the two comparisons distinct and phrase each precisely. Comparison A is the defensible scientific claim: on a controlled same-model benchmark, namely all systems on DeepSeek, the Sagitra multi-agent design measurably outperforms single-agent DeepSeek at matching real reviewer concerns, and additionally produces calibrated decisions single-agent pipelines do not. Comparison B is the cost claim: Sagitra on a low-cost DeepSeek model matches or beats single-agent GPT and Claude at a fraction of the dollar cost per review. Comparison B is **not** a claim that DeepSeek beats GPT-4, and it is not an architecture claim, since two variables change at once; it is a system-level and economic point. Do **not** claim the system reviews as well as human experts, because ICLR overlap is a narrow proxy, the sample is small, and higher overlap partly reflects catching obvious flaws in weak papers rather than expert judgment. Overclaiming, or blurring A into B, is the one thing that would undermine both the paper and a technical investor's trust.

---

## Appendix A: prompt templates

These reproduce the Liang et al. pipeline so your single-agent baseline is a faithful implementation of their architecture. Fill the angle-bracket slots. Liang et al. ran all three prompts, namely generation, extraction, and matching, on a single **GPT-4** model, zero-shot, with an 8,192-token context limit. In your setup, S-SA-Liang-DS runs this generation prompt on **DeepSeek**, the same model as Sagitra, so Comparison A stays same-model, and S-SA-Liang-GPT and S-SA-Liang-Claude run the identical prompt on the frontier models for the cost comparison. If you want to verify your harness against Liang's published ~39% number, run this prompt once on a GPT-4-class model off-paper as a sanity check only. The extractor and matcher can be any fixed capable model as long as it is the same one for every system.

### A.1 Generation prompt, the single-agent baseline, Liang et al.

```
Your task now is to draft a high-quality review outline for a top-tier Machine
Learning conference for a submission titled <Title>:

<Paper_content>

======
Your task:
Compose a high-quality peer review of an ML paper submitted to a top-tier ML
conference on OpenReview.
Start by "Review outline:".
And then:
"1. Significance and novelty"
"2. Potential reasons for acceptance"
"3. Potential reasons for rejection", List multiple key reasons. For each key
reason, use two or more sub bullet points to further clarify and support your
arguments in painstaking details. Be as specific and detailed as possible.
"4. Suggestions for improvement", List multiple key suggestions. Be as specific
and detailed as possible.
Be thoughtful and constructive. Write outlines only.
```

This one prompt is the single-agent baseline for every model, namely S-SA-Liang-DS, S-SA-Liang-GPT, and S-SA-Liang-Claude. You do not write a separate custom prompt; using Liang's published prompt keeps the baseline strong and citable. If a system does not natively emit a numeric score, append an identical scoring instruction across all systems so the Layer 3 comparison stays fair.

### A.2 Extraction prompt, decompose a review into weakness points

```
Your goal is to identify the key concerns raised in the review, focusing only on
potential reasons for rejection.
Provide your analysis in JSON format, including a concise summary and the exact
wording from the review.
Submission Title: <Title>
=====Review:
<Review_Text>
=====
Example JSON format:
{
 "1": {"summary": "<concise summary>", "verbatim": "<exact wording from the review>"},
 "2": ...
}
Analyze the review and provide the key concerns in the format above. Ignore minor
issues like typos and clarifications. Output only JSON.
```

### A.3 Matching prompt, match two point lists

```
Your task is to carefully analyze and accurately match the key concerns raised in
two reviews, ensuring a strong correspondence between matched points. Examine the
verbatim closely.
=====Review A:
<JSON points for Review A>
=====Review B:
<JSON points for Review B>
Follow the example JSON format for matching points. If point 1 from Review A is
nearly identical to point 2 from Review B:
{
 "A1-B2": {"rationale": "<why A1 and B2 are nearly identical>", "similarity": "<5-10 integer>"}
}
Only match points with a significant degree of similarity. Do not match points with
superficial similarity or weak connection. Rate each matched pair 5 to 10:
5 Somewhat related. 6 Moderately related. 7 Strongly related. 8 Very strongly related.
9 Almost identical. 10 Identical.
If no match is found, output an empty JSON object. Output JSON only.
```

Retain only matches rated 7 or above.

---

## Appendix B: config parameters to freeze

All tunable choices live in one `config.yaml`. Nothing that affects a comparison may be hard-coded elsewhere. Grouped by purpose.

**Data**

| Key | Meaning | Value |
|-----|---------|-------|
| `iclr_year` | Which ICLR year, contamination-driven | **DECIDE**, recent, namely 2025+ |
| `n_papers` | Total sample, Comparison A, DeepSeek | 100 |
| `n_papers_crossmodel` | Tier 2 subset for Comparison B, GPT and Claude | 20 |
| `strata` | Oral/Spotlight/Poster/Reject counts for the 100 | 20/20/20/40 |
| `strata_crossmodel` | Oral/Spotlight/Poster/Reject for the 20-paper subset | 5/5/5/5 |
| `seed` | Sampling seed | record it |
| `paper_token_budget` | Single-agent input size | 6500 |

**Generator models, one per system**

| Key | Meaning | Value |
|-----|---------|-------|
| `sagitra_model` | DeepSeek model powering S-MA | **DECIDE**, exact API string |
| `sa_ds_model` | DeepSeek model for S-SA-Liang-DS | **must equal** `sagitra_model` |
| `sa_gpt_model` | GPT model for S-SA-Liang-GPT, cost comparison only | **DECIDE** |
| `sa_claude_model` | Claude model for S-SA-Liang-Claude, cost comparison only | **DECIDE** |

**Evaluation models, one fixed pair, identical across every system**

| Key | Meaning | Value |
|-----|---------|-------|
| `extractor_model` | Decomposition model, DeepSeek for low cost | **DECIDE**, frozen, same for all systems |
| `matcher_model` | Matching model, DeepSeek for low cost | **DECIDE**, frozen, same for all systems |
| `match_threshold` | Minimum retained similarity | 7 |

**Pricing, for the cost tables**

| Key | Meaning | Value |
|-----|---------|-------|
| `price_deepseek_in` / `price_deepseek_out` | DeepSeek input/output price per token | **DECIDE**, from provider |
| `price_gpt_in` / `price_gpt_out` | GPT input/output price per token | **DECIDE**, from provider |
| `price_claude_in` / `price_claude_out` | Claude input/output price per token | **DECIDE**, from provider |

**Statistics**

| Key | Meaning | Value |
|-----|---------|-------|
| `bootstrap_n` | Resamples for intervals | 1000 |

**Sample `config.yaml` skeleton:**

```yaml
data:
  iclr_year: 2025          # DECIDE, recent for contamination safety
  n_papers: 100            # Comparison A, DeepSeek, full set
  n_papers_crossmodel: 20  # Comparison B subset, GPT and Claude
  strata: {oral: 20, spotlight: 20, poster: 20, reject: 40}
  strata_crossmodel: {oral: 5, spotlight: 5, poster: 5, reject: 5}
  seed: 42
  paper_token_budget: 6500

generators:
  sagitra_model: "DECIDE-deepseek-exact-string"
  sa_ds_model:   "DECIDE-deepseek-exact-string"   # must equal sagitra_model
  sa_gpt_model:  "DECIDE-gpt-string"
  sa_claude_model: "DECIDE-claude-string"

evaluation:
  extractor_model: "DECIDE-deepseek-string"   # DeepSeek, same for ALL systems
  matcher_model:   "DECIDE-deepseek-string"   # DeepSeek, same for ALL systems
  match_threshold: 7

pricing_per_token:
  deepseek: {input: 0.0, output: 0.0}   # DECIDE from provider
  gpt:      {input: 0.0, output: 0.0}
  claude:   {input: 0.0, output: 0.0}

stats:
  bootstrap_n: 1000
```

**Two hard rules:** `sa_ds_model` must be byte-for-byte equal to `sagitra_model`, or Comparison A is confounded. And `extractor_model` and `matcher_model` must be identical for every system, or the measurement is unfair. Anything not listed here must not vary across systems.
