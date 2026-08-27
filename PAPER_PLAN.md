# Paper plan — NeurIPS AI for Science workshop (4–8 pages)

Companion to `PRD_multi_agent_review_evaluation.md` (spec), `README.md` (harness),
`VENDOR_DIFF.md` (product delta). This file is the **paper-level** plan: framing,
contributions, the protocol we claim as novel, the work still blocking Results,
and the exact instructions to paste into Sagitra for Introduction, Related Work
and Methodology.

---

## 1. Where the evidence actually stands

Everything below is from `results/tables/` at 4 of 50 frozen papers, plus a second
independent run (`runs/20260823-153542`). Nothing here is projected.

| Fact | Number | What it does to the paper |
|---|---|---|
| Multi-agent vs single-agent F1 | 0.260 vs 0.250, Δ +0.009, CI [−0.237, +0.256], p = 1.0 | **The headline claim in the PRD is dead.** No architecture effect. |
| Human inter-reviewer agreement (same instrument, 21 pairs) | F1 0.168, P = R = 0.194 | Every system scores *above* two humans agreeing. The target metric is mis-specified. |
| Shuffle specificity ratio, retrieval arm | 1.04 and 1.08 across two runs — FAIL | Reviews match a *random other paper* as well as the one read. |
| Shuffle specificity ratio, no-retrieval ablation | 4.36 and 3.55 — PASS | Retrieval context is the cause. Reproduced twice. |
| `agent_grounding` fix (force in-paper anchors) | 1.04 → 1.08 | The obvious fix **did not work**. Report it as such. |
| Judge panel agreement (Krippendorff ordinal α) | 0.331 over 102 points | LLM-as-judge on *materiality* is unreliable. Metrics 4–5 are gated, not hidden. |
| Extraction stability, identical text × 8 | point counts [9,9,13,9,9,9,9,9]; **zero** points byte-identical | The measuring instrument is nondeterministic at T=0. |
| Cost per review | MA $0.0154 / 19.8 calls / 172k tok vs SA $0.0026 / 1.2 calls / 34k tok | 5.9× dollars, 16.5× calls, for +0.009 F1. |
| Score provenance spread (same system) | meta 5.24, agents 4.86, agents_llm 4.66; MAE 1.01 / 1.40 / — | "The system's score" is under-specified. |
| Self-retrieval leaks | 0 of 4 reviews, audited by an independent signal (OpenReview forum id) | Control passes; report the audit, not just the claim. |

**Two blockers before Results can be written** — see §6.

---

## 2. Framing decision

### Recommended: **Framing A — the measurement paper**

> Automated reviewers are being deployed into the scientific pipeline faster than
> our ability to tell a useful criticism from a plausible one. We take a deployed
> multi-agent reviewer and a published single-agent baseline, hold the model
> constant, and measure them under a protocol built to survive scrutiny. The
> protocol finds no architecture effect — and finds four failure modes that the
> standard overlap protocol cannot see at all.

Why this and not "our system wins":

- The win isn't there, and a workshop reviewer will compute Δ/CI in their head.
- The failure modes are **reproduced, controlled, and actionable** — they are the
  strongest evidence in the repo.
- AI-for-Science cares about research assessment as an object of study. A protocol
  that other groups can adopt travels further than one system's F1.
- A null result *with a working instrument audit* is far more credible than a
  +0.009 win with no instrument audit — and we can say so explicitly.

### Alternative: **Framing B — system paper with honest negative**

Same experiments, lead with Sagitra's architecture, report the null. Weaker: the
architecture is not the contribution and the null undercuts the lede. Only pick B
if the paper must serve as a Sagitra artifact for non-academic reasons.

**Everything below assumes Framing A.** Under B, §9's Introduction and Related
Work prompts change; the Methodology prompt does not.

---

## 3. Title candidates

1. **Agreement Is Not Validity: Measuring Automated Peer Reviewers** *(recommended)*
2. Your Reviewer Benchmark Measures the Wrong Thing: Four Failure Modes of Overlap Evaluation
3. What Does It Take to Measure an AI Reviewer? A Controlled Study of a Deployed Multi-Agent System

---

## 4. Contributions (this is the claim list; nothing outside it goes in the paper)

**C1. Overlap with human reviewers saturates below the level it is read at.**
Measured through one frozen instrument, two human reviewers on the same paper
agree at F1 0.168. All three systems exceed it. So "closer to human reviewers" is
not a ceiling-bounded goal and cannot, alone, rank reviewers. First reported
human–human reference computed through *the same* extractor/matcher as the systems.

**C2. Paper-specificity is a continuous quantity, and retrieval destroys it.**
We promote Liang et al.'s pass/fail shuffle check to a reported ratio (PSR = real
precision / shuffled precision) and use it as an *ablation-localised diagnostic*.
The full pipeline scores PSR ≈ 1.05 — its criticisms fit a random other paper as
well as the one it read — while the identical pipeline with retrieval removed
scores PSR ≈ 3.5–4.4. Reproduced across two runs. A prompt-level grounding
constraint requiring every finding to name an in-paper section/table/number did
not repair it. **This is the paper's most transferable finding**: RAG makes
reviewers sound more scholarly and less about your paper.

**C3. The measuring instrument is itself an LLM and must be audited.**
At temperature 0, the extractor returned 9–13 points from byte-identical text and
zero points repeated verbatim across 8 runs. Precision is TP/|A|, so that swing
alone moves it ~30% on a paper where nothing changed. We propose and evaluate
**k-run consensus extraction** (k = 3, support ≥ 2, merge at fuzzy similarity 65
— threshold set from measured within/between separation: same concern median 84 /
10th pct 58; different concerns median 40 / max 54).

**C4. LLM-as-judge validity is not yet reliable for materiality.**
A 3-family panel (no member generated the reviews under test) rating each system
point 1–5 for decision-materiality reaches α = 0.331. We report this as a gate:
validity-adjusted metrics are printed *with the α banner attached* and multiple τ
so an arbitrary threshold cannot decide the ranking. Ratings stored raw, τ applied
downstream, so every threshold comes from one round of calls.

**C5. Architecture is expensive and, here, not measurably better.**
Same model at every stage, whole paper to both systems, nothing truncated
(machine-enforced). 5.9× dollars and 16.5× LLM calls buys Δ F1 = +0.009 with a CI
straddling zero. Per-stage token accounting from a single pricing source shows
where the money goes (4 specialists = 68% of spend).

---

## 5. The protocol we are proposing (the Methodology section's spine)

Name it and use the name consistently: **CVD — Concordance, Validity, Decision**,
with two audits underneath.

```
INSTRUMENT AUDIT  (does the ruler work?)
  I1  extraction stability      k-run agreement on identical text
  I2  matcher/extractor F1      vs human annotation
  I3  paper-specificity ratio   PSR = precision_real / precision_shuffled
  I4  self-retrieval leak rate  audited by an independent signal
  I5  truncation audit          static check: no [:N] in the data path

LAYER 1 — CONCORDANCE          does it raise what reviewers raise?
  M1 precision  M2 recall  M3 F1   (A = system, B = ONE reviewer, avg over reviewers)
  reference: human–human, leave-one-out, same instrument

LAYER 2 — VALIDITY             are the extras real flaws?
  M4 validity-adjusted precision   M5 validity rate of extras
  M6 Krippendorff α — a GATE on M4/M5, not a result
  reported at τ ∈ {3.0, 3.5, 4.0} from one round of judging

LAYER 3 — DECISION             does it reach the right verdict?
  M7 balanced accuracy   M8 score MAE     vs the real ICLR outcome
  reported once per SCORE PROVENANCE (meta / agents / agents_llm / direct), never blended

COST LAYER
  USD, tokens and calls per review, per stage, from one pricing table
```

### Three metrics that are new here

| Metric | Definition | Why it's new |
|---|---|---|
| **PSR** (paper-specificity ratio) | precision on true pairings ÷ precision on shuffled pairings | Liang used shuffle as a binary sanity check. As a continuous per-system number it *ranks* systems by genericness and, under ablation, localises the cause. |
| **Extraction stability** | mean pairwise point-set agreement over k identical extractions | Nobody in this literature reports instrument variance. We show it is large enough to move headline numbers. |
| **Provenance divergence** | spread of a system's own 1–10 score across its internal scoring pathways | Multi-agent systems have several places a score can come from; reporting one is a choice that changes MAE by 0.39 here. |

### Fairness rules to state once in the paper (all machine-enforced)

One frozen instrument at T = 0 for every system, every human review, every ceiling
pair and every shuffle pair · match retained only at similarity ≥ 7, greedy
one-to-one · structured findings serialised to Liang-format prose so the same
extractor sees both systems · whole paper to both systems, nothing truncated
anywhere (`src.audit_truncation` fails the run on any `[:N]` in the data path) ·
fixed counting direction (TP/FP on the system, FN on the human; reviewers never
pooled) · no judge may be the model under test (`validate_config` refuses to run)
· a paper is never its own retrieved benchmark (drop + independent audit) · USD =
tokens × one pricing table, never estimated.

---

## 6. Blocking work before Results can be written

| # | Work | Why blocking | Cost / time |
|---|---|---|---|
| B1 | **Run all 50 frozen papers, 3 arms** | n = 4 supports no claim. 50 gives usable CIs and per-stratum cells. | ~$2.5 generation; wall clock dominated by ~27 SerpAPI searches/review |
| B2 | **Full shuffle control at n = 50** | PSR is the headline finding and currently rests on 2 shuffled pairs | included in B1 + matcher calls |
| B3 | **Judge panel on all 50** | α and M4/M5 at n = 102 points is thin | ~$25 (scales from $2.03 / 102 points) |
| B4 | **Instrument validation gate** (§7/§8 of PRD) | The one answer to "DeepSeek grades its own output". Report extraction F1 and matcher F1 vs human annotation, against Liang's 0.968 / 0.824 | 2–3 h human annotation |
| B5 | **Extraction-stability experiment, formalised** | C3 currently rests on an ad-hoc 8-run probe on one review. Make it: 5 reviews × 8 runs, report mean pairwise agreement | ~$1 |
| B6 | **α remediation attempt** | Either fix it or the failure becomes a stated finding. Try a v3 rubric: binary "would an AC weigh this?", mandatory evidence quote, on a 100-point calibration subset; report v2 **and** v3 α | ~$5 |

**B4 is the one that cannot be bought.** Budget the 2–3 hours now; a reviewer who
notices the instrument is unvalidated discards every number in the paper.

Non-blocking, do only if time: Comparison B (GPT/Claude on the 20-paper subset)
— it is a cost story, not science, and its absence is already explained.

---

## 7. Paper skeleton and page budget (NeurIPS workshop style, 8 pages max)

| § | Section | Pages | Content |
|---|---|---|---|
| 1 | Introduction | 0.75 | Deployment is outpacing measurement → C1–C5 as a bullet list of contributions |
| 2 | Related work | 0.6 | Liang-style overlap protocols · multi-agent reviewers · LLM-as-judge and its known failure modes · peer-review-as-object-of-study |
| 3 | Systems under test | 0.5 | Sagitra pipeline figure (4 specialists → dedup → meta → calibrator, with retrieval feeding a CONTEXT digest); Liang single-agent; the no-retrieval ablation; same-model invariant |
| 4 | **The CVD protocol** | 2.0 | §5 above. The contribution. Include the fairness rules box. |
| 5 | Experimental setup | 0.5 | ICLR 2026, 50 papers stratified 10/20/20, seed 42, frozen; models; τ = 7; bootstrap 1000 |
| 6 | Results | 1.75 | T1 concordance + human reference · T2 PSR + ablation *(the money table)* · T3 validity at 3 τ with the α banner · T4 decision by provenance · T5 cost · F1 aspect-emphasis figure |
| 7 | Discussion & limitations | 0.5 | What PSR ≈ 1 means for RAG reviewers · why grounding failed · venue calibration inert for ICLR · temperature unpinned (measured noise floor instead) · vendored snapshot |
| 8 | Conclusion | 0.2 | |
| — | References | — | usually outside the limit at workshops — confirm in the CFP |

Figures/tables budget: 1 system figure, 5 tables, 1 aspect figure. Cut the aspect
figure first if over length.

---

## 8. Reviewer objections, and the answer we already have

| Objection | Answer |
|---|---|
| "n = 50 is small" | Stratified, frozen before generation, every cell a bootstrap CI over papers, no cell led with a point estimate alone. And the *protocol* is the contribution. |
| "DeepSeek grades its own output" | Instruments only align pre-written text, they do not score quality; plus B4's human-validated extraction/matcher F1; plus the validity panel excludes the generating model by config gate. |
| "Contamination — the model saw ICLR 2026" | Most recent cycle; self-retrieval dropped and audited by an independent signal; and PSR is exactly the leakage diagnostic — a memorising system would not collapse under shuffle. |
| "Your judge panel doesn't agree" | Correct, and we report it as a gate rather than burying it. That α is low is a finding about the sub-field's favourite tool. |
| "You didn't beat the baseline" | We did not, and we say so with the CI. The paper's claims are C1–C5, none of which is a win claim. |
| "Why not GPT-4 / Claude?" | Comparison A holds the model constant *by design*; cross-model is a cost question, deferred and stated. |
| "Multi-agent tuned for the benchmark?" | Vendored at a pinned commit, every delta documented and byte-diffed against the product by `verify_vendor`; two of the deltas are bug fixes that ran *against* our own result. |

---

## 9. Instructions to paste into Sagitra

Paste **Block 0 first**, in the same session, then Blocks 1–3 one at a time. Do
not let it write Results — those numbers do not exist yet.

---

### BLOCK 0 — shared context (paste first, expect no output)

```
You are drafting a 4–8 page workshop paper for the NeurIPS AI for Science
workshop. LaTeX, NeurIPS workshop style, single column. I will ask for one
section at a time. Do not write sections I have not asked for. Do not write an
abstract yet.

PAPER TITLE (working): "Agreement Is Not Validity: Measuring Automated Peer
Reviewers"

WHAT THE PAPER IS. It is a MEASUREMENT paper, not a system paper. We take a
deployed multi-agent peer-review system and a published single-agent baseline,
hold the underlying LLM constant so architecture is the only variable, and
evaluate both under a protocol we propose. The protocol finds NO architecture
effect and instead exposes four failure modes that the standard overlap protocol
cannot detect. The protocol is the contribution.

THE FIVE CLAIMS. Every sentence in this paper must serve one of these. Do not
add claims outside this list.
  C1 Overlap with human reviewers is a mis-specified target: measured through one
     frozen instrument, two human reviewers of the same paper agree at F1 0.168,
     and all systems tested score above that. So "closer to human reviewers"
     cannot by itself rank automated reviewers.
  C2 Paper-specificity is a continuous quantity and retrieval augmentation
     destroys it. Our specificity ratio (accuracy on true paper–review pairings
     divided by accuracy on deliberately shuffled pairings) is ~1.05 for the full
     retrieval-augmented pipeline — its criticisms fit a random other paper as
     well as the paper it read — versus ~3.5–4.4 for the identical pipeline with
     retrieval removed. Reproduced in two independent runs. A prompt-level fix
     forcing every criticism to cite an in-paper section, table or number did NOT
     repair it.
  C3 The measuring instrument is itself an LLM and must be audited. At
     temperature 0 our extractor returned 9 to 13 points from byte-identical
     review text across 8 repetitions, with zero points repeated verbatim. We
     propose k-run consensus extraction to stabilise it.
  C4 LLM-as-judge validity assessment is not yet reliable for materiality
     judgments: a three-model, three-family panel rating criticisms for
     decision-materiality reaches Krippendorff ordinal alpha 0.331. We report
     this as an explicit gate on the metrics it feeds, at multiple thresholds.
  C5 The multi-agent architecture costs 5.9x the dollars and 16.5x the LLM calls
     of the single-agent baseline for a difference in F1 of +0.009 with a
     confidence interval spanning zero.

WHAT WE DO NOT CLAIM, ever, anywhere: that multi-agent beats single-agent; that
either system approaches human reviewer quality; that these systems should
replace or assist reviewers in production; that our judge panel is reliable; that
the results generalise beyond ICLR-style ML conference submissions.

TONE RULES.
- Plain declarative prose. No "novel", "significant", "comprehensive",
  "we believe", "it is worth noting", "in today's rapidly evolving landscape".
- No sentence that would survive unchanged if the numbers were different.
- Every empirical statement carries its number inline.
- Never write a citation you have not retrieved and verified through Google
  Scholar. If you cannot find a source for a claim, write [CITATION NEEDED: <the
  claim>] and continue — do not invent an author, year, venue or title.
- Do not soften a negative result. "We find no difference" is the sentence.

Acknowledge with "ready" and nothing else.
```

---

### BLOCK 1 — Introduction (~750 words, ~0.75 page)

```
Write Section 1, Introduction. Target 700-800 words.

Structure, in this order:

P1 — The setup. Peer review is the quality-control layer of science and it is
under measurable strain (submission growth at ML venues; reviewer load). LLM
reviewers are already being piloted by venues and shipped as products. State this
factually with citations pulled from Scholar; do not editorialise about whether
this is good.

P2 — The gap. The dominant way to evaluate such a system is to decompose reviews
into atomic points and measure overlap with human reviewers' points (the protocol
introduced by Liang et al.). Explain in two sentences why that is the natural
choice, then state the problem: overlap measures AGREEMENT, and agreement is not
VALIDITY. Two reviewers can agree and both be wrong, or disagree and both be
right. Nothing in an overlap number distinguishes a criticism that identifies a
real flaw from one that merely sounds like something a reviewer would say.

P3 — What we did. One controlled experiment: a deployed multi-agent reviewer
(four dimension specialists, cross-agent deduplication, a meta-reviewer, a score
calibrator, with retrieval-augmented literature context) against the published
single-agent prompt of Liang et al., with the SAME model at every stage so that
architecture is the only variable, on stratified ICLR 2026 submissions with real
reviews and real decisions. Plus an ablation that removes only the retrieval
context.

P4 — The headline. We find no architecture effect (state Δ F1 and that the CI
spans zero). Then pivot: the protocol we built to be able to say that is what the
paper is about, because it surfaces four things overlap alone cannot see. Give
C1-C4 as a compact bulleted contribution list, each one sentence, each carrying
its number. Add C5 as the cost sentence.

P5 — One short paragraph: what the reader should take away even if they never
build a reviewer — the specificity ratio and the instrument audit are cheap, and
any paper reporting overlap without them is reporting an unbounded number from an
unmeasured ruler.

Do not use the word "framework". Do not include a roadmap paragraph ("the rest of
this paper is organised as follows") — the workshop page budget does not permit
it.
```

---

### BLOCK 2 — Related Work (~600 words, ~0.6 page)

```
Write Section 2, Related Work. Target 550-650 words, four labelled paragraphs.
Retrieve and verify every citation through Google Scholar before using it.

Paragraph 1 — "Automated review generation." Cover the overlap-protocol lineage
and the earlier automated-review-generation work. Pull these specifically:
  - Liang et al., "Can large language models provide useful feedback on research
    papers? A large-scale empirical analysis" (2024)
  - D'Arcy et al., "MARG: Multi-Agent Review Generation for Scientific Papers"
  - Liu and Shah, "ReviewerGPT? An Exploratory Study on Using Large Language
    Models for Paper Reviewing"
  - Kang et al., "A Dataset of Peer Reviews (PeerRead)"
  - Wang et al., "ReviewRobot"
  - Lu et al., "The AI Scientist: Towards Fully Automated Open-Ended Scientific
    Discovery" (for its built-in LLM reviewer)
  - a recent survey of automated scholarly paper review
State plainly what each measured. End the paragraph with the observation that
these evaluations report overlap or preference, and none reports the reliability
of the instrument that produced the overlap.

Paragraph 2 — "Peer review as an object of study." Establish that human review
agreement is known to be low, which is what makes our human-human reference
meaningful rather than embarrassing. Pull:
  - Cortes and Lawrence on the NeurIPS 2014 consistency experiment
  - Beygelzimer et al. on the NeurIPS 2021 consistency experiment
  - Shah, "Challenges, experiments, and computational solutions in peer review"
  - Checco et al. on AI-assisted peer review predicting acceptance from
    superficial features (Nature Humanities and Social Sciences Communications)
One sentence stating the reported disagreement rates.

Paragraph 3 — "LLMs as evaluators." Establish that LLM-as-judge is standard and
that its failure modes are documented, which is what licenses our decision to
report inter-judge agreement as a gate. Pull:
  - Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"
  - Panickssery et al., "LLM Evaluators Recognize and Favor Their Own
    Generations"
  - work on position and verbosity bias in LLM judges
  - Krippendorff for the alpha statistic
End with: existing work reports judge accuracy against human labels; we report
inter-judge reliability, which is the prerequisite question.

Paragraph 4 — "Retrieval-augmented critique." Two to three sentences: RAG
(cite Lewis et al.) is the standard way to give a reviewing agent literature
context, and every multi-agent reviewer we are aware of uses some form of it. No
prior work measures whether the retrieved context makes the resulting criticism
less specific to the paper under review. That is the gap C2 fills.

Do NOT include a "our work differs in that..." sentence in each paragraph.
Instead close the section with two sentences positioning this paper against the
whole set.
```

---

### BLOCK 3 — Methodology (~1600 words, ~2 pages)

```
Write Section 4, "The CVD Protocol". Target 1500-1700 words. This is the paper's
core contribution, so it gets the most space and the most precision. Use
subsections. Include the two display blocks I specify.

Preamble (3-4 sentences): state the design rule that governs everything — every
system is measured with the same decomposition prompt, the same matcher and the
same threshold, on the same papers, and any deviation invalidates the comparison.
Then state that the protocol has three metric layers plus an instrument audit,
and that the audit comes first because a result from an unvalidated instrument is
not a result.

4.1 Decomposition and matching (the instrument)
  - Every review, human and generated, is decomposed by ONE fixed LLM extractor
    at temperature 0 into atomic points with a summary, verbatim span, and
    polarity. Weaknesses are the primary unit.
  - Two point sets are aligned by ONE fixed LLM matcher returning a similarity in
    5-10; a match is retained only at similarity >= 7 (following Liang et al.);
    each point on either side participates in at most one retained match,
    resolved greedily by descending similarity, so one vague point cannot absorb
    several distinct opposing points.
  - CRITICAL fairness point, give it its own sentence: the multi-agent system
    emits structured findings while the baseline emits prose. Feeding structured
    findings directly to the extractor would be a DIFFERENT instrument, so the
    structured findings are first serialised into the baseline's prose format by
    one fixed template, and both go through the identical extractor.
  - Both systems receive the entire paper; nothing is truncated at any point in
    the data path, and this is enforced by a static check that fails the run if
    any truncating slice appears in the review or evaluation code.

4.2 Instrument audit
  Explain that an LLM extractor is not deterministic even at temperature 0, and
  report the measured evidence: eight extractions of byte-identical review text
  produced point counts of 9,9,13,9,9,9,9,9 with no point repeated verbatim
  across all eight. Since precision is (matched points)/(system points), that
  swing alone moves precision by roughly 30% on a paper where nothing changed.
  Then define our remedy, k-run consensus extraction: extract k=3 times, align
  points across runs by fuzzy similarity of summary plus verbatim, and retain
  only points supported by at least 2 of 3 runs. Justify the merge threshold of
  65 from the measured separation — the same concern across runs scores a median
  of 84 (10th percentile 58) while different concerns within one run score a
  median of 40 with a maximum of 54 — and state the deliberate asymmetry: a
  heavily reworded repeat may lose support and be dropped, which makes the
  instrument stricter, whereas a wrong merge would corrupt a point.
  Also state the two contamination controls: retrieval is prevented from
  returning the paper under review (matched on normalised title, truncated-prefix,
  fuzzy title similarity and abstract opening), and this is then verified by an
  INDEPENDENT signal, the venue forum identifier in the retrieved link, with the
  run failing loudly on any leak.

4.3 Layer 1 — Concordance
  Define precision, recall and F1 with the counting direction fixed and stated:
  A is the system's point set, B is ONE individual human reviewer's point set;
  true and false positives are counted on A, false negatives on B; a paper's
  value is the mean over that paper's reviewers, computed per reviewer first, and
  reviewers are never merged into one pooled set. Explain why merging inflates
  the number.
  Then define the human-human reference: each of a paper's reviewers is scored
  leave-one-out against the others through the SAME extractor and matcher at the
  SAME threshold. State explicitly that it is a reference level and NOT a ceiling
  — a system can cover more of what any single reviewer raises than a second
  reviewer does — and note that precision and recall are identical there by
  construction because averaging over both directions of every unordered pair is
  symmetric.

4.4 Layer 2 — Validity
  Motivate: precision punishes a system for raising a real flaw that no human
  happened to mention, which penalises thoroughness. So a panel of three judges
  from three different model families rates every system point 1-5 for whether it
  is material to an accept/reject decision, INDEPENDENTLY of whether any human
  raised it. Define validity-adjusted precision and the validity rate of extras.
  State three design rules and why each exists:
   (i) no judge may be the model that generated the reviews under test, enforced
       before any generation is paid for, or the panel inherits self-preference
       bias;
   (ii) ratings are stored raw and never thresholded at write time, so every
       reported threshold comes from ONE round of judge calls and adding a
       threshold re-judges nothing;
   (iii) results are reported at three thresholds, because reporting one would
       let an arbitrary choice decide which system ranks higher.
  Then define Krippendorff's ordinal alpha over the panel and state that we use
  it as a GATE, not a result: below 0.67 the validity metrics are reported with
  an explicit warning attached rather than silently trusted. Add one sentence:
  a point with no stored judgment is reported as unjudged and never folded into
  the invalid count, because missing data and junk are different claims.

4.5 Layer 3 — Decision, and the specificity ratio
  Decision layer: balanced accuracy on accept/reject against the real conference
  outcome, and mean absolute error of the predicted 1-10 rating against the mean
  human rating. State that point counts and paper-level decision counts are
  separate universes that never mix. Then introduce SCORE PROVENANCE: a
  multi-agent system contains several places a score can come from — the
  meta-reviewer's post-calibration number, the specialists' formula-derived
  dimension scores, and the specialists' own self-reported ratings — and these
  disagree, so we report the decision metrics once per provenance and never blend
  them. Note that the system's internal 1-5 scale is mapped to the conference's
  1-10 scale by a linear map anchored at both ends, and that the map preserves
  ordering but not calibration.
  Specificity ratio: define PSR as accuracy on true pairings divided by accuracy
  on pairings deliberately shuffled to a different paper of the same year and
  stratum. Explain that Liang et al. used shuffling as a binary sanity check and
  that we promote it to a reported per-system quantity, because as a ratio it
  both ranks systems by how generic their criticism is and, under ablation,
  identifies which pipeline component is responsible.

4.6 Cost accounting
  Four sentences. Tokens are recorded per call and attributed to a named pipeline
  stage; dollars are always tokens times a single per-million price table fixed in
  the configuration, never estimated and never read from any system's own billing
  code; the multi-agent total sums every internal call including retrieval
  filtering, digestion, deduplication, meta-review and calibration; and we report
  calls per review alongside dollars because latency scales with calls, not cost.

Close the section with a short paragraph titled "What the protocol refuses to do"
listing the guarantees enforced automatically rather than by discipline: the
single-model invariant (the run aborts if any pipeline stage's model differs from
the system under test's model), the no-truncation static check, the judge-identity
check, and the self-retrieval audit.

Write it as flowing technical prose with equations where a definition needs one.
Do not use bullet lists except where I have explicitly asked for enumerated design
rules. Do not include any results numbers except the instrument-stability figures
in 4.2, which are methodological evidence rather than findings.
```

---

## 10. After those three sections

Write in this order once B1–B6 land:

1. **Section 3 (Systems)** — needs the pipeline figure; short, factual.
2. **Section 5 (Setup)** — a paragraph, from `config.yaml` + `manifest.json`.
3. **Section 6 (Results)** — write it yourself from `results/tables/RESULTS.md`.
   Do not let a model draft results prose from a table it did not compute; it will
   round, hedge, and invent a trend.
4. **Section 7 (Limitations)** — the list already exists in README "Known
   limitations" plus §5 of `IMPLEMENTATION_PLAN.md`. Add: n = 50, α = 0.331,
   single venue, single generator model, vendored snapshot.
5. **Abstract** last, from the finished paper.
6. **AI-usage disclosure** — check the workshop CFP; if a statement is required,
   one exists as `/ars-disclosure`.
