"""Emit the results tables: the eight metrics, plus the panel's alpha once.

Spec Part 8 reporting rules, enforced here:
  * metrics 1-5, 7, 8 per system; metric 6 once, describing the panel
  * every per-system cell is a mean with a 95% bootstrap CI over papers
  * metrics 4 and 5 appear once per tau, from one round of judging
  * metric 8 (MAE) is the only lower-is-better number and is labelled as such

    python -m src.tables
"""
from __future__ import annotations

import argparse
import json
import sys

from .common import data_dir, load_config, read_json, results_dir, strata_order

LABELS = {
    "S-MA-allDS": "**S-MA, Sagitra multi-agent**",
    "S-MA-noCtx": "S-MA-noCtx (ablation: no retrieval context)",
    "S-SA-Liang-DS": "S-SA-Liang-DS, single-agent",
    "S-MA-prod": "S-MA-prod (shipped hybrid)",
    "S-SA-Liang-Sonnet": "S-SA-Liang-Sonnet",
    "S-SA-Liang-GPT": "S-SA-Liang-GPT",
    "S-SA-Liang-Claude": "S-SA-Liang-Claude",
}
ORDER = ["S-SA-Liang-DS", "S-MA-allDS", "S-MA-noCtx", "S-MA-prod",
         "S-SA-Liang-Sonnet", "S-SA-Liang-GPT", "S-SA-Liang-Claude"]


def load(name: str) -> dict:
    path = results_dir("tables") / name
    return json.loads(path.read_text()) if path.exists() else {}


def cell(ci: dict | None, places: int = 3) -> str:
    if not ci or ci.get("value") is None:
        return "—"
    return f"{ci['value']:.{places}f} [{ci['lo']:.{places}f}, {ci['hi']:.{places}f}]"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main() -> int:
    argparse.ArgumentParser().parse_args()
    stats, ms = load("stats.json"), load("metrics_summary.json")
    if not stats or not ms:
        print("No stats.json / metrics_summary.json. Run metrics -> stats first.")
        return 1

    cfg = load_config()
    taus = [float(t) for t in stats.get("taus", cfg["judges"]["tau_values"])]
    systems = [s for s in ORDER if s in stats["systems"]]
    manifest = {}
    mp = data_dir("papers") / "manifest.json"
    if mp.exists():
        manifest = read_json(mp)
    # What was actually measured, which is not the frozen set on a --limit run.
    n_analysed = max((s.get("n_papers", 0) for s in ms.get("systems", {}).values()),
                     default=0)

    P = [
        "# Results — Metrics Specification",
        "",
        f"ICLR {cfg['data']['iclr_year']} · {n_analysed} of "
        f"{manifest.get('n_papers', '?')} frozen papers analysed "
        f"{manifest.get('strata_actual', '')} · seed {cfg['data']['seed']} · "
        f"matcher threshold {cfg['evaluation']['match_threshold']} · "
        f"{stats['bootstrap_n']} bootstrap resamples over papers",
        "",
        f"Extractor and matcher: `{cfg['evaluation']['extractor_model']}` — one frozen "
        f"instrument, applied identically to human reviews and to both systems.",
        "",
        "Every cell is a mean with a 95% bootstrap CI over papers.",
        "",
        "## Metrics 1-3 — overlap with human reviewers",
        "",
        "Counted against each human reviewer separately and averaged over that "
        "paper's reviewers. TP and FP are counted on the system's point list, "
        "FN on the human's.",
        "",
    ]

    rows = []
    ha, ha_ci = ms.get("human_agreement"), stats["systems"].get("HUMAN", {})
    if ha:
        rows.append(["*Human reviewer (inter-reviewer agreement)*",
                     f"{ha.get('mean_points') or 0:.1f}", "—",
                     cell(ha_ci.get("precision")), cell(ha_ci.get("recall")),
                     cell(ha_ci.get("f1"))])
    for sid in systems:
        c, s = stats["systems"][sid], ms["systems"].get(sid, {})
        rows.append([LABELS.get(sid, sid),
                     f"{s.get('mean_system_points') or 0:.1f}",
                     f"{s.get('mean_human_points') or 0:.1f}",
                     cell(c.get("precision")), cell(c.get("recall")), cell(c.get("f1"))])
    P += [md_table(["System", "Points raised", "Human points",
                    "1 Precision", "2 Recall", "3 F1"], rows), ""]

    if ha:
        P += [
            f"The first row is the same three metrics with one human reviewer "
            f"standing in for the system: each of a paper's reviewers is scored "
            f"leave-one-out against the others, over {ha['n_pairs']} reviewer "
            f"pairs, through the same extractor and matcher at the same "
            f"threshold.",
            "",
            "It is a **reference level, not a bound** — every system here scores "
            "above it, which is possible because a system can cover more of what "
            "any single reviewer raises than a second reviewer does. Read the "
            "absolute numbers against it rather than against 1.0: this metric "
            "rewards agreement with ONE arbitrary other reviewer, and two experts "
            "on the same paper largely write about different things.",
            "",
            "Two things it does not say. Precision and recall are identical there "
            "by construction, since averaging over both directions of every "
            "unordered pair is symmetric — it is one number, not two. And "
            "agreement is not correctness: two reviewers can agree and both be "
            "wrong, or disagree and both be right, so nothing in this row speaks "
            "to whether human reviews are good. Only metrics 4-5 point at that.",
            "",
        ]

    P += [f"## Metrics 4-5 — validity-adjusted, at {len(taus)} thresholds",
          "",
          "The judge panel rates every system point 1-5 for whether it is a real flaw "
          "in the paper, independently of whether a human raised it. Raw ratings are "
          f"stored once and `tau` applied afterwards, so all {len(taus)} blocks below "
          "come from a SINGLE round of judging — adding a threshold costs nothing and "
          "re-judges nothing.",
          "",
          "Several thresholds are reported because one would let an arbitrary choice "
          "decide the ranking. Read them together: if a system leads at one tau and "
          "trails at another, that is a fact about the panel's rating distribution, "
          "not about the system.",
          "",
          "`Precision_adj` gives credit for extra points the judges confirm are real. "
          "`Validity rate` is the fraction of a system's *extra* points that are "
          "legitimate — N/A when a system raised nothing beyond the human.",
          ""]
    for tau in taus:
        rows = []
        for sid in systems:
            c = stats["systems"][sid]
            rows.append([LABELS.get(sid, sid),
                         cell(c.get(f"precision_adj@{tau}")),
                         cell(c.get(f"validity_rate@{tau}"))])
        P += [f"**tau = {tau:g}** — valid when the three judges' mean rating is "
              f"at least {tau:g}", "",
              md_table(["System", "4 Precision_adj", "5 Validity rate of extras"], rows),
              ""]

    panel = ms.get("panel", {})
    P += ["## Metric 6 — judge agreement (reported once, describes the panel)", ""]
    if panel.get("alpha") is None:
        P += [f"Not computed: {panel.get('note', 'no judged points')}.", ""]
    else:
        P += [f"**Krippendorff's alpha (ordinal) = {panel['alpha']:.3f}** over "
              f"{panel['n_points']} judged points — {panel['interpretation']}.", "",
              "Judges: " + ", ".join(f"`{m}`" for m in panel.get("judges", [])), ""]
        if not panel.get("trustworthy"):
            P += ["> **alpha < 0.67.** The panel's ratings are noisy, so metrics 4 and "
                  "5 above should not be trusted until the rubric is tightened or a "
                  "judge replaced (spec Part 10).", ""]

    P += ["## Metrics 7-8 — decision layer", "",
          "Computed across papers against the real ICLR outcome, accept as the "
          "positive class. These are paper-level decision counts and share "
          "nothing with the point counts above.",
          "",
          "Sagitra scores 1-5, ICLR scores 1-10, so the product's scores are "
          "rescaled linearly with both ends anchored:",
          "",
          "```",
          "iclr = 1 + (sagitra - 1) x (10 - 1) / (5 - 1) = 1 + (sagitra - 1) x 9/4",
          "```",
          "",
          "Three variants, reported separately and never blended:",
          "",
          "- **direct** — the model was asked outright for a 1-10 ICLR rating. "
          "The only variant the single-agent baseline has; for the multi-agent "
          "system it exists only under `vendor.meta_prompt: \"iclr\"`.",
          "- **meta** — the product's own 0-5 `overall`, rescaled. "
          "Post-synthesis, post-calibrator: the number the product ships.",
          "- **agents** — the four specialists' dimension scores averaged, then "
          "rescaled. Bypasses the meta-reviewer entirely.",
          "",
          f"Accept when the rescaled score is at least "
          f"{cfg['sagitra'].get('decision_threshold', 6.0):g} — ICLR's own "
          f"boundary, fixed from the rubric and never tuned on outcomes.",
          ""]
    rows = []
    for sid in systems:
        c, s = stats["systems"][sid], ms["systems"].get(sid, {})
        for variant in ("direct", "meta", "agents", "agents_llm"):
            d = (s.get("decision") or {}).get(variant, {})
            if not d.get("n_with_decision") and d.get("score_mae") is None:
                continue
            # `direct` was pinned to None, so the single-agent baseline — whose
            # ONLY variant this is — showed "—" in the one column a reader uses
            # to compare it against the human mean, even though its MAE was
            # computed from exactly those scores. src.metrics now aggregates it
            # under "predicted_score" alongside the other three.
            key = {"direct": "predicted_score", "meta": "score_meta_scaled",
                   "agents": "score_agents_scaled",
                   "agents_llm": "score_agents_llm_scaled"}[variant]
            mean_score = s.get(key) if key else None
            rows.append([LABELS.get(sid, sid), f"`{variant}`",
                         f"{mean_score:.2f}" if mean_score is not None else "—",
                         cell(c.get(f"balanced_accuracy::{variant}")),
                         cell(c.get(f"score_mae::{variant}"), 2),
                         f"{d.get('tp_d', 0)}/{d.get('tn_d', 0)}/"
                         f"{d.get('fp_d', 0)}/{d.get('fn_d', 0)}",
                         f"{d.get('n_with_decision', 0)}/{d.get('n_papers', 0)}"])
    P += [md_table(["System", "Score variant", "Mean score (1-10)",
                    "7 Balanced accuracy", "8 Score MAE (lower better)",
                    "TP_d/TN_d/FP_d/FN_d", "Emitted a decision"], rows),
          "",
          "**Metric 8 is the only lower-is-better number in this document.**",
          "",
          "> The calibrator clamps `overall` to [1.0, 4.5], so the rescaled "
          "`meta` score cannot exceed **8.875** and can never say \"strong "
          "accept\". Rescaling makes that ceiling visible; it does not remove "
          "it. A linear map also preserves ordering but not calibration — "
          "Sagitra's 3/5 and a reviewer's 5.5/10 are not claims about the same "
          "thing.",
          ""]

    P += ["## F1 by outcome stratum", ""]
    rows = []
    for sid in systems:
        bys = ms["systems"].get(sid, {}).get("by_stratum_f1", {})
        rows.append([LABELS.get(sid, sid)] +
                    [f"{bys[t]:.3f}" if bys.get(t) is not None else "—"
                     for t in strata_order()])
    P += [md_table(["System"] + [t.capitalize() for t in strata_order()], rows), ""]

    if "paired_f1" in stats:
        t = stats["paired_f1"]
        P += ["## Paired comparison on metric 3 (F1)", ""]
        if "mean_diff" in t:
            P += [md_table(["Comparison", "Mean difference", "95% CI",
                            "p (Wilcoxon)", "CI excludes 0"],
                           [["S-MA-allDS vs S-SA-Liang-DS",
                             f"{t['mean_diff']:+.3f}",
                             f"[{t['diff_ci']['lo']:+.3f}, {t['diff_ci']['hi']:+.3f}]",
                             f"{t['p_value']:.4g}" if "p_value" in t else t.get("note", "—"),
                             "yes" if t.get("ci_excludes_zero") else "no"]]), ""]
        else:
            P += [t.get("note", ""), ""]

    unj = {sid: round(ms["systems"][sid].get("fp_unjudged") or 0, 2) for sid in systems
           if (ms["systems"].get(sid, {}).get("fp_unjudged") or 0) > 0}
    if unj:
        P += ["> **Incomplete panel.** Some extra points have no judgement and are "
              f"excluded from metrics 4 and 5 rather than counted as invalid: {unj}. "
              "Run `python -m src.judge --all` to complete it.", ""]

    out = results_dir("tables") / "RESULTS.md"
    out.write_text("\n".join(P))
    print("\n".join(P))
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
