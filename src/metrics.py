"""The eight metrics of the Metrics Specification, and nothing else.

    1 Precision                     TP / (TP + FP)                    higher better
    2 Recall                        TP / (TP + FN)                    higher better
    3 F1                            2PR / (P + R)                     higher better
    4 Validity-adjusted precision   (TP+FPv) / (TP+FPv+FPi)           higher better
    5 Validity rate of extras       FPv / (FPv + FPi)                 higher better
    6 Krippendorff's alpha          ordinal, over 3 judges            report ONCE
    7 Balanced accuracy             (TPR + TNR) / 2                   higher better
    8 Score MAE                     mean |system - human| rating      LOWER better

Metrics 4 and 5 are reported at every tau in `judges.tau_values`, all derived
from the same stored raw ratings — one round of judge calls, several thresholds.

Counting rules that are easy to get wrong, so they are stated here:

* TP/FP are counted on the SYSTEM's list, FN on the HUMAN's. Every system point
  is either a TP or an FP; every human point is either matched or an FN.
* Point counts (TP/FP/FN) and decision counts (TP_d/TN_d/FP_d/FN_d) are separate
  universes and never mix.
* A paper's metric is the AVERAGE over its human reviewers, computed per
  reviewer first. Reviewers are never merged into one giant B.

`human_agreement_rows` adds no ninth metric: it is metrics 1-3, unchanged, with
one human reviewer standing in for the system. It reports what score a domain
expert earns on this scale, so absolute numbers can be read against something
other than an unreachable 1.0.

    python -m src.metrics
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict

from .common import (
    JsonlStore, data_dir, load_config, load_papers, results_dir, strata_order, write_json,
)
from .generate import SYSTEMS
from .judge import load_ratings

ACCEPT_TIERS = {"oral", "spotlight", "poster"}


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


# ── Part 3: precision / recall / F1 ─────────────────────────────────────────

def precision(tp: int, fp: int) -> float:
    return tp / (tp + fp) if (tp + fp) else 0.0


def recall(tp: int, fn: int) -> float:
    return tp / (tp + fn) if (tp + fn) else 0.0


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) else 0.0


# ── Part 4: validity-adjusted precision / validity rate ─────────────────────

def split_fp_by_validity(fp_point_ids: list[str], ratings: dict, paper_id: str,
                         tau: float) -> tuple[int, int, int]:
    """(FP_valid, FP_invalid, FP_unjudged) at this tau.

    A point with no stored judgement is counted separately rather than silently
    treated as invalid — an unjudged point is missing data, and folding it into
    FP_invalid would make an incomplete panel look like a system raising junk.
    """
    fp_valid = fp_invalid = unjudged = 0
    for pid in fp_point_ids:
        r = ratings.get(f"{paper_id}::{pid}")
        got = [v for v in (r or {}).values() if v is not None]
        if not got:
            unjudged += 1
            continue
        if statistics.mean(got) >= tau:
            fp_valid += 1
        else:
            fp_invalid += 1
    return fp_valid, fp_invalid, unjudged


def precision_adjusted(tp: int, fp_valid: int, fp_invalid: int) -> float:
    denom = tp + fp_valid + fp_invalid
    return (tp + fp_valid) / denom if denom else 0.0


def validity_rate(fp_valid: int, fp_invalid: int) -> float | None:
    """None, not 0.0, when a system raised nothing beyond the human — the metric
    is undefined there and a 0 would read as 'all its extras were junk'."""
    denom = fp_valid + fp_invalid
    return fp_valid / denom if denom else None


# ── Part 5: Metric 6, judge agreement ───────────────────────────────────────

def panel_alpha(all_ratings: list[dict], models: list[str]) -> dict:
    """Krippendorff's ordinal alpha over the whole panel, reported once."""
    import numpy as np
    import krippendorff

    if not all_ratings:
        return {"alpha": None, "n_points": 0, "note": "no judged points"}
    matrix = np.array(
        [[(r.get(m) if r.get(m) is not None else np.nan) for r in all_ratings]
         for m in models], dtype=float)
    n_missing = int(np.isnan(matrix).sum())
    try:
        alpha = float(krippendorff.alpha(reliability_data=matrix,
                                         level_of_measurement="ordinal"))
    except Exception as e:  # noqa: BLE001
        return {"alpha": None, "n_points": len(all_ratings), "note": f"failed: {e}"}

    band = ("strong" if alpha >= 0.8 else
            "acceptable" if alpha >= 0.67 else "WEAK — do not trust metrics 4/5")
    return {"alpha": alpha, "n_points": len(all_ratings), "judges": models,
            "missing_ratings": n_missing, "interpretation": band,
            "trustworthy": alpha >= 0.67}


# ── Part 7: decision metrics ────────────────────────────────────────────────

#: Where a system's 1-10 paper score comes from. Metrics 7 and 8 are computed
#: once per variant, never blended — a system whose meta-reviewer disagrees with
#: its own specialists should show that as two different numbers.
#:
#:   direct  the model was asked outright for a 1-10 ICLR rating. The only
#:           variant the single-agent baseline has, and for the multi-agent
#:           system it exists only under vendor.meta_prompt: "iclr".
#:   meta    the product's own 0-5 `overall`, rescaled by 1 + (s-1)*9/4.
#:           Post-synthesis, post-calibrator — the number the product ships.
#:   agents  the four specialists' dimension scores averaged, then rescaled.
#:           Those scores are the product's COUNT-BASED formula: 2.5 + weights
#:           per strength - weights per weakness, clamped to [1.0, 4.5]. No
#:           model ever sees the number.
#:   agents_llm  the four specialists' OWN 1-5 ratings, averaged and rescaled.
#:           Requires vendor.agent_self_score. Reported beside `agents` so the
#:           run measures whether a judged score beats a counted one.
SCORE_VARIANTS = {
    "direct": ("predicted_score", "predicted_decision"),
    "meta": ("score_meta_scaled", "decision_meta"),
    "agents": ("score_agents_scaled", "decision_agents"),
    "agents_llm": ("score_agents_llm_scaled", "decision_agents_llm"),
}


def balanced_accuracy(tp_d: int, tn_d: int, fp_d: int, fn_d: int) -> float:
    tpr = tp_d / (tp_d + fn_d) if (tp_d + fn_d) else 0.0
    tnr = tn_d / (tn_d + fp_d) if (tn_d + fp_d) else 0.0
    return (tpr + tnr) / 2


# ── assembly ────────────────────────────────────────────────────────────────

def per_paper_rows(system_id: str, taus: list[float]) -> list[dict]:
    """One row per paper: metrics 1-5 averaged over that paper's reviewers,
    plus the decision inputs for metrics 7-8."""
    mpath = data_dir("matches") / f"{system_id}.jsonl"
    if not mpath.exists():
        return []
    papers = {p["paper_id"]: p for p in load_papers()}
    reviews = {r["paper_id"]: r for r in
               JsonlStore(data_dir("reviews_generated") / f"{system_id}.jsonl",
                          key="paper_id").read()}
    points = {r["paper_id"]: r["points"] for r in
              JsonlStore(data_dir("points") / f"{system_id}.jsonl",
                         key="source_id").read()}
    ratings = load_ratings(system_id)

    by_paper: dict[str, list[dict]] = defaultdict(list)
    for rec in JsonlStore(mpath, key="pair_id").read():
        by_paper[rec["paper_id"]].append(rec)

    rows = []
    for pid, pairs in by_paper.items():
        paper = papers[pid]
        all_ids = [p["point_id"] for p in points.get(pid, [])]

        per_rev: list[dict] = []
        for pr in pairs:
            # Matcher indices are 1-based positions into the point list.
            matched_a_idx = {m["a"] for m in pr["matches"]}
            tp = len(matched_a_idx)
            fp = pr["n_a"] - tp
            fn = pr["n_b"] - len(({m["b"] for m in pr["matches"]}))
            fp_ids = [all_ids[i - 1] for i in range(1, pr["n_a"] + 1)
                      if i not in matched_a_idx and i - 1 < len(all_ids)]

            p_, r_ = precision(tp, fp), recall(tp, fn)
            row = {"tp": tp, "fp": fp, "fn": fn, "fp_unjudged": 0,
                   "precision": p_, "recall": r_, "f1": f1(p_, r_)}
            for tau in taus:
                fv, fi, fu = split_fp_by_validity(fp_ids, ratings, pid, tau)
                row[f"precision_adj@{tau}"] = precision_adjusted(tp, fv, fi)
                row[f"validity_rate@{tau}"] = validity_rate(fv, fi)
                row[f"fp_valid@{tau}"], row[f"fp_invalid@{tau}"] = fv, fi
                # tau-independent: a point is unjudged because no rating exists,
                # not because of where the threshold sits.
                row["fp_unjudged"] = fu
            per_rev.append(row)

        if not per_rev:
            continue
        rev = reviews.get(pid, {})
        agg = {
            "system_id": system_id, "paper_id": pid,
            "outcome": paper["outcome"],
            "n_reviewers": len(per_rev),
            "n_system_points": pairs[0]["n_a"],
            "mean_human_points": _mean([p["n_b"] for p in pairs]),
            # metrics 1-3, averaged over reviewers (spec Part 2)
            "precision": _mean([x["precision"] for x in per_rev]),
            "recall": _mean([x["recall"] for x in per_rev]),
            "f1": _mean([x["f1"] for x in per_rev]),
            "tp": _mean([x["tp"] for x in per_rev]),
            "fp": _mean([x["fp"] for x in per_rev]),
            "fn": _mean([x["fn"] for x in per_rev]),
            "fp_unjudged": _mean([x["fp_unjudged"] for x in per_rev]),
            # decision inputs for metrics 7-8, one set per score variant
            "true_accept": paper["outcome"] in ACCEPT_TIERS,
            "avg_human_score": paper.get("avg_human_score"),
            "agent_scores_5": rev.get("agent_scores_5"),
            "meta_prompt": rev.get("meta_prompt"),
        }
        human = paper.get("avg_human_score")
        for variant, (score_key, dec_key) in SCORE_VARIANTS.items():
            sc, dec = rev.get(score_key), rev.get(dec_key)
            agg[f"pred_score::{variant}"] = sc
            agg[f"pred_decision::{variant}"] = dec
            agg[f"abs_score_error::{variant}"] = (
                abs(sc - human) if (sc is not None and human is not None) else None)
        for tau in taus:
            for k in (f"precision_adj@{tau}", f"validity_rate@{tau}",
                      f"fp_valid@{tau}", f"fp_invalid@{tau}"):
                agg[k] = _mean([x[k] for x in per_rev])
        rows.append(agg)
    return rows


def human_agreement_rows() -> list[dict]:
    """Metrics 1-3 with one human reviewer standing in for the system.

    NOT a ceiling. Every system in the pilot scores above it, and a bound that
    everything clears is not a bound. It is the level a domain expert reaches on
    this scale, which is what makes 0.20 readable: the metric rewards agreement
    with ONE arbitrary other reviewer, and two experts on the same paper largely
    write about different things.

    It is also not a claim about whether human reviews are any good. Agreement is
    not correctness — two reviewers can agree and both be wrong, or disagree and
    both be right. Only the validity panel (metrics 4-5) points at correctness.

    Leave-one-out, mirroring `per_paper_rows` exactly: a reviewer's value is the
    mean over the OTHER reviewers of that paper, and the paper's value is the
    mean over reviewers. `match.run_human_ceiling` stores each pair once and
    records both directions from the one match set, so a stored pair (A, B)
    expands into two directed edges here.

    Precision and recall come out identical by construction, because averaging
    over both directions of every unordered pair is symmetric. That is a property
    of the baseline, not a bug, and the table's caption says so.
    """
    mpath = data_dir("matches") / "HUMAN.jsonl"
    if not mpath.exists():
        return []
    papers = {p["paper_id"]: p for p in load_papers()}

    by_paper: dict[str, list[dict]] = defaultdict(list)
    for rec in JsonlStore(mpath, key="pair_id").read():
        by_paper[rec["paper_id"]].append(rec)

    rows = []
    for pid, pairs in by_paper.items():
        # Keyed by the reviewer playing the system's role. Each entry is that
        # reviewer's (n_points, tp) and the opposing reviewer's, so precision and
        # recall are counted on the same sides as in per_paper_rows.
        edges: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
        for pr in pairs:
            ta = len({m["a"] for m in pr["matches"]})
            tb = len({m["b"] for m in pr["matches"]})
            edges[pr["a_review_id"]].append((pr["n_a"], ta, pr["n_b"], tb))
            edges[pr["b_review_id"]].append((pr["n_b"], tb, pr["n_a"], ta))

        per_rev = []
        for lst in edges.values():
            ps, rs, fs = [], [], []
            for n_own, tp_own, n_other, tp_other in lst:
                p_ = precision(tp_own, n_own - tp_own)
                r_ = recall(tp_own, n_other - tp_other)
                ps.append(p_)
                rs.append(r_)
                fs.append(f1(p_, r_))
            per_rev.append({"precision": _mean(ps), "recall": _mean(rs),
                            "f1": _mean(fs), "n_points": lst[0][0]})
        if not per_rev:
            continue

        paper = papers.get(pid, {})
        rows.append({
            "system_id": "HUMAN",
            "paper_id": pid,
            "outcome": paper.get("outcome"),
            "n_reviewers": len(per_rev),
            "n_pairs": len(pairs),
            "mean_points": _mean([x["n_points"] for x in per_rev]),
            "precision": _mean([x["precision"] for x in per_rev]),
            "recall": _mean([x["recall"] for x in per_rev]),
            "f1": _mean([x["f1"] for x in per_rev]),
        })
    return rows


def decision_metrics(rows: list[dict], variant: str = "meta") -> dict:
    """Metric 7 and 8 for ONE score variant, computed across papers."""
    tp_d = tn_d = fp_d = fn_d = 0
    for r in rows:
        d = r.get(f"pred_decision::{variant}")
        if d not in ("accept", "reject"):
            continue
        pred, truth = d == "accept", r["true_accept"]
        if pred and truth:
            tp_d += 1
        elif not pred and not truth:
            tn_d += 1
        elif pred and not truth:
            fp_d += 1
        else:
            fn_d += 1
    errs = [r[f"abs_score_error::{variant}"] for r in rows
            if r.get(f"abs_score_error::{variant}") is not None]
    n_dec = tp_d + tn_d + fp_d + fn_d
    return {
        "variant": variant,
        "tp_d": tp_d, "tn_d": tn_d, "fp_d": fp_d, "fn_d": fn_d,
        "n_with_decision": n_dec, "n_papers": len(rows),
        # None, not 0.0, when no paper produced a decision. A system whose
        # meta-reviewer emitted nothing scored 0.000 here, which reads as
        # "always wrong" rather than "never answered".
        "balanced_accuracy": balanced_accuracy(tp_d, tn_d, fp_d, fn_d) if n_dec else None,
        "score_mae": statistics.mean(errs) if errs else None,
        "n_with_score": len(errs),
    }


def build() -> dict:
    cfg = load_config()
    taus = [float(t) for t in cfg["judges"]["tau_values"]]
    models = list(cfg["judges"]["models"])

    all_rows: list[dict] = []
    summary: dict = {"taus": taus, "systems": {}}

    for sid in SYSTEMS:
        rows = per_paper_rows(sid, taus)
        if not rows:
            continue
        all_rows += rows
        s = {
            "n_papers": len(rows),
            "mean_system_points": _mean([r["n_system_points"] for r in rows]),
            "mean_human_points": _mean([r["mean_human_points"] for r in rows]),
            "precision": _mean([r["precision"] for r in rows]),
            "recall": _mean([r["recall"] for r in rows]),
            "f1": _mean([r["f1"] for r in rows]),
            "fp_unjudged": _mean([r["fp_unjudged"] for r in rows]),
            # Metrics 7-8, once per score variant. Variants a system never
            # produced report n_with_decision = 0 and a null accuracy rather
            # than a zero, so "never answered" cannot read as "always wrong".
            "decision": {v: decision_metrics(rows, v) for v in SCORE_VARIANTS},
        }
        # The headline pair the spec asks for, named plainly.
        # `direct` is the single-agent baseline's ONLY score variant, so without
        # this its mean was the one cell the reader could not see — the printer
        # and the tables both look it up as "predicted_score" and got None, so
        # the column rendered "—" even though MAE was computed from the same
        # numbers. The other three variants were already named below.
        s["predicted_score"] = _mean([r["pred_score::direct"] for r in rows])
        s["score_meta_scaled"] = _mean([r["pred_score::meta"] for r in rows])
        s["score_agents_scaled"] = _mean([r["pred_score::agents"] for r in rows])
        s["score_agents_llm_scaled"] = _mean([r["pred_score::agents_llm"] for r in rows])
        s["mean_human_score"] = _mean([r["avg_human_score"] for r in rows])
        for tau in taus:
            s[f"precision_adj@{tau}"] = _mean([r[f"precision_adj@{tau}"] for r in rows])
            s[f"validity_rate@{tau}"] = _mean([r[f"validity_rate@{tau}"] for r in rows])
        s["by_stratum_f1"] = {
            t: _mean([r["f1"] for r in rows if r["outcome"] == t]) for t in strata_order()
        }
        summary["systems"][sid] = s

    # The human-human agreement baseline. A sibling of `panel`, deliberately NOT
    # an entry in `systems`: it has no metrics 4-8, and every loop over `systems`
    # in this file, stats.py and tables.py would otherwise pick it up as an arm.
    # Its per-paper rows DO go into per_paper_metrics.jsonl under system_id
    # "HUMAN", which is what gets it bootstrapped by stats.py for free.
    h_rows = human_agreement_rows()
    if h_rows:
        all_rows += h_rows
        summary["human_agreement"] = {
            "n_papers": len(h_rows),
            "n_pairs": sum(r["n_pairs"] for r in h_rows),
            "mean_points": _mean([r["mean_points"] for r in h_rows]),
            "precision": _mean([r["precision"] for r in h_rows]),
            "recall": _mean([r["recall"] for r in h_rows]),
            "f1": _mean([r["f1"] for r in h_rows]),
        }

    # Metric 6 — one number for the panel, over every judged point of every system
    judged: list[dict] = []
    for sid in SYSTEMS:
        path = data_dir("judgments") / f"{sid}.jsonl"
        if path.exists():
            judged += [r["ratings"] for r in JsonlStore(path, key="key").read()]
    summary["panel"] = panel_alpha(judged, models)

    out = results_dir("tables") / "per_paper_metrics.jsonl"
    with out.open("w") as fh:
        for r in all_rows:
            fh.write(json.dumps(r) + "\n")
    write_json(results_dir("tables") / "metrics_summary.json", summary)
    return summary


def main() -> int:
    argparse.ArgumentParser().parse_args()
    summary = build()
    if not summary["systems"]:
        print("Nothing to summarise. Run generate -> decompose -> match -> judge first.")
        return 1

    taus = summary["taus"]
    print(f"\n{'system':20s} {'n':>3s} {'pts':>5s} {'Prec':>6s} {'Recall':>7s} {'F1':>6s}"
          + "".join(f"  P_adj@{t:<4g} Valid@{t:<4g}" for t in taus)
          + f" {'BalAcc':>7s} {'MAE':>6s}")
    print("-" * (52 + 24 * len(taus)))

    def f(v, w=6, p=3):
        return f"{v:>{w}.{p}f}" if isinstance(v, (int, float)) else f"{'—':>{w}}"

    ha = summary.get("human_agreement")
    if ha:
        print(f"{'HUMAN (agreement)':20s} {ha['n_papers']:>3d} "
              f"{f(ha['mean_points'], 5, 1)} "
              f"{f(ha['precision'])} {f(ha['recall'], 7)} {f(ha['f1'])}")

    for sid, s in summary["systems"].items():
        line = (f"{sid:20s} {s['n_papers']:>3d} {s['mean_system_points']:>5.1f} "
                f"{f(s['precision'])} {f(s['recall'], 7)} {f(s['f1'])}")
        for t in taus:
            line += f"  {f(s[f'precision_adj@{t}'], 10)} {f(s[f'validity_rate@{t}'], 10)}"
        print(line)

    if ha:
        print(f"\n  HUMAN (agreement) is metrics 1-3 with one reviewer standing in "
              f"for the system, over {ha['n_pairs']} reviewer pairs.")
        print("  A reference level, NOT a bound — systems can and do score above it. "
              "P = R there by construction.")

    print(f"\n{'Metrics 7-8 by score variant':52s}"
          f"  (1-10 scale; MAE LOWER is better)")
    print(f"{'system':20s} {'variant':8s} {'mean score':>11s} {'human':>7s} "
          f"{'BalAcc':>8s} {'MAE':>7s} {'decided':>9s}")
    print("-" * 76)
    for sid, s in summary["systems"].items():
        for variant, d in s["decision"].items():
            if not d["n_with_decision"] and d["score_mae"] is None:
                continue                      # this system never produced it
            key = {"direct": "predicted_score", "meta": "score_meta_scaled",
                   "agents": "score_agents_scaled",
                   "agents_llm": "score_agents_llm_scaled"}[variant]
            print(f"{sid:20s} {variant:8s} {f(s.get(key), 11, 2)} "
                  f"{f(s.get('mean_human_score'), 7, 2)} "
                  f"{f(d['balanced_accuracy'], 8)} {f(d['score_mae'], 7, 2)} "
                  f"{d['n_with_decision']:>4d}/{d['n_papers']:<4d}")

    p = summary["panel"]
    print("\nMetric 6 — judge agreement (Krippendorff ordinal alpha)")
    if p.get("alpha") is None:
        print(f"  n/a: {p.get('note')}")
    else:
        print(f"  alpha = {p['alpha']:.3f} over {p['n_points']} points — {p['interpretation']}")
        print(f"  judges: {', '.join(p['judges'])}")
        if not p["trustworthy"]:
            print("  ! alpha < 0.67 — metrics 4 and 5 are not trustworthy until the "
                  "panel is fixed (spec Part 10)")
    unj = [(sid, s["fp_unjudged"]) for sid, s in summary["systems"].items()
           if (s.get("fp_unjudged") or 0) > 0]
    if unj:
        print(f"\n  ! unjudged FP points (excluded from metrics 4/5, not counted as "
              f"invalid): {dict(unj)}")
        print("    run `python -m src.judge --all` to complete the panel")

    print(f"\n  wrote {results_dir('tables') / 'metrics_summary.json'}")
    print(f"  wrote {results_dir('tables') / 'per_paper_metrics.jsonl'}")
    print("\n  MAE is the only metric where LOWER is better.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
