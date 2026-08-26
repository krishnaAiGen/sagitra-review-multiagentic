"""95% bootstrap confidence intervals over papers, for every per-system metric.

Spec Part 8: resample the papers with replacement 1000 times, recompute the
metric each time, take the 2.5th and 97.5th percentiles.

Two shapes of metric need different handling, and conflating them is the easy
mistake:

* Metrics 1-5 and 8 are per-paper values, so a resample is a resample of those
  values and the statistic is their mean.
* Metric 7 (balanced accuracy) is NOT a per-paper value — it is computed from
  confusion counts pooled across papers. Resampling paper-level balanced
  accuracies would be wrong, so the PAPERS are resampled and the confusion
  counts are rebuilt from scratch inside every bootstrap iteration.

Metric 6 (alpha) describes the panel, not a system, and is not bootstrapped.

    python -m src.stats
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

import numpy as np

from .common import load_config, results_dir, write_json
from .metrics import SCORE_VARIANTS, balanced_accuracy

PAIRED = ("S-MA-allDS", "S-SA-Liang-DS")


def load_rows() -> list[dict]:
    path = results_dir("tables") / "per_paper_metrics.jsonl"
    if not path.exists():
        raise SystemExit("No per-paper metrics. Run `python -m src.metrics` first.")
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def ci_of_mean(values, n_boot: int, seed: int) -> dict:
    vals = np.array([v for v in values if v is not None], dtype=float)
    if len(vals) == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    boots = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    return {"value": float(vals.mean()),
            "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)),
            "n": int(len(vals))}


def ci_of_balanced_accuracy(rows: list[dict], n_boot: int, seed: int,
                            variant: str = "meta") -> dict:
    """Resample PAPERS and rebuild the confusion counts each time."""
    key = f"pred_decision::{variant}"
    usable = [r for r in rows if r.get(key) in ("accept", "reject")]
    if not usable:
        return {"value": None, "lo": None, "hi": None, "n": 0}

    def ba(sample: list[dict]) -> float:
        tp = tn = fp = fn = 0
        for r in sample:
            pred, truth = r[key] == "accept", r["true_accept"]
            if pred and truth:
                tp += 1
            elif not pred and not truth:
                tn += 1
            elif pred and not truth:
                fp += 1
            else:
                fn += 1
        return balanced_accuracy(tp, tn, fp, fn)

    rng = np.random.default_rng(seed)
    idx = np.arange(len(usable))
    boots = [ba([usable[i] for i in rng.choice(idx, size=len(idx), replace=True)])
             for _ in range(n_boot)]
    return {"value": ba(usable),
            "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)),
            "n": len(usable)}


def paired_test(a: dict[str, float], b: dict[str, float], seed: int, n_boot: int) -> dict:
    """Paired over the papers both systems covered.

    Wilcoxon rather than a paired t-test: these are bounded, skewed per-paper
    rates. The bootstrap CI on the paired difference is reported alongside,
    since the claim rests on the interval excluding zero, not on a p-value.
    """
    from scipy.stats import wilcoxon

    common = sorted(set(a) & set(b))
    diffs = [a[p] - b[p] for p in common
             if a.get(p) is not None and b.get(p) is not None]
    if len(diffs) < 3:
        return {"n_paired": len(diffs), "note": "too few paired papers for a test"}
    out = {"n_paired": len(diffs), "mean_diff": float(np.mean(diffs))}
    ci = ci_of_mean(diffs, n_boot, seed)
    out["diff_ci"] = {"lo": ci["lo"], "hi": ci["hi"]}
    out["ci_excludes_zero"] = bool(ci["lo"] is not None and (ci["lo"] > 0 or ci["hi"] < 0))
    if all(d == 0 for d in diffs):
        out["note"] = "all paired differences are zero"
        return out
    try:
        stat, p = wilcoxon(diffs)
        out["wilcoxon_stat"], out["p_value"] = float(stat), float(p)
    except ValueError as e:
        out["note"] = f"wilcoxon failed: {e}"
    return out


def main() -> int:
    argparse.ArgumentParser().parse_args()
    cfg = load_config()
    n_boot, seed = cfg["stats"]["bootstrap_n"], cfg["data"]["seed"]
    taus = [float(t) for t in cfg["judges"]["tau_values"]]
    rows = load_rows()

    by_system: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_system[r["system_id"]].append(r)

    metric_cols = ["precision", "recall", "f1"]
    for t in taus:
        metric_cols += [f"precision_adj@{t}", f"validity_rate@{t}"]

    report = {"bootstrap_n": n_boot, "seed": seed, "taus": taus, "systems": {}}
    for sid, srows in by_system.items():
        ci = {m: ci_of_mean([r.get(m) for r in srows], n_boot, seed) for m in metric_cols}
        # Metrics 7-8 once per score variant: `direct` (asked outright for 1-10),
        # `meta` (the product's 0-5 rescaled) and `agents` (the four specialists
        # averaged, then rescaled). Never blended into one column.
        for v in SCORE_VARIANTS:
            ci[f"balanced_accuracy::{v}"] = ci_of_balanced_accuracy(srows, n_boot, seed, v)
            ci[f"score_mae::{v}"] = ci_of_mean(
                [r.get(f"abs_score_error::{v}") for r in srows], n_boot, seed)
        report["systems"][sid] = ci

    keyed = {sid: {r["paper_id"]: r.get("f1") for r in srows}
             for sid, srows in by_system.items()}
    if all(s in keyed for s in PAIRED):
        report["paired_f1"] = paired_test(keyed[PAIRED[0]], keyed[PAIRED[1]], seed, n_boot)

    write_json(results_dir("tables") / "stats.json", report)

    order = [("precision", "1 Precision"), ("recall", "2 Recall"), ("f1", "3 F1")]
    order += [(f"precision_adj@{t}", f"4 Precision_adj tau={t:g}") for t in taus]
    order += [(f"validity_rate@{t}", f"5 Validity_rate tau={t:g}") for t in taus]
    for v in SCORE_VARIANTS:
        order += [(f"balanced_accuracy::{v}", f"7 BalAcc [{v}]"),
                  (f"score_mae::{v}", f"8 MAE (LOWER) [{v}]")]

    print(f"\n95% bootstrap CI over papers, {n_boot} resamples\n")
    print(f"{'metric':30s} " + "".join(f"{s:>28s}" for s in report["systems"]))
    print("-" * (30 + 28 * len(report["systems"])))
    for key, label in order:
        cells = []
        for sid in report["systems"]:
            c = report["systems"][sid].get(key, {})
            cells.append(f"{c['value']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]".rjust(28)
                         if c.get("value") is not None else "—".rjust(28))
        print(f"{label:30s} " + "".join(cells))

    if "paired_f1" in report:
        t = report["paired_f1"]
        print(f"\nPaired over papers, metric 3 (F1): {PAIRED[0]} vs {PAIRED[1]}")
        if "mean_diff" in t:
            sep = "SEPARATED" if t["ci_excludes_zero"] else "overlapping"
            pv = f"p={t['p_value']:.4g}" if "p_value" in t else t.get("note", "")
            print(f"  diff={t['mean_diff']:+.3f} "
                  f"[{t['diff_ci']['lo']:+.3f}, {t['diff_ci']['hi']:+.3f}]  {sep}  {pv}")
        else:
            print(f"  {t.get('note')}")

    print(f"\n  wrote {results_dir('tables') / 'stats.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
