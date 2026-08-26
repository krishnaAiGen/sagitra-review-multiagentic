"""Pipeline validation — extractor F1 and matcher F1 against human annotation.

PRD sections 7, 8 and 10.3. This is the hard gate: a weak matcher invalidates
every downstream number regardless of cost, so run it BEFORE generation.
It is also the direct answer to "DeepSeek both writes and grades" — the
instrument is validated against a human, not against itself.

Targets: extraction F1 near Liang's 0.968, matcher F1 near their 0.824.

Two steps, with your annotation in between:

  python -m src.validate_instruments --make        # writes annotation/*.csv
  # ... you fill the `verdict` column ...
  python -m src.validate_instruments --score       # reports precision/recall/F1
"""
from __future__ import annotations

import argparse
import csv
import random
import sys


from .common import JsonlStore, REPO, data_dir, load_config, load_papers, results_dir, write_json

ANNOT = REPO / "annotation"

EXTRACT_CSV = ANNOT / "extraction_annotation.csv"
MATCH_CSV = ANNOT / "matching_annotation.csv"


def make_extraction_sheet(n_reviews: int) -> None:
    """One row per extracted point, grouped by review, for a correctness call.

    Precision comes from marking each point good/bad. Recall needs the missed
    points too, so each review also gets a `MISSED` row where you record how many
    real concerns the extractor failed to pull out.
    """
    papers = {p["paper_id"]: p for p in load_papers()}
    recs = list(JsonlStore(data_dir("points") / "human.jsonl", key="source_id").read())
    if not recs:
        raise SystemExit("No human points yet. Run `python -m src.decompose --human` first.")

    rng = random.Random(load_config()["data"]["seed"])
    sample = rng.sample(recs, min(n_reviews, len(recs)))

    ANNOT.mkdir(exist_ok=True)
    with EXTRACT_CSV.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source_id", "paper_title", "point_id", "summary", "verbatim",
                    "verdict", "notes"])
        for rec in sample:
            title = papers.get(rec["paper_id"], {}).get("title", "")
            for p in rec["points"]:
                w.writerow([rec["source_id"], title, p["point_id"],
                            p["summary"], p["verbatim"], "", ""])
            w.writerow([rec["source_id"], title, "MISSED", "",
                        "How many real reasons-for-rejection did the extractor MISS "
                        "in this review? Put an integer in `verdict`.", "", ""])

    print(f"wrote {EXTRACT_CSV}")
    print(f"  {len(sample)} reviews, "
          f"{sum(len(r['points']) for r in sample)} points to judge")
    print("  verdict column: `y` = a real reason-for-rejection correctly extracted,")
    print("                  `n` = not a real concern / hallucinated / a minor typo issue,")
    print("                  on MISSED rows: an integer count of concerns the extractor missed.")


def make_matching_sheet(n_pairs: int) -> None:
    """A balanced sample of retained and rejected pairs.

    Sampling only retained pairs would measure precision and call it F1 —
    rejected pairs are what expose false negatives, so both are drawn.
    """
    match_dir = data_dir("matches")
    files = sorted(match_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit("No matches yet. Run `python -m src.match` first.")

    threshold = load_config()["evaluation"]["match_threshold"]
    retained, rejected = [], []
    for f in files:
        if f.stem.startswith("SHUFFLE-"):
            continue
        for rec in JsonlStore(f, key="pair_id").read():
            kept = {(m["a"], m["b"]) for m in rec["matches"]}
            for m in rec["matches"]:
                retained.append((rec, m, True))
            for m in rec.get("all_proposed", []):
                if (m["a"], m["b"]) not in kept:
                    rejected.append((rec, m, False))

    rng = random.Random(load_config()["data"]["seed"])
    half = n_pairs // 2
    sample = (rng.sample(retained, min(half, len(retained)))
              + rng.sample(rejected, min(n_pairs - half, len(rejected))))
    rng.shuffle(sample)   # so the annotator cannot infer the label from position

    if not sample:
        raise SystemExit("No pairs to sample.")

    points_cache: dict[str, dict] = {}

    def points_for(name: str) -> dict:
        if name not in points_cache:
            path = data_dir("points") / f"{name}.jsonl"
            points_cache[name] = {r["source_id"]: r for r in
                                  JsonlStore(path, key="source_id").read()} if path.exists() else {}
        return points_cache[name]

    ANNOT.mkdir(exist_ok=True)
    with MATCH_CSV.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "a_index", "b_index", "similarity",
                    "a_point", "b_point", "machine_retained", "rationale",
                    "verdict", "notes"])
        for rec, m, was_kept in sample:
            sid = rec.get("system_id", "")
            a_src = points_for(sid).get(f"{rec['paper_id']}::{sid}")
            b_src = points_for("human").get(
                f"{rec['paper_id']}::{rec.get('human_review_id', rec.get('b_review_id',''))}")

            def text(src, idx):
                if not src or idx > len(src["points"]):
                    return "(point text unavailable)"
                p = src["points"][idx - 1]
                # Full verbatim: the annotator is judging whether two points
                # mean the same thing, and a clipped quote makes that call on
                # partial evidence — which then becomes the instrument's F1.
                return f"{p['summary']} || {p['verbatim']}"

            w.writerow([rec["pair_id"], m["a"], m["b"], m["similarity"],
                        text(a_src, m["a"]), text(b_src, m["b"]),
                        "yes" if was_kept else "no", m.get("rationale", ""), "", ""])

    print(f"wrote {MATCH_CSV}")
    print(f"  {len(sample)} pairs ({sum(1 for s in sample if s[2])} machine-retained "
          f"at threshold {threshold}, {sum(1 for s in sample if not s[2])} rejected)")
    print("  verdict column: `y` = these two points really do raise the same concern,")
    print("                  `n` = they do not.")
    print("  The machine_retained column is shown for context; judge the points, not it.")


def score() -> dict:
    out: dict = {}

    if EXTRACT_CSV.exists():
        rows = list(csv.DictReader(EXTRACT_CSV.open()))
        judged = [r for r in rows if r["point_id"] != "MISSED" and r["verdict"].strip()]
        missed_rows = [r for r in rows if r["point_id"] == "MISSED" and r["verdict"].strip()]
        tp = sum(1 for r in judged if r["verdict"].strip().lower().startswith("y"))
        fp = len(judged) - tp
        fn = 0
        for r in missed_rows:
            try:
                fn += int(float(r["verdict"].strip()))
            except ValueError:
                pass
        if judged:
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            out["extraction"] = {
                "n_points_judged": len(judged), "tp": tp, "fp": fp, "fn": fn,
                "precision": prec, "recall": rec,
                "f1": 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0,
                "liang_reference_f1": 0.968,
            }
        else:
            out["extraction"] = {"note": "no rows annotated yet"}

    if MATCH_CSV.exists():
        rows = [r for r in csv.DictReader(MATCH_CSV.open()) if r["verdict"].strip()]
        if rows:
            tp = fp = fn = tn = 0
            for r in rows:
                machine = r["machine_retained"].strip().lower() == "yes"
                human = r["verdict"].strip().lower().startswith("y")
                if machine and human:
                    tp += 1
                elif machine and not human:
                    fp += 1
                elif not machine and human:
                    fn += 1
                else:
                    tn += 1
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            out["matching"] = {
                "n_pairs_judged": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": prec, "recall": rec,
                "f1": 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0,
                "liang_reference_f1": 0.824,
            }
        else:
            out["matching"] = {"note": "no rows annotated yet"}

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true", help="write annotation sheets")
    ap.add_argument("--score", action="store_true", help="score filled-in sheets")
    ap.add_argument("--n-reviews", type=int, default=60)
    ap.add_argument("--n-pairs", type=int, default=120)
    args = ap.parse_args()

    if args.make:
        make_extraction_sheet(args.n_reviews)
        try:
            make_matching_sheet(args.n_pairs)
        except SystemExit as e:
            print(f"  (matching sheet skipped: {e})")
        return 0

    if args.score:
        res = score()
        if not res:
            print("No annotation sheets found. Run --make first.")
            return 1
        write_json(results_dir("tables") / "instrument_validation.json", res)
        for name, r in res.items():
            if "f1" not in r:
                print(f"{name}: {r.get('note')}")
                continue
            print(f"\n{name}:")
            print(f"  precision {r['precision']:.3f}  recall {r['recall']:.3f}  "
                  f"F1 {r['f1']:.3f}   (Liang reference: {r['liang_reference_f1']})")
            if r["f1"] < r["liang_reference_f1"] - 0.12:
                print(f"  ! F1 is well below the reference. A weak instrument "
                      f"invalidates every downstream number regardless of cost — "
                      f"switch to a stronger frozen {name} model before generating "
                      f"(PRD 7, 8, 15).")
        print(f"\n  wrote {results_dir('tables') / 'instrument_validation.json'}")
        return 0

    ap.error("pick --make or --score")


if __name__ == "__main__":
    sys.exit(main())
