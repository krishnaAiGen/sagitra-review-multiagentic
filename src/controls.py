"""Stage 6 — experimental controls. PRD section 10. All three are required.

10.1 Shuffle control — re-match each system's review against the WRONG paper's
     human reviews (a different paper, same year and stratum). Overlap must
     collapse (Liang's fell from 39% to under 4%). A system whose overlap does
     not collapse is producing generic boilerplate and its real number means
     nothing.

10.2 Contamination — the shuffle collapse IS the leakage test. Plus a retrieval
     self-hit audit: Sagitra searches the live literature, so we measure how
     often it surfaces the paper under review, its OpenReview page, or another
     paper in the frozen set. We report the rate and exclude nothing.

10.3 Pipeline validation — extractor/matcher F1 vs human annotation, which lives
     in validate_instruments.py (it needs your annotation pass).

    python -m src.controls --shuffle --system S-SA-Liang-DS
    python -m src.controls --self-hit
    python -m src.controls --variance
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
from collections import defaultdict

from .common import (
    JsonlStore, data_dir, load_config, load_papers, norm_title, results_dir, write_json,
)
from .generate import SYSTEMS
from .match import _run_pairs, load_points, make_matcher, matches_store


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


# ── 10.1 shuffle control ────────────────────────────────────────────────────

def shuffle_pairing(papers: list[dict], seed: int) -> dict[str, str]:
    """paper_id -> a DIFFERENT paper_id from the same stratum.

    Same stratum, not just any paper: pairing an oral with a reject would make
    the overlap collapse for the wrong reason (different quality of critique),
    and the control is supposed to test paper-specificity alone.
    """
    rng = random.Random(seed)
    mapping: dict[str, str] = {}
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for p in papers:
        by_stratum[p["outcome"]].append(p["paper_id"])

    for tier, members in by_stratum.items():
        if len(members) < 2:
            print(f"  ! stratum {tier!r} has {len(members)} paper(s) — cannot shuffle within it")
            continue
        ids = sorted(members)      # deterministic starting order
        rng.shuffle(ids)           # seeded, so the pairing is reproducible
        # Rotate by one: a derangement, so no paper can be paired with itself
        # (a plain shuffle leaves fixed points, which would leak real overlap
        # into the control and understate the collapse).
        mapping.update(dict(zip(ids, ids[1:] + ids[:1])))

    self_paired = [k for k, v in mapping.items() if k == v]
    if self_paired:
        raise RuntimeError(f"shuffle mapped papers to themselves: {self_paired[:5]}")
    return mapping


def run_shuffle(system_id: str) -> None:
    cfg = load_config()
    threshold = cfg["evaluation"]["match_threshold"]
    papers = load_papers()
    mapping = shuffle_pairing(papers, cfg["data"]["seed"])

    sys_points = load_points(system_id)
    if not sys_points:
        print(f"  no points for {system_id}; run decompose first")
        return

    human_by_paper: dict[str, list[dict]] = defaultdict(list)
    for rec in load_points("human").values():
        human_by_paper[rec["paper_id"]].append(rec)

    jobs = []
    for rec in sys_points.values():
        pid = rec["paper_id"]
        wrong = mapping.get(pid)
        if not wrong:
            continue
        for h in human_by_paper.get(wrong, []):
            jobs.append((
                f"SHUF::{system_id}::{pid}::{h['review_id']}",
                {"paper_id": pid, "wrong_paper_id": wrong, "system_id": system_id,
                 "kind": "shuffled", "human_review_id": h["review_id"]},
                rec["points"], h["points"],
            ))
    _run_pairs(jobs, matches_store(f"SHUFFLE-{system_id}"), make_matcher(),
               threshold, cfg, f"shuffle control — {system_id}")


def shuffle_report() -> dict:
    """Real vs shuffled precision (metric 1) per system.

    Not a ninth metric — a sanity check on the matcher. If a review matches the
    WRONG paper's reviewers nearly as often as the right one's, the overlap is
    boilerplate and metrics 1-5 mean nothing.
    """
    out = {}
    for sid in SYSTEMS:
        real_p = data_dir("matches") / f"{sid}.jsonl"
        shuf_p = data_dir("matches") / f"SHUFFLE-{sid}.jsonl"
        if not (real_p.exists() and shuf_p.exists()):
            continue

        def rates(path):
            by_paper = defaultdict(list)
            for r in JsonlStore(path, key="pair_id").read():
                if r["n_a"]:
                    by_paper[r["paper_id"]].append(r["n_matched"] / r["n_a"])
            return [_mean(v) for v in by_paper.values()]

        real, shuf = rates(real_p), rates(shuf_p)
        r_m, s_m = _mean(real), _mean(shuf)
        # Liang's real:shuffled ratio was ~10x (39% -> under 4%). We require a
        # 3x drop AND a shuffled rate under 10% before calling it confirmed;
        # anything weaker means the review is not paper-specific.
        collapsed = bool(r_m and s_m is not None and s_m < 0.10 and r_m > 3 * s_m)
        out[sid] = {
            "real_precision": r_m,
            "shuffled_precision": s_m,
            "ratio": (r_m / s_m) if (r_m and s_m) else None,
            "n_papers_real": len(real),
            "n_papers_shuffled": len(shuf),
            "collapse_confirmed": collapsed,
        }
    return out


# ── 10.2 retrieval self-hit audit ───────────────────────────────────────────

def self_hit_audit() -> dict:
    """How often retrieval surfaced the paper under review — post-hoc, and by a
    DIFFERENT signal from the one that blocks it.

    `benchmark_fetch.drop_self_retrievals` removes the paper under review before
    the LLM filter ever sees it. This audit exists to catch what that missed, so
    it must not just re-run the same predicate — a check that agrees with the
    blocker by construction reports zero whether or not the blocker works.

    So the primary signal here is the **OpenReview forum id in the link**. Our
    `paper_id` IS that id, so a benchmark linking to `...id=<paper_id>` is the
    submission no matter how its title was mangled or renamed — entirely
    independent of the title matching the blocker relies on. Title equality is
    kept as a secondary signal.
    """
    papers = load_papers()
    titles = {p["paper_id"]: norm_title(p["title"]) for p in papers}
    all_titles = {norm_title(p["title"]): p["paper_id"] for p in papers}

    out = {}
    for sid in SYSTEMS:
        path = data_dir("reviews_generated") / f"{sid}.jsonl"
        if not path.exists():
            continue
        rows = [r for r in JsonlStore(path, key="paper_id").read() if r.get("benchmarks")]
        if not rows:
            continue

        self_hits, or_links, other_hits, n_bench = [], [], [], []
        leaks: list[dict] = []
        for rec in rows:
            pid = rec["paper_id"]
            own = titles.get(pid, "")
            bench = rec["benchmarks"]
            n_bench.append(len(bench))
            self_n = or_n = other_n = 0
            for b in bench:
                bt = norm_title(b.get("title", ""))
                link = (b.get("link") or "").lower()
                # Primary, title-independent: the paper's own OpenReview id.
                by_id = f"id={pid.lower()}" in link
                by_title = bool(own) and bt == own
                if by_id or by_title:
                    self_n += 1
                    leaks.append({
                        "paper_id": pid, "title": b.get("title", ""),
                        "link": b.get("link", ""),
                        "caught_by": "openreview_id" if by_id else "title",
                    })
                if "openreview.net" in link:
                    or_n += 1
                hit = all_titles.get(bt)
                if hit and hit != pid:
                    other_n += 1
            self_hits.append(self_n)
            or_links.append(or_n)
            other_hits.append(other_n)

        out[sid] = {
            "n_reviews": len(rows),
            "mean_benchmarks_per_review": round(_mean(n_bench) or 0, 2),
            "reviews_retrieving_own_paper": sum(1 for n in self_hits if n),
            "reviews_with_openreview_link": sum(1 for n in or_links if n),
            "reviews_retrieving_another_study_paper": sum(1 for n in other_hits if n),
            "self_hit_rate": (sum(1 for n in self_hits if n) / len(rows)) if rows else 0.0,
            # Non-empty means the blocker in benchmark_fetch let one through.
            # Every metric from such a review is suspect: the novelty agent was
            # holding a copy of the paper it was asked to judge for novelty.
            "leaks": leaks,
            "clean": not leaks,
        }
    return out


# ── variance probe ──────────────────────────────────────────────────────────

def variance_report() -> dict:
    """Run-to-run spread for the repeated system, from repeats/*.jsonl.

    Sagitra's review path sets no temperature (LangChain's 0.7 default applies),
    and pinning it would be benchmark-tuning. So we quantify the noise floor
    instead and report it beside the between-system gap.
    """
    cfg = load_config()["run"]["variance_probe"]
    sid = cfg["system"]
    per_paper: dict[str, list[float]] = defaultdict(list)
    for rep in range(cfg["repeats"]):
        path = data_dir("matches") / f"REPEAT{rep}-{sid}.jsonl"
        if not path.exists():
            continue
        by_paper = defaultdict(list)
        for r in JsonlStore(path, key="pair_id").read():
            if r["n_a"]:
                by_paper[r["paper_id"]].append(r["n_matched"] / r["n_a"])
        for pid, vals in by_paper.items():
            per_paper[pid].append(_mean(vals))

    if not per_paper:
        return {"system": sid, "note": "no repeat runs found; see README for --repeat"}
    spreads = [max(v) - min(v) for v in per_paper.values() if len(v) > 1]
    sds = [statistics.stdev(v) for v in per_paper.values() if len(v) > 1]
    return {
        "system": sid,
        "n_papers": len(per_paper),
        "repeats": max(len(v) for v in per_paper.values()),
        "mean_within_paper_range": _mean(spreads),
        "mean_within_paper_sd": _mean(sds),
        "per_paper": {k: v for k, v in per_paper.items()},
    }


def instrument_variance(repeats: int = 4, n_reviews: int = 3) -> dict:
    """Re-extract the SAME stored review several times and report the spread.

    PRD section 10.3 asks whether the measuring instrument is reliable. The
    human-annotation F1 answers "is it right"; this answers the prior question,
    "is it stable" — and the answer here is no. The extractor is an LLM, and
    temperature 0 does not make a reasoning model deterministic. Measured on one
    multi-agent review, identical text: 7, 9, 14, 14 points across runs.

    That matters because precision is `TP / |A|` and recall is `TP / |B|`: if
    |A| swings 7-14, metrics 1-3 swing by a factor of two on a paper where
    nothing changed. It is the reason a single-paper result carries no
    information, and the reason this number belongs beside every headline
    figure.
    """
    from .decompose import extract_points, make_extractor

    papers = {p["paper_id"]: p for p in load_papers()}
    llm = make_extractor()
    out: dict = {"repeats": repeats, "extractor_model": llm.model, "per_review": []}

    targets: list[tuple[str, str, str]] = []
    for sid in SYSTEMS:
        path = data_dir("reviews_generated") / f"{sid}.jsonl"
        if not path.exists():
            continue
        for rec in list(JsonlStore(path, key="paper_id").read())[:n_reviews]:
            targets.append((sid, rec["paper_id"], rec["review_text"]))
        if len(targets) >= n_reviews:
            break
    if not targets:
        return {"note": "no generated reviews to test"}

    for sid, pid, text in targets[:n_reviews]:
        counts = []
        for _ in range(repeats):
            try:
                pts, _ = extract_points(llm, papers[pid]["title"], text)
                counts.append(len(pts))
            except Exception as e:  # noqa: BLE001
                print(f"    ! extraction failed: {e}")
        if not counts:
            continue
        spread = max(counts) - min(counts)
        out["per_review"].append({
            "system_id": sid, "paper_id": pid, "counts": counts,
            "min": min(counts), "max": max(counts), "spread": spread,
            "relative_spread": spread / max(1, statistics.mean(counts)),
        })
        print(f"  {sid:14s} {pid}  counts={counts}  spread={spread} "
              f"({spread / max(1, statistics.mean(counts)):.0%} of mean)")

    if out["per_review"]:
        out["mean_relative_spread"] = _mean([r["relative_spread"] for r in out["per_review"]])
        print(f"\n  mean relative spread: {out['mean_relative_spread']:.0%} of the point count")
        print("  Metrics 1-3 all divide by these counts, so this is the noise floor")
        print("  any between-system gap must clear. At n=1 paper it dominates entirely.")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--system", action="append")
    ap.add_argument("--self-hit", action="store_true")
    ap.add_argument("--variance", action="store_true")
    ap.add_argument("--instrument-variance", action="store_true",
                    help="re-extract the same stored reviews k times and report the "
                         "spread — the measuring instrument's own noise floor")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    report = {}
    if args.shuffle or args.all:
        systems = args.system or [s for s in SYSTEMS
                                  if (data_dir("points") / f"{s}.jsonl").exists()]
        for s in systems:
            run_shuffle(s)
        report["shuffle"] = shuffle_report()
        print(f"\n{'system':22s} {'real':>8s} {'shuffled':>9s} {'ratio':>7s}  collapse")
        print("-" * 60)
        for sid, r in report["shuffle"].items():
            def f(v, w=8):
                return f"{v:>{w}.3f}" if isinstance(v, (int, float)) else f"{'-':>{w}}"
            mark = "CONFIRMED" if r["collapse_confirmed"] else "*** NOT CONFIRMED ***"
            print(f"{sid:22s} {f(r['real_precision'])} {f(r['shuffled_precision'], 9)} "
                  f"{f(r['ratio'], 7)}  {mark}")
        if any(not r["collapse_confirmed"] for r in report["shuffle"].values()):
            print("\n  ! Overlap did not collapse for at least one system. Treat as "
                  "suspected leakage or boilerplate — its real number is not "
                  "interpretable until this is resolved (PRD 10.1/10.2).")

    if args.self_hit or args.all:
        report["self_hit"] = self_hit_audit()
        if report["self_hit"]:
            print(f"\n{'system':22s} {'reviews':>8s} {'bench/rev':>10s} {'own paper':>10s} "
                  f"{'openreview':>11s} {'other study':>12s}")
            print("-" * 78)
            for sid, r in report["self_hit"].items():
                print(f"{sid:22s} {r['n_reviews']:>8d} {r['mean_benchmarks_per_review']:>10.1f} "
                      f"{r['reviews_retrieving_own_paper']:>10d} "
                      f"{r['reviews_with_openreview_link']:>11d} "
                      f"{r['reviews_retrieving_another_study_paper']:>12d}")
            dirty = {sid: r["leaks"] for sid, r in report["self_hit"].items()
                     if not r["clean"]}
            if dirty:
                print("\n  *** CONTAMINATION: the paper under review reached its own "
                      "benchmark set ***")
                for sid, leaks in dirty.items():
                    for lk in leaks:
                        print(f"    {sid} {lk['paper_id']}  [{lk['caught_by']}]  "
                              f"{lk['title']!r}  {lk['link']}")
                print("  The novelty agent judged these papers while holding a copy of "
                      "them. Every metric for the affected reviews is suspect.")
            else:
                print("\n  self-hit audit: CLEAN — no review retrieved its own paper")

    if args.instrument_variance or args.all:
        print("\n=== instrument variance: same review, repeated extractions ===")
        report["instrument_variance"] = instrument_variance()

    if args.variance or args.all:
        report["variance"] = variance_report()
        v = report["variance"]
        if v.get("mean_within_paper_range") is not None:
            print(f"\n  variance probe ({v['system']}, {v['repeats']} repeats, "
                  f"{v['n_papers']} papers): mean within-paper hit-rate range "
                  f"{v['mean_within_paper_range']:.3f}, sd {v['mean_within_paper_sd']:.3f}")
        else:
            print(f"\n  variance probe: {v.get('note')}")

    if not report:
        ap.error("pick --shuffle / --self-hit / --variance / --instrument-variance / --all")

    write_json(results_dir("tables") / "controls.json", report)
    print(f"\n  wrote {results_dir('tables') / 'controls.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
