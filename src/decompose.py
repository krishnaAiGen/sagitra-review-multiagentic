"""Stage 3 — decompose every review into atomic weakness points. PRD section 7.

One frozen extractor (config evaluation.extractor_model, temperature 0) runs the
verbatim Liang prompt (prompts/extract.txt) over EVERY review — human and
generated, no exception. Using a different instrument per system, or letting a
system's own generator grade it, would invalidate the comparison.

Weaknesses are the primary unit. The Liang prompt targets "potential reasons for
rejection" exactly, so every extracted point carries polarity="weakness".

    python -m src.decompose --human
    python -m src.decompose --system S-SA-Liang-DS
    python -m src.decompose --all
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from .common import (
    Usage,
    JsonlStore, LLM, data_dir, load_config, load_papers, load_prompt, prompt_hash,
    write_transcript,
)
from .generate import SYSTEMS


def points_store(name: str) -> JsonlStore:
    return JsonlStore(data_dir("points") / f"{name}.jsonl", key="source_id")


def make_extractor() -> LLM:
    """The frozen extractor.

    reasoning=False and a high cap are BOTH about the instrument, not quality:
    a reasoning model is not deterministic at temperature 0 (measured: the same
    review text yields 7-14 points across runs), and reasoning is 2-3x slower
    for no measured gain in stability. The cap is generous so a long concern
    list is never truncated mid-JSON.
    """
    ev = load_config()["evaluation"]
    return LLM(model=ev["extractor_model"], temperature=ev["temperature"],
               max_tokens=ev.get("max_tokens", 24000), reasoning=False)


def extract_points(llm: LLM, title: str, review_text: str,
                   log_name: str | None = None) -> tuple[list[dict], dict]:
    """Run the frozen extraction prompt. Returns (points, usage).

    With log_name, the full prompt, the raw model response and the parsed points
    are written to a transcript — decomposition decides the hit-rate denominator,
    so it needs to be as auditable as the review generation it measures.
    """
    template = load_prompt("extract.txt")
    prompt = template.replace("<Title>", title).replace("<Review_Text>", review_text)
    raw, usage, raw_text = llm.complete_json(prompt, source="extract")

    points: list[dict] = []
    if isinstance(raw, dict):
        for key, val in raw.items():
            if not isinstance(val, dict):
                continue
            summary = (val.get("summary") or "").strip()
            verbatim = (val.get("verbatim") or "").strip()
            if not (summary or verbatim):
                continue
            points.append({
                "point_id": str(key),
                "summary": summary,
                "verbatim": verbatim,
                "polarity": "weakness",
            })

    if log_name:
        write_transcript("decompose", log_name, [
            (f"DECOMPOSE — {log_name}",
             f"title       : {title}\n"
             f"model       : {llm.model}  (temperature={llm.temperature}, "
             f"reasoning={llm.reasoning}, max_tokens={llm.max_tokens})\n"
             f"prompt sha  : {prompt_hash(template)}\n"
             f"input chars : {len(review_text):,}\n"
             f"tokens      : in={usage.input_tokens:,} out={usage.output_tokens:,}\n"
             f"points out  : {len(points)}"),
            ("REVIEW TEXT GIVEN TO THE EXTRACTOR", review_text),
            ("FULL PROMPT SENT", prompt),
            ("RAW MODEL RESPONSE", raw_text),
            ("PARSED POINTS", "\n\n".join(
                f"[{p['point_id']}] {p['summary']}\n    verbatim: {p['verbatim']}"
                for p in points) or "(none)"),
        ])
    return points, usage.to_dict()


def _record(source_id: str, paper_id: str, role: str, title: str,
            review_text: str, llm: LLM, extra: dict | None = None) -> dict:
    # `llm` is kept in the signature for its .model name; the extraction itself
    # goes through extract_consensus, which builds its own clients so the k runs
    # do not serialise on one connection.
    points, usage, report = extract_consensus(
        make_extractor, title, review_text, log_name=source_id)
    rec = {
        "source_id": source_id,
        "paper_id": paper_id,
        "role": role,
        "points": points,
        "n_points": len(points),
        "usage": [usage.to_dict() if hasattr(usage, "to_dict") else usage],
        # How stable the extraction was for THIS review. `counts_per_run` makes
        # instrument noise visible per record instead of only in aggregate.
        "extraction": report,
        "prompt_sha": prompt_hash(load_prompt("extract.txt")),
        "extractor_model": llm.model,
    }
    rec.update(extra or {})
    return rec


# ─── Consensus extraction ────────────────────────────────────────────────────
#
# Temperature 0 does not make this model deterministic. Measured on one stored
# review, 8 extractions of IDENTICAL text: counts [9,9,13,9,9,9,9,9], and ZERO
# points were byte-identical across all 8 — the wording of every summary shifts
# run to run. Precision is TP/|A|, so a 9-vs-13 swing moves it by ~30% on a
# paper where nothing changed.
#
# So each review is extracted k times and only points supported by at least
# `min_support` DISTINCT runs are kept. Points are aligned across runs by fuzzy
# similarity, because exact matching finds almost nothing.
#
# The threshold is set from measured separation, not guessed:
#   same concern across runs : median 84, 10th percentile 58
#   different concerns within one run : median 40, MAXIMUM 54
# 65 sits above every observed within-run pair, so distinct concerns are never
# merged; the cost is that a genuine repeat phrased very differently fails to
# find support and is dropped. That direction is deliberate — inventing a merge
# corrupts a point, whereas dropping one only makes the instrument stricter.
_MERGE_KEY = "{summary} {verbatim}"


def _sim(a: dict, b: dict) -> float:
    from rapidfuzz import fuzz
    return fuzz.token_set_ratio(_MERGE_KEY.format(**a), _MERGE_KEY.format(**b))


def consensus_points(runs: list[list[dict]], min_support: int,
                     threshold: float) -> tuple[list[dict], dict]:
    """Keep points supported by >= min_support of the runs.

    Returns (points, report). Each surviving point is the MEDOID of its cluster
    — the member with the highest total similarity to the others — so the text
    kept is the most representative phrasing rather than whichever run happened
    to come first. Ties break on (run index, position), so the result is
    reproducible given the same inputs.
    """
    clusters: list[list[tuple[int, int, dict]]] = []
    for ri, run in enumerate(runs):
        for pi, pt in enumerate(run):
            for cl in clusters:
                # Compare against the cluster's first member only: clusters are
                # tight by construction, and all-pairs would let a chain of
                # near-misses drift a cluster onto a different concern.
                if _sim(pt, cl[0][2]) >= threshold and all(r != ri for r, _, _ in cl):
                    cl.append((ri, pi, pt))
                    break
            else:
                clusters.append([(ri, pi, pt)])

    kept: list[dict] = []
    dropped: list[dict] = []
    for cl in clusters:
        support = len({r for r, _, _ in cl})
        members = [m[2] for m in cl]
        if support >= min_support:
            # medoid: highest total similarity to the rest of the cluster
            best = max(range(len(cl)),
                       key=lambda i: (sum(_sim(members[i], m) for m in members),
                                      -cl[i][0], -cl[i][1]))
            pt = dict(members[best])
            pt["support"] = support
            pt["n_runs"] = len(runs)
            kept.append(pt)
        else:
            dropped.append({"summary": members[0]["summary"], "support": support})

    # Renumber so downstream indices are contiguous and 1-based, as the matcher
    # and the metrics both assume.
    for i, pt in enumerate(kept, 1):
        pt["point_id"] = str(i)
    report = {
        "n_runs": len(runs),
        "counts_per_run": [len(r) for r in runs],
        "min_support": min_support,
        "threshold": threshold,
        "n_clusters": len(clusters),
        "n_kept": len(kept),
        "n_dropped": len(dropped),
        "dropped": dropped,
    }
    return kept, report


def extract_consensus(llm_factory, title: str, review_text: str,
                      log_name: str | None = None) -> tuple[list[dict], dict, dict]:
    """Extract k times and keep what most runs agree on. Returns (points, usage, report).

    Falls back to a single pass when k == 1, so the old behaviour is one config
    line away and nothing silently changes shape.
    """
    ev = load_config()["evaluation"]
    k = int(ev.get("extraction_runs", 1))
    if k <= 1:
        pts, usage = extract_points(llm_factory(), title, review_text, log_name)
        return pts, Usage(**{k2: v for k2, v in usage.items()
                             if k2 in Usage.__dataclass_fields__}), \
            {"n_runs": 1, "counts_per_run": [len(pts)], "n_kept": len(pts),
             "n_dropped": 0, "dropped": []}

    support = int(ev.get("extraction_min_support", 2))
    thr = float(ev.get("extraction_merge_similarity", 65))
    runs, usages = [], []
    with ThreadPoolExecutor(max_workers=k) as pool:
        futs = [pool.submit(extract_points, llm_factory(), title, review_text,
                            f"{log_name}.run{i+1}" if log_name else None)
                for i in range(k)]
        for f in futs:
            pts, u = f.result()
            runs.append(pts)
            usages.append(u)

    kept, report = consensus_points(runs, support, thr)
    # extract_points returns usage as a dict, not a Usage.
    merged = Usage(model=usages[0].get("model", ""),
                   input_tokens=sum(u.get("input_tokens", 0) for u in usages),
                   output_tokens=sum(u.get("output_tokens", 0) for u in usages),
                   cached_tokens=sum(u.get("cached_tokens", 0) for u in usages),
                   source="extract_consensus")
    if log_name:
        write_transcript("decompose", f"{log_name}.consensus", [
            (f"CONSENSUS EXTRACTION — {log_name}",
             f"runs        : {report['n_runs']}\n"
             f"counts/run  : {report['counts_per_run']}\n"
             f"min support : {report['min_support']} of {report['n_runs']}\n"
             f"merge sim   : {report['threshold']}\n"
             f"clusters    : {report['n_clusters']}  kept {report['n_kept']}  "
             f"dropped {report['n_dropped']}"),
            ("KEPT", "\n".join(f"[{p['support']}/{report['n_runs']}] {p['summary']}"
                                for p in kept) or "(none)"),
            ("DROPPED — below the support threshold",
             "\n".join(f"[{d['support']}/{report['n_runs']}] {d['summary']}"
                        for d in report["dropped"]) or "(none)"),
        ])
    return kept, merged, report


def run_human(limit: int | None = None) -> None:
    papers = load_papers()
    store = points_store("human")
    llm = make_extractor()
    cfg = load_config()

    todo = []
    for p in papers:
        for r in p["human_reviews"]:
            sid = f"{p['paper_id']}::{r['review_id']}"
            if not store.has(sid):
                todo.append((p, r, sid))
    if limit:
        todo = todo[:limit]

    print(f"\n=== human reviews === {len(store)} done, {len(todo)} to extract")
    _parallel(todo, store, llm, cfg, role="human")


def run_system(system_id: str, limit: int | None = None) -> None:
    path = data_dir("reviews_generated") / f"{system_id}.jsonl"
    if not path.exists():
        print(f"  no reviews for {system_id}; skipping")
        return
    papers = {p["paper_id"]: p for p in load_papers()}
    store = points_store(system_id)
    llm = make_extractor()
    cfg = load_config()

    todo = []
    for rec in JsonlStore(path, key="paper_id").read():
        sid = f"{rec['paper_id']}::{system_id}"
        if not store.has(sid):
            todo.append((papers[rec["paper_id"]], rec, sid))
    if limit:
        todo = todo[:limit]

    print(f"\n=== {system_id} === {len(store)} done, {len(todo)} to extract")
    _parallel(todo, store, llm, cfg, role="system", system_id=system_id)


def _parallel(todo, store, llm, cfg, role: str, system_id: str | None = None) -> None:
    if not todo:
        return
    failures = []
    with ThreadPoolExecutor(max_workers=cfg["run"]["concurrency"]) as pool:
        futs = {}
        for paper, src, sid in todo:
            extra = {"system_id": system_id} if system_id else {
                "review_id": src["review_id"],
                "reviewer_index": src["reviewer_index"],
                "numeric_rating": src["numeric_rating"],
            }
            futs[pool.submit(
                _record, sid, paper["paper_id"], role, paper["title"],
                src["review_text"], llm, extra,
            )] = sid
        for i, fut in enumerate(as_completed(futs), 1):
            sid = futs[fut]
            try:
                rec = fut.result()
                store.append(rec)
                print(f"  [{i}/{len(futs)}] {rec['source_id'][:46]:48s} "
                      f"{rec['n_points']:>3} points", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  ! {sid}: {e}")
                failures.append(sid)
    if failures:
        # An unextracted review silently shrinks a paper's human point set,
        # which inflates every system's precision against it.
        print(f"  ! {len(failures)} extractions FAILED: {failures[:5]}")
        print("  Re-run to retry only the failures.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", action="store_true")
    ap.add_argument("--system", action="append")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    if args.human or args.all:
        run_human(args.limit)
    systems = list(args.system or [])
    if args.all:
        systems += [s for s in SYSTEMS
                    if (data_dir("reviews_generated") / f"{s}.jsonl").exists()]
    for s in dict.fromkeys(systems):
        run_system(s, args.limit)

    if not (args.human or args.all or systems):
        ap.error("pick --human / --system / --all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
