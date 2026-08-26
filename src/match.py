"""Stage 4 — match point sets pairwise. PRD section 8.

One frozen matcher (config evaluation.matcher_model, temperature 0) runs the
verbatim Liang prompt (prompts/match.txt) over every pair, with:

  * threshold 7 — retain a match only at similarity >= 7 (Liang's threshold);
  * one-to-one — each point on either side participates in at most one retained
    match, resolved greedily by highest similarity, so one vague point cannot
    absorb several opposing points and inflate the score.

The same matcher and threshold score every system, human-vs-human ceiling pairs,
and shuffle-control pairs. That is the fairness rule, stated once in the paper.

    python -m src.match --system S-SA-Liang-DS
    python -m src.match --human-ceiling
    python -m src.match --all
"""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations

from .common import (
    JsonlStore, LLM, data_dir, load_config, load_prompt, prompt_hash,
    write_transcript,
)
from .generate import SYSTEMS

_PAIR_RE = re.compile(r"^A(\d+)\s*-\s*B(\d+)$", re.IGNORECASE)


def matches_store(name: str) -> JsonlStore:
    return JsonlStore(data_dir("matches") / f"{name}.jsonl", key="pair_id")


def make_matcher() -> LLM:
    """The frozen matcher. See make_extractor for why reasoning is off."""
    ev = load_config()["evaluation"]
    return LLM(model=ev["matcher_model"], temperature=ev["temperature"],
               max_tokens=ev.get("max_tokens", 24000), reasoning=False)


def points_to_json_block(points: list[dict]) -> str:
    """Render a point list the way the Liang matching prompt expects."""
    import json
    return json.dumps(
        {str(i): {"summary": p["summary"], "verbatim": p["verbatim"]}
         for i, p in enumerate(points, 1)},
        ensure_ascii=False, indent=1,
    )


def greedy_one_to_one(pairs: list[dict], threshold: int) -> list[dict]:
    """Keep the highest-similarity match for each point, at most one per side.

    Ties broken by (a_index, b_index) so the result is deterministic — a random
    tiebreak would make the metric non-reproducible across runs.
    """
    eligible = [p for p in pairs if p["similarity"] >= threshold]
    eligible.sort(key=lambda p: (-p["similarity"], p["a"], p["b"]))
    used_a: set[int] = set()
    used_b: set[int] = set()
    kept = []
    for p in eligible:
        if p["a"] in used_a or p["b"] in used_b:
            continue
        used_a.add(p["a"])
        used_b.add(p["b"])
        kept.append(p)
    return kept


def match_point_sets(llm: LLM, points_a: list[dict], points_b: list[dict],
                     threshold: int, log_name: str | None = None
                     ) -> tuple[list[dict], list[dict], dict | None]:
    """Returns (retained, all_proposed, usage). Empty sides skip the LLM call.

    With log_name, writes the full prompt, the raw response, every proposed pair
    and the threshold/one-to-one decisions — so a disputed precision or recall
    can be traced to the exact pair that was kept or dropped.
    """
    if not points_a or not points_b:
        return [], [], None

    template = load_prompt("match.txt")
    prompt = (template
              .replace("<JSON points for Review A>", points_to_json_block(points_a))
              .replace("<JSON points for Review B>", points_to_json_block(points_b)))
    raw, usage, raw_text = llm.complete_json(prompt, source="match")

    proposed: list[dict] = []
    if isinstance(raw, dict):
        for key, val in raw.items():
            m = _PAIR_RE.match(str(key).strip())
            if not m or not isinstance(val, dict):
                continue
            a_i, b_i = int(m.group(1)), int(m.group(2))
            # Guard against hallucinated indices: a match to a point that does
            # not exist would otherwise count as a real hit.
            if not (1 <= a_i <= len(points_a) and 1 <= b_i <= len(points_b)):
                continue
            try:
                sim = int(float(str(val.get("similarity", 0)).strip()))
            except (TypeError, ValueError):
                continue
            proposed.append({
                "a": a_i, "b": b_i, "similarity": sim,
                "rationale": (val.get("rationale") or ""),
            })

    kept = greedy_one_to_one(proposed, threshold)
    if log_name:
        kept_keys = {(m["a"], m["b"]) for m in kept}
        decisions = "\n".join(
            f"  A{m['a']}-B{m['b']}  sim={m['similarity']}  "
            f"{'KEPT' if (m['a'], m['b']) in kept_keys else ('dropped: below threshold' if m['similarity'] < threshold else 'dropped: point already matched (one-to-one)')}"
            f"\n      {m.get('rationale', '')}"
            for m in sorted(proposed, key=lambda x: -x["similarity"])) or "  (no pairs proposed)"
        write_transcript("match", log_name, [
            (f"MATCH — {log_name}",
             f"model      : {llm.model}  (temperature={llm.temperature}, "
             f"reasoning={llm.reasoning}, max_tokens={llm.max_tokens})\n"
             f"prompt sha : {prompt_hash(template)}\n"
             f"threshold  : {threshold} (retain at similarity >= this)\n"
             f"|A| points : {len(points_a)}   |B| points : {len(points_b)}\n"
             f"proposed   : {len(proposed)}   retained : {len(kept)}\n"
             f"precision  : TP/|A| = {len(kept)}/{len(points_a)} = "
             f"{len(kept)/len(points_a):.3f}\n"
             f"tokens     : in={usage.input_tokens:,} out={usage.output_tokens:,}"),
            ("SIDE A — the system's points", "\n\n".join(
                f"A{i}: {p['summary']}\n    {p['verbatim']}"
                for i, p in enumerate(points_a, 1))),
            ("SIDE B — the human reviewer's points", "\n\n".join(
                f"B{i}: {p['summary']}\n    {p['verbatim']}"
                for i, p in enumerate(points_b, 1))),
            ("FULL PROMPT SENT", prompt),
            ("RAW MODEL RESPONSE", raw_text),
            ("DECISIONS (threshold + greedy one-to-one)", decisions),
        ])
    return kept, proposed, usage.to_dict()


# ── drivers ─────────────────────────────────────────────────────────────────

def load_points(name: str) -> dict[str, list[dict]]:
    """source_id -> points, for one side (a system, or 'human')."""
    path = data_dir("points") / f"{name}.jsonl"
    if not path.exists():
        return {}
    return {r["source_id"]: r for r in JsonlStore(path, key="source_id").read()}


def human_by_paper() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for rec in load_points("human").values():
        out.setdefault(rec["paper_id"], []).append(rec)
    for recs in out.values():
        recs.sort(key=lambda r: r.get("reviewer_index", 0))
    return out


def _run_pairs(jobs: list[tuple], store: JsonlStore, llm: LLM, threshold: int,
               cfg: dict, label: str) -> None:
    """jobs: (pair_id, meta_dict, points_a, points_b)"""
    todo = [j for j in jobs if not store.has(j[0])]
    print(f"\n=== {label} === {len(store)} done, {len(todo)} to match")
    if not todo:
        return

    def work(job):
        pair_id, meta, pa, pb = job
        kept, proposed, usage = match_point_sets(llm, pa, pb, threshold,
                                                 log_name=pair_id)
        return {
            "pair_id": pair_id,
            **meta,
            "n_a": len(pa), "n_b": len(pb),
            "n_matched": len(kept),
            "matches": kept,
            "n_proposed": len(proposed),
            # Kept so validate_instruments.py can sample REJECTED pairs too.
            # Scoring only retained pairs would measure precision and call it F1.
            "all_proposed": proposed,
            "usage": [usage] if usage else [],
            "threshold": threshold,
            "matcher_model": llm.model,
            "prompt_sha": prompt_hash(load_prompt("match.txt")),
        }

    failures = []
    with ThreadPoolExecutor(max_workers=cfg["run"]["concurrency"]) as pool:
        futs = {pool.submit(work, j): j[0] for j in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
                store.append(rec)
                hr = (rec["n_matched"] / rec["n_a"]) if rec["n_a"] else 0.0
                print(f"  [{i}/{len(futs)}] {rec['pair_id'][:44]:46s} "
                      f"|A|={rec['n_a']:>2} |B|={rec['n_b']:>2} "
                      f"matched={rec['n_matched']:>2}  hit={hr:.3f}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  ! {futs[fut]}: {e}")
                failures.append(futs[fut])
    if failures:
        print(f"  ! {len(failures)} pairs FAILED: {failures[:5]} — re-run to retry")


def run_system(system_id: str, threshold: int) -> None:
    """System review vs each individual human reviewer.

    Direction is fixed: A = the system's points, B = one human reviewer's, so
    precision = |A n B| / |A| reads "of the weaknesses the system raised, what
    fraction a real reviewer also raised" and recall = |A n B| / |B| reads the
    reverse. TP and FP are counted on A, FN on B.
    """
    sys_points = load_points(system_id)
    if not sys_points:
        print(f"  no points for {system_id}; run decompose first")
        return
    humans = human_by_paper()
    llm = make_matcher()
    cfg = load_config()

    jobs = []
    for source_id, rec in sys_points.items():
        pid = rec["paper_id"]
        for h in humans.get(pid, []):
            jobs.append((
                f"{system_id}::{pid}::{h['review_id']}",
                {"paper_id": pid, "system_id": system_id, "kind": "system_vs_human",
                 "human_review_id": h["review_id"]},
                rec["points"], h["points"],
            ))
    _run_pairs(jobs, matches_store(system_id), llm, threshold, cfg, system_id)


def run_human_ceiling(threshold: int) -> None:
    """Every unordered pair of human reviewers on the same paper.

    Both directions are recorded from one LLM call by reusing the same match
    set — precision and recall differ only in the denominator, not in which
    points match.
    """
    humans = human_by_paper()
    llm = make_matcher()
    cfg = load_config()

    jobs = []
    for pid, recs in humans.items():
        for a, b in combinations(recs, 2):
            jobs.append((
                f"HUMAN::{pid}::{a['review_id']}::{b['review_id']}",
                {"paper_id": pid, "system_id": "HUMAN", "kind": "human_vs_human",
                 "a_review_id": a["review_id"], "b_review_id": b["review_id"]},
                a["points"], b["points"],
            ))
    _run_pairs(jobs, matches_store("HUMAN"), llm, threshold, cfg, "human-vs-human ceiling")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", action="append")
    ap.add_argument("--human-ceiling", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    threshold = cfg["evaluation"]["match_threshold"]

    systems = list(args.system or [])
    if args.all:
        systems += [s for s in SYSTEMS if (data_dir("points") / f"{s}.jsonl").exists()]
    for s in dict.fromkeys(systems):
        run_system(s, threshold)
    if args.human_ceiling or args.all:
        run_human_ceiling(threshold)

    if not (systems or args.human_ceiling or args.all):
        ap.error("pick --system / --human-ceiling / --all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
