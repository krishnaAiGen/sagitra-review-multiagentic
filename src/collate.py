"""Fold every artefact of a run into one JSON file per paper, plus a run index.

The run directory already holds the raw evidence — transcripts, prompts, raw
model responses. That is what you read when you distrust a number. This is the
other half: one machine-readable record per paper carrying the metadata, both
systems' scores, the per-paper metrics, and the token/dollar cost, so a later
pass can average across papers without re-parsing logs.

    runs/<run_id>/
      RESULTS.json                  index: config, per-paper summary, means
      papers/<paper_id>/
        metadata.json               paper identity on its own, for tracking
        result.json                 everything about this paper
        *.log, *.md, *_result.json  the raw evidence (written during the run)

Every number here is copied from an artefact, never recomputed — if `result.json`
and the tables disagree, that is a bug worth knowing about rather than a
discrepancy this module papers over.

    python -m src.collate --run runs/20260822-153833
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import sys
from datetime import datetime
from pathlib import Path

from .common import JsonlStore, REPO, data_dir, load_config, load_papers, write_json
from .cost import review_cost
from .generate import AGENT_CONTEXT_ARM, SYSTEMS

SCHEMA_VERSION = 1

#: `[benchmark] Keywords: a, b, c` — the topic terms Sagitra derived for itself.
#: Read back from the console log rather than plumbed out of the pipeline: it is
#: metadata, not a measurement, and does not justify a vendor change.
_KEYWORDS_RE = re.compile(r"^\[benchmark\] Keywords: (.+)$", re.M)


def _mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return statistics.mean(vals) if vals else None


def paper_metadata(paper: dict, pdir: Path) -> dict:
    """Identity of the paper, independent of any system's output."""
    keywords = []
    console = pdir / "multiagent_console.log"
    if console.exists():
        found = _KEYWORDS_RE.findall(console.read_text(errors="replace"))
        if found:
            keywords = [k.strip() for k in found[0].split(",") if k.strip()]
    return {
        "paper_id": paper["paper_id"],
        "name": paper["title"],
        # The exact string Sagitra searches on. Identical to the title today;
        # named separately because it is the system's input, not the paper's
        # identity, and the two could diverge.
        "topic": paper["title"],
        "topic_keywords": keywords,
        "abstract": paper.get("abstract", ""),
        "venue": paper.get("venue_string", ""),
        "year": paper.get("year"),
        "outcome": paper["outcome"],
        "forum_url": paper.get("forum_url", ""),
        "n_human_reviews": paper.get("n_human_reviews"),
    }


def human_block(paper: dict) -> dict:
    revs = paper.get("human_reviews") or []
    return {
        "outcome": paper["outcome"],
        "true_accept": paper["outcome"] in ("oral", "spotlight", "poster"),
        "avg_score": paper.get("avg_human_score"),
        "n_reviews": len(revs),
        "ratings": [r.get("numeric_rating") for r in revs],
        "confidences": [r.get("confidence") for r in revs],
    }


def system_block(sid: str, rec: dict, metrics_row: dict | None, cfg: dict) -> dict:
    """One system's result for one paper: scores, counts, metrics, cost, timing."""
    raw = rec.get("raw") or {}
    usage_summary = rec.get("usage_summary") or {}
    cost = review_cost(rec, cfg)

    by_stage = {}
    for c in cost["calls"]:
        src = c.get("source") or "(unlabelled)"
        d = by_stage.setdefault(src, {"input_tokens": 0, "output_tokens": 0, "calls": 0})
        d["input_tokens"] += c["input_tokens"]
        d["output_tokens"] += c["output_tokens"]
        d["calls"] += 1

    block = {
        "system_id": sid,
        # null for the single-agent baseline, which has no agents to ablate.
        "agent_context": rec.get("agent_context") or AGENT_CONTEXT_ARM.get(sid),
        "model": rec.get("model"),
        "meta_prompt": rec.get("meta_prompt"),
        "scores": {
            "overall_5": rec.get("overall_5"),
            "verdict": rec.get("verdict"),
            "agent_scores_5": rec.get("agent_scores_5"),
            # All three on ICLR's 1-10 scale. `direct` is null unless the model
            # was asked outright for a rating (meta_prompt: "iclr").
            "score_meta_scaled": rec.get("score_meta_scaled"),
            "score_agents_scaled": rec.get("score_agents_scaled"),
            # The agents' OWN 1-5 ratings, and their mean rescaled. Null when
            # vendor.agent_self_score is off, or when any of the four failed to
            # emit the field — a partial mean would be biased by whoever
            # happened to answer.
            "score_agents_llm_scaled": rec.get("score_agents_llm_scaled"),
            "agent_self_scores_5": rec.get("agent_self_scores_5"),
            "decision_agents_llm": rec.get("decision_agents_llm"),
            "score_meta_raw_scaled": rec.get("score_meta_raw_scaled"),
            "score_direct": rec.get("predicted_score"),
            "decision_meta": rec.get("decision_meta"),
            "decision_agents": rec.get("decision_agents"),
            "decision_direct": rec.get("predicted_decision"),
            # Single-agent only: whether the rating came from the review's own
            # trailing JSON or from a follow-up call, and whether the review
            # itself was cut off at max_tokens.
            "scoring_source": rec.get("scoring_source"),
            "truncated": rec.get("truncated"),
        },
        "counts": {
            "findings": len(raw.get("findings") or []),
            "strengths": len(raw.get("strengths") or []),
            "benchmarks": len(rec.get("benchmarks") or []),
        },
        "cost": {
            "input_tokens": cost["input_tokens"],
            "output_tokens": cost["output_tokens"],
            "total_tokens": cost["total_tokens"],
            "n_calls": cost["n_calls"],
            "usd": cost["usd"],          # null when a price is unset
            "by_stage": by_stage,
        },
        "timing": {
            "elapsed_s": rec.get("elapsed_s"),
            "stage_timings": rec.get("stage_timings") or [],
        },
    }
    if usage_summary:
        block["cost"]["pipeline_reported"] = usage_summary
    if metrics_row:
        block["metrics"] = {k: v for k, v in metrics_row.items()
                            if k not in ("system_id", "paper_id", "outcome")}
        block["counts"]["points_extracted"] = metrics_row.get("n_system_points")
    else:
        block["metrics"] = None
    return block


def judge_block(paper_id: str, cfg: dict) -> dict:
    """Every stored validity rating for this paper, raw and unthresholded."""
    out: dict = {"panel": list(cfg["judges"]["models"]),
                 "tau_values": list(cfg["judges"]["tau_values"]),
                 "by_system": {}}
    for sid in SYSTEMS:
        path = data_dir("judgments") / f"{sid}.jsonl"
        if not path.exists():
            continue
        rows = [r for r in JsonlStore(path, key="key").read()
                if r["paper_id"] == paper_id]
        if rows:
            out["by_system"][sid] = [
                {"point_id": r["point_id"], "point_text": r["point_text"],
                 "ratings": r["ratings"]} for r in rows]
    return out


def gather_logs(pid: str, run_dir: Path, pdir: Path) -> dict[str, int]:
    """Copy this paper's decompose/match/judge transcripts into its own folder.

    Those stages write one file per (paper, system, item) into a shared
    per-stage directory. Copying rather than moving keeps the by-stage view
    intact for anyone comparing across papers, while making each paper's folder
    self-contained — which is the point of a per-paper subfolder.
    """
    counts: dict[str, int] = {}
    for stage_dir in sorted((run_dir / "logs").glob("*")):
        if not stage_dir.is_dir():
            continue
        hits = [f for f in stage_dir.glob("*.log") if pid in f.name]
        if not hits:
            continue
        dest = pdir / "logs" / stage_dir.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in hits:
            shutil.copy2(f, dest / f.name)
        counts[stage_dir.name] = len(hits)
    return counts


def collect_paper(paper: dict, run_dir: Path, metrics_rows: dict, cfg: dict,
                  run_meta: dict) -> dict:
    pid = paper["paper_id"]
    pdir = run_dir / "papers" / pid
    pdir.mkdir(parents=True, exist_ok=True)
    log_counts = gather_logs(pid, run_dir, pdir)

    systems: dict[str, dict] = {}
    for sid in SYSTEMS:
        path = data_dir("reviews_generated") / f"{sid}.jsonl"
        if not path.exists():
            continue
        rec = next((r for r in JsonlStore(path, key="paper_id").read()
                    if r["paper_id"] == pid), None)
        if rec:
            systems[sid] = system_block(sid, rec, metrics_rows.get((sid, pid)), cfg)

    meta = paper_metadata(paper, pdir)
    result = {
        "schema_version": SCHEMA_VERSION,
        "run": run_meta,
        "metadata": meta,
        "human": human_block(paper),
        "systems": systems,
        "judge": judge_block(pid, cfg),
        "files": sorted(f.name for f in pdir.iterdir() if f.is_file()),
        "logs": log_counts,
    }
    # metadata.json standalone as well: the tracking key for this subfolder,
    # readable without loading the whole result.
    write_json(pdir / "metadata.json", meta)
    write_json(pdir / "result.json", result)
    return result


def run_metadata(run_dir: Path, cfg: dict) -> dict:
    """Everything needed to know what produced these numbers."""
    return {
        "run_id": run_dir.name,
        "collated_at": datetime.now().isoformat(timespec="seconds"),
        "iclr_year": cfg["data"]["iclr_year"],
        "seed": cfg["data"]["seed"],
        "paper_token_budget": cfg["data"]["paper_token_budget"],
        "models": {
            "sagitra": cfg["generators"]["sagitra_model"],
            "single_agent": cfg["generators"]["sa_ds_model"],
            "extractor": cfg["evaluation"]["extractor_model"],
            "matcher": cfg["evaluation"]["matcher_model"],
            "judges": list(cfg["judges"]["models"]),
        },
        "match_threshold": cfg["evaluation"]["match_threshold"],
        "tau_values": list(cfg["judges"]["tau_values"]),
        "decision_threshold": cfg["sagitra"].get("decision_threshold", 6.0),
        "meta_prompt": cfg["vendor"].get("meta_prompt", "vendor"),
        "arms": AGENT_CONTEXT_ARM,
        "score_rescale": {
            "from": cfg["sagitra"].get("scale_from", 1.0),
            "to": cfg["sagitra"].get("scale_to", 4.5),
            "formula": "iclr = 1 + (s - from) * 9 / (to - from)",
            "note": ("`to` is the product's declared maximum, clamped in "
                     "_score_agent_simple, _score_deduplicated and "
                     "calibrate_score, and stated in the calibrator prompt."),
        },
    }


def aggregate(results: list[dict]) -> dict:
    """Means across papers, per system — the thing the JSON exists to enable.

    Reported at n = len(results), which at four papers is a machinery check and
    not a result; the field is named so a later reader cannot miss that.
    """
    out: dict = {}
    sids = sorted({sid for r in results for sid in r["systems"]})
    for sid in sids:
        blocks = [r["systems"][sid] for r in results if sid in r["systems"]]
        mets = [b["metrics"] for b in blocks if b.get("metrics")]
        agg = {
            "n_papers": len(blocks),
            "agent_context": blocks[0].get("agent_context"),
            "mean_total_tokens": _mean([b["cost"]["total_tokens"] for b in blocks]),
            "mean_usd": _mean([b["cost"]["usd"] for b in blocks]),
            "mean_elapsed_s": _mean([b["timing"]["elapsed_s"] for b in blocks]),
            "mean_findings": _mean([b["counts"]["findings"] for b in blocks]),
            "mean_benchmarks": _mean([b["counts"]["benchmarks"] for b in blocks]),
            "mean_score_meta_scaled": _mean([b["scores"]["score_meta_scaled"] for b in blocks]),
            "mean_score_agents_scaled": _mean([b["scores"]["score_agents_scaled"] for b in blocks]),
        }
        if mets:
            keys = {k for m in mets for k, v in m.items() if isinstance(v, (int, float))}
            agg["mean_metrics"] = {k: _mean([m.get(k) for m in mets]) for k in sorted(keys)}
        out[sid] = agg
    return out


def collate(run_dir: Path) -> dict:
    cfg = load_config()
    papers = load_papers()
    run_meta = run_metadata(run_dir, cfg)

    metrics_rows: dict[tuple[str, str], dict] = {}
    mpath = REPO / cfg["paths"]["results"] / "tables" / "per_paper_metrics.jsonl"
    if mpath.exists():
        for line in mpath.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                metrics_rows[(r["system_id"], r["paper_id"])] = r

    results = []
    for paper in papers:
        rec = collect_paper(paper, run_dir, metrics_rows, cfg, run_meta)
        if rec["systems"]:
            results.append(rec)

    index = {
        "schema_version": SCHEMA_VERSION,
        "run": run_meta,
        "n_papers": len(results),
        "strata": {t: sum(1 for r in results if r["metadata"]["outcome"] == t)
                   for t in sorted({r["metadata"]["outcome"] for r in results})},
        "papers": [
            {"paper_id": r["metadata"]["paper_id"],
             "name": r["metadata"]["name"],
             "outcome": r["metadata"]["outcome"],
             "human_avg": r["human"]["avg_score"],
             "path": f"papers/{r['metadata']['paper_id']}/result.json",
             "systems": {sid: {
                 "score_meta_scaled": b["scores"]["score_meta_scaled"],
                 "score_agents_scaled": b["scores"]["score_agents_scaled"],
                 "f1": (b.get("metrics") or {}).get("f1"),
                 "total_tokens": b["cost"]["total_tokens"],
                 "elapsed_s": b["timing"]["elapsed_s"],
             } for sid, b in r["systems"].items()}}
            for r in results
        ],
        "aggregate_over_papers": aggregate(results),
        "note": ("Means are over this run's papers only. At small n they are a "
                 "machinery check, not a result — combine several runs' "
                 "RESULTS.json before reporting anything."),
    }
    write_json(run_dir / "RESULTS.json", index)
    return index


def latest_run() -> Path | None:
    root = Path(os.environ.get("PILOT_RUNS_ROOT") or (REPO / "runs"))
    runs = sorted(root.glob("*/"), key=lambda p: p.name)
    return runs[-1] if runs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run directory (default: the most recent)")
    args = ap.parse_args()

    run_dir = Path(args.run) if args.run else latest_run()
    if not run_dir or not run_dir.exists():
        print("No run directory found. Pass --run runs/<id>.")
        return 1

    index = collate(run_dir)
    if not index["n_papers"]:
        print(f"No generated reviews found for {run_dir}. Nothing to collate.")
        return 1

    print(f"\ncollated {run_dir}")
    print(f"  {index['n_papers']} papers {index['strata']}")
    for p in index["papers"]:
        print(f"\n  {p['paper_id']}  [{p['outcome']}]  human {p['human_avg']:.2f}  "
              f"{p['name']:.56}")
        for sid, s in p["systems"].items():
            def f(v, w=6, d=2):
                return f"{v:>{w}.{d}f}" if isinstance(v, (int, float)) else f"{'—':>{w}}"
            print(f"      {sid:16s} meta={f(s['score_meta_scaled'])}/10 "
                  f"agents={f(s['score_agents_scaled'])}/10 "
                  f"F1={f(s['f1'], 5, 3)} "
                  f"tok={s['total_tokens']:>7,} {f(s['elapsed_s'], 6, 0)}s")
    print(f"\n  means over {index['n_papers']} papers:")
    for sid, a in index["aggregate_over_papers"].items():
        arm = a.get("agent_context")
        def f(v, d=2):
            return f"{v:.{d}f}" if isinstance(v, (int, float)) else "—"
        print(f"      {sid:16s} [{str(arm):6s}] F1={f((a.get('mean_metrics') or {}).get('f1'), 3)} "
              f"meta={f(a['mean_score_meta_scaled'])}/10 "
              f"tok={a['mean_total_tokens']:,.0f} {f(a['mean_elapsed_s'], 0)}s")
    print(f"\n  wrote {run_dir / 'RESULTS.json'}")
    print("  wrote papers/<paper_id>/result.json and metadata.json for each paper")
    return 0


if __name__ == "__main__":
    sys.exit(main())
