"""Stage 2 — generate one review per system per paper. PRD section 6.

Tier 1 (all 100 papers): S-MA-allDS, S-SA-Liang-DS  -- both on the SAME DeepSeek
                        model, so architecture is the only variable.
Tier 2 (20-paper subset): deferred -- see run.systems_tier2 in config.yaml.

Resumable: results append to data/reviews_generated/<system>.jsonl keyed by
paper_id, and an existing key is skipped. Crashing at paper 70 never costs the
first 70.

    python -m src.generate --system S-SA-Liang-DS
    python -m src.generate --tier1
    python -m src.generate --all
    python -m src.generate --system S-MA-allDS --limit 2      # smoke test
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import baselines
from .common import JsonlStore, data_dir, load_config, load_papers
from .sagitra_runner import SagitraError, review_paper, structured_points
from .validate_config import validate


#: Retrieval-context arm per system id. The ablation pair differs ONLY here.
AGENT_CONTEXT_ARM = {"S-MA-allDS": "digest", "S-MA-noCtx": "none"}


def _scoring_config() -> tuple[float, str]:
    """Decision cut on the rescaled 1-10 score, and which meta prompt is live."""
    cfg = load_config()
    return (float(cfg["sagitra"].get("decision_threshold", 6.0)),
            str(cfg["vendor"].get("meta_prompt", "vendor")))


_THRESHOLD, _META_PROMPT = _scoring_config()


# system_id -> (kind, config key for the model). "sagitra" runs the vendored
# multi-agent pipeline in-process; "baseline" is one OpenRouter call.
SYSTEMS: dict[str, tuple[str, str]] = {
    "S-MA-allDS":        ("sagitra",  "sagitra_model"),
    # Ablation arm: identical in every respect except that the four specialists
    # receive no retrieved-literature context. Same model, same paper, same
    # prompts minus the citation protocol that context exists to support.
    "S-MA-noCtx":        ("sagitra",  "sagitra_model"),
    "S-SA-Liang-DS":     ("baseline", "sa_ds_model"),
    # Deferred — kept registered so enabling them is a config change, not code.
    "S-SA-Liang-Sonnet": ("baseline", "sa_sonnet_model"),
    "S-SA-Liang-GPT":    ("baseline", "sa_gpt_model"),
    "S-SA-Liang-Claude": ("baseline", "sa_claude_model"),
}


def store_for(system_id: str) -> JsonlStore:
    return JsonlStore(data_dir("reviews_generated") / f"{system_id}.jsonl", key="paper_id")


def papers_for(system_id: str, papers: list[dict]) -> list[dict]:
    cfg = load_config()
    if system_id in cfg["run"]["systems_tier2"]:
        return [p for p in papers if p.get("in_crossmodel_subset")]
    return papers


# ── per-system runners ──────────────────────────────────────────────────────

def run_sagitra_paper(paper: dict, system_id: str, cfg: dict) -> dict:
    sag = cfg["sagitra"]
    res = review_paper(
        paper_id=paper["paper_id"],
        pdf_path=data_dir("pdfs") / Path(paper["pdf_path"]).name,
        title=paper["title"],
        venue=sag["venue"],
        mode=sag["mode"],
    )
    return {
        "paper_id": paper["paper_id"],
        "system_id": system_id,
        "model": "multi-agent",  # per-call models live in usage.calls[]
        "review_text": res.review_text,
        "predicted_decision": res.iclr_decision,
        "predicted_score": res.iclr_rating,
        # ── the two 1-10 scores, both from `1 + (s - 1) * 9/4` ──────────────
        # `predicted_*` above is the direct 1-10 ask, which exists only under
        # meta_prompt: "iclr" and is None under the product's own prompt. These
        # two are always available because they rescale numbers the product
        # produces anyway.
        "score_meta_scaled": res.score_meta_scaled,
        "score_agents_scaled": res.score_agents_scaled,
        "score_meta_raw_scaled": res.score_meta_raw_scaled,
        "decision_meta": res.decision_from(res.score_meta_scaled, _THRESHOLD),
        "decision_agents": res.decision_from(res.score_agents_scaled, _THRESHOLD),
        "agent_scores_5": res.agent_scores,
        "score_agents_llm_scaled": res.score_agents_llm_scaled,
        "decision_agents_llm": res.decision_from(
            res.score_agents_llm_scaled, _THRESHOLD),
        "agent_self_scores_5": res.agent_self_scores,
        "meta_prompt": _META_PROMPT,
        # Product-scale fields, kept for the pre-registered sensitivity analysis.
        "verdict": res.verdict,
        "overall_5": res.overall_5,
        "usage": res.usage.get("calls", []),
        "usage_summary": res.usage.get("summary"),
        "usage_by_source": res.usage.get("by_source"),
        "structured_points": structured_points(res.raw),
        "benchmarks": res.raw.get("benchmarks", []),
        "elapsed_s": round(res.elapsed_s, 1),
        "raw": res.raw,
    }


def run_baseline_paper(paper: dict, system_id: str, model: str) -> dict:
    br = baselines.generate(paper, system_id, model, data_dir("pdfs"))
    return {
        "paper_id": br.paper_id,
        "system_id": br.system_id,
        "model": br.model,
        "review_text": br.review_text,
        "predicted_decision": br.iclr_decision,
        "predicted_score": br.iclr_rating,
        "scoring_source": br.scoring_source,
        "truncated": br.truncated,
        "confidence": br.confidence,
        "usage": br.usage,
        "input_chars": br.input_chars,
        "prompt_sha": br.prompt_sha,
    }


def run_system(system_id: str, papers: list[dict], limit: int | None = None) -> None:
    cfg = load_config()
    kind, key = SYSTEMS[system_id]
    store = store_for(system_id)

    todo = [p for p in papers_for(system_id, papers) if not store.has(p["paper_id"])]
    if limit:
        todo = todo[:limit]

    total = len(papers_for(system_id, papers))
    print(f"\n=== {system_id} ({kind}) ===")
    print(f"  {len(store)}/{total} already done, {len(todo)} to generate")
    if not todo:
        return

    failures: list[tuple[str, str]] = []
    t0 = time.monotonic()

    if kind == "sagitra":
        workers = cfg["run"].get("sagitra_concurrency", 2)
        print(f"  -> vendored pipeline, model={cfg['generators'][key]} "
              f"venue={cfg['sagitra']['venue']!r} mode={cfg['sagitra']['mode']!r} "
              f"concurrency={workers}")
        # Low concurrency on purpose: one review already fans out four
        # specialists in parallel plus a burst of retrieval calls, so each
        # worker is several concurrent requests on its own.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(run_sagitra_paper, p, system_id, cfg): p for p in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                paper = futs[fut]
                try:
                    rec = fut.result()
                    store.append(rec)
                    tok = (rec.get("usage_summary") or {}).get("total_tokens", 0)
                    print(f"  [{i}/{len(todo)}] {paper['paper_id']} ok "
                          f"findings={len(rec['raw'].get('findings', []))} "
                          f"rating={rec['predicted_score']} "
                          f"tokens={tok:,} {rec['elapsed_s']:.0f}s")
                except SagitraError as e:
                    print(f"  [{i}/{len(todo)}] {paper['paper_id']} ! FAILED: {e}")
                    failures.append((paper["paper_id"], str(e)))
                except Exception as e:  # noqa: BLE001
                    print(f"  [{i}/{len(todo)}] {paper['paper_id']} ! FAILED: {e}")
                    traceback.print_exc(limit=2)
                    failures.append((paper["paper_id"], str(e)))
    else:
        model = cfg["generators"][key]
        workers = cfg["run"]["concurrency"]
        print(f"  -> model={model} concurrency={workers}")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(run_baseline_paper, p, system_id, model): p for p in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                paper = futs[fut]
                try:
                    rec = fut.result()
                    store.append(rec)
                    print(f"  [{i}/{len(todo)}] {paper['paper_id']} ok "
                          f"rating={rec['predicted_score']} decision={rec['predicted_decision']}")
                except Exception as e:  # noqa: BLE001
                    print(f"  [{i}/{len(todo)}] {paper['paper_id']} ! FAILED: {e}")
                    failures.append((paper["paper_id"], str(e)))

    elapsed = time.monotonic() - t0
    print(f"  done in {elapsed/60:.1f} min — {len(store)}/{total} stored, {len(failures)} failed")
    if failures:
        # Loud, not silent: a system missing papers has a different denominator
        # from its comparators, which would quietly bias every overlap metric.
        print(f"  ! {len(failures)} FAILURES for {system_id}:")
        for pid, err in failures[:10]:
            print(f"      {pid}: {err[:140]}")
        print("  Re-run the same command to retry only the missing papers.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", action="append", help="system id (repeatable)")
    ap.add_argument("--tier1", action="store_true", help="all four Comparison A systems")
    ap.add_argument("--tier2", action="store_true", help="GPT + Claude on the 20-paper subset")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, help="cap papers this run (smoke tests)")
    args = ap.parse_args()

    cfg = load_config()
    systems: list[str] = list(args.system or [])
    if args.tier1 or args.all:
        systems += cfg["run"]["systems_tier1"]
    if args.tier2 or args.all:
        systems += cfg["run"]["systems_tier2"]
    systems = list(dict.fromkeys(systems))
    if not systems:
        ap.error("pick --system / --tier1 / --tier2 / --all")

    # Only validate what these systems actually need: the GPT/Claude model
    # strings are irrelevant to a DeepSeek-only run and must not block it.
    errs = [e for e in validate(cfg)
            if not any(k in e for k in ("sa_gpt_model", "sa_claude_model"))
            or any(s in ("S-SA-Liang-GPT", "S-SA-Liang-Claude") for s in systems)]
    if errs:
        print("config.yaml FAILED validation:")
        for e in errs:
            print(f"  x {e}")
        return 1

    unknown = [s for s in systems if s not in SYSTEMS]
    if unknown:
        ap.error(f"unknown system(s): {unknown}. Known: {sorted(SYSTEMS)}")

    papers = load_papers()
    print(f"Loaded {len(papers)} frozen papers "
          f"({sum(1 for p in papers if p.get('in_crossmodel_subset'))} in cross-model subset)")

    for s in systems:
        run_system(s, papers, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
