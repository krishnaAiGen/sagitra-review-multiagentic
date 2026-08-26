"""Per-review token and dollar accounting. PRD sections 6 and 11.

USD is always tokens x the per-million prices in config.yaml — never
hand-estimated, and never taken from the backend's own MODEL_PRICING table, so
every dollar figure in the paper traces to one auditable place (PRD Appendix B).

For S-MA-*, `usage` is the raw per-call list from the backend, so a multi-agent
review's cost is the sum over all its internal agent calls, including the ones
that ran on a different model than the specialists.

    python -m src.cost                 # per-system cost table
    python -m src.cost --by-stage      # per-stage breakdown for the MA systems
"""
from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict

from .common import JsonlStore, data_dir, load_config, results_dir, usd, write_json
from .generate import SYSTEMS


def review_cost(record: dict, cfg: dict) -> dict:
    """Tokens and USD for one generated review."""
    calls = record.get("usage") or []
    in_tok = sum(c.get("input_tokens", c.get("prompt_tokens", 0)) for c in calls)
    out_tok = sum(c.get("output_tokens", c.get("completion_tokens", 0)) for c in calls)

    # Normalise the two shapes: our LLM wrapper emits input_/output_tokens,
    # the backend's TokenTracker emits prompt_/completion_tokens.
    norm = [{
        "model": c.get("model", ""),
        "input_tokens": c.get("input_tokens", c.get("prompt_tokens", 0)),
        "output_tokens": c.get("output_tokens", c.get("completion_tokens", 0)),
        "source": c.get("source", ""),
        "cached_tokens": c.get("cached_tokens", 0),
        "provider_usd": c.get("provider_usd"),
    } for c in calls]
    # What the provider actually billed, when it says. Authoritative over the
    # tokens x list-price figure, which ignores prompt-cache discounts entirely
    # — measured at up to 33x on a repeated paper prefix.
    billed = [c.get("provider_usd") for c in calls if c.get("provider_usd") is not None]
    cached = sum(c.get("cached_tokens", 0) or 0 for c in calls)

    return {
        "paper_id": record["paper_id"],
        "system_id": record["system_id"],
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
        "usd": usd(norm, cfg),          # list-price estimate; None if unpriced
        "provider_usd": sum(billed) if len(billed) == len(calls) and calls else None,
        "cached_tokens": cached,
        "cache_hit_rate": (cached / in_tok) if in_tok else 0.0,
        "n_calls": len(calls),
        "calls": norm,
    }


def collect(system_ids: list[str] | None = None) -> dict[str, list[dict]]:
    cfg = load_config()
    out: dict[str, list[dict]] = {}
    for sid in (system_ids or SYSTEMS):
        path = data_dir("reviews_generated") / f"{sid}.jsonl"
        if not path.exists():
            continue
        rows = []
        for rec in JsonlStore(path, key="paper_id").read():
            rows.append(review_cost(rec, cfg))
        if rows:
            out[sid] = rows
    return out


def summarize(rows: list[dict]) -> dict:
    def mean(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return statistics.mean(vals) if vals else None

    zero = [r["paper_id"] for r in rows if r["total_tokens"] == 0]
    return {
        "n_reviews": len(rows),
        "mean_input_tokens": round(mean("input_tokens"), 1),
        "mean_output_tokens": round(mean("output_tokens"), 1),
        "mean_total_tokens": round(mean("total_tokens"), 1),
        "mean_usd_per_review": (round(m, 6) if (m := mean("usd")) is not None else None),
        "mean_calls_per_review": round(mean("n_calls"), 1),
        "total_usd": (round(sum(u), 4) if (u := [r["usd"] for r in rows if r["usd"] is not None]) else None),
        # A review that reports zero tokens means the accounting is broken for
        # that row, not that it was free — surfacing it prevents a silently
        # understated cost column.
        "reviews_with_zero_tokens": zero,
    }


def by_stage(rows: list[dict], cfg: dict) -> dict:
    agg: dict[str, dict] = defaultdict(
        lambda: {"input_tokens": 0, "output_tokens": 0, "usd": 0.0, "calls": 0, "models": set()}
    )
    for r in rows:
        for c in r["calls"]:
            src = c.get("source") or "(unlabelled)"
            a = agg[src]
            a["input_tokens"] += c["input_tokens"]
            a["output_tokens"] += c["output_tokens"]
            a["usd"] += (usd([c], cfg) or 0.0)
            a["calls"] += 1
            a["models"].add(c.get("model", ""))
    n = max(1, len(rows))
    return {
        src: {
            "mean_input_tokens": round(a["input_tokens"] / n, 1),
            "mean_output_tokens": round(a["output_tokens"] / n, 1),
            "mean_usd_per_review": round(a["usd"] / n, 6),
            "calls_per_review": round(a["calls"] / n, 2),
            "models": sorted(m for m in a["models"] if m),
        }
        for src, a in sorted(agg.items(), key=lambda kv: -kv[1]["usd"])
    }


def judge_cost(cfg: dict) -> dict:
    """What the validity panel cost, per judge model.

    Three calls per system point, each carrying the whole paper — measurement
    spend, not generation spend, so it is reported separately rather than folded
    into a system's cost per review. Hiding it inside S-MA-allDS would make the
    multi-agent system look more expensive than it is.
    """
    agg: dict[str, dict] = defaultdict(
        lambda: {"input_tokens": 0, "output_tokens": 0, "usd": 0.0, "calls": 0})
    n_points = 0
    for sid in SYSTEMS:
        path = data_dir("judgments") / f"{sid}.jsonl"
        if not path.exists():
            continue
        for rec in JsonlStore(path, key="key").read():
            n_points += 1
            for c in rec.get("usage") or []:
                model = c.get("model", "")
                a = agg[model]
                a["input_tokens"] += c.get("input_tokens", c.get("prompt_tokens", 0))
                a["output_tokens"] += c.get("output_tokens", c.get("completion_tokens", 0))
                a["usd"] += (usd([{"model": model,
                                   "input_tokens": c.get("input_tokens", 0),
                                   "output_tokens": c.get("output_tokens", 0)}], cfg) or 0.0)
                a["calls"] += 1
    if not agg:
        return {}
    priced = all(cfg["pricing_per_million"].get(m, {}).get("input") is not None for m in agg)
    return {
        "n_points_judged": n_points,
        "total_usd": round(sum(a["usd"] for a in agg.values()), 4) if priced else None,
        "by_judge": {m: {"calls": a["calls"], "input_tokens": a["input_tokens"],
                         "output_tokens": a["output_tokens"],
                         "usd": round(a["usd"], 4) if priced else None}
                     for m, a in sorted(agg.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-stage", action="store_true")
    ap.add_argument("--system", action="append")
    args = ap.parse_args()

    cfg = load_config()
    data = collect(args.system)
    if not data:
        print("No generated reviews found. Run `python -m src.generate` first.")
        return 1

    report = {}
    print(f"\n{'system':22s} {'n':>4s} {'in tok':>10s} {'out tok':>9s} {'tokens':>10s} {'USD/rev':>10s} {'total $':>9s}")
    print("-" * 80)
    for sid, rows in data.items():
        s = summarize(rows)
        report[sid] = {"summary": s}
        u = s["mean_usd_per_review"]
        t = s["total_usd"]
        print(f"{sid:22s} {s['n_reviews']:>4d} {s['mean_input_tokens']:>10,.0f} "
              f"{s['mean_output_tokens']:>9,.0f} {s['mean_total_tokens']:>10,.0f} "
              f"{(f'{u:.4f}' if u is not None else 'n/a'):>10s} "
              f"{(f'{t:.2f}' if t is not None else 'n/a'):>9s}")
        if s["reviews_with_zero_tokens"]:
            print(f"  ! {len(s['reviews_with_zero_tokens'])} reviews report ZERO tokens "
                  f"— accounting is broken for these, not free: "
                  f"{s['reviews_with_zero_tokens'][:5]}")

    if args.by_stage:
        for sid, rows in data.items():
            stages = by_stage(rows, cfg)
            if len(stages) <= 1:
                continue
            report[sid]["by_stage"] = stages
            print(f"\n  {sid} — per stage, mean per review")
            print(f"    {'stage':24s} {'in':>9s} {'out':>8s} {'USD':>9s} {'calls':>6s}  models")
            for src, a in stages.items():
                print(f"    {src:24s} {a['mean_input_tokens']:>9,.0f} "
                      f"{a['mean_output_tokens']:>8,.0f} {a['mean_usd_per_review']:>9.5f} "
                      f"{a['calls_per_review']:>6.2f}  {','.join(a['models'])[:44]}")

    jc = judge_cost(cfg)
    if jc:
        report["JUDGE-PANEL"] = jc
        total = jc["total_usd"]
        print("\n  validity panel — measurement spend, NOT charged to any system")
        print(f"    {jc['n_points_judged']} points judged, "
              f"{sum(a['calls'] for a in jc['by_judge'].values())} calls, "
              f"total {(f'${total:.2f}' if total is not None else 'n/a — set judge prices')}")
        for m, a in jc["by_judge"].items():
            cell = "n/a" if a["usd"] is None else f"${a['usd']:.3f}"
            print(f"    {m:34s} {a['calls']:>5d} calls  in={a['input_tokens']:>9,} "
                  f"out={a['output_tokens']:>7,}  {cell:>10s}")
        unpriced = [m for m in jc["by_judge"] if jc["by_judge"][m]["usd"] is None]
        if unpriced:
            print(f"    ! no pricing_per_million entry for {unpriced} — "
                  f"reported as n/a rather than guessed")

    write_json(results_dir("tables") / "cost.json", report)
    print(f"\n  wrote {results_dir('tables') / 'cost.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
