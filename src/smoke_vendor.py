"""One real paper through the vendored multi-agent pipeline. Costs ~$0.03.

The selftest covers every computation downstream of generation on synthetic
fixtures; this covers the piece it cannot — that vendor/app/** actually runs,
end to end, against live models and live retrieval.

Asserts the things that would otherwise fail silently and poison the whole run:
  * the four specialists report NON-ZERO tokens  (the stream_usage fix)
  * per-stage usage sums to the reported total   (no dropped calls)
  * an iclr_rating in 1-10 comes back            (Layer 3 has a signal)
  * retrieval populated more than one bucket     (OpenAlex venue filter works)
  * the serialized prose carries every finding   (extractor fairness)

    python -m src.smoke_vendor --pdf path/to/paper.pdf --title "Paper Title"
    python -m src.smoke_vendor            # uses the first frozen paper
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .common import data_dir, load_config, load_papers


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf")
    ap.add_argument("--title")
    args = ap.parse_args()

    cfg = load_config()
    if args.pdf:
        pdf, title, pid = Path(args.pdf), args.title or Path(args.pdf).stem, "smoke"
    else:
        papers = load_papers()
        with_pdf = [p for p in papers if p.get("pdf_path")]
        if not with_pdf:
            print("No frozen paper with a PDF. Pass --pdf explicitly.")
            return 1
        p = with_pdf[0]
        pdf = data_dir("pdfs") / Path(p["pdf_path"]).name
        title, pid = p["title"], p["paper_id"]

    if not pdf.exists():
        print(f"PDF not found: {pdf}")
        return 1

    from .sagitra_runner import review_paper, SagitraError

    print(f"paper : {title[:70]}")
    print(f"pdf   : {pdf}")
    print(f"venue : {cfg['sagitra']['venue']}   mode: {cfg['sagitra']['mode']}")
    print(f"model : {cfg['vendor']['agent_model']} (every stage)\n")

    try:
        res = review_paper(pid, pdf, title)
    except SagitraError as e:
        print(f"\nFAILED: {e}")
        return 1

    calls = res.usage.get("calls", [])
    by_source = res.usage.get("by_source", {})
    summary = res.usage.get("summary", {})
    findings = res.raw.get("findings", [])

    print(f"\n{'stage':22s} {'in':>9s} {'out':>8s} {'calls':>6s}")
    print("-" * 48)
    for src, d in sorted(by_source.items(), key=lambda kv: -(kv[1]["prompt"] + kv[1]["completion"])):
        print(f"{src:22s} {d['prompt']:>9,} {d['completion']:>8,} {d['calls']:>6}")
    print("-" * 48)
    print(f"{'TOTAL':22s} {summary.get('prompt_tokens', 0):>9,} "
          f"{summary.get('completion_tokens', 0):>8,} {summary.get('calls', 0):>6}")

    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {label}{f' — {detail}' if detail else ''}")

    print("\nchecks:")
    specialists = ("novelty", "soundness", "rigor", "clarity")
    zero = [s for s in specialists
            if (by_source.get(s, {}).get("prompt", 0) + by_source.get(s, {}).get("completion", 0)) == 0]
    check("all four specialists report tokens", not zero,
          f"zero for {zero} — stream_usage regression" if zero else "stream_usage working")

    call_total = sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0) for c in calls)
    check("per-stage usage sums to total", call_total == summary.get("total_tokens", -1),
          f"{call_total:,} vs {summary.get('total_tokens'):,}")

    rating = res.iclr_rating
    check("iclr_rating in 1-10", isinstance(rating, int) and 1 <= rating <= 10, f"got {rating!r}")
    check("iclr_decision emitted", res.iclr_decision in ("accept", "reject"),
          f"got {res.iclr_decision!r}")
    check("verdict + 0-5 score intact", bool(res.verdict) and res.overall_5 is not None,
          f"{res.verdict} / {res.overall_5}")
    check("findings produced", len(findings) > 0, f"{len(findings)} findings")

    buckets = {b.get("context_type") for b in res.raw.get("benchmarks", [])}
    check("retrieval populated >1 bucket", len(buckets) > 1,
          f"{sorted(b for b in buckets if b)} from {len(res.raw.get('benchmarks', []))} papers")

    # Fairness: the extractor only ever sees this prose, so a finding missing
    # here is a weakness the system raised but can never be credited for.
    missing = [f.get("title", "")[:40] for f in findings
               if (f.get("title") or "").strip() and (f.get("title") or "").strip() not in res.review_text]
    check("every finding survives serialization", not missing, f"missing {missing[:3]}")

    print(f"\nelapsed {res.elapsed_s:.0f}s | {summary.get('calls', 0)} LLM calls")
    print("\n--- serialized review (first 900 chars, what the extractor sees) ---")
    print(res.review_text[:900])

    print("\n" + ("VENDOR SMOKE TEST PASSED" if ok else "VENDOR SMOKE TEST FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
