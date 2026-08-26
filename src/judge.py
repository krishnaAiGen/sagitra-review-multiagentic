"""LLM-as-judge validity panel. Metrics Spec Part 4.

Standard precision treats every unmatched system point as an error. That is
wrong for a thorough system: some of those points are legitimate weaknesses the
human simply did not mention. This panel decides, per point, whether it is a
real paper-grounded flaw — independently of whether any human raised it.

    python -m src.judge --all
    python -m src.judge --system S-MA-allDS --limit 5

Design notes that matter:

* **Raw ratings only.** Each judge's integer 1-5 rating is stored verbatim,
  never thresholded at write time. valid/invalid is derived later from tau, so
  metrics 4 and 5 can be reported at any number of taus from ONE round of calls.

* **Judged once per (paper, system, point).** Validity asks "is this a real flaw
  in the paper", which does not depend on which reviewer we happen to be
  comparing against. FP membership DOES depend on the reviewer, so judging
  per-reviewer would re-judge the same point up to four times for the same
  answer. Every system point is judged once and the metric layer looks the
  rating up per reviewer.

* **Judges must not include the model that wrote the reviews.** Both systems
  here are DeepSeek, so DeepSeek cannot sit on the panel — that is the spec's
  anti-self-preference rule, and it is enforced below rather than trusted.

* **The paper goes first in the prompt** so the 44k-token prefix is identical
  across every point in a paper and providers can serve it from cache. Same
  one-point-per-call protocol the spec requires; roughly 6x cheaper.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from .common import (
    JsonlStore, LLM, data_dir, load_config, load_papers, load_prompt, prompt_hash,
    write_transcript,
)
from .generate import SYSTEMS
from .sagitra_runner import extract_pdf_text


def judgments_store(system_id: str) -> JsonlStore:
    return JsonlStore(data_dir("judgments") / f"{system_id}.jsonl", key="key")


def panel_models() -> list[str]:
    cfg = load_config()
    models = list(cfg["judges"]["models"])
    if len(models) != 3:
        raise SystemExit(f"judges.models must list exactly 3 models, got {len(models)}")
    if len({m.split("/")[0] for m in models}) != 3:
        raise SystemExit(
            f"judges.models must be 3 DIFFERENT families (spec 4.1, self-preference "
            f"bias); got {[m.split('/')[0] for m in models]}"
        )
    # A judge that also generated the reviews would be rating its own output.
    generators = {cfg["generators"]["sagitra_model"], cfg["generators"]["sa_ds_model"]}
    clash = [m for m in models if m in generators]
    if clash:
        raise SystemExit(
            f"judge {clash} also generated the reviews under test — the panel must "
            f"exclude the generating model (spec 4.1)"
        )
    return models


def judge_prompt_name(cfg: dict | None = None) -> str:
    return (cfg or load_config())["judges"].get("prompt", "judge_validity_v2.txt")


def judge_one(model: str, paper_text: str, point_text: str,
              cfg: dict) -> tuple[int | None, str, dict, str]:
    """One judge, one point. Returns (rating, evidence, usage, raw_response)."""
    template = load_prompt(judge_prompt_name(cfg))
    prompt = template.replace("<PAPER_TEXT>", paper_text).replace("<POINT_TEXT>", point_text)
    jc = cfg["judges"]
    llm = LLM(model=model, temperature=jc["temperature"],
              max_tokens=jc["max_tokens"], reasoning=False)
    parsed, usage, raw = llm.complete_json(prompt, source=f"judge:{model}")

    rating = parsed.get("rating") if isinstance(parsed, dict) else None
    try:
        rating = int(float(rating))
        if not 1 <= rating <= 5:
            rating = None          # out of scale is missing, not clamped —
    except (TypeError, ValueError):  # a clamp would invent agreement
        rating = None
    # v2 asks for a one-line materiality justification before the number.
    # Concatenated into `evidence` so the stored shape is identical across
    # prompt versions and nothing downstream needs to branch on it.
    ev = (parsed.get("evidence") or "") if isinstance(parsed, dict) else ""
    mat = (parsed.get("materiality") or "") if isinstance(parsed, dict) else ""
    return rating, (f"{ev}\n\nMATERIALITY: {mat}" if mat else ev), usage.to_dict(), raw


def judge_point(paper: dict, paper_text: str, system_id: str, point: dict,
                models: list[str], cfg: dict) -> dict:
    """Run all three judges on one point."""
    ratings: dict[str, int | None] = {}
    evidence: dict[str, str] = {}
    usage: list[dict] = []
    raws: list[tuple[str, str]] = []

    for model in models:
        try:
            r, ev, u, raw = judge_one(model, paper_text, point["text"], cfg)
        except Exception as e:  # noqa: BLE001
            print(f"      ! judge {model} failed on {point['point_id']}: {str(e)[:90]}")
            r, ev, u, raw = None, "", {}, f"ERROR: {e}"
        ratings[model] = r
        evidence[model] = ev
        if u:
            usage.append(u)
        raws.append((model, raw))

    key = f"{paper['paper_id']}::{system_id}::{point['point_id']}"
    write_transcript("judge", key, [
        (f"VALIDITY JUDGEMENT — {key}",
         f"paper   : {paper['title']}\n"
         f"system  : {system_id}\n"
         f"point   : {point['point_id']}\n"
         f"panel   : {', '.join(models)}\n"
         f"ratings : {ratings}\n"
         f"NOTE    : ratings are stored raw; valid/invalid is derived per tau."),
        ("POINT BEING JUDGED", point["text"]),
        *[(f"RAW RESPONSE — {m}", raw) for m, raw in raws],
    ])

    return {
        "key": key,
        "paper_id": paper["paper_id"],
        "system_id": system_id,
        "point_id": point["point_id"],
        "point_text": point["text"],
        "ratings": ratings,          # {model: 1-5 or None} — RAW, never thresholded
        "evidence": evidence,
        "usage": usage,
        "prompt": judge_prompt_name(cfg),
        "prompt_sha": prompt_hash(load_prompt(judge_prompt_name(cfg))),
    }


def run_system(system_id: str, limit: int | None = None) -> None:
    cfg = load_config()
    models = panel_models()
    papers = {p["paper_id"]: p for p in load_papers()}
    pts_path = data_dir("points") / f"{system_id}.jsonl"
    if not pts_path.exists():
        print(f"  no points for {system_id}; run decompose first")
        return

    store = judgments_store(system_id)
    # A stored rating counts as done ONLY if it came from the prompt now in
    # use. v1 asked "is this a legitimate criticism"; v2 asks "is this material
    # to the decision". Same 1-5 scale, different question — mixing them in one
    # alpha or one validity rate would be meaningless, and the skip-if-present
    # check would silently do exactly that.
    live_sha = prompt_hash(load_prompt(judge_prompt_name(cfg)))
    fresh = {r["key"] for r in store.read() if r.get("prompt_sha") == live_sha}
    stale = len(store) - len(fresh)
    if stale:
        print(f"  ! {stale} stored rating(s) came from a different judge prompt "
              f"— they will be re-judged, not reused")

    todo: list[tuple[dict, dict]] = []
    for rec in JsonlStore(pts_path, key="source_id").read():
        paper = papers[rec["paper_id"]]
        for p in rec["points"]:
            # Spec Part 1 calls the field `text`; our extractor emits
            # summary + verbatim. Judge the full concern, not the headline.
            text = f"{p['summary']}\n\n{p['verbatim']}".strip()
            key = f"{paper['paper_id']}::{system_id}::{p['point_id']}"
            if key not in fresh:
                todo.append((paper, {"point_id": p["point_id"], "text": text}))
    if limit:
        todo = todo[:limit]

    print(f"\n=== {system_id} === {len(store)} judged, {len(todo)} to judge "
          f"({len(todo) * len(models)} calls across {len(models)} judges)")
    if not todo:
        return

    # Cache the extracted paper text per paper: it is the shared prompt prefix.
    text_cache: dict[str, str] = {}

    def work(item):
        paper, point = item
        pid = paper["paper_id"]
        if pid not in text_cache:
            text_cache[pid] = extract_pdf_text(data_dir("pdfs") / f"{pid}.pdf")
        return judge_point(paper, text_cache[pid], system_id, point, models, cfg)

    failures = []
    with ThreadPoolExecutor(max_workers=cfg["run"]["concurrency"]) as pool:
        futs = {pool.submit(work, it): it for it in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
                store.append(rec)
                rs = [rec["ratings"][m] for m in models]
                got = [r for r in rs if r is not None]
                mean = sum(got) / len(got) if got else float("nan")
                # `:.52` is a format precision, not a slice — the stored record
                # keeps the full text; only this console line is shortened.
                print(f"  [{i}/{len(todo)}] {rec['point_id']:>4}  ratings={rs}  "
                      f"mean={mean:.2f}  {rec['point_text']:.52}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  [{i}/{len(todo)}] ! FAILED: {e}")
                failures.append(str(e))
    if failures:
        print(f"  ! {len(failures)} point(s) failed — re-run to retry only those")

    report_distribution(system_id, models)


def report_distribution(system_id: str, models: list[str]) -> None:
    """Rating histogram per judge.

    This is the calibration check. A panel whose modal answer is 4,4,4 cannot
    separate anything no matter what threshold is applied afterwards, and that
    is invisible in the metrics until alpha collapses at the very end. Printing
    it here surfaces it after the FIRST system rather than after the whole run.
    """
    from collections import Counter
    import statistics as st

    path = data_dir("judgments") / f"{system_id}.jsonl"
    if not path.exists():
        return
    rows = list(JsonlStore(path, key="key").read())
    if not rows:
        return
    print(f"\n  rating distribution — {system_id} ({len(rows)} points)")
    print(f"    {'judge':26s} {'1':>4s} {'2':>4s} {'3':>4s} {'4':>4s} {'5':>4s} "
          f"{'none':>5s} {'mean':>6s}")
    for m in models:
        vals = [r["ratings"].get(m) for r in rows]
        got = [v for v in vals if v is not None]
        c = Counter(got)
        print(f"    {m:26s} " + " ".join(f"{c.get(k, 0):>4d}" for k in range(1, 6))
              + f" {len(vals) - len(got):>5d} {(st.mean(got) if got else 0):>6.2f}")
    spread = Counter(tuple(sorted(v for v in r["ratings"].values() if v is not None))
                     for r in rows)
    top, n = spread.most_common(1)[0]
    if n / len(rows) > 0.35:
        print(f"    ! {n}/{len(rows)} points share the same triple {top} — the panel "
              f"is not discriminating; metrics 4/5 will not separate systems")


def load_ratings(system_id: str) -> dict[str, dict[str, int | None]]:
    """(paper_id, point_id) -> {judge_model: raw rating}."""
    path = data_dir("judgments") / f"{system_id}.jsonl"
    if not path.exists():
        return {}
    return {f"{r['paper_id']}::{r['point_id']}": r["ratings"]
            for r in JsonlStore(path, key="key").read()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", action="append")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    systems = list(args.system or [])
    if args.all:
        systems += [s for s in SYSTEMS
                    if (data_dir("points") / f"{s}.jsonl").exists()]
    if not systems:
        ap.error("pick --system or --all")

    models = panel_models()
    print(f"validity panel: {', '.join(models)}")
    print(f"taus reported : {load_config()['judges']['tau_values']} "
          f"(derived from stored raw ratings, no re-judging)")
    for s in dict.fromkeys(systems):
        run_system(s, args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
