#!/usr/bin/env python
"""Run the full review + comparison end to end, logging every step.

    ./run_pilot.py --limit 1          # one paper, live output — start here
    ./run_pilot.py --limit 4          # four papers in parallel
    ./run_pilot.py                    # every frozen paper
    ./run_pilot.py --mode speed       # 15 benchmark papers instead of 25
    ./run_pilot.py --resume RUN_ID    # reuse a run id AND skip finished papers

FRESH BY DEFAULT: any previously generated review for the selected papers is
discarded first, so a run never mixes generations. Pass --resume to keep them.

With one paper (or --workers 1, or --stream) the pipeline's output streams live
to the terminal, which is what you want for diagnosing a single run. With more,
papers go CONCURRENTLY — wall clock is roughly the slowest paper rather than the
sum — and each paper's output is captured to its own file so threads do not
interleave, with a heartbeat line showing what is in flight.

EVERY output line is stamped [mm:ss.ss] with elapsed time, so a stage that is
working is distinguishable from one that has hung. Progress events are streamed
live as the pipeline emits them — the same events that drive the product's UI:

    [00:12.41]   . benchmark_fetch: Pass 1: searching in ICLR...
    [00:31.08]   + FOUND  Denoising Diffusion Probabilistic Models  (NeurIPS, 2020, 15234 cit)
    [01:02.77]   > AGENT  novelty start
    [01:44.10]   ~ novelty: streaming (5 chunks)
    [02:20.55]   > AGENT  novelty done - 6 findings
    [03:05.19]   > META   verdict=minor_revision overall=3.2

A per-stage timing table is printed when each paper finishes, so it is obvious
where the wall clock went.

Everything lands under runs/<RUN_ID>/ :

    RUN.log                          orchestrator transcript
    SUMMARY.md                       the comparison, written at the end
    papers/<paper_id>/
      00_paper.json                  title, outcome, human ratings
      multiagent_console.log         EVERY line the pipeline printed: each
                                     OpenAlex query, what it retrieved, which
                                     candidates the LLM filter kept, retries
      multiagent_transcript.log      ReviewLogger detail: each agent's system +
                                     user prompt, each raw response, findings,
                                     meta prompt/response, token summary
      multiagent_result.json         findings / strengths / scores / meta
      multiagent_review.md           serialized prose (what the extractor sees)
      multiagent_usage.json          per-call tokens by stage
      singleagent_prompt.txt         the exact prompt, verbatim
      singleagent_response_raw.txt   the raw completion
      singleagent_transcript.log     both, with a header
      singleagent_review.md
      human_reviews.md               the real ICLR reviews
    logs/decompose/<source>.log      EVERY extraction: the review text given to
                                     the extractor, the full prompt, the raw
                                     model response, and the parsed points
    logs/match/<pair>.log            EVERY match: both point sets, the full
                                     prompt, the raw response, and each pair's
                                     keep/drop decision with its reason
    logs/judge/<point>.log           EVERY validity judgement: the point, the
                                     three judges' raw responses, their 1-5
                                     ratings (stored unthresholded)
    results/                         points, matches, judgments, metrics, tables

At the end, `src.collate` folds all of it into machine-readable form:

    RESULTS.json                     run config, per-paper summary, and means
                                     across papers — the file to average over
    papers/<paper_id>/metadata.json  paper identity: id, name, topic, venue,
                                     outcome, keywords
    papers/<paper_id>/result.json    everything for this paper: metadata, human
                                     ratings, every system's scores/metrics/
                                     cost/timing, and the raw judge ratings
    papers/<paper_id>/logs/<stage>/  this paper's decompose/match/judge
                                     transcripts, copied in so the folder is
                                     self-contained

NOTHING IS TRUNCATED anywhere in the data path — not the paper, not reference
abstracts, not review bodies, not the transcripts. `python -m src.audit_truncation`
enforces this and both the selftest and every run fail loudly if it regresses.

Both systems get the WHOLE paper (config data.paper_token_budget: null), so the
only difference between them is architecture.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent
PY = str(REPO / ".venv" / "bin" / "python")


def runs_root() -> Path:
    """Where run directories live.

    Overridable via PILOT_RUNS_ROOT so the selftest drills — which invoke this
    module's real main() — cannot write fixture papers into real runs. They did:
    a `P000` folder from the synthetic fixture appeared in three run dirs,
    because the sandbox guard covers config `paths.data` and this path ignored
    it entirely.
    """
    return Path(os.environ.get("PILOT_RUNS_ROOT") or (REPO / "runs"))
sys.path.insert(0, str(REPO))

_MAIN = threading.current_thread()


class ThreadRoutedStdout:
    """Send each worker thread's prints to its own buffer.

    The vendored pipeline prints heavily to stdout. With papers running
    concurrently those lines would interleave into noise, and
    contextlib.redirect_stdout is process-global so it cannot separate them.
    Routing by thread keeps every paper's console output intact and complete.
    """

    def __init__(self, main_stream):
        self.main = main_stream
        self.buffers: dict[int, io.StringIO] = {}

    def register(self, buf: io.StringIO) -> None:
        self.buffers[threading.get_ident()] = buf

    def unregister(self) -> None:
        self.buffers.pop(threading.get_ident(), None)

    def write(self, s):
        buf = self.buffers.get(threading.get_ident())
        if buf is not None:
            buf.write(s)
        else:
            self.main.write(s)
            self.main.flush()

    def flush(self):
        self.main.flush()


class Tee:
    """Mirror to the run log, and stamp every line with elapsed time.

    The pipeline logs with bare print(), so without a stamp there is no way to
    tell a stage that is working from one that has hung — which is exactly the
    question when a review runs long.
    """

    def __init__(self, path: Path, t0: float | None = None):
        self.term = sys.__stdout__
        self.fh = path.open("a", buffering=1)
        self.t0 = t0 if t0 is not None else time.monotonic()
        self._at_line_start = True

    def _stamp(self) -> str:
        el = time.monotonic() - self.t0
        return f"[{int(el // 60):02d}:{el % 60:05.2f}] "

    def write(self, s):
        if not s:
            return
        out = []
        for ch in s.splitlines(keepends=True):
            if self._at_line_start and ch.strip():
                out.append(self._stamp())
            out.append(ch)
            self._at_line_start = ch.endswith("\n")
        text = "".join(out)
        self.term.write(text)
        self.term.flush()
        self.fh.write(text)

    def flush(self):
        self.term.flush()
        self.fh.flush()


def make_event_printer(paper_id: str = ""):
    """Render pipeline events live, the way the product's UI consumes them.

    Without this the long stages look frozen: the pipeline's own print() calls
    are coarse (one before a 90s LLM call, one after), while the fine-grained
    progress the UI shows travels as events.
    """
    tag = f"{paper_id[:10]} " if paper_id else ""
    seen_reasoning: dict[str, int] = {}

    def emit(ev: dict) -> None:
        t = ev.get("type", "")
        msg = (ev.get("message") or "").strip()
        if t == "agent_reasoning":
            # Token stream: one dot per chunk, so it is visibly alive without
            # dumping the model's entire draft into the terminal.
            a = ev.get("agent", "?")
            n = seen_reasoning.get(a, 0) + 1
            seen_reasoning[a] = n
            if n % 5 == 0:
                print(f"  ~{tag}{a}: streaming ({n} chunks)", flush=True)
            return
        if t == "benchmark_paper":
            print(f"  +{tag}FOUND  {ev.get('title', '')[:74]}"
                  f"  ({ev.get('venue', '')[:26]}, {ev.get('year', '?')}, "
                  f"{ev.get('citations', 0)} cit)", flush=True)
            return
        if t in ("agent_start", "agent_done"):
            a = ev.get("agent", "?")
            extra = (f" — {ev.get('finding_count')} findings" if t == "agent_done" else "")
            print(f"  >{tag}AGENT  {a} {t.split('_')[1]}{extra}", flush=True)
            return
        if t == "meta_done":
            print(f"  >{tag}META   verdict={ev.get('verdict')} overall={ev.get('overall')}",
                  flush=True)
            return
        if msg:
            print(f"  .{tag}{ev.get('stage', t)}: {msg[:96]}", flush=True)

    return emit


def step(msg):
    print(f"\n{'=' * 78}\n> {msg}\n{'=' * 78}", flush=True)


def _clear(papers: list[dict], stores: list) -> int:
    """Drop the selected papers' rows so a fresh run cannot mix generations.

    Rewrites each JSONL without those paper_ids rather than deleting the file,
    so papers outside this run's selection keep their existing work.

    `_seen` is rebuilt on the store's OWN key. Rebuilding it from `paper_id`
    (as this used to) leaves `has()` answering about the wrong field, so a
    store keyed by `source_id` or `pair_id` reports everything as missing —
    or, worse, as present.
    """
    ids = {p["paper_id"] for p in papers}
    dropped = 0
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for store in stores:
        if not store.path.exists():
            continue
        rows = store.all()
        kept = [r for r in rows if r.get("paper_id") not in ids]
        gone = [r for r in rows if r.get("paper_id") in ids]
        if gone:
            # Reviews cost real money and real time. Copy anything being dropped
            # into an archive first, so a mistaken fresh run is recoverable
            # instead of terminal. Nothing reads this directory; it exists only
            # so the data is not gone.
            arch = store.path.parent.parent / "_cleared" / stamp
            arch.mkdir(parents=True, exist_ok=True)
            with (arch / store.path.name).open("a") as fh:
                for r in gone:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        dropped += len(gone)
        with store.path.open("w") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        store._seen = {str(r.get(store.key)) for r in kept}
    return dropped


def downstream_stores():
    """Every artifact derived from a generated review, for the papers being re-run.

    Regenerating a review WITHOUT clearing these is silent corruption: each of
    these stages is keyed by (paper, system) and skips work it has already done,
    so `decompose` reports "1 done, 0 to extract" and the metrics go on
    describing the PREVIOUS review while a freshly generated one sits unused in
    reviews_generated. Nothing errors, and every number is wrong.

    Human points are NOT cleared — the human reviews did not change, and
    re-extracting them would burn calls and shift the comparison baseline
    underneath a re-run.
    """
    from src.common import JsonlStore, data_dir
    from src.generate import SYSTEMS

    stores = []
    for sid in SYSTEMS:
        stores.append(JsonlStore(data_dir("points") / f"{sid}.jsonl", key="source_id"))
        stores.append(JsonlStore(data_dir("matches") / f"{sid}.jsonl", key="pair_id"))
        stores.append(JsonlStore(data_dir("matches") / f"SHUFFLE-{sid}.jsonl", key="pair_id"))
        stores.append(JsonlStore(data_dir("judgments") / f"{sid}.jsonl", key="key"))
    return [s for s in stores if s.path.exists()]


def check_artifacts(run_dir: Path, papers: list[dict],
                    tags: tuple = ("",)) -> list[str]:
    """Verify every file a reviewer would need to audit the run actually exists.

    A missing transcript is invisible until someone goes looking for it weeks
    later, so the run states plainly whether its own evidence is complete.
    """
    expected = ["00_paper.json", "human_reviews.md",
                "singleagent_prompt.txt", "singleagent_response_raw.txt",
                "singleagent_transcript.log", "singleagent_review.md"]
    for tag in tags:
        expected += [f"multiagent{tag}_result.json", f"multiagent{tag}_usage.json",
                     f"multiagent{tag}_review.md", f"multiagent{tag}_transcript.log"]
    missing = []
    if not (run_dir / "RUN.log").exists():
        missing.append("RUN.log")
    for p in papers:
        pdir = run_dir / "papers" / p["paper_id"]
        for name in expected:
            if not (pdir / name).exists():
                missing.append(f"papers/{p['paper_id']}/{name}")
    return missing


def run_stage(label: str, args: list[str], log_root: Path | None = None,
              quiet: bool = False) -> bool:
    """Run one analysis stage as a subprocess.

    `quiet` captures its output instead of streaming it — used for the
    per-paper incremental passes, which would otherwise repeat the full tables
    after every paper. Output is still printed when the stage FAILS, because a
    silent failure mid-run is exactly what must not happen.
    """
    if not quiet:
        print(f"\n$ python -m {' '.join(args)}", flush=True)
    t0 = time.monotonic()
    env = dict(os.environ)
    if log_root:
        # Subprocess stages write their transcripts into this run's directory
        # rather than a shared one, so a run's evidence stays self-contained.
        env["PILOT_LOG_ROOT"] = str(log_root)
    p = subprocess.run([PY, "-u", "-m", *args], cwd=REPO, env=env,
                       capture_output=quiet, text=True)
    ok = p.returncode == 0
    if quiet and not ok:
        print(f"\n  ! {label} FAILED — output follows:", flush=True)
        print((p.stdout or "") + (p.stderr or ""), flush=True)
    if not quiet or not ok:
        print(f"  [{'ok' if ok else 'FAILED'}] {label} in {time.monotonic() - t0:.0f}s",
              flush=True)
    return ok


def analyse(run_dir: Path, cfg: dict, quiet: bool, label: str) -> None:
    """Every stage downstream of generation, over whatever has been generated.

    Safe to call repeatedly: decompose, match and judge are keyed by
    (paper, system, item) and skip work already done, so running this after each
    paper costs one subprocess round-trip rather than redoing any LLM calls. It
    is what makes an interrupted run leave complete results for the papers that
    finished, instead of raw transcripts and nothing else.
    """
    if quiet:
        print(f"\n  -- analysing {label} --", flush=True)
    else:
        step("DECOMPOSE — one frozen extractor over human + both systems")
    log_root = run_dir / "logs"
    run_stage("decompose human", log_root=log_root, args=["src.decompose", "--human"], quiet=quiet)
    run_stage("decompose systems", log_root=log_root, args=["src.decompose", "--all"], quiet=quiet)
    if not quiet:
        step("MATCH — threshold 7, one-to-one, + human-vs-human ceiling")
    run_stage("match", log_root=log_root, args=["src.match", "--all"], quiet=quiet)
    if not quiet:
        step("JUDGE — 3-model validity panel, raw 1-5 ratings")
        print(f"  panel: {', '.join(cfg['judges']['models'])}")
        print(f"  ratings are stored raw; metrics 4 and 5 are reported at "
              f"tau = {cfg['judges']['tau_values']} from this ONE round of calls")
    run_stage("judge", log_root=log_root, args=["src.judge", "--all"], quiet=quiet)
    if not quiet:
        step("METRICS / CONTROLS / STATS / TABLES")
    run_stage("metrics", log_root=log_root, args=["src.metrics"], quiet=quiet)
    run_stage("controls", log_root=log_root,
              args=["src.controls", "--shuffle", "--self-hit"], quiet=quiet)
    run_stage("stats", log_root=log_root, args=["src.stats"], quiet=quiet)
    run_stage("cost", log_root=log_root, args=["src.cost", "--by-stage"], quiet=quiet)
    run_stage("tables", log_root=log_root, args=["src.tables"], quiet=quiet)
    if (REPO / "results" / "tables").exists():
        shutil.copytree(REPO / "results" / "tables", run_dir / "results",
                        dirs_exist_ok=True)
    if not quiet:
        step("COLLATE — one JSON per paper, plus a run index for averaging")
    run_stage("collate", log_root=log_root,
              args=["src.collate", "--run", str(run_dir)], quiet=quiet)
    if quiet:
        print("  -- results on disk for every completed paper --", flush=True)


# ── one paper, both systems ─────────────────────────────────────────────────

def review_one(paper: dict, pdir: Path, cfg: dict,
               router: "ThreadRoutedStdout | None", state: dict,
               arms: tuple = ("S-MA-allDS",), done: set | None = None) -> dict:
    """One paper, both systems. Returns a record; never raises.

    router=None streams the pipeline's output straight to the terminal (used
    when papers run one at a time); otherwise output is captured per paper so
    concurrent workers do not interleave.
    """
    from src import baselines
    from src.common import data_dir, write_json
    from src.generate import AGENT_CONTEXT_ARM, _META_PROMPT, _THRESHOLD
    from src.sagitra_runner import review_paper

    pid = paper["paper_id"]
    # Systems this paper already has a stored review for. A paper is only in
    # `todo` when SOMETHING is missing, so on resume it is normal for part of it
    # to be finished — re-running those would spend twice and append a duplicate
    # row that the metrics would then read in place of the real one.
    done = done or set()
    buf = io.StringIO()
    if router is not None:
        router.register(buf)
    out: dict = {"paper_id": pid, "sa": None, "ma": {}, "errors": []}
    try:
        pdir.mkdir(parents=True, exist_ok=True)
        write_json(pdir / "00_paper.json", {
            k: paper.get(k) for k in
            ("paper_id", "title", "outcome", "venue_string", "avg_human_score",
             "n_human_reviews", "forum_url", "year")})
        (pdir / "human_reviews.md").write_text(
            f"# Human reviews — {paper['title']}\n\n" + "\n\n---\n\n".join(
                f"## Reviewer {r['reviewer_index']} — rating {r['numeric_rating']}, "
                f"confidence {r.get('confidence')}\n\n{r['review_text']}"
                for r in paper["human_reviews"]))

        # single-agent
        if "S-SA-Liang-DS" in done:
            print(f"  = {pid}: single-agent already generated — skipping",
                  flush=True)
        else:
            state[pid] = "single-agent"
            try:
                t0 = time.monotonic()
                br = baselines.generate(paper, "S-SA-Liang-DS",
                                        cfg["generators"]["sa_ds_model"],
                                        data_dir("pdfs"), log_dir=pdir)
                (pdir / "singleagent_review.md").write_text(br.review_text)
                out["sa"] = {
                    "paper_id": br.paper_id, "system_id": br.system_id, "model": br.model,
                    "review_text": br.review_text,
                    "predicted_decision": br.iclr_decision,
                    "predicted_score": br.iclr_rating, "confidence": br.confidence,
                    "usage": br.usage, "input_chars": br.input_chars,
                    "scoring_source": br.scoring_source,
                    "truncated": br.truncated,
                    "input_tokens_paper": br.input_tokens_paper,
                    "paper_token_budget": br.paper_token_budget,
                    "prompt_sha": br.prompt_sha,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                }
            except Exception as e:  # noqa: BLE001
                traceback.print_exc(limit=2)
                out["errors"].append(("single-agent", str(e)))

        # multi-agent — one pass per ablation arm
        for sid in arms:
            if sid in done:
                print(f"  = {pid}: {sid} already generated — skipping", flush=True)
                continue
            mode = AGENT_CONTEXT_ARM[sid]
            tag = "" if mode == "digest" else "_noctx"
            state[pid] = f"multi-agent[{mode}]"
            try:
                res = review_paper(pid, data_dir("pdfs") / f"{pid}.pdf", paper["title"],
                                   agent_context=mode,
                                   event_hook=make_event_printer(
                                       f"{pid}:{mode[:3]}" if router is not None else ""))
                write_json(pdir / f"multiagent{tag}_result.json", res.raw)
                write_json(pdir / f"multiagent{tag}_usage.json", res.usage)
                (pdir / f"multiagent{tag}_review.md").write_text(res.review_text)
                if res.log_path and Path(res.log_path).exists():
                    shutil.copy(res.log_path, pdir / f"multiagent{tag}_transcript.log")
                out["ma"][sid] = {
                    "paper_id": pid, "system_id": sid, "model": "multi-agent",
                    "review_text": res.review_text,
                    "predicted_decision": res.iclr_decision,
                    "predicted_score": res.iclr_rating,
                    # ── the two 1-10 scores, both from `1 + (s - 1) * 9/4` ─────
                    # `predicted_*` is the direct 1-10 ask, which exists only
                    # under meta_prompt: "iclr". These two always exist because
                    # they rescale numbers the product produces anyway.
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
                    # The ablation arm, read back off the pipeline rather than
                    # from the loop variable, so a mis-wired switch shows up as
                    # a mismatch instead of being relabelled correctly.
                    "agent_context": res.agent_context,
                    "verdict": res.verdict, "overall_5": res.overall_5,
                    "usage": res.usage.get("calls", []),
                    "usage_summary": res.usage.get("summary"),
                    "usage_by_source": res.usage.get("by_source"),
                    "benchmarks": res.raw.get("benchmarks", []),
                    "elapsed_s": round(res.elapsed_s, 1),
                    "stage_timings": res.stage_timings,
                    "raw": res.raw,
                }
                if res.agent_context != mode:
                    out["errors"].append(
                        (sid, f"arm mismatch: asked for {mode!r}, pipeline ran "
                              f"{res.agent_context!r}"))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc(limit=3)
                out["errors"].append((f"multi-agent[{mode}]", str(e)))
    finally:
        state[pid] = "done"
        if router is not None:
            (pdir / "multiagent_console.log").write_text(buf.getvalue())
            router.unregister()
    return out


def heartbeat(state: dict, stop: threading.Event, t0: float) -> None:
    """Periodic one-liner so a long run never looks hung."""
    while not stop.wait(20):
        live = {p: s for p, s in state.items() if s != "done"}
        if live:
            mins = (time.monotonic() - t0) / 60
            inflight = ", ".join(f"{p}:{s}" for p, s in sorted(live.items()))
            print(f"    [{mins:5.1f} min] in flight -> {inflight}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4,
                    help="papers reviewed concurrently (default 4)")
    ap.add_argument("--mode", choices=["speed", "depth"],
                    help="override review depth: speed=15 benchmark papers, depth=25")
    ap.add_argument("--resume", nargs="?", const="LATEST", metavar="RUN_ID",
                    help="continue a run: keep everything already generated and "
                         "review only what is missing. Bare --resume picks the "
                         "most recent run directory.")
    ap.add_argument("--arm", action="append",
                    help="which multi-agent arm(s) to run: S-MA-allDS (with "
                         "retrieval context) and/or S-MA-noCtx (ablation). "
                         "Default: both, so the pair is generated together.")
    ap.add_argument("--skip-analysis", action="store_true",
                    help="generate reviews only; run `python -m src.collate` later")
    ap.add_argument("--no-analyze-each", action="store_true",
                    help="only analyse once at the end. Faster, but an interrupt "
                         "then leaves raw transcripts with no metrics or JSON "
                         "until you re-run with --resume.")
    ap.add_argument("--stream", action="store_true",
                    help="stream pipeline output live instead of capturing per paper "
                         "(automatic when only one paper runs at a time)")
    args = ap.parse_args()

    if args.resume == "LATEST":
        prior = sorted(runs_root().glob("*/"), key=lambda d: d.name)
        if not prior:
            ap.error("--resume: no existing run directory to continue")
        args.resume = prior[-1].name
        print(f"  resuming the most recent run: {args.resume}")
    run_id = args.resume or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = runs_root() / run_id
    analyze_each = not args.no_analyze_each
    (run_dir / "papers").mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(run_dir / "RUN.log")

    from src.common import JsonlStore, data_dir, load_config, load_papers

    cfg = load_config()
    if args.mode:
        cfg["sagitra"]["mode"] = args.mode
    papers = load_papers()
    if args.limit:
        papers = papers[:args.limit]

    from src.generate import AGENT_CONTEXT_ARM
    arms = tuple(args.arm) if args.arm else ("S-MA-allDS", "S-MA-noCtx")
    unknown = [a for a in arms if a not in AGENT_CONTEXT_ARM]
    if unknown:
        ap.error(f"unknown arm(s) {unknown}; choose from {list(AGENT_CONTEXT_ARM)}")

    ma_stores = {sid: JsonlStore(data_dir("reviews_generated") / f"{sid}.jsonl",
                                 key="paper_id") for sid in arms}
    sa_store = JsonlStore(data_dir("reviews_generated") / "S-SA-Liang-DS.jsonl", key="paper_id")
    if args.resume:
        todo = [p for p in papers
                if not (sa_store.has(p["paper_id"])
                        and all(st.has(p["paper_id"]) for st in ma_stores.values()))]
    else:
        # Default is a clean run: a stale record from an earlier attempt would
        # silently mix generations, so drop the selected papers' rows first —
        # AND everything derived from them. Clearing only the review leaves
        # decompose/match/judge reporting "0 to do" and every metric describing
        # the review that was just thrown away.
        todo = papers
        dropped = _clear(papers, [*ma_stores.values(), sa_store])
        derived = _clear(papers, downstream_stores())
        if dropped or derived:
            print("  archived a copy under data/_cleared/ first")
            print(f"  cleared {dropped} previously generated review(s) and "
                  f"{derived} derived row(s) — points, matches and judgements are "
                  f"invalidated with the review they came from")
            print("  (pass --resume <id> to keep them instead)")

    budget = cfg["data"]["paper_token_budget"]
    eff_workers = min(args.workers, max(1, len(todo)))
    step(f"RUN {run_id}")
    print(f"papers       : {len(papers)} ({len(todo)} to review"
          + (", rest already generated" if args.resume and len(todo) < len(papers) else "")
          + ")")
    print(f"workers      : {eff_workers}"
          + (" (serial, streaming live)" if eff_workers == 1 else " papers in parallel"))
    print(f"multi-agent  : {', '.join(arms)} — every stage on {cfg['vendor']['agent_model']}")
    for sid in arms:
        mode = AGENT_CONTEXT_ARM[sid]
        print(f"   {sid:14s} agent context = {mode}"
              + ("  (shipped: retrieve -> digest -> CONTEXT + citation rules)"
                 if mode == "digest" else
                 "  (ABLATION: no retrieval, no digest, no CONTEXT, no citation rules)"))
    print(f"single-agent : S-SA-Liang-DS — {cfg['generators']['sa_ds_model']}, Liang prompt")
    print(f"paper sent   : {'WHOLE PAPER to both (no truncation)' if budget is None else f'{budget} tokens'}")
    print(f"mode         : {cfg['sagitra']['mode']} "
          f"(target {cfg['vendor']['review_benchmark_' + cfg['sagitra']['mode']]} benchmark papers)")
    print(f"output       : {run_dir}")
    print("on interrupt : " + ("results are written after EVERY paper, so Ctrl-C "
                                "keeps complete results for finished papers"
                                if analyze_each else
                                "analysis runs only at the end (--no-analyze-each)"))
    print(f"               resume with:  ./run_pilot.py --resume {run_id}")
    for p in papers:
        print(f"   - [{p['outcome']:6s}] {p['paper_id']}  human avg {p['avg_human_score']}"
              f"  {p['title'][:56]}")

    t_start = time.monotonic()
    results: list[dict] = []
    interrupted = False
    done_ids: list[str] = []

    all_stores = {"S-SA-Liang-DS": sa_store, **ma_stores}

    def already_done(pid: str) -> set:
        return {sid for sid, st in all_stores.items() if st.has(pid)}

    def keep(i, p, r):
        """Persist one finished paper immediately.

        Called the moment a paper returns, not at the end of the run: an
        interrupt after paper 3 must leave papers 1-3 fully analysed, so every
        write that makes a paper "done" happens here.
        """
        results.append(r)
        pid = p["paper_id"]
        # `has()` again rather than trusting the skip above: a duplicate row
        # would be read by the metrics INSTEAD of the real one (first match
        # wins) and double-counted by the cost table. Cheap insurance.
        if r["sa"] and not sa_store.has(pid):
            sa_store.append(r["sa"])
        for sid, rec in r["ma"].items():
            if not ma_stores[sid].has(pid):
                ma_stores[sid].append(rec)
        done_ids.append(pid)
        report_paper(i, len(todo), p, r, cfg)
        if analyze_each:
            analyse(run_dir, cfg, quiet=True,
                    label=f"after {len(done_ids)}/{len(todo)} papers")

    workers = min(args.workers, max(1, len(todo)))
    stream = args.stream or workers == 1
    try:
        if todo and stream:
            # One paper at a time: show the pipeline's own output live, which is
            # what makes a single-paper diagnostic run useful.
            print(f"\nreviewing {len(todo)} paper(s) serially, streaming live output ...",
                  flush=True)
            for i, p in enumerate(todo, 1):
                r = review_one(p, run_dir / "papers" / p["paper_id"], cfg, None, {},
                               arms, already_done(p["paper_id"]))
                keep(i, p, r)
        elif todo:
            router = ThreadRoutedStdout(sys.stdout)
            real_stdout = sys.stdout
            sys.stdout = router
            state: dict[str, str] = {}
            stop = threading.Event()
            hb = threading.Thread(target=heartbeat, args=(state, stop, t_start), daemon=True)
            hb.start()
            try:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {pool.submit(review_one, p, run_dir / "papers" / p["paper_id"],
                                        cfg, router, state, arms,
                                        already_done(p["paper_id"])): p for p in todo}
                    print(f"\nreviewing {len(todo)} papers with {workers} workers ...",
                          flush=True)
                    try:
                        for i, fut in enumerate(as_completed(futs), 1):
                            keep(i, futs[fut], fut.result())
                    except KeyboardInterrupt:
                        # Papers already in flight cannot be cancelled mid-LLM-call,
                        # but queued ones can — otherwise the pool's shutdown would
                        # sit through every remaining paper before the interrupt
                        # took effect.
                        for f in futs:
                            f.cancel()
                        raise
            finally:
                stop.set()
                sys.stdout = real_stdout
    except KeyboardInterrupt:
        interrupted = True
        print(f"\n\n{'!' * 78}")
        print(f"INTERRUPTED after {len(done_ids)}/{len(todo)} paper(s): "
              f"{', '.join(done_ids) or 'none finished'}")
        print("Finishing analysis on what completed — nothing already generated "
              "is discarded.")
        print("!" * 78, flush=True)

    if interrupted and not done_ids:
        print("\n  no paper finished — skipping analysis (there is nothing to "
              "analyse). Re-run with --resume to continue.")
    elif not args.skip_analysis:
        # A second Ctrl-C during analysis should exit cleanly, not unwind through
        # subprocess and threading internals. The per-paper passes already wrote
        # results for every finished paper, so stopping here loses nothing.
        try:
            analyse(run_dir, cfg, quiet=False, label="final")
        except KeyboardInterrupt:
            interrupted = True
            print("\n  ! analysis interrupted — per-paper results written during "
                  "the run are still on disk.")
            print(f"    Finish it later with:  python -m src.collate --run {run_dir}")

    step("ARTIFACT CHECK")
    from src.audit_truncation import audit as _trunc_audit
    trunc = _trunc_audit()
    if trunc:
        print(f"  ! {len(trunc)} TRUNCATION(S) in the data path — this run's numbers")
        print("    were produced with content being cut:")
        for path, line, code in trunc[:8]:
            print(f"      {path}:{line}  {code[:76]}")
    else:
        print("  truncation audit: clean (no content cut anywhere)")

    # Contamination gate. Checked by OpenReview forum id, which is independent
    # of the title matching that blocks self-retrieval during the run — so this
    # can actually catch a leak rather than agreeing with the blocker.
    try:
        from src.controls import self_hit_audit
        audit = self_hit_audit()
        leaks = [(sid, lk) for sid, r in audit.items() for lk in r["leaks"]]
        if leaks:
            print(f"  ! CONTAMINATION: {len(leaks)} benchmark(s) ARE the paper under "
                  f"review — self-retrieval blocking failed:")
            for sid, lk in leaks:
                print(f"      {sid} {lk['paper_id']} [{lk['caught_by']}] "
                      f"{lk['title'][:60]!r}")
            print("    Treat the affected reviews as contaminated, not as results.")
        elif audit:
            n = sum(r["n_reviews"] for r in audit.values())
            print(f"  self-retrieval: clean across {n} review(s) "
                  f"(checked by OpenReview forum id)")
    except Exception as e:  # noqa: BLE001
        print(f"  ! self-retrieval audit could not run: {e}")

    for stage in ("decompose", "match"):
        d = run_dir / "logs" / stage
        n = len(list(d.glob("*.log"))) if d.exists() else 0
        print(f"  {stage} transcripts: {n}")

    tags = tuple("" if AGENT_CONTEXT_ARM[a] == "digest" else "_noctx" for a in arms)
    # After an interrupt, only the papers that actually finished are expected
    # to have artefacts; flagging the rest would bury the real signal in noise.
    checked = [p for p in papers if p["paper_id"] in done_ids] if interrupted else papers
    missing = check_artifacts(run_dir, checked, tags)
    if missing:
        print(f"  ! {len(missing)} expected file(s) missing — the run log is not complete:")
        for m in missing[:12]:
            print(f"      {m}")
    else:
        print("  all per-paper artifacts present")

    step("SUMMARY")
    write_summary(run_dir, papers, results, cfg)
    print((run_dir / "SUMMARY.md").read_text())

    fails = [(r["paper_id"], w, e) for r in results for w, e in r["errors"]]
    if fails:
        print(f"\n! {len(fails)} failure(s):")
        for pid, w, e in fails:
            print(f"    {pid} [{w}]: {e[:160]}")
        print(f"  Re-run with --resume {run_id} to retry only what is missing.")

    if interrupted:
        left = [p["paper_id"] for p in papers if p["paper_id"] not in done_ids]
        print(f"\n{'!' * 78}")
        print(f"RUN INTERRUPTED — {len(done_ids)}/{len(papers)} paper(s) complete "
              f"and fully analysed.")
        if left:
            print(f"Not yet reviewed: {', '.join(left)}")
        print(f"Continue with:  ./run_pilot.py --resume {run_id}")
        print("  (that keeps every finished paper and reviews only what is missing;")
        print("   running WITHOUT --resume starts fresh and discards them)")
        print("!" * 78)

    print(f"\nSaved under: {run_dir}")
    print(f"Wall clock : {(time.monotonic() - t_start)/60:.1f} min")
    sa_t = [r["sa"]["elapsed_s"] for r in results if r.get("sa")]
    for sid in arms:
        t = [r["ma"][sid]["elapsed_s"] for r in results if sid in r.get("ma", {})]
        if t:
            print(f"Per paper  : {sid:14s} {min(t):.0f}-{max(t):.0f}s "
                  f"(median {sorted(t)[len(t)//2]:.0f}s)")
    if sa_t:
        print(f"Per paper  : {'S-SA-Liang-DS':14s} {min(sa_t):.0f}-{max(sa_t):.0f}s")
    return 1 if (fails or interrupted) else 0


def report_paper(i, n, paper, r, cfg) -> None:
    pid = paper["paper_id"]
    print(f"\n[{i}/{n}] {pid}  [{paper['outcome']}]  human avg {paper['avg_human_score']} "
          f"({[x['numeric_rating'] for x in paper['human_reviews']]})")
    print(f"        {paper['title'][:70]}")
    if r["sa"]:
        s, u = r["sa"], r["sa"]["usage"][0]
        note = ""
        if s.get("scoring_source") == "followup":
            note = "  (rating from a follow-up call)"
        elif not s.get("predicted_score"):
            note = "  ! NO RATING — this paper cannot enter metrics 7-8"
        if s.get("truncated"):
            note += "  ! review TRUNCATED at max_tokens"
        print(f"   SA   rating={s['predicted_score']} decision={s['predicted_decision']} "
              f"| paper {s['input_tokens_paper']:,} tok "
              f"| in={u['input_tokens']:,} out={u['output_tokens']:,} "
              f"| {s['elapsed_s']:.0f}s{note}")
    for sid, m in r["ma"].items():
        summ, by_src = m["usage_summary"] or {}, m["usage_by_source"] or {}
        def _s(v):
            return f"{v:.2f}" if isinstance(v, (int, float)) else "—"
        arm = m.get("agent_context", "digest")
        print(f"   {sid}  [context={arm}]")
        print(f"        overall={m['overall_5']}/5 verdict={m['verdict']}  "
              f"->  meta={_s(m.get('score_meta_scaled'))}/10 "
              f"({m.get('decision_meta') or '—'})  "
              f"agents={_s(m.get('score_agents_scaled'))}/10 "
              f"({m.get('decision_agents') or '—'})"
              + (f"  direct={m['predicted_score']}/10" if m.get("predicted_score") else ""))
        if m.get("agent_scores_5"):
            f5 = m["agent_scores_5"]
            print("        formula   : " + "  ".join(f"{k}={v}" for k, v in f5.items())
                  + f"  (mean {sum(f5.values())/len(f5):.2f}/5)")
        if m.get("agent_self_scores_5"):
            l5 = m["agent_self_scores_5"]
            print("        self-rated: " + "  ".join(f"{k}={v}" for k, v in l5.items())
                  + f"  (mean {sum(l5.values())/len(l5):.2f}/5)")
        print(f"        findings={len(m['raw'].get('findings', []))} "
              f"strengths={len(m['raw'].get('strengths', []))} "
              f"benchmarks={len(m['benchmarks'])} "
              f"| in={summ.get('prompt_tokens', 0):,} out={summ.get('completion_tokens', 0):,} "
              f"over {summ.get('calls', 0)} calls | {m['elapsed_s']:.0f}s total")

        # Where the wall clock actually went — the thing to look at when a
        # review takes longer than expected.
        timings = m.get("stage_timings") or []
        if timings:
            total = sum(d for _, d in timings) or 1.0
            print(f"        {'stage':18s} {'seconds':>9s}  {'share':>6s}")
            for st, d in sorted(timings, key=lambda x: -x[1]):
                if d < 0.05:
                    continue
                bar = "#" * max(1, int(28 * d / total))
                print(f"        {st:18s} {d:>9.1f}  {d/total*100:5.1f}%  {bar}")
        if by_src:
            print("        per-stage LLM tokens:")
            for src, d in sorted(by_src.items(),
                                 key=lambda kv: -(kv[1]["prompt"] + kv[1]["completion"])):
                print(f"          {src:24s} in={d['prompt']:>7,} out={d['completion']:>6,} "
                      f"calls={d['calls']}")
        zero = [s for s in ("novelty", "soundness", "rigor", "clarity")
                if by_src.get(s, {}).get("prompt", 0) == 0]
        if zero:
            print(f"        ! specialists reporting ZERO tokens: {zero}")
        fb = {s: d["calls"] for s, d in by_src.items() if s.endswith("_fallback")}
        if fb:
            print(f"        ! {sum(fb.values())} fallback retries (empty first response): {fb}")
        off = sorted({c.get("model") for c in m["usage"]} - {cfg["vendor"]["agent_model"], None})
        if off:
            print(f"        ! NON-DEEPSEEK model used: {off}")
    for w, e in r["errors"]:
        print(f"   !! {w} FAILED: {e[:160]}")


def write_summary(run_dir: Path, papers, results, cfg) -> None:
    from src.common import JsonlStore, data_dir, results_dir

    ma = {r["paper_id"]: r for r in
          JsonlStore(data_dir("reviews_generated") / "S-MA-allDS.jsonl", key="paper_id").read()}
    sa = {r["paper_id"]: r for r in
          JsonlStore(data_dir("reviews_generated") / "S-SA-Liang-DS.jsonl", key="paper_id").read()}

    L = [f"# Pilot run — {run_dir.name}", "",
         f"- Papers: **{len(papers)}** (ICLR {cfg['data']['iclr_year']})",
         f"- Multi-agent `S-MA-allDS`: every stage on `{cfg['vendor']['agent_model']}`",
         f"- Single-agent `S-SA-Liang-DS`: `{cfg['generators']['sa_ds_model']}`, Liang prompt",
         f"- Paper sent to both: "
         f"{'**whole paper, no truncation**' if cfg['data']['paper_token_budget'] is None else str(cfg['data']['paper_token_budget']) + ' tokens'}",
         "", "## Predicted vs human", "",
         "All scores on ICLR's 1-10 scale. MA meta = the product's 0-5 `overall` "
         "rescaled by `1 + (s-1) x 9/4`; MA agents = the four specialists averaged, "
         "then rescaled.", "",
         "| Paper | Outcome | Human avg | MA meta | MA agents | MA decision | SA rating | SA decision | MA findings | MA time |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for p in papers:
        pid = p["paper_id"]
        m, s = ma.get(pid, {}), sa.get(pid, {})
        def _n(v, p_=2):
            return f"{v:.{p_}f}" if isinstance(v, (int, float)) else "—"
        L.append(f"| `{pid}` | {p['outcome']} | {p['avg_human_score']:.2f} "
                 f"| {_n(m.get('score_meta_scaled'))} "
                 f"| {_n(m.get('score_agents_scaled'))} "
                 f"| {m.get('decision_meta', '—')} "
                 f"| {s.get('predicted_score', '—')} | {s.get('predicted_decision', '—')} "
                 f"| {len((m.get('raw') or {}).get('findings', []))} "
                 f"| {m.get('elapsed_s', '—')}s |")

    L += ["", "## Tokens per review", "",
          "| System | Papers | Input | Output | Total | LLM calls |", "|---|---|---|---|---|---|"]
    for sid, store in (("S-MA-allDS", ma), ("S-SA-Liang-DS", sa)):
        rows = [r for r in store.values() if r.get("usage")]
        if not rows:
            continue
        def tot(k1, k2):
            return sum(sum(c.get(k1, c.get(k2, 0)) for c in r["usage"]) for r in rows) / len(rows)
        i_, o_ = tot("input_tokens", "prompt_tokens"), tot("output_tokens", "completion_tokens")
        L.append(f"| {sid} | {len(rows)} | {i_:,.0f} | {o_:,.0f} | {i_+o_:,.0f} "
                 f"| {sum(len(r['usage']) for r in rows)/len(rows):.1f} |")

    mp = results_dir("tables") / "metrics_summary.json"
    if mp.exists():
        ms = json.loads(mp.read_text())
        taus = ms.get("taus", [])

        def f(v, p=3):
            return f"{v:.{p}f}" if isinstance(v, (int, float)) else "—"

        L += ["", "## Metrics 1-3 — overlap with human reviewers", "",
              "Same frozen extractor and matcher for both systems, threshold 7, "
              "one-to-one. Counted per human reviewer and averaged over that paper's "
              "reviewers; TP and FP on the system's list, FN on the human's.", "",
              "**Read `Points raised` beside precision.** Precision is "
              "`TP / points the system raised`, so a system that raises more distinct "
              "concerns is penalised even when it is right — that is exactly what "
              "metrics 4 and 5 exist to correct.", "",
              "| System | Papers | Points raised | Human points | 1 Precision | 2 Recall | 3 F1 |",
              "|---|---|---|---|---|---|---|"]
        ha = ms.get("human_agreement")
        if ha:
            L.append(f"| *Human reviewer (inter-reviewer agreement)* "
                     f"| {ha.get('n_papers', 0)} | {f(ha.get('mean_points'), 1)} | — "
                     f"| {f(ha.get('precision'))} | {f(ha.get('recall'))} "
                     f"| {f(ha.get('f1'))} |")
        for sid, s in ms.get("systems", {}).items():
            L.append(f"| {sid} | {s.get('n_papers', 0)} "
                     f"| {f(s.get('mean_system_points'), 1)} "
                     f"| {f(s.get('mean_human_points'), 1)} "
                     f"| {f(s.get('precision'))} | {f(s.get('recall'))} | {f(s.get('f1'))} |")

        if ha:
            L += ["", f"The first row is those same metrics with one human reviewer "
                      f"standing in for the system, leave-one-out over "
                      f"{ha.get('n_pairs', 0)} reviewer pairs. A reference level, not a "
                      f"bound — systems score above it by covering more than any single "
                      f"reviewer does. P = R there by construction, and agreement is not "
                      f"correctness."]

        if taus:
            L += ["", "## Metrics 4-5 — validity-adjusted", "",
                  "The judge panel rated every system point 1-5 for whether it is a real "
                  "flaw, independently of whether a human raised it. Ratings are stored "
                  f"raw, so all {len(taus)} thresholds below come from ONE round of "
                  "judging. If the ranking flips between thresholds, that is a fact "
                  "about the panel, not about the systems.", ""]
            head = "| System |" + "".join(
                f" 4 P_adj tau={t:g} | 5 Validity tau={t:g} |" for t in taus)
            L += [head, "|---|" + "---|" * (2 * len(taus))]
            for sid, s in ms.get("systems", {}).items():
                row = f"| {sid} |"
                for t in taus:
                    row += (f" {f(s.get(f'precision_adj@{t}'))} "
                            f"| {f(s.get(f'validity_rate@{t}'))} |")
                L.append(row)

        panel = ms.get("panel", {})
        L += ["", "## Metric 6 — judge agreement (describes the panel, not a system)", ""]
        if panel.get("alpha") is None:
            L.append(f"Not computed: {panel.get('note', 'no judged points')}.")
        else:
            L.append(f"Krippendorff's ordinal alpha = **{panel['alpha']:.3f}** over "
                     f"{panel['n_points']} judged points — {panel['interpretation']}. "
                     f"Judges: {', '.join(f'`{m}`' for m in panel.get('judges', []))}.")
            if not panel.get("trustworthy"):
                L += ["", "> **alpha < 0.67** — metrics 4 and 5 are not trustworthy "
                          "until the rubric is tightened or a judge replaced."]

        L += ["", "## Metrics 7-8 — decision layer", "",
              "Sagitra scores 1-5, ICLR scores 1-10, so scores are rescaled "
              "linearly with both ends anchored: "
              "`iclr = 1 + (sagitra - 1) x 9/4`.", "",
              "`meta` is the product's own 0-5 `overall` rescaled; `agents` is "
              "the four specialists averaged, then rescaled; `direct` is a "
              "straight 1-10 ask. Reported separately, never blended. "
              "Metric 8 is the only lower-is-better number here.", "",
              "| System | Score variant | Mean score (1-10) | 7 Balanced accuracy "
              "| 8 Score MAE | TP/TN/FP/FN | Emitted a decision |",
              "|---|---|---|---|---|---|---|"]
        for sid, srow in ms.get("systems", {}).items():
            for variant in ("direct", "meta", "agents", "agents_llm"):
                d = (srow.get("decision") or {}).get(variant, {})
                if not d.get("n_with_decision") and d.get("score_mae") is None:
                    continue
                key = {"direct": None, "meta": "score_meta_scaled",
                       "agents": "score_agents_scaled",
                       "agents_llm": "score_agents_llm_scaled"}[variant]
                L.append(f"| {sid} | `{variant}` "
                         f"| {f(srow.get(key), 2) if key else '—'} "
                         f"| {f(d.get('balanced_accuracy'))} "
                         f"| {f(d.get('score_mae'), 2)} "
                         f"| {d.get('tp_d', 0)}/{d.get('tn_d', 0)}"
                         f"/{d.get('fp_d', 0)}/{d.get('fn_d', 0)} "
                         f"| {d.get('n_with_decision', 0)}/{d.get('n_papers', 0)} |")
        L += ["", f"Human mean rating across these papers: "
                  f"{f(next(iter(ms.get('systems', {}).values()), {}).get('mean_human_score'), 2)}"]

        unj = {sid: round(s.get("fp_unjudged") or 0, 2)
               for sid, s in ms.get("systems", {}).items() if (s.get("fp_unjudged") or 0) > 0}
        if unj:
            L += ["", f"> **Incomplete panel.** Unjudged extra points are excluded from "
                      f"metrics 4 and 5 rather than counted as invalid: {unj}. "
                      f"Run `python -m src.judge --all` to finish."]

    L += ["", "## Caveats", "",
          f"- **{len(papers)} papers is a machinery check, not a result.** Intervals at "
          "this n are uninformative; the point is that every stage runs and the numbers "
          "are plausible.",
          "- Sagitra's venue calibration is inert here: ICLR is absent from SCImago, so "
          "the generic reviewer persona applies.",
          "- Both systems received the whole paper, so this does not reproduce Liang et "
          "al.'s 6,500-token setup and is not directly comparable to their 39.23%."]
    (run_dir / "SUMMARY.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        # Exiting through the interpreter's default handler here would print a
        # traceback through subprocess/threading internals that says nothing
        # about the run. 130 is the conventional shell code for SIGINT.
        print("\n  interrupted.", flush=True)
        sys.exit(130)
