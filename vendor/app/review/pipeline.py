"""Async review pipeline — 6-stage DAG.

VENDORED, no-IO variant. The product version streams progress to Redis and
persists to Postgres; this one keeps every computation byte-identical and
replaces the two IO sinks with an in-memory event list and a returned
`ReviewOutcome`. See VENDOR_DIFF.md for the complete delta and the reasoning
behind each deletion — in short, every removed block was either a pure write
sink or ran after the review was already complete.
"""
import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.config import settings
from app.review.schemas import AtomicFinding, AtomicStrength, BenchmarkPaper, DimensionScore, MetaRecommendation
from app.review.benchmark_fetch import fetch_benchmarks, fetch_venue_benchmarks
from app.review.agents.novelty import run_novelty_agent
from app.review.agents.soundness import run_soundness_agent
from app.review.agents.rigor import run_rigor_agent
from app.review.agents.clarity import run_clarity_agent
from app.review.agents.meta_reviewer import run_meta_reviewer
from app.review.review_logger import ReviewLogger
from app.review.agents.base import (TokenTracker, agent_context_mode, digest_benchmarks,
                                    reset_self_scores, self_scores, format_context_for_agent, deduplicate_findings, calibrate_score)

logger = logging.getLogger("review.pipeline")

CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "reviews"


def _extract_abstract(text: str) -> str:
    """Extract the abstract from LaTeX or PDF-extracted plain text.

    VENDOR CHANGE: was capped at 2000 chars. This abstract is what the keyword
    extractor, the query reformulator and every LLM relevance filter see of the
    paper under review, so cutting it degrades which reference papers get found
    in the first place.
    """
    # LaTeX pattern
    match = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Plain text pattern (PDF): "Abstract" heading → next section heading
    match = re.search(
        r'(?:^|\n)\s*(?:ABSTRACT|Abstract)\s*\n(.*?)'
        r'(?=\n\s*(?:1[\.\s]|I[\.\s]|Introduction|INTRODUCTION|Keywords|Index [Tt]erms|CCS Concepts))',
        text, re.DOTALL,
    )
    if match:
        return match.group(1).strip()
    return ""


def _cache_slug(topic: str, venue: str) -> str:
    """Create a filesystem-safe slug from topic + venue."""
    text = f"{topic}-{venue}".lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    return text[:120]


@dataclass
class ReviewOutcome:
    """What the product wrote to Postgres, returned instead.

    Same objects, same values — `findings`/`strengths`/`dimension_scores`/`meta`
    are exactly what the pipeline used to serialise into the `reviews` row.
    `tracker` and `events` are additions: the harness needs per-call token
    accounting, and the event list preserves progress output for debugging.
    """
    status: str = "done"
    findings: list = field(default_factory=list)
    strengths: list = field(default_factory=list)
    dimension_scores: dict = field(default_factory=dict)
    failed_agents: list = field(default_factory=list)
    meta: MetaRecommendation | None = None
    benchmarks: list = field(default_factory=list)
    tracker: "TokenTracker | None" = None
    events: list = field(default_factory=list)
    error_message: str | None = None
    elapsed_s: float = 0.0
    # Path of the ReviewLogger transcript for this run (agent prompts, raw
    # responses, retrieved papers, token summary). Surfaced so the harness can
    # file it per paper — the logger names files by venue+timestamp, which
    # collides when every paper is submitted to the same venue.
    log_path: str | None = None


async def run_review_pipeline(
    review_id: str,
    project_id: str,
    user_id: str,
    latex: str,
    venue: str,
    topic: str,
    mode: str,
    event_hook=None,
) -> ReviewOutcome:
    """`event_hook(event)` is called for every progress event as it is emitted.

    VENDOR CHANGE. In the product these events go to Redis and drive the live
    UI — the retrieval progress, the papers found, each agent starting and
    finishing. Collecting them into a list only (see publish_event) reproduces
    the data but not the liveness, which is what makes a terminal run look like
    it has stalled through a long stage. The hook restores the streaming without
    reintroducing any IO dependency.
    """
    rlog = ReviewLogger(review_id, venue=venue)
    tracker = TokenTracker()
    pipeline_t0 = time.monotonic()
    outcome = ReviewOutcome(status="running", tracker=tracker,
                            log_path=str(rlog.log_path) if rlog.log_path else None)

    async def publish_event(event: dict) -> None:
        # VENDOR CHANGE: was a Redis publish plus a progress-column UPDATE.
        # Both were pure sinks — nothing downstream reads them, and every
        # consumer of this callback is `if on_event:`-guarded with a None
        # default, so collecting into a list is behaviourally identical.
        # `_t` is added so the harness can derive per-stage timings from the
        # event stream instead of guessing where the wall clock went.
        stamped = {**event, "_t": time.monotonic() - pipeline_t0}
        outcome.events.append(stamped)
        if event_hook is not None:
            try:
                event_hook(stamped)
            except Exception:  # noqa: BLE001
                pass  # a broken display must never abort a review

    try:
        logger.info("[review:%s] pipeline started  venue=%s topic=%s mode=%s  doc_len=%d",
                     review_id, venue, topic, mode, len(latex))
        rlog.log_pipeline_start(venue, topic, mode, len(latex))

        # Extract abstract for better keyword/query generation
        paper_abstract = _extract_abstract(latex)
        if paper_abstract:
            print(f"[pipeline] Extracted abstract: {len(paper_abstract)} chars")
        else:
            print("[pipeline] No abstract found in LaTeX")

        # VENDOR CHANGE: removed `await asyncio.sleep(1.5)` ("wait for frontend
        # WebSocket to connect") — pure latency with no consumer here.
        #
        # VENDOR CHANGE: removed the entire cache-read block. The cache key is
        # only slug(topic + venue) (_cache_slug above), so two different papers
        # submitted to the same venue collide and a hit returns a PREVIOUS
        # PAPER'S review having made zero LLM calls. In a benchmark that is
        # silent contamination, so the read path is deleted outright rather than
        # left behind a config flag that could be flipped back on. `_cache_slug`
        # and `CACHE_DIR` are kept above only so this file stays line-comparable
        # against the product source; nothing calls them now.

        await publish_event({
            "type": "pipeline", "stage": "start", "pct": 2,
            "message": "Starting review pipeline…",
        })

        # ── Stage 1: benchmark fetch (0 → 15%) ─────────────────────────────
        await publish_event({
            "type": "pipeline", "stage": "benchmark_fetch", "pct": 3,
            "message": f"Searching for benchmark papers on '{topic}'…",
        })

        bench_t0 = time.monotonic()
        # VENDOR CHANGE: the retrieved literature reaches the agents ONLY through
        # the digest -> CONTEXT path, and the meta-reviewer never sees it, so
        # under the ablation retrieval is skipped outright rather than fetched
        # and discarded. That keeps the arm honest about cost and saves the
        # SerpAPI quota (~27 searches per paper) for the arm that uses it.
        _ablate_context = agent_context_mode() == "none"
        if _ablate_context:
            print("[pipeline] ABLATION agent_context=none — SKIPPING benchmark retrieval")
            benchmarks = []
        else:
            benchmarks = await fetch_benchmarks(
                venue, topic, mode=mode, rlog=rlog,
                on_event=publish_event, tracker=tracker,
                abstract=paper_abstract,
            )
        bench_elapsed = int((time.monotonic() - bench_t0) * 1000)

        logger.info("[review:%s] benchmarks fetched: %d papers in %dms",
                     review_id, len(benchmarks), bench_elapsed)

        # Emit per-paper events for the live stream
        for b in benchmarks:
            await publish_event({
                "type": "benchmark_paper", "stage": "benchmark_fetch", "pct": 10,
                "paper_id": b.id,
                "title": b.title,
                "authors": b.authors,
                "venue": b.venue,
                "year": b.year,
                "citations": b.citations,
                "message": f"Found {b.id}: {b.title} ({b.authors}, {b.year}) — {b.citations} citations",
            })

        await publish_event({
            "type": "benchmark", "stage": "benchmark_fetch", "pct": 15,
            "count": len(benchmarks), "source": "multi_source", "duration_ms": bench_elapsed,
            "message": f"Fetched {len(benchmarks)} benchmark papers in {bench_elapsed/1000:.1f}s",
        })

        # ── Stage 1b: venue benchmarks (Pass 4) ─────────────────────────────
        venue_benchmarks = [] if _ablate_context else await fetch_venue_benchmarks(
            venue, topic, benchmarks, rlog=rlog, on_event=publish_event, tracker=tracker,
            abstract=paper_abstract,
        )
        if venue_benchmarks:
            benchmarks = benchmarks + venue_benchmarks
            logger.info("[review:%s] venue benchmarks: %d papers", review_id, len(venue_benchmarks))
            for vb in venue_benchmarks:
                await publish_event({
                    "type": "benchmark_paper", "stage": "benchmark_fetch", "pct": 18,
                    "paper_id": vb.id, "title": vb.title, "authors": vb.authors,
                    "venue": vb.venue, "year": vb.year, "citations": vb.citations,
                    "message": f"Venue {vb.id}: {vb.title} ({vb.authors}, {vb.year})",
                })

        # ── Stage 2: digest benchmark insights (15 → 25%) ────────────────
        await publish_event({
            "type": "pipeline", "stage": "digest", "pct": 20,
            "message": "Extracting insights from benchmark papers…",
        })

        # Log paper classification summary
        classification: dict[str, list] = {}
        for b in benchmarks:
            ct = getattr(b, "context_type", "paper_global")
            classification.setdefault(ct, []).append(b)

        print(f"\n[pipeline] Paper classification ({len(benchmarks)} total):")
        for ct, papers in sorted(classification.items()):
            print(f"  {ct}: {len(papers)} papers")
            for p in papers:
                print(f"    {p.id}: \"{p.title}\"")

        if rlog:
            rlog._write(f"\n{'─'*78}\n[{rlog._ts()}] PAPER CLASSIFICATION — {len(benchmarks)} papers total")
            for ct, papers in sorted(classification.items()):
                rlog._write(f"\n  {ct.upper()} ({len(papers)} papers):")
                for p in papers:
                    rlog._write(f"    {p.id}: \"{p.title}\" ({p.authors}, {p.venue} {p.year})")

        # VENDOR CHANGE: under the retrieval-context ablation there is nothing
        # to digest — retrieval was skipped above and `benchmarks` is empty, so
        # the digest calls are skipped too rather than run on an empty list.
        if _ablate_context:
            print("[pipeline] ABLATION agent_context=none — no retrieval, no digest, "
                  "no CONTEXT block for the agents")
            digests, context_text = {}, ""
        else:
            print(f"\n[pipeline] Digesting {len(benchmarks)} benchmark papers into context insights...")
            digests = await digest_benchmarks(benchmarks, topic, venue, tracker)
            context_text = format_context_for_agent(digests, benchmarks)

        # Prepend venue metrics + reviewer persona from ScimagoJR
        from app.review.venue_lookup import format_venue_profile, lookup_venue
        venue_profile = format_venue_profile(venue)
        venue_info = lookup_venue(venue)
        venue_categories = venue_info.get("categories", "") if venue_info else ""

        persona = (
            f"You are a senior reviewer for {venue} with deep expertise in "
            f"{venue_categories or 'this field'}. "
            f"You calibrate your standards to this venue's tier and expectations."
        )
        context_text = persona + "\n\n" + (venue_profile + "\n\n" if venue_profile else "") + context_text

        if venue_profile:
            print(f"[pipeline] Venue profile + persona injected: {venue_profile.splitlines()[0]}")
        else:
            print(f"[pipeline] Venue '{venue}' not found in ScimagoJR data — using generic persona")

        print(f"[pipeline] Context digest: {len(context_text)} chars across {len(digests)} categories")

        if rlog:
            rlog._write(f"\n[{rlog._ts()}] CONTEXT DIGEST — {len(digests)} categories")
            for ct, d in digests.items():
                rlog._write(f"\n  {ct.upper()}:\n    " + d.replace("\n", "\n    "))

        await publish_event({
            "type": "pipeline", "stage": "digest_done", "pct": 28,
            "message": f"Extracted insights for {len(digests)} context categories",
        })

        # ── Stage 3: deterministic checks (28 → 30%) ───────────────────────
        await publish_event({
            "type": "pipeline", "stage": "deterministic", "pct": 30,
            "message": "Preparing agent analysis…",
        })

        # ── Stage 4: 4 dimension agents in parallel (30 → 75%) ─────────────
        agent_specs = [
            ("novelty",   run_novelty_agent),
            ("soundness", run_soundness_agent),
            ("rigor",     run_rigor_agent),
            ("clarity",   run_clarity_agent),
        ]

        # Publish agent_start for all four
        for name, _ in agent_specs:
            await publish_event({
                "type": "agent_start", "stage": "agents", "pct": 32,
                "agent": name,
                "message": f"Starting {name} analysis…",
            })

        logger.info("[review:%s] launching 4 agents in parallel", review_id)
        reset_self_scores()   # VENDOR CHANGE: per-review, per-thread

        agents_done = 0
        failed_agents: list[str] = []
        agent_results: dict[str, list[AtomicFinding]] = {}
        agent_strengths: dict[str, list[AtomicStrength]] = {}

        async def run_agent_with_events(name: str, fn, latex_doc, benchmarks_list, review_mode, review_logger, event_cb, ctx_text):
            nonlocal agents_done
            t0 = time.monotonic()
            try:
                strengths, findings = await fn(latex_doc, benchmarks_list, review_mode, rlog=review_logger, on_event=event_cb, tracker=tracker, context=ctx_text)
            except Exception as exc:
                logger.exception("[review:%s] agent %s failed: %s", review_id, name, exc)
                # VENDOR CHANGE: remember it. A review built from two of four
                # specialists must not be stored and scored as a four-agent
                # system, which is what happened on run 20260823-235707.
                failed_agents.append(name)
                strengths = []
                findings = []
                rlog.log_agent_error(name, exc)
                await publish_event({
                    "type": "agent_error", "stage": "agents", "pct": 32,
                    "agent": name,
                    "message": f"{name} agent failed: {exc}",
                })

            elapsed = int((time.monotonic() - t0) * 1000)
            agent_results[name] = findings
            agent_strengths[name] = strengths

            agents_done += 1
            pct = 32 + int((agents_done / 4) * 43)

            score = DimensionScore(
                score=round(_score_agent_simple(strengths, findings), 1),
                label=name.capitalize(),
            )

            severities = {}
            for f in findings:
                severities[f.severity] = severities.get(f.severity, 0) + 1

            logger.info("[review:%s] agent %s completed: %d strengths, %d findings (%s) in %dms",
                         review_id, name, len(strengths), len(findings), severities, elapsed)

            await publish_event({
                "type": "agent_done", "stage": "agents", "pct": pct,
                "agent": name,
                "finding_count": len(findings),
                "findings": [f.model_dump() for f in findings],
                "strengths": [s.model_dump() for s in strengths],
                "score": score.model_dump(),
                "duration_ms": elapsed,
                "message": f"{name} done: {len(strengths)} strengths, {len(findings)} findings in {elapsed/1000:.1f}s",
            })

        await asyncio.gather(*(
            run_agent_with_events(name, fn, latex, benchmarks, mode, rlog, publish_event, context_text)
            for name, fn in agent_specs
        ))

        all_findings: list[AtomicFinding] = []
        for name, _ in agent_specs:
            all_findings.extend(agent_results.get(name, []))

        logger.info("[review:%s] all agents done: %d total findings", review_id, len(all_findings))

        # VENDOR CHANGE: the agents' own 1-5 ratings, when they were asked for
        # them. Kept BESIDE the count-based scores below, never instead of.
        llm_scores = self_scores()
        if llm_scores:
            print(f"[pipeline] agent self-scores (1-5): "
                  + ", ".join(f"{k}={v:.1f}" for k, v in sorted(llm_scores.items())))

        # Save per-agent dimension scores (before dedup — after dedup agents are "merged")
        agent_dim_scores: dict[str, DimensionScore] = {}
        for name, _ in agent_specs:
            s = agent_strengths.get(name, [])
            f = agent_results.get(name, [])
            agent_dim_scores[name] = DimensionScore(
                score=round(_score_agent_simple(s, f), 1),
                label=name.capitalize(),
            )
            if name in llm_scores:
                agent_dim_scores[f"{name}_llm"] = DimensionScore(
                    score=round(llm_scores[name], 1),
                    label=f"{name.capitalize()} (self-reported)",
                )

        # Collect all strengths across agents
        all_strengths: list[AtomicStrength] = []
        for name, _ in agent_specs:
            all_strengths.extend(agent_strengths.get(name, []))

        # ── Stage 5: deduplicate findings (75 → 80%) ─────────────────────
        await publish_event({
            "type": "pipeline", "stage": "dedup", "pct": 76,
            "message": f"Deduplicating {len(all_strengths)} strengths + {len(all_findings)} weaknesses…",
        })

        all_strengths, all_findings = await deduplicate_findings(
            all_strengths, all_findings, tracker=tracker, rlog=rlog,
        )

        await publish_event({
            "type": "pipeline", "stage": "dedup_done", "pct": 80,
            "message": f"Deduplicated: {len(all_strengths)} unique strengths + {len(all_findings)} unique weaknesses",
        })

        # ── Stage 6: scoring + meta-reviewer (80 → 90%) ──────────────────
        await publish_event({
            "type": "meta_start", "stage": "meta_review", "pct": 82,
            "message": "Meta-reviewer synthesizing findings…",
        })

        # Score after deduplication (uses fixability-aware weights)
        dimension_scores = _compute_overall_score(all_strengths, all_findings)
        dimension_scores.update(agent_dim_scores)  # Add per-agent scores

        meta_t0 = time.monotonic()
        meta = await run_meta_reviewer(all_findings, dimension_scores, benchmarks, rlog=rlog, on_event=publish_event, tracker=tracker, all_strengths=all_strengths, venue_context=venue_profile)
        meta_elapsed = int((time.monotonic() - meta_t0) * 1000)

        # Calibrate score — LLM-based area chair verifying meta-reviewer's score
        meta_raw_overall = meta.overall  # LLM's suggested score (for logging)
        meta.overall_raw = meta_raw_overall  # VENDOR CHANGE: survive the overwrite
        calibrated = await calibrate_score(
            all_strengths, all_findings, meta.overall, meta.summary, tracker=tracker,
        )
        meta.overall = calibrated["score"]
        meta.verdict = _verdict_from_score(meta.overall)

        # Update the "overall" dimension score to match calibrated value
        dimension_scores["overall"] = DimensionScore(score=meta.overall, label="Overall")

        logger.info("[review:%s] meta-reviewer done: verdict=%s overall=%.1f/5 (meta=%.1f, calibrated=%.1f) in %dms",
                     review_id, meta.verdict, meta.overall, meta_raw_overall, calibrated["score"], meta_elapsed)
        print(f"[pipeline] Meta: {meta_raw_overall:.1f}/5 → Calibrated: {meta.overall}/5 → Verdict: {VERDICT_LABELS.get(meta.verdict, meta.verdict)}")

        await publish_event({
            "type": "meta_done", "stage": "meta_review", "pct": 90,
            "verdict": meta.verdict,
            "overall": meta.overall,
            "duration_ms": meta_elapsed,
            "message": f"Meta-review complete: {meta.verdict} (overall {meta.overall:.1f}/10)",
        })

        # ── Stage 6: assign sequential IDs, sort by severity (90 → 100%) ───
        await publish_event({
            "type": "pipeline", "stage": "section_synth", "pct": 95,
            "message": "Sorting and assigning finding IDs…",
        })
        final_findings = _assign_ids_and_sort(all_findings)

        # VENDOR CHANGE: the six `AsyncSessionLocal` blocks were each
        # `db.get(Review, id)` -> mutate columns -> commit, i.e. a pure write
        # sink; nothing downstream read them back. The same objects are returned
        # to the caller instead.
        outcome.status = "done"
        outcome.findings = final_findings
        outcome.strengths = all_strengths
        outcome.dimension_scores = dimension_scores
        # Surfaced so the runner can refuse a partial review rather than
        # silently reporting it as the output of four specialists.
        outcome.failed_agents = list(failed_agents)
        outcome.meta = meta
        outcome.benchmarks = benchmarks

        pipeline_elapsed = int((time.monotonic() - pipeline_t0) * 1000)
        outcome.elapsed_s = pipeline_elapsed / 1000
        logger.info("[review:%s] pipeline completed: %d findings, verdict=%s in %.1fs",
                     review_id, len(final_findings), meta.verdict, pipeline_elapsed / 1000)
        rlog.log_pipeline_complete(len(final_findings), meta.verdict, meta.overall, pipeline_elapsed / 1000)
        rlog.log_token_summary(tracker)

        # VENDOR CHANGE: removed the knowledge-base build. It powers the review
        # chatbot, ran inside a bare try/except AFTER the result was already
        # complete and persisted, and is the only reason numpy / rank_bm25 /
        # openai / app.services.executors would need vendoring.

        # VENDOR CHANGE: removed the cache WRITE alongside the read. Keeping it
        # would populate a store keyed on slug(topic + venue) that a later run
        # could be served from — the same collision hazard, deferred.

        # ── Token usage summary ────────────────────────────────────────────
        tracker.print_summary()

        await publish_event({
            "type": "done", "stage": "done", "pct": 100,
            "message": f"Review complete — {len(final_findings)} findings, verdict: {meta.verdict}",
        })

    except asyncio.CancelledError:
        logger.info("[review:%s] pipeline cancelled by user", review_id)
        outcome.status = "cancelled"
        raise

    except Exception as exc:
        logger.exception("[review:%s] pipeline failed: %s", review_id, exc)
        rlog.log_pipeline_error(exc)
        outcome.status = "error"
        outcome.error_message = str(exc)
    finally:
        # VENDOR CHANGE: removed the per-call `record_usage` loop, which wrote
        # billing rows to Postgres (each already wrapped in `except: pass`).
        # `tracker.usage_payload()` on the returned outcome carries strictly
        # more: source, model and token counts for every individual call.
        tracker.print_summary()
        rlog.close()

    return outcome


# ── Helpers ─────────────────────────────────────────────────────────────────

_SEVERITY_ORDER = {"critical": 0, "major": 1, "minor": 2, "nit": 3}

VERDICT_LABELS = {
    "strong_accept": "Strong Accept",
    "accept": "Accept",
    "minor_revision": "Minor Revision",
    "borderline": "Borderline",
    "major_revision": "Major Revision",
    "weak_reject": "Weak Reject",
    "strong_reject": "Strong Reject",
}


def _verdict_from_score(score: float) -> str:
    """Derive verdict from computed score — prevents LLM hallucination of verdict."""
    if score >= 4.2:
        return "strong_accept"
    if score >= 3.8:
        return "accept"
    if score >= 3.2:
        return "minor_revision"
    if score >= 2.5:
        return "borderline"
    if score >= 1.8:
        return "major_revision"
    if score >= 1.3:
        return "weak_reject"
    return "strong_reject"


def _assign_ids_and_sort(findings: list[AtomicFinding]) -> list[AtomicFinding]:
    """Sort by severity then re-assign sequential F1, F2, ... IDs."""
    sorted_f = sorted(findings, key=lambda f: _SEVERITY_ORDER.get(f.severity, 4))
    result = []
    for i, f in enumerate(sorted_f, start=1):
        result.append(f.model_copy(update={"id": f"F{i}"}))
    return result


def _score_agent_simple(strengths: list[AtomicStrength], findings: list[AtomicFinding]) -> float:
    """Simple per-agent score (before dedup) — used for live display only."""
    strength_weights = {"groundbreaking": 1.5, "major": 1.0, "minor": 0.4}
    weakness_weights = {"critical": 1.5, "major": 0.8, "minor": 0.2, "nit": 0.05}
    s_bonus = sum(strength_weights.get(s.significance, 0.4) for s in strengths)
    w_penalty = sum(weakness_weights.get(f.severity, 0.3) for f in findings)
    return max(1.0, min(4.5, 2.5 + s_bonus - w_penalty))


def _score_deduplicated(strengths: list[AtomicStrength], findings: list[AtomicFinding]) -> float:
    """Fixability-aware scoring out of 4.5, with severity ceiling. Uses deduplicated findings."""
    strength_weights = {"groundbreaking": 1.5, "major": 1.0, "minor": 0.4}
    weakness_weights = {
        ("critical", "easy"): 0.6,   ("critical", "moderate"): 0.9,   ("critical", "hard"): 1.3,
        ("major", "easy"): 0.3,      ("major", "moderate"): 0.5,      ("major", "hard"): 0.7,
        ("minor", "easy"): 0.05,     ("minor", "moderate"): 0.1,      ("minor", "hard"): 0.15,
        ("nit", "easy"): 0.01,       ("nit", "moderate"): 0.02,       ("nit", "hard"): 0.03,
    }

    # Cap strength bonus to prevent many strengths from inflating score
    s_bonus = min(2.0, sum(strength_weights.get(s.significance, 0.4) for s in strengths))
    w_penalty = sum(
        weakness_weights.get((f.severity, f.fixability), 0.5)
        for f in findings
    )

    # Base at 3.0 (assume paper is decent), max 4.5 (no paper is perfect)
    score = round(max(1.0, min(4.5, 3.0 + s_bonus - w_penalty)), 1)

    # Severity ceiling — major/critical weaknesses cap the max achievable score
    n_critical = sum(1 for f in findings if f.severity == "critical")
    n_major = sum(1 for f in findings if f.severity == "major")

    if n_critical >= 2:
        score = min(score, 2.0)    # Major Revision
    elif n_critical == 1:
        score = min(score, 2.5)    # Borderline
    elif n_major >= 3:
        score = min(score, 2.8)    # Borderline
    elif n_major >= 2:
        score = min(score, 3.2)    # Minor Revision
    elif n_major == 1:
        score = min(score, 3.8)    # Accept (not Strong Accept)

    print(f"[scoring] Strengths bonus: +{s_bonus:.1f} | Weakness penalty: -{w_penalty:.1f} | "
          f"Critical: {n_critical} | Major: {n_major} | Score: {score}/5")
    return score


def _compute_overall_score(
    all_strengths: list[AtomicStrength],
    all_findings: list[AtomicFinding],
) -> dict[str, DimensionScore]:
    """Compute a single overall score from deduplicated strengths/weaknesses."""
    overall = _score_deduplicated(all_strengths, all_findings)
    return {
        "overall": DimensionScore(score=overall, label="Overall"),
    }
