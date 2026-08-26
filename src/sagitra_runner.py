"""Runs the vendored Sagitra multi-agent pipeline in-process.

Replaces the earlier HTTP client. `vendor/app/**` is the product's review
pipeline copied at a pinned commit (see vendor/SOURCE_COMMIT and
`python -m src.verify_vendor`), with Redis/Postgres/auth removed. Calling it
directly means no server, no database, no credits and no entitlement gate — and
`TokenTracker` is read straight off the returned object, so per-call token
accounting needs no schema change anywhere.

Also owns the findings->prose serializer. Sagitra emits *structured* findings
while the Liang baseline emits prose, and putting structured JSON through the
point extractor would be a different measuring instrument, which PRD section 8
forbids. So findings are rendered into a Liang-shaped review with one fixed
deterministic template, and that prose goes through the identical extractor.
"""
from __future__ import annotations

import asyncio
import re
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

from .common import REPO, load_config

# vendor/ plays the role the backend root played, so every
# Path(__file__).parents[2] inside the vendored tree resolves the same way and
# imports stay `from app.review...` — which is what lets verify_vendor.py
# byte-compare the files against the product source.
_VENDOR = REPO / "vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

# Sagitra's 7-level verdict -> accept/reject. Fixed a priori, never tuned on the
# test set. Only a sensitivity check; the primary decision signal is the
# meta-reviewer's own `iclr_decision`.
VERDICT_TO_DECISION = {
    "strong_accept": "accept",
    "accept": "accept",
    "weak_accept": "accept",
    "borderline": "reject",
    "minor_revision": "reject",
    "major_revision": "reject",
    "weak_reject": "reject",
    "reject": "reject",
    "strong_reject": "reject",
}


#: The four specialists. Their dimension scores are averaged for the
#: agent-panel score; `overall` is excluded because it is the post-dedup
#: aggregate, not a fifth agent — averaging it in would double-count.
AGENT_DIMENSIONS = ("novelty", "soundness", "rigor", "clarity")


def scale_bounds() -> tuple[float, float]:
    """(scale_from, scale_to) for the ICLR rescale, from config."""
    c = load_config()["sagitra"]
    return float(c.get("scale_from", 1.0)), float(c.get("scale_to", 4.5))


def to_iclr_scale(score, lo: float | None = None, hi: float | None = None):
    """Sagitra's 1-5 score onto ICLR's 1-10, anchored at both ends.

        iclr = 1 + (sagitra - lo) * (10 - 1) / (hi - lo)

    With the default 1-5 that is `1 + (s - 1) * 9/4`: 1 -> 1, 3 -> 5.5, 5 -> 10.

    `lo`/`hi` default to config `sagitra.scale_from` / `scale_to`, which are the
    product's DECLARED range [1.0, 4.5] — clamped in three places and stated in
    the calibrator's own prompt ("Max score is 4.5 (no paper is perfect)").
    Mapping against a nominal 5.0 instead would reserve 11% of the ICLR range
    for a score the system cannot produce.

    What this still cannot fix: a linear map preserves ordering but not
    calibration. Sagitra's 3/4.5 and an ICLR reviewer's 6.1/10 are not claims
    about the same thing; only the ranking survives the transform intact. Every
    rank-based metric (balanced accuracy, AUC, Spearman) is invariant to the
    choice of lo/hi — only metric 8, the MAE, moves.
    """
    if score is None:
        return None
    if lo is None or hi is None:
        cfg_lo, cfg_hi = scale_bounds()
        lo = cfg_lo if lo is None else lo
        hi = cfg_hi if hi is None else hi
    return 1.0 + (float(score) - lo) * 9.0 / (hi - lo)


class SagitraError(RuntimeError):
    pass


@dataclass
class SagitraReview:
    paper_id: str
    raw: dict                 # findings/strengths/scores/meta/benchmarks, as dicts
    review_text: str          # serialized prose — what the extractor sees
    usage: dict               # {summary, by_source, calls[]}
    elapsed_s: float
    stage_timings: list = None   # [(stage, seconds), ...] in execution order
    log_path: str | None = None

    @property
    def meta(self) -> dict:
        return self.raw.get("meta") or {}

    @property
    def iclr_rating(self):
        return self.meta.get("iclr_rating")

    @property
    def iclr_decision(self):
        return self.meta.get("iclr_decision")

    @property
    def overall_5(self):
        """The product's shipped 0-5 score, after the calibrator."""
        return self.meta.get("overall")

    @property
    def verdict(self):
        return self.meta.get("verdict")

    # ── the two 1-10 scores ─────────────────────────────────────────────────
    # Same rescale, two different things being rescaled. They are reported side
    # by side rather than blended: if the meta-reviewer's synthesis and its own
    # specialists disagree about the paper, that gap is a finding about the
    # architecture, and averaging them would erase it.

    @property
    def agent_context(self) -> str:
        """Which ablation arm produced this review."""
        return self.raw.get("agent_context", "digest")

    @property
    def agent_scores(self) -> dict:
        """The four specialists' own dimension scores, 0-5."""
        scores = self.raw.get("scores") or {}
        return {d: scores[d]["score"] for d in AGENT_DIMENSIONS if d in scores}

    @property
    def agent_self_scores(self) -> dict:
        """The four specialists' OWN 1-5 ratings, when they were asked for them.

        Empty when vendor.agent_self_score is off. Distinct from `agent_scores`,
        which is the shipped count-based formula — the point of storing both is
        to measure which one tracks human ratings, not to assume.
        """
        scores = self.raw.get("scores") or {}
        return {d: scores[f"{d}_llm"]["score"]
                for d in AGENT_DIMENSIONS if f"{d}_llm" in scores}

    @property
    def score_agents_llm_scaled(self):
        """Mean of the specialists' self-reported 1-5, rescaled to ICLR 1-10.

        Rescaled against the NOMINAL 1-5, not the product's [1.0, 4.5] clamp:
        the agent is asked for a number on a 1-5 scale and can use all of it,
        whereas the formula physically cannot exceed 4.5. Different generators,
        different bounds — using one set for both would misplace one of them.
        """
        vals = list(self.agent_self_scores.values())
        if len(vals) != len(AGENT_DIMENSIONS):
            return None       # a silent specialist would bias the mean upward
        return to_iclr_scale(sum(vals) / len(vals), lo=1.0, hi=5.0)

    @property
    def score_agents_scaled(self):
        """Score 1 — mean of the four specialists, rescaled to 1-10.

        Bypasses the meta-reviewer entirely, so it measures what the panel
        concluded before any synthesis stage could move it.
        """
        vals = list(self.agent_scores.values())
        if len(vals) != len(AGENT_DIMENSIONS):
            return None       # a silent specialist would bias the mean upward
        return to_iclr_scale(sum(vals) / len(vals))

    @property
    def score_meta_scaled(self):
        """Score 2 — the meta-reviewer's own 0-5 `overall`, rescaled to 1-10.

        This is the product's shipped number: post-synthesis, post-calibrator.
        """
        return to_iclr_scale(self.overall_5)

    @property
    def score_meta_raw_scaled(self):
        """Score 2 before the calibrator overwrote it — kept so the calibrator's
        contribution is visible rather than folded into the headline."""
        return to_iclr_scale(self.meta.get("overall_raw"))

    def decision_from(self, scaled_score, threshold: float = 6.0):
        """Accept/reject from a rescaled score. 6.0 is ICLR's own boundary."""
        if scaled_score is None:
            return None
        return "accept" if scaled_score >= threshold else "reject"


def extract_pdf_text(pdf_path: Path) -> str:
    """Same PyMuPDF call the product's app/services/pdf_extract.py makes, so
    Sagitra and the baseline read the paper through the same parser."""
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        return "\n".join(page.get_text() for page in doc)


def stage_timings(events: list) -> list[tuple[str, float]]:
    """Wall-clock seconds per pipeline stage, from the timestamped event stream.

    Events carry a monotonic offset `_t`; a stage lasts from its first event to
    the first event of the next distinct stage. Consecutive runs of the same
    stage are merged so the four specialists show as one `agents` block rather
    than dozens of token-streaming events.
    """
    marks: list[tuple[str, float]] = []
    for e in events:
        t = e.get("_t")
        if t is None:
            continue
        st = e.get("stage")
        if not st:
            # `agent_reasoning` events carry no `stage` — they are the
            # specialists' token stream. Without this they all fell into a "?"
            # bucket, which in the first pilot swallowed 473s (28% of the run)
            # and made the agents stage look like 52s instead of ~525s.
            st = "agents" if e.get("type") == "agent_reasoning" else "other"
        if not marks or marks[-1][0] != st:
            marks.append((st, t))
    out = []
    for i, (st, t) in enumerate(marks):
        end = marks[i + 1][1] if i + 1 < len(marks) else (events[-1].get("_t", t) if events else t)
        out.append((st, max(0.0, end - t)))
    # Merge repeats (a stage can be re-entered, e.g. agents -> dedup -> agents).
    merged: dict[str, float] = {}
    order: list[str] = []
    for st, d in out:
        if st not in merged:
            order.append(st)
            merged[st] = 0.0
        merged[st] += d
    return [(st, merged[st]) for st in order]


async def _run(paper_text: str, title: str, venue: str, mode: str,
               event_hook=None) -> tuple:
    from app.review.pipeline import run_review_pipeline

    review_id = f"bench-{uuid.uuid4().hex[:12]}"
    outcome = await run_review_pipeline(
        review_id=review_id,
        project_id="benchmark",   # retained for signature parity; unused with no DB
        user_id="benchmark",
        latex=paper_text,         # the pipeline accepts LaTeX or extracted plain text
        venue=venue,
        topic=title,
        mode=mode,
        event_hook=event_hook,
    )
    if outcome.status != "done":
        raise SagitraError(
            f"pipeline ended with status={outcome.status}: {outcome.error_message}"
        )

    from app.review.agents.base import agent_context_mode
    raw = {
        # Which ablation arm produced this, recorded on the artefact itself so a
        # stored review can never be misattributed to the wrong arm later.
        "agent_context": agent_context_mode(),
        "failed_agents": list(getattr(outcome, "failed_agents", []) or []),
        # The rescale actually used, stamped on the artefact. Without it, a
        # later change to sagitra.scale_to would silently reinterpret stored
        # scores that were produced under different bounds.
        "iclr_scale": {"from": scale_bounds()[0], "to": scale_bounds()[1],
                       "formula": "1 + (s - from) * 9 / (to - from)"},
        "findings": [f.model_dump() for f in outcome.findings],
        "strengths": [s.model_dump() for s in outcome.strengths],
        "scores": {k: v.model_dump() for k, v in outcome.dimension_scores.items()},
        "meta": outcome.meta.model_dump() if outcome.meta else {},
        "benchmarks": [b.model_dump() for b in outcome.benchmarks],
    }
    usage = outcome.tracker.usage_payload() if outcome.tracker else {}
    return raw, usage, outcome.elapsed_s, stage_timings(outcome.events), outcome.log_path


def review_paper(paper_id: str, pdf_path: Path, title: str,
                 venue: str | None = None, mode: str | None = None,
                 event_hook=None, agent_context: str | None = None) -> SagitraReview:
    """One paper through the full multi-agent pipeline.

    `agent_context` selects the retrieval-context ablation arm:

        "digest"  shipped behaviour — retrieve, digest, hand the agents a
                  CONTEXT block plus the citation protocol
        "none"    no retrieval, no digest, no CONTEXT block, and the citation
                  rules stripped from every agent's system prompt

    Set per call rather than read from config, so both arms can run in one
    invocation. It is stored in a ContextVar, so concurrent papers on different
    threads cannot leak one arm's setting into the other's agents.
    """
    cfg = load_config()["sagitra"]
    venue = venue or cfg["venue"]
    mode = mode or cfg["mode"]

    paper_text = extract_pdf_text(pdf_path)
    if not paper_text.strip():
        raise SagitraError(f"no text extracted from {pdf_path}")

    from app.review.agents.base import set_agent_context_mode
    token = set_agent_context_mode(
        agent_context or load_config()["vendor"].get("agent_context", "digest"))
    try:
        raw, usage, elapsed, timings, log_path = asyncio.run(
            _run(paper_text, title, venue, mode, event_hook))
    finally:
        from app.review.agents.base import _agent_context_mode
        _agent_context_mode.reset(token)

    if not raw.get("findings"):
        raise SagitraError("pipeline produced zero findings")
    silent = raw.get("failed_agents") or []
    if silent:
        # Metrics 1-3 divide by the number of points a system raised, and
        # metric 8 rescales an average over four specialists. A review missing
        # one of them is a different system, not a noisy sample of this one.
        raise SagitraError(
            f"specialist(s) {silent} produced nothing after retries — refusing "
            f"to store a partial review as a four-agent result")
    calls = usage.get("calls") or []
    total = sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0) for c in calls)
    if total == 0:
        # Would silently understate cost for the whole run rather than fail loudly.
        raise SagitraError(
            "pipeline reported zero tokens across all calls — token accounting is "
            "broken (check stream_usage=True in vendor/app/review/agents/base.py)"
        )

    return SagitraReview(
        paper_id=paper_id,
        raw=raw,
        review_text=serialize_review(raw, title),
        usage=usage,
        elapsed_s=elapsed,
        stage_timings=timings,
        log_path=log_path,
    )


# ── findings -> Liang-shaped prose ──────────────────────────────────────────

_SEVERITY_ORDER = {"critical": 0, "major": 1, "minor": 2, "nit": 3}

# Sagitra requires every finding body to cite retrieved papers as [PL1]/[PG3]/[NL2].
# Nothing comparable exists in a human review or in the single-agent baseline's
# prose, so these markers are noise to the extractor and matcher.
_CITE_MARKER = re.compile(r"\s*\[(?:PL|PG|PM|NL)\d+\]")


def _clean(text: str) -> str:
    """Strip Sagitra-specific citation markers from a body of review prose."""
    return _CITE_MARKER.sub("", text or "").strip()


def serialize_review(result: dict, title: str = "") -> str:
    """Render a review result as a Liang four-section review outline.

    Deterministic and lossless with respect to weaknesses: every finding becomes
    one bullet carrying its title and body. The headings mirror the Liang
    generation prompt so the extractor sees the same document shape it sees for
    the single-agent baseline, and section 3 ("Potential reasons for rejection")
    is what the weakness extractor keys on.

    NORMALISATION — everything that exists only because the output came from
    Sagitra is stripped, so the extractor reads prose comparable to the
    single-agent baseline's and to a human review:

      * severity labels. The rendered bullet used to read "<title> [minor]", and
        the extraction prompt says "Ignore minor issues like typos and
        clarifications". The extractor obeyed the label: in the first pilot ALL
        FIVE of the multi-agent system's [minor] findings were dropped, including
        two — the excluded synthetic-data generation cost, and w/gamma selected
        on the FID validation set — that were the ONLY two single-agent points to
        match a human reviewer. The baseline's prose carries no labels, so
        nothing of its was dropped. That is a one-sided penalty introduced here,
        not a property of Sagitra.
      * [PL1]/[PG3]/[NL2] citation markers, required by Sagitra's benchmark
        citation rule and absent from any human or baseline review.
      * "Location:" lines — a structured field, not review prose.

    Findings stay ordered by severity (human reviewers order by importance too);
    only the labels go. `structured_points()` is deliberately untouched, so the
    robustness check that bypasses the extractor still sees the original data.
    """
    meta = result.get("meta") or {}
    findings = list(result.get("findings") or [])
    strengths = list(result.get("strengths") or [])
    findings.sort(key=lambda f: (_SEVERITY_ORDER.get(f.get("severity", "minor"), 9),
                                 str(f.get("id", ""))))

    lines: list[str] = ["Review outline:", ""]

    lines.append("1. Significance and novelty")
    summary = _clean(meta.get("summary") or "")
    if summary:
        lines.append(f"- {summary}")
    for s in strengths[:3]:
        lines.append(f"- {_clean(s.get('title', ''))}")
    lines.append("")

    lines.append("2. Potential reasons for acceptance")
    if strengths:
        for s in strengths:
            t = _clean(s.get("title") or "")
            b = _clean(s.get("body") or "")
            lines.append(f"- {t}")
            if b:
                lines.append(f"  - {b}")
    else:
        for s in meta.get("strengths", []):
            lines.append(f"- {_clean(s)}")
    lines.append("")

    lines.append("3. Potential reasons for rejection")
    for f in findings:
        t = _clean(f.get("title") or "")
        b = _clean(f.get("body") or "")
        # No severity suffix and no Location line — see the docstring.
        lines.append(f"- {t}")
        if b:
            lines.append(f"  - {b}")
    lines.append("")

    lines.append("4. Suggestions for improvement")
    for f in findings:
        fix = _clean(f.get("fix") or "")
        if fix:
            lines.append(f"- {fix}")
    for c in meta.get("acceptance_criteria", []):
        lines.append(f"- {_clean(c)}")

    if title:
        lines.insert(0, f"Submission: {title}\n")
    return "\n".join(lines).strip()


def structured_points(result: dict) -> list[dict]:
    """Sagitra's findings as points, bypassing the LLM extractor.

    ONLY for the robustness check — the headline numbers come from the shared
    extractor run over serialize_review() output, so every system is measured
    with the same instrument.
    """
    return [
        {
            "point_id": str(i),
            "summary": (f.get("title") or "").strip(),
            "verbatim": (f.get("body") or "").strip(),
            "polarity": "weakness",
        }
        for i, f in enumerate(result.get("findings") or [], 1)
    ]
