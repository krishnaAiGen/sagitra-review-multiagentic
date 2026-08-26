"""Meta-reviewer agent — synthesizes strengths + weaknesses into a final recommendation."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from langchain_core.messages import SystemMessage, HumanMessage

from app.review.schemas import AtomicFinding, AtomicStrength, DimensionScore, BenchmarkPaper, MetaRecommendation
from app.review.agents.base import (get_llm, safe_parse_json, extract_content,
                                    invoke_with_fallback, AgentEventCallback,
                                    TokenTracker, DEFAULT_MAX_TOKENS)

if TYPE_CHECKING:
    from app.review.review_logger import ReviewLogger

VENDOR_SYSTEM_PROMPT = """You are the meta-reviewer for an academic paper submission.
You have received BOTH strengths AND weaknesses from four specialist reviewers
(novelty, soundness, rigor, clarity), plus their dimension scores out of 5.

Your job: synthesize these into a balanced final recommendation.

Output a single JSON object:
{
  "verdict": "strong_accept|accept|weak_accept|borderline|weak_reject|reject|strong_reject",
  "confidence": 0.0-1.0,
  "overall": 0.0-5.0,
  "summary": "3-4 sentence executive summary balancing BOTH strengths and weaknesses",
  "strengths": ["top strength 1 (synthesized from agents)", "top strength 2", "top strength 3"],
  "weaknesses": ["top weakness 1 (synthesized from agents)", "top weakness 2", "top weakness 3"],
  "actionPlan": [
    {"label": "Must fix before submission", "items": ["F1", "F3"]},
    {"label": "Strongly recommended", "items": ["F2", "F5"]},
    {"label": "Nice to have", "items": ["F7"]}
  ],
  "acceptance_criteria": [
    "Add 10-fold subject-level cross-validation and report mean ± std for all metrics",
    "Include McNemar's test comparing blending vs best single learner",
    "Perform age-matched sub-analysis or ANCOVA controlling for age"
  ]
}

Rules:
- Output ONLY the JSON object, no prose, no markdown fences.
- verdict: consider BOTH strengths and weaknesses. A paper with strong novelty but weak rigor might be "weak_accept" not "reject".
- overall: 0.0-5.0, weighted average (novelty 30%, soundness 30%, rigor 20%, clarity 20%).
- strengths: 2-4 items synthesized from agent strengths. Be specific, cite paper contributions.
- weaknesses: 2-4 items synthesized from agent weaknesses. Be specific, cite what's missing.
- actionPlan: group finding IDs into priority buckets.
- acceptance_criteria: 2-7 concrete, actionable items the authors MUST do to get this paper accepted. Write in plain language as instructions, not as observations. Each should be specific enough to act on immediately.
"""


# VENDOR CHANGE (additive, and now OPT-IN). Asking the meta-reviewer for a 1-10
# ICLR rating is a benchmark-specific addition, not product behaviour. Under
# `meta_prompt: "vendor"` the prompt above is used byte-for-byte as shipped and
# the paper's decision score is derived from the product's own 0-5 `overall`
# instead (see src/sagitra_runner.to_iclr_scale). Under `meta_prompt: "iclr"`
# these two blocks are spliced back in, so both variants stay measurable and the
# shared text has exactly one definition.
_ICLR_JSON_FIELDS = '  "iclr_rating": 1-10,\n  "iclr_decision": "accept|reject",\n'
_ICLR_RULES = '- iclr_rating: your rating of this submission on the venue\'s native 1-10 scale:\n    10 strong accept, should be highlighted at the conference\n    8  accept, good paper\n    6  marginally above the acceptance threshold\n    5  marginally below the acceptance threshold\n    3  reject, not good enough\n    1  strong reject\n  Judge it independently on that scale — do not mechanically rescale "overall".\n- iclr_decision: your own accept/reject recommendation for this submission.\n'

ICLR_SYSTEM_PROMPT = (
    VENDOR_SYSTEM_PROMPT
    .replace('  "overall": 0.0-5.0,\n', '  "overall": 0.0-5.0,\n' + _ICLR_JSON_FIELDS, 1)
    .replace('- overall: 0.0-5.0, weighted average (novelty 30%, soundness 30%, rigor 20%, clarity 20%).\n', '- overall: 0.0-5.0, weighted average (novelty 30%, soundness 30%, rigor 20%, clarity 20%).\n' + _ICLR_RULES, 1)
)


def meta_system_prompt() -> str:
    """The product's prompt, or the ICLR-augmented one, per config."""
    from app.config import settings as _s
    return ICLR_SYSTEM_PROMPT if getattr(_s, "meta_prompt", "vendor") == "iclr" \
        else VENDOR_SYSTEM_PROMPT


def _coerce_rating(value: object) -> int | None:
    """Clamp the model's 1-10 rating, or None if it omitted/garbled the field.

    None rather than a default, so a missing rating is visibly missing instead
    of silently becoming a mid-scale guess that an evaluation would score.
    """
    try:
        return max(1, min(10, int(float(value))))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _coerce_decision(value: object) -> str | None:
    if isinstance(value, str) and value.strip().lower() in ("accept", "reject"):
        return value.strip().lower()
    return None


def _format_strengths(all_strengths: list[AtomicStrength]) -> str:
    if not all_strengths:
        return "(no strengths reported)"
    return "\n\n".join(
        f"[{s.agent.upper()}] [{s.significance.upper()}] {s.title}\n  {s.body}"
        for s in all_strengths
    )


def _format_findings(findings: list[AtomicFinding]) -> str:
    if not findings:
        return "(no weaknesses reported)"
    return "\n\n".join(
        f"[{f.id}] [{f.agent.upper()}] [{f.severity}] {f.title}\n  {f.body}"
        for f in findings
    )


def _format_scores(scores: dict[str, DimensionScore]) -> str:
    return "\n".join(f"{dim}: {s.score:.1f}/{s.of} — {s.label}" for dim, s in scores.items())


async def run_meta_reviewer(
    all_findings: list[AtomicFinding],
    dimension_scores: dict[str, DimensionScore],
    benchmarks: list[BenchmarkPaper],
    rlog: ReviewLogger | None = None,
    on_event: AgentEventCallback | None = None,
    tracker: TokenTracker | None = None,
    all_strengths: list[AtomicStrength] | None = None,
    venue_context: str = "",
) -> MetaRecommendation:
    async def emit(msg: str) -> None:
        print(f"[meta] {msg}")
        if on_event:
            await on_event({"type": "agent_progress", "agent": "meta", "message": msg})

    strengths_text = _format_strengths(all_strengths or [])
    findings_text = _format_findings(all_findings)
    scores_text = _format_scores(dimension_scores)
    system_prompt = meta_system_prompt()
    venue_section = f"{venue_context}\n\n" if venue_context else ""
    user_prompt = (
        f"{venue_section}"
        f"DIMENSION SCORES (out of 5):\n{scores_text}\n\n"
        f"STRENGTHS:\n{strengths_text}\n\n"
        f"WEAKNESSES (FINDINGS):\n{findings_text}"
    )

    score_summary = ", ".join(f"{k}: {v.score:.1f}/{v.of}" for k, v in dimension_scores.items())
    await emit(f"Synthesizing {len(all_strengths or [])} strengths + {len(all_findings)} weaknesses — scores: {score_summary}")
    if rlog:
        rlog.log_meta_start(len(all_findings), dimension_scores)
        rlog.log_meta_prompt(system_prompt, user_prompt)

    await emit("Sending to AI for meta-review synthesis…")
    from app.config import settings as _settings
    llm = get_llm(model=_settings.meta_model, max_tokens=DEFAULT_MAX_TOKENS)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    t0 = time.monotonic()
    response = await invoke_with_fallback(llm, messages, "meta_reviewer", tracker=tracker)
    elapsed = time.monotonic() - t0

    await emit(f"AI responded in {elapsed:.1f}s — parsing verdict…")
    if rlog:
        rlog.log_meta_response(extract_content(response), elapsed)

    raw = safe_parse_json(extract_content(response), expect_array=False)

    result = MetaRecommendation(
        verdict=raw.get("verdict", "borderline"),
        confidence=float(raw.get("confidence", 0.6)),
        overall=float(raw.get("overall", 2.5)),
        iclr_rating=_coerce_rating(raw.get("iclr_rating")),
        iclr_decision=_coerce_decision(raw.get("iclr_decision")),
        summary=raw.get("summary", ""),
        strengths=raw.get("strengths", []),
        weaknesses=raw.get("weaknesses", []),
        actionPlan=raw.get("actionPlan", []),
        acceptance_criteria=raw.get("acceptance_criteria", []),
    )

    rating_txt = f"{result.iclr_rating}/10" if result.iclr_rating is not None else "n/a"
    await emit(
        f"Verdict: {result.verdict} | Overall: {result.overall:.1f}/5 | "
        f"Rating: {rating_txt} ({result.iclr_decision or 'n/a'}) | "
        f"Confidence: {result.confidence:.0%}"
    )
    if rlog:
        rlog.log_meta_result(result)
    return result
