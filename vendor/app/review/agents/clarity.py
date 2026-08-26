"""Clarity dimension agent — evaluates writing quality strengths AND weaknesses."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from langchain_core.messages import SystemMessage, HumanMessage

from app.review.schemas import AtomicFinding, AtomicStrength, BenchmarkPaper
from app.review.agents.base import (get_llm, safe_parse_json, stream_llm,
                                    AgentEventCallback, TokenTracker,
                                    agent_system_prompt, agent_user_prompt,
                                    record_self_score, with_self_score,
                                    with_grounding)

if TYPE_CHECKING:
    from app.review.review_logger import ReviewLogger

SYSTEM_PROMPT = """You are a specialist peer reviewer focused on CLARITY.
Evaluate the paper's writing quality — BOTH strengths AND weaknesses.

Output a single JSON object:

{
  "strengths": [
    {
      "significance": "groundbreaking|major|minor",
      "title": "one-line headline (max 80 chars)",
      "body": "2-3 sentence explanation. Cite benchmarks inline as [PL1], [NL1] when comparing writing standards.",
      "relatedBenchmarks": []
    }
  ],
  "weaknesses": [
    {
      "severity": "critical|major|minor|nit",
      "title": "one-line headline (max 80 chars)",
      "section": "section name",
      "line": null or integer,
      "body": "2-3 sentence explanation. Cite benchmarks inline when referencing venue writing standards or examples from benchmark papers.",
      "fix": "concrete rewrite or structural suggestion. Reference benchmark papers that demonstrate good practice where applicable.",
      "fixability": "easy|moderate|hard",
      "relatedBenchmarks": [],
      "confidence": 0.0-1.0,
      "auto_fix_possible": true or false,
      "fix_category": "paraphrase|equation|citation|section_expand|formatting|null"
    }
  ]
}

Rules:
- Output ONLY the JSON object, no prose, no markdown fences.
- strengths: 2-7 findings. Do NOT pad with trivial observations.
- weaknesses: 2-7 findings. Do NOT fabricate issues. Flag undefined acronyms, ambiguous notation, poor structure.
- Set auto_fix_possible=true for paraphrases, formatting fixes, and citation additions.

CITATION RULES:
- ONLY cite benchmark papers that appear in the CONTEXT provided above. Do NOT invent or hallucinate citation IDs.
- When comparing writing quality or structure to venue standards, cite benchmark papers inline: [NL1], [PL1] etc.
- Format: "The notation conventions follow [NL3] which uses..." or "Unlike [PL2], the abstract lacks..."
- If no benchmark paper in context is relevant, do NOT fabricate a citation.
- Clarity findings may have fewer citations than other agents — this is acceptable for pure formatting/grammar issues.
- Use PAPER_LOCAL [PL#], PAPER_GLOBAL [PG#], NOT_PAPER_LOCAL [NL#].
"""


async def run_clarity_agent(
    latex: str,
    benchmarks: list[BenchmarkPaper],
    mode: str,
    rlog: ReviewLogger | None = None,
    on_event: AgentEventCallback | None = None,
    tracker: TokenTracker | None = None,
    context: str = "",
) -> tuple[list[AtomicStrength], list[AtomicFinding]]:
    async def emit(msg: str) -> None:
        print(f"[clarity] {msg}")
        if on_event:
            await on_event({"type": "agent_progress", "agent": "clarity", "message": msg})

    paper_excerpt = latex
    # VENDOR CHANGE: both collapse to the shipped text unless the
    # retrieval-context ablation is active. See base.agent_context_mode.
    system_prompt = with_grounding(
        with_self_score(agent_system_prompt(SYSTEM_PROMPT)))
    user_prompt = agent_user_prompt(context, paper_excerpt)

    await emit(f"Analyzing paper clarity ({len(paper_excerpt):,} chars)")
    if rlog:
        rlog.log_agent_start("clarity", len(paper_excerpt), 0)
        rlog.log_agent_prompt("clarity", system_prompt, user_prompt)

    await emit("Sending to AI for clarity analysis…")
    llm = get_llm()
    t0 = time.monotonic()
    full_text = await stream_llm(
        llm, [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        agent_name="clarity", on_event=on_event, tracker=tracker,
    )
    elapsed = time.monotonic() - t0

    await emit(f"AI responded in {elapsed:.1f}s — parsing…")
    if rlog:
        rlog.log_agent_response("clarity", full_text, elapsed)

    raw = safe_parse_json(full_text, expect_array=False)

    strengths = []
    for s in (raw.get("strengths", []) if isinstance(raw, dict) else []):
        if isinstance(s, dict):
            strengths.append(AtomicStrength(agent="clarity", significance=s.get("significance", "minor"), title=s.get("title", ""), body=s.get("body", ""), relatedBenchmarks=s.get("relatedBenchmarks", [])))
        elif isinstance(s, str):
            strengths.append(AtomicStrength(agent="clarity", significance="minor", title=s, body=s))

    weakness_list = raw.get("weaknesses", raw if isinstance(raw, list) else [])
    findings = []
    for i, f in enumerate(weakness_list, start=1):
        if not isinstance(f, dict):
            continue
        findings.append(AtomicFinding(id=f"clarity-{i}", agent="clarity", severity=f.get("severity", "minor"), title=f.get("title", "Untitled"), section=f.get("section", "Unknown"), line=f.get("line"), body=f.get("body", ""), fix=f.get("fix", ""), fixability=f.get("fixability", "moderate"), relatedBenchmarks=f.get("relatedBenchmarks", []), confidence=float(f.get("confidence", 0.7)), auto_fix_possible=bool(f.get("auto_fix_possible", False)), fix_category=f.get("fix_category")))

    sev = {}
    for f in findings:
        sev[f.severity] = sev.get(f.severity, 0) + 1
    sig = {}
    for s in strengths:
        sig[s.significance] = sig.get(s.significance, 0) + 1
    await emit(f"Strengths: {len(strengths)} ({', '.join(f'{v} {k}' for k,v in sig.items()) or 'none'}) | Weaknesses: {len(findings)} ({', '.join(f'{v} {k}' for k,v in sev.items()) or 'none'})")
    if rlog:
        rlog._write(f"\n  Strengths ({len(strengths)}):")
        for s in strengths:
            rlog._write(f"    + [{s.significance}] {s.title}")
        rlog.log_agent_findings("clarity", findings)
    # VENDOR CHANGE: the agent's own 1-5 rating, when asked for it.
    record_self_score("clarity", raw.get("dimension_score")
                      if isinstance(raw, dict) else None)
    return strengths, findings
