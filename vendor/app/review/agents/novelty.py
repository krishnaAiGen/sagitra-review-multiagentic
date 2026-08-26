"""Novelty dimension agent — evaluates novelty strengths AND weaknesses."""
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

SYSTEM_PROMPT = """You are a specialist peer reviewer focused on NOVELTY.
Evaluate the paper's novelty — BOTH what makes it original AND where it overlaps with prior work.

Output a single JSON object:

{
  "strengths": [
    {
      "significance": "groundbreaking|major|minor",
      "title": "one-line headline (max 80 chars)",
      "body": "2-3 sentence explanation. MUST cite benchmarks inline as [PL1], [PG3], [NL1] etc.",
      "relatedBenchmarks": ["PG3", "PL1"]
    }
  ],
  "weaknesses": [
    {
      "severity": "critical|major|minor|nit",
      "title": "one-line headline (max 80 chars)",
      "section": "section name",
      "line": null or integer,
      "body": "2-3 sentence explanation. MUST cite benchmarks inline as [PL1], [PG3] etc. when referencing methods, results, or standards from benchmark papers.",
      "fix": "concrete suggested change. Cite benchmark papers that demonstrate the fix (e.g., 'as done in [PL3]').",
      "fixability": "easy|moderate|hard",
      "relatedBenchmarks": ["PG3"],
      "confidence": 0.0-1.0
    }
  ]
}

Rules:
- Output ONLY the JSON object, no prose, no markdown fences.
- strengths: 2-7 findings. Do NOT pad with trivial observations.
- weaknesses: 2-7 findings. Do NOT fabricate issues. Prioritize critical/major.

CITATION RULES (MANDATORY):
- ONLY cite benchmark papers that appear in the CONTEXT provided above. Do NOT invent or hallucinate citation IDs.
- EVERY body field MUST cite at least one benchmark paper inline using the exact IDs from context (e.g., [PL1], [PG3], [NL1]).
- EVERY fix field MUST reference a benchmark paper that demonstrates the suggested approach.
- When mentioning methods/techniques, cite the benchmark paper from context that uses it.
- Format: "This lacks the rigor shown in [NL2] (Miao et al., 2024) which uses..." or "As demonstrated by [PL3]..."
- If no benchmark paper in context is relevant to a specific claim, do NOT fabricate a citation — just state the claim without a citation.
- A finding WITHOUT inline citations is acceptable ONLY if no benchmark in the provided context is relevant.
"""


async def run_novelty_agent(
    latex: str,
    benchmarks: list[BenchmarkPaper],
    mode: str,
    rlog: ReviewLogger | None = None,
    on_event: AgentEventCallback | None = None,
    tracker: TokenTracker | None = None,
    context: str = "",
) -> tuple[list[AtomicStrength], list[AtomicFinding]]:
    async def emit(msg: str) -> None:
        print(f"[novelty] {msg}")
        if on_event:
            await on_event({"type": "agent_progress", "agent": "novelty", "message": msg})

    paper_excerpt = latex
    # VENDOR CHANGE: both collapse to the shipped text unless the
    # retrieval-context ablation is active. See base.agent_context_mode.
    system_prompt = with_grounding(
        with_self_score(agent_system_prompt(SYSTEM_PROMPT)))
    user_prompt = agent_user_prompt(context, paper_excerpt)

    await emit(f"Analyzing paper against {len(benchmarks)} benchmarks ({len(paper_excerpt):,} chars)")
    if rlog:
        rlog.log_agent_start("novelty", len(paper_excerpt), len(benchmarks))
        rlog.log_agent_prompt("novelty", system_prompt, user_prompt)

    await emit("Sending to AI for novelty analysis…")
    llm = get_llm()
    t0 = time.monotonic()
    full_text = await stream_llm(
        llm, [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        agent_name="novelty", on_event=on_event, tracker=tracker,
    )
    elapsed = time.monotonic() - t0

    await emit(f"AI responded in {elapsed:.1f}s — parsing…")
    if rlog:
        rlog.log_agent_response("novelty", full_text, elapsed)

    raw = safe_parse_json(full_text, expect_array=False)

    # Parse strengths
    strengths = []
    for s in (raw.get("strengths", []) if isinstance(raw, dict) else []):
        if isinstance(s, dict):
            strengths.append(AtomicStrength(
                agent="novelty",
                significance=s.get("significance", "minor"),
                title=s.get("title", ""),
                body=s.get("body", ""),
                relatedBenchmarks=s.get("relatedBenchmarks", []),
            ))
        elif isinstance(s, str):
            strengths.append(AtomicStrength(agent="novelty", significance="minor", title=s, body=s))

    # Parse weaknesses
    weakness_list = raw.get("weaknesses", raw if isinstance(raw, list) else [])
    findings = []
    for i, f in enumerate(weakness_list, start=1):
        if not isinstance(f, dict):
            continue
        findings.append(AtomicFinding(
            id=f"novelty-{i}", agent="novelty",
            severity=f.get("severity", "minor"),
            title=f.get("title", "Untitled finding"),
            section=f.get("section", "Unknown"),
            line=f.get("line"), body=f.get("body", ""), fix=f.get("fix", ""),
            fixability=f.get("fixability", "moderate"),
            relatedBenchmarks=f.get("relatedBenchmarks", []),
            confidence=float(f.get("confidence", 0.7)),
        ))

    sev = {}
    for f in findings:
        sev[f.severity] = sev.get(f.severity, 0) + 1
    sev_str = ", ".join(f"{v} {k}" for k, v in sev.items()) if sev else "none"
    sig = {}
    for s in strengths:
        sig[s.significance] = sig.get(s.significance, 0) + 1
    sig_str = ", ".join(f"{v} {k}" for k, v in sig.items()) if sig else "none"
    await emit(f"Strengths: {len(strengths)} ({sig_str}) | Weaknesses: {len(findings)} ({sev_str})")
    if rlog:
        rlog._write(f"\n  Strengths ({len(strengths)}):")
        for s in strengths:
            rlog._write(f"    + [{s.significance}] {s.title}")
        rlog.log_agent_findings("novelty", findings)
    # VENDOR CHANGE: the agent's own 1-5 rating, when asked for it.
    record_self_score("novelty", raw.get("dimension_score")
                      if isinstance(raw, dict) else None)
    return strengths, findings
