"""Per-review file logger.

Creates a detailed .log file for each review run under backend/logs/reviews/.
Filename: ``{venue}-{timestamp}.log`` for easy identification.
Controlled by the REVIEW_LOG env var (default: false).
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.review.schemas import AtomicFinding, BenchmarkPaper, DimensionScore, MetaRecommendation

LOGS_DIR = Path(__file__).resolve().parents[2] / "logs" / "reviews"


def _slugify(text: str) -> str:
    """Convert text to a filesystem-safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    return text[:50]


class ReviewLogger:
    """Detailed per-review file logger.

    Writes to ``logs/reviews/{venue}-{timestamp}.log``.
    Logs every detail: API requests, LLM prompts, raw responses, parsed results.
    """

    def __init__(self, review_id: str, venue: str = "") -> None:
        self.review_id = review_id
        self.enabled = settings.debug_log
        self._logger: logging.Logger | None = None
        self._handler: logging.FileHandler | None = None
        self.log_path: Path | None = None

        if not self.enabled:
            return

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        venue_slug = _slugify(venue) if venue else "review"
        filename = f"{venue_slug}-{ts}.log"
        self.log_path = LOGS_DIR / filename

        self._logger = logging.getLogger(f"review.file.{review_id}")
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = False

        self._handler = logging.FileHandler(self.log_path, encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(self._handler)

    def _write(self, msg: str) -> None:
        if self._logger:
            self._logger.info(msg)

    def _ts(self) -> str:
        return datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def log_pipeline_start(self, venue: str, topic: str, mode: str, doc_len: int) -> None:
        self._write(
            "=" * 78 + "\n"
            f"REVIEW LOG\n"
            f"  Review ID : {self.review_id}\n"
            f"  Log file  : {self.log_path}\n"
            f"  Started   : {datetime.now(timezone.utc).isoformat()}\n"
            f"  Venue     : {venue}\n"
            f"  Topic     : {topic}\n"
            f"  Mode      : {mode}\n"
            f"  Doc length: {doc_len:,} chars\n"
            + "=" * 78
        )

    def log_pipeline_complete(self, total_findings: int, verdict: str, overall: float, elapsed_s: float) -> None:
        self._write(
            f"\n{'='*78}\n"
            f"[{self._ts()}] PIPELINE COMPLETE\n"
            f"  Total findings : {total_findings}\n"
            f"  Verdict        : {verdict}\n"
            f"  Overall score  : {overall:.1f}/5\n"
            f"  Duration       : {elapsed_s:.1f}s\n"
            f"{'='*78}"
        )

    def log_pipeline_error(self, error: Exception) -> None:
        self._write(
            f"\n{'='*78}\n"
            f"[{self._ts()}] PIPELINE ERROR\n"
            f"  {type(error).__name__}: {error}\n"
            f"{'='*78}"
        )

    # ── Benchmark fetch ───────────────────────────────────────────────────────

    def log_benchmark_request(self, topic: str) -> None:
        self._write(
            f"\n[{self._ts()}] BENCHMARK_FETCH — REQUEST\n"
            f"  Query: \"{topic}\"\n"
            f"  API: Google Scholar via SerpAPI"
        )

    def log_benchmark_retry(self, attempt: int, wait: int, status: int) -> None:
        self._write(
            f"\n[{self._ts()}] BENCHMARK_FETCH — {status} RATE LIMITED "
            f"(attempt {attempt}/3, retrying in {wait}s)"
        )

    def log_benchmark_response(self, papers: list[BenchmarkPaper], source: str, elapsed_ms: int) -> None:
        lines = [
            f"\n[{self._ts()}] BENCHMARK_FETCH — RESPONSE ({elapsed_ms}ms)",
            f"  Source: {source}",
            f"  Papers: {len(papers)}",
            f"  {'─'*50}",
        ]
        for p in papers:
            lines.append(
                f"  {p.id}: \"{p.title}\"\n"
                f"       Authors  : {p.authors}\n"
                f"       Venue    : {p.venue} ({p.year})\n"
                f"       Citations: {p.citations}\n"
                f"       Tags     : {', '.join(p.tags)}"
            )
        self._write("\n".join(lines))

    def log_benchmark_error(self, error: Exception) -> None:
        self._write(f"\n[{self._ts()}] BENCHMARK_FETCH — ERROR\n  {type(error).__name__}: {error}")

    # ── Agents ────────────────────────────────────────────────────────────────

    def log_agent_start(self, agent_name: str, excerpt_len: int, benchmarks_count: int) -> None:
        self._write(
            f"\n{'─'*78}\n"
            f"[{self._ts()}] AGENT {agent_name.upper()} — START\n"
            f"  Benchmarks    : {benchmarks_count}\n"
            f"  Paper excerpt : {excerpt_len} chars"
        )

    def log_agent_prompt(self, agent_name: str, system_prompt: str, user_prompt: str) -> None:
        self._write(
            f"\n[{self._ts()}] AGENT {agent_name.upper()} — PROMPT\n"
            f"  System prompt ({len(system_prompt)} chars):\n"
            f"  ┌{'─'*74}┐\n"
            f"{_indent(system_prompt, 4)}\n"
            f"  └{'─'*74}┘\n"
            f"  User prompt ({len(user_prompt)} chars):\n"
            f"  ┌{'─'*74}┐\n"
            f"{_indent(user_prompt, 4)}\n"
            f"  └{'─'*74}┘"
        )

    def log_agent_response(self, agent_name: str, raw_response: str, elapsed_s: float) -> None:
        self._write(
            f"\n[{self._ts()}] AGENT {agent_name.upper()} — LLM RESPONSE ({elapsed_s:.1f}s, {len(raw_response)} chars)\n"
            f"  ┌{'─'*74}┐\n"
            f"{_indent(raw_response, 4)}\n"
            f"  └{'─'*74}┘"
        )

    def log_agent_findings(self, agent_name: str, findings: list[AtomicFinding]) -> None:
        lines = [f"\n[{self._ts()}] AGENT {agent_name.upper()} — FINDINGS ({len(findings)})"]
        for f in findings:
            lines.append(
                f"  {f.id} [{f.severity.upper()}] {f.title}\n"
                f"       Section    : {f.section}\n"
                f"       Confidence : {f.confidence:.0%}\n"
                # VENDOR CHANGE: both were clipped to 200 chars with an ellipsis.
                # This transcript is the record used to verify what each agent
                # actually produced, so a clipped body means the audit trail
                # stops exactly where the reasoning gets specific.
                f"       Body       : {f.body}\n"
                f"       Fix        : {f.fix}\n"
                f"       Benchmarks : {', '.join(f.relatedBenchmarks) if f.relatedBenchmarks else '(none)'}"
            )
        self._write("\n".join(lines))

    def log_agent_error(self, agent_name: str, error: Exception) -> None:
        self._write(
            f"\n[{self._ts()}] AGENT {agent_name.upper()} — ERROR\n"
            f"  {type(error).__name__}: {error}"
        )

    # ── Meta-reviewer ─────────────────────────────────────────────────────────

    def log_meta_start(self, findings_count: int, scores: dict[str, DimensionScore]) -> None:
        score_str = "\n".join(f"    {k}: {v.score:.1f}/{v.of}" for k, v in scores.items())
        self._write(
            f"\n{'─'*78}\n"
            f"[{self._ts()}] META_REVIEWER — START\n"
            f"  Total findings : {findings_count}\n"
            f"  Dimension scores:\n{score_str}"
        )

    def log_meta_prompt(self, system_prompt: str, user_prompt: str) -> None:
        self._write(
            f"\n[{self._ts()}] META_REVIEWER — PROMPT\n"
            f"  System prompt ({len(system_prompt)} chars):\n"
            f"  ┌{'─'*74}┐\n"
            f"{_indent(system_prompt, 4)}\n"
            f"  └{'─'*74}┘\n"
            f"  User prompt ({len(user_prompt)} chars):\n"
            f"  ┌{'─'*74}┐\n"
            f"{_indent(user_prompt, 4)}\n"
            f"  └{'─'*74}┘"
        )

    def log_meta_response(self, raw_response: str, elapsed_s: float) -> None:
        self._write(
            f"\n[{self._ts()}] META_REVIEWER — LLM RESPONSE ({elapsed_s:.1f}s, {len(raw_response)} chars)\n"
            f"  ┌{'─'*74}┐\n"
            f"{_indent(raw_response, 4)}\n"
            f"  └{'─'*74}┘"
        )

    def log_meta_result(self, meta: MetaRecommendation) -> None:
        strengths = "\n".join(f"    + {s}" for s in meta.strengths)
        weaknesses = "\n".join(f"    - {w}" for w in meta.weaknesses)
        action_items = "\n".join(
            f"    [{a.get('label', '?')}] {', '.join(a.get('items', []))}"
            for a in meta.actionPlan
        )
        self._write(
            f"\n[{self._ts()}] META_REVIEWER — RESULT\n"
            f"  Verdict    : {meta.verdict}\n"
            f"  Overall    : {meta.overall:.1f}/5\n"
            f"  Confidence : {meta.confidence:.0%}\n"
            f"  Summary    : {meta.summary}\n"
            f"  Strengths:\n{strengths}\n"
            f"  Weaknesses:\n{weaknesses}\n"
            f"  Action plan:\n{action_items}"
        )

    # ── Token summary ──────────────────────────────────────────────────────────

    def log_token_summary(self, tracker) -> None:
        """Write token usage + cost breakdown to the log file."""
        s = tracker.summary()
        sources = tracker.by_source()
        lines = [
            f"  {'─'*50}",
            f"  TOKEN USAGE",
            f"    Total : {s['prompt_tokens']:,} in + {s['completion_tokens']:,} out = {s['total_tokens']:,} tokens",
            f"    Calls : {s['calls']}",
            f"    By source:",
        ]
        for src, d in sorted(sources.items()):
            total = d["prompt"] + d["completion"]
            lines.append(f"      {src:20s}: {d['prompt']:>8,} in + {d['completion']:>6,} out = {total:>8,}  (${d['cost']:.4f})")
        lines.append(f"  {'─'*50}")
        lines.append(f"  Estimated cost : ${s['total_cost']:.4f}")
        self._write("\n".join(lines))

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def close(self) -> None:
        if self._handler and self._logger:
            self._handler.flush()
            self._logger.removeHandler(self._handler)
            self._handler.close()


def _indent(text: str, spaces: int) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line for line in text.splitlines())
