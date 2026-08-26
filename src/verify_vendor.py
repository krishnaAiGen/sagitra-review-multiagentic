"""Drift check: prove vendor/ differs from the product only where documented.

`vendor/app/**` is a snapshot of the Sagitra review pipeline taken from
claude-latex at the commit in vendor/SOURCE_COMMIT. The paper's claim is "we
evaluated the production review pipeline, with these specific documented
deltas" — this is what makes that claim checkable rather than asserted.

Every vendored .py is compared byte-for-byte against `git show <sha>:<path>` in
the source repo. Files in EXPECTED_MODIFIED must differ; every other file must
be identical; and nothing may be present in one tree and missing from the other.

    python -m src.verify_vendor
    python -m src.verify_vendor --diff app/review/pipeline.py   # show one delta
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .common import REPO

VENDOR = REPO / "vendor"
SOURCE_REPO = Path("/Users/krishnayadav/Documents/test_projects/claude-latex")
SOURCE_PREFIX = "backend/"

# Each entry is a vendored path -> why it deviates from the product source.
# Anything not listed here MUST be byte-identical.
EXPECTED_MODIFIED: dict[str, str] = {
    **{f"app/review/agents/{a}.py":
       "Two lines: the system and user prompts are built by "
       "base.agent_system_prompt/agent_user_prompt instead of inline. Both are "
       "identity functions unless the retrieval-context ablation is active "
       "(vendor.agent_context: 'none'), in which case the CONTEXT block and the "
       "citation protocol are removed together. Prompt TEXT is unchanged."
       for a in ("novelty", "soundness", "rigor", "clarity")},
    "app/config.py":
        "SHIM, not a copy. The product's config raises at import time without "
        "JWT_SECRET/ADMIN_PASSWORD; this exposes only the 15 settings the review "
        "path reads, and hard-wires use_existing_cache=False.",
    "app/review/pipeline.py":
        "No-IO variant: Redis publish, six Postgres write blocks, the "
        "knowledge-base build, the record_usage billing loop, the 1.5s WebSocket "
        "sleep and the topic+venue-keyed cache are removed; returns a "
        "ReviewOutcome instead of None. No computation changed.",
    "app/review/agents/base.py":
        "stream_usage=True on ChatOpenAI + TokenTracker reads usage_metadata, so "
        "the four streaming specialist agents report real token counts instead "
        "of 0/0. Adds usage_payload().",
    "app/review/agents/meta_reviewer.py":
        "Additive iclr_rating (1-10) and iclr_decision, from the same rubric the "
        "single-agent baseline gets. verdict/overall untouched.",
    "app/review/schemas.py":
        "Two nullable fields on MetaRecommendation backing the above.",
    "app/review/benchmark_fetch.py":
        "OpenAlex replaces Google Scholar/SerpAPI (no 250-per-key quota, inline "
        "abstracts, source-id venue filtering). Adds a lock so the polite-pool "
        "throttle holds when papers are reviewed concurrently.",
    "app/review/review_logger.py":
        "Finding body and fix were clipped to 200 chars in the transcript — the "
        "record used to verify what each agent produced. Now full.",
    "app/review/venue_lookup.py":
        "BUG FIX: token_set_ratio scores 100 for any subset match, so ICLR "
        "resolved to the humanities journal 'Representations' and ICML to the "
        "Springer journal 'Machine Learning' — wrong venue standards fed to all "
        "five agents. Now requires comparable token counts.",
}


def source_file(rel: str) -> str | None:
    """Contents of `rel` at SOURCE_COMMIT, or None if absent there."""
    sha = (VENDOR / "SOURCE_COMMIT").read_text().strip()
    r = subprocess.run(
        ["git", "show", f"{sha}:{SOURCE_PREFIX}{rel}"],
        cwd=SOURCE_REPO, capture_output=True, text=True,
    )
    return r.stdout if r.returncode == 0 else None


def check() -> tuple[list[str], list[str]]:
    problems: list[str] = []
    notes: list[str] = []

    vendored = sorted(
        p.relative_to(VENDOR).as_posix()
        for p in VENDOR.rglob("*.py")
    )
    if not vendored:
        return ["vendor/ contains no Python files"], []

    for rel in vendored:
        local = (VENDOR / rel).read_text()
        upstream = source_file(rel)
        expected_diff = rel in EXPECTED_MODIFIED

        if upstream is None:
            if expected_diff:
                notes.append(f"{rel}: not in source (shim) — expected")
            elif local.strip() == "":
                notes.append(f"{rel}: empty package marker — ok")
            else:
                problems.append(f"{rel}: present in vendor/ but NOT in the source repo")
            continue

        identical = local == upstream
        if identical and expected_diff:
            problems.append(
                f"{rel}: listed as MODIFIED but is byte-identical to source — "
                f"the documented change was lost"
            )
        elif not identical and not expected_diff:
            problems.append(
                f"{rel}: differs from source but is NOT documented in "
                f"EXPECTED_MODIFIED — undocumented drift"
            )
        else:
            notes.append(f"{rel}: {'modified as documented' if expected_diff else 'verbatim'}")

    # Catch the reverse direction: a review-path module we forgot to vendor.
    missing = [
        rel for rel in ("app/review/schemas.py", "app/review/pipeline.py",
                        "app/review/benchmark_fetch.py", "app/review/venue_lookup.py",
                        "app/review/review_logger.py",
                        "app/review/agents/base.py", "app/review/agents/novelty.py",
                        "app/review/agents/soundness.py", "app/review/agents/rigor.py",
                        "app/review/agents/clarity.py", "app/review/agents/meta_reviewer.py")
        if rel not in vendored
    ]
    problems += [f"{m}: review-path module missing from vendor/" for m in missing]
    return problems, notes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff", help="print the diff for one vendored path")
    args = ap.parse_args()

    if not (VENDOR / "SOURCE_COMMIT").exists():
        print("vendor/SOURCE_COMMIT missing — cannot verify provenance")
        return 1
    sha = (VENDOR / "SOURCE_COMMIT").read_text().strip()

    if args.diff:
        upstream = source_file(args.diff)
        if upstream is None:
            print(f"{args.diff} does not exist at {sha[:10]} (it is a shim)")
            return 0
        import difflib
        local = (VENDOR / args.diff).read_text()
        sys.stdout.writelines(difflib.unified_diff(
            upstream.splitlines(keepends=True), local.splitlines(keepends=True),
            fromfile=f"source@{sha[:10]}/{args.diff}", tofile=f"vendor/{args.diff}",
        ))
        return 0

    if not SOURCE_REPO.exists():
        print(f"source repo not found at {SOURCE_REPO} — cannot verify. "
              f"This check needs the product checkout available locally.")
        return 1

    problems, notes = check()
    print(f"vendor/ provenance: claude-latex @ {sha[:12]}\n")
    for n in notes:
        print(f"  ok   {n}")
    if problems:
        print()
        for p in problems:
            print(f"  FAIL {p}")
        print(f"\n{len(problems)} problem(s). Either restore the file or document "
              f"the change in EXPECTED_MODIFIED.")
        return 1
    print(f"\nAll {len(notes)} files accounted for: "
          f"{len(EXPECTED_MODIFIED)} documented deltas, the rest verbatim.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
