"""Fail if anything in the data path truncates review content.

Truncation is the failure mode this project keeps rediscovering the hard way:
reference abstracts cut to 400 chars, the paper's own abstract to 2000, the
dedup input's fix text to 200, the annotator's verbatim quote to 280. Each was
invisible in the output and each changed the result. So the rule is enforced
here rather than remembered.

Slices that limit a COUNT (`keywords[:5]`) or format a LOG LINE are allowed;
slices that shorten text on its way to a model or a human judge are not.

    python -m src.audit_truncation
"""
from __future__ import annotations

import re
import sys

from .common import REPO, load_config

# path -> line-substring that makes a slice acceptable there
_ALLOWED = {
    # ── count limits: cap how many ITEMS are used, never shorten text ────────
    "keywords if isinstance",   # keywords[:5]  — how many search passes to run
    "methods if isinstance",    # methods[:3]   — ditto
    "return tags[:",            # tags[:4]      — display tags on a benchmark card
    "names[:3]",                # authors "A, B, C et al." — Scholar-style short form
    "ids[1:]",                  # shuffle derangement rotation, not a slice of text
    "for s in strengths[:3]",   # section 1 lists 3 strength TITLES as a summary;
                                # section 2 lists every strength with its full body,
                                # so nothing is lost from the document

    # ── log / console formatting only ───────────────────────────────────────
    "rlog._write", "print(", "logger.", "_write(", "emit(",
    "abs_preview",              # feeds exactly one rlog._write
    "label = f\"{query[:80]}\"",  # console label for the search line
    "failures[:10]",            # prints the first few failures
    "missing[:3]", "\"\")[:40]",  # smoke-test failure display

    # ── identifiers, filenames, hashes — not content ────────────────────────
    "hexdigest()", "text[:50]", "[:120]",
    "re.sub(r\"[^\\w.=-]+\", \"_\", name)",  # filesystem name-length limit
    "sha[:10]",                 # short commit sha in a diff header

    # ── error messages ──────────────────────────────────────────────────────
    "raise ValueError", "str(e)[:", "[:300]!r",

    # ── display-only report columns ─────────────────────────────────────────
    "models'])[:", "title', '')[:", "[:5]}", "[:8]", "[:12]",
}

_SLICE = re.compile(r"\[:\s*\d+\s*\]")


def audit() -> list[tuple[str, int, str]]:
    cfg = load_config()
    offenders: list[tuple[str, int, str]] = []

    targets = list((REPO / "vendor" / "app" / "review").rglob("*.py"))
    targets += list((REPO / "src").glob("*.py"))
    for path in targets:
        if path.name == "audit_truncation.py":
            continue
        for i, line in enumerate(path.read_text().splitlines(), 1):
            stripped = line.strip()
            if not _SLICE.search(line) or stripped.startswith("#"):
                continue
            if any(tok in line for tok in _ALLOWED):
                continue
            offenders.append((str(path.relative_to(REPO)), i, stripped))

    # Config-level truncation switches
    if cfg["data"]["paper_token_budget"] is not None:
        offenders.append(("config.yaml", 0,
                          f"data.paper_token_budget = {cfg['data']['paper_token_budget']} "
                          f"— the single-agent baseline will receive a truncated paper"))
    return offenders


def main() -> int:
    offenders = audit()
    if offenders:
        print(f"TRUNCATION AUDIT FAILED — {len(offenders)} slice(s) in the data path:\n")
        for path, line, code in offenders:
            print(f"  {path}:{line}\n      {code}")
        print("\nIf one of these is a count limit or log formatting, add a marker to "
              "_ALLOWED in src/audit_truncation.py with a reason.")
        return 1
    print("TRUNCATION AUDIT PASSED — no content truncation in the data path")
    print("  checked: vendor/app/review/**, src/*.py, and config paper_token_budget")
    return 0


if __name__ == "__main__":
    sys.exit(main())
