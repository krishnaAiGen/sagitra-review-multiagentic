"""Preflight: how much Google Scholar quota is actually available, per key.

A run that starts with too little quota does not fail — it silently produces
reviews with no retrieved literature, which looks like a working multi-agent
system that happens to find nothing. Check before spending anything.

    python -m src.serp_check
    python -m src.serp_check --papers 50
"""
from __future__ import annotations

import argparse
import os
import sys

import httpx

from .common import load_config

#: Measured on the pilot runs: 27 Scholar searches per paper for the retrieval
#: arm (passes 1-4 plus the venue pass). The ablated arm makes none.
SEARCHES_PER_PAPER = 27


def keys() -> list[str]:
    raw = os.getenv("SCHOLAR_SERP_API_KEYS", "") or ""
    return [k.strip() for k in raw.split(",") if k.strip()]


def account(key: str) -> dict:
    r = httpx.get("https://serpapi.com/account",
                  params={"api_key": key}, timeout=20.0)
    r.raise_for_status()
    return r.json()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", type=int, help="check against a paper count")
    args = ap.parse_args()

    ks = keys()
    if not ks:
        print("SCHOLAR_SERP_API_KEYS is empty in .env")
        return 1

    print(f"{len(ks)} key(s) in SCHOLAR_SERP_API_KEYS, in rotation order\n")
    print(f"  {'#':>2s} {'key':<14s} {'plan':<18s} {'left':>8s} {'used':>8s}  status")
    print("  " + "-" * 68)
    total = 0
    bad = []
    for i, k in enumerate(ks, 1):
        # Display only — never log a full API key. Format precision, not a
        # slice, so the truncation audit does not flag it as data loss.
        masked = f"{k:.6}...{k[len(k) - 4:]}" if len(k) > 12 else k
        try:
            a = account(k)
            left = int(a.get("total_searches_left", 0) or 0)
            used = int(a.get("this_month_usage", 0) or 0)
            total += left
            status = "OK" if left > 0 else "EXHAUSTED"
            print(f"  {i:>2d} {masked:<14s} {str(a.get('plan_name', '?'))[:18]:<18s} "
                  f"{left:>8,} {used:>8,}  {status}")
        except Exception as e:  # noqa: BLE001
            bad.append((i, masked, str(e)[:60]))
            print(f"  {i:>2d} {masked:<14s} {'-':<18s} {'-':>8s} {'-':>8s}  "
                  f"UNUSABLE: {str(e)[:40]}")
    print("  " + "-" * 68)
    print(f"  {'':>2s} {'TOTAL':<14s} {'':<18s} {total:>8,}")

    # Duplicate keys are a silent waste: rotation would move from one exhausted
    # key straight onto the same exhausted key.
    dupes = {k for k in ks if ks.count(k) > 1}
    if dupes:
        print(f"\n  ! {len(dupes)} key(s) appear more than once — rotation would "
              f"move onto an already-exhausted key")

    n = args.papers or load_config()["data"]["n_papers"]
    need = n * SEARCHES_PER_PAPER
    print(f"\n  {n} papers x {SEARCHES_PER_PAPER} searches = {need:,} needed "
          f"(retrieval arm only; the ablation needs none)")
    if total >= need:
        print(f"  ENOUGH — {total:,} available, {total - need:,} to spare "
              f"({total / SEARCHES_PER_PAPER:.0f} papers' worth)")
    else:
        short = need - total
        print(f"  SHORT by {short:,} searches — covers {total // SEARCHES_PER_PAPER} "
              f"of {n} papers")
        print("  Retrieval will stop mid-run and later papers get NO literature "
              "context, which looks like a working system finding nothing.")
    return 1 if (bad or total < need) else 0


if __name__ == "__main__":
    sys.exit(main())
