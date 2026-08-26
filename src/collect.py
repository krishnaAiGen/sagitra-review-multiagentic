"""Stage 1 — pull ICLR submissions + human reviews from OpenReview, stratify, freeze.

PRD sections 4 and 5. Produces:
  data/papers/papers.json       frozen Paper records (the dataset)
  data/pdfs/<paper_id>.pdf      submission PDFs
  data/papers/manifest.json     seed, strata, counts, sha of the frozen set

Freeze semantics: once papers.json exists this refuses to overwrite it without
--refreeze. No paper may be added or removed after generation begins (PRD 4).

    python -m src.collect --scan      # counts per stratum, no writes
    python -m src.collect             # full pull + freeze
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import concurrent.futures as _cf
from collections import Counter, defaultdict
from pathlib import Path

from .common import data_dir, load_config, read_json, strata_order, write_json

# The outcome is encoded in the submission's `content.venue` string. Verified
# against ICLR 2026: "ICLR 2026 Oral" (224), "ICLR 2026 Poster" (5,127),
# "Submitted to ICLR 2026" (8,354 — these are the rejects), plus withdrawn
# (5,201) and desk-rejected (908), which are excluded. ICLR 2026 did not use a
# Spotlight tier; the marker is kept because ICLR 2025 and earlier did.
_TIER_MARKERS = [
    ("oral", "oral"),
    ("spotlight", "spotlight"),
    ("poster", "poster"),
]

# OpenReview throttles aggressive clients. Same pacing as the sibling scraper,
# which hit this in practice.
REQUEST_DELAY = 1.0   # seconds between papers
BATCH_SIZE = 10       # papers per batch
BATCH_PAUSE = 20      # seconds between batches


def build_client(baseurl: str = "https://api2.openreview.net"):
    import openreview

    user = os.getenv("OPENREVIEW_USERNAME")
    pwd = os.getenv("OPENREVIEW_PASSWORD")
    if not (user and pwd):
        raise RuntimeError(
            "OPENREVIEW_USERNAME/PASSWORD are required. OpenReview challenges "
            "anonymous 'notes' queries with 403 ChallengeRequiredError, so an "
            "authenticated client is not optional. See .env.example."
        )
    print(f"  authenticating to {baseurl} as {user}")
    return openreview.api.OpenReviewClient(baseurl=baseurl, username=user, password=pwd)


def get_value(content: dict, field: str, default=None):
    """Read content[field]['value'] safely (OpenReview API v2 shape)."""
    entry = (content or {}).get(field)
    if isinstance(entry, dict):
        return entry.get("value", default)
    return entry if entry is not None else default


def classify_tier(venue_str: str, decision_str: str | None) -> str | None:
    """Map a submission to one of oral/spotlight/poster/reject, or None to skip.

    None means "not a clean accept/reject" — withdrawn or desk-rejected papers,
    which have no meaningful reviewer signal and would pollute the strata.
    """
    v = (venue_str or "").lower()
    d = (decision_str or "").lower()
    blob = f"{v} {d}"

    if "withdraw" in blob or "desk" in blob:
        return None
    for marker, tier in _TIER_MARKERS:
        if marker in blob:
            return tier
    if "reject" in blob or "submitted to" in v:
        return "reject"
    return None


def fetch_submissions(client, venue_id: str) -> list:
    """Every submission under the venue, without replies.

    Uses the SUBMISSION INVITATION, not a venueid query. A venueid query for
    `ICLR.cc/2026/Conference` returns only ACCEPTED papers — rejects carry
    `.../Rejected_Submission` — so it would silently yield a dataset with no
    reject stratum at all. Verified against the live API: invitation gives
    19,814 notes, venueid gives 5,351.

    Replies are fetched per-paper later (see fetch_reviews): pulling
    directReplies for ~20k submissions to keep 100 is enormously wasteful.
    """
    print(f"  fetching submissions for {venue_id} (this takes ~30s) ...")
    notes, offset, page = [], 0, 1000
    while True:
        batch = client.get_notes(
            invitation=f"{venue_id}/-/Submission", offset=offset, limit=page
        )
        if not batch:
            break
        notes.extend(batch)
        offset += len(batch)
        print(f"    {len(notes)} ...", flush=True)
        if len(batch) < page:
            break
    print(f"  got {len(notes)} submissions")
    return notes


# Review body fields, in the order they are concatenated. ICLR 2026 uses the
# first four; the rest are aliases from earlier years, kept so a year change
# does not silently produce empty reviews.
_REVIEW_FIELDS = (
    "summary", "strengths", "weaknesses", "questions",
    "review", "main_review", "summary_of_the_review",
    "strength_and_weaknesses", "limitations",
)


def fetch_reviews(client, forum_id: str) -> list[dict]:
    """Official reviews for one submission, via a per-forum note fetch."""
    notes = client.get_notes(forum=forum_id)
    out: list[dict] = []
    for idx, n in enumerate(sorted(notes, key=lambda x: x.id)):
        invitations = getattr(n, "invitations", None) or []
        if not any("official_review" in i.lower() for i in invitations):
            continue
        content = n.content or {}

        parts = []
        for field in _REVIEW_FIELDS:
            val = get_value(content, field)
            if val and isinstance(val, str) and val.strip():
                parts.append(f"{field.replace('_', ' ').title()}: {val.strip()}")
        if not parts:
            continue

        rating_raw = None
        for field in ("rating", "overall_rating", "recommendation", "score"):
            rating_raw = get_value(content, field)
            if rating_raw is not None:
                break

        out.append({
            "review_id": n.id,
            "reviewer_index": len(out),
            "review_text": "\n\n".join(parts),
            "numeric_rating": parse_rating(rating_raw),
            "confidence": parse_rating(get_value(content, "confidence")),
        })
    return out


def parse_rating(raw) -> float | None:
    """ICLR ratings appear as 8, "8", or "8: accept, good paper"."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    head = s.split(":")[0].strip()
    try:
        return float(head)
    except ValueError:
        return None


#: OpenReview's client sets no socket timeout, so a stalled connection blocks
#: forever. Measured: a 50-paper pull hung on paper 41 for 15+ minutes with the
#: process alive and idle. Bounded here so one bad fetch costs a minute, not
#: the run.
_PDF_TIMEOUT = 60.0


def _bound_timeouts(client, seconds: float) -> None:
    """Put a socket timeout on the OpenReview client's session.

    The library exposes no timeout argument, so it is set on the underlying
    requests.Session via an adapter-level default. Best effort: if the internals
    change, the pull still works, it just loses the bound.
    """
    for attr in ("session", "_session"):
        sess = getattr(client, attr, None)
        if sess is None:
            continue
        orig = getattr(sess, "_pilot_orig_request", None) or sess.request

        def request(method, url, **kw):
            kw.setdefault("timeout", seconds)
            return orig(method, url, **kw)

        sess._pilot_orig_request = orig
        sess.request = request
        return


#: Hard wall-clock budget for one paper (reviews + PDF). The OpenReview client
#: exposes no timeout, so a stalled connection blocks the whole pull — measured:
#: a 50-paper pull sat on paper 41 for 15+ minutes with the process idle. Past
#: this the paper is SKIPPED and the next one is drawn from the same stratum, so
#: one bad fetch costs 90 seconds instead of the run.
_PAPER_BUDGET = 90.0

#: How many timeouts to absorb in one stratum before giving up on it. Past ~40
#: papers OpenReview starts refusing every request, and replacing a timed-out
#: paper with another that also times out is an unbounded retry loop. Stop,
#: freeze what was collected, and let a later --resume top up the remainder.
_MAX_SKIPS_PER_TIER = 3


def _fetch_one(client, note, tier, d, crossmodel_ids, pdf_dir, no_pdf):
    """Reviews + PDF for one paper. Run under a timeout by the caller."""
    content = note.content or {}
    reviews = fetch_reviews(client, note.id)
    ratings = [r["numeric_rating"] for r in reviews if r["numeric_rating"] is not None]
    pdf_ok = True if no_pdf else download_pdf(client, note, pdf_dir / f"{note.id}.pdf")
    return {
        "paper_id": note.id,
        "title": get_value(content, "title", "") or "",
        "abstract": get_value(content, "abstract", "") or "",
        "year": d["iclr_year"],
        "outcome": tier,
        "venue_string": get_value(content, "venue", "") or "",
        "avg_human_score": round(sum(ratings) / len(ratings), 3) if ratings else None,
        "human_reviews": reviews,
        "n_human_reviews": len(reviews),
        "pdf_path": f"pdfs/{note.id}.pdf" if pdf_ok else None,
        "forum_url": f"https://openreview.net/forum?id={note.id}",
        "in_crossmodel_subset": note.id in crossmodel_ids,
    }


def download_pdf(client, note, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    for attempt in range(3):
        try:
            _bound_timeouts(client, _PDF_TIMEOUT)
            # Keyword args on purpose: the signature is
            # get_attachment(field_name, id=None, ...) — passing (id, "pdf")
            # positionally silently sends the note id AS the field name.
            blob = client.get_attachment(field_name="pdf", id=note.id)
            if blob:
                dest.write_bytes(blob)
                return True
            return False
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                print(f"    ! pdf failed for {note.id}: {str(e)[:90]}")
                return False
            time.sleep(2 ** attempt)
    return False


def stratified_sample(pool: dict[str, list], strata: dict[str, int], seed: int
                      ) -> tuple[dict[str, list], list[str]]:
    """Draw `strata[tier]` papers per tier with a fixed seed. Returns (picks, warnings)."""
    rng = random.Random(seed)
    picks: dict[str, list] = {}
    warnings: list[str] = []
    for tier, want in strata.items():
        available = sorted(pool.get(tier, []), key=lambda n: n.id)  # deterministic order
        if len(available) < want:
            warnings.append(
                f"stratum {tier!r}: wanted {want}, only {len(available)} available"
            )
            picks[tier] = list(available)
        else:
            picks[tier] = rng.sample(available, want)
    return picks, warnings


def pilot_strata(strata: dict[str, int], n: int) -> dict[str, int]:
    """Scale the strata down to `n` papers, largest-remainder, min 1 per stratum.

    Keeps the accept/reject mix so a pilot is not accidentally all-rejects.
    """
    total = sum(strata.values())
    if n >= total:
        return dict(strata)
    tiers = list(strata)
    if n <= len(tiers):
        # Too few to fill every stratum — take one from each, richest first.
        order = sorted(tiers, key=lambda t: -strata[t])
        return {t: (1 if i < n else 0) for i, t in enumerate(order)}

    exact = {t: strata[t] * n / total for t in tiers}
    out = {t: max(1, int(exact[t])) for t in tiers}
    # Largest-remainder to hit exactly n.
    while sum(out.values()) > n:
        t = max(tiers, key=lambda t: (out[t] - exact[t], out[t]))
        if out[t] > 1:
            out[t] -= 1
    while sum(out.values()) < n:
        t = max(tiers, key=lambda t: exact[t] - out[t])
        out[t] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true",
                    help="report counts per stratum and exit without writing")
    ap.add_argument("--refreeze", action="store_true",
                    help="overwrite an existing frozen dataset (destroys comparability)")
    ap.add_argument("--no-pdf", action="store_true", help="skip PDF download")
    ap.add_argument("--pilot", type=int, metavar="N",
                    help="freeze only N papers for a dry run. Drawn with the same "
                         "seed as the full sample and taken from the front of each "
                         "stratum, so the pilot is a true SUBSET of the eventual "
                         "100 — reviews generated now carry over unchanged.")
    args = ap.parse_args()

    cfg = load_config()
    d = cfg["data"]
    papers_path = data_dir("papers") / "papers.json"
    manifest_path = data_dir("papers") / "manifest.json"

    if papers_path.exists() and not args.refreeze and not args.scan:
        prev = read_json(manifest_path) if manifest_path.exists() else {}
        print(f"FROZEN: {papers_path} already exists "
              f"({prev.get('n_papers', '?')} papers"
              f"{', pilot' if prev.get('pilot') else ''}).")
        if prev.get("pilot") and not args.pilot:
            print("\nThat freeze is a PILOT. Expanding it to the full sample is safe "
                  "— the pilot was drawn as a subset with the same seed, so every "
                  "review you already generated stays valid and `generate` will only "
                  "fill in the new papers. Re-run with --refreeze to expand.")
        else:
            print("The dataset is frozen once generation begins (PRD 4). Use "
                  "--refreeze only if no reviews have been generated yet.")
        return 1

    client = build_client()
    notes = fetch_submissions(client, d["venue_id"])

    # Bucket by outcome tier. content.venue alone encodes the outcome for ICLR
    # ("ICLR 2026 Oral" / "ICLR 2026 Poster" / "Submitted to ICLR 2026" for a
    # reject), so no decision reply is needed here — which is what lets the
    # submission fetch skip directReplies entirely.
    pool: dict[str, list] = defaultdict(list)
    skipped: Counter = Counter()
    for n in notes:
        venue_str = get_value(n.content or {}, "venue", "") or ""
        tier = classify_tier(venue_str, None)
        if tier is None:
            skipped[venue_str or "(no venue)"] += 1
            continue
        pool[tier].append(n)

    print("\n  pool by stratum:")
    for tier in strata_order():
        print(f"    {tier:10s}: {len(pool.get(tier, []))}")
    print(f"    (excluded {sum(skipped.values())}: "
          f"{', '.join(f'{c} {v!r}' for v, c in skipped.most_common(4))})")
    # A venue string we do not recognise is a silent dataset hole, so name it.
    unclassified = {v: c for v, c in skipped.items()
                    if "withdraw" not in v.lower() and "desk" not in v.lower()}
    if unclassified:
        print(f"    ! UNCLASSIFIED venue strings (not withdrawn/desk-rejected): "
              f"{unclassified}")

    if args.scan:
        print("\n  --scan: no files written")
        for tier, want in d["strata"].items():
            have = len(pool.get(tier, []))
            flag = "OK " if have >= want else "SHORT"
            print(f"    {flag} {tier:10s} need {want:3d}  have {have}")
        return 0

    # Always draw the FULL stratified sample first, then trim. Sampling `n`
    # directly would give a different draw, and the pilot would not be a subset
    # of the eventual 100 — so pilot reviews would have to be thrown away.
    picks, warnings = stratified_sample(pool, d["strata"], d["seed"])
    for w in warnings:
        print(f"  ! {w}")

    if args.pilot:
        take = pilot_strata(d["strata"], args.pilot)
        picks = {t: picks.get(t, [])[:k] for t, k in take.items() if k}
        print(f"\n  PILOT: {sum(len(v) for v in picks.values())} papers "
              f"({', '.join(f'{t} {len(v)}' for t, v in picks.items())})")
        print("  Drawn from the front of the full sample, so this is a true "
              "subset — expanding later keeps every review generated now.")

    # Tier-2 subset drawn from the frozen sample with the SAME seed, so it is
    # reproducible and a true subset (PRD 4).
    rng2 = random.Random(d["seed"])
    crossmodel_ids: set[str] = set()
    for tier, want in d["strata_crossmodel"].items():
        pool_t = picks.get(tier, [])
        take = min(want, len(pool_t))
        crossmodel_ids.update(n.id for n in rng2.sample(pool_t, take))

    pdf_dir = data_dir("pdfs")
    papers = []
    skipped_slow: list = []
    skipped_err: list = []
    total_todo = sum(len(v) for v in picks.values())
    done = 0
    # OpenReview has bot protection, and each paper is two calls (forum notes +
    # PDF). The sibling scraper pauses every 10 downloads for the same reason;
    # matching that keeps a 100-paper pull from tripping it.
    for tier, chosen in picks.items():
        # `chosen` is the quota; `spares` are the rest of the stratum, drawn
        # with the same seed, used only to replace a paper that times out.
        spares = [x for x in pool[tier] if x.id not in {c.id for c in chosen}]
        queue = list(chosen)
        want = len(chosen)
        got = 0
        tier_skips = 0
        while queue and got < want:
            n = queue.pop(0)
            # NOT a `with` block: the context manager calls shutdown(wait=True)
            # on exit, which blocks on the very thread the timeout is meant to
            # abandon — so `with` silently cancels the skip. One throwaway
            # executor per paper, never waited on.
            ex = _cf.ThreadPoolExecutor(max_workers=1)
            fut = ex.submit(_fetch_one, client, n, tier, d, crossmodel_ids,
                            pdf_dir, args.no_pdf)
            try:
                rec = fut.result(timeout=_PAPER_BUDGET)
            except _cf.TimeoutError:
                skipped_slow.append(n.id)
                tier_skips += 1
                if tier_skips >= _MAX_SKIPS_PER_TIER:
                    print(f"    !  {tier}: {tier_skips} consecutive timeouts — "
                          f"OpenReview is throttling. Stopping this stratum at "
                          f"{got}/{want} and freezing what we have.", flush=True)
                    ex.shutdown(wait=False)
                    break
                print(f"    !  SKIP {n.id} — no response in {_PAPER_BUDGET:.0f}s; "
                      f"taking the next {tier} instead", flush=True)
                if spares:
                    queue.append(spares.pop(0))
                ex.shutdown(wait=False)     # leak the blocked thread deliberately
                continue
            except Exception as e:                                # noqa: BLE001
                skipped_err.append((n.id, str(e)[:80]))
                print(f"    !  SKIP {n.id} — {str(e)[:70]}", flush=True)
                if spares:
                    queue.append(spares.pop(0))
                ex.shutdown(wait=False)
                continue
            ex.shutdown(wait=False)
            papers.append(rec)
            got += 1
            tier_skips = 0     # a success clears the streak
            done += 1
            print(f"    [{done:3d}/{total_todo}] [{tier:7s}] {n.id}  "
                  f"reviews={rec['n_human_reviews']:2d} avg={rec['avg_human_score']}  "
                  f"pdf={'ok' if rec['pdf_path'] else 'MISSING'}", flush=True)
            time.sleep(REQUEST_DELAY)
            if done % BATCH_SIZE == 0 and done < total_todo:
                print(f"    ... pausing {BATCH_PAUSE}s (OpenReview bot protection)", flush=True)
                time.sleep(BATCH_PAUSE)

    papers.sort(key=lambda p: (p["outcome"], p["paper_id"]))

    # Papers with no usable human review cannot contribute to any overlap
    # metric, so surface them loudly rather than letting them dilute the sample.
    no_reviews = [p["paper_id"] for p in papers if not p["human_reviews"]]
    no_pdf = [p["paper_id"] for p in papers if not p["pdf_path"]]

    write_json(papers_path, papers)
    manifest = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "venue_id": d["venue_id"],
        "iclr_year": d["iclr_year"],
        "seed": d["seed"],
        "strata_requested": d["strata"],
        "strata_actual": {t: sum(1 for p in papers if p["outcome"] == t)
                          for t in strata_order()},
        "n_papers": len(papers),
        "pilot": bool(args.pilot),
        "n_crossmodel": sum(1 for p in papers if p["in_crossmodel_subset"]),
        "papers_without_reviews": no_reviews,
        "papers_without_pdf": no_pdf,
        "warnings": warnings,
        "sha256": hashlib.sha256(
            json.dumps([p["paper_id"] for p in papers], sort_keys=True).encode()
        ).hexdigest()[:16],
    }
    write_json(data_dir("papers") / "manifest.json", manifest)

    print(f"\n  FROZEN {len(papers)} papers{' (PILOT)' if args.pilot else ''} -> {papers_path}")
    print(f"  strata: {manifest['strata_actual']}")
    print(f"  cross-model subset: {manifest['n_crossmodel']}")
    if no_reviews:
        print(f"  ! {len(no_reviews)} papers have NO human reviews — they cannot "
              f"contribute to any overlap metric: {no_reviews[:5]}")
    if no_pdf:
        print(f"  ! {len(no_pdf)} papers have NO pdf: {no_pdf[:5]}")
    print(f"  manifest sha: {manifest['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
