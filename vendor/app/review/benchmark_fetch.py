"""Multi-pass benchmark paper retrieval via Google Scholar (SerpAPI) or OpenAlex,
with Semantic Scholar abstract enrichment.

Pass 1: title, venue-filtered  →  LLM filter
Pass 2: title only             →  LLM filter  (if target not met)
Pass 3: LLM reformulated queries → search → LLM filter  (if still not met)

OpenAlex returns abstracts inline (as an inverted index), so the Semantic Scholar
title-match pass is now a fallback for records that lack one rather than a
required hop for every paper.
Falls back to static seed papers when all sources fail.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import threading
import time
import unicodedata
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

import httpx
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.review.agents.base import (get_llm, invoke_with_fallback, TokenTracker,
                                    DEFAULT_MAX_TOKENS)
from app.review.schemas import BenchmarkPaper

if TYPE_CHECKING:
    from app.review.review_logger import ReviewLogger

EventCallback = Callable[[dict], Awaitable[None]]

_SS_MATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search/match"
_SS_FIELDS = "abstract,url,externalIds,title,venue"

# Anything shorter than this is a search-result snippet, not an abstract.
# Measured: Google Scholar excerpts are ~187 chars; real abstracts run 800-2000.
_ABSTRACT_SNIPPET_MAX = 400


# ─── VENDOR CHANGE: never cite the paper under review as its own benchmark ───
#
# Pass 1 searches the paper's exact title, so for any paper the indexes already
# know — every ICLR submission, since OpenReview is public and Scholar indexes
# it — the top hit IS the submission. Measured on run 20260822-153833: the LLM
# filter accepted "Neon: Negative Extrapolation From Self-Training Improves
# Image Generation" as benchmark PL1 of its own review, complete with an
# openreview.net link.
#
# That is contamination in both directions. The novelty agent is asked whether
# the work is novel while holding a copy of the work; and in a benchmark it
# means the retrieval stage can reach the paper's own public record — reviews,
# scores, decision — rather than the prior literature.
#
# Detection is layered because Scholar mangles titles: it truncates with "…",
# drops subtitles, and varies case and punctuation. Cheap exact checks run
# first; the fuzzy and abstract checks only run when those miss.
_SELF_TITLE_RATIO = 92      # rapidfuzz score above which two titles are one paper
_SELF_PREFIX_MIN = 30       # chars of agreeing prefix before truncation counts
_SELF_PREFIX_FRAC = 0.5     # ...and how much of the longer title it must cover
_SELF_ABSTRACT_MIN = 100    # chars of overlap needed before comparing abstracts
_SELF_ABSTRACT_RATIO = 90


def _norm_title(text: str) -> str:
    """Lowercase, strip accents, collapse everything that is not alphanumeric."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", stripped.lower()).split())


def _looks_truncated(text: str) -> bool:
    return bool(text) and text.rstrip().endswith(("…", "...", "..", "‥"))


def is_paper_under_review(candidate: dict, paper_title: str,
                          paper_abstract: str = "") -> str | None:
    """Reason this candidate IS the paper under review, or None if it is not.

    Returns the reason rather than a bool so the block can be logged with its
    justification — a silently dropped benchmark is as hard to audit as a
    silently included one.
    """
    cand_title = str(candidate.get("title") or "")
    a, b = _norm_title(cand_title), _norm_title(paper_title)
    if not a or not b:
        return None

    if a == b:
        return "exact title match"

    # Scholar truncates long titles with an ellipsis. A prefix match ONLY counts
    # when the candidate visibly ends in one: plenty of genuine prior work has a
    # title that is a prefix of the paper's ("Scaling Laws for Neural Language
    # Models" under "...Revisited" scores 0.80 on length alone), and dropping
    # the key related work would make the novelty agent call the paper novel for
    # the wrong reason. Silent renames are left to the abstract check below.
    short, long = sorted((a, b), key=len)
    if (_looks_truncated(cand_title) and long.startswith(short)
            and len(short) >= _SELF_PREFIX_MIN
            and len(short) / len(long) >= _SELF_PREFIX_FRAC):
        return f"ellipsis-truncated title ({len(short)}/{len(long)} chars)"

    try:
        from rapidfuzz import fuzz
        score = fuzz.ratio(a, b)
        if score >= _SELF_TITLE_RATIO:
            return f"title similarity {score:.0f}/100"
    except ImportError:      # rapidfuzz is a hard dependency; never expected
        pass

    # Renamed between preprint and submission: the titles differ but the text
    # does not. Scholar's snippet is the abstract's opening, so comparing the
    # overlapping prefix catches it without needing a second fetch.
    snippet = str(candidate.get("snippet") or candidate.get("abstract") or "")
    if snippet and paper_abstract:
        n = min(len(snippet), len(paper_abstract))
        if n >= _SELF_ABSTRACT_MIN:
            try:
                from rapidfuzz import fuzz
                score = fuzz.ratio(_norm_title(snippet[:n]),
                                   _norm_title(paper_abstract[:n]))
                if score >= _SELF_ABSTRACT_RATIO:
                    return f"abstract opening matches {score:.0f}/100"
            except ImportError:
                pass
    return None


def drop_self_retrievals(candidates: list[dict], paper_title: str,
                         paper_abstract: str = "",
                         rlog: "ReviewLogger | None" = None) -> list[dict]:
    """Remove the paper under review from a candidate list, loudly."""
    kept = []
    for c in candidates:
        reason = is_paper_under_review(c, paper_title, paper_abstract)
        if reason:
            # `:.70` is a format precision, not a slice — only this console line
            # is shortened; the dropped record is logged in full below.
            print(f"[benchmark]   BLOCKED self-retrieval: "
                  f"\"{str(c.get('title') or ''):.70}\" — {reason}")
            if rlog:
                rlog._write(f"  BLOCKED self-retrieval: {c.get('title')!r} "
                            f"({reason}) link={c.get('link')!r}")
            continue
        kept.append(c)
    return kept


# ─── Google Scholar via SerpAPI ──────────────────────────────────────────────
# Restored as the default search backend. Scholar's source:"..." operator is a
# real venue-aware filter; OpenAlex has no equivalent on /works (every
# display_name filter form returns HTTP 400, so venue filtering there means
# resolving a source id first, which matches far less).
#
# The cost is quota: ~27 searches per review, so one 250-search SerpAPI key
# covers about 9 papers. Keys are rotated as each is exhausted and the run fails
# loudly when they are all gone, rather than silently degrading to no retrieval
# — which would look like a working review built on nothing.

_SERP_URL = "https://serpapi.com/search.json"
_serp_key_idx = 0
_serp_used = 0
_serp_lock = threading.Lock()


def _serp_keys() -> list[str]:
    raw = getattr(settings, "scholar_serp_api_keys", "") or ""
    return [k.strip() for k in raw.split(",") if k.strip()]


def _build_venue_query(query: str, venue: str | None) -> str:
    """Google Scholar query with the source: operator for venue filtering."""
    if venue:
        return f'{query} source:"{venue}"'
    return query


def _search_google_scholar(
    query: str,
    num: int = 10,
    rlog: ReviewLogger | None = None,
    pass_label: str = "",
    venue: str | None = None,
) -> list[dict]:
    """Search Google Scholar. Returns the same normalized dicts as OpenAlex."""
    global _serp_key_idx, _serp_used
    keys = _serp_keys()
    if not keys:
        print("[benchmark] ✗ No SCHOLAR_SERP_API_KEYS set — skipping Google Scholar")
        return []

    q = _build_venue_query(query, venue)
    print(f"[benchmark] → Google Scholar: '{q[:90]}'...")
    if rlog:
        rlog._write(
            f"\n[{rlog._ts()}] GOOGLE_SCHOLAR — {pass_label or 'QUERY'}\n"
            f"  Query: \"{q}\"\n  Venue filter: {venue or '(none)'}\n"
            f"  Max results: {num}"
        )

    t0 = time.monotonic()
    data = None
    while True:
        with _serp_lock:
            if _serp_key_idx >= len(keys):
                print(f"[benchmark] ✗ ALL {len(keys)} SerpAPI keys exhausted after "
                      f"{_serp_used} searches — retrieval cannot continue")
                if rlog:
                    rlog._write(f"  SERPAPI QUOTA EXHAUSTED after {_serp_used} searches")
                return []
            key, idx = keys[_serp_key_idx], _serp_key_idx
        try:
            resp = httpx.get(_SERP_URL, params={
                "engine": "google_scholar", "q": q, "hl": "en",
                "num": min(num, 20), "api_key": key,
            }, timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as e:
            # 401/403 mean the key itself is bad — revoked, mistyped, or out of
            # quota on a plan that answers with a status rather than a message.
            # Rotate rather than kill retrieval: with several keys in play, one
            # bad entry should cost that key, not the run.
            if e.response.status_code in (401, 403, 429):
                with _serp_lock:
                    if _serp_key_idx == idx:
                        _serp_key_idx += 1
                        print(f"[benchmark] SerpAPI key {idx + 1}/{len(keys)} "
                              f"rejected (HTTP {e.response.status_code}) — "
                              f"rotating to key {_serp_key_idx + 1}")
                continue
            print(f"[benchmark] ✗ Google Scholar request failed: {e}")
            return []
        except httpx.TimeoutException as e:
            print(f"[benchmark] ✗ Google Scholar request failed: {e}")
            return []

        err = (data or {}).get("error", "")
        if err and ("run out" in err.lower() or "quota" in err.lower()
                    or "exceeded" in err.lower()):
            with _serp_lock:
                if _serp_key_idx == idx:          # first thread to notice rotates
                    _serp_key_idx += 1
                    print(f"[benchmark] SerpAPI key {idx + 1}/{len(keys)} exhausted "
                          f"— rotating to key {_serp_key_idx + 1}")
            continue
        if err:
            print(f"[benchmark] ✗ SerpAPI error: {err[:120]}")
            return []
        break

    with _serp_lock:
        _serp_used += 1
    elapsed = time.monotonic() - t0

    organic = (data or {}).get("organic_results", []) or []
    print(f"[benchmark] ✓ Google Scholar: {len(organic)} results in {elapsed:.1f}s "
          f"(serp searches used this run: {_serp_used})")
    if rlog:
        rlog._write(f"  Response: {len(organic)} results in {elapsed:.1f}s")

    papers = []
    for item in organic:
        # Scholar packs "authors - venue, year - publisher" into one summary
        # string; this parsing is the product's original, kept verbatim.
        pub_info = item.get("publication_info", {})
        summary = pub_info.get("summary", "")
        authors_part = summary.split(" - ")[0] if " - " in summary else ""

        year = None
        for part in summary.split(" - "):
            for token in part.replace(",", " ").split():
                if token.isdigit() and 1900 < int(token) <= 2030:
                    year = int(token)
                    break
            if year:
                break

        venue_name = ""
        segments = summary.split(" - ")
        if len(segments) >= 2:
            for token in segments[1].split(","):
                token = token.strip()
                if not (token.isdigit() or ("." in token and token.replace(".", "").isdigit())):
                    venue_name = token
                    break

        citations = 0
        cited_by = item.get("inline_links", {}).get("cited_by", {})
        if isinstance(cited_by, dict):
            citations = cited_by.get("total", 0)

        title = item.get("title", "Unknown")
        snippet = item.get("snippet", "")
        papers.append({
            "title": title, "authors": authors_part, "venue": venue_name,
            "year": year or 2023, "citations": citations,
            "snippet": snippet, "link": item.get("link", ""),
            "_source": "google_scholar",
        })
        if rlog:
            rlog._write(f"    {len(papers)}. \"{title}\" — {authors_part} "
                        f"({venue_name}, {year or '?'}) [{citations} cit.]")
    return papers


def _search(query: str, num: int = 10, rlog: ReviewLogger | None = None,
            pass_label: str = "", venue: str | None = None) -> list[dict]:
    """Dispatch to the configured search backend."""
    if getattr(settings, "search_backend", "google_scholar") == "openalex":
        return _search_openalex(query, num, rlog, pass_label, venue)
    return _search_google_scholar(query, num, rlog, pass_label, venue)


def serp_searches_used() -> int:
    return _serp_used


# ─── OpenAlex ────────────────────────────────────────────────────────────────
# Replaces Google Scholar via SerpAPI. OpenAlex is keyless, has no per-key search
# quota (polite pool ~100k/day when a mailto is supplied), and returns structured
# records — inverted-index abstracts, DOIs and stable work IDs — instead of
# scraped snippets and a free-text "authors - venue, year" blob that had to be
# regex-parsed. Venue filtering moves from Google's `source:"…"` query operator
# to a real filter parameter.

_OPENALEX_URL = "https://api.openalex.org/works"
_OPENALEX_SOURCES_URL = "https://api.openalex.org/sources"
_OPENALEX_MIN_INTERVAL = 0.11  # polite pool allows ~10 req/s
# VENDOR CHANGE: was 30.0. In the first pilot a third of all OpenAlex calls
# returned in exactly 31-32s — a 30s timeout followed by a fast retry — and
# retrieval consumed 876s, 52% of the whole review. Anonymous-pool requests
# stall; a shorter timeout makes the retry cheap, and OPENALEX_MAILTO (below)
# moves us into the polite pool where the stalls mostly stop.
_OPENALEX_TIMEOUT = 12.0
_last_openalex_call = 0.0
# VENDOR CHANGE: in the product one process serves one review at a time, so a
# bare module global was enough to pace requests. The benchmark runs several
# papers concurrently and every search goes through asyncio.to_thread, so
# read-modify-write on _last_openalex_call races and the polite-pool rate gets
# exceeded — which OpenAlex answers with 429s. A threading lock restores the
# guarantee without changing the pacing.
_openalex_lock = threading.Lock()

# venue name -> OpenAlex source id ("S4306419637"), or None if unresolvable.
# Resolved once per process; the mapping is stable.
_source_id_cache: dict[str, str | None] = {}


def _openalex_params(extra: dict) -> dict:
    """Common query params.

    Deliberately does NOT send `api_key`. OpenAlex's free pool covers this
    workload, and an api_key that is absent, stale or wrong makes every single
    request fail with 401 — whereas supplying only a `mailto` puts us in the
    polite pool (~100k/day) with no such failure mode.
    """
    params = dict(extra)
    mailto = getattr(settings, "openalex_mailto", "") or ""
    if mailto:
        params["mailto"] = mailto
    return params


def _openalex_get(url: str, params: dict, rlog: ReviewLogger | None = None,
                  label: str = "") -> dict | None:
    """GET with polite-pool throttling and retry. Returns None on failure."""
    global _last_openalex_call
    for attempt in range(3):
        # Runs in a worker thread (every caller wraps it in asyncio.to_thread),
        # so a blocking sleep is fine here. The lock makes the
        # read-sleep-write sequence atomic across concurrently-reviewed papers;
        # without it two threads both see a stale timestamp and fire together.
        with _openalex_lock:
            wait = _OPENALEX_MIN_INTERVAL - (time.monotonic() - _last_openalex_call)
            if wait > 0:
                time.sleep(wait)
            _last_openalex_call = time.monotonic()
        try:
            resp = httpx.get(url, params=params, timeout=_OPENALEX_TIMEOUT)
            if resp.status_code in (429, 500, 502, 503):
                raise httpx.HTTPStatusError(
                    f"status {resp.status_code}", request=resp.request, response=resp
                )
            resp.raise_for_status()
            return resp.json()
        except (httpx.TimeoutException, httpx.HTTPStatusError, ValueError) as e:
            if attempt == 2:
                print(f"[benchmark] ✗ OpenAlex request failed{f' ({label})' if label else ''}: {e}")
                if rlog:
                    rlog._write(f"  FAILED after 3 attempts: {e}")
                return None
            time.sleep(2 ** attempt)
    return None


def _resolve_source_id(venue: str, rlog: ReviewLogger | None = None) -> str | None:
    """Map a venue name to its OpenAlex source id.

    OpenAlex has no `display_name` filter on /works — filtering by venue name
    directly returns HTTP 400. The supported path is to resolve the name to a
    source id via /sources and filter on that id.
    """
    key = venue.strip().lower()
    if key in _source_id_cache:
        return _source_id_cache[key]

    data = _openalex_get(
        _OPENALEX_SOURCES_URL,
        _openalex_params({"search": venue, "per_page": 1}),
        rlog, label=f"source lookup {venue!r}",
    )
    results = (data or {}).get("results") or []
    source_id = None
    if results:
        raw_id = results[0].get("id", "")           # "https://openalex.org/S4306419637"
        source_id = raw_id.rsplit("/", 1)[-1] or None
        print(f"[benchmark] OpenAlex venue {venue!r} → source {source_id} "
              f"({results[0].get('display_name')})")
    else:
        print(f"[benchmark] ✗ OpenAlex could not resolve venue {venue!r} — searching unrestricted")

    _source_id_cache[key] = source_id
    return source_id


def _reconstruct_abstract(inverted_index: dict | None) -> str:
    """OpenAlex ships abstracts as {word: [positions]}. Rebuild the prose."""
    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    # Full abstract, uncapped: it is the only thing known about a reference
    # paper (full texts are never fetched), so truncating it discards the
    # results and limitations a reviewer would actually compare against.
    return " ".join(word for _, word in positions)


def _openalex_authors(work: dict) -> str:
    """Match Google Scholar's short "A Smith, B Doe et al." author string."""
    names = [
        (a.get("author") or {}).get("display_name", "")
        for a in (work.get("authorships") or [])
    ]
    names = [n for n in names if n]
    if not names:
        return ""
    if len(names) > 3:
        return ", ".join(names[:3]) + " et al."
    return ", ".join(names)


def _openalex_link(work: dict) -> str:
    doi = work.get("doi")
    if doi:
        return doi if doi.startswith("http") else f"https://doi.org/{doi}"
    landing = ((work.get("primary_location") or {}).get("landing_page_url"))
    return landing or work.get("id", "")


def _search_openalex(
    query: str,
    num: int = 10,
    rlog: ReviewLogger | None = None,
    pass_label: str = "",
    venue: str | None = None,
) -> list[dict]:
    """Search OpenAlex. Returns the same normalized paper dicts the Google
    Scholar adapter used to return, so `_normalize_paper`, the LLM filters and
    the PL/PG/PM/NL bucketing are unchanged.

    `venue` applies a source-name filter, taking the place of Google's
    `source:"…"` operator — this is what distinguishes a paper_local hit from a
    paper_global one, so it must stay a real restriction, not a hint in the query.
    """
    label = f"{query[:80]}" + (f' in "{venue}"' if venue else "")
    print(f"[benchmark] → OpenAlex: '{label}'...")

    params: dict = {
        "search": query,
        "per_page": min(max(num, 1), 50),
        "select": "id,doi,title,publication_year,cited_by_count,authorships,"
                  "primary_location,abstract_inverted_index",
    }
    source_id = _resolve_source_id(venue, rlog) if venue else None
    if source_id:
        # `locations` rather than `primary_location`: an ICLR paper's primary
        # location is often arXiv or OpenReview, so filtering on the primary
        # alone drops most of the venue's own papers.
        params["filter"] = f"locations.source.id:{source_id}"

    if rlog:
        rlog._write(
            f"\n[{rlog._ts()}] OPENALEX — {pass_label or 'QUERY'}\n"
            f"  Query: \"{query}\"\n"
            f"  Venue filter: {venue or '(none)'}{f' [{source_id}]' if source_id else ''}\n"
            f"  Max results: {num}"
        )

    t0 = time.monotonic()
    data = _openalex_get(_OPENALEX_URL, _openalex_params(params), rlog, label=pass_label)
    if data is None:
        return []

    elapsed = time.monotonic() - t0
    results = (data or {}).get("results", []) or []
    print(f"[benchmark] ✓ OpenAlex: {len(results)} results in {elapsed:.1f}s")

    if rlog:
        rlog._write(f"  Response: {len(results)} results in {elapsed:.1f}s")

    papers = []
    for work in results:
        title = work.get("title") or "Unknown"
        authors_part = _openalex_authors(work)
        source = (work.get("primary_location") or {}).get("source") or {}
        venue_name = source.get("display_name", "") or ""
        year = work.get("publication_year")
        citations = work.get("cited_by_count", 0) or 0
        # The full abstract stands in for Scholar's snippet — strictly more
        # signal for the LLM relevance filter downstream.
        snippet = _reconstruct_abstract(work.get("abstract_inverted_index"))
        link = _openalex_link(work)

        papers.append({
            "title": title,
            "authors": authors_part,
            "venue": venue_name,
            "year": year or 2023,
            "citations": citations,
            "snippet": snippet,
            "link": link,
            "_source": "openalex",
        })

        if rlog:
            rlog._write(f"    {len(papers)}. \"{title}\" — {authors_part} ({venue_name}, {year or '?'}) [{citations} cit.]")
            if snippet:
                rlog._write(f"       Abstract: {snippet[:150]}{'…' if len(snippet) > 150 else ''}")

    return papers


# ─── Semantic Scholar abstract enrichment ────────────────────────────────────

async def _fetch_ss_abstract(title: str, rlog: ReviewLogger | None = None) -> dict | None:
    """Look up a paper by title on Semantic Scholar and return abstract + URL."""
    headers: dict[str, str] = {"User-Agent": "academic-os-review/1.0"}
    if settings.semantic_scholar_api_key:
        headers["x-api-key"] = settings.semantic_scholar_api_key

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                _SS_MATCH_URL,
                params={"query": title, "fields": _SS_FIELDS},
                headers=headers,
            )
            if resp.status_code == 404:
                return None
            if resp.status_code == 429:
                return None
            resp.raise_for_status()
            data = resp.json()

        # The match endpoint returns {"data": [{...}]}
        papers = data.get("data", [])
        if not papers:
            return None
        paper = papers[0]

        result = {
            "abstract": paper.get("abstract") or "",
            "url": paper.get("url") or "",
            "venue": paper.get("venue") or "",
        }

        # Build best link: prefer DOI, then SS URL
        ext_ids = paper.get("externalIds") or {}
        if ext_ids.get("DOI"):
            result["doi_link"] = f"https://doi.org/{ext_ids['DOI']}"

        if rlog:
            abs_preview = (result["abstract"][:100] + "…") if len(result["abstract"]) > 100 else result["abstract"]
            rlog._write(f"      SS match: \"{paper.get('title', '?')}\" — abstract: {abs_preview or '(none)'}")

        return result
    except Exception:
        return None


async def _enrich_with_abstracts(
    papers: list[BenchmarkPaper],
    rlog: ReviewLogger | None = None,
    on_event: EventCallback | None = None,
) -> list[BenchmarkPaper]:
    """Fill in abstracts from Semantic Scholar for papers that still lack one.

    OpenAlex supplies an abstract for most works inline, so this is now a
    gap-filler rather than a hop every paper makes — which cuts a few hundred
    rate-limited requests out of a typical run.
    """
    if not papers:
        return papers

    # Missing OR merely a snippet. Google Scholar returns ~187-char excerpts
    # ending in "…", not abstracts; OpenAlex returns the real thing at 800-2000
    # chars. Triggering only on empty would leave every Scholar-sourced paper
    # with a truncated snippet — silently undoing the decision to stop
    # truncating reference abstracts, since the digest is the only channel by
    # which any of this reaches the reviewing agents.
    missing = [p for p in papers
               if len((p.abstract or "").strip()) < _ABSTRACT_SNIPPET_MAX]
    if not missing:
        print(f"[benchmark] ✓ All {len(papers)} papers already have abstracts — skipping Semantic Scholar")
        if rlog:
            rlog._write(f"\n[{rlog._ts()}] ABSTRACT_ENRICHMENT — skipped, all {len(papers)} already enriched")
        return papers

    print(f"[benchmark] Enriching {len(missing)}/{len(papers)} papers missing abstracts from Semantic Scholar...")
    if on_event:
        await on_event({"type": "benchmark_progress", "stage": "benchmark_fetch",
                        "message": f"Fetching abstracts for {len(missing)} papers from Semantic Scholar…"})

    if rlog:
        rlog._write(f"\n[{rlog._ts()}] ABSTRACT_ENRICHMENT — {len(missing)}/{len(papers)} papers missing abstracts")

    # Process in batches of 5 to respect rate limits
    batch_size = 5
    for i in range(0, len(missing), batch_size):
        batch = missing[i:i + batch_size]
        tasks = [_fetch_ss_abstract(p.title, rlog) for p in batch]
        results = await asyncio.gather(*tasks)

        for paper, result in zip(batch, results):
            if result:
                if result.get("abstract"):
                    paper.abstract = result["abstract"]
                if result.get("doi_link"):
                    paper.link = result["doi_link"]
                elif result.get("url"):
                    paper.link = result["url"]
                # Prefer a fuller venue name from SS over a truncated one
                ss_venue = result.get("venue", "")
                if ss_venue and "…" not in ss_venue and len(ss_venue) > len(paper.venue):
                    paper.venue = ss_venue

        # Small delay between batches
        if i + batch_size < len(papers):
            await asyncio.sleep(0.5)

    enriched_count = sum(1 for p in papers if p.abstract)
    print(f"[benchmark] ✓ Enriched {enriched_count}/{len(papers)} papers with abstracts")
    if on_event:
        await on_event({"type": "benchmark_progress", "stage": "benchmark_fetch",
                        "message": f"Got abstracts for {enriched_count}/{len(papers)} papers"})

    if rlog:
        rlog._write(f"  Enriched: {enriched_count}/{len(papers)} papers have abstracts")

    return papers


# ─── Paper normalization ─────────────────────────────────────────────────────

def _normalize_paper(raw: dict, index: int) -> dict:
    title = str(raw.get("title", "Unknown")).strip()
    authors = str(raw.get("authors", "")).strip()
    venue = str(raw.get("venue", "")).strip()
    try:
        year = int(raw.get("year", 2023))
    except (ValueError, TypeError):
        year = 2023
    try:
        citations = int(raw.get("citations", 0))
    except (ValueError, TypeError):
        citations = 0
    return {
        "index": index, "title": title, "authors": authors, "venue": venue,
        "year": year, "citations": citations, "source": raw.get("_source", "unknown"),
        "snippet": raw.get("snippet", ""), "link": raw.get("link", ""),
    }


# ─── LLM: filter relevant papers ────────────────────────────────────────────

_FILTER_SYSTEM = """You are an academic paper reviewer assistant.
Given a paper title, abstract, and target venue, select which candidate papers are relevant
benchmarks for the review — papers reviewers would expect cited, compared against,
or discussed.

Return ONLY a JSON array of candidate numbers (1-indexed). Example: [1, 3, 5]
If none are relevant, return [].
No prose, no markdown fences — only the JSON array."""


async def _llm_filter_papers(
    candidates: list[dict],
    paper_title: str,
    venue: str,
    seen_titles: set[str],
    rlog: ReviewLogger | None = None,
    tracker: TokenTracker | None = None,
    context_type: str = "paper_global",
    id_prefix: str = "PG",
    abstract: str = "",
) -> list[BenchmarkPaper]:
    # VENDOR CHANGE: drop the paper under review BEFORE the LLM sees it, so it
    # cannot be selected and we do not pay to have it considered.
    candidates = drop_self_retrievals(candidates, paper_title, abstract, rlog)

    unique = []
    for c in candidates:
        norm = _normalize_paper(c, len(unique) + 1)
        title_key = norm["title"].lower().strip()
        if title_key and title_key not in seen_titles and title_key != "unknown":
            unique.append(norm)

    if not unique:
        print("[benchmark]   No unique candidates after dedup — skipping LLM filter")
        return []

    print(f"[benchmark]   LLM filtering {len(unique)} candidates...")

    lines = []
    for i, p in enumerate(unique, 1):
        lines.append(f'{i}. "{p["title"]}" by {p["authors"]} ({p["venue"]}, {p["year"]}) — {p["citations"]} citations')

    abstract_line = f"\nAbstract: {abstract}\n" if abstract else "\n"
    user_msg = (
        f'Paper under review: "{paper_title}"{abstract_line}'
        f"Submitted to: {venue}\n\n"
        f"Candidates:\n" + "\n".join(lines)
    )

    if rlog:
        rlog._write(
            f"\n[{rlog._ts()}] LLM_FILTER — REQUEST ({len(unique)} candidates)\n"
            f"  ┌─ SYSTEM PROMPT ─────────────────────────────────────────────────────┐\n"
            f"{_indent_text(_FILTER_SYSTEM, 4)}\n"
            f"  └────────────────────────────────────────────────────────────────────┘\n"
            f"  ┌─ USER PROMPT ──────────────────────────────────────────────────────┐\n"
            f"{_indent_text(user_msg, 4)}\n"
            f"  └────────────────────────────────────────────────────────────────────┘"
        )

    # Use light model for filtering — simple selection task
    llm = get_llm(model=settings.light_model, max_tokens=DEFAULT_MAX_TOKENS, reasoning=False)
    t0 = time.monotonic()
    try:
        response = await invoke_with_fallback(
            llm, [SystemMessage(content=_FILTER_SYSTEM), HumanMessage(content=user_msg)],
            "llm_filter", tracker=tracker,
        )
        elapsed = time.monotonic() - t0
        content = (response.content or "").strip()
        print(f"[benchmark]   LLM responded in {elapsed:.1f}s")

        if rlog:
            rlog._write(
                f"\n[{rlog._ts()}] LLM_FILTER — RESPONSE ({elapsed:.1f}s)\n"
                f"  ┌─ RAW LLM OUTPUT ──────────────────────────────────────────────────┐\n"
                f"{_indent_text(content, 4)}\n"
                f"  └────────────────────────────────────────────────────────────────────┘"
            )

        start = content.find("[")
        end = content.rfind("]") + 1
        selected_indices = json.loads(content[start:end]) if start != -1 else []
        print(f"[benchmark]   LLM selected: {selected_indices}")

        if rlog:
            rlog._write(f"  Parsed indices: {selected_indices}")
    except Exception as e:
        print(f"[benchmark]   ✗ LLM filter failed: {e} — accepting all")
        if rlog:
            rlog._write(f"\n[{rlog._ts()}] LLM_FILTER — ERROR: {e}")
        selected_indices = list(range(1, len(unique) + 1))

    papers: list[BenchmarkPaper] = []
    for idx in selected_indices:
        if not isinstance(idx, int) or idx < 1 or idx > len(unique):
            continue
        p = unique[idx - 1]
        papers.append(BenchmarkPaper(
            id=f"{id_prefix}{len(papers) + 1}",
            title=p["title"], authors=p["authors"], venue=p["venue"],
            year=p["year"], citations=p["citations"],
            similarity=round(0.95 - len(papers) * 0.03 + random.uniform(-0.02, 0.02), 2),
            tags=_infer_tags(p["title"]),
            abstract=p.get("snippet", ""),
            link=p.get("link", ""),
            context_type=context_type,
        ))

    print(f"[benchmark]   → {len(papers)} papers accepted")
    if rlog:
        rlog._write(f"\n  ACCEPTED ({len(papers)}):")
        for bp in papers:
            rlog._write(f"    ✓ {bp.id}: \"{bp.title}\" by {bp.authors} ({bp.venue}, {bp.year}) [{bp.citations} cit.]")
        rejected = [u for i, u in enumerate(unique, 1) if i not in selected_indices]
        if rejected:
            rlog._write(f"  REJECTED ({len(rejected)}):")
            for r in rejected:
                rlog._write(f"    ✗ \"{r['title']}\" by {r['authors']} ({r['venue']}, {r['year']}) [{r['citations']} cit.]")
    return papers


# ─── LLM: extract keywords ──────────────────────────────────────────────────

_KEYWORD_SYSTEM = """Extract 5 ranked search keywords from this paper's title and abstract for finding related academic papers.
Keywords should help find papers on the SAME core topic.
Rank them: most specific and important first.
Each keyword should be 1-4 words.

Return ONLY a JSON array of 5 keyword strings. No prose, no markdown fences."""


async def _llm_extract_keywords(
    paper_title: str,
    rlog: ReviewLogger | None = None,
    tracker: TokenTracker | None = None,
    abstract: str = "",
) -> list[str]:
    """Extract ranked keywords from the paper title and abstract."""
    print("[benchmark]   Extracting keywords from paper title + abstract...")
    if rlog:
        rlog._write(f"\n[{rlog._ts()}] KEYWORD_EXTRACTION — REQUEST\n  Title: \"{paper_title}\"")

    prompt = f'Paper: "{paper_title}"'
    if abstract:
        prompt += f"\nAbstract: {abstract}"

    llm = get_llm(model=settings.light_model, max_tokens=DEFAULT_MAX_TOKENS, reasoning=False)
    t0 = time.monotonic()
    try:
        response = await invoke_with_fallback(
            llm, [SystemMessage(content=_KEYWORD_SYSTEM), HumanMessage(content=prompt)],
            "keyword_extract", tracker=tracker,
        )
        elapsed = time.monotonic() - t0
        content = (response.content or "").strip()
        print(f"[benchmark]   Keywords extracted in {elapsed:.1f}s")

        if rlog:
            rlog._write(f"\n[{rlog._ts()}] KEYWORD_EXTRACTION — RESPONSE ({elapsed:.1f}s)\n  Raw: {content}")

        start = content.find("[")
        end = content.rfind("]") + 1
        if start == -1:
            return []
        keywords = json.loads(content[start:end])
        result = [k for k in keywords if isinstance(k, str) and k.strip()][:5]
        print(f"[benchmark]   Keywords: {result}")
        return result
    except Exception as e:
        print(f"[benchmark]   ✗ Keyword extraction failed: {e}")
        return []


# ─── LLM: extract METHOD keywords ───────────────────────────────────────────

_METHOD_KEYWORD_SYSTEM = """Extract 3 ranked METHOD/TECHNIQUE keywords from this paper's title and abstract.
Focus on the computational/analytical methods used, NOT the application domain.

Examples:
- "Ensemble Learning for Disease Detection" → ["ensemble learning", "gradient boosting", "stacking classifier"]
- "CNN-LSTM for EEG Classification" → ["CNN-LSTM", "deep learning EEG", "convolutional neural network"]
- "Random Forest Feature Selection" → ["random forest", "feature selection", "tree-based classification"]

Return ONLY a JSON array of 3 keyword strings. No prose, no markdown fences."""


async def _llm_extract_method_keywords(
    paper_title: str,
    rlog: ReviewLogger | None = None,
    tracker: TokenTracker | None = None,
    abstract: str = "",
) -> list[str]:
    """Extract method/technique keywords from the paper title and abstract."""
    print("[benchmark]   Extracting method keywords...")
    if rlog:
        rlog._write(f"\n[{rlog._ts()}] METHOD_EXTRACTION — Title: \"{paper_title}\"")

    prompt = f'Paper: "{paper_title}"'
    if abstract:
        prompt += f"\nAbstract: {abstract}"

    llm = get_llm(model=settings.light_model, max_tokens=DEFAULT_MAX_TOKENS, reasoning=False)
    t0 = time.monotonic()
    try:
        response = await invoke_with_fallback(
            llm, [SystemMessage(content=_METHOD_KEYWORD_SYSTEM), HumanMessage(content=prompt)],
            "method_extract", tracker=tracker,
        )
        elapsed = time.monotonic() - t0
        content = (response.content or "").strip()
        print(f"[benchmark]   Method keywords extracted in {elapsed:.1f}s")

        if rlog:
            rlog._write(f"  Response ({elapsed:.1f}s): {content}")

        start = content.find("[")
        end = content.rfind("]") + 1
        if start == -1:
            return []
        methods = json.loads(content[start:end])
        result = [m for m in methods if isinstance(m, str) and m.strip()][:3]
        print(f"[benchmark]   Methods: {result}")
        return result
    except Exception as e:
        print(f"[benchmark]   ✗ Method extraction failed: {e}")
        return []


# ─── LLM: reformulate title for pass 4 ──────────────────────────────────────

_REFORMULATE_SYSTEM = """You are a research assistant.
Given a paper title, abstract, its core keywords, and benchmark papers found so far,
suggest exactly 5 alternative search queries to find more relevant benchmark papers.

Rules:
- Queries MUST be centered around the paper's core topic (see keywords).
- Rank by importance — most likely to find relevant papers first.
- Each query should be 4-8 words.
- Do NOT repeat the keywords themselves — generate different angles on the same topic.

Return ONLY a JSON array of exactly 5 query strings. No prose, no markdown fences."""


async def _llm_reformulate_title(
    paper_title: str,
    venue: str,
    found_papers: list[BenchmarkPaper],
    rlog: ReviewLogger | None = None,
    tracker: TokenTracker | None = None,
    keywords: list[str] | None = None,
    abstract: str = "",
) -> list[str]:
    found_list = "\n".join(f"- {p.title}" for p in found_papers) if found_papers else "- (none yet)"
    keywords_str = ", ".join(keywords) if keywords else "(none extracted)"

    abstract_line = f"\nAbstract: {abstract}\n" if abstract else "\n"
    user_msg = (
        f'Paper under review: "{paper_title}"{abstract_line}'
        f"Core keywords: {keywords_str}\n"
        f"Submitted to: {venue}\n\n"
        f"Papers found so far:\n{found_list}\n\n"
        f"Generate exactly 5 alternative search queries centered around the core topic."
    )

    print("[benchmark]   LLM reformulating search queries...")
    if rlog:
        rlog._write(
            f"\n[{rlog._ts()}] LLM_REFORMULATE — REQUEST\n"
            f"  ┌─ SYSTEM PROMPT ─────────────────────────────────────────────────────┐\n"
            f"{_indent_text(_REFORMULATE_SYSTEM, 4)}\n"
            f"  └────────────────────────────────────────────────────────────────────┘\n"
            f"  ┌─ USER PROMPT ──────────────────────────────────────────────────────┐\n"
            f"{_indent_text(user_msg, 4)}\n"
            f"  └────────────────────────────────────────────────────────────────────┘"
        )

    # Use light model for reformulation — simple creative task
    llm = get_llm(model=settings.light_model, max_tokens=DEFAULT_MAX_TOKENS, reasoning=False)
    t0 = time.monotonic()
    try:
        response = await invoke_with_fallback(
            llm, [SystemMessage(content=_REFORMULATE_SYSTEM), HumanMessage(content=user_msg)],
            "llm_reformulate", tracker=tracker,
        )
        elapsed = time.monotonic() - t0
        content = (response.content or "").strip()
        print(f"[benchmark]   LLM responded in {elapsed:.1f}s")

        if rlog:
            rlog._write(
                f"\n[{rlog._ts()}] LLM_REFORMULATE — RESPONSE ({elapsed:.1f}s)\n"
                f"  ┌─ RAW LLM OUTPUT ──────────────────────────────────────────────────┐\n"
                f"{_indent_text(content, 4)}\n"
                f"  └────────────────────────────────────────────────────────────────────┘"
            )

        start = content.find("[")
        end = content.rfind("]") + 1
        if start == -1:
            return []
        queries = json.loads(content[start:end])
        result = [q for q in queries if isinstance(q, str) and q.strip()]
        print(f"[benchmark]   Got {len(result)} alternative queries")
        return result
    except Exception as e:
        print(f"[benchmark]   ✗ LLM reformulation failed: {e}")
        if rlog:
            rlog._write(f"\n[{rlog._ts()}] LLM_REFORMULATE — ERROR: {e}")
        return []


# ─── Pass 4: Venue benchmarks (global context) ──────────────────────────────

_VENUE_QUERY_SYSTEM = """You are a research assistant.
Given a paper title and abstract, generate 5 short keywords (1-4 words each) for finding
RELATED (not identical) papers in the same venue.

Generate keywords for:
- Related domains (e.g., if paper is about schizophrenia → "depression detection", "autism classification")
- Similar methods applied differently (e.g., if paper uses ensemble → "random forest medical", "XGBoost clinical")
- Similar data modalities (e.g., if paper uses EEG → "EEG classification", "brain signal analysis")

Do NOT repeat the paper's exact topic. Find ADJACENT topics that share methodology or domain.
Rank by relevance — most useful for understanding venue standards first.

Return ONLY a JSON array of exactly 5 short keyword strings. No prose, no markdown fences."""


async def _generate_venue_queries(
    paper_title: str,
    venue: str,
    rlog: ReviewLogger | None = None,
    tracker: TokenTracker | None = None,
    abstract: str = "",
) -> list[str]:
    """Ask LLM to generate search queries for related papers in the same venue."""
    user_msg = f'Paper: "{paper_title}"\nVenue: "{venue}"'
    if abstract:
        user_msg = f'Paper: "{paper_title}"\nAbstract: {abstract}\nVenue: "{venue}"'

    print(f"[venue] Generating venue-specific search queries...")
    if rlog:
        rlog._write(
            f"\n[{rlog._ts()}] VENUE_QUERY_GEN — REQUEST\n"
            f"  Paper: \"{paper_title}\"\n"
            f"  Venue: \"{venue}\""
        )

    llm = get_llm(model=settings.light_model, max_tokens=DEFAULT_MAX_TOKENS, reasoning=False)
    t0 = time.monotonic()
    try:
        response = await invoke_with_fallback(
            llm, [SystemMessage(content=_VENUE_QUERY_SYSTEM), HumanMessage(content=user_msg)],
            "venue_query_gen", tracker=tracker,
        )
        elapsed = time.monotonic() - t0
        content = (response.content or "").strip()
        print(f"[venue] LLM responded in {elapsed:.1f}s")

        if rlog:
            rlog._write(f"\n[{rlog._ts()}] VENUE_QUERY_GEN — RESPONSE ({elapsed:.1f}s)\n  Raw: {content}")

        start = content.find("[")
        end = content.rfind("]") + 1
        if start == -1:
            return []
        queries = json.loads(content[start:end])
        result = [q for q in queries if isinstance(q, str) and q.strip()]
        print(f"[venue] Got {len(result)} venue queries")
        for q in result:
            print(f"[venue]   → \"{q}\"")
        return result
    except Exception as e:
        print(f"[venue] ✗ Venue query generation failed: {e}")
        return []


_VENUE_FILTER_SYSTEM = """You are an academic paper reviewer assistant.
Given a paper title, target venue, and candidate papers FROM THAT VENUE, select which ones
demonstrate the venue's typical standards for quality, rigor, and methodology.

Pick papers that are RELATED but NOT IDENTICAL to the paper under review — they should show
what the venue expects in terms of experimental rigor, dataset usage, statistical methods, etc.

Return ONLY a JSON array of candidate numbers (1-indexed). Example: [1, 3, 5]
If none are relevant, return [].
No prose, no markdown fences — only the JSON array."""


async def fetch_venue_benchmarks(
    venue: str,
    topic: str,
    local_papers: list[BenchmarkPaper],
    rlog: ReviewLogger | None = None,
    on_event: EventCallback | None = None,
    tracker: TokenTracker | None = None,
    abstract: str = "",
) -> list[BenchmarkPaper]:
    """Pass 4: Find related papers in the same venue to establish venue standards."""

    async def emit(msg: str, **extra: object) -> None:
        print(f"[venue] {msg}")
        if on_event:
            await on_event({"type": "benchmark_progress", "stage": "benchmark_fetch", "message": msg, **extra})

    target = settings.review_venue_benchmark_target
    minimum = settings.review_venue_benchmark_min

    print(f"\n[venue] ── PASS 4: venue standards ──")
    await emit(f"Pass 4: searching for venue standards in {venue}… (target: {target})", pct=15)

    if rlog:
        rlog._write(f"\n{'─'*78}\n[{rlog._ts()}] VENUE BENCHMARKS — PASS 4\n  Venue: {venue}\n  Target: {target}, Min: {minimum}")

    # Generate venue-specific queries
    venue_queries = await _generate_venue_queries(topic, venue, rlog, tracker, abstract=abstract)
    if not venue_queries:
        await emit("Could not generate venue queries — skipping venue benchmarks")
        return []

    await emit(f"AI suggested {len(venue_queries)} venue-specific queries")

    venue_papers: list[BenchmarkPaper] = []
    seen_titles: set[str] = set()
    # Exclude local paper titles from venue results
    for lp in local_papers:
        seen_titles.add(lp.title.lower().strip())

    for i, vq in enumerate(venue_queries):
        if len(venue_papers) >= target:
            break
        await emit(f"  Searching: \"{vq}\" in {venue}…")

        try:
            raw = await asyncio.to_thread(
                _search, vq, 10, rlog, f"PASS 4 venue query {i+1}", venue
            )
            if not raw:
                continue

            # Filter for venue relevance
            raw = drop_self_retrievals(raw, topic, abstract, rlog)
            unique = []
            for c in raw:
                norm = _normalize_paper(c, len(unique) + 1)
                title_key = norm["title"].lower().strip()
                if title_key and title_key not in seen_titles and title_key != "unknown":
                    unique.append(norm)

            if not unique:
                continue

            # LLM filter for venue standards relevance
            lines = []
            for j, p in enumerate(unique, 1):
                lines.append(f'{j}. "{p["title"]}" by {p["authors"]} ({p["venue"]}, {p["year"]}) — {p["citations"]} citations')

            user_msg = (
                f'Paper under review: "{topic}"\n'
                f"Target venue: {venue}\n\n"
                f"Candidates from this venue:\n" + "\n".join(lines)
            )

            if rlog:
                rlog._write(
                    f"\n[{rlog._ts()}] VENUE_FILTER — REQUEST ({len(unique)} candidates)\n"
                    f"  ┌─ USER PROMPT ──────────────────────────────────────────────────────┐\n"
                    f"{_indent_text(user_msg, 4)}\n"
                    f"  └────────────────────────────────────────────────────────────────────┘"
                )

            llm = get_llm(model=settings.light_model, max_tokens=DEFAULT_MAX_TOKENS, reasoning=False)
            response = await invoke_with_fallback(
                llm, [SystemMessage(content=_VENUE_FILTER_SYSTEM), HumanMessage(content=user_msg)],
                "venue_filter", tracker=tracker,
            )
            content = (response.content or "").strip()

            if rlog:
                rlog._write(f"  LLM response: {content}")

            start = content.find("[")
            end = content.rfind("]") + 1
            selected = json.loads(content[start:end]) if start != -1 else []

            for idx in selected:
                if len(venue_papers) >= target:
                    break
                if not isinstance(idx, int) or idx < 1 or idx > len(unique):
                    continue
                p = unique[idx - 1]
                venue_papers.append(BenchmarkPaper(
                    id=f"NL{len(venue_papers) + 1}",
                    title=p["title"], authors=p["authors"], venue=p["venue"],
                    year=p["year"], citations=p["citations"],
                    similarity=round(0.7 + random.uniform(-0.05, 0.05), 2),
                    tags=_infer_tags(p["title"]),
                    abstract=p.get("snippet", ""),
                    link=p.get("link", ""),
                    context_type="not_paper_local",
                ))
                seen_titles.add(p["title"].lower().strip())

            if venue_papers:
                await emit(f"  Query {i+1}: {len(venue_papers)} venue papers so far")
        except Exception as e:
            print(f"[venue] ✗ Venue query {i+1} failed: {e}")

    # Enrich with abstracts
    if venue_papers:
        venue_papers = await _enrich_with_abstracts(venue_papers, rlog, on_event)

    print(f"[venue] ✓ Found {len(venue_papers)} venue benchmark papers")
    await emit(f"Pass 4 complete: {len(venue_papers)} venue benchmark papers")

    if rlog:
        rlog._write(f"\n[{rlog._ts()}] VENUE BENCHMARKS — RESULT: {len(venue_papers)} papers")
        for vp in venue_papers:
            rlog._write(f"  {vp.id}: \"{vp.title}\" ({vp.venue}, {vp.year}) [{vp.citations} cit.]")

    return venue_papers


# ─── Static seed papers (ultimate fallback) ──────────────────────────────────

_STATIC_SEEDS: list[BenchmarkPaper] = [
    BenchmarkPaper(id="B1", title="FedAvg: Communication-Efficient Learning of Deep Networks from Decentralized Data", authors="McMahan et al.", venue="AISTATS", year=2017, citations=11200, similarity=0.91, tags=["federated", "communication"]),
    BenchmarkPaper(id="B2", title="Advances and Open Problems in Federated Learning", authors="Kairouz et al.", venue="Foundations and Trends in ML", year=2021, citations=4800, similarity=0.88, tags=["federated", "survey"]),
    BenchmarkPaper(id="B3", title="SCAFFOLD: Stochastic Controlled Averaging for Federated Learning", authors="Karimireddy et al.", venue="ICML", year=2020, citations=2100, similarity=0.85, tags=["federated", "variance-reduction"]),
    BenchmarkPaper(id="B4", title="Federated Optimization in Heterogeneous Networks", authors="Li et al.", venue="MLSys", year=2020, citations=2900, similarity=0.81, tags=["federated", "FedProx"]),
    BenchmarkPaper(id="B5", title="Adaptive Federated Optimization", authors="Reddi et al.", venue="ICLR", year=2021, citations=1600, similarity=0.79, tags=["federated", "adaptive"]),
]


# ─── Main entry point ────────────────────────────────────────────────────────

async def fetch_benchmarks(
    venue: str,
    topic: str,
    mode: str = "depth",
    rlog: ReviewLogger | None = None,
    on_event: EventCallback | None = None,
    tracker: TokenTracker | None = None,
    abstract: str = "",
) -> list[BenchmarkPaper]:
    """5-pass benchmark retrieval with abstract enrichment.

    Pass 1: title + source:"venue"
    Pass 2: title only
    Pass 3: 5 keywords + source:"venue" AND without venue
    Pass 4: 5 reformulated queries + source:"venue" AND without venue
    Pass 5: venue benchmarks (separate function, called from pipeline)
    """

    async def emit(msg: str, **extra: object) -> None:
        print(f"[benchmark] {msg}")
        if on_event:
            await on_event({"type": "benchmark_progress", "stage": "benchmark_fetch", "message": msg, **extra})

    if not topic or not topic.strip():
        await emit("Empty topic — using static seed papers")
        return _static_fallback()

    target = (
        settings.review_benchmark_depth
        if mode in ("depth", "novelty", "rebuttal")
        else settings.review_benchmark_speed
    )

    all_papers: list[BenchmarkPaper] = []
    seen_titles: set[str] = set()
    t0 = time.monotonic()

    print(f"\n{'='*60}")
    print(f"[benchmark] STARTING — target={target} papers")
    print(f"[benchmark] Topic: {topic}")
    print(f"[benchmark] Venue: {venue}")
    print(f"{'='*60}")
    await emit(f"Searching for benchmark papers — need {target} papers", pct=3)

    # Helper for running a pass
    async def _run_pass(
        pass_label: str, query: str, pct_start: int, pct_end: int,
        ctx_type: str = "paper_global", prefix: str = "PG",
        venue_filter: str | None = None,
    ) -> None:
        try:
            raw = await asyncio.to_thread(
                _search, query, 10, rlog, pass_label, venue_filter
            )
            if raw:
                await emit(f"  OpenAlex: found {len(raw)} candidates", pct=pct_start + 1)
                await emit(f"{pass_label}: {len(raw)} candidates — filtering with AI…", pct=pct_start + 2)
                filtered = await _llm_filter_papers(raw, topic, venue, seen_titles, rlog, tracker,
                                                    context_type=ctx_type, id_prefix=prefix, abstract=abstract)
                all_papers.extend(filtered)
                _update_seen(seen_titles, filtered)
                await emit(f"{pass_label} complete: {len(filtered)} papers ({len(all_papers)}/{target})", pct=pct_end)
            else:
                await emit(f"{pass_label}: no candidates found", pct=pct_end)
        except Exception as e:
            print(f"[benchmark] ✗ {pass_label} failed: {e}")
            await emit(f"{pass_label} encountered an issue: {e}", pct=pct_end)

    # Helper: check if we have category diversity
    def _has_diversity() -> bool:
        has_pl = any(p.context_type == "paper_local" for p in all_papers)
        has_pg = any(p.context_type == "paper_global" for p in all_papers)
        return has_pl and has_pg

    # ── Pass 1: title, restricted to the venue (paper_local) ──────────────
    print(f"\n[benchmark] ── PASS 1: title + venue filter ──")
    await emit(f"Pass 1: searching in {venue}…", pct=4)
    await _run_pass("Pass 1", topic, 4, 7, ctx_type="paper_local", prefix="PL",
                    venue_filter=venue)
    # Do NOT early-return here — always run Pass 2 for cross-venue papers

    # ── Pass 2: title only (no venue, paper_global) ───────────────────────
    print(f"\n[benchmark] ── PASS 2: title only ──")
    await emit(f"Pass 2: broadening search across all venues…", pct=7)
    await _run_pass("Pass 2", topic, 7, 9, ctx_type="paper_global", prefix="PG")

    # Only early-return after Pass 2 if we have BOTH categories and enough total
    if len(all_papers) >= target and _has_diversity():
        await emit(f"Target reached with diversity! {len(all_papers)} papers", pct=14)
        all_papers = await _enrich_with_abstracts(all_papers, rlog, on_event)
        return _finalize(all_papers, target, t0, rlog)

    # ── Pass 3: keyword extraction + search ──────────────────────────────
    print(f"\n[benchmark] ── PASS 3: keyword search ──")
    await emit(f"Need more ({len(all_papers)}/{target}) — Pass 3: extracting keywords…", pct=9)
    keywords = await _llm_extract_keywords(topic, rlog, tracker, abstract=abstract)

    if keywords:
        await emit(f"Keywords: {', '.join(keywords)}")
        for kw in keywords:
            print(f"[benchmark]     → \"{kw}\"")

        for i, kw in enumerate(keywords):
            if len(all_papers) >= target:
                break
            await emit(f"  Searching keyword: \"{kw}\"…", pct=10)

            # Restricted to the venue → paper_local
            raw_a = await asyncio.to_thread(
                _search, kw, 10, rlog, f"PASS 3 keyword {i+1} (venue filter)", venue
            )
            # Unrestricted → paper_global
            raw_b = await asyncio.to_thread(
                _search, kw, 10, rlog, f"PASS 3 keyword {i+1} (no venue)", None
            )
            combined = raw_a + raw_b

            if combined:
                # With venue → paper_local, without venue → paper_global
                filtered_a = await _llm_filter_papers(raw_a, topic, venue, seen_titles, rlog, tracker,
                                                      context_type="paper_local", id_prefix="PL", abstract=abstract)
                filtered_b = await _llm_filter_papers(raw_b, topic, venue, seen_titles, rlog, tracker,
                                                      context_type="paper_global", id_prefix="PG", abstract=abstract)
                all_papers.extend(filtered_a)
                all_papers.extend(filtered_b)
                _update_seen(seen_titles, filtered_a)
                _update_seen(seen_titles, filtered_b)
                total_new = len(filtered_a) + len(filtered_b)
                if total_new:
                    await emit(f"  Keyword {i+1}: +{total_new} papers ({len(all_papers)}/{target})", pct=11)

    if len(all_papers) >= target and _has_diversity():
        await emit(f"Target reached with diversity! {len(all_papers)} papers", pct=14)
        all_papers = await _enrich_with_abstracts(all_papers, rlog, on_event)
        return _finalize(all_papers, target, t0, rlog)

    # ── Pass 4: LLM reformulated queries (5 queries, centered on topic) ──
    print(f"\n[benchmark] ── PASS 4: reformulated queries ──")
    await emit(f"Still need more ({len(all_papers)}/{target}) — Pass 4: AI reformulating queries…", pct=12)
    try:
        alt_queries = await _llm_reformulate_title(topic, venue, all_papers, rlog, tracker, keywords=keywords, abstract=abstract)
        if alt_queries:
            await emit(f"AI suggested {len(alt_queries)} alternative queries", pct=12)
            for q in alt_queries:
                print(f"[benchmark]     → \"{q}\"")

        for i, alt_q in enumerate(alt_queries):
            if len(all_papers) >= target:
                break
            await emit(f"  Searching: \"{alt_q[:60]}\"…", pct=13)

            # Restricted to the venue
            raw_a = await asyncio.to_thread(
                _search, alt_q, 10, rlog, f"PASS 4 query {i+1} (venue filter)", venue
            )
            # Unrestricted
            raw_b = await asyncio.to_thread(
                _search, alt_q, 10, rlog, f"PASS 4 query {i+1} (no venue)", None
            )
            combined = raw_a + raw_b

            if combined:
                filtered = await _llm_filter_papers(combined, topic, venue, seen_titles, rlog, tracker,
                                                    context_type="paper_global", id_prefix="PG", abstract=abstract)
                all_papers.extend(filtered)
                _update_seen(seen_titles, filtered)
                if filtered:
                    await emit(f"  Query {i+1}: +{len(filtered)} papers ({len(all_papers)}/{target})", pct=14)
    except Exception as e:
        print(f"[benchmark] ✗ Pass 4 failed: {e}")
        await emit(f"Pass 4 encountered an issue: {e}", pct=14)

    # ── Pass 5: method extraction + search ───────────────────────────────
    print(f"\n[benchmark] ── PASS 5: method keywords ──")
    await emit(f"Pass 5: extracting method keywords…", pct=14)
    try:
        method_keywords = await _llm_extract_method_keywords(topic, rlog, tracker, abstract=abstract)
        if method_keywords:
            await emit(f"Method keywords: {', '.join(method_keywords)}")
            for mk in method_keywords:
                if len(all_papers) >= target + 5:  # Allow a few extra for methodology
                    break
                raw_m = await asyncio.to_thread(
                    _search, mk, 10, rlog, f"PASS 5 method: {mk}", None
                )
                if raw_m:
                    filtered_m = await _llm_filter_papers(raw_m, topic, venue, seen_titles, rlog, tracker,
                                                          context_type="paper_methodology", id_prefix="PM", abstract=abstract)
                    all_papers.extend(filtered_m)
                    _update_seen(seen_titles, filtered_m)
                    if filtered_m:
                        await emit(f"  Method: +{len(filtered_m)} papers ({len(all_papers)} total)", pct=14)
    except Exception as e:
        print(f"[benchmark] ✗ Pass 5 failed: {e}")

    total_elapsed = time.monotonic() - t0
    if all_papers:
        # Enrich ALL papers first, then _finalize will select the best diverse set
        all_papers = await _enrich_with_abstracts(all_papers, rlog, on_event)
        print(f"\n[benchmark] ✓ DONE: {len(all_papers)} papers in {total_elapsed:.1f}s")
        await emit(f"Benchmark search complete — {len(all_papers)} papers in {total_elapsed:.1f}s", pct=15)
        return _finalize(all_papers, target, t0, rlog)

    # ── Fallback: static seeds ───────────────────────────────────────────
    print(f"\n[benchmark] ✗ No papers found — using static seed papers")
    await emit("No papers found — using fallback seed papers", pct=15)
    if rlog:
        rlog.log_benchmark_error(Exception("All passes returned 0 papers"))
    return _static_fallback()


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _update_seen(seen: set[str], papers: list[BenchmarkPaper]) -> None:
    for p in papers:
        seen.add(p.title.lower().strip())


def _finalize(
    papers: list[BenchmarkPaper],
    target: int,
    t0: float,
    rlog: ReviewLogger | None,
) -> list[BenchmarkPaper]:
    result = papers[:target]
    # Keep original IDs (PL1, PG3, PM2, etc.) — agents reference them in findings.
    # Do NOT reassign to B1, B2, B3 as that breaks the link between findings and benchmarks.
    elapsed = int((time.monotonic() - t0) * 1000)
    if rlog:
        rlog.log_benchmark_response(result, "openalex+semantic_scholar", elapsed)
    return result


def _static_fallback() -> list[BenchmarkPaper]:
    result = []
    for p in _STATIC_SEEDS:
        result.append(p.model_copy(update={
            "similarity": max(0.3, min(0.99, p.similarity + random.uniform(-0.05, 0.05)))
        }))
    return result


def _indent_text(text: str, spaces: int) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line for line in text.splitlines())


def _infer_tags(title: str) -> list[str]:
    title_lower = title.lower()
    tags = []
    for keyword in ["federated", "distributed", "gradient", "convergence", "communication",
                    "heterogeneous", "personalization", "privacy", "compression",
                    "deep learning", "neural", "transformer", "attention",
                    "classification", "detection", "segmentation", "generation"]:
        if keyword in title_lower:
            tags.append(keyword)
    return tags[:4]
