"""Lookup venue metrics from ScimagoJR data (32K journals/conferences) and
CORE CS conference rankings (~900 conferences, ranks A+/A/B/C).

Matching priority for conferences: CORE CS → SJR → Unranked
Three-layer SJR matching:
  1. ISSN-based lookup (precise — via CrossRef DOI resolution)
  2. Multi-scorer fuzzy (token_sort + token_set + WRatio, threshold 85 for high-confidence)
  3. LLM disambiguation for uncertain zone (60–85)
"""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import re
import time
from pathlib import Path

import httpx
from rapidfuzz import fuzz, process

logger = logging.getLogger("venue_lookup")

# Process-wide CrossRef politeness gate. Unlike Semantic Scholar's strict 1 RPS,
# CrossRef's polite pool (entered via the mailto in the User-Agent) is generous,
# so we only smooth bursts here — a ~20 RPS ceiling. Every coroutine hitting
# api.crossref.org must `await _cr_throttle()` before its GET. Now that venue
# enrichment fans out ~8-concurrent, this keeps us inside the polite pool.
_CR_MIN_GAP = 0.05
_cr_last_request_time = 0.0
_cr_throttle_lock = asyncio.Lock()


async def _cr_throttle() -> None:
    global _cr_last_request_time
    async with _cr_throttle_lock:
        wait = _cr_last_request_time + _CR_MIN_GAP - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        _cr_last_request_time = time.monotonic()

_CSV_PATH  = Path(__file__).resolve().parents[2] / "data" / "scimagojr_2025.csv"
_CORE_PATH = Path(__file__).resolve().parents[2] / "data" / "core_cs_rankings.json"

# SJR — loaded once at import time
_VENUE_DB: dict[str, dict] = {}   # key = lowercased title
_ISSN_DB: dict[str, dict] = {}    # key = 8-digit ISSN (no hyphens)

# CORE CS conference rankings
_CORE_ACRONYM_DB: dict[str, dict] = {}  # key = uppercase acronym ("ICML", "AAAI")
_CORE_NAME_DB: dict[str, dict] = {}     # key = lowercase full name


def _load_db() -> None:
    if _VENUE_DB or not _CSV_PATH.exists():
        return
    with open(_CSV_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            title = row.get("Title", "").strip()
            if not title:
                continue
            record = {
                "title": title,
                "sjr": row.get("SJR", ""),
                "quartile": row.get("SJR Best Quartile", ""),
                "h_index": row.get("H index", ""),
                "citations_per_doc": row.get("Citations / Doc. (2years)", ""),
                "categories": row.get("Categories", ""),
                "type": row.get("Type", ""),
                "publisher": row.get("Publisher", ""),
            }
            _VENUE_DB[title.lower()] = record

            # Build ISSN index — multiple ISSNs per row, no hyphens
            for raw in row.get("Issn", "").split(","):
                normalized = raw.replace("-", "").strip()
                if len(normalized) == 8:
                    _ISSN_DB[normalized] = record


_load_db()


def _load_core_db() -> None:
    if _CORE_ACRONYM_DB or not _CORE_PATH.exists():
        return
    with open(_CORE_PATH, encoding="utf-8") as f:
        for entry in json.load(f):
            record = {
                "acronym": entry["Acronym"],
                "name": entry["Name"],
                "rank": entry["Rank"],
            }
            _CORE_ACRONYM_DB[entry["Acronym"].upper()] = record
            _CORE_NAME_DB[entry["Name"].lower()] = record


_load_core_db()


# ─── CORE CS Lookup ───────────────────────────────────────────────────────────

def lookup_core(venue: str) -> dict | None:
    """Lookup a venue in the CORE CS conference rankings.

    Tries: exact acronym → acronym substring → fuzzy full name.
    Returns dict with rank ("A+", "A", "B", "C") or None.
    """
    if not _CORE_ACRONYM_DB or not venue:
        return None

    # Strip year and common prefixes
    clean = re.sub(r"\b\d{4}\b", "", venue).strip()
    clean = re.sub(r"^(proceedings\s+of\s+|proc\.\s+|annual\s+)", "", clean, flags=re.IGNORECASE).strip()

    # 1. Exact acronym match (most common: Google Scholar returns abbreviations)
    if clean.upper() in _CORE_ACRONYM_DB:
        return _CORE_ACRONYM_DB[clean.upper()]

    # 2. Known acronym appears as a word within the venue string
    for acronym, record in _CORE_ACRONYM_DB.items():
        if re.search(r"\b" + re.escape(acronym) + r"\b", venue, re.IGNORECASE):
            return record

    # 3. Fuzzy full-name match
    match = process.extractOne(clean.lower(), _CORE_NAME_DB.keys(), scorer=_multi_score, score_cutoff=82)
    if match:
        return _CORE_NAME_DB[match[0]]

    return None


# ─── ISSN Lookup ──────────────────────────────────────────────────────────────

def lookup_venue_by_issn(issn: str) -> dict | None:
    """Exact ISSN lookup — no fuzzy needed."""
    return _ISSN_DB.get(issn.replace("-", "").strip())


# ─── CrossRef DOI → ISSNs ────────────────────────────────────────────────────

async def crossref_lookup(doi: str, client: httpx.AsyncClient | None = None) -> dict:
    """Resolve DOI via CrossRef → returns publisher, type, ISSNs, container_title.

    Returns empty dict on failure (never raises). Pass a shared `client` to reuse
    a keep-alive connection across a batch of concurrent lookups (avoids a fresh
    TLS handshake per DOI); if omitted a short-lived client is created.
    """
    url = f"https://api.crossref.org/works/{doi}"
    headers = {"User-Agent": "academic-os/1.0 (mailto:support@sagitra.com)"}

    async def _fetch(c: httpx.AsyncClient) -> dict:
        await _cr_throttle()
        r = await c.get(url, headers=headers)
        if r.status_code == 429:
            # Polite backoff then a single retry (mirrors the SS 429 handling).
            await asyncio.sleep(2.0)
            await _cr_throttle()
            r = await c.get(url, headers=headers)
        if r.status_code != 200:
            return {}
        msg = r.json().get("message", {})
        return {
            "issns": [i.replace("-", "") for i in msg.get("ISSN", [])],
            "publisher": msg.get("publisher", ""),
            "type": msg.get("type", ""),  # "journal-article" | "proceedings-article"
            "container_title": (msg.get("container-title") or [""])[0],
        }

    try:
        if client is not None:
            return await _fetch(client)
        async with httpx.AsyncClient(timeout=6.0) as c:
            return await _fetch(c)
    except Exception as e:
        logger.debug("CrossRef lookup failed for %s: %s", doi, e)
        return {}


# ─── Fuzzy Matching ───────────────────────────────────────────────────────────

def _multi_score(a: str, b: str, **kw) -> float:
    return max(
        fuzz.token_sort_ratio(a, b),
        fuzz.token_set_ratio(a, b),
        fuzz.WRatio(a, b),
    )


# VENDOR CHANGE (bug fix). `token_set_ratio` returns 100 whenever one string's
# token set is a subset of the other's, and `WRatio` scores such subsets ~90 —
# both above the 85 cutoff. So a short DB entry that happens to appear inside a
# long conference name wins outright:
#
#   "international conference on learning representations" -> "Representations"
#        (a humanities journal: Cultural Studies, Gender Studies, Q2)
#   "international conference on machine learning"         -> "Machine Learning"
#        (the Springer journal, not the conference)
#
# The consequence is not cosmetic: format_venue_profile() feeds this into the
# context of all four specialist agents and the meta-reviewer, so the system is
# told it is reviewing for a moderate-expectation humanities journal. Requiring
# comparable token counts rejects the degenerate subset match while leaving
# genuine ones ("neural information processing systems" -> "Advances in Neural
# Information Processing Systems", 4/6 tokens) intact. ICLR is genuinely absent
# from SCImago, so the honest result is None -> the generic persona.
_MIN_TOKEN_RATIO = 0.5


def _plausible_match(query: str, candidate: str) -> bool:
    q, c = query.split(), candidate.split()
    if not q or not c:
        return False
    return min(len(q), len(c)) / max(len(q), len(c)) >= _MIN_TOKEN_RATIO


def lookup_venue_fuzzy(name: str) -> dict | None:
    """High-confidence fuzzy match (score ≥ 85). Returns None if uncertain."""
    if not _VENUE_DB or not name:
        return None
    key = name.strip().lower()
    if key in _VENUE_DB:
        return _VENUE_DB[key]
    match = process.extractOne(key, _VENUE_DB.keys(), scorer=_multi_score, score_cutoff=85)
    if not match or not _plausible_match(key, match[0]):
        return None
    return _VENUE_DB[match[0]]


def get_fuzzy_candidates(name: str) -> list[tuple[str, float]]:
    """Return top-5 candidates in the uncertain zone (score 60–84) for LLM disambiguation."""
    if not _VENUE_DB or not name:
        return []
    key = name.strip().lower()
    candidates = process.extract(key, _VENUE_DB.keys(), scorer=_multi_score, limit=5, score_cutoff=60)
    # Exclude high-confidence matches (already handled by lookup_venue_fuzzy)
    return [(c[0], c[1]) for c in candidates if c[1] < 85]


# ─── LLM Disambiguation ───────────────────────────────────────────────────────

async def llm_disambiguate_venue(venue_name: str, candidates: list[tuple[str, float]]) -> dict | None:
    """Ask Gemini Flash to pick the correct SJR entry from fuzzy candidates."""
    if not candidates:
        return None
    from openai import AsyncOpenAI
    from app.config import settings

    options = "\n".join(f"{i + 1}. {c[0]}" for i, c in enumerate(candidates))
    prompt = (
        f'Venue name from a research paper: "{venue_name}"\n\n'
        f"Which of these SJR database entries is the correct match for this venue?\n"
        f"Reply with ONLY the exact text of the matching entry (copy it exactly), "
        f"or reply with the single word 'none' if none of them match.\n\n"
        f"Candidates:\n{options}"
    )
    try:
        client = AsyncOpenAI(api_key=settings.openrouter_api_key, base_url=settings.openrouter_base_url)
        resp = await client.chat.completions.create(
            model=settings.light_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=120,
            temperature=0,
        )
        answer = resp.choices[0].message.content.strip().lower()
        if answer == "none":
            return None
        return _VENUE_DB.get(answer)
    except Exception as e:
        logger.debug("LLM venue disambiguation failed: %s", e)
        return None


# ─── Backward-compatible lookup_venue (used by review pipeline) ───────────────

def lookup_venue(name: str) -> dict | None:
    """Lookup venue — tries exact match then improved multi-scorer fuzzy.

    Kept for backward compatibility with review pipeline. Does NOT call LLM
    (sync context). For full 3-layer pipeline use research_agent.py's venue_lookup_full().
    """
    return lookup_venue_fuzzy(name)


# ─── Venue Profile (used by review agents) ───────────────────────────────────

def format_venue_profile(name: str) -> str:
    """Build a short venue profile string for agent context."""
    info = lookup_venue(name)
    if not info:
        return ""

    quartile = info["quartile"] or "?"
    sjr = info["sjr"] or "?"
    h_index = info["h_index"] or "?"
    cit_doc = info["citations_per_doc"] or "?"
    categories = info["categories"] or "?"

    if quartile == "Q1":
        expectation = "High — Q1 venues expect rigorous statistical validation, comprehensive baselines, reproducibility, and polished writing."
    elif quartile == "Q2":
        expectation = "Moderate — Q2 venues expect solid methodology and reasonable baselines but are somewhat more lenient on exhaustive comparisons."
    elif quartile in ("Q3", "Q4"):
        expectation = "Standard — lower-tier venues focus on correctness and clarity over exhaustive benchmarking."
    else:
        expectation = "Unknown quartile — apply general academic standards."

    return (
        f"VENUE PROFILE: {info['title']}\n"
        f"  SJR: {sjr} ({quartile}) | H-index: {h_index} | Citations/Doc (2yr): {cit_doc}\n"
        f"  Categories: {categories}\n"
        f"  Expectation: {expectation}"
    )
