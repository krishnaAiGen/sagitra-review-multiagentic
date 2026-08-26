"""SHIM — replaces the product's app/config.py for the vendored review pipeline.

NOT a copy. The original is ~420 lines covering auth, S3, Postgres, billing,
rate limits and the editor/research agents, and it *raises at import time* if
JWT_SECRET is missing or short, or ADMIN_PASSWORD is the public default
(config.py:77-109, fired by `settings = Settings()` at :418). None of that is
reachable from the review path, so importing it would mean satisfying auth
config to run a benchmark.

This shim exposes exactly the 15 attributes the review path actually reads —
verified by grepping every `settings.<attr>` access across pipeline.py,
agents/*.py, benchmark_fetch.py, review_logger.py and venue_lookup.py — and
nothing else. An attribute the pipeline reads but we forgot would raise
AttributeError loudly rather than silently defaulting.

Values come from the harness's config.yaml (`vendor:` block) plus the
OPENROUTER_API_KEY / OPENALEX_MAILTO env vars, so the model map lives in the
same single place as every other choice that affects a comparison.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

# vendor/app/config.py -> vendor/ -> repo root
_REPO = Path(__file__).resolve().parents[2]
load_dotenv(_REPO / ".env")


@dataclass
class _Settings:
    # ── LLM access ──────────────────────────────────────────────────────────
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # ── Model map. For S-MA-allDS every one of these is the same DeepSeek
    # string, which is what makes Comparison A a same-model test. ───────────
    agent_model: str = ""      # the 4 specialists
    light_model: str = ""      # digest, keyword extraction, benchmark filtering
    dedup_model: str = ""      # cross-agent finding merge
    meta_model: str = ""       # meta-reviewer + score calibrator
    fallback_model: str = ""   # retry on failure / unparseable JSON

    # ── Retrieval ───────────────────────────────────────────────────────────
    # "google_scholar" (SerpAPI) or "openalex". Scholar supports a real
    # venue-aware query via the source:"..." operator, which OpenAlex has no
    # equivalent for on /works. Scholar costs SerpAPI quota: ~27 searches per
    # review, so a 250-search free key covers about 9 papers.
    search_backend: str = "google_scholar"
    # Comma-separated; rotated as each is exhausted.
    scholar_serp_api_keys: str = ""

    review_benchmark_speed: int = 15
    review_benchmark_depth: int = 25
    review_venue_benchmark_target: int = 5
    review_venue_benchmark_min: int = 2
    semantic_scholar_api_key: str = ""
    # Not a secret. Puts OpenAlex requests in the polite pool (~100k/day).
    openalex_mailto: str = ""

    # ── Meta-reviewer prompt variant ────────────────────────────────────────
    # "vendor": the product's prompt byte-for-byte; the paper's 1-10 score is
    #           derived from its own 0-5 `overall` by linear rescale.
    # "iclr"  : splices in an explicit 1-10 ICLR rating ask (a benchmark
    #           addition, not product behaviour).
    meta_prompt: str = "vendor"

    # Retrieval-context ablation: "digest" (shipped) or "none". Usually
    # overridden per call via review_paper(agent_context=...).
    agent_context: str = "digest"

    # Ask each specialist for its own holistic 1-5 score alongside its findings.
    # Both that and the shipped count-based formula are stored, so a run can
    # measure which tracks human ratings better.
    agent_self_score: bool = False

    # Require every finding to name a section/table/figure/number in THIS
    # paper, and demote benchmark citation to optional. Fixes the shuffle
    # control failure on the retrieval arm (ratio 1.04 -> criticism that fits
    # any paper). Applied to both arms so the ablation stays clean.
    agent_grounding: bool = False

    # ── Logging ─────────────────────────────────────────────────────────────
    debug_log: bool = False

    # ── Hard-wired, deliberately not configurable ───────────────────────────
    # The review cache is keyed only on slug(topic + venue) (pipeline.py:47), so
    # two different papers submitted to the same venue with the same title
    # collide, and a hit returns a previous paper's review having made zero LLM
    # calls. For a benchmark that is silent, catastrophic contamination. This is
    # a constant, not a default, so no config file can switch it back on.
    use_existing_cache: bool = field(default=False, init=False)


def _load() -> _Settings:
    cfg_path = _REPO / "config.yaml"
    vendor_cfg: dict = {}
    if cfg_path.exists():
        vendor_cfg = (yaml.safe_load(cfg_path.read_text()) or {}).get("vendor", {}) or {}

    s = _Settings(
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
        openalex_mailto=os.getenv("OPENALEX_MAILTO", ""),
        semantic_scholar_api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY", ""),
        scholar_serp_api_keys=os.getenv("SCHOLAR_SERP_API_KEYS", ""),
    )
    for key, value in vendor_cfg.items():
        if key == "use_existing_cache":
            continue  # see above — not overridable
        if not hasattr(s, key):
            raise ValueError(
                f"config.yaml vendor.{key} is not a setting the review pipeline "
                f"reads. Known: {sorted(f.name for f in s.__dataclass_fields__.values())}"
            )
        setattr(s, key, value)
    return s


settings = _load()

if not settings.openalex_mailto:
    # Silent and expensive: without a contact address OpenAlex serves from the
    # anonymous pool, where requests routinely stall until the client timeout.
    # In the first pilot this cost 876s — 52% of a single review.
    print(
        "[config] WARNING: OPENALEX_MAILTO is unset. OpenAlex requests will use "
        "the anonymous pool and frequently stall; set it in .env (any contact "
        "address, not a secret) to use the polite pool."
    )
