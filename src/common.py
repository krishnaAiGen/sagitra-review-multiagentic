"""Shared plumbing: config, paths, resumable JSONL stores, OpenRouter client.

Every module in src/ reads its tunables from config.yaml through here, so no
choice that affects a comparison is ever hard-coded at a call site (PRD App. B).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterator

import yaml
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parent.parent
load_dotenv(REPO / ".env")

_OPENROUTER_BASE = "https://openrouter.ai/api/v1"


# ─── Config ──────────────────────────────────────────────────────────────────

_cfg_cache: dict | None = None


def load_config(path: Path | None = None) -> dict:
    global _cfg_cache
    if _cfg_cache is None or path is not None:
        p = path or (REPO / "config.yaml")
        cfg = yaml.safe_load(p.read_text())
        cfg["_path"] = str(p)
        if path is None:
            _cfg_cache = cfg
        return cfg
    return _cfg_cache


def data_dir(*parts: str) -> Path:
    d = REPO / load_config()["paths"]["data"]
    for p in parts:
        d = d / p
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir(*parts: str) -> Path:
    d = REPO / load_config()["paths"]["results"]
    for p in parts:
        d = d / p
    d.mkdir(parents=True, exist_ok=True)
    return d


# ─── Prompts ─────────────────────────────────────────────────────────────────

def load_prompt(name: str) -> str:
    """Read a prompt template verbatim from prompts/."""
    return (REPO / load_config()["paths"]["prompts"] / name).read_text()


def prompt_hash(text: str) -> str:
    """Short digest, stamped into every output record so prompt drift is visible."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# ─── Token counting ──────────────────────────────────────────────────────────

_enc = None


def count_tokens(text: str) -> int:
    """cl100k_base count. Used only to build the Liang 6,500-token paper budget,
    identically for every single-agent model, so the baseline stays faithful."""
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("cl100k_base")
    return len(_enc.encode(text, disallowed_special=()))


def truncate_to_tokens(text: str, budget: int) -> str:
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("cl100k_base")
    toks = _enc.encode(text, disallowed_special=())
    if len(toks) <= budget:
        return text
    return _enc.decode(toks[:budget])


# ─── Usage / cost ────────────────────────────────────────────────────────────

@dataclass
class Usage:
    """One LLM call's accounting. `source` is the pipeline stage."""
    model: str
    input_tokens: int
    output_tokens: int
    source: str = ""
    # "stop" = the model finished; "length" = it hit max_tokens and was CUT OFF
    # mid-sentence. Recorded because a truncated completion is indistinguishable
    # from a short one in the token counts alone — which is how the baseline
    # silently lost its rating on 2 of 4 papers.
    finish_reason: str = ""
    # Input tokens the provider served from its prompt cache. Two of the three
    # judges cache a repeated paper prefix automatically (measured: mimo 99.6%,
    # glm 88%, gpt-5.6-luna 0%), which changes the real bill by up to 33x.
    cached_tokens: int = 0
    # What OpenRouter ACTUALLY charged for this call. Authoritative: a
    # tokens x list-price figure ignores cache discounts entirely and overstated
    # this study's judge panel substantially. None when the provider omits it.
    provider_usd: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    @property
    def cache_hit_rate(self) -> float:
        return self.cached_tokens / self.input_tokens if self.input_tokens else 0.0


def usd(usage_rows: list[dict], cfg: dict | None = None) -> float | None:
    """Cost in USD = tokens x config price, or None if any price is unset.

    None rather than 0.0 or an estimate: a missing price must show as "not
    computed", never as a free review. Token counts are always reported, so
    pricing can be filled in later and the cost recomputed from stored usage
    without re-running anything.
    """
    cfg = cfg or load_config()
    prices = cfg["pricing_per_million"]
    total = 0.0
    for row in usage_rows:
        p = prices.get(row.get("model", ""))
        if not p or p.get("input") is None or p.get("output") is None:
            return None
        total += row.get("input_tokens", 0) / 1e6 * p["input"]
        total += row.get("output_tokens", 0) / 1e6 * p["output"]
    return total


def totals(usage_rows: list[dict]) -> tuple[int, int]:
    return (
        sum(r.get("input_tokens", 0) for r in usage_rows),
        sum(r.get("output_tokens", 0) for r in usage_rows),
    )


# ─── Resumable JSONL store ───────────────────────────────────────────────────

class JsonlStore:
    """Append-only, keyed, resumable. Every stage writes through this so a crash
    at paper 70 never costs the first 70 (PRD requirement on generate.py)."""

    def __init__(self, path: Path, key: str = "key"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.key = key
        self._lock = threading.Lock()
        self._seen: set[str] = set()
        if self.path.exists():
            for rec in self.read():
                self._seen.add(str(rec.get(self.key)))

    def read(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with self.path.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue

    def all(self) -> list[dict]:
        return list(self.read())

    def has(self, key_value: str) -> bool:
        return str(key_value) in self._seen

    def append(self, record: dict) -> None:
        with self._lock:
            with self.path.open("a") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._seen.add(str(record.get(self.key)))

    def __len__(self) -> int:
        return len(self._seen)


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


_LOG_ROOT: Path | None = None


def set_log_root(path: Path | None) -> None:
    """Where stage transcripts are written. run_pilot points this at the run dir
    so a run's evidence lives together; unset, transcripts go to data/logs/."""
    global _LOG_ROOT
    _LOG_ROOT = Path(path) if path else None


def log_root() -> Path:
    env = os.getenv("PILOT_LOG_ROOT")
    d = (_LOG_ROOT if _LOG_ROOT is not None
         else Path(env) if env
         else REPO / load_config()["paths"]["data"] / "logs")
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_transcript(stage: str, name: str, sections: list[tuple[str, str]]) -> Path:
    """Write one LLM interaction to a readable transcript.

    Nothing here is truncated. A transcript exists so a disagreement can be
    settled by reading what was actually sent and returned; a clipped one just
    moves the question.
    """
    d = log_root() / stage
    d.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^\w.=-]+", "_", name)[:180]
    path = d / f"{safe}.log"
    parts = []
    for heading, body in sections:
        parts.append(f"{'=' * 78}\n{heading}\n{'=' * 78}\n{body}")
    path.write_text("\n\n".join(parts) + "\n")
    return path


def strata_order() -> list[str]:
    """Outcome tiers, in report order, from config.

    Derived rather than hard-coded: ICLR 2026 has no Spotlight tier, and a
    hard-coded 4-tier list would silently emit an empty column.
    """
    return list(load_config()["data"]["strata"])


def load_papers() -> list[dict]:
    """The frozen dataset. Every stage after collect depends on it."""
    path = data_dir("papers") / "papers.json"
    if not path.exists():
        raise SystemExit(
            "No frozen dataset at data/papers/papers.json.\n"
            "Run `python -m src.collect` first (or `python -m src.selftest` for "
            "a no-cost dry run on synthetic fixtures)."
        )
    return read_json(path)


# ─── JSON coaxing ────────────────────────────────────────────────────────────

def parse_json_loose(text: str) -> Any:
    """LLMs wrap JSON in prose and fences. Strip both, then parse.

    Raises ValueError on failure so callers can retry rather than silently
    scoring an empty point set (which would distort every metric that
    divides by a point count).
    """
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", t, re.DOTALL)
    if fence:
        t = fence.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = t.find(opener), t.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(t[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"could not parse JSON from model output: {text[:300]!r}")


# ─── OpenRouter client ───────────────────────────────────────────────────────

def _reasoning_mandatory(exc: Exception) -> bool:
    """Does this error mean the provider refuses to let reasoning be turned off?

    Matched on the message rather than the status code: a 400 covers a dozen
    unrelated mistakes, and retrying those without the flag would hide a real
    bug behind a config change.
    """
    msg = str(exc).lower()
    return "reasoning" in msg and ("mandatory" in msg or "cannot be disabled" in msg)


class LLM:
    """Thin OpenAI-compatible client for OpenRouter, with retry and usage capture.

    Used for the Liang baselines AND for the frozen extractor/matcher. Sagitra is
    never called through here -- it is reached only over its own HTTP API.
    """

    # Models whose endpoint refuses `reasoning: {enabled: false}`. Learned at
    # runtime and shared by every instance, so the 400 is paid once per process
    # rather than once per call — the judge panel builds a fresh LLM per point.
    _reasoning_locked: set[str] = set()

    def __init__(self, model: str, temperature: float | None = None,
                 max_tokens: int = 4096, api_key: str | None = None,
                 reasoning: bool = True):
        from openai import OpenAI
        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (see .env.example)")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        # temperature=0 does NOT make a reasoning model deterministic: the
        # thinking trace varies run to run and the answer varies with it. For a
        # measuring instrument that is fatal — the same review text extracted to
        # 7 points in one run and 14 in another. Disabling reasoning is what
        # actually pins it down.
        self.reasoning = reasoning
        self._client = OpenAI(api_key=key, base_url=_OPENROUTER_BASE, timeout=240.0)

    def complete(self, prompt: str, system: str | None = None,
                 source: str = "", max_retries: int = 4) -> tuple[str, Usage]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if not self.reasoning and self.model not in LLM._reasoning_locked:
            kwargs["extra_body"] = {"reasoning": {"enabled": False}}

        last: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self._client.chat.completions.create(**kwargs)
            except Exception as e:  # noqa: BLE001
                last = e
                # Some endpoints (Gemini 3.x among them) reject the disable flag
                # outright with a 400 rather than ignoring it. Retrying the same
                # call four times cannot fix that, and the model then reports as
                # a dead judge — which is how a 3-model panel silently became a
                # 2-model one. Drop the flag once and carry on.
                if _reasoning_mandatory(e) and "extra_body" in kwargs:
                    kwargs.pop("extra_body")
                    if self.model not in LLM._reasoning_locked:
                        LLM._reasoning_locked.add(self.model)
                        print(f"  ! {self.model}: reasoning cannot be disabled on "
                              f"this endpoint — enabling it for every later call")
                    continue
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt * 2)
                continue
            try:
                text = (resp.choices[0].message.content or "").strip()
                u = resp.usage
                details = getattr(u, "prompt_tokens_details", None)
                cached = 0
                if details is not None:
                    cached = (getattr(details, "cached_tokens", None)
                              or (details.get("cached_tokens") if isinstance(details, dict) else 0)
                              or 0)
                usage = Usage(
                    model=self.model,
                    input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                    output_tokens=getattr(u, "completion_tokens", 0) or 0,
                    source=source,
                    finish_reason=(resp.choices[0].finish_reason or ""),
                    cached_tokens=int(cached),
                    provider_usd=getattr(u, "cost", None),
                )
                if usage.truncated:
                    print(f"  ! {self.model} hit max_tokens ({self.max_tokens:,}) "
                          f"on {source or 'call'} — response was CUT OFF", flush=True)
                if not text:
                    raise ValueError("empty completion")
                return text, usage
            except Exception as e:  # noqa: BLE001 - retry anything transient
                last = e
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt * 2)
        raise RuntimeError(f"{self.model} failed after {max_retries} attempts: {last}")

    def complete_json(self, prompt: str, system: str | None = None,
                      source: str = "", max_retries: int = 4
                      ) -> tuple[Any, Usage, str]:
        """Complete and parse JSON. Returns (parsed, usage, raw_response_text).

        A silently-empty parse would understate a system's point count and thus
        distort its precision, so parse failure is a retry, not a shrug. The raw
        text is returned so callers can write it to a transcript — the parsed
        object alone makes it impossible to tell a model that answered badly
        from one that answered well and was parsed badly.
        """
        last: Exception | None = None
        accum: list[Usage] = []
        attempts: list[str] = []
        for attempt in range(max_retries):
            text, usage = self.complete(prompt, system=system, source=source)
            accum.append(usage)
            attempts.append(text)
            try:
                parsed = parse_json_loose(text)
                # Carry the cache and billing fields through the merge. They
                # were being dropped here, so every judge call recorded
                # cached_tokens=0 and provider_usd=None no matter what the
                # provider actually reported.
                billed = [u.provider_usd for u in accum if u.provider_usd is not None]
                merged = Usage(
                    model=self.model,
                    input_tokens=sum(u.input_tokens for u in accum),
                    output_tokens=sum(u.output_tokens for u in accum),
                    source=source,
                    finish_reason=accum[-1].finish_reason,
                    cached_tokens=sum(u.cached_tokens for u in accum),
                    provider_usd=(sum(billed) if len(billed) == len(accum) else None),
                )
                raw = text if len(attempts) == 1 else "\n\n--- RETRY ---\n\n".join(attempts)
                return parsed, merged, raw
            except ValueError as e:
                last = e
        raise RuntimeError(f"{self.model} produced no parseable JSON: {last}")


# ─── Misc ────────────────────────────────────────────────────────────────────

def slugify(text: str, maxlen: int = 80) -> str:
    t = re.sub(r"[^\w\s-]", "", text.lower().strip())
    return re.sub(r"[\s_]+", "-", t)[:maxlen]


def norm_title(title: str) -> str:
    """Aggressive normalisation for title-identity checks (contamination audit)."""
    return re.sub(r"[^a-z0-9]", "", (title or "").lower())
