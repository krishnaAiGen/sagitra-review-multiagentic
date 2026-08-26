"""Shared LLM setup and utilities for review agents."""
from __future__ import annotations

import json
import re
from contextvars import ContextVar
from collections.abc import Awaitable, Callable

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

from app.config import settings

AgentEventCallback = Callable[[dict], Awaitable[None]]


# VENDOR CHANGE. `deepseek-v4-flash-0731` is a REASONING model: its thinking
# tokens count against max_tokens but are never returned in `content`. The
# utility calls in this pipeline were written for a non-reasoning model and cap
# at 256-1024 tokens, so the model spends the entire budget thinking and returns
# an empty string — finish_reason=length, 6/6 of the time at 256. In production
# that is invisible because fallback_model is Sonnet, which rescues every one of
# them; running every stage on DeepSeek exposes it.
#
# Measured on the real benchmark-filter prompt:
#   max_tokens=256,  reasoning on  -> 6/6 empty
#   max_tokens=4096, reasoning on  -> 1/6 empty, 12.5s median, up to 4096 tokens
#   max_tokens=256,  reasoning OFF -> 0/6 empty,  5.1s median, 2-33 tokens
#
# So: reasoning is disabled for the mechanical calls (pick indices, list
# keywords, emit a number), and left ON for the work that needs it — the four
# specialists, the dedup merge and the meta-reviewer.
#
# The cap is set far above any plausible response so nothing is ever truncated.
# max_tokens is a CEILING, not a reservation — an unused ceiling costs nothing,
# whereas a low one silently cuts a review off mid-sentence. The model's own
# limit is 393,216 completion tokens (OpenRouter /api/v1/models), so 100k leaves
# a wide margin while staying comfortably inside it.
DEFAULT_MAX_TOKENS = 100_000
_NO_REASONING = {"reasoning": {"enabled": False}}


# ─── VENDOR CHANGE: retrieval-context ablation ───────────────────────────────
#
# The four specialists all receive one identical CONTEXT block — digested
# insights from the retrieved literature plus a citation table (see
# format_context_for_agent). This switch removes it, so a run can measure what
# the retrieval subsystem is worth.
#
#   "digest"  the shipped behaviour: retrieve -> digest -> context -> agents
#   "none"    no retrieval, no digest, no CONTEXT block, and the citation
#             protocol stripped from every agent's system prompt
#
# Stripping the citation rules is REQUIRED, not a bonus. They say "EVERY body
# field MUST cite at least one benchmark paper inline using the exact IDs from
# context" — with no context that instruction cannot be satisfied, so the model
# either fabricates IDs or spends its output apologising. Either way the arm
# would differ from the control by prompt coherence rather than by retrieval,
# which is a confound, not an ablation. The citation protocol is part of the
# context mechanism and leaves with it.
#
# A ContextVar rather than a module global: run_pilot reviews papers on several
# threads, and the two arms can be in flight at once. A global would let one
# arm's setting leak into the other's agents.
_agent_context_mode: ContextVar[str] = ContextVar("agent_context_mode", default="")

_CITATION_BLOCK = re.compile(r"\n+CITATION RULES.*", re.S)

# Removing the CITATION RULES block is not enough: the JSON schema above it also
# demands inline citations ("MUST cite benchmarks inline as [PL1], [PG3]...")
# and seeds `relatedBenchmarks` with example IDs. Leaving those in would tell an
# agent with no context that it MUST cite from that context — the confound this
# ablation exists to avoid. These scrub the schema's citation clauses while
# leaving every other field description untouched; `relatedBenchmarks` stays in
# the schema but empties, since under ablation there are none to relate to.
_CITE_SCRUB = (
    re.compile(r"\.?\s*(?:MUST c|C)ite benchmarks inline[^\"]*"),
    re.compile(r"\.?\s*Cite benchmark papers that demonstrate the fix[^\"]*"),
    re.compile(r"\.?\s*Reference benchmark papers that demonstrate[^\"]*"),
)
_RELATED = re.compile(r'"relatedBenchmarks": \[[^\]]*\]')


# ─── VENDOR CHANGE: ask each specialist for its own 1-5 score ────────────────
#
# The shipped per-agent number is not a judgement. `_score_agent_simple` starts
# at 2.5, adds a weight per strength and subtracts one per weakness, and clamps
# to [1.0, 4.5] — so the score is a COUNT of severity adjectives, computed after
# the model has finished and never shown to it. An agent that writes five
# careful findings scores worse than one that writes two lazy ones, and the
# difference between "major" and "critical" silently moves the final ICLR score
# by ~1.8 points.
#
# This asks the agent for a holistic 1-5 on its own dimension, in the same call.
# It does NOT replace the formula: both are stored, so the run measures which
# one tracks human ratings better rather than assuming.
#
# Off by default. Turning it on changes the shipped prompt, so the control arm
# is then "product + one output field" rather than the product exactly — stated
# in VENDOR_DIFF and asserted by the selftest.
_SELF_SCORE_FIELD = (
    ',\n  "dimension_score": <number 1.0-5.0, your own holistic rating of THIS '
    'dimension>'
)
_SELF_SCORE_RULE = (
    "\n- dimension_score: rate the paper on YOUR dimension only, 1.0 to 5.0.\n"
    "    5 = exemplary for a top-tier venue on this dimension\n"
    "    4 = clearly above the bar\n"
    "    3 = adequate; would not block acceptance on this dimension alone\n"
    "    2 = below the bar; a reviewer would push back\n"
    "    1 = seriously deficient on this dimension\n"
    "  Judge the paper as a whole on this dimension. Do NOT compute it from the\n"
    "  number of strengths and weaknesses you listed — a paper can be strong\n"
    "  overall with several fixable issues, or weak with few."
)
_SCHEMA_CLOSE = "\n  ]\n}\n\nRules:"


def self_score_enabled() -> bool:
    return bool(getattr(settings, "agent_self_score", False))


def with_self_score(prompt: str) -> str:
    """Splice the self-score field and rule into an agent's system prompt."""
    if not self_score_enabled() or _SCHEMA_CLOSE not in prompt:
        return prompt
    out = prompt.replace(_SCHEMA_CLOSE, "\n  ]" + _SELF_SCORE_FIELD + "\n}\n\nRules:", 1)
    return out.rstrip("\n") + _SELF_SCORE_RULE + "\n"


# Per-agent self-scores for the review in flight. A ContextVar, not a global:
# run_pilot reviews papers on several threads at once and each needs its own.
_self_scores: ContextVar[dict] = ContextVar("agent_self_scores", default={})


def reset_self_scores() -> dict:
    d: dict = {}
    _self_scores.set(d)
    return d


def record_self_score(agent: str, raw_value) -> None:
    """Store one agent's self-reported score, or nothing if it is unusable."""
    try:
        v = float(raw_value)
    except (TypeError, ValueError):
        return
    if 1.0 <= v <= 5.0:          # out of range is missing, not clamped: a
        _self_scores.get()[agent] = v   # clamp would invent a judgement


def self_scores() -> dict:
    return dict(_self_scores.get())


# ─── VENDOR CHANGE: require every finding to point at THIS paper ─────────────
#
# Measured on run 20260823-153542, shuffle control (match each system's review
# against a DIFFERENT paper's reviewers, same year and stratum):
#
#     S-MA-noCtx   real 0.186  shuffled 0.043  ratio 4.36  PASS
#     S-MA-allDS   real 0.170  shuffled 0.163  ratio 1.04  FAIL
#
# Same pipeline, same model, same paper. The only difference is the retrieval
# CONTEXT — and adding it made the output match a random other paper as well as
# the one the agent read. The mechanism is visible in the digest: it supplies
# venue-level generalities ("papers in this area typically report 3-6
# baselines", "statistical methods are largely absent") and the agents return
# them as findings. That is a summary of what ICLR papers usually lack, not
# criticism of the submission.
#
# The shipped CITATION RULES make this worse by construction: "EVERY body field
# MUST cite at least one benchmark paper inline". An agent satisfying that
# instruction is pulled toward the benchmark set and away from the paper.
#
# This block does not delete those rules — deleting them is what the ablation
# arm already does, and doing it here would confound the two changes. It
# INVERTS the priority: grounding in this paper becomes mandatory, benchmark
# citation becomes optional support. It applies to BOTH arms, so the ablation
# still differs only by the presence of context.
#: Appended AFTER the confidence line, so the JSON stays well formed — placing
#: it before produced a doubled comma and an unseparated pair.
_GROUNDING_FIELD = (
    ',\n      "paper_evidence": "<the section, table, figure, equation or exact '
    'number IN THIS PAPER that this finding is about>"'
)
_GROUNDING_RULES = """

GROUNDING (MANDATORY — overrides any citation instruction above):
- The CONTEXT is background for calibrating your standards. It is NOT a source
  of findings. Never report a weakness that you could have written without
  reading this paper.
- EVERY weakness MUST name where in THIS paper it applies: a section, table,
  figure, equation, or a number quoted from the text. Put it in paper_evidence.
- If you cannot name that location, the finding is not grounded — drop it and
  report one fewer. Fewer specific findings beat more generic ones.
- Citing a benchmark is OPTIONAL and secondary. Cite one only when it sharpens
  a claim about THIS paper; never cite one in place of paper evidence.

  BAD  (would apply to any paper in this area — do not write these):
    "The evaluation lacks statistical significance testing, which is standard
     in this field [PL2]."
    "Comparisons to state-of-the-art baselines are insufficient."
  GOOD (could only be written about this paper):
    "Table 3 reports FID 1.02 vs 1.03 for the two best variants over a single
     run, with no seeds or intervals, so the headline SOTA claim rests on a
     0.01 gap that is not shown to exceed noise."
    "Section 4.2 trains on ImageNet-21k while the ResNet-50 baseline in Table 1
     is quoted from Chen et al. on ImageNet-1k, so the gain is confounded
     with training data."
"""


def grounding_enabled() -> bool:
    return bool(getattr(settings, "agent_grounding", False))


def with_grounding(prompt: str) -> str:
    """Splice the paper-grounding field and rules into an agent's prompt."""
    if not grounding_enabled():
        return prompt
    out = prompt
    anchor = '"confidence": 0.0-1.0'
    if anchor in out:                       # weakness schema, all four agents
        out = out.replace(anchor, anchor + _GROUNDING_FIELD, 1)
    return out.rstrip("\n") + _GROUNDING_RULES


def agent_context_mode() -> str:
    """Active mode for THIS thread/task, falling back to config."""
    return _agent_context_mode.get() or getattr(settings, "agent_context", "digest")


def set_agent_context_mode(mode: str):
    if mode not in ("digest", "none"):
        raise ValueError(f"agent_context must be 'digest' or 'none', got {mode!r}")
    return _agent_context_mode.set(mode)


def agent_system_prompt(prompt: str) -> str:
    """The agent's system prompt, minus the citation protocol when ablated.

    Byte-identical to the shipped prompt in every mode but "none".
    """
    if agent_context_mode() != "none":
        return prompt
    out = _CITATION_BLOCK.sub("\n", prompt)
    for rx in _CITE_SCRUB:
        out = rx.sub(".", out)
    out = _RELATED.sub('"relatedBenchmarks": []', out)
    return out.rstrip() + "\n"


def agent_user_prompt(context: str, paper: str) -> str:
    """User message. Drops the CONTEXT header when there is nothing to put in
    it — an empty header still tells the model context exists and happens to be
    blank, which is a different prompt from having no context section at all.

    Keyed on emptiness rather than on the mode: the venue persona is not
    retrieval, so the ablation keeps it and this stays correct either way."""
    if not context.strip():
        return f"PAPER (full content):\n{paper}"
    return f"CONTEXT:\n{context}\n\nPAPER (full content):\n{paper}"


def get_llm(model: str | None = None, max_tokens: int = DEFAULT_MAX_TOKENS,
            reasoning: bool = True) -> ChatOpenAI:
    resolved = model or settings.agent_model
    kwargs: dict = {
        "model": resolved,
        "api_key": settings.openrouter_api_key,
        "base_url": settings.openrouter_base_url,
        "max_tokens": max_tokens,
        # Ask the provider for a usage-bearing final chunk on STREAMED calls.
        # Without this the four specialist agents — which all stream — report
        # zero tokens, so any per-review cost figure silently omits the bulk of
        # the work. Measurement-only: it does not change generated content.
        "stream_usage": True,
    }
    if not reasoning:
        kwargs["extra_body"] = dict(_NO_REASONING)
    return ChatOpenAI(**kwargs)


def _reasoning_of(llm: ChatOpenAI) -> bool:
    """Whether this client has reasoning enabled — so a fallback retry inherits
    it instead of silently re-enabling reasoning on a call that cannot afford it."""
    eb = getattr(llm, "extra_body", None) or {}
    return bool((eb.get("reasoning") or {}).get("enabled", True))


def extract_content(response) -> str:
    """Extract text from LLM response, handling reasoning models that put output in additional_kwargs."""
    if response.content:
        return response.content
    ak = getattr(response, "additional_kwargs", {}) or {}
    for key in ("reasoning_content", "reasoning"):
        val = ak.get(key)
        if val:
            return val if isinstance(val, str) else str(val)
    return ""


async def invoke_with_fallback(
    llm: ChatOpenAI,
    messages: list,
    source_name: str,
    tracker: "TokenTracker | None" = None,
) -> object:
    """Try primary model, fall back to Sonnet on failure or empty response."""
    try:
        response = await llm.ainvoke(messages)
        content = extract_content(response)
        if not content.strip():
            raise ValueError("Empty response from primary model")
        if tracker:
            tracker.track(source_name, response, model=getattr(llm, "model_name", ""))
        return response
    except Exception as e:
        # VENDOR CHANGE: the model name was hardcoded as "Sonnet 5" while the
        # code actually uses settings.fallback_model. Misreporting which model
        # produced a response is unacceptable in a benchmark transcript.
        print(f"[{source_name}] Primary model failed: {e} — retrying with fallback ({settings.fallback_model})")
        fallback = get_llm(model=settings.fallback_model,
                           max_tokens=getattr(llm, "max_tokens", DEFAULT_MAX_TOKENS),
                           reasoning=_reasoning_of(llm))
        response = await fallback.ainvoke(messages)
        if tracker:
            tracker.track(f"{source_name}_fallback", response, model=settings.fallback_model)
        return response


# VENDOR CHANGE. Attempt budget for one agent. STRICTLY BOUNDED — never a
# retry-until-success loop:
#
#     up to _STREAM_ATTEMPTS calls on the primary model,
#     then exactly ONE call on the fallback model,
#     then raise.
#
# So an agent costs at most 3 calls and then fails loudly. Measured on run
# 20260823-235707: 7 of 32 agent calls returned zero characters (22%) from
# transport errors — "Upstream idle timeout exceeded", "Network connection
# lost", "Event loop is closed" — not from the model. The shipped code caught
# those, printed "retrying with fallback", and then never retried, because the
# fallback was gated on `full_text.strip()` and an empty string is falsy. Four
# reviews were built and scored from two or three specialists instead of four,
# with no error anywhere.
#
# Retrying the PRIMARY first is deliberate: a dropped connection says nothing
# about the model, and switching to Sonnet on a transport blip would quietly
# make the all-DeepSeek arm not all-DeepSeek, which is the one thing that arm
# exists to guarantee.
_STREAM_ATTEMPTS = 2
_STREAM_BACKOFF = 3.0


async def _stream_once(llm, messages, agent_name, on_event, tracker, chunk_size):
    """One streaming attempt. Returns (text, usage_chunk) or raises."""
    chunks: list[str] = []
    buffer = ""
    last_chunk = usage_chunk = None
    async for chunk in llm.astream(messages):
        last_chunk = chunk
        # With stream_usage=True the provider emits a final, content-free chunk
        # carrying the token counts. Hold on to whichever chunk actually has
        # usage rather than assuming it is the last one.
        if getattr(chunk, "usage_metadata", None):
            usage_chunk = chunk
        delta = chunk.content or ""
        if not delta:
            continue
        chunks.append(delta)
        buffer += delta
        if on_event and len(buffer) >= chunk_size:
            await on_event({"type": "agent_reasoning", "agent": agent_name,
                            "chunk": buffer})
            buffer = ""
    if on_event and buffer:
        await on_event({"type": "agent_reasoning", "agent": agent_name,
                        "chunk": buffer})
    return "".join(chunks), (usage_chunk or last_chunk)


async def stream_llm(
    llm: ChatOpenAI,
    messages: list,
    agent_name: str,
    on_event: AgentEventCallback | None = None,
    tracker: "TokenTracker | None" = None,
    chunk_size: int = 200,
) -> str:
    """Stream one agent's output. Bounded retries, then fallback, then raise.

    Raises RuntimeError if no attempt produced usable output — deliberately.
    A silent empty return is what let this run store four-agent reviews built
    from two agents.
    """
    import asyncio as _asyncio

    text = ""
    for attempt in range(1, _STREAM_ATTEMPTS + 1):
        try:
            text, uchunk = await _stream_once(llm, messages, agent_name,
                                              on_event, tracker, chunk_size)
            if tracker and uchunk:
                tracker.track(agent_name, uchunk,
                              model=getattr(llm, "model_name", ""))
            if text.strip() and safe_parse_json(text, expect_array=False):
                return text
            why = "empty response" if not text.strip() else "unparseable JSON"
        except Exception as e:                                   # noqa: BLE001
            why = f"{type(e).__name__}: {e}"
        if attempt < _STREAM_ATTEMPTS:
            print(f"[{agent_name}] attempt {attempt}/{_STREAM_ATTEMPTS} failed "
                  f"({why}) — retrying the PRIMARY model")
            await _asyncio.sleep(_STREAM_BACKOFF)
        else:
            print(f"[{agent_name}] {_STREAM_ATTEMPTS} primary attempts failed "
                  f"({why}) — ONE fallback call to {settings.fallback_model}")

    # Exactly one fallback attempt. Not a loop.
    if on_event:
        await on_event({"type": "agent_reasoning", "agent": agent_name,
                        "chunk": "\n\n[Retrying with fallback model...]\n"})
    try:
        response = await get_llm(model=settings.fallback_model,
                                 max_tokens=getattr(llm, "max_tokens", DEFAULT_MAX_TOKENS),
                                 reasoning=_reasoning_of(llm)).ainvoke(messages)
        if tracker:
            tracker.track(f"{agent_name}_fallback", response,
                          model=settings.fallback_model)
        text = extract_content(response)
    except Exception as e:                                       # noqa: BLE001
        print(f"[{agent_name}] fallback also failed: {type(e).__name__}: {e}")
        text = ""

    if not text.strip():
        raise RuntimeError(
            f"{agent_name}: no usable output after {_STREAM_ATTEMPTS} primary "
            f"attempts and 1 fallback. Failing loudly rather than returning an "
            f"empty review section.")
    return text


def strip_json_fences(content: str) -> str:
    """Strip markdown code fences (```json ... ```) from LLM output."""
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*\n?", "", content)
    content = re.sub(r"\n?```\s*$", "", content)
    return content.strip()


def _close_unterminated(text: str) -> str:
    """Close arrays/objects the model left open, dropping any half-written tail.

    Measured failure: the meta-reviewer emitted a complete `iclr_rating`,
    `iclr_decision`, `summary` and `strengths`, then ended its `weaknesses`
    array without a closing "]". Every repair above assumes balanced delimiters,
    so the whole object was discarded and the review fell back to defaults — an
    empty summary, no strengths, no weaknesses and a null rating, from a
    response that had all four.

    Only ever appends closers and truncates an incomplete trailing token. It
    never invents a value, so a recovered object contains exactly what the model
    actually wrote.
    """
    stack: list[str] = []
    in_string = escaped = False
    unbalanced = False
    last_safe = 0                      # end of the last COMPLETED value

    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
                # A string is only a completed VALUE if a colon does not follow
                # it. Treating a dangling key as a value yields {"k"} — the
                # salvage then fails on output the caller could otherwise use.
                rest = text[i + 1:].lstrip()
                if not rest.startswith(":"):
                    last_safe = i + 1
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
                last_safe = i + 1
            else:
                # A closer for a container that was never opened, or opened with
                # the other bracket. This is the exact shape of the observed
                # failure — a stray "}" where a "]" was owed — so it is dropped
                # rather than treated as the end of a good value.
                unbalanced = True
        elif ch in ",:":
            continue                   # punctuation, never the end of a value
        elif not ch.isspace():
            last_safe = max(last_safe, i + 1)   # bare literal: number, true, null

    if not stack and not in_string and not unbalanced:
        return text                    # balanced already; nothing to do here

    # An unterminated string is a value cut mid-write: rewind past it rather
    # than closing the quote, which would fabricate a truncated value.
    head = text[:last_safe].rstrip().rstrip(",").rstrip()
    return head + "".join(reversed(stack))


def safe_parse_json(content: str, expect_array: bool = True):
    """Parse JSON from LLM output, handling common issues like trailing commas."""
    content = strip_json_fences(content)

    # Strip control characters that break JSON parsing
    content = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", content)

    # Try direct parse first
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        first_error = str(e)

    # Extract the JSON structure
    if expect_array:
        start = content.find("[")
        end = content.rfind("]") + 1
    else:
        start = content.find("{")
        end = content.rfind("}") + 1

    # A response cut off at the token limit has an opener and no closer at all.
    # Bailing here throws away everything the model DID write, so take the rest
    # of the text and let the structural repair below close it.
    if start != -1 and end <= start:
        end = len(content)

    if start == -1 or end <= start:
        print(f"[json] ✗ No JSON structure found. First error: {first_error}")
        return [] if expect_array else {}

    extracted = content[start:end]

    # Fix trailing commas: ,] or ,}
    extracted = re.sub(r",\s*([}\]])", r"\1", extracted)

    try:
        return json.loads(extracted)
    except json.JSONDecodeError as e2:
        pass

    # Try replacing single quotes
    try:
        fixed = extracted.replace("'", '"')
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # Last resort: try to find and fix the specific error location
    try:
        # Sometimes LLM puts unescaped newlines in strings
        cleaned = re.sub(r'(?<!\\)\n', '\\n', extracted)
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Structurally incomplete output: an array left unclosed, an object cut off
    # mid-way. Everything above assumes the delimiters are all present and only
    # the punctuation is wrong, so a single missing "]" discards a response that
    # was otherwise complete and parseable.
    try:
        return json.loads(_close_unterminated(extracted))
    except json.JSONDecodeError as e3:
        print(f"[json] ✗ All parsing attempts failed.")
        print(f"[json]   First error: {first_error}")
        print(f"[json]   Last error: {e3}")
        print(f"[json]   First 300 chars: {extracted[:300]}")
        print(f"[json]   Last 200 chars: ...{extracted[-200:]}")
        return [] if expect_array else {}


def format_benchmarks_split(benchmarks: list) -> str:
    """Format benchmarks as digest sections + citation tables grouped by context_type."""
    # Group papers by context type
    groups: dict[str, list] = {}
    for b in benchmarks:
        ct = getattr(b, "context_type", "paper_global")
        groups.setdefault(ct, []).append(b)

    labels = {
        "paper_local": "PAPER_LOCAL (same topic in same venue — venue bar for this topic)",
        "paper_global": "PAPER_GLOBAL (same topic across venues — field standard)",
        "paper_methodology": "PAPER_METHODOLOGY (same method across venues — technique expectations)",
        "not_paper_local": "NOT_PAPER_LOCAL (different topics in same venue — venue general standards)",
    }

    sections = []
    for ct in ["paper_local", "paper_global", "paper_methodology", "not_paper_local"]:
        papers = groups.get(ct, [])
        if not papers:
            continue
        label = labels.get(ct, ct)
        # Citation table (compact — ID + title + authors + venue + link)
        citations = []
        for b in papers:
            line = f"  [{b.id}] \"{b.title}\" ({b.authors}, {b.venue} {b.year}) — {b.citations} citations"
            if b.link:
                line += f" — {b.link}"
            citations.append(line)
        sections.append(f"{label}:\n" + "\n".join(citations))

    return "\n\n" + "\n\n".join(sections) if sections else "(no benchmarks available)"


async def digest_benchmarks(
    benchmarks: list,
    paper_title: str,
    venue: str,
    tracker: "TokenTracker | None" = None,
) -> dict[str, str]:
    """Run one LLM call per context type to extract structured insights from paper abstracts.

    Returns dict like {"paper_local": "insights...", "paper_global": "insights...", ...}
    """
    from app.config import settings as _settings

    groups: dict[str, list] = {}
    for b in benchmarks:
        ct = getattr(b, "context_type", "paper_global")
        groups.setdefault(ct, []).append(b)

    digest_prompts = {
        "paper_local": (
            "These papers are on the SAME topic published in the SAME venue ({venue}).\n"
            "Extract:\n- Typical datasets used (count, names, public/private)\n"
            "- Typical baselines compared (count, which methods)\n"
            "- Statistical methods (CV folds, significance tests)\n"
            "- Ablation/analysis depth\n- Key findings and SOTA results"
        ),
        "paper_global": (
            "These papers are on the SAME topic but from DIFFERENT venues.\n"
            "Extract:\n- State-of-the-art results and benchmarks\n"
            "- Common methods and architectures used\n"
            "- Standard evaluation metrics\n"
            "- Key datasets in this field\n- Research gaps identified"
        ),
        "paper_methodology": (
            "These papers use the SAME METHOD/TECHNIQUE.\n"
            "Extract:\n- Typical experimental setup when using this method\n"
            "- Expected comparisons (e.g., ensemble vs single models)\n"
            "- Method-specific ablations expected\n"
            "- Common hyperparameter reporting\n- Reproducibility standards"
        ),
        "not_paper_local": (
            "These papers are from the SAME VENUE but on DIFFERENT topics.\n"
            "Extract:\n- Venue's typical page count and structure\n"
            "- Code/data availability expectations\n"
            "- Presentation standards (figures, tables count)\n"
            "- Statistical rigor expected\n- Reproducibility expectations"
        ),
    }

    digests: dict[str, str] = {}

    for ct, papers in groups.items():
        if not papers:
            continue
        prompt_template = digest_prompts.get(ct, "Summarize key insights from these papers.")
        prompt = prompt_template.format(venue=venue)

        # Build paper list with abstracts
        paper_list = []
        for p in papers:
            abstract = getattr(p, "abstract", "") or ""
            entry = f"- \"{p.title}\" ({getattr(p, 'authors', '')}, {getattr(p, 'venue', '')} {getattr(p, 'year', '')})"
            if abstract:
                # VENDOR CHANGE: was abstract[:400], roughly two sentences of a
                # 1,200-1,800 char abstract — enough for the opening claim but
                # not the results or limitations. The digest is the ONLY route by
                # which reference-paper content reaches the specialist agents, so
                # this cap decided how much of the literature the reviewers could
                # actually see. Now full.
                entry += f"\n  Abstract: {abstract}"
            paper_list.append(entry)

        user_msg = (
            f"Paper under review: \"{paper_title}\"\n"
            f"Venue: {venue}\n\n"
            f"Papers to analyze:\n" + "\n".join(paper_list) + "\n\n"
            f"{prompt}\n\n"
            f"Return a concise bullet-point summary (5-8 bullets). No JSON, just text."
        )

        print(f"[digest] Sending {ct} digest request ({len(papers)} papers, {len(user_msg)} chars)...")
        llm = get_llm(model=_settings.light_model, max_tokens=DEFAULT_MAX_TOKENS, reasoning=False)
        try:
            messages = [
                SystemMessage(content="You are a research analyst. Extract structured insights from academic papers for peer review purposes."),
                HumanMessage(content=user_msg),
            ]
            response = await invoke_with_fallback(llm, messages, f"digest_{ct}", tracker=tracker)
            digests[ct] = extract_content(response).strip()
            print(f"[digest] ✓ {ct}: {len(digests[ct])} chars")
        except Exception as e:
            import traceback
            print(f"[digest] ✗ {ct} FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            digests[ct] = f"(digest extraction failed: {e})"

    return digests


# ─── Deduplication of findings across agents ─────────────────────────────────

_DEDUP_SYSTEM = """You are a senior academic review editor.
You have received strengths and weaknesses from 4 specialist reviewers (novelty, soundness, rigor, clarity).
Many findings describe the SAME issue from different perspectives — these must be merged.

Your tasks:
1. MERGE duplicate weaknesses: if multiple agents flagged the same underlying issue, keep ONE entry with the best/most comprehensive explanation and the highest severity. Set agent to "merged". Combine relatedBenchmarks from all duplicates.
2. MERGE duplicate strengths: same logic — keep the best version of each unique strength.
3. For each weakness, assess fixability:
   - "easy": can be fixed by adding text, statistics, or minor experiments (e.g., add cross-validation, add confidence intervals, cite missing work)
   - "moderate": requires new experiments or significant rewriting (e.g., run on more datasets, redesign evaluation protocol)
   - "hard": fundamental flaw in approach or data that cannot be easily addressed (e.g., flawed core method, irreproducible data)

Return a JSON object:
{
  "strengths": [
    {"significance": "groundbreaking|major|minor", "title": "...", "body": "...", "relatedBenchmarks": [...]}
  ],
  "weaknesses": [
    {"severity": "critical|major|minor|nit", "title": "...", "section": "...", "body": "...", "fix": "...", "relatedBenchmarks": [...], "confidence": 0.0-1.0, "fixability": "easy|moderate|hard"}
  ]
}

Output ONLY the JSON object, no prose, no markdown fences."""


async def deduplicate_findings(
    all_strengths: list,
    all_findings: list,
    tracker: "TokenTracker | None" = None,
    rlog=None,
) -> tuple[list, list]:
    """Deduplicate and merge findings from multiple agents into unique issues."""
    from app.config import settings as _settings

    # Format strengths for LLM
    s_lines = []
    for s in all_strengths:
        s_lines.append(f"[{s.agent.upper()}] [{s.significance}] {s.title}\n  {s.body}")

    # Format weaknesses for LLM
    w_lines = []
    for f in all_findings:
        # VENDOR CHANGE: was f.fix[:200]. Dedup decides which findings merge and
        # which survive; feeding it a clipped fix means it merges on partial
        # evidence, and the surviving finding can carry the truncated text.
        fix_str = f.fix or ""
        w_lines.append(f"[{f.id}] [{f.agent.upper()}] [{f.severity}] {f.title}\n  Section: {f.section}\n  {f.body}\n  Fix: {fix_str}\n  Benchmarks: {', '.join(f.relatedBenchmarks)}")

    user_msg = (
        f"STRENGTHS ({len(all_strengths)} from 4 agents):\n" + "\n\n".join(s_lines) +
        f"\n\nWEAKNESSES ({len(all_findings)} from 4 agents):\n" + "\n\n".join(w_lines)
    )

    print(f"\n[dedup] Deduplicating {len(all_strengths)} strengths + {len(all_findings)} weaknesses...")
    if rlog:
        rlog._write(f"\n{'─'*78}\n[{rlog._ts()}] DEDUPLICATION — {len(all_strengths)} strengths + {len(all_findings)} weaknesses")

    llm = get_llm(model=_settings.dedup_model, max_tokens=DEFAULT_MAX_TOKENS)
    try:
        messages = [SystemMessage(content=_DEDUP_SYSTEM), HumanMessage(content=user_msg)]
        response = await invoke_with_fallback(llm, messages, "deduplication", tracker=tracker)

        raw = safe_parse_json(extract_content(response), expect_array=False)

        # Parse deduplicated strengths
        from app.review.schemas import AtomicStrength, AtomicFinding
        dedup_strengths = []
        for s in raw.get("strengths", []):
            if isinstance(s, dict):
                dedup_strengths.append(AtomicStrength(
                    agent="merged", significance=s.get("significance", "minor"),
                    title=s.get("title", ""), body=s.get("body", ""),
                    relatedBenchmarks=s.get("relatedBenchmarks", []),
                ))

        # Parse deduplicated weaknesses
        dedup_findings = []
        for i, f in enumerate(raw.get("weaknesses", []), 1):
            if isinstance(f, dict):
                dedup_findings.append(AtomicFinding(
                    id=f"F{i}", agent="merged",
                    severity=f.get("severity", "minor"),
                    title=f.get("title", ""),
                    section=f.get("section", ""),
                    body=f.get("body", ""),
                    fix=f.get("fix", ""),
                    relatedBenchmarks=f.get("relatedBenchmarks", []),
                    confidence=float(f.get("confidence", 0.7)),
                    fixability=f.get("fixability", "moderate"),
                ))

        print(f"[dedup] ✓ Merged: {len(all_strengths)} → {len(dedup_strengths)} strengths, {len(all_findings)} → {len(dedup_findings)} weaknesses")

        # If dedup returned empty results (JSON parse failed silently), fall back to originals
        if not dedup_strengths and not dedup_findings and (all_strengths or all_findings):
            print(f"[dedup] ⚠ Dedup returned 0 results but originals exist — falling back to originals")
            if rlog:
                rlog._write(f"  WARNING: Dedup returned empty — using original {len(all_strengths)} strengths + {len(all_findings)} findings")
            return all_strengths, all_findings

        if rlog:
            rlog._write(f"  Result: {len(dedup_strengths)} unique strengths, {len(dedup_findings)} unique weaknesses")
            for s in dedup_strengths:
                rlog._write(f"    + [{s.significance}] {s.title}")
            for f in dedup_findings:
                rlog._write(f"    - [{f.severity}] [{f.fixability}] {f.title}")

        return dedup_strengths, dedup_findings
    except Exception as e:
        print(f"[dedup] ✗ Deduplication failed: {e} — using original findings")
        if rlog:
            rlog._write(f"  FAILED: {e} — using original findings")
        return all_strengths, all_findings


def format_context_for_agent(digests: dict[str, str], benchmarks: list) -> str:
    """Format pre-digested insights + citation tables for agent prompts."""
    groups: dict[str, list] = {}
    for b in benchmarks:
        ct = getattr(b, "context_type", "paper_global")
        groups.setdefault(ct, []).append(b)

    labels = {
        "paper_local": "PAPER_LOCAL INSIGHTS (same topic in same venue)",
        "paper_global": "PAPER_GLOBAL INSIGHTS (same topic across venues)",
        "paper_methodology": "PAPER_METHODOLOGY INSIGHTS (same method/technique)",
        "not_paper_local": "NOT_PAPER_LOCAL INSIGHTS (same venue, general standards)",
    }

    citation_labels = {
        "paper_local": "PAPER_LOCAL CITATIONS",
        "paper_global": "PAPER_GLOBAL CITATIONS",
        "paper_methodology": "PAPER_METHODOLOGY CITATIONS",
        "not_paper_local": "NOT_PAPER_LOCAL CITATIONS",
    }

    sections = []
    for ct in ["paper_local", "paper_global", "paper_methodology", "not_paper_local"]:
        digest = digests.get(ct)
        papers = groups.get(ct, [])

        if not digest and not papers:
            continue

        # Insights
        if digest:
            sections.append(f"{labels.get(ct, ct)}:\n{digest}")

        # Citation table
        if papers:
            cites = []
            for b in papers:
                line = f"  [{b.id}] \"{b.title}\" ({getattr(b, 'authors', '')}, {getattr(b, 'venue', '')} {getattr(b, 'year', '')})"
                if getattr(b, "link", ""):
                    line += f" — {b.link}"
                cites.append(line)
            sections.append(f"{citation_labels.get(ct, ct)}:\n" + "\n".join(cites))

    return "\n\n" + "\n\n".join(sections) if sections else "(no context available)"


_CALIBRATOR_SYSTEM = """You are a score calibration reviewer (like an area chair at a top venue).
A meta-reviewer has scored this paper. Your job is to verify the score is consistent with the actual findings.

CALIBRATION GUIDELINES:
- ≥2 critical (hard-to-fix): should not exceed 2.0
- ≥1 critical (hard): should not exceed 2.5
- ≥1 critical (moderate/easy): should not exceed 3.5
- ≥3 major (hard): should not exceed 2.5
- ≥3 major (moderate): should not exceed 3.0-3.2
- ≥3 major (easy/fixable): can go up to 3.5 if strengths are strong
- 1-2 major only: can reach 3.8 if strengths outweigh
- No major, only minor/nit: can reach 4.0-4.5
- Max score is 4.5 (no paper is perfect)
- Min score is 1.0

Consider: are the weaknesses fundamental flaws or addressable methodology gaps?
If the meta-reviewer's score is reasonable given the issues, keep it.
If inflated given the weaknesses, lower it.
If too harsh given fixable issues + strong contributions, raise it slightly.

Return ONLY a JSON object: {"score": X.X, "reasoning": "one sentence justification"}
No markdown fences, no prose."""


async def calibrate_score(
    strengths: list,
    findings: list,
    meta_score: float,
    meta_summary: str,
    tracker: "TokenTracker | None" = None,
) -> dict:
    """LLM-based score calibration — verifies meta-reviewer's score against findings."""
    from app.config import settings as _settings

    # Build strengths summary with full titles
    s_lines = []
    for s in strengths:
        s_lines.append(f"- [{s.significance}] {s.title}")

    # Build weaknesses summary with full titles + fixability
    w_lines = []
    for f in findings:
        w_lines.append(f"- [{f.severity}, {f.fixability}] {f.title}")

    user_msg = (
        f"STRENGTHS ({len(strengths)}):\n" + ("\n".join(s_lines) or "- (none)") +
        f"\n\nWEAKNESSES ({len(findings)}):\n" + ("\n".join(w_lines) or "- (none)") +
        f"\n\nMETA-REVIEWER SCORE: {meta_score}/5"
        f"\nMETA-REVIEWER SUMMARY: {meta_summary}"
    )

    print(f"\n[calibrator] Calibrating meta score {meta_score}/5 with {len(strengths)} strengths + {len(findings)} weaknesses...")

    llm = get_llm(model=_settings.meta_model, max_tokens=DEFAULT_MAX_TOKENS, reasoning=False)
    try:
        response = await invoke_with_fallback(
            llm,
            [SystemMessage(content=_CALIBRATOR_SYSTEM), HumanMessage(content=user_msg)],
            "calibrator", tracker=tracker,
        )
        raw = safe_parse_json(extract_content(response), expect_array=False)
        score = float(raw.get("score", meta_score))
        reasoning = raw.get("reasoning", "")
        # Enforce hard bounds
        score = round(max(1.0, min(4.5, score)), 1)
        print(f"[calibrator] Meta: {meta_score}/5 → Calibrated: {score}/5 — {reasoning}")
        return {"score": score, "reasoning": reasoning}
    except Exception as e:
        print(f"[calibrator] Failed: {e} — keeping meta score {meta_score}")
        return {"score": round(max(1.0, min(4.5, meta_score)), 1), "reasoning": "calibration failed, using meta score"}


class TokenTracker:
    """Accumulates token usage across all LLM calls in a review pipeline."""

    # Per-million-token pricing (OpenRouter)
    MODEL_PRICING: dict[str, tuple[float, float]] = {
        "deepseek/deepseek-v3.2": (0.25, 0.38),
        "deepseek/deepseek-v4-flash-0731": (0.20, 0.80),
        "deepseek/deepseek-v4-flash": (0.20, 0.80),  # retired id, kept for old runs
        "anthropic/claude-sonnet-5": (2.0, 10.0),
        "google/gemini-3-flash-preview": (0.50, 3.00),
    }

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def track(self, source: str, response: object, model: str = "") -> None:
        # Two shapes to handle. Non-streamed .ainvoke() responses carry
        # response_metadata["token_usage"] with prompt_/completion_tokens.
        # Streamed chunks (with stream_usage=True) instead carry LangChain's
        # normalised usage_metadata with input_/output_tokens. Reading only the
        # former is why streamed specialist calls used to record 0/0.
        usage_meta = getattr(response, "usage_metadata", None) or {}
        if usage_meta:
            prompt_tokens = usage_meta.get("input_tokens", 0)
            completion_tokens = usage_meta.get("output_tokens", 0)
        else:
            metadata = getattr(response, "response_metadata", {}) or {}
            usage = metadata.get("token_usage") or metadata.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
        self.calls.append({
            "source": source,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        })

    def _cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        pricing = self.MODEL_PRICING.get(model)
        if not pricing:
            return 0.0
        return (prompt_tokens * pricing[0] + completion_tokens * pricing[1]) / 1_000_000

    def summary(self) -> dict:
        total_in = sum(c["prompt_tokens"] for c in self.calls)
        total_out = sum(c["completion_tokens"] for c in self.calls)
        total_cost = sum(self._cost(c["model"], c["prompt_tokens"], c["completion_tokens"]) for c in self.calls)
        return {
            "prompt_tokens": total_in,
            "completion_tokens": total_out,
            "total_tokens": total_in + total_out,
            "total_cost": total_cost,
            "calls": len(self.calls),
        }

    def by_source(self) -> dict[str, dict]:
        result: dict[str, dict] = {}
        for c in self.calls:
            src = c["source"]
            if src not in result:
                result[src] = {"prompt": 0, "completion": 0, "cost": 0.0, "calls": 0}
            result[src]["prompt"] += c["prompt_tokens"]
            result[src]["completion"] += c["completion_tokens"]
            result[src]["cost"] += self._cost(c["model"], c["prompt_tokens"], c["completion_tokens"])
            result[src]["calls"] += 1
        return result

    def usage_payload(self) -> dict:
        """Everything an external evaluation harness needs to cost one review.

        `calls` is the raw per-call list — stage, model, input/output tokens —
        so a benchmark can attribute cost per pipeline stage and recompute USD
        from its own price table rather than trusting MODEL_PRICING above.
        """
        return {
            "summary": self.summary(),
            "by_source": self.by_source(),
            "calls": list(self.calls),
        }

    def print_summary(self) -> None:
        s = self.summary()
        print(f"\n{'='*60}")
        print(f"TOKEN USAGE SUMMARY")
        print(f"  Total calls    : {s['calls']}")
        print(f"  Prompt tokens  : {s['prompt_tokens']:,}")
        print(f"  Output tokens  : {s['completion_tokens']:,}")
        print(f"  Total tokens   : {s['total_tokens']:,}")
        print(f"  Estimated cost : ${s['total_cost']:.4f}")
        for src, d in sorted(self.by_source().items()):
            total = d["prompt"] + d["completion"]
            print(f"  {src:20s}: {total:>8,} tokens ({d['calls']} calls, ${d['cost']:.4f})")
        print(f"{'='*60}")
