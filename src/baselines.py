"""Liang et al. single-agent baseline, run on DeepSeek / Sonnet / GPT / Claude.

One published prompt (prompts/generate_liang.txt, PRD Appendix A.1) for every
model — we do not write a custom prompt, so the baseline stays strong and
citable, and beating it implies beating a naive one.

Two fairness constraints, both enforced here:
  * identical paper-text budget (config data.paper_token_budget = 6500) for
    every single-agent model, matching Liang so the reference number is faithful;
  * the identical appended scoring block (prompts/scoring_block.txt) that the
    Sagitra meta-reviewer receives, so the Layer 3 comparison is symmetric.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .common import (
    LLM, count_tokens, load_config, load_prompt, parse_json_loose,
    prompt_hash, truncate_to_tokens,
)


@dataclass
class BaselineReview:
    paper_id: str
    system_id: str
    model: str
    review_text: str
    iclr_rating: int | None
    iclr_decision: str | None
    confidence: int | None
    usage: list[dict]
    # How the rating was obtained: "inline" (from the review's own trailing
    # JSON, as Liang's single-call protocol intends) or "followup" (a second,
    # scoring-only call because the first response had no parseable block).
    # Reported so the paper can state how often the fallback was needed.
    scoring_source: str | None
    truncated: bool
    input_chars: int
    input_tokens_paper: int
    paper_token_budget: int | None
    prompt_sha: str


# ── paper text ──────────────────────────────────────────────────────────────

def extract_pdf_text(pdf_path: Path) -> str:
    """PyMuPDF page text joined by newlines.

    Deliberately the same call Sagitra's own app/services/pdf_extract.py makes,
    so both systems read the paper through the same parser and any extraction
    artifact is shared rather than advantaging one side.
    """
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        return "\n".join(page.get_text() for page in doc)


def build_paper_content(title: str, abstract: str, body: str, budget: int | None) -> str:
    """title + abstract + body, truncated to `budget` tokens if one is set.

    `budget: null` in config means send the WHOLE paper — which is what makes
    the single-agent baseline see exactly what the multi-agent system sees, so
    the only difference between them is architecture rather than input length.

    Setting it to 6500 instead reproduces Liang et al.'s published setup, which
    is what their 39.23% reference number was measured under. Whichever is
    chosen is recorded per review in `paper_token_budget`, because the two are
    not comparable to each other.

    Title and abstract are never truncated: cutting them to fit body text would
    strip exactly the content a reviewer leans on hardest.
    """
    head = f"Title: {title}\n\nAbstract: {abstract}\n\n" if abstract else f"Title: {title}\n\n"
    if budget is None:
        return head + body
    remaining = max(0, budget - count_tokens(head))
    return head + truncate_to_tokens(body, remaining)


# ── generation ──────────────────────────────────────────────────────────────

def build_prompt(title: str, paper_content: str) -> str:
    template = load_prompt("generate_liang.txt")
    scoring = load_prompt("scoring_block.txt")
    filled = template.replace("<Title>", title).replace("<Paper_content>", paper_content)
    return f"{filled}\n\n{scoring}"


_SCORE_RE = re.compile(r"\{[^{}]*iclr_rating[^{}]*\}", re.DOTALL)

#: How many times to re-ask for the rating when the review carried no parseable
#: scoring block. The pilot runs once and cannot be repeated, so a paper lost to
#: one malformed completion is a permanently missing data point. Each attempt
#: re-reads the SAME fixed review text, so retrying cannot alter the review or
#: flatter the score — it only recovers a number the model already implied.
_SCORE_ATTEMPTS = 3


def parse_scores(text: str) -> tuple[int | None, str | None, int | None]:
    """Pull the trailing scoring JSON out of the review.

    Returns (rating, decision, confidence), each None when the model omitted or
    garbled it — None rather than a mid-scale default, so a missing score is
    visibly missing instead of silently becoming a guess the metrics would score.
    """
    matches = _SCORE_RE.findall(text)
    if not matches:
        return None, None, None
    try:
        obj = parse_json_loose(matches[-1])
    except ValueError:
        return None, None, None

    rating = obj.get("iclr_rating")
    try:
        rating = max(1, min(10, int(float(rating))))
    except (TypeError, ValueError):
        rating = None

    decision = obj.get("iclr_decision")
    decision = decision.strip().lower() if isinstance(decision, str) else None
    if decision not in ("accept", "reject"):
        decision = None

    conf = obj.get("confidence")
    try:
        conf = max(1, min(5, int(float(conf))))
    except (TypeError, ValueError):
        conf = None

    return rating, decision, conf


def strip_scoring_json(text: str) -> str:
    """Remove the scoring JSON from the prose the extractor will see.

    The block is an evaluation artifact, not review content; leaving it in would
    give the extractor a stray "point" that no human reviewer could ever match.
    """
    return _SCORE_RE.sub("", text).strip()


def score_only(llm: LLM, title: str, review_text: str) -> tuple:
    """Second, short call: emit ONLY the rating JSON for an already-written review.

    Used when the primary response carried no parseable scoring block — most
    often because it was truncated at max_tokens, which takes the trailing JSON
    with it. Measured on the 4-paper run: 2 of 4 baseline reviews lost their
    rating exactly this way, and the surviving 2 produced a flattering MAE
    computed on half the sample.

    The scorer sees the review, not the paper. That mirrors the multi-agent
    side, whose meta-reviewer also scores from its own synthesis rather than
    re-reading the paper — so the comparison stays symmetric. It is capped
    small because the entire expected output is one short JSON object.
    """
    prompt = (
        f'A reviewer wrote the following review of the paper "{title}".\n\n'
        f"REVIEW:\n{review_text}\n\n"
        f"Based on that review, output the reviewer's rating.\n"
        + load_prompt("scoring_block.txt")
    )
    text, usage = llm.complete(prompt, source="liang_score")
    return parse_scores(text), usage, text, prompt


def generate(paper: dict, system_id: str, model: str, pdf_root: Path,
             log_dir: Path | None = None) -> BaselineReview:
    cfg = load_config()
    budget = cfg["data"]["paper_token_budget"]

    body = extract_pdf_text(pdf_root / Path(paper["pdf_path"]).name)
    content = build_paper_content(
        paper["title"], paper.get("abstract", ""), body, budget
    )
    prompt = build_prompt(paper["title"], content)

    # Temperature is left at the provider default, matching Sagitra's review
    # path (which sets none). Pinning it for the baseline only would make it
    # more deterministic than the system it is compared against.
    # reasoning=False for the same reason every instrument disables it: this is
    # a reasoning model, and thinking tokens are charged against the cap but not
    # returned in `content`. On run 20260823-235707 the baseline spent 4,233
    # output tokens on one paper and returned 61 characters — the scoring JSON
    # and no review at all, which scored F1 0.000 and was stored without error.
    llm = LLM(model=model, max_tokens=cfg["generators"].get("sa_max_tokens", 24000),
              reasoning=False)
    text, usage = llm.complete(prompt, source="liang_generate")
    usages = [usage]

    # Liang's protocol is one call, and that is what runs first. But a review
    # with no rating is an unscoreable data point, and silently dropping those
    # papers biases metrics 7-8 toward whichever reviews happened to fit. So if
    # the block is missing, ask for it directly rather than losing the paper.
    # A review shorter than this is not a review. 61 chars slipped through the
    # empty-completion check and was scored as a real one.
    _MIN_REVIEW_CHARS = 400
    prose = strip_scoring_json(text)
    if len(prose) < _MIN_REVIEW_CHARS:
        raise RuntimeError(
            f"{system_id} produced {len(prose)} chars of review for "
            f"{paper['paper_id']} (min {_MIN_REVIEW_CHARS}); "
            f"finish_reason={usage.finish_reason!r}, "
            f"output_tokens={usage.output_tokens}. Refusing to score it.")

    rating, decision, conf = parse_scores(text)
    scoring_source = "inline" if rating is not None else None
    score_raw = score_prompt = None
    score_attempts = 0
    if rating is None:
        why = "response truncated at max_tokens" if usage.truncated else "no scoring block in the response"
        print(f"  ! {paper['paper_id']}: {why} — asking for the rating in a "
              f"separate call", flush=True)
        # LLM.complete retries transport errors, but a call that SUCCEEDS and
        # returns prose with no parseable JSON is not a transport error — it
        # used to fall straight through and lose the paper. The run happens
        # once, so a single unlucky completion must not cost a data point.
        # Re-asking is safe: the review text is already fixed and is not
        # regenerated, so this only re-reads a score off prose that never
        # changes. Same model as the review (and, per config, as the
        # multi-agent side), so no capability difference is introduced.
        for attempt in range(1, _SCORE_ATTEMPTS + 1):
            score_attempts = attempt
            (rating, decision, conf), u2, score_raw, score_prompt = score_only(
                LLM(model=model, max_tokens=2000), paper["title"],
                strip_scoring_json(text))
            usages.append(u2.to_dict())
            if rating is not None:
                scoring_source = "followup"
                break
            print(f"  ! {paper['paper_id']}: follow-up {attempt}/{_SCORE_ATTEMPTS} "
                  f"returned no parseable rating"
                  + ("" if attempt == _SCORE_ATTEMPTS else " — retrying"),
                  flush=True)
        if rating is None:
            print(f"  ! {paper['paper_id']}: NO RATING after {_SCORE_ATTEMPTS} "
                  f"follow-ups — paper kept, excluded from metrics 7-8",
                  flush=True)

    if log_dir:
        # The multi-agent side gets a full transcript from ReviewLogger; write
        # the equivalent here so both systems are auditable the same way.
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "singleagent_prompt.txt").write_text(prompt)
        (log_dir / "singleagent_response_raw.txt").write_text(text)
        (log_dir / "singleagent_transcript.log").write_text(
            f"SINGLE-AGENT REVIEW — {system_id}\n"
            f"{'=' * 72}\n"
            f"paper_id     : {paper['paper_id']}\n"
            f"title        : {paper['title']}\n"
            f"model        : {model}\n"
            f"prompt file  : prompts/generate_liang.txt + scoring_block.txt\n"
            f"prompt sha   : {prompt_hash(load_prompt('generate_liang.txt'))}\n"
            f"paper budget : {'FULL PAPER (no truncation)' if budget is None else f'{budget} tokens'}\n"
            f"paper chars  : {len(content):,}  ({count_tokens(content):,} tokens)\n"
            f"prompt chars : {len(prompt):,}\n"
            f"tokens       : in={usage.input_tokens:,} out={usage.output_tokens:,}\n"
            f"finish       : {usage.finish_reason or 'unknown'}"
            f"{'   *** TRUNCATED AT max_tokens ***' if usage.truncated else ''}\n"
            f"scoring      : {scoring_source or 'FAILED — no rating obtained'}"
            f"{f'  (follow-up attempts: {score_attempts})' if score_attempts else ''}\n"
            f"parsed       : rating={rating} decision={decision} confidence={conf}\n"
            f"{'=' * 72}\n\n"
            f"───── PROMPT SENT TO {model} ─────\n{prompt}\n\n"
            f"───── RAW RESPONSE ─────\n{text}\n"
            + (f"\n───── FOLLOW-UP SCORING PROMPT ─────\n{score_prompt}\n\n"
               f"───── FOLLOW-UP RAW RESPONSE ─────\n{score_raw}\n"
               if score_prompt else "")
        )

    return BaselineReview(
        paper_id=paper["paper_id"],
        system_id=system_id,
        model=model,
        review_text=strip_scoring_json(text),
        iclr_rating=rating,
        iclr_decision=decision,
        confidence=conf,
        usage=[u if isinstance(u, dict) else u.to_dict() for u in usages],
        scoring_source=scoring_source,
        truncated=usage.truncated,
        input_chars=len(content),
        input_tokens_paper=count_tokens(content),
        paper_token_budget=budget,
        prompt_sha=prompt_hash(load_prompt("generate_liang.txt")),
    )
