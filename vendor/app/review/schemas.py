from pydantic import BaseModel, Field, field_validator


def _stringify_benchmark_refs(v):
    """Coerce benchmark reference ids to str.

    The agents' few-shot examples show `["PG3", "PL1"]`, but the model
    sometimes emits the bare ordinal instead — `[1]` — and strict validation
    rejected the WHOLE agent output over it. `review_logger` consumes this
    field as `", ".join(...)`, which already requires strings, so coercing is
    what the only reader assumes rather than a new interpretation.
    """
    if isinstance(v, list):
        return [x if isinstance(x, str) else str(x) for x in v]
    return v


class AtomicFinding(BaseModel):
    id: str                              # "F1", "F2", ...
    agent: str                           # "novelty"|"soundness"|"rigor"|"clarity"
    severity: str                        # "critical"|"major"|"minor"|"nit"
    title: str
    section: str
    # Widened from `int | None`. The model is asked for a line number but often
    # answers with a locator in prose ("Table 1 and fine-tuning results"), and
    # an int-only field made that one string discard every finding the agent
    # produced. Nothing reads `line` arithmetically — it is only ever written
    # from model output and rendered — so keeping the prose is lossless.
    line: int | str | None = None
    body: str
    fix: str
    relatedBenchmarks: list[str] = Field(default_factory=list)
    confidence: float
    auto_fix_possible: bool = False
    fix_category: str | None = None      # "paraphrase"|"equation"|"citation"|"section_expand"|"formatting"
    fixability: str = "moderate"         # "easy"|"moderate"|"hard"

    _coerce_benchmarks = field_validator(
        "relatedBenchmarks", mode="before")(_stringify_benchmark_refs)


class AtomicStrength(BaseModel):
    agent: str = ""                      # "novelty"|"soundness"|"rigor"|"clarity"
    significance: str                    # "groundbreaking"|"major"|"minor"
    title: str
    body: str
    relatedBenchmarks: list[str] = Field(default_factory=list)

    _coerce_benchmarks = field_validator(
        "relatedBenchmarks", mode="before")(_stringify_benchmark_refs)


class DimensionScore(BaseModel):
    score: float
    of: float = 5.0
    label: str


class MetaRecommendation(BaseModel):
    verdict: str
    confidence: float
    overall: float
    # VENDOR CHANGE (additive). `overall` is a 0-5 product score hard-clamped to
    # [1.0, 4.5] by the calibrator, so it can express neither "clear accept" nor
    # "clear reject". Scoring it against real ICLR ratings would measure that
    # clamp rather than review quality. These carry the meta-reviewer's own
    # rating on the venue's native 1-10 scale, from the same rubric the
    # single-agent baseline is given, so the comparison is symmetric.
    # Nullable: a missing rating stays visibly missing instead of becoming a
    # mid-scale guess that the metrics would happily score.
    iclr_rating: int | None = None        # 1-10
    iclr_decision: str | None = None      # "accept" | "reject"
    # VENDOR CHANGE (additive). The calibrator overwrites `overall` in place, so
    # the meta-reviewer's own suggestion is otherwise unrecoverable from the
    # result. Kept so the calibrator's contribution to the final score is
    # visible instead of silently folded into it.
    overall_raw: float | None = None      # `overall` before calibration
    summary: str
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    actionPlan: list[dict] = Field(default_factory=list)  # [{label, items: [finding_id]}]
    acceptance_criteria: list[str] = Field(default_factory=list)  # 2-7 actionable items to get accepted


class BenchmarkPaper(BaseModel):
    id: str                              # "B1", "B2", ...
    title: str
    authors: str
    venue: str
    year: int
    citations: int
    similarity: float
    tags: list[str] = Field(default_factory=list)
    abstract: str = ""                   # Full abstract (from Semantic Scholar) or snippet (from Google Scholar)
    link: str = ""                       # URL to the paper (Semantic Scholar, DOI, or Google Scholar link)
    context_type: str = "paper_global"    # "paper_local" | "paper_global" | "paper_methodology" | "not_paper_local"


class ReviewResult(BaseModel):
    review_id: str
    status: str
    progress_pct: int
    findings: list[AtomicFinding] = Field(default_factory=list)
    strengths: list[AtomicStrength] = Field(default_factory=list)
    dimension_scores: dict[str, DimensionScore] = Field(default_factory=dict)
    meta: MetaRecommendation | None = None
    benchmarks: list[BenchmarkPaper] = Field(default_factory=list)
