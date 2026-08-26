"""Enforce the PRD's non-negotiable config invariants.

Run before every stage. These are the rules that, if broken, silently invalidate
the whole comparison rather than raising an error anywhere else.
"""
from __future__ import annotations

import sys

from .common import load_config


def validate(cfg: dict | None = None, require_prices: bool = False) -> list[str]:
    cfg = cfg or load_config()
    errs: list[str] = []
    gen = cfg["generators"]
    ev = cfg["evaluation"]

    # PRD Appendix B, hard rule 1: architecture is the only variable in Comp. A.
    if gen["sa_ds_model"] != gen["sagitra_model"]:
        errs.append(
            f"sa_ds_model ({gen['sa_ds_model']!r}) != sagitra_model "
            f"({gen['sagitra_model']!r}). Comparison A would be confounded."
        )

    # PRD Appendix B, hard rule 2 + PRD 8 fairness rule: one frozen instrument.
    for k in ("extractor_model", "matcher_model"):
        if not ev.get(k):
            errs.append(f"evaluation.{k} is unset; the instrument must be frozen.")
    if ev.get("temperature") not in (0, 0.0):
        errs.append("evaluation.temperature must be 0 -- instruments measure, not compete.")

    # PRD 8: threshold identical everywhere, Liang's 7.
    if ev.get("match_threshold") != 7:
        errs.append(
            f"match_threshold is {ev.get('match_threshold')!r}, not 7. Liang's "
            f"threshold is 7; changing it breaks comparability with their 39.23%."
        )

    # PRD 4: strata must sum to the sample sizes.
    d = cfg["data"]
    if sum(d["strata"].values()) != d["n_papers"]:
        errs.append(f"strata sum to {sum(d['strata'].values())}, not n_papers={d['n_papers']}.")
    if sum(d["strata_crossmodel"].values()) != d["n_papers_crossmodel"]:
        errs.append(
            f"strata_crossmodel sum to {sum(d['strata_crossmodel'].values())}, "
            f"not n_papers_crossmodel={d['n_papers_crossmodel']}."
        )

    # Only the models actually in play must be resolved. GPT/Claude are deferred
    # (run.systems_tier2 is empty), so their placeholders must not block a
    # DeepSeek-only run -- but they DO block the moment tier 2 is populated.
    active = set(cfg["run"]["systems_tier1"]) | set(cfg["run"]["systems_tier2"])
    key_for = {
        "S-SA-Liang-DS": "sa_ds_model", "S-SA-Liang-Sonnet": "sa_sonnet_model",
        "S-SA-Liang-GPT": "sa_gpt_model", "S-SA-Liang-Claude": "sa_claude_model",
        "S-MA-allDS": "sagitra_model",
    }
    active_keys = {key_for[s] for s in active if s in key_for} | {"sagitra_model", "sa_ds_model"}
    for k in sorted(active_keys):
        v = gen.get(k, "")
        if isinstance(v, str) and v.startswith("DECIDE"):
            errs.append(f"generators.{k} is still the placeholder {v!r} but "
                        f"is needed by an active system.")

    # The vendored pipeline must run every stage on the same model as the
    # single-agent baseline, or S-MA-allDS is not a same-model comparison.
    vendor = cfg.get("vendor", {})
    stage_models = {vendor.get(k) for k in
                    ("agent_model", "light_model", "dedup_model", "meta_model", "fallback_model")}
    if "S-MA-allDS" in active:
        if stage_models != {gen["sagitra_model"]}:
            errs.append(
                f"S-MA-allDS requires every vendor.* stage model to equal "
                f"sagitra_model ({gen['sagitra_model']!r}); got {sorted(m for m in stage_models if m)}. "
                f"Otherwise Comparison A is not a same-model test."
            )

    # Metrics Spec Part 4: the validity panel. Checked here rather than only in
    # src.judge, because a bad panel is discovered otherwise after every review
    # has already been generated and paid for.
    j = cfg.get("judges", {})
    models = list(j.get("models") or [])
    if len(models) != 3:
        errs.append(f"judges.models must list exactly 3 models, got {len(models)}.")
    families = {m.split("/")[0] for m in models}
    if models and len(families) != len(models):
        errs.append(
            f"judges.models must come from 3 DIFFERENT families or they share a "
            f"self-preference bias; got {sorted(families)}."
        )
    generating = {gen["sagitra_model"], gen["sa_ds_model"]}
    for m in models:
        if m in generating:
            errs.append(f"judge {m!r} also generates the reviews under test; the "
                        f"panel must exclude the generating model.")
    taus = j.get("tau_values") or []
    if not taus:
        errs.append("judges.tau_values is empty; metrics 4 and 5 need at least one tau.")
    for t in taus:
        if not isinstance(t, (int, float)) or not 1.0 <= float(t) <= 5.0:
            errs.append(f"judges.tau_values contains {t!r}, outside the 1-5 rating scale.")
    if j.get("temperature") not in (0, 0.0):
        errs.append("judges.temperature must be 0 -- the panel measures, it does not write.")

    # Prices: only required once we start costing (PRD 11 -- reproducible, not
    # hand-estimated), so generation can proceed before they are filled. Only
    # models an active system actually uses are required.
    if require_prices:
        needed = {gen[k] for k in active_keys if not str(gen.get(k, "")).startswith("DECIDE")}
        for model in sorted(needed):
            p = cfg["pricing_per_million"].get(model) or {}
            if p.get("input") is None or p.get("output") is None:
                errs.append(f"pricing_per_million[{model!r}] is unset but the model is in use.")

    return errs


def main() -> int:
    errs = validate(require_prices="--prices" in sys.argv)
    if errs:
        print("config.yaml FAILED validation:\n")
        for e in errs:
            print(f"  x {e}")
        return 1
    print("config.yaml OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
