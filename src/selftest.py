"""End-to-end dry run on synthetic fixtures — no API keys, no spend.

Fabricates a frozen dataset, generated reviews, extracted points, matches and
judge ratings, then runs metrics -> stats -> controls -> tables for real. Every
computation downstream of generation is exercised, so arithmetic and plumbing
bugs surface before a single dollar is spent on LLM calls.

The fixture is built with KNOWN ground truth — a planted precision, a planted
validity rate, a planted decision accuracy — and the test asserts the pipeline
recovers each one. A metric that silently computes the wrong thing fails here
rather than in the paper.

Writes into data/_selftest/ and results/_selftest/ and cleans up after itself,
so it can never touch or overwrite real experimental data.

    python -m src.selftest
"""
from __future__ import annotations

import io
import json
import os
import random
import shutil
import sys

from . import common
from .sagitra_runner import AGENT_DIMENSIONS, to_iclr_scale


def cfg_threshold() -> float:
    return float(common.load_config()["sagitra"].get("decision_threshold", 6.0))

REPO = common.REPO
SANDBOX_DATA = "data/_selftest"
SANDBOX_RESULTS = "results/_selftest"

N_PAPERS = 24
SYSTEMS = ["S-MA-allDS", "S-SA-Liang-DS"]

# Ground truth planted in the fixture, recovered by the assertions below.
TRUE_PRECISION = {"S-MA-allDS": 0.55, "S-SA-Liang-DS": 0.30}
# Fraction of each system's points the judge panel rates as genuine flaws.
# S-MA is built to be more thorough AND more often right, which is the pattern
# metrics 4 and 5 exist to make visible.
TRUE_VALIDITY = {"S-MA-allDS": 0.70, "S-SA-Liang-DS": 0.35}
DECISION_ACCURACY = {"S-MA-allDS": 0.80, "S-SA-Liang-DS": 0.62}


def patch_config():
    """Redirect all IO into the sandbox and shrink the bootstrap for speed."""
    cfg = common.load_config()
    cfg = json.loads(json.dumps(cfg))
    cfg["paths"]["data"] = SANDBOX_DATA
    cfg["paths"]["results"] = SANDBOX_RESULTS
    cfg["stats"]["bootstrap_n"] = 200
    for m in ("deepseek/deepseek-v4-flash-0731", "anthropic/claude-sonnet-5"):
        cfg["pricing_per_million"][m] = {"input": 0.2, "output": 0.8}
    common._cfg_cache = cfg
    return cfg


def plant_ratings(rng: random.Random, valid: bool) -> dict[str, int]:
    """Three judges' raw 1-5 ratings for one point.

    Valid points draw from {4,5} and invalid from {1,2}, so the mean lands
    cleanly on one side of BOTH taus (3.0 and 4.0). That is deliberate: the
    fixture tests that tau is applied at all and applied consistently, not that
    it discriminates borderline cases — a borderline fixture would make the
    assertion tolerance, not the code, decide whether the test passes.
    """
    models = common.load_config()["judges"]["models"]
    lo, hi = (4, 5) if valid else (1, 2)
    return {m: rng.randint(lo, hi) for m in models}


def build_fixtures(rng: random.Random) -> None:
    papers = []
    tiers = ["oral"] * 5 + ["poster"] * 10 + ["reject"] * 9
    for i, tier in enumerate(tiers):
        pid = f"P{i:03d}"
        n_rev = rng.choice([3, 3, 4])
        base = {"oral": 8.0, "spotlight": 7.0, "poster": 6.0, "reject": 4.0}[tier]
        reviews = [{
            "review_id": f"{pid}r{j}", "reviewer_index": j,
            "review_text": f"review {j} of {pid}",
            "numeric_rating": max(1, min(10, base + rng.uniform(-1, 1))),
        } for j in range(n_rev)]
        papers.append({
            "paper_id": pid, "title": f"Synthetic Paper {i}", "abstract": "abs",
            "year": 2026, "outcome": tier,
            "avg_human_score": sum(r["numeric_rating"] for r in reviews) / n_rev,
            "human_reviews": reviews, "n_human_reviews": n_rev,
            "pdf_path": f"pdfs/{pid}.pdf", "forum_url": "",
            "in_crossmodel_subset": i % 5 == 0,
        })
    common.write_json(common.data_dir("papers") / "papers.json", papers)
    common.write_json(common.data_dir("papers") / "manifest.json",
                      {"n_papers": len(papers), "sha256": "selftest",
                       "strata_actual": {t: tiers.count(t) for t in set(tiers)}})

    # human points
    hstore = common.JsonlStore(common.data_dir("points") / "human.jsonl", key="source_id")
    human_counts: dict[str, list[int]] = {}
    for p in papers:
        human_counts[p["paper_id"]] = []
        for r in p["human_reviews"]:
            n = rng.randint(4, 8)
            human_counts[p["paper_id"]].append(n)
            hstore.append({
                "source_id": f"{p['paper_id']}::{r['review_id']}",
                "paper_id": p["paper_id"], "role": "human",
                "review_id": r["review_id"], "reviewer_index": r["reviewer_index"],
                "numeric_rating": r["numeric_rating"],
                "points": [{"point_id": str(k), "summary": f"novelty concern {k}",
                            "verbatim": f"the experiments and ablation are weak {k}",
                            "polarity": "weakness"} for k in range(1, n + 1)],
                "n_points": n,
            })

    for sid in SYSTEMS:
        accuracy = DECISION_ACCURACY[sid]
        gstore = common.JsonlStore(
            common.data_dir("reviews_generated") / f"{sid}.jsonl", key="paper_id")
        pstore = common.JsonlStore(common.data_dir("points") / f"{sid}.jsonl", key="source_id")
        mstore = common.JsonlStore(common.data_dir("matches") / f"{sid}.jsonl", key="pair_id")
        jstore = common.JsonlStore(common.data_dir("judgments") / f"{sid}.jsonl", key="key")
        shstore = common.JsonlStore(
            common.data_dir("matches") / f"SHUFFLE-{sid}.jsonl", key="pair_id")

        for p_i, p in enumerate(papers):
            pid = p["paper_id"]
            n_sys = rng.randint(5, 9)
            truth_accept = p["outcome"] != "reject"
            correct = rng.random() < accuracy
            pred_accept = truth_accept if correct else not truth_accept
            pred_score = (rng.uniform(6.5, 9) if pred_accept else rng.uniform(2, 5.5))

            is_ma = sid.startswith("S-MA")
            calls = ([{"source": s, "model": "deepseek/deepseek-v4-flash-0731",
                       "prompt_tokens": rng.randint(3000, 6000),
                       "completion_tokens": rng.randint(500, 1500)}
                      for s in ("novelty", "soundness", "rigor", "clarity")]
                     + [{"source": s,
                         "model": "deepseek/deepseek-v4-flash-0731",
                         "prompt_tokens": rng.randint(2000, 5000),
                         "completion_tokens": rng.randint(400, 1200)}
                        for s in ("dedup", "meta_reviewer")]) if is_ma else [{
                "source": "liang_generate",
                "model": "deepseek/deepseek-v4-flash-0731",
                "input_tokens": rng.randint(6000, 7000),
                "output_tokens": rng.randint(800, 1800)}]

            # Product-scale scores, rescaled exactly as sagitra_runner does.
            overall_5 = 1 + (pred_score - 1) * 4 / 9      # invert 1-10 -> 1-5
            agent_5 = {d: round(max(1.0, min(5.0, overall_5 + rng.uniform(-.4, .4))), 1)
                       for d in AGENT_DIMENSIONS}
            meta_scaled = to_iclr_scale(round(overall_5, 1)) if is_ma else None
            agents_scaled = (to_iclr_scale(sum(agent_5.values()) / 4) if is_ma else None)
            thr = cfg_threshold()

            gstore.append({
                "paper_id": pid, "system_id": sid,
                "model": "multi-agent" if is_ma else "single",
                "review_text": f"synthetic {sid} review of {pid}",
                "predicted_decision": ("accept" if pred_accept else "reject") if not is_ma else None,
                "predicted_score": round(pred_score, 1) if not is_ma else None,
                "score_meta_scaled": meta_scaled,
                "score_agents_scaled": agents_scaled,
                "decision_meta": (None if meta_scaled is None else
                                  "accept" if meta_scaled >= thr else "reject"),
                "decision_agents": (None if agents_scaled is None else
                                    "accept" if agents_scaled >= thr else "reject"),
                "agent_scores_5": agent_5 if is_ma else None,
                "meta_prompt": "vendor" if is_ma else None,
                "verdict": "accept" if pred_accept else "reject",
                "overall_5": round(overall_5, 1) if is_ma else None,
                "usage": calls,
                "benchmarks": ([{"title": p["title"], "link": "https://openreview.net/forum?id=x"}]
                               if is_ma and rng.random() < 0.15 else
                               [{"title": "Unrelated Work", "link": "https://doi.org/10.1/x"}]),
            })
            point_ids = [str(k) for k in range(1, n_sys + 1)]
            pstore.append({
                "source_id": f"{pid}::{sid}", "paper_id": pid, "role": "system",
                "system_id": sid,
                "points": [{"point_id": k, "summary": f"novelty issue {k}",
                            "verbatim": f"the baseline comparison is unconvincing {k}",
                            "polarity": "weakness"} for k in point_ids],
                "n_points": n_sys,
            })

            # Judge ratings, stored raw exactly as src.judge writes them.
            # The first paper's last point is deliberately left UNJUDGED, so the
            # missing-data path is exercised rather than assumed.
            for k in point_ids:
                if p_i == 0 and k == point_ids[-1]:
                    continue
                jstore.append({
                    "key": f"{pid}::{sid}::{k}", "paper_id": pid, "system_id": sid,
                    "point_id": k, "point_text": f"novelty issue {k}",
                    "ratings": plant_ratings(rng, rng.random() < TRUE_VALIDITY[sid]),
                    "evidence": {}, "usage": [], "prompt_sha": "selftest",
                })

            for j, n_h in enumerate(human_counts[pid]):
                n_match = min(n_sys, n_h,
                              round(n_sys * TRUE_PRECISION[sid] + rng.uniform(-1, 1)))
                n_match = max(0, n_match)
                mstore.append({
                    "pair_id": f"{sid}::{pid}::{pid}r{j}", "paper_id": pid,
                    "system_id": sid, "kind": "system_vs_human",
                    "human_review_id": f"{pid}r{j}",
                    "n_a": n_sys, "n_b": n_h, "n_matched": n_match,
                    "matches": [{"a": k + 1, "b": k + 1, "similarity": 8,
                                 "rationale": "same concern"} for k in range(n_match)],
                    "n_proposed": n_match + 1,
                    "all_proposed": [{"a": k + 1, "b": k + 1, "similarity": 8,
                                      "rationale": "same concern"} for k in range(n_match)]
                                    + [{"a": 1, "b": n_h, "similarity": 5,
                                        "rationale": "weak link"}],
                    "threshold": 7,
                })
                # Shuffle control: near-zero overlap, as it must be.
                shstore.append({
                    "pair_id": f"SHUF::{sid}::{pid}::{pid}r{j}", "paper_id": pid,
                    "wrong_paper_id": "P999", "system_id": sid, "kind": "shuffled",
                    "human_review_id": f"{pid}r{j}",
                    "n_a": n_sys, "n_b": n_h,
                    "n_matched": 1 if rng.random() < 0.15 else 0,
                    "matches": [], "n_proposed": 0, "all_proposed": [], "threshold": 7,
                })

    # human-vs-human agreement — metrics 1-3 with a reviewer standing in for the
    # system, consumed by metrics.human_agreement_rows. `matches` must be
    # populated, not just `n_matched`: that function counts TP off the match list
    # exactly as per_paper_rows does, so an empty list here would silently render
    # the baseline as 0.000 — "humans never agree" rather than "not measured".
    hm = common.JsonlStore(common.data_dir("matches") / "HUMAN.jsonl", key="pair_id")
    for p in papers:
        counts = human_counts[p["paper_id"]]
        for a in range(len(counts)):
            for b in range(a + 1, len(counts)):
                n_match = round(min(counts[a], counts[b]) * 0.45)
                pairs = [{"a": k + 1, "b": k + 1, "similarity": 8,
                          "rationale": "same concern"} for k in range(n_match)]
                hm.append({
                    "pair_id": f"HUMAN::{p['paper_id']}::{a}::{b}",
                    "paper_id": p["paper_id"], "system_id": "HUMAN",
                    "kind": "human_vs_human",
                    "a_review_id": f"{p['paper_id']}r{a}", "b_review_id": f"{p['paper_id']}r{b}",
                    "n_a": counts[a], "n_b": counts[b], "n_matched": n_match,
                    "matches": pairs, "n_proposed": n_match,
                    "all_proposed": list(pairs), "threshold": 7,
                })


def check_metrics(summary: dict, taus: list[float]) -> None:
    S = summary["systems"]

    print("\n  metrics 1-3 — precision / recall / F1")
    for sid in SYSTEMS:
        s = S[sid]
        print(f"    {sid:22s} P={s['precision']:.3f} (planted {TRUE_PRECISION[sid]:.2f})  "
              f"R={s['recall']:.3f}  F1={s['f1']:.3f}  pts={s['mean_system_points']:.1f}")
        assert abs(s["precision"] - TRUE_PRECISION[sid]) < 0.12, \
            f"{sid}: precision {s['precision']:.3f} far from planted {TRUE_PRECISION[sid]}"
        assert 0 <= s["recall"] <= 1 and 0 <= s["f1"] <= 1
        # F1 must sit between P and R, which catches a swapped-argument bug.
        lo, hi = sorted((s["precision"], s["recall"]))
        assert lo - 1e-9 <= s["f1"] <= hi + 1e-9, f"{sid}: F1 outside [P, R]"
    assert S["S-MA-allDS"]["precision"] > S["S-SA-Liang-DS"]["precision"], \
        "pipeline failed to recover a separation that exists in the fixture"

    print("\n  metrics 4-5 — validity-adjusted, at each tau")
    for tau in taus:
        for sid in SYSTEMS:
            s = S[sid]
            pa, vr = s[f"precision_adj@{tau}"], s[f"validity_rate@{tau}"]
            print(f"    tau={tau:<4g} {sid:22s} P_adj={pa:.3f}  "
                  f"validity={vr:.3f} (planted {TRUE_VALIDITY[sid]:.2f})")
            assert vr is not None, f"{sid}: validity rate missing at tau={tau}"
            assert abs(vr - TRUE_VALIDITY[sid]) < 0.12, \
                f"{sid} tau={tau}: validity {vr:.3f} far from planted {TRUE_VALIDITY[sid]}"
            # Crediting judge-confirmed extras can only ever raise precision.
            assert pa >= s["precision"] - 1e-9, \
                f"{sid} tau={tau}: adjusted precision {pa:.3f} below raw {s['precision']:.3f}"
        assert (S["S-MA-allDS"][f"validity_rate@{tau}"]
                > S["S-SA-Liang-DS"][f"validity_rate@{tau}"]), \
            f"tau={tau}: failed to recover the planted validity separation"
    # Ratings are planted well clear of every tau, so all thresholds must agree.
    # If they diverge, tau is being applied somewhere it should not be.
    for sid in SYSTEMS:
        seen = {round(S[sid][f"validity_rate@{t}"], 9) for t in taus}
        assert len(seen) == 1, f"{sid}: validity moved between taus ({seen})"

    assert (S["S-MA-allDS"]["fp_unjudged"] or 0) > 0, \
        "the planted unjudged point was not reported as missing data"
    print(f"    unjudged points surfaced: "
          f"{ {s: round(S[s]['fp_unjudged'], 3) for s in SYSTEMS} }")

    print("\n  metric 6 — judge agreement")
    p = summary["panel"]
    assert p["alpha"] is not None, f"alpha not computed: {p.get('note')}"
    assert -1 <= p["alpha"] <= 1
    assert p["alpha"] > 0.67, \
        f"alpha {p['alpha']:.3f} on a fixture where judges agree by construction"
    assert p["missing_ratings"] == 0, "planted ratings should be complete where present"
    print(f"    alpha={p['alpha']:.3f} over {p['n_points']} points — {p['interpretation']}")

    print("\n  metrics 7-8 — decision layer, per score variant")
    for sid in SYSTEMS:
        d = S[sid]["decision"]
        is_ma = sid.startswith("S-MA")
        # The multi-agent fixture runs the product's own prompt, so it has no
        # `direct` rating at all; the baseline has only `direct`.
        live = ("meta", "agents") if is_ma else ("direct",)
        dead = ("direct",) if is_ma else ("meta", "agents")
        for v in live:
            x = d[v]
            print(f"    {sid:22s} {v:7s} bal-acc={x['balanced_accuracy']:.3f} "
                  f"MAE={x['score_mae']:.2f}  "
                  f"counts={x['tp_d']}/{x['tn_d']}/{x['fp_d']}/{x['fn_d']}")
            assert 0 <= x["balanced_accuracy"] <= 1
            assert x["n_with_decision"] == N_PAPERS, \
                f"{sid}/{v}: {x['n_with_decision']} decisions, expected {N_PAPERS}"
            assert x["score_mae"] > 0
        for v in dead:
            x = d[v]
            assert x["n_with_decision"] == 0 and x["balanced_accuracy"] is None, \
                f"{sid}/{v}: reported a decision it never produced"
            assert x["score_mae"] is None
    print("    variants a system never produced report None, not 0.000")

    # The rescale must be exact, not approximately right.
    for sid in SYSTEMS:
        if not sid.startswith("S-MA"):
            continue
        assert abs(S[sid]["score_meta_scaled"] - 1) > 0
        assert 1.0 <= S[sid]["score_meta_scaled"] <= 10.0
        assert 1.0 <= S[sid]["score_agents_scaled"] <= 10.0
    # Bounds come from config; the ends must map to the ends of ICLR's scale,
    # and the product's declared maximum must be reachable as a 10.
    from .sagitra_runner import scale_bounds
    lo, hi = scale_bounds()
    for src, want in ((lo, 1.0), (hi, 10.0), ((lo + hi) / 2, 5.5)):
        got = to_iclr_scale(src)
        assert abs(got - want) < 1e-9, f"rescale {src} -> {got}, expected {want}"
    assert hi <= 4.5, (
        f"sagitra.scale_to is {hi}, above the product's clamp of 4.5 — the top "
        f"of the ICLR range would be unreachable")
    print(f"    rescale spans the full ICLR range: {lo}->1.0, {hi}->10.0 "
          f"(midpoint 5.5)")


def check_json_repair() -> None:
    """The vendored parser must salvage what a model wrote, and nothing more.

    Regression for run 20260822-153833, where the meta-reviewer returned a
    rating, a decision, a summary, 4 strengths and 5 weaknesses but left one
    array unclosed — and the whole object was discarded.
    """
    import sys as _sys
    _sys.path.insert(0, str(REPO / "vendor"))
    from app.review.agents.base import safe_parse_json, _close_unterminated

    for s in ('{"a":1,"b":[1,2],"c":"x}]"}', '[{"a":[]},{"b":{"c":1}}]',
              '{"s":"he said \\"hi\\" ]"}', '{"k":"v"}'):
        assert _close_unterminated(s) == s, f"repair mutated valid JSON: {s}"
        assert safe_parse_json(s, expect_array=s.startswith("[")) == json.loads(s)

    shapes = {
        "unclosed array + stray brace": '{"r":5,"w":["a","b"\n}',
        "unclosed nested array": '{"r":5,"w":[{"t":"x"},{"t":"y"}',
        "truncated mid-string": '{"r":5,"w":["done","half-writt',
        "trailing comma + unclosed": '{"r":5,"w":["a","b",',
        "cut right after a key": '{"r":5,"w":',
        "cut mid-key": '{"r":5,"weakn',
        "no closing brace at all": '{"r":5,"w":["a"]',
    }
    for name, s in shapes.items():
        got = safe_parse_json(s, expect_array=False)
        assert got.get("r") == 5, f"{name}: lost a field the model wrote -> {got}"
    assert safe_parse_json('[{"a":1},{"a":2}', expect_array=True) == [{"a": 1}, {"a": 2}]

    for junk in ("not json at all", "", "{{{{", "]]]]"):
        assert safe_parse_json(junk, expect_array=False) == {}, junk
        assert safe_parse_json(junk, expect_array=True) == [], junk
    print(f"  {len(shapes)} truncation shapes recovered, valid JSON untouched, "
          f"garbage still empty")


def check_meta_prompt_variants() -> None:
    """The product's meta prompt must stay byte-identical, and the ICLR variant
    must differ from it by exactly the two spliced blocks."""
    import sys as _sys
    _sys.path.insert(0, str(REPO / "vendor"))
    from app.review.agents.meta_reviewer import (
        VENDOR_SYSTEM_PROMPT, ICLR_SYSTEM_PROMPT, meta_system_prompt)

    assert "iclr_rating" not in VENDOR_SYSTEM_PROMPT, \
        "the vendor prompt has benchmark additions in it"
    assert "iclr_rating" in ICLR_SYSTEM_PROMPT
    assert len(ICLR_SYSTEM_PROMPT) > len(VENDOR_SYSTEM_PROMPT)
    # Removing the two spliced blocks must give back the vendor prompt exactly.
    from app.review.agents import meta_reviewer as mr
    rebuilt = ICLR_SYSTEM_PROMPT.replace(mr._ICLR_JSON_FIELDS, "", 1) \
                                .replace(mr._ICLR_RULES, "", 1)
    assert rebuilt == VENDOR_SYSTEM_PROMPT, \
        "the two prompts have drifted apart beyond the spliced blocks"
    active = meta_system_prompt()
    assert active in (VENDOR_SYSTEM_PROMPT, ICLR_SYSTEM_PROMPT)
    print(f"  vendor prompt intact; ICLR variant differs by exactly the two "
          f"spliced blocks; active = "
          f"{'iclr' if active is ICLR_SYSTEM_PROMPT else 'vendor'}")


#: What Google Scholar hands back as a result snippet — the abstract's opening.
SCHOLAR_SNIPPET = ("We introduce Neon, a method that turns model collapse into a "
                   "usable signal. By fine-tuning a generative model on its own "
                   "synthetic samples and extrapolating away from the degraded "
                   "weights, the method reverses the degradation direction.")


def check_self_retrieval_block() -> None:
    """The paper under review must never survive into its own benchmark set.

    Regression for run 20260822-153833, where Pass 1 searched the paper's exact
    title, Google Scholar returned the submission, and the LLM filter accepted
    it as benchmark PL1 — with an openreview.net link to its own forum.

    The false-positive cases matter as much as the true ones: plenty of genuine
    prior work has a title that is a prefix of the paper's, and dropping the key
    related work would make the novelty agent call a paper novel for the wrong
    reason.
    """
    import sys as _sys
    _sys.path.insert(0, str(REPO / "vendor"))
    from app.review.benchmark_fetch import drop_self_retrievals, is_paper_under_review

    title = "Neon: Negative Extrapolation From Self-Training Improves Image Generation"
    abstract = SCHOLAR_SNIPPET + (" Neon improves image generation across "
                                  "diffusion, flow matching and autoregressive families.")

    must_block = [
        (title, "", "exact"),
        (title.lower(), "", "lowercase"),
        ("NEON: Negative Extrapolation from Self Training Improves Image Generation.",
         "", "punctuation and spacing"),
        ("Neon: Negative Extrapolation From Self-Training Improves Imag…",
         "", "Scholar ellipsis"),
        ("Negative Extrapolation From Self-Training Improves Image Generation",
         "", "leading word dropped"),
        # A Scholar snippet is the abstract's opening, verbatim.
        ("Turning Model Collapse Into Signal", SCHOLAR_SNIPPET,
         "renamed, same abstract"),
    ]
    must_keep = [
        ("Self-consuming generative models go mad", "genuine prior work"),
        ("Attention Is All You Need", "short prefix-style title"),
        ("Scaling Laws for Neural Language Models", "prefix-of-title trap"),
        ("On the stability of iterative retraining of generative models",
         "related but distinct"),
        ("Self-training with noisy student improves imagenet classification",
         "shares vocabulary only"),
    ]
    for cand_title, snippet, label in must_block:
        r = is_paper_under_review({"title": cand_title, "snippet": snippet},
                                  title, abstract)
        assert r, f"self-retrieval NOT blocked ({label}): {cand_title!r}"
    for cand_title, label in must_keep:
        r = is_paper_under_review({"title": cand_title}, title, abstract)
        assert not r, f"genuine benchmark wrongly blocked ({label}): {cand_title!r} — {r}"

    # A title that is a prefix of the paper's is prior work, not the paper.
    assert not is_paper_under_review(
        {"title": "Scaling Laws for Neural Language Models"},
        "Scaling Laws for Neural Language Models Revisited"), \
        "a genuine predecessor paper was blocked as a self-retrieval"

    candidates = ([{"title": t, "snippet": sn} for t, sn, _ in must_block]
                  + [{"title": t} for t, _ in must_keep])
    kept = drop_self_retrievals(candidates, title, abstract)
    assert len(kept) == len(must_keep), \
        f"drop_self_retrievals kept {len(kept)}, expected {len(must_keep)}"
    print(f"  {len(must_block)} self-retrieval shapes blocked, "
          f"{len(must_keep)} genuine benchmarks kept")



def check_context_ablation() -> None:
    """The two arms must differ ONLY in the retrieval context and its protocol.

    Under `digest` every prompt must be byte-identical to the product's, or the
    control arm is not measuring the shipped system. Under `none` the CONTEXT
    block and the citation rules must BOTH be gone — leaving the rules in would
    demand citations from a context that does not exist, which is a confound
    (prompt coherence) rather than an ablation (retrieval).
    """
    import sys as _sys
    _sys.path.insert(0, str(REPO / "vendor"))
    from app.review.agents.base import (agent_system_prompt, agent_user_prompt,
                                        set_agent_context_mode, _agent_context_mode)
    from app.review.agents import novelty, soundness, rigor, clarity
    from .generate import AGENT_CONTEXT_ARM

    assert set(AGENT_CONTEXT_ARM.values()) == {"digest", "none"}, \
        "the ablation needs exactly one control arm and one ablated arm"

    mods = (novelty, soundness, rigor, clarity)
    tok = set_agent_context_mode("digest")
    try:
        for m in mods:
            assert agent_system_prompt(m.SYSTEM_PROMPT) == m.SYSTEM_PROMPT, \
                f"{m.__name__}: the context ablation altered the control prompt"
        assert agent_user_prompt("CTX", "PAPER") == \
            "CONTEXT:\nCTX\n\nPAPER (full content):\nPAPER"
    finally:
        _agent_context_mode.reset(tok)

    tok = set_agent_context_mode("none")
    try:
        for m in mods:
            sp = agent_system_prompt(m.SYSTEM_PROMPT)
            assert "CITATION RULES" not in sp, f"{m.__name__}: citation rules survived"
            assert "[PL1]" not in sp and "[PG3]" not in sp, \
                f"{m.__name__}: citation ID examples survived the strip"
            assert len(sp) < len(m.SYSTEM_PROMPT)
            # No citation demand may survive anywhere, including the JSON schema.
            for phrase in ("cite benchmark", "Cite benchmark", "cite benchmarks",
                           "Cite benchmarks", "benchmark papers that demonstrate"):
                assert phrase not in sp, f"{m.__name__}: {phrase!r} survived"
            assert '"relatedBenchmarks": []' in sp, \
                f"{m.__name__}: relatedBenchmarks should stay in the schema but empty"
            # Structure is preserved: the role line and the rules survive intact.
            assert sp.splitlines()[0] == m.SYSTEM_PROMPT.splitlines()[0]
            for keep in ("Output ONLY the JSON object", "strengths: 2-7 findings",
                         '"severity"', '"fixability"'):
                assert keep in sp, f"{m.__name__}: scrub removed {keep!r}"
        assert agent_user_prompt("", "PAPER") == "PAPER (full content):\nPAPER", \
            "an empty CONTEXT header still announces that context exists"
        # The venue persona is not retrieval, so it survives the ablation.
        assert agent_user_prompt("You are a senior reviewer…", "PAPER").startswith("CONTEXT:")
    finally:
        _agent_context_mode.reset(tok)

    # The mode is per-thread, so two arms can be in flight without cross-talk.
    import threading
    seen = {}

    def worker(mode):
        t = set_agent_context_mode(mode)
        seen[mode] = "CITATION RULES" in agent_system_prompt(novelty.SYSTEM_PROMPT)
        _agent_context_mode.reset(t)

    ts = [threading.Thread(target=worker, args=(m,)) for m in ("digest", "none")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert seen == {"digest": True, "none": False}, \
        f"ablation arm leaked across threads: {seen}"
    print("  control arm byte-identical to the product; ablated arm drops CONTEXT "
          "+ citation rules; no cross-thread leakage")



def check_agents_execute() -> None:
    """Actually CALL all four agents, in both arms, with the LLM stubbed out.

    Regression for a shipped NameError: `agent_system_prompt` was used in every
    agent but never imported, because the edit that added the import matched a
    parenthesised form the files do not use and silently did nothing. The
    existing ablation test imported the helper from `base` directly and checked
    the prompt text, so it passed while every real review returned zero
    findings. Only executing the agent's own code path catches that — an
    unexercised module namespace is an untested one.
    """
    import asyncio
    import sys as _sys
    _sys.path.insert(0, str(REPO / "vendor"))
    import app.review.agents.base as base
    from app.review.agents import novelty, soundness, rigor, clarity

    payload = json.dumps({
        "strengths": [{"significance": "major", "title": "t", "body": "b",
                       "relatedBenchmarks": []}],
        "weaknesses": [{"severity": "major", "title": "t", "section": "s",
                        "line": None, "body": "b", "fix": "f",
                        "fixability": "easy", "relatedBenchmarks": [],
                        "confidence": 0.8}]})
    seen: dict[str, tuple[str, str]] = {}

    async def fake_stream(llm, messages, agent_name, on_event=None, tracker=None,
                          chunk_size=200):
        seen[agent_name] = (messages[0].content, messages[1].content)
        return payload

    agents = (("novelty", novelty, novelty.run_novelty_agent),
              ("soundness", soundness, soundness.run_soundness_agent),
              ("rigor", rigor, rigor.run_rigor_agent),
              ("clarity", clarity, clarity.run_clarity_agent))
    originals = {m: m.stream_llm for _, m, _ in agents}
    for _, m, _ in agents:
        m.stream_llm = fake_stream

    async def drive():
        for name, _, fn in agents:
            for mode in ("digest", "none"):
                tok = base.set_agent_context_mode(mode)
                try:
                    strengths, findings = await fn("PAPER TEXT", [], "depth",
                                                   context="CTXBLOCK")
                    assert strengths and findings, \
                        f"{name}/{mode}: agent returned nothing"
                    sysp, usr = seen[name]
                    assert ("CITATION RULES" in sysp) == (mode == "digest"), \
                        f"{name}/{mode}: wrong citation protocol reached the model"
                    assert "PAPER (full content)" in usr
                finally:
                    base._agent_context_mode.reset(tok)

    try:
        asyncio.run(drive())
    finally:
        for m, fn in originals.items():
            m.stream_llm = fn
    print(f"  all {len(agents)} agents executed in both arms; prompts reached the "
          f"model with the right citation protocol")



def check_baseline_always_scores() -> None:
    """The single-agent baseline must emit a rating on EVERY paper.

    Regression for the 4-paper run 20260822-222422, where 2 of 4 baseline
    reviews hit the 4,096-token output cap. Truncation removes the trailing
    scoring JSON, so those papers silently left metrics 7-8 entirely — and the
    remaining 2 produced an MAE of 0.75 computed on half the sample, which
    reads as the baseline being accurate rather than absent.

    Drives the real `generate()` with the LLM stubbed, over the three shapes
    that matter: a clean response, a truncated one, and one that simply omits
    the block.
    """
    from . import baselines

    paper = common.read_json(common.data_dir("papers") / "papers.json")[0]
    paper = {**paper, "pdf_path": "x.pdf", "abstract": "abs"}
    baselines.extract_pdf_text = lambda p: "BODY TEXT"

    SCORED = '{"iclr_rating": 7, "iclr_decision": "accept", "confidence": 4}'
    # Long enough to clear the minimum-review-length guard, which exists
    # because a 61-char "review" was scored as real on run 20260823-235707.
    BODY = ("Review outline:\n1. Significance and novelty\n"
            + "- The paper proposes a method with clear motivation. " * 12)
    cases = {
        "clean response":       (BODY + "\n" + SCORED, "stop", "inline"),
        "truncated mid-review": (BODY + " and then the text stops mid-sen",
                                 "length", "followup"),
        "block simply absent":  (BODY + " No JSON here.", "stop", "followup"),
    }
    for label, (primary, finish, want_source) in cases.items():
        calls: list[str] = []

        class FakeLLM:
            def __init__(self, model, max_tokens=4096, **kw):
                self.model, self.max_tokens = model, max_tokens

            def complete(self, prompt, system=None, source="", max_retries=4):
                calls.append(source)
                u = common.Usage(self.model, 10, 20, source, finish
                                 if source == "liang_generate" else "stop")
                return (primary if source == "liang_generate" else SCORED), u

        baselines.LLM = FakeLLM
        br = baselines.generate(paper, "S-SA-Liang-DS", "m", REPO)

        assert br.iclr_rating == 7, f"{label}: no rating recovered ({br.iclr_rating})"
        assert br.iclr_decision == "accept", f"{label}: no decision"
        assert br.scoring_source == want_source, \
            f"{label}: scoring_source {br.scoring_source!r}, expected {want_source!r}"
        assert br.truncated == (finish == "length"), f"{label}: truncation not recorded"
        expected_calls = 1 if want_source == "inline" else 2
        assert len(calls) == expected_calls, \
            f"{label}: {len(calls)} LLM calls, expected {expected_calls}"
        # The scoring JSON must never survive into the prose the extractor sees,
        # or it becomes a phantom "point" no human reviewer could match.
        assert "iclr_rating" not in br.review_text, f"{label}: scoring JSON leaked"
        assert len(br.usage) == expected_calls

    # And a review too short to be a review must RAISE, not be scored.
    class ShortLLM(FakeLLM):
        def complete(self, prompt, system=None, source="", max_retries=4):
            return "too short" + SCORED, common.Usage("m", 10, 20, source, "stop")
    baselines.LLM = ShortLLM
    try:
        baselines.generate(paper, "S-SA-Liang-DS", "m", REPO)
        raise AssertionError("a 9-char review was accepted and scored")
    except RuntimeError as e:
        assert "Refusing to score it" in str(e)

    print(f"  rating recovered in all {len(cases)} shapes "
          f"(clean / truncated / block absent); no extra call when not needed")



def check_judge_prompt_versioning() -> None:
    """Ratings from a different judge prompt must never be silently reused.

    v1 asked "is this a legitimate criticism"; v2 asks "is this material to the
    accept/reject decision". Same 1-5 scale, different question. The judge stage
    skips points it has already rated, so without a prompt check a v2 run would
    quietly inherit v1 answers and pool two incompatible questions into one
    alpha and one validity rate.
    """
    from . import judge
    from .common import load_prompt, prompt_hash

    name = judge.judge_prompt_name()
    text = load_prompt(name)
    assert "<PAPER_TEXT>" in text and "<POINT_TEXT>" in text, \
        f"{name}: missing a substitution placeholder"
    assert prompt_hash(text) == prompt_hash(load_prompt(name)), "hash is unstable"

    # Both versions must exist and be genuinely different questions.
    v1, v2 = load_prompt("judge_validity.txt"), load_prompt("judge_validity_v2.txt")
    assert prompt_hash(v1) != prompt_hash(v2)

    # A scratch system id, so this cannot pollute the stores the metrics read.
    store = judge.judgments_store("S-PROMPT-VERSION-DRILL")
    live = prompt_hash(text)
    for pt, sha in (("9", "deadbeefcafe"), ("8", live)):
        store.append({"key": f"P000::drill::{pt}", "paper_id": "P000",
                      "system_id": "drill", "point_id": pt, "point_text": "x",
                      "ratings": {}, "evidence": {}, "usage": [], "prompt_sha": sha})
    fresh = {r["key"] for r in store.read() if r.get("prompt_sha") == live}
    assert "P000::drill::8" in fresh, "a same-prompt rating was not reusable"
    assert "P000::drill::9" not in fresh, \
        "a rating from a DIFFERENT prompt was treated as reusable"
    store.path.unlink()
    print(f"  live prompt {name} (sha {live}); ratings from other prompts are "
          f"re-judged, not pooled")



def check_agent_self_score() -> None:
    """Asking an agent for its own 1-5 must be purely additive, and both scores
    must survive to the metrics.

    The shipped per-agent number is `2.5 + weights(strengths) -
    weights(weaknesses)`, clamped to [1.0, 4.5] — a count of severity
    adjectives the model never sees. This adds a judged alternative WITHOUT
    replacing it, so a run can measure which tracks humans better. If the splice
    ever drops an original rule, the control arm silently becomes a different
    system, so that is asserted rather than assumed.
    """
    import sys as _sys
    _sys.path.insert(0, str(REPO / "vendor"))
    import app.review.agents.base as base
    from app.review.agents import novelty, soundness, rigor, clarity
    from .metrics import SCORE_VARIANTS

    assert "agents" in SCORE_VARIANTS and "agents_llm" in SCORE_VARIANTS, \
        "both the formula and the self-reported variant must be reported"

    for m in (novelty, soundness, rigor, clarity):
        base_prompt = m.SYSTEM_PROMPT
        spliced = base.with_self_score(base_prompt)
        if not base.self_score_enabled():
            assert spliced == base_prompt, "disabled, yet the prompt changed"
            continue
        assert "dimension_score" in spliced
        assert len(spliced) > len(base_prompt)
        # Every non-blank line of the shipped prompt must survive the splice.
        missing = [ln for ln in base_prompt.splitlines()
                   if ln.strip() and ln not in spliced]
        assert not missing, f"{m.__name__}: splice dropped {len(missing)} line(s), first: {missing[0]!r}"

    # Recording: valid values stored, junk and out-of-range rejected rather
    # than clamped — a clamp would invent a judgement the model did not make.
    base.reset_self_scores()
    for agent, val, keep in (("novelty", 3.5, True), ("soundness", "2", True),
                             ("rigor", 9.9, False), ("clarity", None, False),
                             ("clarity", "n/a", False)):
        base.record_self_score(agent, val)
    got = base.self_scores()
    assert got == {"novelty": 3.5, "soundness": 2.0}, f"unexpected: {got}"

    # Per-thread isolation, since papers review concurrently.
    import threading
    seen = {}

    def worker(tag, val):
        base.reset_self_scores()
        base.record_self_score("novelty", val)
        seen[tag] = base.self_scores()

    ts = [threading.Thread(target=worker, args=(t, v)) for t, v in (("a", 2.0), ("b", 4.0))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert seen == {"a": {"novelty": 2.0}, "b": {"novelty": 4.0}}, \
        f"self-scores leaked across threads: {seen}"
    base.reset_self_scores()
    print(f"  self-score {'ON' if base.self_score_enabled() else 'off'}; splice keeps "
          f"every shipped rule; out-of-range rejected; no cross-thread leakage")



def check_consensus_extraction() -> None:
    """Consensus must cut instrument noise without merging distinct concerns.

    Temperature 0 does not pin this extractor: 8 extractions of one identical
    review gave [9,9,13,9,9,9,9,9] with ZERO byte-identical points across runs.
    Precision is TP/|A|, so that swing moves it ~30% on an unchanged paper.
    Replayed over all 56 three-run combinations of that real data, consensus
    took the spread from 4 points (42% of the mean) to 1 (11%).
    """
    from .decompose import consensus_points

    A = {"summary": "No statistical significance testing is reported",
         "verbatim": "The paper reports only mean over three seeds"}
    A2 = {"summary": "Statistical significance testing is absent",      # same concern
          "verbatim": "Only the mean over three seeds is reported"}
    A3 = {"summary": "No significance tests; three seeds only",
          "verbatim": "reports mean over three random seeds"}
    B = {"summary": "Baselines are evaluated at a collapsed setting",   # different
         "verbatim": "VPL is compared in a degenerate configuration"}
    C = {"summary": "The Active Units metric is never defined",         # different
         "verbatim": "AU is used throughout but not introduced"}

    # 3 runs: A appears in all three (reworded), B in two, C in one only.
    kept, rep = consensus_points([[A, B, C], [A2, B], [A3]], 2, 65)
    got = {p["summary"] for p in kept}
    assert len(kept) == 2, f"expected A and B to survive, got {len(kept)}: {got}"
    assert any("significance" in g for g in got), "the 3/3 concern was dropped"
    assert any("collapsed" in g for g in got), "the 2/3 concern was dropped"
    assert not any("Active Units" in g for g in got), \
        "a 1/3 concern survived — support threshold not applied"
    assert rep["n_dropped"] == 1

    # Distinct concerns must never be merged, however many runs they appear in.
    kept2, _ = consensus_points([[B, C], [B, C], [B, C]], 2, 65)
    assert len(kept2) == 2, f"merged two distinct concerns into {len(kept2)}"

    # point_ids must be contiguous and 1-based: the matcher indexes positionally.
    assert [p["point_id"] for p in kept] == [str(i) for i in range(1, len(kept) + 1)]
    for p in kept:
        assert p["support"] >= 2 and p["n_runs"] == 3

    # Deterministic given identical inputs — the whole point of the exercise.
    twice = [consensus_points([[A, B, C], [A2, B], [A3]], 2, 65)[0] for _ in range(2)]
    assert [p["summary"] for p in twice[0]] == [p["summary"] for p in twice[1]]

    # k == 1 must restore single-pass behaviour exactly.
    solo, rep1 = consensus_points([[A, B, C]], 1, 65)
    assert len(solo) == 3, "min_support=1 should keep every point"
    print(f"  {len(kept)} of 3 concerns kept at >=2/3 support; 1/3 dropped; "
          f"distinct concerns never merged; result deterministic")



def check_agent_grounding() -> None:
    """Every finding must be forced to name a locus in THIS paper.

    Fixes a measured defect, not a metric. Shuffle control on run
    20260823-153542 — match each system against a DIFFERENT paper's reviewers:
    S-MA-noCtx scored ratio 4.36 (PASS) and S-MA-allDS 1.04 (FAIL). Same
    pipeline; the retrieval context alone made the output fit a random other
    paper as well as the one it read, because the digest supplies venue-level
    generalities and the shipped CITATION RULES push the agents to cite
    benchmarks rather than the paper.

    Applied to BOTH arms, so the ablation still differs only by context.
    """
    import sys as _sys
    _sys.path.insert(0, str(REPO / "vendor"))
    import app.review.agents.base as base
    from app.review.agents import novelty, soundness, rigor, clarity

    n_done = 0
    for m in (novelty, soundness, rigor, clarity):
        name = m.__name__.split(".")[-1]
        shipped = m.SYSTEM_PROMPT
        out = base.with_grounding(base.with_self_score(
            base.agent_system_prompt(shipped)))
        if not base.grounding_enabled():
            assert out == base.with_self_score(base.agent_system_prompt(shipped)), \
                f"{name}: disabled, yet the prompt changed"
            continue

        assert "paper_evidence" in out, f"{name}: field not spliced"
        assert "GROUNDING (MANDATORY" in out, f"{name}: rules not spliced"
        # The splice must not corrupt the JSON schema — an earlier version
        # inserted before the anchor and produced a doubled comma.
        assert ",," not in out, f"{name}: splice produced a doubled comma"
        blk = out[out.index("{"):out.index("Rules:")]
        assert blk.count("{") == blk.count("}"), f"{name}: unbalanced schema"
        assert blk.count("[") == blk.count("]"), f"{name}: unbalanced schema"
        # Every non-blank line of the shipped prompt must survive.
        missing = [ln for ln in shipped.splitlines() if ln.strip() and ln not in out]
        assert not missing, \
            f"{name}: splice dropped {len(missing)} line(s), first {missing[0]!r}"
        # Grounding must come AFTER the citation rules so it can override them.
        if "CITATION RULES" in out:
            assert out.index("GROUNDING (MANDATORY") > out.index("CITATION RULES"), \
                f"{name}: grounding precedes the citation rules it must override"
        # The worked examples teach the distinction, so both must be present.
        assert "BAD" in out and "GOOD" in out, f"{name}: worked examples missing"
        n_done += 1

    print(f"  grounding spliced into {n_done} agents: schema stays balanced, every "
          f"shipped line survives, and it overrides the citation mandate")



def check_bounded_retry() -> None:
    """An agent must retry a BOUNDED number of times, then fail loudly.

    Regression for run 20260823-235707: 7 of 32 agent calls returned zero
    characters from transport errors ("Upstream idle timeout exceeded",
    "Network connection lost", "Event loop is closed"). The shipped code caught
    them, printed "retrying with fallback", and never retried — the fallback was
    gated on `full_text.strip()`, and an empty string is falsy. Four reviews
    were built and scored from two or three specialists with no error anywhere.

    The contract: at most _STREAM_ATTEMPTS primary calls, then exactly ONE
    fallback call, then raise. Never a retry-until-success loop.
    """
    import asyncio
    import sys as _sys
    _sys.path.insert(0, str(REPO / "vendor"))
    import app.review.agents.base as base

    GOOD = json.dumps({"strengths": [], "weaknesses": []})
    calls: list[str] = []

    class Stub:
        max_tokens = 1000
        model_name = "primary"

        def __init__(self, behaviour):
            self.behaviour = behaviour

        async def astream(self, messages):
            calls.append("primary")
            b = self.behaviour(len([c for c in calls if c == "primary"]))
            if isinstance(b, Exception):
                raise b
            for ch in ([type("C", (), {"content": b, "usage_metadata": None})()]
                       if b else []):
                yield ch

        async def ainvoke(self, messages):
            calls.append("fallback")
            return type("R", (), {"content": self.fallback_text,
                                  "additional_kwargs": {}})()

    def run(behaviour, fallback_text):
        calls.clear()
        stub = Stub(behaviour)
        stub.fallback_text = fallback_text
        orig, base.get_llm = base.get_llm, lambda **kw: stub
        orig_backoff, base._STREAM_BACKOFF = base._STREAM_BACKOFF, 0  # no real sleep
        try:
            return asyncio.run(base.stream_llm(stub, [], "probe"))
        finally:
            base.get_llm, base._STREAM_BACKOFF = orig, orig_backoff

    # 1. Succeeds first time -> exactly one call, no retry, no fallback.
    out = run(lambda n: GOOD, GOOD)
    assert calls == ["primary"], f"a successful call retried: {calls}"

    # 2. Empty then good -> retries the PRIMARY, not the fallback.
    out = run(lambda n: "" if n == 1 else GOOD, GOOD)
    assert calls == ["primary", "primary"], f"expected a primary retry: {calls}"
    assert out.strip(), "recovered text was discarded"

    # 3. Always empty -> bounded primaries, then exactly ONE fallback.
    out = run(lambda n: "", GOOD)
    assert calls == ["primary"] * base._STREAM_ATTEMPTS + ["fallback"], \
        f"attempt budget not respected: {calls}"
    assert calls.count("fallback") == 1, "more than one fallback attempt"

    # 4. Transport exception is treated the same as empty — this is the exact
    #    failure that produced the zero-char agents.
    out = run(lambda n: RuntimeError("Network connection lost."), GOOD)
    assert calls == ["primary"] * base._STREAM_ATTEMPTS + ["fallback"], \
        f"transport error did not trigger the retry path: {calls}"

    # 5. Everything fails -> raises. Never returns an empty review section.
    try:
        run(lambda n: "", "")
        raise AssertionError("returned silently when every attempt failed")
    except RuntimeError as e:
        assert "no usable output" in str(e)
    assert len(calls) == base._STREAM_ATTEMPTS + 1, \
        f"unbounded retrying: {len(calls)} calls"

    print(f"  bounded at {base._STREAM_ATTEMPTS} primary + 1 fallback = "
          f"{base._STREAM_ATTEMPTS + 1} calls max, then raises; a success never "
          f"retries")



def check_clear_invalidates_downstream() -> None:
    """Re-generating a review must invalidate everything derived from it.

    Regression for run 20260822-153833: `_clear` dropped only the review, so
    decompose/match/judge each reported "0 to do" and every metric described the
    PREVIOUS review while the new one sat unused. Nothing errored.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_pilot", REPO / "run_pilot.py")
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)

    papers = common.read_json(common.data_dir("papers") / "papers.json")
    target = papers[0]["paper_id"]

    stores = rp.downstream_stores()
    assert stores, "downstream_stores() found nothing to invalidate"
    before = {s.path.name: len(s.all()) for s in stores}
    dropped = rp._clear([papers[0]], stores)
    assert dropped > 0, "clearing a re-run paper dropped no derived rows"

    for s in stores:
        rows = s.all()
        assert not any(r.get("paper_id") == target for r in rows), \
            f"{s.path.name} still holds rows for a paper being re-reviewed"
        assert len(rows) < before[s.path.name], f"{s.path.name} unchanged"
        assert s._seen == {str(r.get(s.key)) for r in rows}, \
            f"{s.path.name}: _seen rebuilt on the wrong field — has() will lie"
        for r in rows:
            assert s.has(r[s.key]), f"{s.path.name}: has() lost a surviving row"
    print(f"  {dropped} derived rows invalidated across {len(stores)} stores; "
          f"other papers' rows and their keys intact")



def check_collate(run_dir) -> None:
    """The per-paper JSON must carry everything a later averaging pass needs.

    Written against the schema rather than the values: this is the file the
    paper's tables will eventually be built from, so a silently renamed or
    dropped field would surface months later as a missing column.
    """
    from . import collate

    index = collate.collate(run_dir)
    assert index["n_papers"] == N_PAPERS, \
        f"collated {index['n_papers']} papers, expected {N_PAPERS}"
    assert (run_dir / "RESULTS.json").exists()

    for entry in index["papers"]:
        pid = entry["paper_id"]
        pdir = run_dir / "papers" / pid
        assert (pdir / "metadata.json").exists(), f"{pid}: no metadata.json"
        assert (pdir / "result.json").exists(), f"{pid}: no result.json"
        r = json.loads((pdir / "result.json").read_text())

        for key in ("schema_version", "run", "metadata", "human", "systems", "judge"):
            assert key in r, f"{pid}: result.json missing {key!r}"
        for key in ("paper_id", "name", "topic", "outcome", "venue", "year"):
            assert key in r["metadata"], f"{pid}: metadata missing {key!r}"
        assert r["metadata"]["paper_id"] == pid, "subfolder name must be the paper id"
        assert r["human"]["ratings"] and r["human"]["avg_score"] is not None

        for sid, b in r["systems"].items():
            for key in ("scores", "counts", "cost", "timing", "metrics"):
                assert key in b, f"{pid}/{sid}: missing {key!r}"
            for key in ("score_meta_scaled", "score_agents_scaled",
                        "decision_meta", "decision_agents"):
                assert key in b["scores"], f"{pid}/{sid}: scores missing {key!r}"
            for key in ("input_tokens", "output_tokens", "total_tokens",
                        "n_calls", "by_stage"):
                assert key in b["cost"], f"{pid}/{sid}: cost missing {key!r}"
            assert b["cost"]["total_tokens"] > 0, f"{pid}/{sid}: zero tokens"
            assert b["metrics"] and "f1" in b["metrics"], f"{pid}/{sid}: no metrics"

    agg = index["aggregate_over_papers"]
    assert agg, "no across-paper aggregate — the file exists to enable averaging"
    for sid, a in agg.items():
        assert a["n_papers"] == N_PAPERS
        assert a["mean_total_tokens"] > 0
        assert "f1" in (a.get("mean_metrics") or {}), f"{sid}: no mean F1 to average"
    # The index must round-trip through JSON unchanged: it is the interchange
    # format, so anything not serialisable is a defect, not a nuisance.
    assert json.loads(json.dumps(index)) == index
    print(f"  {index['n_papers']} papers collated {index['strata']}; per-paper "
          f"metadata + result JSON and across-paper means all present")



def check_interrupt_recovery() -> None:
    """A stopped run must leave complete results for the papers that finished.

    Drills the real orchestrator with generation stubbed out: papers 1 and 2
    succeed, paper 3 raises KeyboardInterrupt. Runs LAST, because a fresh run
    clears the fixture's generated rows exactly as it would in production. What must hold afterwards is that
    each finished paper was analysed AS IT FINISHED (not only at the end), that
    a final pass still ran, and that the exit code reports the run incomplete.
    """
    # These drills invoke the REAL orchestrator, which clears rows on a fresh
    # run. If the config were ever not pointed at the sandbox, that would
    # destroy real generated reviews — which is exactly what happened once
    # during development, from an ad-hoc drill run outside this file. Refuse
    # rather than trust the caller.
    assert SANDBOX_DATA in str(common.data_dir()), (
        f"REFUSING to drill against {common.data_dir()} — not the sandbox. "
        f"Call patch_config() first.")
    # run_pilot's run directory is NOT under config paths, so the guard above
    # does not cover it. Point it at the sandbox too, or the drill writes
    # fixture papers into real run directories — which it did, leaving a
    # `P000` folder in three of them.
    os.environ["PILOT_RUNS_ROOT"] = str(REPO / SANDBOX_DATA / "_runs")

    import importlib.util
    import sys as _sys

    spec = importlib.util.spec_from_file_location("run_pilot_drill",
                                                  REPO / "run_pilot.py")
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)

    n_papers = len(common.read_json(common.data_dir("papers") / "papers.json"))
    calls = {"n": 0}

    def fake_review_one(paper, pdir, cfg, router, state,
                        arms=("S-MA-allDS",), done=None):
        calls["n"] += 1
        if calls["n"] > 2:
            raise KeyboardInterrupt
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "00_paper.json").write_text("{}")
        return {"paper_id": paper["paper_id"], "sa": None, "ma": {}, "errors": []}

    analysed: list[str] = []
    rp.review_one = fake_review_one
    rp.analyse = lambda run_dir, cfg, quiet, label: analysed.append(label)

    argv, out = _sys.argv, _sys.stdout
    run_dir = None
    try:
        _sys.argv = ["run_pilot.py", "--limit", str(n_papers), "--workers", "1"]
        _sys.stdout = io.StringIO()
        rc = rp.main()
    finally:
        _sys.stdout = out
        _sys.argv = argv

    assert calls["n"] == 3, f"stub called {calls['n']} times, expected 3"
    per_paper = [a for a in analysed if a.startswith("after ")]
    assert per_paper == [f"after 1/{n_papers} papers", f"after 2/{n_papers} papers"], \
        f"finished papers were not analysed as they completed: {analysed}"
    assert analysed[-1] == "final", "no final analysis pass after the interrupt"
    assert rc != 0, "an interrupted run must not report success"

    # Clean up the drill's run directory — it holds stub output, not results.
    for d in sorted((REPO / "runs").glob("*/"), key=lambda x: x.name)[-1:]:
        if (d / "papers").exists() and not any(
                (d / "papers").glob("*/multiagent*")):
            shutil.rmtree(d, ignore_errors=True)
            run_dir = d
    print(f"  2/{n_papers} papers analysed as they finished, final pass ran, "
          f"exit code {rc}; drill dir {run_dir.name if run_dir else '?'} removed")



def check_resume_no_double_work() -> None:
    """--resume must re-run ONLY what is missing, and never duplicate a row.

    The failure this pins down: a paper interrupted between arms is back in
    `todo` because one arm is absent, so without a per-system skip the resume
    re-runs the arms that already finished — paying twice and appending a second
    row. The metrics read the FIRST matching row, so the stale one would win,
    and the cost table would double-count the tokens.
    """
    # These drills invoke the REAL orchestrator, which clears rows on a fresh
    # run. If the config were ever not pointed at the sandbox, that would
    # destroy real generated reviews — which is exactly what happened once
    # during development, from an ad-hoc drill run outside this file. Refuse
    # rather than trust the caller.
    assert SANDBOX_DATA in str(common.data_dir()), (
        f"REFUSING to drill against {common.data_dir()} — not the sandbox. "
        f"Call patch_config() first.")
    # run_pilot's run directory is NOT under config paths, so the guard above
    # does not cover it. Point it at the sandbox too, or the drill writes
    # fixture papers into real run directories — which it did, leaving a
    # `P000` folder in three of them.
    os.environ["PILOT_RUNS_ROOT"] = str(REPO / SANDBOX_DATA / "_runs")

    import importlib.util
    import sys as _sys

    spec = importlib.util.spec_from_file_location("run_pilot_resume",
                                                  REPO / "run_pilot.py")
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)

    papers = common.read_json(common.data_dir("papers") / "papers.json")
    target = papers[0]["paper_id"]
    arms = ("S-MA-allDS", "S-MA-noCtx")

    # Wipe this paper, then leave it half-finished: baseline + one arm present.
    stores = {sid: common.JsonlStore(
        common.data_dir("reviews_generated") / f"{sid}.jsonl", key="paper_id")
        for sid in ("S-SA-Liang-DS", *arms)}
    rp._clear([papers[0]], list(stores.values()))
    for sid in ("S-SA-Liang-DS", "S-MA-allDS"):
        stores[sid].append({"paper_id": target, "system_id": sid, "usage": [],
                            "review_text": "prior", "raw": {}})

    generated: list[tuple[str, str]] = []

    def fake_review_one(paper, pdir, cfg, router, state, a=arms, done=None):
        done = done or set()
        pdir.mkdir(parents=True, exist_ok=True)
        out = {"paper_id": paper["paper_id"], "sa": None, "ma": {}, "errors": []}
        if "S-SA-Liang-DS" not in done:
            generated.append((paper["paper_id"], "S-SA-Liang-DS"))
            out["sa"] = {"paper_id": paper["paper_id"], "usage": [], "raw": {}}
        for sid in a:
            if sid in done:
                continue
            generated.append((paper["paper_id"], sid))
            out["ma"][sid] = {"paper_id": paper["paper_id"], "system_id": sid,
                              "usage": [], "raw": {}, "elapsed_s": 1.0}
        return out

    rp.review_one = fake_review_one
    rp.analyse = lambda *a, **k: None
    rp.report_paper = lambda *a, **k: None      # console formatting, not under test
    prior_runs = {d.name for d in (REPO / "runs").glob("*/")}

    argv, out = _sys.argv, _sys.stdout
    try:
        _sys.argv = ["run_pilot.py", "--limit", "1", "--workers", "1", "--resume"]
        _sys.stdout = io.StringIO()
        rp.main()
    finally:
        _sys.stdout, _sys.argv = out, argv

    assert generated == [(target, "S-MA-noCtx")], \
        f"resume re-ran work that was already done: {generated}"
    for sid, st in stores.items():
        rows = [r for r in st.all() if r["paper_id"] == target]
        assert len(rows) == 1, f"{sid}: {len(rows)} rows for {target}, expected 1"
    assert stores["S-MA-allDS"].all()[-1]["review_text"] == "prior", \
        "the finished arm's stored review was overwritten"

    for d in (REPO / "runs").glob("*/"):
        if d.name not in prior_runs:
            shutil.rmtree(d, ignore_errors=True)
    print(f"  resume re-ran only the missing arm ({generated[0][1]}); "
          f"no duplicate rows, finished work untouched")



def main() -> int:
    cfg = patch_config()
    for d in (REPO / SANDBOX_DATA, REPO / SANDBOX_RESULTS):
        shutil.rmtree(d, ignore_errors=True)

    print("=== truncation audit ===")
    from .audit_truncation import audit
    offenders = audit()
    for path, line, code in offenders:
        print(f"  TRUNCATION {path}:{line}  {code[:80]}")
    assert not offenders, f"{len(offenders)} truncation(s) in the data path"
    print("  no content truncation in the data path")

    taus = [float(t) for t in cfg["judges"]["tau_values"]]
    rng = random.Random(7)
    print("\n=== building synthetic fixtures ===")
    build_fixtures(rng)
    print(f"  {N_PAPERS} papers, {len(SYSTEMS)} systems, "
          f"{len(cfg['judges']['models'])} judges, taus {taus}")

    ok = True
    try:
        from . import controls, cost, judge, metrics, stats, tables

        print("\n=== vendored JSON parser (regression) ===")
        check_json_repair()

        print("\n=== meta-reviewer prompt variants ===")
        check_meta_prompt_variants()

        print("\n=== self-retrieval blocking (regression) ===")
        check_self_retrieval_block()

        print("\n=== retrieval-context ablation ===")
        check_context_ablation()

        print("\n=== per-agent self-score (formula vs judged) ===")
        check_agent_self_score()

        print("\n=== bounded retry, then loud failure ===")
        check_bounded_retry()

        print("\n=== paper-grounding of findings ===")
        check_agent_grounding()

        print("\n=== agents execute end-to-end (stubbed LLM) ===")
        check_agents_execute()

        print("\n=== consensus extraction ===")
        check_consensus_extraction()

        print("\n=== baseline always emits a rating ===")
        check_baseline_always_scores()

        print("\n=== judge prompt versioning ===")
        check_judge_prompt_versioning()

        print("\n=== panel configuration ===")
        models = judge.panel_models()
        print(f"  three distinct families, none of them a generator: {', '.join(models)}")

        print("\n=== metrics ===")
        check_metrics(metrics.build(), taus)

        print("\n=== cost ===")
        data = cost.collect()
        for sid, rows in data.items():
            s = cost.summarize(rows)
            assert s["mean_total_tokens"] > 0, f"{sid} reports zero tokens"
            assert not s["reviews_with_zero_tokens"], f"{sid} has zero-token reviews"
            print(f"  {sid:22s} {s['mean_total_tokens']:>8,.0f} tok  "
                  f"${s['mean_usd_per_review']:.4f}/review")
        ma = cost.summarize(data["S-MA-allDS"])["mean_total_tokens"]
        sa = cost.summarize(data["S-SA-Liang-DS"])["mean_total_tokens"]
        assert ma > sa, "multi-agent should consume more tokens than one call"
        stages = cost.by_stage(data["S-MA-allDS"], cfg)
        assert len(stages) >= 6, f"expected per-stage breakdown, got {list(stages)}"
        print(f"  per-stage breakdown for S-MA-allDS: {list(stages)}")

        print("\n=== controls ===")
        sh = controls.shuffle_report()
        for sid, r in sh.items():
            print(f"  {sid:22s} real={r['real_precision']:.3f} "
                  f"shuf={r['shuffled_precision']:.3f} collapse={r['collapse_confirmed']}")
            assert r["collapse_confirmed"], f"{sid}: fixture shuffle should collapse"
        selfhit = controls.self_hit_audit()
        assert selfhit["S-MA-allDS"]["reviews_retrieving_own_paper"] > 0, \
            "self-hit audit failed to detect planted contamination"
        print(f"  self-hit audit caught {selfhit['S-MA-allDS']['reviews_retrieving_own_paper']}"
              f"/{selfhit['S-MA-allDS']['n_reviews']} planted own-paper retrievals")

        # derangement must have no fixed points
        papers = common.read_json(common.data_dir("papers") / "papers.json")
        mp = controls.shuffle_pairing(papers, 42)
        assert all(k != v for k, v in mp.items()) and len(mp) == len(papers)
        print(f"  shuffle derangement: {len(mp)} papers, no fixed points")

        common.write_json(common.results_dir("tables") / "controls.json",
                          {"shuffle": sh, "self_hit": selfhit,
                           "variance": controls.variance_report()})

        print("\n=== stats ===")
        assert stats.main() == 0
        st = common.read_json(common.results_dir("tables") / "stats.json")
        for sid in SYSTEMS:
            variants = ("meta", "agents") if sid.startswith("S-MA") else ("direct",)
            keys = ["precision", "recall", "f1"]
            keys += [f"{k}@{t}" for t in taus
                     for k in ("precision_adj", "validity_rate")]
            keys += [f"{k}::{v}" for v in variants
                     for k in ("balanced_accuracy", "score_mae")]
            for key in keys:
                c = st["systems"][sid][key]
                assert c["value"] is not None, f"{sid}: no CI for {key}"
                assert c["lo"] <= c["value"] <= c["hi"], \
                    f"{sid} {key}: point estimate {c['value']} outside its CI"
            for v in variants:
                ba = st["systems"][sid][f"balanced_accuracy::{v}"]
                assert 0 <= ba["lo"] and ba["hi"] <= 1, \
                    f"{sid}/{v}: balanced-accuracy CI left [0,1]"
                assert ba["n"] == N_PAPERS, \
                    f"{sid}/{v}: balanced accuracy should resample papers"
        t = st["paired_f1"]
        assert t["mean_diff"] > 0 and t["ci_excludes_zero"], \
            f"paired test failed to separate a real difference: {t}"
        print(f"  paired F1 diff {t['mean_diff']:+.3f} "
              f"[{t['diff_ci']['lo']:+.3f},{t['diff_ci']['hi']:+.3f}] p={t.get('p_value'):.2g}")

        print("\n=== cost table json ===")
        assert cost.main() == 0

        print("\n=== tables ===")
        assert tables.main() == 0
        md = (common.results_dir("tables") / "RESULTS.md").read_text()
        for needed in ("1 Precision", "2 Recall", "3 F1", "4 Precision_adj",
                       "5 Validity rate", "Krippendorff", "7 Balanced accuracy",
                       "8 Score MAE", "S-MA-allDS", "F1 by outcome stratum",
                       "Paired comparison"):
            assert needed in md, f"RESULTS.md missing {needed!r}"
        for tau in taus:
            assert f"tau = {tau:g}" in md, f"RESULTS.md missing the tau={tau:g} block"
        # Retired vocabulary must not reappear anywhere in the report.
        for gone in ("hit rate", "Hit rate", "layer1", "Layer 2", "BERTScore"):
            assert gone not in md, f"RESULTS.md still reports retired metric {gone!r}"
        assert "lower-is-better" in md, "MAE must be labelled as lower-is-better"
        print(f"  RESULTS.md rendered, {len(md.splitlines())} lines, "
              f"both tau blocks present, no retired metrics")

        print("\n=== collate: per-paper JSON + run index ===")
        check_collate(REPO / SANDBOX_DATA / "_run")

        # Last two, because both deliberately mutate the fixture stores: the
        # drill runs the real orchestrator, which clears rows on a fresh run.
        print("\n=== fresh-run invalidation (regression) ===")
        check_clear_invalidates_downstream()

        print("\n=== interrupt recovery (drill) ===")
        check_interrupt_recovery()

        print("\n=== resume: no double work, no duplicate rows ===")
        check_resume_no_double_work()

    except AssertionError as e:
        print(f"\n*** SELFTEST FAILED: {e}")
        ok = False
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"\n*** SELFTEST ERRORED: {e}")
        ok = False
    finally:
        for d in (REPO / SANDBOX_DATA, REPO / SANDBOX_RESULTS):
            shutil.rmtree(d, ignore_errors=True)

    print("\n" + ("ALL SELFTEST CHECKS PASSED" if ok else "SELFTEST FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
