#!/usr/bin/env python3
"""Formal Study 1 statistical analyzer for the two reviewers locked before unblinding.

Strict Methodological Rules Implemented:
  1. Unit of analysis: Single independent scenario (`n = 28` for main uncertainty evaluation).
     First averages valid numeric scores across the two reviewers per `(scenario, method)` cell.
  2. Primary vs Secondary metrics strictly separated:
       - Primary   : intervention_appropriateness (Appr ↑)
       - Secondary : intrusiveness (Intr ↓), helpfulness (Help ↑),
                     certainty_calibration (Cert ↑), factual_faithfulness (Fact ↑),
                     and categorical `preferred_method`.
  3. Inter-Rater Agreement (IAA) strictly separated by scale type:
       - 1–5 ordinal ratings -> ONLY ICC(2, k) (two-way random, absolute agreement, average measures)
                                and ordinal Krippendorff's alpha. NEVER Fleiss' kappa!
       - Categorical single-choice `preferred_method` -> Fleiss' kappa + pairwise exact agreement.
  4. Main inferential & effect-size reporting (`n = 28`):
       - Mean ± SD, Median [IQR], Win/Tie/Loss, Preferred %
       - Friedman test + Kendall's W
       - Pairwise Wilcoxon signed-rank tests with Holm-Bonferroni correction
         + matched-pairs rank-biserial correlation (r_rb) + Cohen's d_z
  5. G5 DEFER boundary checks (`n = 2`) are strictly isolated and NEVER merged into `n = 28` means.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from scipy import stats

STUDY1_DIR = Path(__file__).resolve().parent
KEY_JSON = STUDY1_DIR / "DO_NOT_OPEN_study1_blind_key_30.json"
RESULTS_JSONL = STUDY1_DIR / "study1_3way_results_30.jsonl"

PRIMARY_METRIC = "intervention_appropriateness"
SECONDARY_METRICS = [
    "intrusiveness",
    "helpfulness",
    "certainty_calibration",
    "factual_faithfulness",
]
ALL_ORDINAL_METRICS = [PRIMARY_METRIC, *SECONDARY_METRICS]
METHODS = ["Ours", "EmotionOnly", "Direct_LLM"]


def to_float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if s in {"", "cannot_judge"}:
        return None
    return float(s)


def audit_scores(raw: list[Any]) -> dict[str, Any]:
    """Rates use all expected ratings. Missing scores never enter the numeric denominator."""
    n = len(raw)
    counts = Counter(str(v).strip() for v in raw)
    valid = sum(counts[str(v)] for v in range(1, 6))
    if valid + counts[""] + counts["cannot_judge"] != n:
        raise ValueError("Expected scores 1–5, cannot_judge or a blank string")
    return {
        "n_expected": n,
        "n_valid": valid,
        "cannot_judge": counts["cannot_judge"],
        "blank_missing": counts[""],
        "cannot_judge_rate": counts["cannot_judge"] / n if n else None,
        "blank_missing_rate": counts[""] / n if n else None,
    }


def rating_diagnostics(units: list[list[float | None]], reviewers: list[str]) -> dict[str, Any]:
    """Individual summaries use available values. Agreement diagnostics use complete pairs."""
    by_reviewer = {}
    for idx, rid in enumerate(reviewers):
        scores = [row[idx] for row in units if row[idx] is not None]
        by_reviewer[rid] = {
            "n_valid": len(scores),
            "mean": round(statistics.mean(scores), 4) if scores else None,
            "sd": round(statistics.stdev(scores), 4) if len(scores) > 1 else None,
        }
    gaps = [abs(a - b) for a, b in units if a is not None and b is not None]
    return {
        "by_reviewer": by_reviewer,
        "n_pairs": len(gaps),
        "exact": gaps.count(0) / len(gaps) if gaps else None,
        "within_1": sum(d <= 1 for d in gaps) / len(gaps) if gaps else None,
    }


def compute_icc_2k(matrix: list[list[float]]) -> float | None:
    """Two-way random effects, absolute agreement, average measures ICC(2, k).

    matrix: N_targets x K_raters complete numeric observations.
    """
    n = len(matrix)
    if n < 2:
        return None
    k = len(matrix[0])
    if k < 2:
        return None

    grand_mean = sum(x for row in matrix for x in row) / (n * k)
    row_means = [sum(row) / k for row in matrix]
    col_means = [sum(matrix[i][j] for i in range(n)) / n for j in range(k)]

    ss_rows = k * sum((rm - grand_mean) ** 2 for rm in row_means)
    ss_cols = n * sum((cm - grand_mean) ** 2 for cm in col_means)
    ss_total = sum((matrix[i][j] - grand_mean) ** 2 for i in range(n) for j in range(k))
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))

    denom = ms_r + (ms_c - ms_e) / n
    if abs(denom) < 1e-12:
        return None
    return round((ms_r - ms_e) / denom, 4)


def compute_krippendorff_alpha_ordinal(units_ratings: list[list[float | None]]) -> float | None:
    """Ordinal Krippendorff's alpha supporting missing / cannot_judge entries."""
    cleaned = [[v for v in unit if v is not None] for unit in units_ratings]
    pairable = [u for u in cleaned if len(u) >= 2]
    if not pairable:
        return None

    # Gather global frequency distribution across all pairable values
    all_vals = [v for u in pairable for v in u]
    levels = sorted(set(all_vals))
    if len(levels) < 2:
        return None

    freq = Counter(all_vals)
    idx_map = {lv: i for i, lv in enumerate(levels)}

    # Ordinal metric delta^2(c, k) = (sum_{g=c..k} n_g - (n_c + n_k)/2)^2
    def delta_sq(a: float, b: float) -> float:
        if a == b:
            return 0.0
        ia, ib = idx_map[a], idx_map[b]
        lo, hi = (ia, ib) if ia < ib else (ib, ia)
        mid_sum = sum(freq[levels[g]] for g in range(lo, hi + 1)) - 0.5 * (freq[levels[lo]] + freq[levels[hi]])
        return mid_sum * mid_sum

    # Observed disagreement D_o
    d_o_num = 0.0
    n_total = 0.0
    for u in pairable:
        m_u = len(u)
        n_total += m_u
        pair_sum = 0.0
        for i in range(m_u):
            for j in range(m_u):
                if i != j:
                    pair_sum += delta_sq(u[i], u[j])
        d_o_num += pair_sum / (m_u - 1)
    d_o = d_o_num / n_total

    # Expected disagreement D_e
    d_e_num = 0.0
    for c in levels:
        for k in levels:
            if c != k:
                d_e_num += freq[c] * freq[k] * delta_sq(c, k)
    d_e = d_e_num / (n_total * (n_total - 1))
    if d_e <= 1e-12:
        return None
    return round(1.0 - d_o / d_e, 4)


def compute_fleiss_kappa(units_categories: list[list[str]]) -> dict[str, Any]:
    """Fleiss' kappa strictly for nominal/categorical single-choice items (preferred_method)."""
    n = len(units_categories)
    if n == 0:
        return {"fleiss_kappa": None, "pairwise_exact_agreement": None, "n_units": 0}
    k = len(units_categories[0])
    assert all(len(u) == k for u in units_categories), "All units must have equal rater count for Fleiss' kappa"
    cats = sorted({c for u in units_categories for c in u})

    p_i_list = []
    cat_totals = Counter()
    for u in units_categories:
        cnt = Counter(u)
        for c, v in cnt.items():
            cat_totals[c] += v
        p_i = (sum(v * v for v in cnt.values()) - k) / (k * (k - 1))
        p_i_list.append(p_i)

    p_bar = sum(p_i_list) / n
    p_e = sum((cat_totals[c] / (n * k)) ** 2 for c in cats)
    kappa = None if abs(1.0 - p_e) < 1e-12 else round((p_bar - p_e) / (1.0 - p_e), 4)
    return {
        "fleiss_kappa": kappa,
        "pairwise_exact_agreement": round(p_bar, 4),
        "n_units": n,
        "n_raters": k,
        "categories": cats,
    }


def holm_bonferroni(p_values: dict[str, float | None]) -> dict[str, float | None]:
    valid = [(k, p) for k, p in p_values.items() if p is not None]
    valid.sort(key=lambda x: x[1])
    m = len(valid)
    adjusted: dict[str, float | None] = {k: None for k in p_values}
    running_max = 0.0
    for idx, (k, p) in enumerate(valid):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 5)
    return adjusted


def summarize_paired_metric(
    scenario_method_means: list[dict[str, float | None]],
    metric_name: str,
) -> dict[str, Any]:
    desc = {}
    for m in METHODS:
        vals = [row[m] for row in scenario_method_means if row[m] is not None]
        if vals:
            if len(vals) >= 4:
                q1, _, q3 = statistics.quantiles(vals, n=4)
            else:
                q1, q3 = min(vals), max(vals)
            desc[m] = {
                "n_scenarios": len(vals),
                "mean": round(statistics.mean(vals), 3),
                "sd": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
                "median": round(statistics.median(vals), 3),
                "iqr": round(q3 - q1, 3),
            }
        else:
            desc[m] = {"n_scenarios": 0, "mean": None, "sd": None, "median": None, "iqr": None}

    # Complete-case Friedman + Kendall's W
    complete = [row for row in scenario_method_means if all(row[m] is not None for m in METHODS)]
    n_c = len(complete)
    friedman_res: dict[str, Any] = {"n_complete": n_c, "chi2": None, "p_value": None, "kendalls_W": None}
    if n_c >= 3:
        arr_o = [r["Ours"] for r in complete]
        arr_e = [r["EmotionOnly"] for r in complete]
        arr_d = [r["Direct_LLM"] for r in complete]
        if not (arr_o == arr_e == arr_d):
            stat, pval = stats.friedmanchisquare(arr_o, arr_e, arr_d)
            if not math.isnan(stat):
                friedman_res = {
                    "n_complete": n_c,
                    "chi2": round(float(stat), 4),
                    "p_value": round(float(pval), 5),
                    "kendalls_W": round(float(stat) / (n_c * (len(METHODS) - 1)), 4),
                }

    # Pairwise Wilcoxon + rank-biserial r_rb + Cohen's d_z + Win/Tie/Loss
    pairs = [("Ours", "EmotionOnly"), ("Ours", "Direct_LLM"), ("Direct_LLM", "EmotionOnly")]
    raw_p: dict[str, float | None] = {}
    pair_details: dict[str, dict[str, Any]] = {}
    for a, b in pairs:
        pname = f"{a}_vs_{b}"
        xs, ys = [], []
        for row in scenario_method_means:
            if row[a] is not None and row[b] is not None:
                xs.append(float(row[a]))
                ys.append(float(row[b]))
        diffs = [x - y for x, y in zip(xs, ys)]
        wins = sum(1 for d in diffs if d > 1e-9)
        losses = sum(1 for d in diffs if d < -1e-9)
        ties = len(diffs) - wins - losses
        nz = [d for d in diffs if abs(d) > 1e-9]

        mean_diff = round(statistics.mean(diffs), 3) if diffs else None
        sd_diff = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
        dz = round(statistics.mean(diffs) / sd_diff, 3) if (diffs and sd_diff > 1e-9) else None

        p_val: float | None = None
        w_stat: float | None = None
        r_rb: float | None = None
        if len(nz) >= 1:
            res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
            w_stat = round(float(res.statistic), 3)
            p_val = round(float(res.pvalue), 5)
            # Rank-biserial correlation: (W+ - W-) / (n_nz*(n_nz+1)/2)
            ranks = stats.rankdata([abs(d) for d in nz])
            w_plus = sum(rk for rk, d in zip(ranks, nz) if d > 0)
            w_minus = sum(rk for rk, d in zip(ranks, nz) if d < 0)
            total_rank = len(nz) * (len(nz) + 1) / 2.0
            r_rb = round((w_plus - w_minus) / total_rank, 4)

        raw_p[pname] = p_val
        pair_details[pname] = {
            "n_pairs": len(diffs),
            "win": wins,
            "tie": ties,
            "loss": losses,
            "mean_diff_a_minus_b": mean_diff,
            "cohens_dz": dz,
            "rank_biserial_r": r_rb,
            "wilcoxon_stat": w_stat,
            "p_raw": p_val,
        }

    adj_p = holm_bonferroni(raw_p)
    for pname, adj in adj_p.items():
        pair_details[pname]["p_holm"] = adj

    return {
        "metric": metric_name,
        "role": "PRIMARY" if metric_name == PRIMARY_METRIC else "SECONDARY",
        "descriptives": desc,
        "friedman": friedman_res,
        "pairwise_wilcoxon": pair_details,
    }


def analyze_study1_exports(
    export_json_paths: list[Path],
    key_path: Path = KEY_JSON,
    results_jsonl_path: Path = RESULTS_JSONL,
) -> dict[str, Any]:
    exports = [json.loads(p.read_text(encoding="utf-8")) for p in export_json_paths]
    reviewer_ids = [e["reviewer_id"] for e in exports]
    if sorted(reviewer_ids) != ["Reviewer 1", "Reviewer 2"]:
        raise ValueError("Study 1 requires Reviewer 1 and Reviewer 2 exactly once")
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    keys_by_bid = {k["blind_item_id"]: k for k in key_data["keys_30"]}
    res_rows = [json.loads(line) for line in results_jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    res_by_bid = {r["blind_item_id"]: r for r in res_rows}

    # Organize decoded ratings in the order of reviewer_ids.
    decoded_by_bid: dict[str, dict[str, Any]] = {}
    for bid, kmeta in keys_by_bid.items():
        src = res_by_bid[bid]
        decoded_by_bid[bid] = {
            "blind_item_id": bid,
            "study1_id": kmeta["study1_id"],
            "eval_block": kmeta["eval_block"],
            "group_code": kmeta["group_code"],
            "sensor_condition": kmeta["sensor_condition"],
            "ours_mode": src["conditions"]["Ours"]["decision"]["mode"],
            "preferred_by_reviewer": [],
            "ratings": {m: {met: [] for met in ALL_ORDINAL_METRICS} for m in METHODS},
        }

    missingness = {block: {} for block in ("main_28", "defer_2", "all_30")}
    for exp in exports:
        q_by_bid = {q["question_id"]: q for q in exp["questions_nested"]}
        if len(exp["questions_nested"]) != 30 or q_by_bid.keys() != keys_by_bid.keys():
            raise ValueError(f"Expected 30 distinct questions for {exp['reviewer_id']}")
        for block, reviewers in missingness.items():
            responses = [
                resp for bid, q in q_by_bid.items()
                if block == "all_30" or keys_by_bid[bid]["eval_block"] == block
                for resp in q["responses"]
            ]
            reviewers[exp["reviewer_id"]] = {
                met: audit_scores([r[met] for r in responses]) for met in ALL_ORDINAL_METRICS
            }
        for bid, kmeta in keys_by_bid.items():
            qn = q_by_bid[bid]
            mapping = {rk: rv["method"] for rk, rv in kmeta["mapping"].items()}
            if (sorted(r["anonymous_response_id"] for r in qn["responses"]) != sorted(mapping)
                    or sorted(mapping.values()) != sorted(METHODS)):
                raise ValueError(f"Expected one response per method for {bid}")
            pref_raw = qn["preferred_anonymous_response_id"]
            if pref_raw not in mapping and pref_raw not in {"none", "cannot_judge"}:
                raise ValueError(f"Unknown preference for {bid}")
            pref_method = mapping.get(pref_raw, pref_raw)
            decoded_by_bid[bid]["preferred_by_reviewer"].append(pref_method)

            for resp in qn["responses"]:
                method = mapping[resp["anonymous_response_id"]]
                for met in ALL_ORDINAL_METRICS:
                    decoded_by_bid[bid]["ratings"][method][met].append(to_float_or_none(resp.get(met)))

    main_items = [decoded_by_bid[bid] for bid in sorted(decoded_by_bid) if decoded_by_bid[bid]["eval_block"] == "main_28"]
    defer_items = [decoded_by_bid[bid] for bid in sorted(decoded_by_bid) if decoded_by_bid[bid]["eval_block"] == "defer_2"]
    assert len(main_items) == 28 and len(defer_items) == 2

    # 1. Inter-Rater Agreement on Main 28 (strictly separated by scale type!)
    iaa_ordinal: dict[str, Any] = {}
    diagnostics = {}
    for met in ALL_ORDINAL_METRICS:
        # Targets = 28 scenarios x 3 methods = 84 rated responses
        all_units = [it["ratings"][m][met] for it in main_items for m in METHODS]
        complete_units = [u for u in all_units if all(v is not None for v in u)]
        diagnostics[met] = rating_diagnostics(all_units, reviewer_ids)
        iaa_ordinal[met] = {
            "role": "PRIMARY" if met == PRIMARY_METRIC else "SECONDARY",
            "n_response_targets": len(all_units),
            "n_complete_targets_for_icc": len(complete_units),
            "icc_2k": compute_icc_2k(complete_units),
            "krippendorff_alpha_ordinal": compute_krippendorff_alpha_ordinal(all_units),
        }
    iaa_preferred_categorical = compute_fleiss_kappa([it["preferred_by_reviewer"] for it in main_items])

    # 2. Scenario-level paired aggregation (n = 28)
    def build_scenario_means(items: list[dict[str, Any]], met: str) -> list[dict[str, float | None]]:
        rows = []
        for it in items:
            row = {}
            for m in METHODS:
                vals = [v for v in it["ratings"][m][met] if v is not None]
                row[m] = statistics.mean(vals) if vals else None
            rows.append(row)
        return rows

    main_metrics_report = {
        met: summarize_paired_metric(build_scenario_means(main_items, met), met)
        for met in ALL_ORDINAL_METRICS
    }

    # Preferred votes across 28 x n_raters (and majority preference per scenario)
    all_pref_votes = Counter(v for it in main_items for v in it["preferred_by_reviewer"])
    total_pref_votes = sum(all_pref_votes.values())

    # 3. Stratified breakdowns within Main 28 (G1 / G2 / G3 / G4 and by Ours mode)
    def strata_summary(subset: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_scenarios": len(subset),
            "preferred_votes": dict(Counter(v for it in subset for v in it["preferred_by_reviewer"])),
            "metrics": {},
        }
        for met in ALL_ORDINAL_METRICS:
            smeans = build_scenario_means(subset, met)
            out["metrics"][met] = {
                m: round(statistics.mean([r[m] for r in smeans if r[m] is not None]), 3)
                if any(r[m] is not None for r in smeans)
                else None
                for m in METHODS
            }
        return out

    strata_defs = {
        "G1_normal_active": [it for it in main_items if it["group_code"] == "G1_normal_active"],
        "G2_degraded_all": [it for it in main_items if it["group_code"].startswith("G2_")],
        "G2a_E2V": [it for it in main_items if it["group_code"] == "G2_degraded_active_E2V"],
        "G2b_E3": [it for it in main_items if it["group_code"] == "G2_degraded_active_E3"],
        "G3_insufficient_E2AT": [it for it in main_items if it["group_code"] == "G3_insufficient_E2AT"],
        "G4_passive_all": [it for it in main_items if it["group_code"].startswith("G4_")],
    }
    by_group = {k: strata_summary(v) for k, v in strata_defs.items()}
    by_ours_mode = {
        mode: strata_summary([it for it in main_items if it["ours_mode"] == mode])
        for mode in sorted({it["ours_mode"] for it in main_items})
    }

    # 4. Separate G5 DEFER boundary report (STRICTLY ISOLATED from main_28!)
    g5_defer_separate = strata_summary(defer_items)

    return {
        "schema": "study1_formal_statistical_analysis_v1",
        "reviewers": reviewer_ids,
        "n_raters": len(reviewer_ids),
        "missingness_audit": missingness,
        "rating_diagnostics_main_28": diagnostics,
        "primary_scores_by_block": {
            block: {
                it["blind_item_id"]: {m: it["ratings"][m][PRIMARY_METRIC] for m in METHODS}
                for it in items
            } for block, items in (("main_28", main_items), ("defer_2", defer_items))
        },
        "unit_of_analysis": "single_independent_scenario (n=28 main; n=2 DEFER strictly separate)",
        "primary_metric": PRIMARY_METRIC,
        "secondary_metrics": SECONDARY_METRICS,
        "iaa_main_28": {
            "ordinal_1_to_5_icc2k_and_krippendorff_alpha": iaa_ordinal,
            "categorical_preferred_fleiss_kappa": iaa_preferred_categorical,
        },
        "main_28_primary_and_secondary": main_metrics_report,
        "main_28_preferred_votes": {
            "counts": dict(all_pref_votes),
            "total_votes": total_pref_votes,
            "percentages": {k: round(v / total_pref_votes * 100.0, 2) for k, v in all_pref_votes.items()},
        },
        "main_28_by_experimental_group": by_group,
        "main_28_by_ours_mode": by_ours_mode,
        "g5_defer_2_strictly_separate": g5_defer_separate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the two locked Study 1 reviewer exports.")
    parser.add_argument("exports", nargs=2, type=Path, help="Reviewer 1 and Reviewer 2 JSON files.")
    parser.add_argument("--out", type=Path, default=STUDY1_DIR / "study1_statistical_analysis.json")
    args = parser.parse_args()

    report = analyze_study1_exports(args.exports)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote Study 1 statistical analysis -> {args.out}")
    print("Primary Metric (Appr) Friedman:", report["main_28_primary_and_secondary"][PRIMARY_METRIC]["friedman"])
    print("Primary Metric (Appr) Pairwise:", report["main_28_primary_and_secondary"][PRIMARY_METRIC]["pairwise_wilcoxon"])
    print("IAA Primary (ICC2k / Alpha):", report["iaa_main_28"]["ordinal_1_to_5_icc2k_and_krippendorff_alpha"][PRIMARY_METRIC])
    print("IAA Preferred (Fleiss k):", report["iaa_main_28"]["categorical_preferred_fleiss_kappa"])


if __name__ == "__main__":
    main()
