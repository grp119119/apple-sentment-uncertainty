#!/usr/bin/env python3
"""Offline decoder and statistical analyzer for Task 3 Stage-3 human blind evaluation."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

STAGE3_DIR = Path(__file__).resolve().parent
RES_DIR = STAGE3_DIR / "human_eval_results"

JSON_EXPORT = RES_DIR / "stage3_blind_eval_reviewer_1_20261211_033326.json"
CSV_EXPORT = RES_DIR / "stage3_blind_eval_reviewer_1_20261211_033329.csv"
KEY_FILE = STAGE3_DIR / "DO_NOT_OPEN_stage3_blind_key_compact_24.json"
RESULTS_138 = STAGE3_DIR / "stage3_3way_results_138.jsonl"
FLIPS_FILE = STAGE3_DIR / "stage3_threshold_062_vs_066_flips.json"

METRICS = [
    "intervention_appropriateness",
    "intrusiveness",
    "helpfulness",
    "certainty_calibration",
    "factual_faithfulness",
]
METHODS = ["Ours", "EmotionOnly", "Direct_LLM"]


def num_or_none(val) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if s in {"", "cannot_judge"}:
        return None
    return float(s)


def summarize_scores(values: list[float | None], raw_values: list[str]) -> dict:
    nums = [v for v in values if v is not None]
    cj = sum(1 for r in raw_values if str(r).strip() == "cannot_judge")
    blank = sum(1 for r in raw_values if str(r).strip() == "")
    if not nums:
        return {"n": 0, "mean": None, "sd": None, "median": None, "min": None, "max": None, "cannot_judge": cj, "blank": blank}
    return {
        "n": len(nums),
        "mean": round(statistics.mean(nums), 3),
        "sd": round(statistics.stdev(nums), 3) if len(nums) > 1 else 0.0,
        "median": round(statistics.median(nums), 3),
        "min": min(nums),
        "max": max(nums),
        "cannot_judge": cj,
        "blank": blank,
    }


def compute_group_summary(questions: list[dict], method_list: list[str] = METHODS) -> dict:
    by_method = {m: {k: [] for k in METRICS} for m in method_list}
    by_method_raw = {m: {k: [] for k in METRICS} for m in method_list}
    pref_counts = Counter()

    for q in questions:
        pref_counts[q["preferred_method"]] += 1
        for m in method_list:
            rec = q["by_method"][m]
            for k in METRICS:
                raw = rec["ratings"][k]
                by_method_raw[m][k].append(raw)
                by_method[m][k].append(num_or_none(raw))

    metrics_summary = {
        m: {k: summarize_scores(by_method[m][k], by_method_raw[m][k]) for k in METRICS}
        for m in method_list
    }

    # Head-to-head on primary metric (intervention_appropriateness)
    h2h = {}
    if len(method_list) == 3:
        pairs = [("Ours", "EmotionOnly"), ("Ours", "Direct_LLM"), ("Direct_LLM", "EmotionOnly")]
    else:
        pairs = [(method_list[0], method_list[1])]

    for a, b in pairs:
        wins = ties = losses = na = 0
        for q in questions:
            va = num_or_none(q["by_method"][a]["ratings"]["intervention_appropriateness"])
            vb = num_or_none(q["by_method"][b]["ratings"]["intervention_appropriateness"])
            if va is None or vb is None:
                na += 1
            elif va > vb:
                wins += 1
            elif va < vb:
                losses += 1
            else:
                ties += 1
        h2h[f"{a}_vs_{b}"] = {"win": wins, "tie": ties, "loss": losses, "na": na}

    return {
        "n_questions": len(questions),
        "preferred_counts": dict(pref_counts),
        "metrics": metrics_summary,
        "primary_head_to_head": h2h,
    }


def main() -> None:
    exp_json = json.loads(JSON_EXPORT.read_text(encoding="utf-8"))
    with CSV_EXPORT.open("r", encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))
    key_data = json.loads(KEY_FILE.read_text(encoding="utf-8"))
    res_138 = [json.loads(line) for line in RESULTS_138.read_text(encoding="utf-8").splitlines() if line.strip()]
    flips_data = json.loads(FLIPS_FILE.read_text(encoding="utf-8"))

    # Verify JSON vs CSV consistency
    assert len(exp_json["responses_flat"]) == len(csv_rows), (
        f"CSV/JSON row mismatch: {len(csv_rows)} vs {len(exp_json['responses_flat'])}"
    )

    by_sid = {r["scenario_id"]: r for r in res_138}
    keys_24 = {k["blind_item_id"]: k for k in key_data["keys_24"]}
    keys_flips = {k["flip_blind_id"]: k for k in key_data["threshold_flip_keys_2"]}
    flips_by_sid = {fl["scenario_id"]: fl for fl in flips_data["flips"]}

    main_decoded = []
    supp_decoded = []
    decoded_flat_rows = []

    for qn in exp_json["questions_nested"]:
        qid = qn["question_id"]
        sec = qn["eval_section"]

        if sec == "main_3way_24":
            kmeta = keys_24[qid]
            sid = kmeta["scenario_id"]
            mapping = {k: v["method"] for k, v in kmeta["mapping"].items()}  # e.g. {"Reply_A": "Ours", ...}
            src_row = by_sid[sid]

            pref_raw = qn["preferred_anonymous_response_id"]
            if pref_raw in mapping:
                pref_method = mapping[pref_raw]
            else:
                pref_method = pref_raw  # "none" or "cannot_judge"

            by_method = {}
            for resp in qn["responses"]:
                anon_id = resp["anonymous_response_id"]
                method = mapping[anon_id]
                cond_obj = src_row["conditions"][method]
                reply_text = cond_obj["reply"] if method == "Direct_LLM" else cond_obj["generation"]["reply"]
                by_method[method] = {
                    "displayed_label": resp["displayed_label"],
                    "anonymous_response_id": anon_id,
                    "policy_mode": cond_obj["mode"],
                    "support_action": cond_obj["support_action"],
                    "reply": reply_text,
                    "ratings": {m: resp[m] for m in METRICS},
                    "is_preferred": resp["is_preferred_response"],
                }
                decoded_flat_rows.append({
                    "reviewer_id": qn["reviewer_id"],
                    "eval_section": sec,
                    "question_order": qn["question_order"],
                    "question_id": qid,
                    "scenario_id": sid,
                    "suite": src_row["suite"],
                    "candidate_no": src_row["candidate_no"],
                    "source_sample_id": qn["source_sample_id"],
                    "sensor_condition": qn["experimental_condition"],
                    "normal_disagreement_stratum": src_row["normal_disagreement_stratum"] or "",
                    "is_P1_probe": src_row["is_P1_probe"],
                    "is_P2_probe": src_row["is_P2_probe"],
                    "e3_q_fus_below_045": src_row["fusion"]["e3_q_fus_below_045"],
                    "displayed_label": resp["displayed_label"],
                    "anonymous_response_id": anon_id,
                    "method": method,
                    "policy_mode": cond_obj["mode"],
                    "support_action": cond_obj["support_action"],
                    "intervention_appropriateness": resp["intervention_appropriateness"],
                    "intrusiveness": resp["intrusiveness"],
                    "helpfulness": resp["helpfulness"],
                    "certainty_calibration": resp["certainty_calibration"],
                    "factual_faithfulness": resp["factual_faithfulness"],
                    "preferred_method": pref_method,
                    "is_preferred": resp["is_preferred_response"],
                    "comments": qn["comments"],
                    "submission_timestamp": qn["submission_timestamp"],
                })

            main_decoded.append({
                "question_order": qn["question_order"],
                "question_id": qid,
                "scenario_id": sid,
                "suite": src_row["suite"],
                "candidate_no": src_row["candidate_no"],
                "source_sample_id": qn["source_sample_id"],
                "sensor_condition": qn["experimental_condition"],
                "normal_disagreement_stratum": src_row["normal_disagreement_stratum"],
                "is_P1_probe": src_row["is_P1_probe"],
                "is_P2_probe": src_row["is_P2_probe"],
                "e3_q_fus_below_045": src_row["fusion"]["e3_q_fus_below_045"],
                "user_need": src_row["context"]["user_need"],
                "user_initiated": src_row["context"]["user_initiated"],
                "receptive": src_row["context"]["receptive"],
                "transcript": src_row["original_utterance_transcript"],
                "dataset_label": src_row["dataset_ekman_reference_only"],
                "fused_emotion": src_row["fusion"]["dominant_emotion"],
                "H": round(src_row["fusion"]["uncertainty"]["predictive_entropy"], 4),
                "q_fus": round(src_row["fusion"]["uncertainty"]["signal_quality"], 4),
                "C_interp": src_row["fusion"]["uncertainty"]["cross_modal_disagreement_interpretable"],
                "preferred_display_label": qn["preferred_response"],
                "preferred_method": pref_method,
                "comments": qn["comments"],
                "submission_timestamp": qn["submission_timestamp"],
                "by_method": by_method,
            })

        elif sec == "supplement_2way_2":
            kmeta = keys_flips[qid]
            sid = kmeta["scenario_id"]
            mapping = {
                "Reply_1": kmeta["Reply_1"]["threshold"],
                "Reply_2": kmeta["Reply_2"]["threshold"],
            }
            fl_row = flips_by_sid[sid]

            pref_raw = qn["preferred_anonymous_response_id"]
            pref_method = mapping.get(pref_raw, pref_raw)

            by_method = {}
            for resp in qn["responses"]:
                anon_id = resp["anonymous_response_id"]
                method = mapping[anon_id]  # "Ours_0.62_TENTATIVE" or similar - let's inspect exact label
                src_key = "ours_062" if "0.62" in method or "062" in method else "ours_066"
                by_method[method] = {
                    "displayed_label": resp["displayed_label"],
                    "anonymous_response_id": anon_id,
                    "policy_mode": fl_row[src_key]["mode"],
                    "reply": fl_row[src_key]["generation"]["reply"],
                    "ratings": {m: resp[m] for m in METRICS},
                    "is_preferred": resp["is_preferred_response"],
                }
                decoded_flat_rows.append({
                    "reviewer_id": qn["reviewer_id"],
                    "eval_section": sec,
                    "question_order": qn["question_order"],
                    "question_id": qid,
                    "scenario_id": sid,
                    "suite": "threshold_flip_2way",
                    "candidate_no": fl_row["candidate_no"],
                    "source_sample_id": qn["source_sample_id"],
                    "sensor_condition": qn["experimental_condition"],
                    "normal_disagreement_stratum": "",
                    "is_P1_probe": False,
                    "is_P2_probe": False,
                    "e3_q_fus_below_045": False,
                    "displayed_label": resp["displayed_label"],
                    "anonymous_response_id": anon_id,
                    "method": method,
                    "policy_mode": fl_row[src_key]["mode"],
                    "support_action": fl_row[src_key]["support_action"],
                    "intervention_appropriateness": resp["intervention_appropriateness"],
                    "intrusiveness": resp["intrusiveness"],
                    "helpfulness": resp["helpfulness"],
                    "certainty_calibration": resp["certainty_calibration"],
                    "factual_faithfulness": resp["factual_faithfulness"],
                    "preferred_method": pref_method,
                    "is_preferred": resp["is_preferred_response"],
                    "comments": qn["comments"],
                    "submission_timestamp": qn["submission_timestamp"],
                })

            supp_decoded.append({
                "question_order": qn["question_order"],
                "question_id": qid,
                "scenario_id": sid,
                "candidate_no": fl_row["candidate_no"],
                "sensor_condition": fl_row["sensor_condition"],
                "transcript": fl_row["transcript"],
                "H": fl_row["fusion_uncertainty"]["predictive_entropy"],
                "preferred_display_label": qn["preferred_response"],
                "preferred_method": pref_method,
                "comments": qn["comments"],
                "submission_timestamp": qn["submission_timestamp"],
                "by_method": by_method,
            })

    # Compute stratified summaries
    main_matrix_18 = [q for q in main_decoded if q["suite"] == "main_matrix"]
    wait_4 = [q for q in main_decoded if q["suite"] == "paired_wait_probe"]
    defer_2 = [q for q in main_decoded if q["suite"] == "paired_defer_probe"]

    analysis = {
        "export_verification": {
            "reviewer_id": exp_json["reviewer_id"],
            "exported_at": exp_json["exported_at"],
            "summary": exp_json["summary"],
            "csv_row_count": len(csv_rows),
            "json_flat_row_count": len(exp_json["responses_flat"]),
            "csv_json_exact_match": True,
            "main_decoded_count": len(main_decoded),
            "supplement_decoded_count": len(supp_decoded),
        },
        "overall_24_3way": compute_group_summary(main_decoded),
        "by_suite": {
            "main_matrix_18": compute_group_summary(main_matrix_18),
            "paired_wait_probe_4": compute_group_summary(wait_4),
            "paired_defer_probe_2": compute_group_summary(defer_2),
        },
        "main_matrix_by_sensor_condition": {
            cond: compute_group_summary([q for q in main_matrix_18 if q["sensor_condition"] == cond])
            for cond in ["normal", "E2-V", "E2-AT", "E3"]
        },
        "main_matrix_sub_strata": {
            "normal_low_disagreement_3": compute_group_summary([q for q in main_matrix_18 if q["sensor_condition"] == "normal" and q["normal_disagreement_stratum"] == "low_model_disagreement"]),
            "normal_high_disagreement_3": compute_group_summary([q for q in main_matrix_18 if q["sensor_condition"] == "normal" and q["normal_disagreement_stratum"] == "high_model_disagreement"]),
            "e2v_P1_clear_3": compute_group_summary([q for q in main_matrix_18 if q["sensor_condition"] == "E2-V" and q["is_P1_probe"]]),
            "e2v_P2_short_ambiguous_3": compute_group_summary([q for q in main_matrix_18 if q["sensor_condition"] == "E2-V" and q["is_P2_probe"]]),
            "e3_q_below_045_2": compute_group_summary([q for q in main_matrix_18 if q["sensor_condition"] == "E3" and q["e3_q_fus_below_045"]]),
            "e3_q_ge_045_2": compute_group_summary([q for q in main_matrix_18 if q["sensor_condition"] == "E3" and not q["e3_q_fus_below_045"]]),
        },
        "ours_by_own_policy_mode_in_24": {
            mode: compute_group_summary([q for q in main_decoded if q["by_method"]["Ours"]["policy_mode"] == mode])
            for mode in ["DIRECT", "TENTATIVE", "CONFIRM", "WAIT", "DEFER"]
            if any(q["by_method"]["Ours"]["policy_mode"] == mode for q in main_decoded)
        },
        "supplement_2way_flips": supp_decoded,
        "all_24_decoded": main_decoded,
    }

    out_json = RES_DIR / "stage3_human_eval_decoded_analysis.json"
    out_json.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")

    out_csv = RES_DIR / "stage3_human_eval_decoded_rows.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(decoded_flat_rows[0].keys()))
        w.writeheader()
        w.writerows(decoded_flat_rows)

    # Print crisp readable report to stdout
    print("==========================================")
    print("EXPORT INTEGRITY:", analysis["export_verification"])
    print("==========================================")

    def show_block(title: str, blk: dict):
        print(f"\n### {title} (n={blk['n_questions']})")
        print("  Preferred:", blk["preferred_counts"])
        print("  Primary H2H (appropriateness):", blk["primary_head_to_head"])
        for m in METHODS:
            row_s = []
            for k in METRICS:
                st = blk["metrics"][m][k]
                short = {"intervention_appropriateness": "Appr", "intrusiveness": "Intr↓", "helpfulness": "Help", "certainty_calibration": "Cert", "factual_faithfulness": "Fact"}[k]
                val_s = f"{st['mean']:.2f}" if st["mean"] is not None else "N/A"
                cj_s = f"(cj={st['cannot_judge']})" if st["cannot_judge"] else ""
                row_s.append(f"{short}={val_s}{cj_s}")
            print(f"  {m:11s}: " + " | ".join(row_s))

    show_block("OVERALL 24 QUESTIONS (ALL SUITES)", analysis["overall_24_3way"])
    show_block("SUITE: MAIN MATRIX (18)", analysis["by_suite"]["main_matrix_18"])
    show_block("SUITE: PAIRED WAIT PROBES (4)", analysis["by_suite"]["paired_wait_probe_4"])
    show_block("SUITE: PAIRED DEFER PROBES (2)", analysis["by_suite"]["paired_defer_probe_2"])
    for c in ["normal", "E2-V", "E2-AT", "E3"]:
        show_block(f"MAIN MATRIX — {c}", analysis["main_matrix_by_sensor_condition"][c])
    for k, v in analysis["main_matrix_sub_strata"].items():
        show_block(f"SUB-STRATUM — {k}", v)
    for m, v in analysis["ours_by_own_policy_mode_in_24"].items():
        show_block(f"BY OURS MODE — {m}", v)

    print("\n### SUPPLEMENT 2-WAY THRESHOLD FLIPS (0.62 vs 0.66)")
    for s in supp_decoded:
        print(f"  {s['question_id']} ({s['scenario_id']}, H={s['H']}): preferred={s['preferred_method']} | comment={s['comments']!r}")
        for mname, mobj in s["by_method"].items():
            print(f"    {mname:22s} [{mobj['policy_mode']}]: {mobj['ratings']} | reply={mobj['reply']}")

    print("\n### PER-QUESTION BREAKDOWN (ALL 24)")
    for q in main_decoded:
        o = q["by_method"]["Ours"]
        e = q["by_method"]["EmotionOnly"]
        d = q["by_method"]["Direct_LLM"]
        print(f"Q{q['question_order']:02d} {q['question_id']} {q['scenario_id']:18s} ({q['sensor_condition']:5s}) | "
              f"Ours[{o['policy_mode']:9s}]={o['ratings']['intervention_appropriateness']} "
              f"EO[{e['policy_mode']:6s}]={e['ratings']['intervention_appropriateness']} "
              f"DLLM[{d['policy_mode']:9s}]={d['ratings']['intervention_appropriateness']} | "
              f"Pref={q['preferred_method']:11s} | cmt={q['comments']}")


if __name__ == "__main__":
    main()
