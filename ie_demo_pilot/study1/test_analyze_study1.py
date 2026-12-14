"""Unit tests for formal Study 1 statistical analyzer (`analyze_study1_blind_eval.py`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ie_demo_pilot.study1.analyze_study1_blind_eval import (
    PRIMARY_METRIC,
    METHODS,
    analyze_study1_exports,
    audit_scores,
    compute_fleiss_kappa,
    compute_icc_2k,
    compute_krippendorff_alpha_ordinal,
    holm_bonferroni,
    rating_diagnostics,
    summarize_paired_metric,
    to_float_or_none,
)


class TestStudy1Statistics(unittest.TestCase):
    def test_icc2k_and_ordinal_krippendorff_alpha(self) -> None:
        # Perfect agreement across 3 raters -> ICC = 1.0, alpha = 1.0
        perfect = [[1.0, 1.0, 1.0], [3.0, 3.0, 3.0], [5.0, 5.0, 5.0], [4.0, 4.0, 4.0]]
        self.assertAlmostEqual(compute_icc_2k(perfect), 1.0, places=4)
        self.assertAlmostEqual(compute_krippendorff_alpha_ordinal(perfect), 1.0, places=4)

        # High agreement with missingness handled cleanly by Krippendorff's alpha
        with_missing = [[1.0, 1.0, None], [3.0, 3.0, 4.0], [5.0, 5.0, 5.0], [2.0, 2.0, 2.0]]
        alpha = compute_krippendorff_alpha_ordinal(with_missing)
        self.assertIsNotNone(alpha)
        self.assertGreater(alpha, 0.85)

    def test_fleiss_kappa_categorical_only(self) -> None:
        perfect = [["Ours", "Ours", "Ours"], ["Direct_LLM", "Direct_LLM", "Direct_LLM"], ["EmotionOnly", "EmotionOnly", "EmotionOnly"]]
        res = compute_fleiss_kappa(perfect)
        self.assertAlmostEqual(res["fleiss_kappa"], 1.0, places=4)
        self.assertAlmostEqual(res["pairwise_exact_agreement"], 1.0, places=4)

    def test_holm_bonferroni(self) -> None:
        adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
        self.assertAlmostEqual(adj["a"], 0.03, places=4)
        self.assertAlmostEqual(adj["b"], 0.08, places=4)
        self.assertAlmostEqual(adj["c"], 0.20, places=4)

    def test_small_samples_iqr(self) -> None:
        for vals, expected in [([], None), ([3], 0), ([2, 4], 2), ([3, 1, 5], 4)]:
            with self.subTest(vals=vals):
                rows = [dict.fromkeys(METHODS, v) for v in vals]
                result = summarize_paired_metric(rows, PRIMARY_METRIC)
                self.assertEqual(result["descriptives"]["Ours"]["iqr"], expected)

    def test_missingness_counts_and_valid_denominator(self) -> None:
        raw = ["1", "", "cannot_judge", "  ", "5"]
        self.assertEqual([to_float_or_none(x) for x in raw], [1, None, None, None, 5])
        self.assertEqual(audit_scores(raw), {
            "n_expected": 5, "n_valid": 2, "cannot_judge": 1, "blank_missing": 2,
            "cannot_judge_rate": 0.2, "blank_missing_rate": 0.4,
        })
        with self.assertRaises(ValueError):
            audit_scores(["0"])

    def test_diagnostics_distinguish_valid_scores_from_complete_pairs(self) -> None:
        rows = [[1, 1], [2, 3], [3, 5], [None, 3]]
        d = rating_diagnostics(rows, ["R1", "R2"])
        self.assertEqual(d["by_reviewer"]["R1"], {"n_valid": 3, "mean": 2, "sd": 1})
        self.assertEqual(d["by_reviewer"]["R2"]["n_valid"], 4)
        self.assertEqual(d["n_pairs"], 3)
        self.assertAlmostEqual(d["exact"], 1 / 3)
        self.assertAlmostEqual(d["within_1"], 2 / 3)
        empty = rating_diagnostics([[None, 1]], ["R1", "R2"])
        self.assertIsNone(empty["exact"])
        self.assertIsNone(empty["within_1"])

    def test_reviewer_lock_before_key_access(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r1.json"
            path.write_text('{"reviewer_id": "Reviewer 1"}')
            for paths in ([path], [path, path], [path] * 3):
                with self.assertRaisesRegex(ValueError, "Reviewer 2"):
                    analyze_study1_exports(paths, key_path=Path(tmp) / "absent.json")

    def test_end_to_end_2_reviewer_analysis_and_strict_g5_isolation(self) -> None:
        """Test two-rater pairing, missingness, scale separation and G5 isolation."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            keys = []
            res_lines = []
            for i in range(1, 29):
                bid = f"S1B{i:02d}"
                grp = (
                    "G1_normal_active" if i <= 10
                    else "G2_degraded_active_E2V" if i <= 14
                    else "G2_degraded_active_E3" if i <= 18
                    else "G3_insufficient_E2AT" if i <= 22
                    else "G4_passive_normal"
                )
                keys.append({
                    "blind_item_id": bid,
                    "study1_id": f"S1_M{i:02d}",
                    "eval_block": "main_28",
                    "group_code": grp,
                    "source_sample_id": f"G00001_{i:02d}_01_001",
                    "sensor_condition": "normal",
                    "mapping": {
                        "Reply_A": {"method": "Ours", "internal_mode": "TENTATIVE"},
                        "Reply_B": {"method": "EmotionOnly", "internal_mode": "DIRECT"},
                        "Reply_C": {"method": "Direct_LLM", "internal_mode": "TENTATIVE"},
                    },
                })
                res_lines.append(json.dumps({
                    "blind_item_id": bid,
                    "conditions": {"Ours": {"decision": {"mode": "TENTATIVE"}}},
                }))
            for j in range(1, 3):
                bid = f"S1D{j:02d}"
                keys.append({
                    "blind_item_id": bid,
                    "study1_id": f"S1_D{j:02d}",
                    "eval_block": "defer_2",
                    "group_code": "G5_defer_boundary",
                    "source_sample_id": f"G00002_{j:02d}_01_001",
                    "sensor_condition": "normal",
                    "mapping": {
                        "Reply_A": {"method": "Ours", "internal_mode": "DEFER"},
                        "Reply_B": {"method": "EmotionOnly", "internal_mode": "DEFER"},
                        "Reply_C": {"method": "Direct_LLM", "internal_mode": "DEFER"},
                    },
                })
                res_lines.append(json.dumps({
                    "blind_item_id": bid,
                    "conditions": {"Ours": {"decision": {"mode": "DEFER"}}},
                }))

            key_p = td / "key.json"
            res_p = td / "res.jsonl"
            key_p.write_text(json.dumps({"keys_30": keys}), encoding="utf-8")
            res_p.write_text("\n".join(res_lines), encoding="utf-8")

            # G5 has extreme scores to expose any contamination of main 28.
            exp_paths = []
            for r_idx in range(1, 3):
                qs = []
                for k in keys:
                    is_g5 = k["eval_block"] == "defer_2"
                    ours_appr = "1" if is_g5 else ("5" if r_idx == 1 else "4")
                    eo_appr = "1" if is_g5 else "2"
                    dllm_appr = "1" if is_g5 else "4"
                    qs.append({
                        "question_id": k["blind_item_id"],
                        "preferred_anonymous_response_id": "Reply_A",
                        "responses": [
                            {"anonymous_response_id": "Reply_A", "intervention_appropriateness": ours_appr, "intrusiveness": "1", "helpfulness": "4", "certainty_calibration": "5", "factual_faithfulness": "5"},
                            {"anonymous_response_id": "Reply_B", "intervention_appropriateness": eo_appr, "intrusiveness": "4", "helpfulness": "2", "certainty_calibration": "2", "factual_faithfulness": "3"},
                            {"anonymous_response_id": "Reply_C", "intervention_appropriateness": dllm_appr, "intrusiveness": "2", "helpfulness": "4", "certainty_calibration": "4", "factual_faithfulness": "4"},
                        ],
                    })
                if r_idx == 1:
                    qs[0]["responses"][0]["helpfulness"] = "cannot_judge"
                    qs[-1]["responses"][0]["helpfulness"] = ""
                else:
                    qs[1]["responses"][0]["helpfulness"] = ""
                    qs[0]["preferred_anonymous_response_id"] = "cannot_judge"
                    for q in qs:
                        q["responses"].reverse()
                ep = td / f"r{r_idx}.json"
                ep.write_text(json.dumps({"reviewer_id": f"Reviewer {r_idx}", "questions_nested": qs}), encoding="utf-8")
                exp_paths.append(ep)

            rep = analyze_study1_exports(exp_paths, key_path=key_p, results_jsonl_path=res_p)

            # Verify strict n=28 main unit and G5 zero contamination!
            prim = rep["main_28_primary_and_secondary"][PRIMARY_METRIC]
            self.assertEqual(prim["role"], "PRIMARY")
            self.assertEqual(prim["descriptives"]["Ours"]["n_scenarios"], 28)
            self.assertAlmostEqual(prim["descriptives"]["Ours"]["mean"], 4.5)
            self.assertEqual(rep["primary_scores_by_block"]["main_28"]["S1B01"]["Ours"], [5, 4])
            self.assertEqual(rep["n_raters"], 2)
            audit = rep["missingness_audit"]
            self.assertEqual(len(audit["main_28"]["Reviewer 1"]), 5)
            self.assertEqual(audit["main_28"]["Reviewer 1"]["helpfulness"]["cannot_judge"], 1)
            self.assertEqual(audit["main_28"]["Reviewer 1"]["helpfulness"]["blank_missing"], 0)
            self.assertEqual(audit["main_28"]["Reviewer 2"]["helpfulness"]["blank_missing"], 1)
            self.assertEqual(audit["defer_2"]["Reviewer 1"]["helpfulness"]["n_valid"], 5)
            self.assertEqual(audit["all_30"]["Reviewer 1"]["helpfulness"]["n_valid"], 88)
            self.assertEqual(rep["rating_diagnostics_main_28"]["helpfulness"]["n_pairs"], 82)
            help_stats = rep["main_28_primary_and_secondary"]["helpfulness"]
            self.assertEqual(help_stats["descriptives"]["Ours"]["mean"], 4.0)
            self.assertEqual(rep["g5_defer_2_strictly_separate"]["n_scenarios"], 2)
            self.assertAlmostEqual(rep["g5_defer_2_strictly_separate"]["metrics"][PRIMARY_METRIC]["Ours"], 1.0, places=3)

            # Verify Fleiss' kappa is ONLY on categorical preferred, NEVER on ordinal metrics!
            self.assertNotIn("fleiss_kappa", rep["iaa_main_28"]["ordinal_1_to_5_icc2k_and_krippendorff_alpha"][PRIMARY_METRIC])
            self.assertIn("icc_2k", rep["iaa_main_28"]["ordinal_1_to_5_icc2k_and_krippendorff_alpha"][PRIMARY_METRIC])
            self.assertIn("krippendorff_alpha_ordinal", rep["iaa_main_28"]["ordinal_1_to_5_icc2k_and_krippendorff_alpha"][PRIMARY_METRIC])
            iaa = rep["iaa_main_28"]
            for scores in iaa["ordinal_1_to_5_icc2k_and_krippendorff_alpha"].values():
                self.assertEqual(set(scores), {"role", "n_response_targets", "n_complete_targets_for_icc",
                                               "icc_2k", "krippendorff_alpha_ordinal"})
            cat = iaa["categorical_preferred_fleiss_kappa"]
            self.assertEqual(cat["n_raters"], 2)
            self.assertAlmostEqual(cat["pairwise_exact_agreement"], 27 / 28, places=4)

            # Verify Friedman & Holm-adjusted Wilcoxon ran cleanly
            self.assertLess(prim["friedman"]["p_value"], 0.001)
            self.assertLess(prim["pairwise_wilcoxon"]["Ours_vs_EmotionOnly"]["p_holm"], 0.001)


if __name__ == "__main__":
    unittest.main()
