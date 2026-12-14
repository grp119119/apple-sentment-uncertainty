"""Tests for IE 2027 V&D Round-1 Paired Policy Pilot Runner."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from affective.perception.adapter import safe_fuse_records as real_safe_fuse_records
from ie_demo_pilot.run_round1_pilot import DEFAULT_SCENARIOS_PATH, run_round1_pilot


class TestIEDemoRound1Pilot(unittest.TestCase):
    def test_single_fusion_identical_hashes_and_deterministic_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            with patch(
                "ie_demo_pilot.run_round1_pilot.safe_fuse_records",
                wraps=real_safe_fuse_records,
            ) as spy_fuse:
                summary = run_round1_pilot(
                    scenarios_path=DEFAULT_SCENARIOS_PATH,
                    output_dir=out_dir,
                )
                # 3 rounds total (Case 1 R1, Case 2 R1, Case 2 Controlled Feedback) -> exactly 3 fusions
                self.assertEqual(spy_fuse.call_count, 3)

            self.assertFalse(summary["llm_called"])
            rows = summary["comparison_rows"]
            self.assertEqual(len(rows), 3)

            # Verify snapshots & JSONL logs exist and enforce identical A/B hashes
            snapshots = json.loads((out_dir / "input_snapshots.json").read_text(encoding="utf-8"))
            logs = [
                json.loads(line)
                for line in (out_dir / "round1_logs.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(snapshots), 3)
            self.assertEqual(len(logs), 6)

            for snap in snapshots:
                self.assertEqual(snap["fusion_call_count"], 1)
                self.assertTrue(snap["ab_input_identical"])
                self.assertEqual(snap["condition_a_input_hash"], snap["condition_b_input_hash"])
                self.assertGreater(snap["state_snapshot"]["uncertainty"]["predictive_entropy"], 0.0)

            for entry in logs:
                self.assertFalse(entry["input_mutated"])
                self.assertFalse(entry["llm_called"])
                # Condition B must receive the exact non-zero uncertainty profile
                self.assertGreater(entry["uncertainty"]["predictive_entropy"], 0.0)

            # Case 1 (congruent): A and B both DIRECT -> Providing Suggestions
            c1 = rows[0]
            self.assertEqual(c1["condition_a"]["mode"], "DIRECT")
            self.assertEqual(c1["condition_b"]["mode"], "DIRECT")
            self.assertFalse(c1["differences"]["decision_changed"])

            # Case 2 R1 (audio-visual conflict): A shifts to CONFIRM/Question, B stays DIRECT/Suggestions
            c2_r1 = rows[1]
            self.assertEqual(c2_r1["condition_a"]["mode"], "CONFIRM")
            self.assertEqual(c2_r1["condition_a"]["support_action"], "Question")
            self.assertEqual(c2_r1["condition_b"]["mode"], "DIRECT")
            self.assertEqual(c2_r1["condition_b"]["support_action"], "Providing Suggestions")
            self.assertTrue(c2_r1["differences"]["decision_changed"])

            # Case 2 R2 (controlled feedback): both switch action to Reflection, A uses TENTATIVE, B uses DIRECT
            c2_r2 = rows[2]
            self.assertEqual(c2_r2["condition_a"]["mode"], "TENTATIVE")
            self.assertEqual(c2_r2["condition_a"]["support_action"], "Reflection of Feelings")
            self.assertEqual(c2_r2["condition_b"]["mode"], "DIRECT")
            self.assertEqual(c2_r2["condition_b"]["support_action"], "Reflection of Feelings")
            self.assertTrue(c2_r2["differences"]["mode_diff"])
            self.assertFalse(c2_r2["differences"]["support_action_diff"])

    def test_real_sample_paired_ab_no_reinference_and_exact_hash(self) -> None:
        from ie_demo_pilot.run_real_sample_ab import DEFAULT_LOG_PATH, run_real_sample_ab

        if not DEFAULT_LOG_PATH.exists():
            self.skipTest("Frozen EmotionTalk single-sample log not present")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "real_ab.json"
            res = run_real_sample_ab(log_path=DEFAULT_LOG_PATH, output_path=out_path)
            self.assertTrue(out_path.exists())
            self.assertFalse(res["re_inferred"])
            self.assertFalse(res["llm_called"])
            self.assertTrue(res["input_integrity"]["ab_input_identical"])
            self.assertEqual(
                res["condition_a"]["input_sha256_pre"],
                res["condition_b"]["input_sha256_pre"],
            )
            self.assertFalse(res["condition_a"]["input_mutated"])
            self.assertFalse(res["condition_b"]["input_mutated"])
            self.assertEqual(res["condition_a"]["mode"], "CONFIRM")
            self.assertEqual(res["condition_a"]["support_action"], "Question")
            self.assertEqual(res["condition_a"]["intensity"], "low")
            self.assertEqual(res["condition_a"]["epistemic_style"], "confirmatory")
            self.assertEqual(res["condition_b"]["mode"], "DIRECT")
            self.assertEqual(res["condition_b"]["support_action"], "Reflection of Feelings")
            self.assertEqual(res["condition_b"]["intensity"], "low")
            self.assertEqual(res["condition_b"]["epistemic_style"], "certain")

    def test_task2_clear_sample_ab_stays_consistent(self) -> None:
        from ie_demo_pilot.run_real_sample_ab import run_real_sample_ab

        clear_log = Path(__file__).resolve().parent.parent / "ie_demo_pilot" / "outputs" / "emotiontalk_G00007_02_11_002_log.json"
        if not clear_log.exists():
            self.skipTest("Task 2 clear sample log not present")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "clear_ab.json"
            res = run_real_sample_ab(log_path=clear_log, output_path=out_path)
            self.assertFalse(res["re_inferred"])
            self.assertFalse(res["llm_called"])
            self.assertTrue(res["input_integrity"]["ab_input_identical"])
            self.assertFalse(res["differences"]["decision_changed"])
            self.assertEqual(res["condition_a"]["mode"], "DIRECT")
            self.assertEqual(res["condition_b"]["mode"], "DIRECT")
            self.assertEqual(res["condition_a"]["support_action"], "Affirmation and Reassurance")
            self.assertEqual(res["condition_b"]["support_action"], "Affirmation and Reassurance")
            self.assertEqual(res["condition_a"]["intensity"], "medium")
            self.assertEqual(res["condition_b"]["intensity"], "medium")

    def test_task2_excluded_ab_replay_jsonl_integrity(self) -> None:
        jsonl_path = (
            Path(__file__).resolve().parent.parent
            / "ie_demo_pilot"
            / "outputs"
            / "task2_excluded_ab_replay.jsonl"
        )
        if not jsonl_path.exists():
            self.skipTest("task2_excluded_ab_replay.jsonl not present")

        rows = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rows), 16)
        self.assertEqual([r["rank"] for r in rows], list(range(1, 17)))
        for r in rows:
            self.assertEqual(r["status"], "success")
            self.assertFalse(r["llm_called"])
            self.assertTrue(r["input_integrity"]["ab_input_identical"])
            self.assertFalse(r["input_integrity"]["input_mutated"])
            self.assertTrue(r["diff_vs_original_screening_summary"]["exact_match_within_rounding"])
            self.assertTrue(r["diverged"]["mode_diff"])


if __name__ == "__main__":
    unittest.main()
