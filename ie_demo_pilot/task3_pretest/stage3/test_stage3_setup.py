"""Pre-flight unit tests for Task 3 Stage 3 (138-scenario build, parity, zero leakage)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.models import AffectLabel, Privacy
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from ie_demo_pilot.task3_pretest.stage3.run_task3_stage3 import (
    SHARED_MAX_TOKENS,
    SHARED_TEMPERATURE,
    V2_MAPPING_JSON,
    build_all_138_scenario_specs,
    build_direct_llm_prompts,
    build_policy_context_from_preset,
)


class TestTask3Stage3Setup(unittest.TestCase):
    def test_exact_138_scenarios_and_probe_pairing(self) -> None:
        v2 = json.loads(V2_MAPPING_JSON.read_text(encoding="utf-8"))
        specs = build_all_138_scenario_specs(v2)
        self.assertEqual(len(specs), 138)
        main = [s for s in specs if s["suite"] == "main_matrix"]
        wait = [s for s in specs if s["suite"] == "paired_wait_probe"]
        defer = [s for s in specs if s["suite"] == "paired_defer_probe"]
        self.assertEqual(len(main), 124)
        self.assertEqual(len(wait), 12)
        self.assertEqual(len(defer), 2)
        self.assertTrue(all(s["preset_context"]["user_initiated"] is True for s in main))
        self.assertTrue(all(s["preset_context"]["interaction_stage"] == "exploring" for s in main))
        self.assertTrue(all(s["preset_context"]["user_initiated"] is False for s in wait))
        self.assertTrue(all(s["preset_context"]["receptive"] is False for s in defer))
        self.assertEqual(sum(1 for s in main if s["is_P1_probe"]), 10)
        self.assertEqual(sum(1 for s in main if s["is_P2_probe"]), 6)
        c31 = [s for s in main if s["candidate_no"] == "C31"]
        self.assertTrue(all((not s["is_P2_probe"]) and s["analysis_group"] == "pool_retained_unassigned_short_fear" for s in c31))

    def test_direct_llm_prompt_includes_receptive_and_hides_ours_thresholds(self) -> None:
        v2 = json.loads(V2_MAPPING_JSON.read_text(encoding="utf-8"))
        d1 = v2["paired_social_boundary_defer_probes_2"][0]
        ctx = build_policy_context_from_preset(d1["preset_context"])
        self.assertFalse(ctx.receptive)
        self.assertEqual(ctx.privacy, Privacy.PRIVATE)
        rec = PerceptionRecord(
            modality=PerceptionModality.VISUAL,
            source=PerceptionSource.OFFLINE_DATASET,
            model_name="test",
            model_version="1",
            timestamp=0.0,
            raw_scores={},
            mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
            signal_quality=0.9,
            available=True,
        )
        sys_p, usr_p = build_direct_llm_prompts(rec, rec, rec, ctx, d1["preset_context"]["context_cn"], d1["transcript"])
        self.assertIn("不可接受介入", usr_p)
        self.assertNotIn("0.62", sys_p + usr_p)
        self.assertNotIn("0.72", sys_p + usr_p)
        self.assertNotIn("0.35", sys_p + usr_p)
        self.assertNotIn("UncertaintyAwarePolicy", sys_p + usr_p)

    def test_shared_generation_params_locked(self) -> None:
        self.assertAlmostEqual(SHARED_TEMPERATURE, 0.45)
        self.assertEqual(SHARED_MAX_TOKENS, 180)


if __name__ == "__main__":
    unittest.main()
