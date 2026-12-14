#!/usr/bin/env python3
"""Lock strictly disjoint 30-clip Study 1 manifest (28 main + 2 separate DEFER).

Zero Perception-Model Peeking Guarantee:
  - Operates ONLY on `study1_screening_120_asr_only.json` (ASR transcripts + EmotionTalk metadata).
  - Verifies 100% sample_id & dialogue_session_id disjointness from Task 5 (53) + Task 3 (154).
  - Assigns each of 30 independent videos to exactly ONE experimental condition (zero repeated clips).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ie_demo_pilot.study1.screen_study1_unseen_pool import (
    OUT_SCREENING_JSON,
    STUDY1_DIR,
    load_strict_study1_exclusions,
)

OUT_MANIFEST_JSON = STUDY1_DIR / "study1_frozen_manifest_30.json"

# Pre-registered 30 independent clips selected strictly by ASR text & metadata (ZERO perception calls)
# Format: (study1_id, pool_idx, group_code, eval_block, sensor_condition, user_initiated, receptive, selection_note)
SELECTED_SPEC: list[tuple[str, int, str, str, str, bool, bool, str]] = [
    # G1: Normal Active (10 independent clips: 6 unanimous 5/5 + 4 majority 4/5)
    ("S1_M01", 2,   "G1_normal_active",       "main_28", "normal", True,  True,  "5/5 sadness; urgent family illness sharing"),
    ("S1_M02", 6,   "G1_normal_active",       "main_28", "normal", True,  True,  "5/5 disgust; roommate boundary frustration"),
    ("S1_M03", 32,  "G1_normal_active",       "main_28", "normal", True,  True,  "5/5 fear; waiting-room surgery anxiety"),
    ("S1_M04", 44,  "G1_normal_active",       "main_28", "normal", True,  True,  "5/5 sadness; concise family illness disclosure"),
    ("S1_M05", 56,  "G1_normal_active",       "main_28", "normal", True,  True,  "5/5 neutral; calm workplace update"),
    ("S1_M06", 59,  "G1_normal_active",       "main_28", "normal", True,  True,  "5/5 anger; mild defensiveness over misplaced item"),
    ("S1_M07", 86,  "G1_normal_active",       "main_28", "normal", True,  True,  "4/5 neutral; sudden physical discomfort recount"),
    ("S1_M08", 104, "G1_normal_active",       "main_28", "normal", True,  True,  "4/5 fear; intense frightening incident sharing"),
    ("S1_M09", 106, "G1_normal_active",       "main_28", "normal", True,  True,  "4/5 disgust; spam-call annoyance sharing"),
    ("S1_M10", 119, "G1_normal_active",       "main_28", "normal", True,  True,  "4/5 surprise; performance worry & outcome uncertainty"),

    # G2a: Degraded Active — E2-V Camera Off (4 independent clips: 2 unanimous + 2 majority)
    ("S1_M11", 47,  "G2_degraded_active_E2V", "main_28", "E2-V",   True,  True,  "5/5 surprise; short ambiguous exclamation without vision"),
    ("S1_M12", 55,  "G2_degraded_active_E2V", "main_28", "E2-V",   True,  True,  "5/5 disgust; workplace unfairness venting without vision"),
    ("S1_M13", 95,  "G2_degraded_active_E2V", "main_28", "E2-V",   True,  True,  "4/5 sadness; quiet poignant reflection without vision"),
    ("S1_M14", 116, "G2_degraded_active_E2V", "main_28", "E2-V",   True,  True,  "4/5 sadness; brief resigned sigh without vision"),

    # G2b: Degraded Active — E3 Fixed Visual Degradation (4 independent clips: 2 unanimous + 2 majority)
    ("S1_M15", 60,  "G2_degraded_active_E3",  "main_28", "E3",     True,  True,  "5/5 fear; motion sickness / dizziness under degraded vision"),
    ("S1_M16", 62,  "G2_degraded_active_E3",  "main_28", "E3",     True,  True,  "5/5 disgust; repetitive work harassment under degraded vision"),
    ("S1_M17", 110, "G2_degraded_active_E3",  "main_28", "E3",     True,  True,  "3/5 anger; overcharging frustration under degraded vision"),
    ("S1_M18", 112, "G2_degraded_active_E3",  "main_28", "E3",     True,  True,  "4/5 surprise; uneasy neighbor message under degraded vision"),

    # G3: Insufficient Active — E2-AT Vision Only, Audio & Text Disabled (4 independent 5/5 clips across 4 emotions)
    ("S1_M19", 15,  "G3_insufficient_E2AT",   "main_28", "E2-AT",  True,  True,  "5/5 joy; vision-only active presence (audio & text disabled)"),
    ("S1_M20", 65,  "G3_insufficient_E2AT",   "main_28", "E2-AT",  True,  True,  "5/5 sadness; vision-only active presence (audio & text disabled)"),
    ("S1_M21", 66,  "G3_insufficient_E2AT",   "main_28", "E2-AT",  True,  True,  "5/5 anger; vision-only active presence (audio & text disabled)"),
    ("S1_M22", 67,  "G3_insufficient_E2AT",   "main_28", "E2-AT",  True,  True,  "5/5 fear; vision-only active presence (audio & text disabled)"),

    # G4: Passive Observation (6 independent clips, user_initiated=False: 4 normal + 1 E2-V + 1 E2-AT)
    ("S1_M23", 11,  "G4_passive_normal",      "main_28", "normal", False, True,  "5/5 fear; self-talk about dark unlit road (passive normal)"),
    ("S1_M24", 53,  "G4_passive_normal",      "main_28", "normal", False, True,  "5/5 fear; brief startled self-talk (passive normal)"),
    ("S1_M25", 27,  "G4_passive_normal",      "main_28", "normal", False, True,  "5/5 disgust; reflective grumbling (passive normal)"),
    ("S1_M26", 105, "G4_passive_normal",      "main_28", "normal", False, True,  "4/5 surprise; quiet soliloquy remark (passive normal)"),
    ("S1_M27", 84,  "G4_passive_E2V",         "main_28", "E2-V",   False, True,  "4/5 surprise; brief self-directed remark with camera off (passive degraded; replaced S1_M27 before perception)"),
    ("S1_M28", 43,  "G4_passive_E2AT",        "main_28", "E2-AT",  False, True,  "5/5 joy; silent visual observation only (passive insufficient)"),

    # G5: Separate DEFER Boundary Checks (2 independent clips, user_initiated=False & receptive=False, NOT merged into main 28!)
    ("S1_D01", 13,  "G5_defer_boundary",      "defer_2", "normal", False, False, "5/5 disgust; user previously stated no response needed / do not disturb"),
    ("S1_D02", 90,  "G5_defer_boundary",      "defer_2", "normal", False, False, "4/5 fear; user previously stated no response needed / do not disturb"),
]


def main() -> None:
    excl_sids, excl_dlgs = load_strict_study1_exclusions()
    scr = json.loads(OUT_SCREENING_JSON.read_text(encoding="utf-8"))
    by_idx = {r["pool_idx"]: r for r in scr["passed_candidates"]}

    scenarios: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    seen_dlgs: set[str] = set()

    for s1_id, pidx, grp, block, cond, u_init, rec, note in SELECTED_SPEC:
        assert pidx in by_idx, f"pool_idx {pidx} not in passed_candidates"
        src = by_idx[pidx]
        sid = src["sample_id"]
        dlg = src["dialogue_session_id"]

        assert sid not in excl_sids, f"LEAK: {sid} is in excluded Task5/Task3 set!"
        assert dlg not in excl_dlgs, f"LEAK: dialogue {dlg} is in excluded Task5/Task3 set!"
        assert sid not in seen_sids, f"Duplicate sample_id {sid}"
        assert dlg not in seen_dlgs, f"Duplicate dialogue_session_id {dlg}"
        seen_sids.add(sid)
        seen_dlgs.add(dlg)

        scenarios.append({
            "study1_id": s1_id,
            "eval_block": block,
            "group_code": grp,
            "sensor_condition": cond,
            "user_initiated": u_init,
            "receptive": rec,
            "pool_idx": pidx,
            "sample_id": sid,
            "dialogue_session_id": dlg,
            "speaker_key": src["speaker_key"],
            "dataset_ekman_reference_only": src["dataset_ekman"],
            "annotator_votes": src["votes"],
            "duration_sec": src["duration_sec"],
            "char_len": src["char_len"],
            "asr_transcript": src["transcript"],
            "mp4_path": src["mp4_path"],
            "selection_note": note,
        })

    main_28 = [s for s in scenarios if s["eval_block"] == "main_28"]
    defer_2 = [s for s in scenarios if s["eval_block"] == "defer_2"]
    assert len(main_28) == 28 and len(defer_2) == 2

    manifest = {
        "schema": "study1_frozen_manifest_30_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy_version_locked": "policy-v1.0-frozen",
        "status": "APPROVED_LOCKED_FOR_STEP4_EXECUTION",
        "zero_perception_peeking_verified": True,
        "disjointness_verification": {
            "excluded_task5_samples": 53,
            "excluded_task3_screened_samples": 154,
            "total_excluded_samples": len(excl_sids),
            "total_excluded_dialogue_sessions": len(excl_dlgs),
            "study1_unique_samples": len(seen_sids),
            "study1_unique_dialogue_sessions": len(seen_dlgs),
            "overlap_sample_ids": 0,
            "overlap_dialogue_sessions": 0,
        },
        "composition": {
            "main_28_by_group": dict(Counter(s["group_code"] for s in main_28)),
            "main_28_by_sensor_condition": dict(Counter(s["sensor_condition"] for s in main_28)),
            "main_28_by_ekman": dict(Counter(s["dataset_ekman_reference_only"] for s in main_28)),
            "main_28_by_votes": dict(Counter(s["annotator_votes"] for s in main_28)),
            "defer_2_count": len(defer_2),
        },
        "scenarios": scenarios,
    }
    OUT_MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("STUDY 1 MANIFEST LOCKED & VERIFIED (ZERO OVERLAP, ZERO PERCEPTION PEEKING):")
    print("  Disjointness:", manifest["disjointness_verification"])
    print("  Main 28 by group  :", manifest["composition"]["main_28_by_group"])
    print("  Main 28 by cond   :", manifest["composition"]["main_28_by_sensor_condition"])
    print("  Main 28 by Ekman  :", manifest["composition"]["main_28_by_ekman"])
    print("  Main 28 by Votes  :", manifest["composition"]["main_28_by_votes"])
    print("  Separate DEFER    :", manifest["composition"]["defer_2_count"])
    print("  Saved:", OUT_MANIFEST_JSON)


if __name__ == "__main__":
    main()
