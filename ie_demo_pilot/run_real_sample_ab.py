"""Real-sample Paired Policy Comparison (Task 1).

Reads frozen `AffectEstimate` and `UncertaintyProfile` directly from an already
saved real-sample perception log (zero re-inference, zero visual/audio/ASR/LLM
calls) and runs Condition A (`UncertaintyAwarePolicy`) vs Condition B
(`EmotionOnlyPolicy`) under a locked controlled interaction context.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.models import (
    AffectEstimate,
    HistoryRecord,
    InteractionStage,
    PolicyContext,
    Privacy,
    TimePressure,
    UncertaintyProfile,
    UserNeed,
)
from affective.policy import EmotionOnlyPolicy


DEFAULT_LOG_PATH = (
    Path(__file__).resolve().parent / "outputs" / "emotiontalk_G00001_02_01_002_log.json"
)
DEFAULT_POLICY_CONFIG = ROOT / "config" / "policy_thresholds.json"
DEFAULT_OUTPUT_PATH = (
    Path(__file__).resolve().parent / "outputs" / "real_sample_ab_G00001_02_01_002.json"
)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_of_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def build_locked_controlled_context() -> PolicyContext:
    """Return the locked controlled experimental context (not EmotionTalk ground truth)."""
    return PolicyContext(
        privacy=Privacy.PRIVATE,
        time_pressure=TimePressure.LOW,
        interaction_stage=InteractionStage.SUPPORTING,
        receptive=True,
        user_initiated=True,
        safety_allows_intervention=True,
        user_need=UserNeed.UNKNOWN,
        history=HistoryRecord(),
    )


def load_frozen_fusion_from_log(log_path: Path) -> tuple[str, AffectEstimate, UncertaintyProfile, dict[str, Any]]:
    raw = json.loads(log_path.read_text(encoding="utf-8"))
    sample_id = str(raw["sample_id"])
    fusion = raw["fusion_output"]
    aff_raw = fusion["affect_estimate"]
    unc_raw = fusion["uncertainty_profile"]

    affect = AffectEstimate(
        distribution=aff_raw["distribution"],
        valence=float(aff_raw["valence"]),
        arousal=float(aff_raw["arousal"]),
        dominance=float(aff_raw["dominance"]) if aff_raw.get("dominance") is not None else None,
    )
    uncertainty = UncertaintyProfile(
        predictive_entropy=float(unc_raw["predictive_entropy"]),
        top_two_margin=float(unc_raw["top_two_margin"]),
        signal_quality=float(unc_raw["signal_quality"]),
        data_coverage=float(unc_raw["data_coverage"]),
        missingness=float(unc_raw["missingness"]),
        ensemble_variance=float(unc_raw.get("ensemble_variance", 0.0)),
        temporal_instability=float(unc_raw.get("temporal_instability", 0.0)),
        cross_modal_disagreement=(
            float(unc_raw["cross_modal_disagreement"])
            if unc_raw.get("cross_modal_disagreement") is not None
            else None
        ),
        reasons=tuple(str(r) for r in unc_raw.get("reasons", ())),
    )
    return sample_id, affect, uncertainty, raw


def _snapshot_obj(
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile,
    context: PolicyContext,
) -> dict[str, Any]:
    return {
        "affect": affect.to_dict(),
        "uncertainty": uncertainty.to_dict(),
        "context": context.to_dict(),
    }


def _run_one_condition(
    condition: str,
    policy: Any,
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile,
    context: PolicyContext,
) -> dict[str, Any]:
    aff_copy = copy.deepcopy(affect)
    unc_copy = copy.deepcopy(uncertainty)
    ctx_copy = copy.deepcopy(context)

    pre_hash = sha256_of_obj(_snapshot_obj(aff_copy, unc_copy, ctx_copy))
    pre_history_hash = sha256_of_obj(ctx_copy.history.to_dict())

    t0 = time.perf_counter()
    decision = policy.decide(aff_copy, unc_copy, ctx_copy)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ts_utc = datetime.now(timezone.utc).isoformat()

    post_hash = sha256_of_obj(_snapshot_obj(aff_copy, unc_copy, ctx_copy))
    post_history_hash = sha256_of_obj(ctx_copy.history.to_dict())

    if pre_hash != post_hash or pre_history_hash != post_history_hash:
        raise RuntimeError(f"Input mutation detected during condition {condition}!")

    return {
        "condition": condition,
        "policy_name": decision.policy_name,
        "policy_version": decision.policy_version,
        "calibration_status": decision.calibration_status,
        "input_sha256_pre": pre_hash,
        "input_sha256_post": post_hash,
        "history_sha256": pre_history_hash,
        "input_mutated": False,
        "decision_timestamp_utc": ts_utc,
        "decision_duration_ms": round(elapsed_ms, 4),
        "mode": decision.mode.value,
        "intensity": decision.intensity.value,
        "support_action": decision.support_action.value,
        "epistemic_style": decision.epistemic_style.value,
        "reasons": list(decision.reasons),
    }


def run_real_sample_ab(
    log_path: Path = DEFAULT_LOG_PATH,
    policy_config_path: Path = DEFAULT_POLICY_CONFIG,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    sample_id, affect, uncertainty, raw_log = load_frozen_fusion_from_log(log_path)
    context = build_locked_controlled_context()

    policy_cfg = load_policy_configuration(policy_config_path)
    policy_a = policy_cfg.build_policy()
    policy_b = EmotionOnlyPolicy()

    shared_snapshot = _snapshot_obj(affect, uncertainty, context)
    shared_input_sha256 = sha256_of_obj(shared_snapshot)
    shared_history_sha256 = sha256_of_obj(context.history.to_dict())

    res_a = _run_one_condition("A", policy_a, affect, uncertainty, context)
    res_b = _run_one_condition("B", policy_b, affect, uncertainty, context)

    if res_a["input_sha256_pre"] != shared_input_sha256 or res_b["input_sha256_pre"] != shared_input_sha256:
        raise RuntimeError("A/B input SHA-256 mismatch!")

    result: dict[str, Any] = {
        "experiment_name": "Real-sample Paired Policy Comparison",
        "sample_id": sample_id,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_perception_log": str(log_path),
        "perception_input_source": "real_emotiontalk_frozen_log",
        "context_source": "controlled_experimental_assumption_not_from_dataset",
        "re_inferred": False,
        "llm_called": False,
        "policy_config_path": str(policy_config_path),
        "policy_version": policy_cfg.policy_version,
        "calibration_status": policy_cfg.calibration_status,
        "thresholds": {
            "minimum_signal_quality": policy_cfg.thresholds.minimum_signal_quality,
            "minimum_data_coverage": policy_cfg.thresholds.minimum_data_coverage,
            "high_entropy": policy_cfg.thresholds.high_entropy,
            "moderate_entropy": policy_cfg.thresholds.moderate_entropy,
            "low_margin": policy_cfg.thresholds.low_margin,
            "moderate_margin": policy_cfg.thresholds.moderate_margin,
            "high_ensemble_variance": policy_cfg.thresholds.high_ensemble_variance,
            "high_temporal_instability": policy_cfg.thresholds.high_temporal_instability,
            "experimental_cross_modal_disagreement": policy_cfg.thresholds.experimental_cross_modal_disagreement,
        },
        "input_integrity": {
            "shared_input_sha256": shared_input_sha256,
            "shared_history_sha256": shared_history_sha256,
            "condition_a_input_sha256": res_a["input_sha256_pre"],
            "condition_b_input_sha256": res_b["input_sha256_pre"],
            "ab_input_identical": (res_a["input_sha256_pre"] == res_b["input_sha256_pre"] == shared_input_sha256),
            "uncertainty_passed_unmodified_to_b": True,
        },
        "shared_state_snapshot": shared_snapshot,
        "asr_transcript_reference": raw_log.get("text_channel", {}).get("asr_transcript"),
        "condition_a": res_a,
        "condition_b": res_b,
        "differences": {
            "decision_changed": (
                res_a["mode"] != res_b["mode"]
                or res_a["support_action"] != res_b["support_action"]
                or res_a["intensity"] != res_b["intensity"]
                or res_a["epistemic_style"] != res_b["epistemic_style"]
            ),
            "mode_diff": res_a["mode"] != res_b["mode"],
            "support_action_diff": res_a["support_action"] != res_b["support_action"],
            "intensity_diff": res_a["intensity"] != res_b["intensity"],
            "epistemic_style_diff": res_a["epistemic_style"] != res_b["epistemic_style"],
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-sample Paired Policy Comparison (no re-inference).")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--policy-config", type=Path, default=DEFAULT_POLICY_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    res = run_real_sample_ab(
        log_path=args.log,
        policy_config_path=args.policy_config,
        output_path=args.output,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
