"""IE 2027 V&D Round-1 Paired Policy Pilot Runner.

Strictly enforces:
  1. Single multimodal fusion via `safe_fuse_records` per scenario round.
  2. Immutable canonical input snapshots + SHA-256 input & history hashes.
  3. Independent deep copies for Condition A (`UncertaintyAwarePolicy`) and
     Condition B (`EmotionOnlyPolicy`), with pre/post mutation verification.
  4. Condition B receives the exact same `UncertaintyProfile` (never zeroed)
     and ignores it inside `EmotionOnlyPolicy.decide()`.
  5. Controlled Feedback uses the real `affective.history.update_history()` on
     a shared preset previous action and identical feedback to build one shared
     post-feedback `HistoryRecord` passed to both A and B.
  6. No LLM calls are executed in Round 1.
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
from affective.history import update_history
from affective.models import (
    AffectEstimate,
    AffectLabel,
    EmotionTrend,
    EpistemicStyle,
    HistoryEffect,
    HistoryRecord,
    InteractionStage,
    InterventionDecision,
    InterventionIntensity,
    InterventionMode,
    PolicyContext,
    Privacy,
    SupportAction,
    TimePressure,
    UncertaintyProfile,
    UserNeed,
)
from affective.perception.adapter import safe_fuse_records
from affective.perception.contracts import (
    PerceptionModality,
    PerceptionRecord,
    PerceptionSource,
)
from affective.policy import EmotionOnlyPolicy


DEFAULT_SCENARIOS_PATH = Path(__file__).resolve().parent / "scenarios_round1.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_of_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def build_perception_records(raw_records: list[dict[str, Any]], timestamp: float) -> list[PerceptionRecord]:
    records: list[PerceptionRecord] = []
    for item in raw_records:
        mapped = {AffectLabel(k): float(v) for k, v in item["mapped_scores"].items()}
        records.append(
            PerceptionRecord(
                modality=PerceptionModality(item["modality"]),
                source=PerceptionSource(item["source"]),
                model_name=str(item["model_name"]),
                model_version=str(item["model_version"]),
                timestamp=timestamp,
                raw_scores={k: float(v) for k, v in item["mapped_scores"].items()},
                mapped_scores=mapped,
                signal_quality=float(item["signal_quality"]),
                available=bool(item.get("available", True)),
                missing_reason=item.get("missing_reason"),
                transcript=item.get("transcript"),
                correlation_id=item.get("correlation_id"),
                latency_ms=float(item.get("latency_ms", 0.0)),
            )
        )
    return records


def build_history_record(raw: dict[str, Any]) -> HistoryRecord:
    return HistoryRecord(
        previous_mode=InterventionMode(raw["previous_mode"]) if raw.get("previous_mode") else None,
        previous_action=SupportAction(raw["previous_action"]) if raw.get("previous_action") else None,
        previous_effect=HistoryEffect(raw.get("previous_effect", "unknown")),
        repeat_count=int(raw.get("repeat_count", 0)),
        rejected_actions=tuple(SupportAction(a) for a in raw.get("rejected_actions", [])),
        preferred_need=UserNeed(raw["preferred_need"]) if raw.get("preferred_need") else None,
        corrected_emotion=AffectLabel(raw["corrected_emotion"]) if raw.get("corrected_emotion") else None,
        emotion_trend=EmotionTrend(raw.get("emotion_trend", "unknown")),
    )


def build_context(raw: dict[str, Any], history: HistoryRecord) -> PolicyContext:
    return PolicyContext(
        privacy=Privacy(raw.get("privacy", "private")),
        time_pressure=TimePressure(raw.get("time_pressure", "low")),
        interaction_stage=InteractionStage(raw.get("interaction_stage", "supporting")),
        receptive=bool(raw.get("receptive", True)),
        user_initiated=bool(raw.get("user_initiated", True)),
        safety_allows_intervention=bool(raw.get("safety_allows_intervention", True)),
        user_need=UserNeed(raw.get("user_need", "UNKNOWN")),
        history=history,
    )


def snapshot_payload(
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile,
    context: PolicyContext,
) -> dict[str, Any]:
    return {
        "affect": affect.to_dict(),
        "uncertainty": uncertainty.to_dict(),
        "context": context.to_dict(),
    }


def run_condition(
    condition_label: str,
    policy: Any,
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile,
    context: PolicyContext,
) -> dict[str, Any]:
    """Execute one policy on an independent deep copy and verify zero input mutation."""
    aff_copy = copy.deepcopy(affect)
    unc_copy = copy.deepcopy(uncertainty)
    ctx_copy = copy.deepcopy(context)

    pre_snapshot = snapshot_payload(aff_copy, unc_copy, ctx_copy)
    pre_hash = sha256_of_obj(pre_snapshot)
    pre_history_hash = sha256_of_obj(ctx_copy.history.to_dict())

    t0 = time.perf_counter()
    decision = policy.decide(aff_copy, unc_copy, ctx_copy)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ts_utc = datetime.now(timezone.utc).isoformat()

    post_snapshot = snapshot_payload(aff_copy, unc_copy, ctx_copy)
    post_hash = sha256_of_obj(post_snapshot)
    post_history_hash = sha256_of_obj(ctx_copy.history.to_dict())

    if pre_hash != post_hash or pre_history_hash != post_history_hash:
        raise RuntimeError(f"Input mutation detected in condition {condition_label}!")

    return {
        "condition": condition_label,
        "policy_name": decision.policy_name,
        "policy_version": decision.policy_version,
        "calibration_status": decision.calibration_status,
        "input_hash_pre": pre_hash,
        "input_hash_post": post_hash,
        "history_hash": pre_history_hash,
        "input_mutated": False,
        "decision_timestamp": ts_utc,
        "decision_duration_ms": round(elapsed_ms, 4),
        "decision": decision.to_dict(),
    }


def run_round1_pilot(
    scenarios_path: Path = DEFAULT_SCENARIOS_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    spec = json.loads(scenarios_path.read_text(encoding="utf-8"))
    policy_config_path = ROOT / spec["policy_config_path"]
    policy_cfg = load_policy_configuration(policy_config_path)

    policy_a = policy_cfg.build_policy()   # Condition A: Uncertainty-aware Policy (Ours)
    policy_b = EmotionOnlyPolicy()         # Condition B: Uncertainty-disabled Baseline

    output_dir.mkdir(parents=True, exist_ok=True)
    snapshots_out: list[dict[str, Any]] = []
    jsonl_logs: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []

    for scenario in spec["scenarios"]:
        scenario_id = scenario["scenario_id"]
        input_source = scenario["input_source"]
        round_fused_distributions: dict[str, dict[AffectLabel, float]] = {}

        for round_spec in scenario["rounds"]:
            round_id = round_spec["round_id"]
            round_type = round_spec["round_type"]
            ts = float(round_spec["timestamp"])

            # 1. Determine shared HistoryRecord
            feedback_record: dict[str, Any] | None = None
            if round_type == "controlled_feedback":
                fb = round_spec["controlled_feedback"]
                base_hist = HistoryRecord()
                preset_raw = fb["preset_previous_decision"]
                preset_decision = InterventionDecision(
                    mode=InterventionMode(preset_raw["mode"]),
                    intensity=InterventionIntensity(preset_raw["intensity"]),
                    support_action=SupportAction(preset_raw["support_action"]),
                    epistemic_style=EpistemicStyle(preset_raw["epistemic_style"]),
                    reasons=tuple(preset_raw["reasons"]),
                    policy_name="shared_preset",
                    policy_version="pilot-v0.1",
                    calibration_status="CONTROLLED_FEEDBACK_PRESET",
                )
                shared_history = update_history(
                    history=base_hist,
                    decision=preset_decision,
                    need=UserNeed(fb["feedback_need"]),
                    effect=HistoryEffect(fb["feedback_effect"]),
                    accepted=bool(fb["feedback_accepted"]),
                    corrected_emotion=(
                        AffectLabel(fb["corrected_emotion"])
                        if fb.get("corrected_emotion")
                        else None
                    ),
                )
                feedback_record = {
                    "type": "controlled_feedback",
                    "description": fb["description"],
                    "preset_previous_decision": preset_decision.to_dict(),
                    "user_feedback_utterance": fb["user_feedback_utterance"],
                    "feedback_need": fb["feedback_need"],
                    "feedback_effect": fb["feedback_effect"],
                    "feedback_accepted": fb["feedback_accepted"],
                    "corrected_emotion": fb.get("corrected_emotion"),
                    "history_before_hash": sha256_of_obj(base_hist.to_dict()),
                    "history_after": shared_history.to_dict(),
                    "history_after_hash": sha256_of_obj(shared_history.to_dict()),
                }
            else:
                shared_history = build_history_record(round_spec["initial_history"])

            # 2. Single Multimodal Fusion via safe_fuse_records (EXACTLY ONCE)
            records = build_perception_records(round_spec["perception_records"], timestamp=ts)
            prev_dist_key = round_spec.get("use_previous_distribution_from")
            prev_dist = round_fused_distributions.get(prev_dist_key) if prev_dist_key else None
            fusion_result = safe_fuse_records(records, previous_distribution=prev_dist)
            round_fused_distributions[round_id] = dict(fusion_result.affect.distribution)

            shared_context = build_context(round_spec["context"], shared_history)
            shared_snapshot = snapshot_payload(
                fusion_result.affect,
                fusion_result.uncertainty,
                shared_context,
            )
            shared_input_hash = sha256_of_obj(shared_snapshot)
            shared_history_hash = sha256_of_obj(shared_history.to_dict())

            # 3. Run Condition A & Condition B on independent copies of the exact same snapshot
            res_a = run_condition("A", policy_a, fusion_result.affect, fusion_result.uncertainty, shared_context)
            res_b = run_condition("B", policy_b, fusion_result.affect, fusion_result.uncertainty, shared_context)

            # Enforce bit-exact input equality proof
            if res_a["input_hash_pre"] != shared_input_hash or res_b["input_hash_pre"] != shared_input_hash:
                raise RuntimeError("A/B input hash mismatch detected!")

            snapshots_out.append(
                {
                    "scenario_id": scenario_id,
                    "round_id": round_id,
                    "round_type": round_type,
                    "input_source": input_source,
                    "fusion_call_count": 1,
                    "raw_perception_records": [r.to_dict() for r in records],
                    "fusion_notes": list(fusion_result.notes),
                    "shared_input_hash": shared_input_hash,
                    "shared_history_hash": shared_history_hash,
                    "condition_a_input_hash": res_a["input_hash_pre"],
                    "condition_b_input_hash": res_b["input_hash_pre"],
                    "ab_input_identical": (res_a["input_hash_pre"] == res_b["input_hash_pre"] == shared_input_hash),
                    "feedback": feedback_record,
                    "state_snapshot": shared_snapshot,
                }
            )

            # 4. Append turn-level JSONL records (matching Section 7.1 schema strictly)
            for cond_res in (res_a, res_b):
                dec = cond_res["decision"]
                jsonl_logs.append(
                    {
                        "scenario_id": scenario_id,
                        "round_id": round_id,
                        "condition": cond_res["condition"],
                        "policy_name": cond_res["policy_name"],
                        "policy_version": cond_res["policy_version"],
                        "input_source": input_source,
                        "llm_called": False,
                        "affect": shared_snapshot["affect"],
                        "need": shared_context.user_need.value,
                        "uncertainty": shared_snapshot["uncertainty"],
                        "context": {
                            k: v for k, v in shared_snapshot["context"].items() if k != "history"
                        },
                        "history": shared_history.to_dict(),
                        "history_hash": cond_res["history_hash"],
                        "input_hash": cond_res["input_hash_pre"],
                        "input_mutated": cond_res["input_mutated"],
                        "support_action": dec["support_action"],
                        "mode": dec["mode"],
                        "intensity": dec["intensity"],
                        "epistemic_style": dec["epistemic_style"],
                        "decision_reason": dec["reasons"],
                        "decision_timestamp": cond_res["decision_timestamp"],
                        "decision_duration_ms": cond_res["decision_duration_ms"],
                        "feedback": feedback_record if feedback_record is not None else "unavailable",
                        "next_action": "unavailable",
                        "llm_response": "unavailable",
                    }
                )

            dec_a = res_a["decision"]
            dec_b = res_b["decision"]
            comparison_rows.append(
                {
                    "scenario_id": scenario_id,
                    "round_id": round_id,
                    "input_source": input_source,
                    "ab_input_identical": True,
                    "shared_input_hash": shared_input_hash,
                    "shared_history_hash": shared_history_hash,
                    "uncertainty_summary": {
                        "predictive_entropy": round(fusion_result.uncertainty.predictive_entropy, 4),
                        "top_two_margin": round(fusion_result.uncertainty.top_two_margin, 4),
                        "signal_quality": round(fusion_result.uncertainty.signal_quality, 4),
                        "data_coverage": round(fusion_result.uncertainty.data_coverage, 4),
                        "cross_modal_disagreement": (
                            round(fusion_result.uncertainty.cross_modal_disagreement, 4)
                            if fusion_result.uncertainty.cross_modal_disagreement is not None
                            else None
                        ),
                        "temporal_instability": round(fusion_result.uncertainty.temporal_instability, 4),
                    },
                    "condition_a": {
                        "mode": dec_a["mode"],
                        "support_action": dec_a["support_action"],
                        "intensity": dec_a["intensity"],
                        "epistemic_style": dec_a["epistemic_style"],
                        "reasons": dec_a["reasons"],
                    },
                    "condition_b": {
                        "mode": dec_b["mode"],
                        "support_action": dec_b["support_action"],
                        "intensity": dec_b["intensity"],
                        "epistemic_style": dec_b["epistemic_style"],
                        "reasons": dec_b["reasons"],
                    },
                    "differences": {
                        "decision_changed": (
                            dec_a["mode"] != dec_b["mode"]
                            or dec_a["support_action"] != dec_b["support_action"]
                            or dec_a["intensity"] != dec_b["intensity"]
                            or dec_a["epistemic_style"] != dec_b["epistemic_style"]
                        ),
                        "mode_diff": dec_a["mode"] != dec_b["mode"],
                        "support_action_diff": dec_a["support_action"] != dec_b["support_action"],
                        "intensity_diff": dec_a["intensity"] != dec_b["intensity"],
                        "epistemic_style_diff": dec_a["epistemic_style"] != dec_b["epistemic_style"],
                    },
                }
            )

    # Link round_1 -> round_2_controlled_feedback next_action cleanly for case_2_conflict
    round2_by_cond = {
        (row["scenario_id"], row["condition"]): {
            "round_id": row["round_id"],
            "mode": row["mode"],
            "support_action": row["support_action"],
            "intensity": row["intensity"],
            "epistemic_style": row["epistemic_style"],
        }
        for row in jsonl_logs
        if row["round_id"] == "round_2_controlled_feedback"
    }
    for row in jsonl_logs:
        if row["round_id"] == "round_1":
            key = (row["scenario_id"], row["condition"])
            if key in round2_by_cond:
                row["next_action"] = round2_by_cond[key]

    summary = {
        "experiment_id": spec["experiment_id"],
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scenarios_file": str(scenarios_path.relative_to(ROOT)),
        "policy_config_file": spec["policy_config_path"],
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
        "llm_called": False,
        "comparison_rows": comparison_rows,
    }

    (output_dir / "input_snapshots.json").write_text(
        json.dumps(snapshots_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "round1_logs.jsonl").write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in jsonl_logs) + "\n",
        encoding="utf-8",
    )
    (output_dir / "round1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="IE 2027 V&D Round-1 Paired Policy Pilot Runner")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    summary = run_round1_pilot(scenarios_path=args.scenarios, output_dir=args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
