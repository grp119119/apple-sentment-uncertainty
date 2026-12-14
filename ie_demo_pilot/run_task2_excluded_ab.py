"""Task 2 Excluded Samples (Rank 1-16) A/B Paired Policy Replay Script.

Execution sequence (strictly locked):
  1. Replay Rank 17 (G00007_02_11_002) from its frozen full perception log under
     the exact Task 2 controlled context and config/policy_thresholds.json.
     Verify identical A/B SHA-256 hashes (pre == post) and expected output:
     DIRECT / Affirmation and Reassurance / medium / certain for both A and B.
     Abort immediately if Rank 17 fails to reproduce.
  2. Iterate Rank 1-16 in exact `task2_screening_log.jsonl` order:
     - Prefer existing full perception log (`emotiontalk_<sample_id>_log.json`)
       if present; otherwise locate the original MP4 via `mp4_tar_member`,
       re-run perception ONCE with the exact Task 2 configuration, compare
       against the original screening summary, and feed the same frozen fusion
       result to A (`UncertaintyAwarePolicy`) and B (`EmotionOnlyPolicy`) with
       independent deep copies and pre/post SHA-256 verification.
     - Never fabricate full distributions from top-1 summaries.
     - Keep failed entries with explicit `failure_reason`.
     - Never modify original data, existing logs, models, Policy, or thresholds;
       never call LLM.
  3. Write 16-line JSONL to `ie_demo_pilot/outputs/task2_excluded_ab_replay.jsonl`.
"""

from __future__ import annotations

import argparse
import copy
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
from affective.models import AffectEstimate, PolicyContext, UncertaintyProfile
from affective.perception.adapter import safe_fuse_records
from affective.perception.audio_detector import AudioEmotionDetector
from affective.perception.contracts import PerceptionSource
from affective.perception.stream_coordinator import aggregate_visual_records
from affective.perception.visual_detector import VisualEmotionDetector
from affective.policy import EmotionOnlyPolicy
from ie_demo_pilot.run_emotiontalk_sample import _top_label, sample_uniform_video_frames
from ie_demo_pilot.run_real_sample_ab import (
    DEFAULT_POLICY_CONFIG,
    build_locked_controlled_context,
    load_frozen_fusion_from_log,
    sha256_of_obj,
)
from ie_demo_pilot.run_task2_clear_sample import (
    DEFAULT_EXTRACT_DIR,
    DEFAULT_TAR_PATH,
    extract_m4a_from_mp4,
    extract_mp4_from_tar,
    get_git_commit_sha,
)


DEFAULT_SCREENING_LOG = Path(__file__).resolve().parent / "outputs" / "task2_screening_log.jsonl"
DEFAULT_RANK17_LOG = Path(__file__).resolve().parent / "outputs" / "emotiontalk_G00007_02_11_002_log.json"
DEFAULT_OUTPUT_JSONL = Path(__file__).resolve().parent / "outputs" / "task2_excluded_ab_replay.jsonl"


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


def _execute_ab_pair(
    policy_a: Any,
    policy_b: Any,
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile,
    context: PolicyContext,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    shared_snap = _snapshot_obj(affect, uncertainty, context)
    shared_input_sha256 = sha256_of_obj(shared_snap)
    shared_history_sha256 = sha256_of_obj(context.history.to_dict())

    def _run_one(label: str, policy: Any) -> dict[str, Any]:
        aff_c = copy.deepcopy(affect)
        unc_c = copy.deepcopy(uncertainty)
        ctx_c = copy.deepcopy(context)

        h_pre = sha256_of_obj(_snapshot_obj(aff_c, unc_c, ctx_c))
        hist_pre = sha256_of_obj(ctx_c.history.to_dict())

        t0 = time.perf_counter()
        dec = policy.decide(aff_c, unc_c, ctx_c)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ts_utc = datetime.now(timezone.utc).isoformat()

        h_post = sha256_of_obj(_snapshot_obj(aff_c, unc_c, ctx_c))
        hist_post = sha256_of_obj(ctx_c.history.to_dict())

        if h_pre != h_post or hist_pre != hist_post:
            raise RuntimeError(f"Input mutation detected in condition {label}!")

        return {
            "condition": label,
            "policy_name": dec.policy_name,
            "policy_version": dec.policy_version,
            "calibration_status": dec.calibration_status,
            "input_sha256_pre": h_pre,
            "input_sha256_post": h_post,
            "history_sha256": hist_pre,
            "input_mutated": False,
            "decision_timestamp_utc": ts_utc,
            "decision_duration_ms": round(dt_ms, 4),
            "mode": dec.mode.value,
            "support_action": dec.support_action.value,
            "intensity": dec.intensity.value,
            "epistemic_style": dec.epistemic_style.value,
            "reasons": list(dec.reasons),
        }

    res_a = _run_one("A", policy_a)
    res_b = _run_one("B", policy_b)

    identical = (
        res_a["input_sha256_pre"] == shared_input_sha256
        and res_b["input_sha256_pre"] == shared_input_sha256
        and res_a["input_sha256_post"] == shared_input_sha256
        and res_b["input_sha256_post"] == shared_input_sha256
    )
    if not identical:
        raise RuntimeError("A/B input SHA-256 mismatch!")

    integrity = {
        "shared_input_sha256": shared_input_sha256,
        "shared_history_sha256": shared_history_sha256,
        "condition_a_input_sha256_pre": res_a["input_sha256_pre"],
        "condition_a_input_sha256_post": res_a["input_sha256_post"],
        "condition_b_input_sha256_pre": res_b["input_sha256_pre"],
        "condition_b_input_sha256_post": res_b["input_sha256_post"],
        "ab_input_identical": True,
        "input_mutated": False,
        "uncertainty_passed_unmodified_to_b": True,
    }

    mode_diff = res_a["mode"] != res_b["mode"]
    action_diff = res_a["support_action"] != res_b["support_action"]
    intensity_diff = res_a["intensity"] != res_b["intensity"]
    style_diff = res_a["epistemic_style"] != res_b["epistemic_style"]

    diverged = {
        "any_field_diff": (mode_diff or action_diff or intensity_diff or style_diff),
        "mode_diff": mode_diff,
        "mode_direction": f"B:{res_b['mode']} -> A:{res_a['mode']}",
        "support_action_diff": action_diff,
        "support_action_direction": f"B:{res_b['support_action']} -> A:{res_a['support_action']}",
        "intensity_diff": intensity_diff,
        "intensity_direction": f"B:{res_b['intensity']} -> A:{res_a['intensity']}",
        "epistemic_style_diff": style_diff,
        "epistemic_style_direction": f"B:{res_b['epistemic_style']} -> A:{res_a['epistemic_style']}",
    }
    return integrity, res_a, res_b, diverged


def verify_rank17_replay(
    rank17_log: Path,
    policy_a: Any,
    policy_b: Any,
    context: PolicyContext,
) -> dict[str, Any]:
    if not rank17_log.exists():
        raise FileNotFoundError(f"Rank 17 frozen perception log not found: {rank17_log}")

    sample_id, affect, uncertainty, _ = load_frozen_fusion_from_log(rank17_log)
    integrity, res_a, res_b, diverged = _execute_ab_pair(policy_a, policy_b, affect, uncertainty, context)

    expected = {
        "mode": "DIRECT",
        "support_action": "Affirmation and Reassurance",
        "intensity": "medium",
        "epistemic_style": "certain",
    }
    a_ok = all(res_a[k] == v for k, v in expected.items())
    b_ok = all(res_b[k] == v for k, v in expected.items())

    verification = {
        "rank": 17,
        "sample_id": sample_id,
        "input_source": f"frozen_full_perception_log:{rank17_log.name}",
        "reproduced_expected": bool(a_ok and b_ok and integrity["ab_input_identical"]),
        "expected": expected,
        "input_integrity": integrity,
        "condition_a": res_a,
        "condition_b": res_b,
        "diverged": diverged,
    }
    if not verification["reproduced_expected"]:
        raise RuntimeError(
            f"Rank 17 replay verification FAILED! Got A={res_a}, B={res_b}, expected={expected}"
        )
    return verification


def compare_against_screening_summary(
    orig: dict[str, Any],
    vis_dom: dict[str, Any] | None,
    aud_dom: dict[str, Any] | None,
    txt_dom: dict[str, Any] | None,
    fused_dom: dict[str, Any],
    transcript: str | None,
    unc: UncertaintyProfile,
) -> dict[str, Any]:
    orig_unc = orig.get("uncertainty", {})
    ent_diff = round(abs(unc.predictive_entropy - float(orig_unc.get("predictive_entropy", 0.0))), 6)
    mar_diff = round(abs(unc.top_two_margin - float(orig_unc.get("top_two_margin", 0.0))), 6)
    orig_conf = orig_unc.get("cross_modal_disagreement")
    conf_diff = (
        round(abs(float(unc.cross_modal_disagreement) - float(orig_conf)), 6)
        if (unc.cross_modal_disagreement is not None and orig_conf is not None)
        else None
    )
    orig_vis = (orig.get("visual_dominant") or {}).get("emotion")
    orig_aud = (orig.get("audio_dominant") or {}).get("emotion")
    orig_txt = (orig.get("text_dominant") or {}).get("emotion")
    orig_fused = (orig.get("fused_dominant") or {}).get("emotion")
    orig_asr = orig.get("asr_transcript")

    return {
        "visual_dominant_match": (vis_dom["emotion"] if vis_dom else None) == orig_vis,
        "audio_dominant_match": (aud_dom["emotion"] if aud_dom else None) == orig_aud,
        "text_dominant_match": (txt_dom["emotion"] if txt_dom else None) == orig_txt,
        "fused_dominant_match": fused_dom["emotion"] == orig_fused,
        "asr_transcript_match": transcript == orig_asr,
        "abs_diff_predictive_entropy": ent_diff,
        "abs_diff_top_two_margin": mar_diff,
        "abs_diff_cross_modal_disagreement": conf_diff,
        "exact_match_within_rounding": bool(
            ((vis_dom["emotion"] if vis_dom else None) == orig_vis)
            and ((aud_dom["emotion"] if aud_dom else None) == orig_aud)
            and (fused_dom["emotion"] == orig_fused)
            and (transcript == orig_asr)
            and ent_diff <= 0.0002
            and mar_diff <= 0.0002
            and (conf_diff is None or conf_diff <= 0.0002)
        ),
    }


def run_excluded_ab_replay(
    screening_log_path: Path = DEFAULT_SCREENING_LOG,
    rank17_log_path: Path = DEFAULT_RANK17_LOG,
    tar_path: Path = DEFAULT_TAR_PATH,
    extract_dir: Path = DEFAULT_EXTRACT_DIR,
    policy_config_path: Path = DEFAULT_POLICY_CONFIG,
    output_jsonl_path: Path = DEFAULT_OUTPUT_JSONL,
    num_frames: int = 5,
) -> dict[str, Any]:
    git_sha = get_git_commit_sha()
    policy_cfg = load_policy_configuration(policy_config_path)
    policy_a = policy_cfg.build_policy()
    policy_b = EmotionOnlyPolicy()
    locked_context = build_locked_controlled_context()

    # Step 1: Verify Rank 17 replay FIRST
    rank17_verification = verify_rank17_replay(
        rank17_log=rank17_log_path,
        policy_a=policy_a,
        policy_b=policy_b,
        context=locked_context,
    )
    print(
        f"[Step 1 PASS] Rank 17 ({rank17_verification['sample_id']}) reproduced: "
        f"A={rank17_verification['condition_a']['mode']}/{rank17_verification['condition_a']['support_action']}/"
        f"{rank17_verification['condition_a']['intensity']}/{rank17_verification['condition_a']['epistemic_style']} | "
        f"B={rank17_verification['condition_b']['mode']}/{rank17_verification['condition_b']['support_action']}/"
        f"{rank17_verification['condition_b']['intensity']}/{rank17_verification['condition_b']['epistemic_style']} | "
        f"sha256={rank17_verification['input_integrity']['shared_input_sha256'][:16]}",
        flush=True,
    )

    # Load screening log entries and keep rank 1-16 in exact log order
    raw_lines = [
        json.loads(line)
        for line in screening_log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    excluded_entries = [row for row in raw_lines if int(row["rank"]) <= 16]

    audio_detector: AudioEmotionDetector | None = None
    visual_detector: VisualEmotionDetector | None = None

    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    if output_jsonl_path.exists():
        output_jsonl_path.unlink()

    records_out: list[dict[str, Any]] = []

    for row in excluded_entries:
        rank = int(row["rank"])
        sample_id = str(row["sample_id"])
        mp4_member = str(row.get("mp4_tar_member") or "")
        human_emo = row.get("human_unanimous_emotion")

        existing_full_log = output_jsonl_path.parent / f"emotiontalk_{sample_id}_log.json"
        record: dict[str, Any]

        try:
            if existing_full_log.exists():
                input_source = f"frozen_full_perception_log:{existing_full_log.name}"
                _, affect, uncertainty, full_raw = load_frozen_fusion_from_log(existing_full_log)
                vis_dom = full_raw.get("video_channel", {}).get("aggregated_dominant")
                aud_dom = full_raw.get("audio_channel", {}).get("dominant_emotion")
                txt_dom = full_raw.get("text_channel", {}).get("dominant_emotion")
                transcript = full_raw.get("text_channel", {}).get("asr_transcript")
                fused_dom = {
                    "emotion": affect.dominant_emotion.value,
                    "probability": round(float(affect.distribution[affect.dominant_emotion]), 4),
                }
                diff_vs_orig = compare_against_screening_summary(
                    row, vis_dom, aud_dom, txt_dom, fused_dom, transcript, uncertainty
                )
                media_info = {"mp4_path": full_raw.get("input_files", {}).get("extracted_video_mp4"), "m4a_path": full_raw.get("input_files", {}).get("extracted_audio_m4a")}
            else:
                # Re-run perception ONCE from original MP4 using exact Task 2 config
                if not mp4_member:
                    raise ValueError("Missing mp4_tar_member in screening log")
                mp4_path = extract_mp4_from_tar(tar_path, mp4_member, extract_dir)
                m4a_path = extract_m4a_from_mp4(mp4_path)

                if audio_detector is None:
                    audio_detector = AudioEmotionDetector()
                if visual_detector is None:
                    visual_detector = VisualEmotionDetector()

                audio_rec, text_rec = audio_detector.analyze_audio(
                    m4a_path,
                    source=PerceptionSource.OFFLINE_DATASET,
                    language="zh",
                )
                sampled_frames, _ = sample_uniform_video_frames(mp4_path, num_frames=num_frames)
                frame_records = [
                    visual_detector.analyze_image(item["frame"], source=PerceptionSource.OFFLINE_DATASET)
                    for item in sampled_frames
                ]
                visual_agg = aggregate_visual_records(
                    frame_records,
                    source=PerceptionSource.OFFLINE_DATASET,
                )

                if not visual_agg.available or not audio_rec.available:
                    raise RuntimeError(
                        f"Incomplete perception: visual_available={visual_agg.available} "
                        f"({visual_agg.missing_reason}), audio_available={audio_rec.available} "
                        f"({audio_rec.missing_reason})"
                    )

                fusion_res = safe_fuse_records([visual_agg, audio_rec, text_rec])
                affect = fusion_res.affect
                uncertainty = fusion_res.uncertainty

                vis_dom = _top_label(visual_agg.mapped_scores)
                aud_dom = _top_label(audio_rec.mapped_scores)
                txt_dom = _top_label(text_rec.mapped_scores)
                transcript = text_rec.transcript
                fused_dom = {
                    "emotion": affect.dominant_emotion.value,
                    "probability": round(float(affect.distribution[affect.dominant_emotion]), 4),
                }
                diff_vs_orig = compare_against_screening_summary(
                    row, vis_dom, aud_dom, txt_dom, fused_dom, transcript, uncertainty
                )
                input_source = "recomputed_from_original_mp4_task2_config"
                media_info = {"mp4_path": str(mp4_path), "m4a_path": str(m4a_path)}

            integrity, res_a, res_b, diverged = _execute_ab_pair(
                policy_a, policy_b, affect, uncertainty, locked_context
            )

            record = {
                "rank": rank,
                "sample_id": sample_id,
                "human_unanimous_emotion": human_emo,
                "status": "success",
                "failure_reason": None,
                "input_source": input_source,
                "mp4_tar_member": mp4_member,
                "media_paths": media_info,
                "diff_vs_original_screening_summary": diff_vs_orig,
                "llm_called": False,
                "git_commit_sha": git_sha,
                "policy_config_path": str(policy_config_path),
                "context_source": "controlled_experimental_assumption_not_from_dataset",
                "input_integrity": integrity,
                "fusion_snapshot": {
                    "affect": affect.to_dict(),
                    "uncertainty": uncertainty.to_dict(),
                    "visual_dominant": vis_dom,
                    "audio_dominant": aud_dom,
                    "text_dominant": txt_dom,
                    "asr_transcript": transcript,
                },
                "condition_a": {
                    "policy_name": res_a["policy_name"],
                    "policy_version": res_a["policy_version"],
                    "calibration_status": res_a["calibration_status"],
                    "mode": res_a["mode"],
                    "support_action": res_a["support_action"],
                    "intensity": res_a["intensity"],
                    "epistemic_style": res_a["epistemic_style"],
                    "reason": res_a["reasons"],
                },
                "condition_b": {
                    "policy_name": res_b["policy_name"],
                    "policy_version": res_b["policy_version"],
                    "calibration_status": res_b["calibration_status"],
                    "mode": res_b["mode"],
                    "support_action": res_b["support_action"],
                    "intensity": res_b["intensity"],
                    "epistemic_style": res_b["epistemic_style"],
                    "reason": res_b["reasons"],
                },
                "diverged": diverged,
            }
            print(
                f"[Rank {rank:02d}] {sample_id} (human={human_emo}) | "
                f"B={res_b['mode']}/{res_b['support_action']}/{res_b['intensity']} -> "
                f"A={res_a['mode']}/{res_a['support_action']}/{res_a['intensity']} | "
                f"mode_diff={diverged['mode_diff']} | orig_match={diff_vs_orig['exact_match_within_rounding']}",
                flush=True,
            )
        except Exception as exc:
            record = {
                "rank": rank,
                "sample_id": sample_id,
                "human_unanimous_emotion": human_emo,
                "status": "failed",
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "input_source": "failed_before_policy",
                "mp4_tar_member": mp4_member,
                "media_paths": None,
                "diff_vs_original_screening_summary": None,
                "llm_called": False,
                "git_commit_sha": git_sha,
                "policy_config_path": str(policy_config_path),
                "context_source": "controlled_experimental_assumption_not_from_dataset",
                "input_integrity": None,
                "fusion_snapshot": None,
                "condition_a": None,
                "condition_b": None,
                "diverged": None,
            }
            print(f"[Rank {rank:02d}] {sample_id} FAILED: {record['failure_reason']}", flush=True)

        records_out.append(record)
        with output_jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "git_commit_sha": git_sha,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rank17_verification": rank17_verification,
        "excluded_count": len(records_out),
        "success_count": sum(1 for r in records_out if r["status"] == "success"),
        "failed_count": sum(1 for r in records_out if r["status"] == "failed"),
        "output_jsonl": str(output_jsonl_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay Rank 17 verification and Rank 1-16 excluded A/B comparisons.")
    parser.add_argument("--screening-log", type=Path, default=DEFAULT_SCREENING_LOG)
    parser.add_argument("--rank17-log", type=Path, default=DEFAULT_RANK17_LOG)
    parser.add_argument("--tar", type=Path, default=DEFAULT_TAR_PATH)
    parser.add_argument("--extract-dir", type=Path, default=DEFAULT_EXTRACT_DIR)
    parser.add_argument("--policy-config", type=Path, default=DEFAULT_POLICY_CONFIG)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    args = parser.parse_args()

    summary = run_excluded_ab_replay(
        screening_log_path=args.screening_log,
        rank17_log_path=args.rank17_log,
        tar_path=args.tar,
        extract_dir=args.extract_dir,
        policy_config_path=args.policy_config,
        output_jsonl_path=args.output_jsonl,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
