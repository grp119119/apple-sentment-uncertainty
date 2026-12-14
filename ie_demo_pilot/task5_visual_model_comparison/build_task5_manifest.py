"""Lock the 53-sample Task 5 manifest & frozen configuration snapshot BEFORE any model runs.

Cohort 1 (`diagnostic_18`):
  - Exact 18 Task 4 diagnostic samples (Rank 1-16 excluded + Rank 17 clear control + Task 1 control).
  - Read-only provenance from `task4_visual_per_frame_audit.jsonl`,
    `task4_human_blind_review_analysis.json`, and `p0_rgb_18_paired_replay.jsonl`.

Cohort 2 (`new_stratified_35`):
  - Strictly disjoint from `diagnostic_18` (`sample_id` intersection = 0).
  - Stratified across all 7 Ekman emotions (5 per emotion = 35 total):
      * 3 high-agreement (`5/5` unanimous annotators)
      * 2 non-unanimous majority (`3/5` or `4/5` unique majority winner; ties excluded)
  - Deterministic fixed seed (`20260505`), zero overlap in `dialogue_session_id`
    (no two samples from the same recording dialogue), speaker-spread priority.
  - Media extracted from `Multimodal.tar` (read-only) to `~/datasets/EmotionTalk/task5_extracted/`
    and decoded purely to verify media readability and lock exact 5-frame and 16-frame
    indices BEFORE running any emotion model.

NO emotion perception model (visual, audio, text, or fusion) is imported or executed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.perception.adapter import CHINESE_6_TEXT_MAP, EMOTION2VEC_9_MAP, HSEMOTION_8_MAP
from affective.perception.visual_detector import DEFAULT_HSEMOTION_PATH, DEFAULT_YUNET_PATH
from ie_demo_pilot.run_real_sample_ab import (
    DEFAULT_POLICY_CONFIG,
    build_locked_controlled_context,
    sha256_of_obj,
)
from ie_demo_pilot.run_task2_clear_sample import (
    DEFAULT_JSON_INDEX_DIR,
    DEFAULT_TAR_PATH,
    extract_m4a_from_mp4,
    extract_mp4_from_tar,
    get_git_commit_sha,
)
from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import (
    DEFAULT_MAE_DFER_CKPT,
    MAE_DFER_7_MAP,
    MAE_DFER_CLASSES,
    sha256_file,
)

TASK5_DIR = Path(__file__).resolve().parent
TASK5_OUT_DIR = TASK5_DIR / "outputs"
DEFAULT_MANIFEST_PATH = TASK5_OUT_DIR / "task5_manifest_53.json"
DEFAULT_CONFIG_SNAPSHOT_PATH = TASK5_OUT_DIR / "task5_frozen_config_snapshot.json"
DEFAULT_TASK5_EXTRACT_DIR = Path("~/datasets/EmotionTalk/task5_extracted").expanduser()

AUDIT_JSONL = ROOT / "ie_demo_pilot" / "outputs" / "visual_audit" / "task4_visual_per_frame_audit.jsonl"
BLIND_ANALYSIS_JSON = ROOT / "ie_demo_pilot" / "outputs" / "visual_audit" / "task4_human_blind_review_analysis.json"
P0_PAIRED_JSONL = ROOT / "ie_demo_pilot" / "outputs" / "p0_rgb_retest" / "p0_rgb_18_paired_replay.jsonl"

EMOTIONTALK_TO_EKMAN: dict[str, str] = {
    "happy": "joy",
    "sad": "sadness",
    "angry": "anger",
    "fearful": "fear",
    "surprised": "surprise",
    "disgusted": "disgust",
    "neutral": "neutral",
}

EKMAN_7_ORDER: tuple[str, ...] = (
    "joy",
    "sadness",
    "anger",
    "fear",
    "surprise",
    "disgust",
    "neutral",
)

SAMPLING_SEED = 20260505
PER_EMOTION_HIGH_AGREEMENT = 3   # 5/5 unanimous
PER_EMOTION_NON_UNANIMOUS = 2    # 3/5 or 4/5 unique majority


def compute_uniform_indices(total_frames: int, num_frames: int, allow_repeat_if_shorter: bool) -> list[int]:
    if total_frames <= 0:
        raise ValueError(f"Invalid total_frames={total_frames}")
    n_pick = num_frames if allow_repeat_if_shorter else min(num_frames, total_frames)
    positions = np.linspace(0, total_frames - 1, num=n_pick)
    return [int(round(float(p))) for p in positions]


def inspect_mp4_frame_metadata(mp4_path: Path) -> dict[str, Any]:
    """Decode MP4 purely to lock exact frame count and uniform 5f / 16f indices."""
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open MP4: {mp4_path}")
    reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    actual_count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            actual_count += 1
    finally:
        cap.release()

    if actual_count <= 0:
        raise RuntimeError(f"MP4 decoded 0 frames: {mp4_path}")

    duration_sec = actual_count / reported_fps if reported_fps > 0.0 else 0.0
    return {
        "reported_fps": round(reported_fps, 4),
        "reported_frame_count": reported_count,
        "actual_decoded_frame_count": actual_count,
        "width": width,
        "height": height,
        "estimated_duration_sec": round(duration_sec, 4),
        "frame_indices_5": compute_uniform_indices(actual_count, 5, allow_repeat_if_shorter=False),
        "frame_indices_16": compute_uniform_indices(actual_count, 16, allow_repeat_if_shorter=True),
    }


def load_diagnostic_18_entries() -> list[dict[str, Any]]:
    audit_rows = [json.loads(l) for l in AUDIT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    p0_rows = [json.loads(l) for l in P0_PAIRED_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    blind_doc = json.loads(BLIND_ANALYSIS_JSON.read_text(encoding="utf-8"))

    assert len(audit_rows) == 18 and len(p0_rows) == 18
    p0_by_sid = {r["sample_id"]: r for r in p0_rows}
    blind_by_sid = {r["sample_id"]: r for r in blind_doc["per_sample_table"]}

    def _order_key(rec: dict[str, Any]) -> tuple[int, int]:
        if rec["group"] == "task2_excluded":
            return (0, int(rec["rank"]))
        if rec["group"] == "task2_clear_control":
            return (1, int(rec["rank"]))
        return (2, 0)

    audit_rows.sort(key=_order_key)

    entries: list[dict[str, Any]] = []
    for order_idx, rec in enumerate(audit_rows, start=1):
        sid = rec["sample_id"]
        parts = sid.split("_")
        group_id = parts[0]
        dialogue_session_id = f"{parts[0]}_{parts[1]}"
        speaker_key = f"{parts[0]}_{parts[2]}"

        p0 = p0_by_sid[sid]
        b = blind_by_sid[sid]
        mp4_path = Path(rec["mp4_path"])
        if not mp4_path.is_file():
            raise FileNotFoundError(f"Diagnostic MP4 missing: {mp4_path}")

        audio_path = Path(p0["audio_source"])
        if not audio_path.is_file():
            alt = Path("/Users/appleg/Library/CloudStorage/OneDrive-个人/ResearchData/EmotionTalk/pilot_sample") / audio_path.name
            if alt.is_file():
                audio_path = alt
            else:
                audio_path = extract_m4a_from_mp4(mp4_path)

        video_meta = inspect_mp4_frame_metadata(mp4_path)
        expected_5f = [int(f["frame_index"]) for f in rec["per_frame_diagnostics"]]
        assert video_meta["frame_indices_5"] == expected_5f, (
            f"5f index mismatch on diagnostic {sid}: {video_meta['frame_indices_5']} vs {expected_5f}"
        )

        entries.append(
            {
                "cohort": "diagnostic_18",
                "order_in_cohort": order_idx,
                "sample_id": sid,
                "tag": rec["tag"],
                "blind_id": rec["blind_id"],
                "diagnostic_group": rec["group"],
                "rank": rec["rank"],
                "group_id": group_id,
                "dialogue_session_id": dialogue_session_id,
                "speaker_key": speaker_key,
                "dataset_raw_label": b["dataset_label"],
                "dataset_ekman": rec["human_ekman"],
                "agreement_tier": "high_agreement_5of5",
                "annotator_vote_count": 5,
                "annotator_total": 5,
                "annotator_vote_breakdown": {b["dataset_label"]: 5},
                "mp4_path": str(mp4_path),
                "audio_path": str(audio_path),
                "video_meta_locked": video_meta,
                "human_blind_review": {
                    "stage1_r2_contaminated_placeholder": bool(b["stage1_r2_contaminated_placeholder"]),
                    "stage1_5frames": {
                        "r1_emotion": b["stage1_5frames"]["r1_emotion"],
                        "r2_emotion": b["stage1_5frames"]["r2_emotion"],
                        "r1_confidence": b["stage1_5frames"]["r1_confidence"],
                        "r2_confidence": b["stage1_5frames"]["r2_confidence"],
                        "agree": bool(b["stage1_5frames"]["agree"]),
                    },
                    "stage2_muted_video": {
                        "r1_emotion": b["stage2_muted_video"]["r1_emotion"],
                        "r2_emotion": b["stage2_muted_video"]["r2_emotion"],
                        "r1_confidence": b["stage2_muted_video"]["r1_confidence"],
                        "r2_confidence": b["stage2_muted_video"]["r2_confidence"],
                        "agree": bool(b["stage2_muted_video"]["agree"]),
                    },
                },
            }
        )
    return entries


def scan_emotiontalk_pool(
    json_index_dir: Path,
    excluded_sample_ids: set[str],
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[str, Any]]:
    json_root = json_index_dir / "Multimodal" / "json"
    if not json_root.exists():
        raise FileNotFoundError(f"JSON index root not found: {json_root}")

    json_files = sorted(json_root.rglob("*.json"))
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    census = {
        "total_json_scanned": len(json_files),
        "malformed_count": 0,
        "excluded_diagnostic_overlap_count": 0,
        "invalid_annotator_count": 0,
        "tie_or_no_majority_count": 0,
        "non_ekman_majority_count": 0,
        "eligible_pool_counts": Counter(),
        "eligible_by_vote_count": Counter(),
    }

    for jp in json_files:
        sid = jp.stem
        if sid in excluded_sample_ids:
            census["excluded_diagnostic_overlap_count"] += 1
            continue
        try:
            raw = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            census["malformed_count"] += 1
            continue

        ann_map = raw.get("data")
        if not isinstance(ann_map, dict) or len(ann_map) != 5:
            census["invalid_annotator_count"] += 1
            continue

        emotions = [
            str(v.get("emotion", "")).strip().lower()
            for v in ann_map.values()
            if isinstance(v, dict)
        ]
        if len(emotions) != 5 or any(not e for e in emotions):
            census["invalid_annotator_count"] += 1
            continue

        vote_counts = Counter(emotions)
        top_two = vote_counts.most_common(2)
        winner_raw, winner_votes = top_two[0]
        runner_up_votes = top_two[1][1] if len(top_two) > 1 else 0

        if winner_votes < 3 or winner_votes == runner_up_votes:
            census["tie_or_no_majority_count"] += 1
            continue

        if winner_raw not in EMOTIONTALK_TO_EKMAN:
            census["non_ekman_majority_count"] += 1
            continue

        ekman = EMOTIONTALK_TO_EKMAN[winner_raw]
        tier = "high_agreement_5of5" if winner_votes == 5 else "non_unanimous_majority_3or4of5"

        rel_json = jp.relative_to(json_index_dir).as_posix()
        file_name = str(raw.get("file_name") or "").strip()
        if file_name:
            mp4_member = f"Multimodal/mp4/{file_name}"
        else:
            mp4_member = rel_json.replace("Multimodal/json/", "Multimodal/mp4/").replace(".json", ".mp4")

        parts = sid.split("_")
        group_id = parts[0]
        dialogue_session_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else sid
        speaker_id = str(raw.get("speaker_id") or (parts[2] if len(parts) >= 3 else "unk"))
        speaker_key = f"{group_id}_{speaker_id}"

        strata[(ekman, tier)].append(
            {
                "sample_id": sid,
                "group_id": group_id,
                "dialogue_session_id": dialogue_session_id,
                "speaker_id": speaker_id,
                "speaker_key": speaker_key,
                "dataset_raw_label": winner_raw,
                "dataset_ekman": ekman,
                "dataset_emotion_result_field": raw.get("emotion_result"),
                "dataset_continuous_label": raw.get("Continuous label_result"),
                "agreement_tier": tier,
                "annotator_vote_count": winner_votes,
                "annotator_total": 5,
                "annotator_vote_breakdown": dict(sorted(vote_counts.items())),
                "json_rel_path": rel_json,
                "mp4_tar_member": mp4_member,
            }
        )
        census["eligible_pool_counts"][f"{ekman}:{tier}"] += 1
        census["eligible_by_vote_count"][f"{winner_votes}/5"] += 1

    census["eligible_pool_counts"] = dict(sorted(census["eligible_pool_counts"].items()))
    census["eligible_by_vote_count"] = dict(sorted(census["eligible_by_vote_count"].items()))
    return strata, census


def select_and_extract_new_35(
    strata: dict[tuple[str, str], list[dict[str, Any]]],
    tar_path: Path,
    extract_dir: Path,
    seed: int = SAMPLING_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    used_dialogues: set[str] = set()
    speaker_global_counts: Counter[str] = Counter()
    chosen_meta: list[tuple[dict[str, Any], int]] = []
    stratum_pools: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for ekman in EKMAN_7_ORDER:
        speaker_in_emotion: set[str] = set()
        for tier, quota in (
            ("high_agreement_5of5", PER_EMOTION_HIGH_AGREEMENT),
            ("non_unanimous_majority_3or4of5", PER_EMOTION_NON_UNANIMOUS),
        ):
            pool = list(strata[(ekman, tier)])
            pool.sort(key=lambda x: x["sample_id"])
            rng.shuffle(pool)
            stratum_pools[(ekman, tier)] = pool

            chosen_for_stratum = 0
            tried_sids: set[str] = set()
            for strictness_pass in (0, 1, 2):
                if chosen_for_stratum >= quota:
                    break
                for cand in pool:
                    if chosen_for_stratum >= quota:
                        break
                    sid = cand["sample_id"]
                    if sid in tried_sids:
                        continue
                    dlg = cand["dialogue_session_id"]
                    spk = cand["speaker_key"]
                    if dlg in used_dialogues:
                        continue
                    if strictness_pass == 0 and (spk in speaker_in_emotion or speaker_global_counts[spk] >= 2):
                        continue
                    if strictness_pass == 1 and speaker_global_counts[spk] >= 3:
                        continue

                    tried_sids.add(sid)
                    used_dialogues.add(dlg)
                    speaker_in_emotion.add(spk)
                    speaker_global_counts[spk] += 1
                    chosen_for_stratum += 1
                    chosen_meta.append((cand, strictness_pass))

            if chosen_for_stratum != quota:
                raise RuntimeError(
                    f"Failed to fill quota for ({ekman}, {tier}): got {chosen_for_stratum}/{quota}"
                )

    # Single-pass batch extraction from Multimodal.tar for all missing MP4s
    extract_dir.mkdir(parents=True, exist_ok=True)
    members_to_extract = [
        cand["mp4_tar_member"]
        for cand, _ in chosen_meta
        if not ((extract_dir / cand["mp4_tar_member"]).exists() and (extract_dir / cand["mp4_tar_member"]).stat().st_size > 0)
    ]
    if members_to_extract:
        print(f"  Batch-extracting {len(members_to_extract)} MP4 files from Multimodal.tar in one pass...")
        subprocess.run(
            ["tar", "-xf", str(tar_path), "-C", str(extract_dir), *members_to_extract],
            check=True,
        )

    selected: list[dict[str, Any]] = []
    media_skipped: list[dict[str, Any]] = []
    for order_idx, (cand, strictness_pass) in enumerate(chosen_meta, start=1):
        mp4_path = extract_dir / cand["mp4_tar_member"]
        if not mp4_path.is_file() or mp4_path.stat().st_size == 0:
            raise FileNotFoundError(f"Expected extracted MP4 missing: {mp4_path}")
        video_meta = inspect_mp4_frame_metadata(mp4_path)
        audio_path = extract_m4a_from_mp4(mp4_path)

        entry = dict(cand)
        tier = cand["agreement_tier"]
        ekman = cand["dataset_ekman"]
        entry.update(
            {
                "cohort": "new_stratified_35",
                "order_in_cohort": order_idx,
                "tag": f"new_{order_idx:02d}_{ekman}_{'5of5' if tier == 'high_agreement_5of5' else 'maj'}",
                "selection_diversity_pass": strictness_pass,
                "mp4_path": str(mp4_path),
                "audio_path": str(audio_path),
                "video_meta_locked": video_meta,
            }
        )
        selected.append(entry)

    diversity_summary = {
        "total_selected": len(selected),
        "unique_dialogue_sessions": len(used_dialogues),
        "unique_speakers": len(speaker_global_counts),
        "max_samples_per_speaker": max(speaker_global_counts.values()) if speaker_global_counts else 0,
        "per_emotion_counts": dict(sorted(Counter(x["dataset_ekman"] for x in selected).items())),
        "per_tier_counts": dict(sorted(Counter(x["agreement_tier"] for x in selected).items())),
        "per_vote_counts": dict(sorted(Counter(f"{x['annotator_vote_count']}/5" for x in selected).items())),
        "media_unreadable_skipped_count": len(media_skipped),
        "media_unreadable_skipped": media_skipped,
    }
    return selected, diversity_summary


def build_frozen_config_snapshot(
    manifest_sha256: str,
    manifest_path: Path,
    mae_ckpt_path: Path,
) -> dict[str, Any]:
    policy_cfg = load_policy_configuration(DEFAULT_POLICY_CONFIG)
    locked_context = build_locked_controlled_context()

    return {
        "snapshot_name": "Task 5 Frozen Experiment Configuration Snapshot",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_before_any_model_inference": True,
        "git_commit_sha": get_git_commit_sha(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "runtime_environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "mps_built": bool(torch.backends.mps.is_built()),
            "mps_available_at_lock_time": bool(torch.backends.mps.is_available()),
            "onnxruntime_version": ort.__version__,
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
        },
        "weights_and_checksums_sha256": {
            "yunet_face_detector": {
                "path": str(DEFAULT_YUNET_PATH),
                "size_bytes": DEFAULT_YUNET_PATH.stat().st_size,
                "sha256": sha256_file(DEFAULT_YUNET_PATH),
            },
            "hsemotion_p0_rgb_fixed": {
                "path": str(DEFAULT_HSEMOTION_PATH),
                "size_bytes": DEFAULT_HSEMOTION_PATH.stat().st_size,
                "sha256": sha256_file(DEFAULT_HSEMOTION_PATH),
                "code_path": "affective/perception/visual_detector.py (P0 BGR->RGB fixed)",
            },
            "mae_dfer_dfew_fold1": {
                "path": str(mae_ckpt_path),
                "official_source": "sunlicai/MAE-DFER (ACM MM 2023) DFEW Fold 1 Google Drive ID 1wRxwEZlrc3z3DqQ84xm_olmqRsj2obH3",
                "size_bytes": mae_ckpt_path.stat().st_size,
                "sha256": sha256_file(mae_ckpt_path),
                "strict_load_required": True,
                "device_and_dtype": "mps_fp32",
            },
            "policy_thresholds_config": {
                "path": str(DEFAULT_POLICY_CONFIG),
                "sha256": sha256_file(DEFAULT_POLICY_CONFIG),
                "policy_version": policy_cfg.policy_version,
                "calibration_status": policy_cfg.calibration_status,
                "thresholds": policy_cfg.thresholds.__dict__,
            },
        },
        "shared_multimodal_and_policy_controls": {
            "audio_and_text_detector": "AudioEmotionDetector (emotion2vec+ / Whisper ASR / Chinese text rule-model), executed ONCE per sample and shared identically across Groups A, B, C",
            "fusion_function": "affective.perception.adapter.safe_fuse_records (unchanged production weights and JS conflict formula)",
            "policies": [
                "EmotionOnlyPolicy (baseline, mode=DIRECT)",
                "UncertaintyAwarePolicy (Ours, loaded from config/policy_thresholds.json)",
            ],
            "context_source": "controlled_experimental_assumption_not_from_dataset",
            "locked_history_sha256": sha256_of_obj(locked_context.history.to_dict()),
            "same_fusion_input_per_group_for_both_policies": "verified via pre/post SHA-256 (ab_input_identical=True, input_mutated=False)",
        },
        "visual_groups_locked_protocol": {
            "group_A": {
                "model": "HSEmotionONNX (enet_b0_8_best_afew, P0 RGB fixed)",
                "frame_sampling": "5 uniform frames: round(linspace(0, N-1, min(5, N)))",
                "face_detector_and_crop": "OpenCV YuNet (score_threshold=0.6, nms_threshold=0.3, largest bbox, safe clamp, fw>10 & fh>10, 0% padding)",
                "preprocessing": "BGR->RGB -> 224x224 resize -> /255 -> ImageNet mean/std",
                "aggregation": "affective.perception.stream_coordinator.aggregate_visual_records (face-confidence weighted Ekman distribution average)",
                "missing_face_rule": "Frames without valid face skipped; if 0/5 valid faces -> available=False, signal_quality=0.0, missing_reason='NO_FACE_IN_WINDOW'",
                "class_mapping": {k: v.value for k, v in HSEMOTION_8_MAP.items()},
            },
            "group_B": {
                "model": "HSEmotionONNX (enet_b0_8_best_afew, P0 RGB fixed)",
                "frame_sampling": "16 uniform frames: round(linspace(0, N-1, 16)) (repeats uniformly if N<16)",
                "face_detector_and_crop": "IDENTICAL 16 frames and IDENTICAL YuNet crops shared with Group C",
                "preprocessing": "BGR->RGB -> 224x224 resize -> /255 -> ImageNet mean/std",
                "aggregation": "affective.perception.stream_coordinator.aggregate_visual_records (identical to Group A)",
                "missing_face_rule": "Frames without valid face skipped; if 0/16 valid faces -> available=False, signal_quality=0.0, missing_reason='NO_FACE_IN_WINDOW'",
                "class_mapping": {k: v.value for k, v in HSEMOTION_8_MAP.items()},
            },
            "group_C": {
                "model": "MAE-DFER (LGI-Former depth=16, DFEW Fold 1 official weights, MPS fp32)",
                "frame_sampling": "16 uniform frames: IDENTICAL frame indices to Group B",
                "face_detector_and_crop": "IDENTICAL 16 YuNet BGR face crops shared with Group B (extracted once)",
                "preprocessing": "BGR->RGB -> 160x160 bilinear resize -> /255 -> ImageNet mean/std -> (1, 3, 16, 160, 160) float32",
                "aggregation": "End-to-end 16-frame spatiotemporal clip logits -> 7-class Softmax (single forward pass)",
                "signal_quality_parity_rule": "Identical formula to aggregate_visual_records on the same 16 YuNet face confidences: mean(max(0.05, clamp(conf, 0, 1))) across detected frames so fusion weights match Group B",
                "missing_face_rule": "If 0/16 faces detected -> available=False, signal_quality=0.0, missing_reason='NO_FACE_IN_16_FRAMES'. If 1..15 faces detected -> nearest valid detected face crop fill (tie-break earlier frame), exact filled indices logged.",
                "class_mapping": {k: v.value for k, v in MAE_DFER_7_MAP.items()},
                "official_logit_index_order": list(MAE_DFER_CLASSES),
            },
            "audio_class_mapping": {k: v.value for k, v in EMOTION2VEC_9_MAP.items()},
            "text_class_mapping": {k: v.value for k, v in CHINESE_6_TEXT_MAP.items()},
            "model_failure_handling_rule": "Catch any runtime exception or non-finite output; log status='model_error' + traceback/message, degrade modality to available=False (signal_quality=0.0), NEVER drop sample silently, and report exact valid_n/total_n denominator per group.",
        },
        "statistical_reporting_protocol": {
            "cohort_separation": "diagnostic_18 and new_stratified_35 reported strictly separately",
            "diagnostic_18_blind_review_rules": {
                "stage1_5frames": "Exclude B13 (rank_15, R2 pre-review placeholder) -> primary n=17; explicitly annotate that Groups B/C observe 16 frames whereas Stage 1 humans observed 5 frames.",
                "stage2_muted_video": "Full n=18 (0 contamination); primary visual benchmark for diagnostic_18.",
                "priority_diagnostic_subcohorts": [
                    "Subcohort 1: Both humans agreed even on Stage 1 (5 frames) yet baseline Group A (HSEmotion 5f RGB) was wrong.",
                    "Subcohort 2: Humans misjudged/differed on Stage 1 (5 frames) and revised to agreement after watching Stage 2 muted video.",
                    "Subcohort 3: Credible visual/multimodal ambiguity cases (human disagreement / cannot_judge / genuine audio-visual mismatch).",
                ],
            },
            "new_stratified_35_rules": {
                "metric_terminology": "Agreement rate against EmotionTalk utterance-level dataset annotations (explicitly NOT visual-only blind-review ground truth).",
                "stratification": "7 Ekman emotions x (3 high-agreement 5/5 unanimous + 2 non-unanimous 3/5 or 4/5 majority) = 35 samples (21 high-agreement + 14 non-unanimous).",
                "unverified_policy_cases": "Policy changes on new_stratified_35 lacking clear evidence for appropriateness are retained as 'pending human review' rather than auto-judged.",
            },
            "timing_reporting": "Separate pure model forward latency vs total offline latency (decode + YuNet + crop + preprocess + model forward); explicitly noted as offline replay overhead, not live streaming benchmark.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Lock Task 5 53-sample manifest and config snapshot")
    parser.add_argument("--tar-path", type=Path, default=DEFAULT_TAR_PATH)
    parser.add_argument("--json-index-dir", type=Path, default=DEFAULT_JSON_INDEX_DIR)
    parser.add_argument("--extract-dir", type=Path, default=DEFAULT_TASK5_EXTRACT_DIR)
    parser.add_argument("--mae-ckpt", type=Path, default=DEFAULT_MAE_DFER_CKPT)
    parser.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--config-out", type=Path, default=DEFAULT_CONFIG_SNAPSHOT_PATH)
    parser.add_argument("--seed", type=int, default=SAMPLING_SEED)
    args = parser.parse_args()

    print("[1/4] Loading diagnostic_18 entries & verifying locked 5f/16f indices...")
    diag_18 = load_diagnostic_18_entries()
    diag_sids = {r["sample_id"] for r in diag_18}
    assert len(diag_sids) == 18
    print(f"  Loaded {len(diag_18)} diagnostic samples (all MP4/M4A verified, 5f indices match Task 4 audit 18/18).")

    print("[2/4] Scanning EmotionTalk JSON pool (excluding diagnostic_18)...")
    strata, census = scan_emotiontalk_pool(args.json_index_dir, excluded_sample_ids=diag_sids)
    print(f"  Scanned {census['total_json_scanned']} JSONs; eligible pool counts:")
    for k, v in census["eligible_pool_counts"].items():
        print(f"    {k}: {v}")

    print(f"[3/4] Sampling & extracting new_stratified_35 (seed={args.seed}, 7x5=35)...")
    new_35, diversity_summary = select_and_extract_new_35(
        strata=strata,
        tar_path=args.tar_path,
        extract_dir=args.extract_dir,
        seed=args.seed,
    )
    new_sids = {r["sample_id"] for r in new_35}
    assert len(new_sids) == 35
    assert diag_sids.isdisjoint(new_sids), "Overlap detected between diagnostic_18 and new_stratified_35!"
    print("  Diversity summary:", json.dumps(diversity_summary, indent=2, ensure_ascii=False))

    manifest = {
        "manifest_name": "Task 5 Locked 53-Sample Manifest (18 Diagnostic + 35 New Stratified)",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_before_any_model_inference": True,
        "git_commit_sha": get_git_commit_sha(),
        "sampling_seed": args.seed,
        "stratification_design": {
            "emotions": list(EKMAN_7_ORDER),
            "per_emotion_high_agreement_5of5": PER_EMOTION_HIGH_AGREEMENT,
            "per_emotion_non_unanimous_3or4of5": PER_EMOTION_NON_UNANIMOUS,
            "total_diagnostic": 18,
            "total_new_stratified": 35,
            "total_all": 53,
        },
        "emotiontalk_pool_census": census,
        "new_stratified_35_diversity_summary": diversity_summary,
        "integrity_checks": {
            "diagnostic_count": len(diag_18),
            "new_stratified_count": len(new_35),
            "diagnostic_new_overlap_count": len(diag_sids & new_sids),
            "all_53_unique_sample_ids": len(diag_sids | new_sids) == 53,
            "all_35_unique_dialogue_sessions": diversity_summary["unique_dialogue_sessions"] == 35,
        },
        "diagnostic_18": diag_18,
        "new_stratified_35": new_35,
    }

    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_sha = sha256_file(args.manifest_out)

    print("[4/4] Writing frozen configuration snapshot with weight SHA-256 checksums...")
    cfg_snapshot = build_frozen_config_snapshot(
        manifest_sha256=manifest_sha,
        manifest_path=args.manifest_out,
        mae_ckpt_path=args.mae_ckpt,
    )
    args.config_out.write_text(json.dumps(cfg_snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Manifest saved: {args.manifest_out} (sha256={manifest_sha[:16]}...)")
    print(f"  Config snapshot saved: {args.config_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
