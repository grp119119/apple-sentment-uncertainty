"""Task 5 Offline Visual Model Comparison Runner (Groups A / B / C across 53 samples).

Executes:
  - Group A: P0 RGB-fixed HSEmotion (5 uniform frames, production path)
  - Group B: P0 RGB-fixed HSEmotion (16 uniform frames, identical per-frame inference & aggregation)
  - Group C: MAE-DFER DFEW Fold 1 (MPS fp32, IDENTICAL 16 frames & YuNet face crops shared with Group B)

Strict controls:
  - Manifest & frozen config snapshot must already be locked before running.
  - Audio & text perception (`AudioEmotionDetector`) runs ONCE per sample and is shared identically
    across Groups A, B, and C.
  - Same `safe_fuse_records`, `config/policy_thresholds.json`, and locked controlled context across
    all three groups.
  - Within each visual group, `Ours` (`UncertaintyAwarePolicy`) and `EmotionOnly` (`EmotionOnlyPolicy`)
    consume the exact same frozen fusion snapshot (verified via pre/post SHA-256).
  - Pure model forward latency is timed separately from total offline latency (decode + YuNet + crop
    + preprocess + forward).
  - Production code (`affective/*`, `config/*`, `models/*`) and historical outputs are untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.models import AffectLabel
from affective.perception.adapter import HSEMOTION_8_MAP, map_raw_scores_to_ekman, safe_fuse_records
from affective.perception.audio_detector import AudioEmotionDetector
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from affective.perception.stream_coordinator import aggregate_visual_records
from affective.perception.visual_detector import (
    DEFAULT_HSEMOTION_PATH,
    DEFAULT_YUNET_PATH,
    VisualEmotionDetector,
)
from affective.policy import EmotionOnlyPolicy
from ie_demo_pilot.run_emotiontalk_sample import _top_label
from ie_demo_pilot.run_p0_rgb_paired_replay import _normalize_policy_view
from ie_demo_pilot.run_real_sample_ab import (
    DEFAULT_POLICY_CONFIG,
    build_locked_controlled_context,
    sha256_of_obj,
)
from ie_demo_pilot.run_task2_clear_sample import evaluate_clarity_criteria
from ie_demo_pilot.run_task2_excluded_ab import _execute_ab_pair
from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import (
    DEFAULT_CONFIG_SNAPSHOT_PATH,
    DEFAULT_MANIFEST_PATH,
    EKMAN_7_ORDER,
    P0_PAIRED_JSONL,
    TASK5_OUT_DIR,
)
from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import (
    DEFAULT_MAE_DFER_CKPT,
    MAEDFERPredictor,
    fill_missing_face_crops_nearest,
    sha256_file,
)

DIAG_OUT_JSONL = TASK5_OUT_DIR / "task5_diagnostic_18_results.jsonl"
NEW_OUT_JSONL = TASK5_OUT_DIR / "task5_new_35_results.jsonl"
RUN_META_JSON = TASK5_OUT_DIR / "task5_run_execution_metadata.json"


def decode_all_video_frames(mp4_path: Path) -> tuple[list[np.ndarray], float]:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {mp4_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        cap.release()
    decode_ms = (time.perf_counter() - t0) * 1000.0
    if not frames:
        raise RuntimeError(f"Video decoded 0 frames: {mp4_path}")
    return frames, decode_ms


def detect_largest_face_yunet(
    detector: cv2.FaceDetectorYN,
    frame_bgr: np.ndarray,
) -> dict[str, Any]:
    """Exact YuNet detection & safe tight-crop logic matching `VisualEmotionDetector.analyze_image`."""
    h, w = frame_bgr.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame_bgr)

    if faces is None or len(faces) == 0:
        return {
            "detected": False,
            "missing_reason": "NO_FACE_DETECTED",
            "confidence": 0.0,
            "bbox": None,
            "crop_bgr": None,
        }

    best_face = faces[0]
    max_area = 0.0
    for face in faces:
        area = float(face[2]) * float(face[3])
        if area > max_area:
            max_area = area
            best_face = face

    x, y, fw, fh = [int(v) for v in best_face[:4]]
    confidence = float(best_face[14])
    x = max(0, x)
    y = max(0, y)
    fw = min(fw, w - x)
    fh = min(fh, h - y)

    if fw <= 10 or fh <= 10:
        return {
            "detected": False,
            "missing_reason": "FACE_TOO_SMALL",
            "confidence": 0.0,
            "bbox": [x, y, fw, fh],
            "crop_bgr": None,
        }

    crop = frame_bgr[y : y + fh, x : x + fw]
    return {
        "detected": True,
        "missing_reason": None,
        "confidence": confidence,
        "bbox": [x, y, fw, fh],
        "crop_bgr": crop,
    }


def hash_face_crops(detections: Sequence[dict[str, Any]]) -> str:
    """Cryptographic fingerprint of the exact sequence of YuNet face crops shared by Groups B & C."""
    h = hashlib.sha256()
    for det in detections:
        if det["detected"] and det["crop_bgr"] is not None:
            arr = np.ascontiguousarray(det["crop_bgr"])
            h.update(f"1:{arr.shape}:{arr.dtype}:".encode("utf-8"))
            h.update(arr.tobytes())
        else:
            h.update(f"0:{det['missing_reason']}:".encode("utf-8"))
    return h.hexdigest()


def infer_hsemotion_from_detections(
    visual_detector: VisualEmotionDetector,
    detections: Sequence[dict[str, Any]],
    source: PerceptionSource = PerceptionSource.OFFLINE_DATASET,
) -> tuple[PerceptionRecord, dict[str, Any]]:
    """Run P0 RGB-fixed HSEmotion on pre-extracted YuNet detections with separated timing."""
    records: list[PerceptionRecord] = []
    preprocess_ms_total = 0.0
    forward_ms_total = 0.0
    now = time.time()

    for det in detections:
        if not det["detected"] or det["crop_bgr"] is None:
            records.append(
                PerceptionRecord(
                    modality=PerceptionModality.VISUAL,
                    source=source,
                    model_name="YuNet+HSEmotionONNX",
                    model_version="enet_b0_8_best_afew",
                    timestamp=now,
                    raw_scores={},
                    mapped_scores={},
                    signal_quality=0.0,
                    available=False,
                    missing_reason=str(det["missing_reason"] or "NO_FACE_DETECTED"),
                    latency_ms=0.0,
                )
            )
            continue

        crop = det["crop_bgr"]
        x, y, fw, fh = det["bbox"]
        confidence = float(det["confidence"])

        t_p0 = time.perf_counter()
        inp = visual_detector._preprocess_face(crop)
        preprocess_ms_total += (time.perf_counter() - t_p0) * 1000.0

        t_f0 = time.perf_counter()
        ort_out = visual_detector.ort_session.run(None, {"input": inp})[0][0]
        forward_ms_total += (time.perf_counter() - t_f0) * 1000.0

        if not np.isfinite(ort_out).all():
            raise ValueError(f"Non-finite HSEmotion logits: {ort_out.tolist()}")

        exp_vals = np.exp(ort_out - np.max(ort_out))
        probs = exp_vals / np.sum(exp_vals)

        raw_dict = {visual_detector.idx_to_class[i]: float(probs[i]) for i in range(len(probs))}
        raw_dict["_bbox_x"] = float(x)
        raw_dict["_bbox_y"] = float(y)
        raw_dict["_bbox_w"] = float(fw)
        raw_dict["_bbox_h"] = float(fh)

        mapped_ekman = map_raw_scores_to_ekman(raw_dict, HSEMOTION_8_MAP)
        records.append(
            PerceptionRecord(
                modality=PerceptionModality.VISUAL,
                source=source,
                model_name="YuNet+HSEmotionONNX",
                model_version="enet_b0_8_best_afew",
                timestamp=now,
                raw_scores=raw_dict,
                mapped_scores=mapped_ekman,
                signal_quality=min(1.0, max(0.0, confidence)),
                available=True,
                latency_ms=0.0,
            )
        )

    agg = aggregate_visual_records(records, now=now, source=source)
    meta = {
        "preprocess_ms": round(preprocess_ms_total, 3),
        "model_forward_ms": round(forward_ms_total, 3),
        "valid_face_frames": sum(1 for r in records if r.available),
        "total_frames": len(detections),
    }
    return agg, meta


def compute_distribution_metrics(dist: dict[str, float]) -> dict[str, Any]:
    ordered = [(k, float(dist.get(k, 0.0))) for k in EKMAN_7_ORDER]
    sorted_items = sorted(ordered, key=lambda kv: kv[1], reverse=True)
    top1_k, top1_v = sorted_items[0]
    top2_k, top2_v = sorted_items[1]
    probs = np.array([v for _, v in ordered], dtype=np.float64)
    probs = probs / max(float(probs.sum()), 1e-12)
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    norm_entropy = entropy / math.log(len(ordered))
    return {
        "dominant": {"emotion": top1_k, "probability": round(top1_v, 4)},
        "runner_up": {"emotion": top2_k, "probability": round(top2_v, 4)},
        "top_two_margin": round(top1_v - top2_v, 4),
        "norm_entropy": round(norm_entropy, 4),
        "distribution": {k: round(v, 4) for k, v in ordered},
    }


def _record_to_ekman_dict(rec: PerceptionRecord) -> dict[str, float]:
    out = {}
    for k in EKMAN_7_ORDER:
        lbl = AffectLabel(k)
        out[k] = float(rec.mapped_scores.get(lbl, 0.0))
    return out


def run_group_fusion_and_policy(
    group_name: str,
    visual_rec: PerceptionRecord,
    audio_rec: PerceptionRecord,
    text_rec: PerceptionRecord,
    policy_ours: Any,
    policy_emo_only: EmotionOnlyPolicy,
    thresholds: Any,
    locked_context: Any,
    visual_status: str,
    visual_error: str | None,
    timing: dict[str, Any],
    extra_visual_meta: dict[str, Any],
) -> dict[str, Any]:
    fusion_res = safe_fuse_records([visual_rec, audio_rec, text_rec])
    affect = fusion_res.affect
    uncertainty = fusion_res.uncertainty

    passed_clarity, excl_reasons, clarity_checks = evaluate_clarity_criteria(
        visual_agg=visual_rec,
        audio_rec=audio_rec,
        fusion_unc=uncertainty,
        thresholds=thresholds,
    )

    integrity, res_ours, res_emo_only, ab_diverged = _execute_ab_pair(
        policy_ours, policy_emo_only, affect, uncertainty, locked_context
    )
    assert integrity["ab_input_identical"] is True
    assert integrity["input_mutated"] is False
    assert res_ours["input_mutated"] is False
    assert res_emo_only["input_mutated"] is False

    vis_dist_raw = _record_to_ekman_dict(visual_rec) if visual_rec.available else {k: 1.0 / 7.0 for k in EKMAN_7_ORDER}
    vis_stats = compute_distribution_metrics(vis_dist_raw)
    fus_dist_raw = {k: float(affect.distribution[AffectLabel(k)]) for k in EKMAN_7_ORDER}
    fus_stats = compute_distribution_metrics(fus_dist_raw)

    return {
        "group": group_name,
        "visual_status": visual_status,
        "visual_error": visual_error,
        "visual_available": bool(visual_rec.available),
        "visual_missing_reason": visual_rec.missing_reason,
        "visual_signal_quality": round(float(visual_rec.signal_quality), 4),
        "visual_dominant": vis_stats["dominant"] if visual_rec.available else None,
        "visual_runner_up": vis_stats["runner_up"] if visual_rec.available else None,
        "visual_margin": vis_stats["top_two_margin"] if visual_rec.available else None,
        "visual_norm_entropy": vis_stats["norm_entropy"] if visual_rec.available else None,
        "visual_distribution": vis_stats["distribution"] if visual_rec.available else None,
        "visual_meta": extra_visual_meta,
        "fused_dominant": {
            "emotion": affect.dominant_emotion.value,
            "probability": round(float(affect.distribution[affect.dominant_emotion]), 4),
        },
        "fused_distribution": fus_stats["distribution"],
        "uncertainty": {
            "predictive_entropy": round(float(uncertainty.predictive_entropy), 4),
            "top_two_margin": round(float(uncertainty.top_two_margin), 4),
            "cross_modal_disagreement": (
                round(float(uncertainty.cross_modal_disagreement), 4)
                if uncertainty.cross_modal_disagreement is not None
                else None
            ),
            "signal_quality": round(float(uncertainty.signal_quality), 4),
            "data_coverage": round(float(uncertainty.data_coverage), 4),
            "ensemble_variance": round(float(uncertainty.ensemble_variance), 4),
            "temporal_instability": round(float(uncertainty.temporal_instability), 4),
        },
        "clarity_gate": {
            "passed": bool(passed_clarity),
            "exclusion_reasons": list(excl_reasons),
            "checks": dict(clarity_checks),
        },
        "ours": _normalize_policy_view(res_ours),
        "emotion_only": _normalize_policy_view(res_emo_only),
        "ab_policy_diverged": bool(ab_diverged["any_field_diff"]),
        "ab_mode_diverged": bool(ab_diverged["mode_diff"]),
        "ab_integrity": {
            "shared_input_sha256": integrity["shared_input_sha256"],
            "ab_input_identical": integrity["ab_input_identical"],
            "input_mutated": bool(integrity["input_mutated"]),
        },
        "timing_ms": timing,
    }


def evaluate_sample_abc(
    entry: dict[str, Any],
    visual_detector: VisualEmotionDetector,
    audio_detector: AudioEmotionDetector,
    mae_predictor: MAEDFERPredictor,
    policy_ours: Any,
    policy_emo_only: EmotionOnlyPolicy,
    thresholds: Any,
    locked_context: Any,
) -> dict[str, Any]:
    mp4_path = Path(entry["mp4_path"])
    audio_path = Path(entry["audio_path"])
    locked_meta = entry["video_meta_locked"]
    idx_5 = list(locked_meta["frame_indices_5"])
    idx_16 = list(locked_meta["frame_indices_16"])

    # 1. Shared Audio + Text perception (ONCE per sample)
    t_aud0 = time.perf_counter()
    audio_rec, text_rec = audio_detector.analyze_audio(
        audio_path,
        source=PerceptionSource.OFFLINE_DATASET,
        language="zh",
    )
    audio_text_ms = round((time.perf_counter() - t_aud0) * 1000.0, 2)

    aud_dom = _top_label(audio_rec.mapped_scores) if audio_rec.available else None
    txt_dom = _top_label(text_rec.mapped_scores) if text_rec.available else None

    # 2. Decode video ONCE & assert exact frame count match with locked manifest
    all_frames, video_decode_ms = decode_all_video_frames(mp4_path)
    assert len(all_frames) == int(locked_meta["actual_decoded_frame_count"]), (
        f"Decoded frame count drift on {entry['sample_id']}: {len(all_frames)} vs {locked_meta['actual_decoded_frame_count']}"
    )
    frames_5 = [all_frames[i] for i in idx_5]
    frames_16 = [all_frames[i] for i in idx_16]

    # 3. Group A: YuNet on 5 frames + P0 HSEmotion 5f
    t_y5_0 = time.perf_counter()
    dets_5 = [detect_largest_face_yunet(visual_detector.detector, f) for f in frames_5]
    yunet_5f_ms = (time.perf_counter() - t_y5_0) * 1000.0

    a_status = "ok"
    a_error = None
    a_meta: dict[str, Any] = {}
    try:
        vis_a, a_meta = infer_hsemotion_from_detections(visual_detector, dets_5)
        if not vis_a.available:
            a_status = "no_face"
    except Exception as e:
        a_status = "model_error"
        a_error = f"{type(e).__name__}: {e}"
        vis_a = PerceptionRecord(
            modality=PerceptionModality.VISUAL,
            source=PerceptionSource.OFFLINE_DATASET,
            model_name="YuNet+HSEmotionONNX",
            model_version="enet_b0_8_best_afew",
            timestamp=time.time(),
            raw_scores={},
            mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
            signal_quality=0.0,
            available=False,
            missing_reason="HSEMOTION_5F_ERROR",
        )
        a_meta = {"preprocess_ms": 0.0, "model_forward_ms": 0.0, "valid_face_frames": 0, "total_frames": 5}

    timing_a = {
        "video_decode_ms": round(video_decode_ms, 3),
        "yunet_detect_crop_ms": round(yunet_5f_ms, 3),
        "preprocess_ms": a_meta["preprocess_ms"],
        "model_forward_ms": a_meta["model_forward_ms"],
        "total_offline_visual_ms": round(
            video_decode_ms + yunet_5f_ms + a_meta["preprocess_ms"] + a_meta["model_forward_ms"], 3
        ),
    }

    # 4. Shared 16-frame YuNet detection & crops for Groups B and C (executed ONCE!)
    t_y16_0 = time.perf_counter()
    dets_16 = [detect_largest_face_yunet(visual_detector.detector, f) for f in frames_16]
    yunet_16f_ms = (time.perf_counter() - t_y16_0) * 1000.0
    shared_16f_crops_sha256 = hash_face_crops(dets_16)

    valid_confs_16 = [float(d["confidence"]) for d in dets_16 if d["detected"]]
    missing_slots_16 = [i for i, d in enumerate(dets_16) if not d["detected"]]

    # 5. Group B: P0 HSEmotion on the EXACT 16 shared YuNet face crops
    b_status = "ok"
    b_error = None
    b_meta: dict[str, Any] = {}
    try:
        vis_b, b_meta = infer_hsemotion_from_detections(visual_detector, dets_16)
        if not vis_b.available:
            b_status = "no_face"
    except Exception as e:
        b_status = "model_error"
        b_error = f"{type(e).__name__}: {e}"
        vis_b = PerceptionRecord(
            modality=PerceptionModality.VISUAL,
            source=PerceptionSource.OFFLINE_DATASET,
            model_name="YuNet+HSEmotionONNX",
            model_version="enet_b0_8_best_afew",
            timestamp=time.time(),
            raw_scores={},
            mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
            signal_quality=0.0,
            available=False,
            missing_reason="HSEMOTION_16F_ERROR",
        )
        b_meta = {"preprocess_ms": 0.0, "model_forward_ms": 0.0, "valid_face_frames": 0, "total_frames": 16}

    timing_b = {
        "video_decode_ms": round(video_decode_ms, 3),
        "yunet_detect_crop_ms": round(yunet_16f_ms, 3),
        "preprocess_ms": b_meta["preprocess_ms"],
        "model_forward_ms": b_meta["model_forward_ms"],
        "total_offline_visual_ms": round(
            video_decode_ms + yunet_16f_ms + b_meta["preprocess_ms"] + b_meta["model_forward_ms"], 3
        ),
    }

    # 6. Group C: MAE-DFER (MPS fp32) on the EXACT SAME 16 shared YuNet face crops
    crops_or_none = [d["crop_bgr"] if d["detected"] else None for d in dets_16]
    filled_crops, miss_slots_c, fill_map_c = fill_missing_face_crops_nearest(crops_or_none)
    assert miss_slots_c == missing_slots_16

    c_status = "ok"
    c_error = None
    c_prep_ms = 0.0
    c_fwd_ms = 0.0
    if filled_crops is None:
        c_status = "no_face"
        vis_c = PerceptionRecord(
            modality=PerceptionModality.VISUAL,
            source=PerceptionSource.OFFLINE_DATASET,
            model_name="YuNet+MAE-DFER",
            model_version="dfew_fold1_mps_fp32",
            timestamp=time.time(),
            raw_scores={},
            mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
            signal_quality=0.0,
            available=False,
            missing_reason="NO_FACE_IN_16_FRAMES",
        )
    else:
        try:
            pred_c = mae_predictor.predict_from_bgr_crops(filled_crops)
            c_prep_ms = float(pred_c["preprocess_ms"])
            c_fwd_ms = float(pred_c["model_forward_ms"])
            # Exact same signal_quality aggregation formula as aggregate_visual_records
            weights_16 = [max(0.05, min(1.0, max(0.0, c))) for c in valid_confs_16]
            avg_sq_c = float(sum(weights_16) / len(weights_16))
            vis_c = PerceptionRecord(
                modality=PerceptionModality.VISUAL,
                source=PerceptionSource.OFFLINE_DATASET,
                model_name="YuNet+MAE-DFER",
                model_version="dfew_fold1_mps_fp32",
                timestamp=time.time(),
                raw_scores=pred_c["raw_scores"],
                mapped_scores=pred_c["mapped_scores"],
                signal_quality=avg_sq_c,
                available=True,
                latency_ms=c_prep_ms + c_fwd_ms,
            )
            if vis_b.available:
                assert abs(vis_c.signal_quality - vis_b.signal_quality) < 1e-9, (
                    f"B/C signal_quality drift: B={vis_b.signal_quality} vs C={vis_c.signal_quality}"
                )
        except Exception as e:
            c_status = "model_error"
            c_error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            vis_c = PerceptionRecord(
                modality=PerceptionModality.VISUAL,
                source=PerceptionSource.OFFLINE_DATASET,
                model_name="YuNet+MAE-DFER",
                model_version="dfew_fold1_mps_fp32",
                timestamp=time.time(),
                raw_scores={},
                mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
                signal_quality=0.0,
                available=False,
                missing_reason="MAE_DFER_INFERENCE_ERROR",
            )

    timing_c = {
        "video_decode_ms": round(video_decode_ms, 3),
        "yunet_detect_crop_ms": round(yunet_16f_ms, 3),
        "preprocess_ms": round(c_prep_ms, 3),
        "model_forward_ms": round(c_fwd_ms, 3),
        "total_offline_visual_ms": round(video_decode_ms + yunet_16f_ms + c_prep_ms + c_fwd_ms, 3),
    }

    res_a = run_group_fusion_and_policy(
        group_name="A_hsemotion_5f",
        visual_rec=vis_a,
        audio_rec=audio_rec,
        text_rec=text_rec,
        policy_ours=policy_ours,
        policy_emo_only=policy_emo_only,
        thresholds=thresholds,
        locked_context=locked_context,
        visual_status=a_status,
        visual_error=a_error,
        timing=timing_a,
        extra_visual_meta={
            "frame_indices": idx_5,
            "valid_face_frames": sum(1 for d in dets_5 if d["detected"]),
            "total_frames": len(idx_5),
            "missing_face_slots": [i for i, d in enumerate(dets_5) if not d["detected"]],
        },
    )
    res_b = run_group_fusion_and_policy(
        group_name="B_hsemotion_16f",
        visual_rec=vis_b,
        audio_rec=audio_rec,
        text_rec=text_rec,
        policy_ours=policy_ours,
        policy_emo_only=policy_emo_only,
        thresholds=thresholds,
        locked_context=locked_context,
        visual_status=b_status,
        visual_error=b_error,
        timing=timing_b,
        extra_visual_meta={
            "frame_indices": idx_16,
            "valid_face_frames": len(valid_confs_16),
            "total_frames": 16,
            "missing_face_slots": missing_slots_16,
            "shared_16f_crops_sha256": shared_16f_crops_sha256,
        },
    )
    res_c = run_group_fusion_and_policy(
        group_name="C_mae_dfer_16f",
        visual_rec=vis_c,
        audio_rec=audio_rec,
        text_rec=text_rec,
        policy_ours=policy_ours,
        policy_emo_only=policy_emo_only,
        thresholds=thresholds,
        locked_context=locked_context,
        visual_status=c_status,
        visual_error=c_error,
        timing=timing_c,
        extra_visual_meta={
            "frame_indices": idx_16,
            "valid_face_frames": len(valid_confs_16),
            "total_frames": 16,
            "missing_face_slots": missing_slots_16,
            "missing_face_fill_map": {str(k): v for k, v in fill_map_c.items()},
            "shared_16f_crops_sha256": shared_16f_crops_sha256,
        },
    )

    out_row: dict[str, Any] = {
        "cohort": entry["cohort"],
        "order_in_cohort": entry["order_in_cohort"],
        "sample_id": entry["sample_id"],
        "tag": entry["tag"],
        "blind_id": entry.get("blind_id"),
        "diagnostic_group": entry.get("diagnostic_group"),
        "rank": entry.get("rank"),
        "dialogue_session_id": entry["dialogue_session_id"],
        "speaker_key": entry["speaker_key"],
        "dataset_raw_label": entry["dataset_raw_label"],
        "dataset_ekman": entry["dataset_ekman"],
        "agreement_tier": entry["agreement_tier"],
        "annotator_vote_count": entry["annotator_vote_count"],
        "annotator_total": entry["annotator_total"],
        "annotator_vote_breakdown": entry["annotator_vote_breakdown"],
        "mp4_path": str(mp4_path),
        "audio_path": str(audio_path),
        "video_meta": locked_meta,
        "shared_multimodal": {
            "audio_available": bool(audio_rec.available),
            "audio_signal_quality": round(float(audio_rec.signal_quality), 4),
            "audio_dominant": aud_dom,
            "audio_distribution": {k: round(v, 4) for k, v in _record_to_ekman_dict(audio_rec).items()} if audio_rec.available else None,
            "text_available": bool(text_rec.available),
            "text_signal_quality": round(float(text_rec.signal_quality), 4),
            "text_dominant": txt_dom,
            "text_distribution": {k: round(v, 4) for k, v in _record_to_ekman_dict(text_rec).items()} if text_rec.available else None,
            "asr_transcript": str(getattr(text_rec, "transcript", "") or ""),
            "audio_text_latency_ms": audio_text_ms,
        },
        "shared_16f_crops_sha256": shared_16f_crops_sha256,
        "bc_signal_quality_identical": (
            (not vis_b.available and not vis_c.available)
            or (vis_b.available and vis_c.available and abs(vis_b.signal_quality - vis_c.signal_quality) < 1e-9)
        ),
        "groups": {
            "A": res_a,
            "B": res_b,
            "C": res_c,
        },
    }
    if "human_blind_review" in entry:
        out_row["human_blind_review"] = entry["human_blind_review"]
    return out_row


def verify_diagnostic_group_a_against_p0(diag_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify Group A on diagnostic_18 reproduces P0 RGB paired replay 18/18 identically."""
    p0_rows = [json.loads(l) for l in P0_PAIRED_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    p0_by_sid = {r["sample_id"]: r for r in p0_rows}

    vis_exact = 0
    fus_exact = 0
    ours_exact = 0
    eo_exact = 0
    max_vis_prob_diff = 0.0
    mismatches = []

    for row in diag_rows:
        sid = row["sample_id"]
        p0 = p0_by_sid[sid]["rgb_fixed"]
        ga = row["groups"]["A"]
        v_match = ga["visual_dominant"]["emotion"] == p0["visual_dominant"]["emotion"]
        f_match = ga["fused_dominant"]["emotion"] == p0["fused_dominant"]["emotion"]
        o_match = (
            ga["ours"]["mode"] == p0["ours"]["mode"]
            and ga["ours"]["support_action"] == p0["ours"]["support_action"]
        )
        e_match = (
            ga["emotion_only"]["mode"] == p0["emotion_only"]["mode"]
            and ga["emotion_only"]["support_action"] == p0["emotion_only"]["support_action"]
        )
        pdiff = abs(ga["visual_dominant"]["probability"] - p0["visual_dominant"]["probability"])
        max_vis_prob_diff = max(max_vis_prob_diff, pdiff)
        vis_exact += int(v_match)
        fus_exact += int(f_match)
        ours_exact += int(o_match)
        eo_exact += int(e_match)
        if not (v_match and f_match and o_match and e_match and pdiff <= 5e-4):
            mismatches.append({"sample_id": sid, "pdiff": pdiff, "v": v_match, "f": f_match, "o": o_match, "e": e_match})

    return {
        "n": len(diag_rows),
        "visual_dominant_exact_match": f"{vis_exact}/{len(diag_rows)}",
        "fused_dominant_exact_match": f"{fus_exact}/{len(diag_rows)}",
        "ours_policy_exact_match": f"{ours_exact}/{len(diag_rows)}",
        "emotion_only_policy_exact_match": f"{eo_exact}/{len(diag_rows)}",
        "max_visual_prob_diff_vs_p0": round(max_vis_prob_diff, 6),
        "all_18_exact_parity_with_p0": len(mismatches) == 0,
        "mismatches": mismatches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 5 A/B/C comparison on locked 53-sample manifest")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--config-snapshot", type=Path, default=DEFAULT_CONFIG_SNAPSHOT_PATH)
    parser.add_argument("--mae-ckpt", type=Path, default=DEFAULT_MAE_DFER_CKPT)
    args = parser.parse_args()

    t_run_start = time.perf_counter()

    # 1. Verify pre-locked manifest and frozen config snapshot checksums
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cfg = json.loads(args.config_snapshot.read_text(encoding="utf-8"))
    actual_manifest_sha = sha256_file(args.manifest)
    assert actual_manifest_sha == cfg["manifest_sha256"], "Manifest SHA-256 mismatch vs frozen config snapshot!"
    assert sha256_file(DEFAULT_YUNET_PATH) == cfg["weights_and_checksums_sha256"]["yunet_face_detector"]["sha256"]
    assert sha256_file(DEFAULT_HSEMOTION_PATH) == cfg["weights_and_checksums_sha256"]["hsemotion_p0_rgb_fixed"]["sha256"]
    assert sha256_file(args.mae_ckpt) == cfg["weights_and_checksums_sha256"]["mae_dfer_dfew_fold1"]["sha256"]
    assert sha256_file(DEFAULT_POLICY_CONFIG) == cfg["weights_and_checksums_sha256"]["policy_thresholds_config"]["sha256"]
    print("Pre-run integrity verified: manifest & all 4 weight/config SHA-256 checksums match frozen snapshot.")

    # 2. Initialize models & policies
    policy_cfg = load_policy_configuration(DEFAULT_POLICY_CONFIG)
    thresholds = policy_cfg.thresholds
    policy_ours = policy_cfg.build_policy()
    policy_emo_only = EmotionOnlyPolicy()
    locked_context = build_locked_controlled_context()
    assert sha256_of_obj(locked_context.history.to_dict()) == cfg["shared_multimodal_and_policy_controls"]["locked_history_sha256"]

    print("Initializing VisualEmotionDetector (P0 RGB fixed), AudioEmotionDetector, and MAE-DFER (MPS fp32)...")
    visual_detector = VisualEmotionDetector()
    audio_detector = AudioEmotionDetector()
    mae_predictor = MAEDFERPredictor(ckpt_path=args.mae_ckpt, device="mps", require_mps=True)
    mae_predictor.warmup(steps=2)
    print(f"MAE-DFER loaded on {mae_predictor.device_str} fp32 ({mae_predictor.total_params / 1e6:.2f}M params, "
          f"load={mae_predictor.load_time_ms} ms).")

    # 3. Run Cohort 1: diagnostic_18
    diag_entries = manifest["diagnostic_18"]
    print(f"\n=== Running Cohort 1: diagnostic_18 ({len(diag_entries)} samples) ===")
    diag_rows: list[dict[str, Any]] = []
    DIAG_OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(DIAG_OUT_JSONL, "w", encoding="utf-8") as f_out:
        for i, entry in enumerate(diag_entries, start=1):
            row = evaluate_sample_abc(
                entry, visual_detector, audio_detector, mae_predictor,
                policy_ours, policy_emo_only, thresholds, locked_context,
            )
            diag_rows.append(row)
            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            ga, gb, gc = row["groups"]["A"], row["groups"]["B"], row["groups"]["C"]
            print(
                f"  [{i:02d}/18] {entry['tag']} ({entry['blind_id']}) gt={entry['dataset_ekman']:8s} | "
                f"A={ga['visual_dominant']['emotion'] if ga['visual_dominant'] else 'ERR':8s}({ga['ours']['mode']:9s}) "
                f"B={gb['visual_dominant']['emotion'] if gb['visual_dominant'] else 'ERR':8s}({gb['ours']['mode']:9s}) "
                f"C={gc['visual_dominant']['emotion'] if gc['visual_dominant'] else 'ERR':8s}({gc['ours']['mode']:9s})",
                flush=True,
            )

    p0_parity = verify_diagnostic_group_a_against_p0(diag_rows)
    print("Diagnostic Group A vs P0 RGB parity:", json.dumps(p0_parity, indent=2))
    assert p0_parity["all_18_exact_parity_with_p0"], f"Group A drifted from P0 RGB baseline: {p0_parity}"

    # 4. Run Cohort 2: new_stratified_35
    new_entries = manifest["new_stratified_35"]
    print(f"\n=== Running Cohort 2: new_stratified_35 ({len(new_entries)} samples) ===")
    new_rows: list[dict[str, Any]] = []
    with open(NEW_OUT_JSONL, "w", encoding="utf-8") as f_out:
        for i, entry in enumerate(new_entries, start=1):
            row = evaluate_sample_abc(
                entry, visual_detector, audio_detector, mae_predictor,
                policy_ours, policy_emo_only, thresholds, locked_context,
            )
            new_rows.append(row)
            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            ga, gb, gc = row["groups"]["A"], row["groups"]["B"], row["groups"]["C"]
            print(
                f"  [{i:02d}/35] {entry['tag']} ({entry['annotator_vote_count']}/5) gt={entry['dataset_ekman']:8s} | "
                f"A={ga['visual_dominant']['emotion'] if ga['visual_dominant'] else 'ERR':8s}({ga['ours']['mode']:9s}) "
                f"B={gb['visual_dominant']['emotion'] if gb['visual_dominant'] else 'ERR':8s}({gb['ours']['mode']:9s}) "
                f"C={gc['visual_dominant']['emotion'] if gc['visual_dominant'] else 'ERR':8s}({gc['ours']['mode']:9s})",
                flush=True,
            )

    total_sec = round(time.perf_counter() - t_run_start, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)
    mps_alloc_mb = round(torch.mps.current_allocated_memory() / (1024 * 1024), 2) if torch.backends.mps.is_available() else 0.0
    mps_driver_mb = round(torch.mps.driver_allocated_memory() / (1024 * 1024), 2) if torch.backends.mps.is_available() else 0.0

    run_meta = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_sec": total_sec,
        "peak_rss_mb": peak_rss_mb,
        "mps_current_allocated_mb": mps_alloc_mb,
        "mps_driver_allocated_mb": mps_driver_mb,
        "mae_dfer_device": mae_predictor.device_str,
        "mae_dfer_load_time_ms": mae_predictor.load_time_ms,
        "diagnostic_group_a_p0_parity": p0_parity,
        "diagnostic_18_jsonl": str(DIAG_OUT_JSONL),
        "new_stratified_35_jsonl": str(NEW_OUT_JSONL),
        "all_53_bc_signal_quality_identical": all(r["bc_signal_quality_identical"] for r in diag_rows + new_rows),
        "all_53_ab_policy_input_identical": all(
            r["groups"][g]["ab_integrity"]["ab_input_identical"] and not r["groups"][g]["ab_integrity"]["input_mutated"]
            for r in diag_rows + new_rows
            for g in ("A", "B", "C")
        ),
    }
    RUN_META_JSON.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTask 5 offline comparison completed in {total_sec}s (peak RSS {peak_rss_mb} MB, MPS alloc {mps_alloc_mb} MB).")
    print(f"Metadata written to {RUN_META_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
