"""Task 4 Standalone Read-Only Visual Pipeline Diagnostic & Blind Review Kit Builder.

Strict execution boundaries:
  - DOES NOT modify any production module (`affective/*`), fusion weights,
    policy thresholds (`config/policy_thresholds.json`), models, or existing logs.
  - Runs YuNet face detection ONCE on raw OpenCV BGR frames (locked).
  - Stage 1 (Primary): BGR vs RGB on the IDENTICAL tight YuNet face crop.
  - Stage 2 (Isolated): 0% tight vs +15% vs +20% padding on RGB ONLY.
  - Sample scope (18 total):
      * Task 2 excluded samples: Rank 1-16
      * Task 2 clear control:    Rank 17 (G00007_02_11_002)
      * Task 1 pilot control:    Task 1  (G00001_02_01_002)
  - Uncertainty audit (read-only):
      * Visual quality weight share & equal-weight counterfactual
      * Production ensemble_variance (structural 0.0) vs within-5-frame visual variance
      * Production temporal_instability (turn-level 0.0) vs within-clip adjacent-frame TV
  - Human blind review kit:
      * 18 anonymized 5-frame contact sheets + 18 audio-stripped muted MP4 videos
      * 2 independent reviewer CSV templates explicitly allowing "无法判断"
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.fusion import fuse_observation
from affective.models import AffectLabel
from affective.multimodal import ModalityEvidence, MultimodalObservation
from affective.perception.adapter import (
    HSEMOTION_8_MAP,
    build_observation_from_records,
    map_raw_scores_to_ekman,
    safe_fuse_records,
)
from affective.perception.audio_detector import AudioEmotionDetector
from affective.perception.contracts import (
    PerceptionModality,
    PerceptionRecord,
    PerceptionSource,
)
from affective.perception.stream_coordinator import aggregate_visual_records
from affective.perception.visual_detector import VisualEmotionDetector
from affective.uncertainty import (
    ensemble_variance,
    generalized_js_disagreement,
    normalized_entropy,
    top_two_margin,
    total_variation,
)
from ie_demo_pilot.run_emotiontalk_sample import _top_label, sample_uniform_video_frames
from ie_demo_pilot.run_real_sample_ab import DEFAULT_POLICY_CONFIG
from ie_demo_pilot.run_task2_clear_sample import (
    evaluate_clarity_criteria,
    get_git_commit_sha,
)


PILOT_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = PILOT_DIR / "outputs" / "visual_audit"
SCREENING_LOG_PATH = PILOT_DIR / "outputs" / "task2_screening_log.jsonl"
REPLAY_LOG_PATH = PILOT_DIR / "outputs" / "task2_excluded_ab_replay.jsonl"
RANK17_LOG_PATH = PILOT_DIR / "outputs" / "emotiontalk_G00007_02_11_002_log.json"
TASK1_LOG_PATH = PILOT_DIR / "outputs" / "emotiontalk_G00001_02_01_002_log.json"

HUM2EKMAN = {
    "angry": "anger",
    "happy": "joy",
    "neutral": "neutral",
    "sad": "sadness",
    "surprised": "surprise",
    "fearful": "fear",
    "disgusted": "disgust",
}


def _record_from_saved_dict(data: dict[str, Any]) -> PerceptionRecord:
    """Reconstruct a PerceptionRecord losslessly from a frozen full-log JSON dict."""
    mapped = {
        AffectLabel(k): float(v)
        for k, v in data.get("mapped_scores", {}).items()
    }
    return PerceptionRecord(
        modality=PerceptionModality(data["modality"]),
        source=PerceptionSource(data["source"]),
        model_name=str(data["model_name"]),
        model_version=str(data["model_version"]),
        timestamp=float(data["timestamp"]),
        raw_scores={str(k): float(v) for k, v in data.get("raw_scores", {}).items()},
        mapped_scores=mapped,
        signal_quality=float(data["signal_quality"]),
        available=bool(data["available"]),
        missing_reason=data.get("missing_reason"),
        transcript=data.get("transcript"),
        correlation_id=data.get("correlation_id"),
        latency_ms=float(data.get("latency_ms", 0.0)),
    )


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _expand_bbox(
    x: int,
    y: int,
    fw: int,
    fh: int,
    img_w: int,
    img_h: int,
    pad_ratio: float,
) -> tuple[int, int, int, int]:
    """Expand bbox symmetrically by pad_ratio on each side, safely clamped to image bounds."""
    dx = int(round(fw * pad_ratio))
    dy = int(round(fh * pad_ratio))
    x1 = max(0, x - dx)
    y1 = max(0, y - dy)
    x2 = min(img_w, x + fw + dx)
    y2 = min(img_h, y + fh + dy)
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


def _classify_crop(
    visual_detector: VisualEmotionDetector,
    crop_bgr: np.ndarray,
    convert_bgr_to_rgb: bool,
    confidence: float,
    bbox: tuple[int, int, int, int],
    timestamp: float,
) -> PerceptionRecord:
    """Run HSEmotion ONNX on an already-cropped face using either BGR (baseline) or RGB."""
    t0 = time.perf_counter()
    inp_img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB) if convert_bgr_to_rgb else crop_bgr
    # Reuse exact _preprocess_face math (resize 224 + /255 + ImageNet mean/std + CHW)
    inp = visual_detector._preprocess_face(inp_img)
    ort_out = visual_detector.ort_session.run(None, {"input": inp})[0][0]

    exp_vals = np.exp(ort_out - np.max(ort_out))
    probs = exp_vals / np.sum(exp_vals)

    raw_dict = {visual_detector.idx_to_class[i]: float(probs[i]) for i in range(len(probs))}
    bx, by, bw, bh = bbox
    raw_dict["_bbox_x"] = float(bx)
    raw_dict["_bbox_y"] = float(by)
    raw_dict["_bbox_w"] = float(bw)
    raw_dict["_bbox_h"] = float(bh)

    mapped_ekman = map_raw_scores_to_ekman(raw_dict, HSEMOTION_8_MAP)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return PerceptionRecord(
        modality=PerceptionModality.VISUAL,
        source=PerceptionSource.OFFLINE_DATASET,
        model_name="YuNet+HSEmotionONNX",
        model_version="enet_b0_8_best_afew",
        timestamp=timestamp,
        raw_scores=raw_dict,
        mapped_scores=mapped_ekman,
        signal_quality=min(1.0, max(0.0, confidence)),
        available=True,
        latency_ms=latency_ms,
    )


def _unavailable_visual_record(reason: str, timestamp: float) -> PerceptionRecord:
    return PerceptionRecord(
        modality=PerceptionModality.VISUAL,
        source=PerceptionSource.OFFLINE_DATASET,
        model_name="YuNet+HSEmotionONNX",
        model_version="enet_b0_8_best_afew",
        timestamp=timestamp,
        raw_scores={},
        mapped_scores={},
        signal_quality=0.0,
        available=False,
        missing_reason=reason,
    )


def _within_clip_visual_metrics(frame_records: list[PerceptionRecord]) -> dict[str, Any]:
    """Compute diagnostic within-5-frame visual variance and frame-to-frame TV."""
    valid = [r for r in frame_records if r.available and r.mapped_scores]
    if not valid:
        return {
            "valid_frames": 0,
            "frame_dominants": [],
            "dominant_agreement_ratio": 0.0,
            "unique_dominants": 0,
            "within_clip_ensemble_variance": 0.0,
            "adjacent_frame_tv_mean": 0.0,
            "adjacent_frame_tv_max": 0.0,
        }
    dists = [r.mapped_scores for r in valid]
    doms = [_top_label(d)["emotion"] for d in dists]
    top_cnt = Counter(doms).most_common(1)[0][1]

    # Use EXACT production ensemble_variance formula on the 5 frame distributions
    fake_ev = ModalityEvidence(
        modality=build_observation_from_records([valid[0]]).evidence[0].modality,
        available=True,
        quality=1.0,
        emotion_distribution=dists[0],
        prediction_samples=tuple(dists),
    )
    ev_var = ensemble_variance([fake_ev])

    adj_tvs = [total_variation(dists[i], dists[i + 1]) for i in range(len(dists) - 1)]
    return {
        "valid_frames": len(valid),
        "frame_dominants": doms,
        "dominant_agreement_ratio": round(top_cnt / len(valid), 4),
        "unique_dominants": len(set(doms)),
        "within_clip_ensemble_variance": round(float(ev_var), 4),
        "adjacent_frame_tv_mean": round(float(sum(adj_tvs) / len(adj_tvs)), 4) if adj_tvs else 0.0,
        "adjacent_frame_tv_max": round(float(max(adj_tvs)), 4) if adj_tvs else 0.0,
    }


def _equal_weight_fusion_diagnostic(
    visual_agg: PerceptionRecord,
    audio_rec: PerceptionRecord,
    text_rec: PerceptionRecord,
) -> dict[str, Any]:
    """Counterfactual read-only fusion setting equal quality (1/3 each) to isolate weight-scale effect."""
    obs = build_observation_from_records([visual_agg, audio_rec, text_rec])
    eq_evidences = []
    for ev in obs.evidence:
        if ev.available and ev.quality > 0 and ev.emotion_distribution is not None:
            eq_evidences.append(
                ModalityEvidence(
                    modality=ev.modality,
                    emotion_distribution=ev.emotion_distribution,
                    valence=ev.valence,
                    arousal=ev.arousal,
                    dominance=ev.dominance,
                    quality=1.0 / 3.0,
                    available=True,
                )
            )
        else:
            eq_evidences.append(ev)
    eq_res = fuse_observation(MultimodalObservation(evidence=tuple(eq_evidences)))
    dom = eq_res.affect.dominant_emotion
    return {
        "fused_dominant": {
            "emotion": dom.value,
            "probability": round(float(eq_res.affect.distribution[dom]), 4),
        },
        "predictive_entropy": round(float(eq_res.uncertainty.predictive_entropy), 4),
        "top_two_margin": round(float(eq_res.uncertainty.top_two_margin), 4),
        "cross_modal_disagreement": round(float(eq_res.uncertainty.cross_modal_disagreement or 0.0), 4),
    }


def _make_contact_sheet(
    frames_bgr: list[np.ndarray],
    frame_infos: list[dict[str, Any]],
    out_path: Path,
    blind: bool,
    header_lines: list[str] | None = None,
    tile_w: int = 270,
    tile_h: int = 480,
) -> None:
    """Render a 5-frame horizontal contact sheet (annotated or strictly blinded)."""
    tiles: list[np.ndarray] = []
    footer_h = 34 if blind else 96
    for idx, (frame, info) in enumerate(zip(frames_bgr, frame_infos), start=1):
        fh, fw = frame.shape[:2]
        scale_x = tile_w / float(fw)
        scale_y = tile_h / float(fh)
        tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        # Draw extra detected faces in yellow (annotated mode only)
        if not blind:
            for fobj in info.get("all_faces", []):
                if not fobj.get("is_selected"):
                    fx, fy, bw, bh = fobj["bbox"]
                    cv2.rectangle(
                        tile,
                        (int(fx * scale_x), int(fy * scale_y)),
                        (int((fx + bw) * scale_x), int((fy + bh) * scale_y)),
                        (0, 220, 255),
                        2,
                    )

        # Draw selected target face box
        sel = info.get("selected_bbox")
        if sel is not None:
            fx, fy, bw, bh = sel
            color = (230, 230, 230) if blind else (0, 255, 0)
            cv2.rectangle(
                tile,
                (int(fx * scale_x), int(fy * scale_y)),
                (int((fx + bw) * scale_x), int((fy + bh) * scale_y)),
                color,
                2,
            )

        # Footer strip
        canvas = np.full((tile_h + footer_h, tile_w, 3), 24, dtype=np.uint8)
        canvas[:tile_h, :] = tile

        ts = info["timestamp_sec"]
        fidx = info["frame_index"]
        nfaces = info["num_faces_detected"]
        if blind:
            cv2.putText(
                canvas,
                f"F{idx} | t={ts:.2f}s",
                (10, tile_h + 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
        else:
            bgr_d = info.get("bgr_tight_top")
            rgb_d = info.get("rgb_tight_top")
            bgr_s = f"{bgr_d['emotion']} {bgr_d['probability']:.2f}" if bgr_d else "N/A"
            rgb_s = f"{rgb_d['emotion']} {rgb_d['probability']:.2f}" if rgb_d else "N/A"
            iou_s = f"{info['iou_with_prev']:.2f}" if info.get("iou_with_prev") is not None else "-"
            cv2.putText(
                canvas,
                f"F{idx}(#{fidx}) t={ts:.2f}s faces={nfaces}",
                (6, tile_h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"q={info['yunet_conf']:.2f} IoU={iou_s} blur={info['laplacian_var']:.0f}",
                (6, tile_h + 41),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 210, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"BGR: {bgr_s}",
                (6, tile_h + 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (120, 180, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"RGB: {rgb_s}",
                (6, tile_h + 86),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (120, 255, 160),
                1,
                cv2.LINE_AA,
            )
        tiles.append(canvas)

    strip = np.hstack(tiles)
    if header_lines:
        header_h = 14 + 26 * len(header_lines)
        header = np.full((header_h, strip.shape[1], 3), 18, dtype=np.uint8)
        for i, line in enumerate(header_lines):
            cv2.putText(
                header,
                line,
                (12, 24 + 26 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60 if i == 0 else 0.52,
                (255, 255, 255) if i == 0 else (200, 235, 200),
                1,
                cv2.LINE_AA,
            )
        final_img = np.vstack([header, strip])
    else:
        final_img = strip

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), final_img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def _write_muted_mp4(src_mp4: Path, dst_mp4: Path) -> dict[str, Any]:
    """Create a pure video-only (zero audio track) MP4 preserving native resolution & FPS."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source video for muting: {src_mp4}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames: list[np.ndarray] = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frames.append(frame)
    finally:
        cap.release()

    used_codec = None
    for codec in ("avc1", "mp4v"):
        if dst_mp4.exists():
            dst_mp4.unlink()
        writer = cv2.VideoWriter(
            str(dst_mp4),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (width, height),
        )
        if writer.isOpened():
            for fr in frames:
                writer.write(fr)
            writer.release()
            if dst_mp4.exists() and dst_mp4.stat().st_size > 1000:
                vcap = cv2.VideoCapture(str(dst_mp4))
                vframes = int(vcap.get(cv2.CAP_PROP_FRAME_COUNT))
                vcap.release()
                if vframes > 0:
                    used_codec = codec
                    break
        else:
            writer.release()

    if used_codec is None:
        raise RuntimeError(f"Failed to write muted MP4 for {src_mp4}")

    return {
        "codec": used_codec,
        "frames_written": len(frames),
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "size_bytes": dst_mp4.stat().st_size,
        "has_audio_track": False,
    }


def _load_18_sample_specs() -> list[dict[str, Any]]:
    """Build the locked 18-sample registry (Rank 1-16 + Rank 17 + Task 1)."""
    screening_by_id: dict[str, dict[str, Any]] = {}
    with SCREENING_LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                screening_by_id[obj["sample_id"]] = obj

    specs: list[dict[str, Any]] = []

    # 1. Rank 1-16 (Task 2 excluded)
    with REPLAY_LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rp = json.loads(line)
            sid = rp["sample_id"]
            sc = screening_by_id[sid]
            specs.append(
                {
                    "tag": f"rank_{rp['rank']:02d}",
                    "group": "task2_excluded",
                    "rank": rp["rank"],
                    "sample_id": sid,
                    "human_label": sc["human_unanimous_emotion"],
                    "human_ekman": HUM2EKMAN[sc["human_unanimous_emotion"]],
                    "human_agreement": "5/5 unanimous",
                    "human_continuous_label": sc["human_continuous_label"],
                    "mp4_path": Path(rp["media_paths"]["mp4_path"]),
                    "m4a_path": Path(rp["media_paths"]["m4a_path"]),
                    "frozen_log_path": None,
                    "orig_screening_ref": sc,
                }
            )

    # 2. Rank 17 (Task 2 clear control)
    r17 = json.loads(RANK17_LOG_PATH.read_text(encoding="utf-8"))
    sc17 = screening_by_id[r17["sample_id"]]
    specs.append(
        {
            "tag": "rank_17",
            "group": "task2_clear_control",
            "rank": 17,
            "sample_id": r17["sample_id"],
            "human_label": sc17["human_unanimous_emotion"],
            "human_ekman": HUM2EKMAN[sc17["human_unanimous_emotion"]],
            "human_agreement": "5/5 unanimous",
            "human_continuous_label": sc17["human_continuous_label"],
            "mp4_path": Path(r17["input_files"]["extracted_video_mp4"]),
            "m4a_path": Path(r17["input_files"]["extracted_audio_m4a"]),
            "frozen_log_path": RANK17_LOG_PATH,
            "orig_screening_ref": sc17,
        }
    )

    # 3. Task 1 pilot control (G00001_02_01_002)
    t1 = json.loads(TASK1_LOG_PATH.read_text(encoding="utf-8"))
    raw_ann = t1["post_hoc_annotation_comparison"]["raw_human_annotation"]
    t1_hum = str(raw_ann["emotion_result"]).strip().lower()
    t1_mp4_candidates = [
        Path(t1["input_files"]["video_mp4"]),
        Path(
            "/Users/appleg/Library/CloudStorage/OneDrive-个人/ResearchData/EmotionTalk/pilot_sample/"
            "Multimodal/mp4/G00001/G00001_02/G00001_02_01/G00001_02_01_002.mp4"
        ),
        Path(
            "/Users/appleg/datasets/EmotionTalk/task2_extracted/"
            "Multimodal/mp4/G00001/G00001_02/G00001_02_01/G00001_02_01_002.mp4"
        ),
    ]
    t1_mp4 = next((p for p in t1_mp4_candidates if p.exists()), t1_mp4_candidates[0])
    t1_m4a_candidates = [
        Path(t1["input_files"]["audio_m4a"]),
        Path(
            "/Users/appleg/Library/CloudStorage/OneDrive-个人/ResearchData/EmotionTalk/pilot_sample/"
            "G00001_02_01_002.m4a"
        ),
    ]
    t1_m4a = next((p for p in t1_m4a_candidates if p.exists()), t1_m4a_candidates[0])
    specs.append(
        {
            "tag": "task1_pilot",
            "group": "task1_control",
            "rank": 0,
            "sample_id": t1["sample_id"],
            "human_label": t1_hum,
            "human_ekman": HUM2EKMAN[t1_hum],
            "human_agreement": "3/5 majority (neutral,angry,sad,neutral,neutral)",
            "human_continuous_label": raw_ann.get("Continuous label_result"),
            "mp4_path": t1_mp4,
            "m4a_path": t1_m4a,
            "frozen_log_path": TASK1_LOG_PATH,
            "orig_screening_ref": None,
            "task1_full_ref": t1,
        }
    )
    return specs


def run_visual_audit(
    output_root: Path = OUTPUT_ROOT,
    blind_seed: int = 202604,
    num_frames: int = 5,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    output_root.mkdir(parents=True, exist_ok=True)
    annotated_dir = output_root / "contact_sheets_annotated"
    blind_kit_dir = output_root / "blind_review_kit"
    blind_sheets_dir = blind_kit_dir / "contact_sheets_blind"
    blind_videos_dir = blind_kit_dir / "muted_videos_blind"
    for d in (annotated_dir, blind_sheets_dir, blind_videos_dir):
        d.mkdir(parents=True, exist_ok=True)

    git_sha = get_git_commit_sha()
    policy_cfg = load_policy_configuration(DEFAULT_POLICY_CONFIG)
    thresholds = policy_cfg.thresholds

    specs = _load_18_sample_specs()
    visual_detector = VisualEmotionDetector()
    audio_detector = AudioEmotionDetector()

    # Deterministic blind ID assignment (shuffled so reviewers cannot infer Rank 17 or Task 1)
    blind_order = list(range(len(specs)))
    rng = random.Random(blind_seed)
    rng.shuffle(blind_order)
    idx_to_blind_id = {spec_idx: f"B{pos:02d}" for pos, spec_idx in enumerate(blind_order, start=1)}

    audit_records: list[dict[str, Any]] = []
    blind_key_entries: list[dict[str, Any]] = []

    conditions = [
        ("bgr_tight", False, 0.0),    # Stage 1 baseline
        ("rgb_tight", True, 0.0),     # Stage 1 single-variable RGB fix
        ("rgb_pad15", True, 0.15),    # Stage 2 isolated padding (+15% on RGB)
        ("rgb_pad20", True, 0.20),    # Stage 2 isolated padding (+20% on RGB)
    ]

    for spec_idx, spec in enumerate(specs):
        sid = spec["sample_id"]
        tag = spec["tag"]
        blind_id = idx_to_blind_id[spec_idx]
        mp4_path: Path = spec["mp4_path"]
        m4a_path: Path = spec["m4a_path"]

        if not mp4_path.exists():
            raise FileNotFoundError(f"Missing MP4 for {sid}: {mp4_path}")

        # 1. Load or run audio + text (frozen for Rank 17 & Task 1; recomputed & verified for Rank 1-16)
        if spec["frozen_log_path"] is not None:
            frozen_log = json.loads(spec["frozen_log_path"].read_text(encoding="utf-8"))
            audio_rec = _record_from_saved_dict(frozen_log["audio_channel"]["record"])
            text_rec = _record_from_saved_dict(frozen_log["text_channel"]["record"])
            audio_source = f"frozen_log:{spec['frozen_log_path'].name}"
        else:
            if not m4a_path.exists():
                raise FileNotFoundError(f"Missing M4A for {sid}: {m4a_path}")
            audio_rec, text_rec = audio_detector.analyze_audio(
                m4a_path,
                source=PerceptionSource.OFFLINE_DATASET,
                language="zh",
            )
            audio_source = "recomputed_exact_from_extracted_m4a"

        # 2. Sample exact 5 frames on raw OpenCV BGR
        sampled_frames, video_meta = sample_uniform_video_frames(mp4_path, num_frames=num_frames)
        w = video_meta["width"]
        h = video_meta["height"]

        per_cond_frame_records: dict[str, list[PerceptionRecord]] = {name: [] for name, _, _ in conditions}
        frame_diagnostics: list[dict[str, Any]] = []
        raw_frames_bgr: list[np.ndarray] = []

        prev_bbox: tuple[int, int, int, int] | None = None

        for item in sampled_frames:
            frame_bgr: np.ndarray = item["frame"]
            raw_frames_bgr.append(frame_bgr)
            fh_img, fw_img = frame_bgr.shape[:2]
            now_ts = time.time()

            # LOCKED YuNet detection on raw BGR image
            visual_detector.detector.setInputSize((fw_img, fh_img))
            _, faces = visual_detector.detector.detect(frame_bgr)

            all_faces_info: list[dict[str, Any]] = []
            selected_idx: int | None = None
            selected_bbox: tuple[int, int, int, int] | None = None
            selected_conf: float = 0.0
            eye_tilt_deg: float | None = None

            if faces is not None and len(faces) > 0:
                max_area = -1.0
                for f_i, face in enumerate(faces):
                    fx, fy, bw, bh = [int(v) for v in face[:4]]
                    area = float(face[2] * face[3])
                    if area > max_area:
                        max_area = area
                        selected_idx = f_i
                    all_faces_info.append(
                        {
                            "face_idx": f_i,
                            "bbox": [fx, fy, bw, bh],
                            "area_px": round(area, 1),
                            "yunet_conf": round(float(face[14]), 4),
                            "is_selected": False,
                        }
                    )

                assert selected_idx is not None
                all_faces_info[selected_idx]["is_selected"] = True
                best_face = faces[selected_idx]
                x, y, bw, bh = [int(v) for v in best_face[:4]]
                x = max(0, x)
                y = max(0, y)
                bw = min(bw, fw_img - x)
                bh = min(bh, fh_img - y)
                selected_conf = float(best_face[14])

                # Eye roll/tilt from YuNet landmarks (right_eye=[4,5], left_eye=[6,7])
                re_x, re_y, le_x, le_y = [float(v) for v in best_face[4:8]]
                dx_eye = le_x - re_x
                dy_eye = le_y - re_y
                if abs(dx_eye) > 1e-3:
                    eye_tilt_deg = round(math.degrees(math.atan2(dy_eye, dx_eye)), 2)

                if bw > 10 and bh > 10:
                    selected_bbox = (x, y, bw, bh)

            # Frame geometry & tracking continuity
            iou_prev: float | None = None
            center_shift_px: float | None = None
            center_shift_ratio: float | None = None
            laplacian_var: float = 0.0
            face_area_pct: float = 0.0
            aspect_ratio: float | None = None

            if selected_bbox is not None:
                bx, by, bw, bh = selected_bbox
                face_area_pct = round(100.0 * (bw * bh) / float(fw_img * fh_img), 2)
                aspect_ratio = round(bw / float(bh), 3) if bh > 0 else None
                crop_gray = cv2.cvtColor(frame_bgr[by : by + bh, bx : bx + bw], cv2.COLOR_BGR2GRAY)
                laplacian_var = round(float(cv2.Laplacian(crop_gray, cv2.CV_64F).var()), 2)

                if prev_bbox is not None:
                    iou_prev = round(_bbox_iou(prev_bbox, selected_bbox), 4)
                    pcx, pcy = prev_bbox[0] + prev_bbox[2] / 2.0, prev_bbox[1] + prev_bbox[3] / 2.0
                    ccx, ccy = bx + bw / 2.0, by + bh / 2.0
                    shift = math.hypot(ccx - pcx, ccy - pcy)
                    center_shift_px = round(shift, 2)
                    center_shift_ratio = round(shift / max(1.0, float(bw)), 4)
                prev_bbox = selected_bbox

            # Run 4 isolated classification conditions on this frame's locked YuNet detection
            per_cond_frame_out: dict[str, Any] = {}
            for cname, use_rgb, pad_ratio in conditions:
                if selected_bbox is None:
                    reason = "NO_FACE_DETECTED" if (faces is None or len(faces) == 0) else "FACE_TOO_SMALL"
                    rec = _unavailable_visual_record(reason, now_ts)
                else:
                    bx, by, bw, bh = selected_bbox
                    if pad_ratio > 0.0:
                        cx, cy, cw, ch = _expand_bbox(bx, by, bw, bh, fw_img, fh_img, pad_ratio)
                    else:
                        cx, cy, cw, ch = bx, by, bw, bh
                    crop_bgr = frame_bgr[cy : cy + ch, cx : cx + cw]
                    rec = _classify_crop(
                        visual_detector=visual_detector,
                        crop_bgr=crop_bgr,
                        convert_bgr_to_rgb=use_rgb,
                        confidence=selected_conf,
                        bbox=(cx, cy, cw, ch),
                        timestamp=now_ts,
                    )
                per_cond_frame_records[cname].append(rec)
                per_cond_frame_out[cname] = {
                    "available": rec.available,
                    "dominant": _top_label(rec.mapped_scores),
                    "mapped_scores": {k.value: round(float(v), 4) for k, v in rec.mapped_scores.items()},
                    "raw_scores_8class": {
                        k: round(float(v), 4)
                        for k, v in rec.raw_scores.items()
                        if not k.startswith("_")
                    },
                }

            frame_diagnostics.append(
                {
                    "sample_index": item["sample_index"],
                    "frame_index": item["frame_index"],
                    "timestamp_sec": item["timestamp_sec"],
                    "num_faces_detected": len(all_faces_info),
                    "all_faces": all_faces_info,
                    "selected_bbox": list(selected_bbox) if selected_bbox is not None else None,
                    "yunet_conf": round(selected_conf, 4),
                    "face_area_pct": face_area_pct,
                    "bbox_aspect_ratio": aspect_ratio,
                    "eye_tilt_deg": eye_tilt_deg,
                    "laplacian_var": laplacian_var,
                    "iou_with_prev": iou_prev,
                    "center_shift_px": center_shift_px,
                    "center_shift_ratio": center_shift_ratio,
                    "bgr_tight_top": per_cond_frame_out["bgr_tight"]["dominant"],
                    "rgb_tight_top": per_cond_frame_out["rgb_tight"]["dominant"],
                    "conditions": per_cond_frame_out,
                }
            )

        # 3. Aggregate & Fuse each condition (read-only) + Uncertainty audit
        cond_summaries: dict[str, Any] = {}
        for cname, _, _ in conditions:
            f_recs = per_cond_frame_records[cname]
            v_agg = aggregate_visual_records(f_recs, source=PerceptionSource.OFFLINE_DATASET)
            fus = safe_fuse_records([v_agg, audio_rec, text_rec])
            passed, excl_reasons, checks = evaluate_clarity_criteria(
                visual_agg=v_agg,
                audio_rec=audio_rec,
                fusion_unc=fus.uncertainty,
                thresholds=thresholds,
            )
            vis_dom = _top_label(v_agg.mapped_scores)
            fus_dom = {
                "emotion": fus.affect.dominant_emotion.value,
                "probability": round(float(fus.affect.distribution[fus.affect.dominant_emotion]), 4),
            }
            q_v = float(v_agg.signal_quality)
            q_a = float(audio_rec.signal_quality)
            q_t = float(text_rec.signal_quality)
            q_sum = q_v + q_a + q_t

            cond_summaries[cname] = {
                "visual_dominant": vis_dom,
                "visual_mapped_scores": {k.value: round(float(v), 4) for k, v in v_agg.mapped_scores.items()},
                "visual_hit_human": bool(vis_dom and vis_dom["emotion"] == spec["human_ekman"]),
                "av_consistent": checks["av_dominant_consistent"],
                "passed_clarity_criteria": passed,
                "exclusion_reasons": excl_reasons,
                "fused_dominant": fus_dom,
                "fused_hit_human": bool(fus_dom["emotion"] == spec["human_ekman"]),
                "uncertainty_production": {
                    "predictive_entropy": round(float(fus.uncertainty.predictive_entropy), 4),
                    "top_two_margin": round(float(fus.uncertainty.top_two_margin), 4),
                    "cross_modal_disagreement": round(float(fus.uncertainty.cross_modal_disagreement or 0.0), 4),
                    "signal_quality": round(float(fus.uncertainty.signal_quality), 4),
                    "data_coverage": round(float(fus.uncertainty.data_coverage), 4),
                    "ensemble_variance": round(float(fus.uncertainty.ensemble_variance), 4),
                    "temporal_instability": round(float(fus.uncertainty.temporal_instability), 4),
                },
                "fusion_weights_actual": {
                    "visual_weight": round(q_v / q_sum, 4) if q_sum > 0 else 0.0,
                    "audio_weight": round(q_a / q_sum, 4) if q_sum > 0 else 0.0,
                    "text_weight": round(q_t / q_sum, 4) if q_sum > 0 else 0.0,
                },
                "equal_weight_counterfactual": _equal_weight_fusion_diagnostic(v_agg, audio_rec, text_rec),
                "within_clip_visual_dynamics": _within_clip_visual_metrics(f_recs),
            }

        # 4. Baseline Reproduction Integrity Check (bgr_tight must match frozen Task 2 / Task 1 logs!)
        bgr_s = cond_summaries["bgr_tight"]
        repro_check: dict[str, Any] = {}
        if spec["orig_screening_ref"] is not None:
            ref = spec["orig_screening_ref"]
            repro_check = {
                "reference": "task2_screening_log.jsonl",
                "visual_dominant_match": bgr_s["visual_dominant"]["emotion"] == ref["visual_dominant"]["emotion"],
                "visual_prob_abs_diff": round(
                    abs(bgr_s["visual_dominant"]["probability"] - ref["visual_dominant"]["probability"]), 5
                ),
                "audio_dominant_match": _top_label(audio_rec.mapped_scores)["emotion"] == ref["audio_dominant"]["emotion"],
                "entropy_abs_diff": round(
                    abs(bgr_s["uncertainty_production"]["predictive_entropy"] - ref["uncertainty"]["predictive_entropy"]),
                    5,
                ),
                "conflict_abs_diff": round(
                    abs(
                        bgr_s["uncertainty_production"]["cross_modal_disagreement"]
                        - ref["uncertainty"]["cross_modal_disagreement"]
                    ),
                    5,
                ),
            }
            repro_check["exact_match"] = bool(
                repro_check["visual_dominant_match"]
                and repro_check["audio_dominant_match"]
                and repro_check["visual_prob_abs_diff"] <= 2e-4
                and repro_check["entropy_abs_diff"] <= 2e-4
                and repro_check["conflict_abs_diff"] <= 2e-4
            )
        else:
            t1_ref = spec["task1_full_ref"]
            ref_v = t1_ref["video_channel"]["aggregated_dominant"]
            ref_u = t1_ref["fusion_output"]["uncertainty_profile"]
            repro_check = {
                "reference": "emotiontalk_G00001_02_01_002_log.json",
                "visual_dominant_match": bgr_s["visual_dominant"]["emotion"] == ref_v["emotion"],
                "visual_prob_abs_diff": round(
                    abs(bgr_s["visual_dominant"]["probability"] - ref_v["probability"]), 5
                ),
                "audio_dominant_match": True,
                "entropy_abs_diff": round(
                    abs(bgr_s["uncertainty_production"]["predictive_entropy"] - ref_u["predictive_entropy"]), 5
                ),
                "conflict_abs_diff": round(
                    abs(
                        bgr_s["uncertainty_production"]["cross_modal_disagreement"]
                        - ref_u["cross_modal_disagreement"]
                    ),
                    5,
                ),
            }
            repro_check["exact_match"] = bool(
                repro_check["visual_dominant_match"]
                and repro_check["visual_prob_abs_diff"] <= 2e-4
                and repro_check["entropy_abs_diff"] <= 2e-4
                and repro_check["conflict_abs_diff"] <= 2e-4
            )

        # 5. Generate Contact Sheets (Annotated + Blinded) & Muted Blind MP4 Video
        aud_dom = _top_label(audio_rec.mapped_scores)
        txt_dom = _top_label(text_rec.mapped_scores)
        header = [
            f"{tag.upper()} | {sid} | Human={spec['human_label']} ({spec['human_agreement']}, pol={spec['human_continuous_label']})",
            (
                f"Audio={aud_dom['emotion']}({aud_dom['probability']:.2f},q={audio_rec.signal_quality:.2f}) | "
                f"BGR={cond_summaries['bgr_tight']['visual_dominant']['emotion']}({cond_summaries['bgr_tight']['visual_dominant']['probability']:.2f}) -> "
                f"RGB={cond_summaries['rgb_tight']['visual_dominant']['emotion']}({cond_summaries['rgb_tight']['visual_dominant']['probability']:.2f}) | "
                f"Pad15={cond_summaries['rgb_pad15']['visual_dominant']['emotion']}({cond_summaries['rgb_pad15']['visual_dominant']['probability']:.2f}) | "
                f"Pad20={cond_summaries['rgb_pad20']['visual_dominant']['emotion']}({cond_summaries['rgb_pad20']['visual_dominant']['probability']:.2f})"
            ),
        ]
        annotated_sheet_path = annotated_dir / f"{tag}_{sid}.jpg"
        _make_contact_sheet(
            frames_bgr=raw_frames_bgr,
            frame_infos=frame_diagnostics,
            out_path=annotated_sheet_path,
            blind=False,
            header_lines=header,
        )

        blind_sheet_path = blind_sheets_dir / f"{blind_id}.jpg"
        _make_contact_sheet(
            frames_bgr=raw_frames_bgr,
            frame_infos=frame_diagnostics,
            out_path=blind_sheet_path,
            blind=True,
            header_lines=[f"Blind Sample ID: {blind_id}  (5 uniformly sampled frames, audio muted)"],
        )

        blind_video_path = blind_videos_dir / f"{blind_id}.mp4"
        muted_meta = _write_muted_mp4(mp4_path, blind_video_path)

        # Face tracking aggregate stats across 5 frames
        ious = [f["iou_with_prev"] for f in frame_diagnostics if f["iou_with_prev"] is not None]
        shifts = [f["center_shift_ratio"] for f in frame_diagnostics if f["center_shift_ratio"] is not None]
        nfaces_list = [f["num_faces_detected"] for f in frame_diagnostics]
        blurs = [f["laplacian_var"] for f in frame_diagnostics]

        record = {
            "tag": tag,
            "group": spec["group"],
            "rank": spec["rank"],
            "sample_id": sid,
            "blind_id": blind_id,
            "human_label": spec["human_label"],
            "human_ekman": spec["human_ekman"],
            "human_agreement": spec["human_agreement"],
            "human_continuous_label": spec["human_continuous_label"],
            "mp4_path": str(mp4_path),
            "audio_source": audio_source,
            "asr_transcript": text_rec.transcript,
            "audio_dominant": aud_dom,
            "audio_quality": round(float(audio_rec.signal_quality), 4),
            "text_dominant": txt_dom,
            "text_quality": round(float(text_rec.signal_quality), 4),
            "video_meta": video_meta,
            "face_tracking_summary": {
                "frames_with_face": sum(1 for f in frame_diagnostics if f["selected_bbox"] is not None),
                "min_faces_detected": min(nfaces_list),
                "max_faces_detected": max(nfaces_list),
                "any_multi_face_frame": any(n > 1 for n in nfaces_list),
                "min_adjacent_iou": round(min(ious), 4) if ious else None,
                "mean_adjacent_iou": round(sum(ious) / len(ious), 4) if ious else None,
                "max_center_shift_ratio": round(max(shifts), 4) if shifts else None,
                "min_laplacian_var": round(min(blurs), 2) if blurs else None,
                "mean_laplacian_var": round(sum(blurs) / len(blurs), 2) if blurs else None,
            },
            "baseline_reproduction_check": repro_check,
            "conditions": cond_summaries,
            "per_frame_diagnostics": frame_diagnostics,
            "artifacts": {
                "annotated_contact_sheet": str(annotated_sheet_path.relative_to(ROOT)),
                "blind_contact_sheet": str(blind_sheet_path.relative_to(ROOT)),
                "blind_muted_video": str(blind_video_path.relative_to(ROOT)),
                "muted_video_meta": muted_meta,
            },
        }
        audit_records.append(record)

        blind_key_entries.append(
            {
                "blind_id": blind_id,
                "tag": tag,
                "group": spec["group"],
                "rank": spec["rank"],
                "sample_id": sid,
                "human_label": spec["human_label"],
                "human_agreement": spec["human_agreement"],
                "human_continuous_label": spec["human_continuous_label"],
                "audio_dominant": aud_dom["emotion"],
                "bgr_tight_visual": cond_summaries["bgr_tight"]["visual_dominant"]["emotion"],
                "rgb_tight_visual": cond_summaries["rgb_tight"]["visual_dominant"]["emotion"],
                "rgb_pad15_visual": cond_summaries["rgb_pad15"]["visual_dominant"]["emotion"],
                "rgb_pad20_visual": cond_summaries["rgb_pad20"]["visual_dominant"]["emotion"],
            }
        )

        print(
            f"[{tag:11s}] {sid} ({blind_id}) hum={spec['human_label']:9s} | "
            f"faces={min(nfaces_list)}-{max(nfaces_list)} minIoU={record['face_tracking_summary']['min_adjacent_iou']} | "
            f"BGR={cond_summaries['bgr_tight']['visual_dominant']['emotion']:8s}({cond_summaries['bgr_tight']['visual_dominant']['probability']:.2f}) -> "
            f"RGB={cond_summaries['rgb_tight']['visual_dominant']['emotion']:8s}({cond_summaries['rgb_tight']['visual_dominant']['probability']:.2f}) | "
            f"P15={cond_summaries['rgb_pad15']['visual_dominant']['emotion']:8s} P20={cond_summaries['rgb_pad20']['visual_dominant']['emotion']:8s} | "
            f"repro={repro_check['exact_match']}",
            flush=True,
        )

    # 6. Write per-sample JSONL audit log
    audit_jsonl_path = output_root / "task4_visual_per_frame_audit.jsonl"
    with audit_jsonl_path.open("w", encoding="utf-8") as f:
        for rec in audit_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 7. Write blind review CSV templates for 2 independent reviewers (sorted B01..B18)
    blind_key_entries.sort(key=lambda x: x["blind_id"])
    key_path = output_root / "blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json"
    key_path.write_text(
        json.dumps(
            {
                "warning": "DO NOT OPEN BEFORE BOTH INDEPENDENT REVIEWERS FINISH BLIND REVIEW.",
                "blind_seed": blind_seed,
                "total_samples": len(blind_key_entries),
                "mapping": blind_key_entries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    csv_headers = [
        "blind_id",
        "contact_sheet_file",
        "muted_video_file",
        "target_face_ok",
        "visual_quality_issue",
        "emotion_from_5frames",
        "emotion_from_muted_video",
        "confidence_1_to_5",
        "notes",
    ]
    for rev_idx in (1, 2):
        csv_path = blind_kit_dir / f"reviewer_{rev_idx}_blind_sheet.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as cf:
            writer = csv.writer(cf)
            writer.writerow(csv_headers)
            for item in blind_key_entries:
                bid = item["blind_id"]
                writer.writerow(
                    [
                        bid,
                        f"contact_sheets_blind/{bid}.jpg",
                        f"muted_videos_blind/{bid}.mp4",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                    ]
                )

    readme_text = """# Task 4 独立人工视觉盲审指南（两名独立审核者）

## 盲审原则
1. **切勿提前打开**上级目录中的 `blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json`（含原始样本号、人工标签与模型预测）。
2. 两名审核者**独立完成**，分别填写 `reviewer_1_blind_sheet.csv` 与 `reviewer_2_blind_sheet.csv`，完成后再交叉比对一致性（Cohen's κ / 原始一致率）。
3. 全部 18 条静音视频均已剥离音轨，**请仅依据视觉信息作答**。

## 逐条审查步骤（每条建议按顺序完成）
1. 先打开 `contact_sheets_blind/Bxx.jpg`（5 张均匀抽样帧，白框标出系统实际裁剪的目标人脸）：
   - `target_face_ok`：`是` / `切到旁人` / `多人选错` / `无人脸` / `无法判断`
   - `visual_quality_issue`：`正常` / `模糊` / `闭眼` / `大侧脸` / `遮挡` / `裁剪切掉眉眼嘴` / `其他`
   - `emotion_from_5frames`（仅看静态 5 帧）：`anger` / `disgust` / `fear` / `joy` / `sadness` / `surprise` / `neutral` / **`无法判断`**
2. 再播放 `muted_videos_blind/Bxx.mp4`（完整静音视频）：
   - `emotion_from_muted_video`（看完静音动态视频）：`anger` / `disgust` / `fear` / `joy` / `sadness` / `surprise` / `neutral` / **`无法判断`**
3. 填写 `confidence_1_to_5`（1=极不确定，5=非常确定）及简短 `notes`（例如“嘴一直在说话但看不出生气”“只看图看不出来，看视频微表情明显生气”）。

> **特别提醒**：如果纯看视觉确实无法区分情绪（例如说话口型干扰或缺乏明显面部表情），**请直接填写 `无法判断`**，不要硬猜！`无法判断` 本身就是区分“模型偏差”与“真实视觉歧义/标签粒度差异”的关键科学证据。
"""
    (blind_kit_dir / "README_FOR_REVIEWERS.md").write_text(readme_text, encoding="utf-8")

    # 8. Aggregate Summary Statistics
    def _summarize_subset(subset: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(subset)}
        for cname, _, _ in conditions:
            v_hits = sum(1 for r in subset if r["conditions"][cname]["visual_hit_human"])
            f_hits = sum(1 for r in subset if r["conditions"][cname]["fused_hit_human"])
            av_ok = sum(1 for r in subset if r["conditions"][cname]["av_consistent"])
            clr_ok = sum(1 for r in subset if r["conditions"][cname]["passed_clarity_criteria"])
            ents = [r["conditions"][cname]["uncertainty_production"]["predictive_entropy"] for r in subset]
            mars = [r["conditions"][cname]["uncertainty_production"]["top_two_margin"] for r in subset]
            cnfs = [r["conditions"][cname]["uncertainty_production"]["cross_modal_disagreement"] for r in subset]
            v_dist = Counter(r["conditions"][cname]["visual_dominant"]["emotion"] for r in subset)
            w_ev = [r["conditions"][cname]["within_clip_visual_dynamics"]["within_clip_ensemble_variance"] for r in subset]
            w_tv = [r["conditions"][cname]["within_clip_visual_dynamics"]["adjacent_frame_tv_mean"] for r in subset]
            out[cname] = {
                "visual_hit_human": f"{v_hits}/{len(subset)}",
                "fused_hit_human": f"{f_hits}/{len(subset)}",
                "av_consistent": f"{av_ok}/{len(subset)}",
                "passed_clarity_criteria": f"{clr_ok}/{len(subset)}",
                "mean_entropy": round(sum(ents) / len(ents), 4) if ents else 0.0,
                "mean_margin": round(sum(mars) / len(mars), 4) if mars else 0.0,
                "mean_conflict": round(sum(cnfs) / len(cnfs), 4) if cnfs else 0.0,
                "mean_within_clip_ensemble_variance": round(sum(w_ev) / len(w_ev), 4) if w_ev else 0.0,
                "mean_adjacent_frame_tv": round(sum(w_tv) / len(w_tv), 4) if w_tv else 0.0,
                "visual_dominant_counts": dict(sorted(v_dist.items())),
            }
        return out

    excl16 = [r for r in audit_records if r["group"] == "task2_excluded"]
    angry8 = [r for r in excl16 if r["human_label"] == "angry"]
    happy5 = [r for r in audit_records if r["group"].startswith("task2") and r["human_label"] == "happy"]
    neutral2 = [r for r in excl16 if r["human_label"] == "neutral"]

    summary = {
        "experiment": "Task 4 Visual Pipeline Read-Only Diagnostic Audit",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": git_sha,
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "production_code_modified": False,
        "thresholds_modified": False,
        "fusion_weights_modified": False,
        "models_replaced": False,
        "total_samples": len(audit_records),
        "baseline_reproduction_all_exact": all(
            r["baseline_reproduction_check"]["exact_match"] for r in audit_records
        ),
        "any_multi_face_across_all_18": any(
            r["face_tracking_summary"]["any_multi_face_frame"] for r in audit_records
        ),
        "subsets": {
            "all_18": _summarize_subset(audit_records),
            "task2_excluded_16": _summarize_subset(excl16),
            "task2_angry_8": _summarize_subset(angry8),
            "task2_happy_5": _summarize_subset(happy5),
            "task2_neutral_2": _summarize_subset(neutral2),
        },
        "controls": {
            "rank_17_G00007_02_11_002": next(r["conditions"] for r in audit_records if r["tag"] == "rank_17"),
            "task1_G00001_02_01_002": next(r["conditions"] for r in audit_records if r["tag"] == "task1_pilot"),
        },
    }

    summary_path = output_root / "task4_visual_audit_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 4 standalone read-only visual diagnostic audit.")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--blind-seed", type=int, default=202604)
    args = parser.parse_args()
    summary = run_visual_audit(output_root=args.output_root, blind_seed=args.blind_seed)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary["subsets"], ensure_ascii=False, indent=2))
    print(f"baseline_reproduction_all_exact={summary['baseline_reproduction_all_exact']}")
    print(f"any_multi_face_across_all_18={summary['any_multi_face_across_all_18']}")
    print(f"runtime_sec={summary['runtime_sec']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
