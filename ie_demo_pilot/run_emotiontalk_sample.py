"""Single-sample real multimodal ingestion for EmotionTalk (ID: G00001_02_01_002).

Strictly executes perception + fusion without touching Policy, GUI, thresholds,
or feeding human annotation labels into any model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.models import AffectLabel
from affective.perception.adapter import safe_fuse_records
from affective.perception.audio_detector import AudioEmotionDetector
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from affective.perception.stream_coordinator import aggregate_visual_records
from affective.perception.visual_detector import VisualEmotionDetector


DEFAULT_SAMPLE_ID = "G00001_02_01_002"
DEFAULT_VIDEO_PATH = Path(
    "~/datasets/EmotionTalk/pilot_sample/Multimodal/mp4/G00001/G00001_02/G00001_02_01/G00001_02_01_002.mp4"
)
DEFAULT_AUDIO_PATH = Path("~/datasets/EmotionTalk/pilot_sample/G00001_02_01_002.m4a")
DEFAULT_ANNOTATION_PATH = Path(
    "~/datasets/EmotionTalk/pilot_sample/Multimodal/json/G00001/G00001_02/G00001_02_01/G00001_02_01_002.json"
)
DEFAULT_OUTPUT_JSON = Path(__file__).resolve().parent / "outputs" / "emotiontalk_G00001_02_01_002_log.json"


def _top_label(mapped_scores: dict[AffectLabel, float] | dict[str, float]) -> dict[str, Any] | None:
    if not mapped_scores:
        return None
    best_k, best_v = max(mapped_scores.items(), key=lambda kv: float(kv[1]))
    label = best_k.value if isinstance(best_k, AffectLabel) else str(best_k)
    return {"emotion": label, "probability": round(float(best_v), 4)}


def sample_uniform_video_frames(
    video_path: Path,
    num_frames: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sequentially read MP4 and pick `num_frames` uniformly spaced frames with exact timestamps."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    reported_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    all_frames: list[tuple[int, float, np.ndarray]] = []
    idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if pos_ms <= 0.0 and reported_fps > 0.0:
                ts_sec = idx / reported_fps
            else:
                ts_sec = pos_ms / 1000.0
            all_frames.append((idx, ts_sec, frame))
            idx += 1
    finally:
        cap.release()

    actual_frame_count = len(all_frames)
    duration_sec = (
        actual_frame_count / reported_fps
        if reported_fps > 0.0 and actual_frame_count > 0
        else (all_frames[-1][1] if all_frames else 0.0)
    )
    meta = {
        "reported_fps": round(reported_fps, 4),
        "reported_frame_count": reported_frame_count,
        "actual_decoded_frame_count": actual_frame_count,
        "width": width,
        "height": height,
        "estimated_duration_sec": round(duration_sec, 4),
        "requested_sample_count": num_frames,
    }
    if actual_frame_count == 0:
        raise RuntimeError(f"Video decoded 0 frames: {video_path}")

    sample_positions = np.linspace(0, actual_frame_count - 1, num=min(num_frames, actual_frame_count))
    picked_indices = [int(round(pos)) for pos in sample_positions]

    sampled: list[dict[str, Any]] = []
    for sample_order, f_idx in enumerate(picked_indices, start=1):
        frame_idx, ts_sec, frame_img = all_frames[f_idx]
        sampled.append(
            {
                "sample_index": sample_order,
                "frame_index": frame_idx,
                "timestamp_sec": round(ts_sec, 4),
                "frame": frame_img,
            }
        )
    return sampled, meta


def run_single_sample(
    sample_id: str = DEFAULT_SAMPLE_ID,
    video_path: Path = DEFAULT_VIDEO_PATH,
    audio_path: Path = DEFAULT_AUDIO_PATH,
    annotation_path: Path = DEFAULT_ANNOTATION_PATH,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    num_frames: int = 5,
) -> dict[str, Any]:
    v_path = video_path.expanduser().resolve()
    a_path = audio_path.expanduser().resolve()
    ann_path = annotation_path.expanduser().resolve()

    run_start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    errors: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # 1. 音频通道：直接传入 M4A，使用 AudioEmotionDetector.analyze_audio()
    # ------------------------------------------------------------------
    audio_rec: PerceptionRecord | None = None
    text_rec: PerceptionRecord | None = None
    audio_start = time.perf_counter()
    try:
        audio_detector = AudioEmotionDetector()
        audio_rec, text_rec = audio_detector.analyze_audio(
            a_path,
            source=PerceptionSource.OFFLINE_DATASET,
            language="zh",
        )
    except Exception as exc:
        errors.append({"stage": "audio", "error": f"{type(exc).__name__}: {exc}"})
        now = time.time()
        audio_rec = PerceptionRecord(
            modality=PerceptionModality.AUDIO,
            source=PerceptionSource.OFFLINE_DATASET,
            model_name="iic/emotion2vec_plus_base",
            model_version="plus_base",
            timestamp=now,
            raw_scores={},
            mapped_scores={},
            signal_quality=0.0,
            available=False,
            missing_reason=f"AUDIO_EXCEPTION: {type(exc).__name__}: {exc}",
        )
        text_rec = PerceptionRecord(
            modality=PerceptionModality.TEXT,
            source=PerceptionSource.ASR,
            model_name="iic/SenseVoiceSmall+zh_lexicon_v1",
            model_version="small",
            timestamp=now,
            raw_scores={},
            mapped_scores={},
            signal_quality=0.0,
            available=False,
            missing_reason=f"AUDIO_EXCEPTION: {type(exc).__name__}: {exc}",
            transcript="",
        )
    audio_elapsed_ms = (time.perf_counter() - audio_start) * 1000.0

    # ------------------------------------------------------------------
    # 2. 视频通道：均匀抽 5 帧 -> VisualEmotionDetector -> aggregate_visual_records
    # ------------------------------------------------------------------
    video_meta: dict[str, Any] = {}
    frame_logs: list[dict[str, Any]] = []
    frame_records: list[PerceptionRecord] = []
    visual_agg_rec: PerceptionRecord | None = None
    video_start = time.perf_counter()
    try:
        sampled_frames, video_meta = sample_uniform_video_frames(v_path, num_frames=num_frames)
        visual_detector = VisualEmotionDetector()
        for item in sampled_frames:
            rec = visual_detector.analyze_image(
                item["frame"],
                source=PerceptionSource.OFFLINE_DATASET,
            )
            frame_records.append(rec)
            frame_logs.append(
                {
                    "sample_index": item["sample_index"],
                    "frame_index": item["frame_index"],
                    "timestamp_sec": item["timestamp_sec"],
                    "source": rec.source.value,
                    "available": rec.available,
                    "missing_reason": rec.missing_reason,
                    "signal_quality": round(rec.signal_quality, 4),
                    "latency_ms": round(rec.latency_ms, 2),
                    "dominant_emotion": _top_label(rec.mapped_scores),
                    "mapped_scores": {k.value: round(v, 4) for k, v in rec.mapped_scores.items()},
                    "raw_scores": {k: round(float(v), 4) for k, v in rec.raw_scores.items()},
                }
            )
        visual_agg_rec = aggregate_visual_records(
            frame_records,
            source=PerceptionSource.OFFLINE_DATASET,
        )
    except Exception as exc:
        errors.append({"stage": "video", "error": f"{type(exc).__name__}: {exc}"})
        visual_agg_rec = PerceptionRecord(
            modality=PerceptionModality.VISUAL,
            source=PerceptionSource.OFFLINE_DATASET,
            model_name="yunet+hsemotion_windowed",
            model_version="1.0",
            timestamp=time.time(),
            raw_scores={"valid_frames": 0.0},
            mapped_scores={},
            signal_quality=0.0,
            available=False,
            missing_reason=f"VIDEO_EXCEPTION: {type(exc).__name__}: {exc}",
        )
    video_elapsed_ms = (time.perf_counter() - video_start) * 1000.0

    # ------------------------------------------------------------------
    # 3. 多模态融合：safe_fuse_records([visual, audio, text])
    # ------------------------------------------------------------------
    fusion_start = time.perf_counter()
    fusion_result = safe_fuse_records([visual_agg_rec, audio_rec, text_rec])
    fusion_elapsed_ms = (time.perf_counter() - fusion_start) * 1000.0
    inference_finished_utc = datetime.now(timezone.utc).isoformat()
    total_inference_ms = (time.perf_counter() - run_start) * 1000.0

    # ------------------------------------------------------------------
    # 4. 推理完成后再读取人工 JSON 标注，仅作事后比对（严禁传入模型）
    # ------------------------------------------------------------------
    annotation_loaded_utc: str | None = None
    raw_annotation: Any = None
    try:
        raw_annotation = json.loads(ann_path.read_text(encoding="utf-8"))
        annotation_loaded_utc = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        errors.append({"stage": "post_hoc_annotation_read", "error": f"{type(exc).__name__}: {exc}"})

    missing_or_anomalies: list[dict[str, Any]] = list(errors)
    if not visual_agg_rec.available:
        missing_or_anomalies.append(
            {"stage": "visual_aggregated", "missing_reason": visual_agg_rec.missing_reason}
        )
    for fl in frame_logs:
        if not fl["available"]:
            missing_or_anomalies.append(
                {
                    "stage": f"visual_frame_{fl['sample_index']}",
                    "frame_index": fl["frame_index"],
                    "timestamp_sec": fl["timestamp_sec"],
                    "missing_reason": fl["missing_reason"],
                }
            )
    if not audio_rec.available:
        missing_or_anomalies.append({"stage": "audio", "missing_reason": audio_rec.missing_reason})
    if not text_rec.available:
        missing_or_anomalies.append({"stage": "text", "missing_reason": text_rec.missing_reason})

    result: dict[str, Any] = {
        "experiment_id": "iedenmo_emotiontalk_single_sample_v1",
        "sample_id": sample_id,
        "started_utc": started_utc,
        "inference_finished_utc": inference_finished_utc,
        "input_files": {
            "video_mp4": str(v_path),
            "audio_m4a": str(a_path),
            "annotation_json_post_hoc_only": str(ann_path),
        },
        "runtime_ms": {
            "audio_and_asr_ms": round(audio_elapsed_ms, 2),
            "video_5frames_and_agg_ms": round(video_elapsed_ms, 2),
            "fusion_ms": round(fusion_elapsed_ms, 2),
            "total_inference_ms": round(total_inference_ms, 2),
        },
        "video_channel": {
            "metadata": video_meta,
            "sampled_timestamps_sec": [f["timestamp_sec"] for f in frame_logs],
            "valid_frame_count": sum(1 for r in frame_records if r.available),
            "total_sampled_frames": len(frame_logs),
            "per_frame_results": frame_logs,
            "aggregated_record": visual_agg_rec.to_dict(),
            "aggregated_dominant": _top_label(visual_agg_rec.mapped_scores),
        },
        "audio_channel": {
            "record": audio_rec.to_dict(),
            "dominant_emotion": _top_label(audio_rec.mapped_scores),
        },
        "text_channel": {
            "record": text_rec.to_dict(),
            "asr_transcript": text_rec.transcript,
            "dominant_emotion": _top_label(text_rec.mapped_scores),
        },
        "signal_qualities": {
            "visual_aggregated": round(visual_agg_rec.signal_quality, 4),
            "audio": round(audio_rec.signal_quality, 4),
            "text": round(text_rec.signal_quality, 4),
            "fused_overall": round(fusion_result.uncertainty.signal_quality, 4),
        },
        "fusion_output": {
            "affect_estimate": fusion_result.affect.to_dict(),
            "uncertainty_profile": fusion_result.uncertainty.to_dict(),
            "fusion_notes": list(fusion_result.notes),
        },
        "anomalies_and_missing_reasons": missing_or_anomalies,
        "post_hoc_annotation_comparison": {
            "annotation_used_as_model_input": False,
            "annotation_loaded_after_inference_utc": annotation_loaded_utc,
            "predicted_summary": {
                "visual_dominant": _top_label(visual_agg_rec.mapped_scores),
                "audio_dominant": _top_label(audio_rec.mapped_scores),
                "text_dominant": _top_label(text_rec.mapped_scores),
                "fused_dominant": {
                    "emotion": fusion_result.affect.dominant_emotion.value,
                    "probability": round(
                        float(fusion_result.affect.distribution[fusion_result.affect.dominant_emotion]),
                        4,
                    ),
                },
                "asr_transcript": text_rec.transcript,
            },
            "raw_human_annotation": raw_annotation,
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run single EmotionTalk real sample through perception + fusion.")
    parser.add_argument("--sample-id", default=DEFAULT_SAMPLE_ID)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO_PATH)
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO_PATH)
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--num-frames", type=int, default=5)
    args = parser.parse_args()

    res = run_single_sample(
        sample_id=args.sample_id,
        video_path=args.video,
        audio_path=args.audio,
        annotation_path=args.annotation,
        output_json=args.output,
        num_frames=args.num_frames,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
