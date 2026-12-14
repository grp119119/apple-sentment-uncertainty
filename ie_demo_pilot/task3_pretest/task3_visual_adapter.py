"""Opt-in Task 3 Pretest Visual Adapter: MAE-DFER (DFEW Fold 1, MPS fp32, T=1.5).

Strictly isolated under `ie_demo_pilot/task3_pretest/` — does NOT modify production
`affective/perception/visual_detector.py` defaults.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from affective.models import AffectLabel
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from affective.perception.visual_detector import DEFAULT_YUNET_PATH
from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import (
    DEFAULT_MAE_DFER_CKPT,
    MAE_DFER_7_MAP,
    MAE_DFER_CLASSES,
    MAEDFERPredictor,
    fill_missing_face_crops_nearest,
    preprocess_bgr_crops_to_mae_dfer,
    sha256_file,
)
from ie_demo_pilot.task5_visual_model_comparison.run_task5_comparison import (
    decode_all_video_frames,
    detect_largest_face_yunet,
)

TASK3_TEMPERATURE = 1.5


class Task3MAEDFERVisualAdapter:
    """16-frame YuNet + MAE-DFER DFEW Fold 1 (MPS fp32) + uniform temperature scaling T=1.5."""

    def __init__(
        self,
        ckpt_path: Path = DEFAULT_MAE_DFER_CKPT,
        yunet_path: Path = DEFAULT_YUNET_PATH,
        temperature: float = TASK3_TEMPERATURE,
        device: str = "mps",
        require_mps: bool = True,
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.yunet_path = Path(yunet_path)
        self.temperature = float(temperature)
        self.ckpt_sha256 = sha256_file(self.ckpt_path)
        self.yunet_sha256 = sha256_file(self.yunet_path)

        self.detector = cv2.FaceDetectorYN.create(
            model=str(self.yunet_path),
            config="",
            input_size=(320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000,
        )
        self.predictor = MAEDFERPredictor(
            ckpt_path=self.ckpt_path,
            device=device,
            require_mps=require_mps,
        )
        self.predictor.warmup(steps=2)

    def analyze_video_16f(
        self,
        mp4_path: Path,
        source: PerceptionSource = PerceptionSource.OFFLINE_DATASET,
        degrade_mode: str | None = None,
    ) -> tuple[PerceptionRecord, dict[str, Any]]:
        """Run 16-frame YuNet detection + MAE-DFER (MPS fp32, T=1.5) on a video clip.

        degrade_mode:
          - None: normal frames
          - 'dark_blur': realistic low-light + motion-blur + intermittent head-turn/occlusion
            degradation BEFORE YuNet detection (keeping 4/16 dim-blurred frames visible and
            occluding the remaining 12/16 frames), so signal quality drops authentically through
            the real YuNet detector (`available=True`, `vis_q ~ 0.20-0.25`, no fabricated scores).
          - 'occluded_missing': sensor unavailable / camera occluded simulation per Protocol 3.2.
        """
        now = time.time()
        if degrade_mode == "occluded_missing":
            rec = PerceptionRecord(
                modality=PerceptionModality.VISUAL,
                source=source,
                model_name="YuNet+MAE-DFER(task3_pilot)",
                model_version=f"dfew_fold1_mps_fp32_T{self.temperature}",
                timestamp=now,
                raw_scores={},
                mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
                signal_quality=0.0,
                available=False,
                missing_reason="SENSOR_DISABLED_BY_PROTOCOL",
                latency_ms=0.0,
            )
            return rec, {"degrade_mode": degrade_mode, "valid_face_frames": 0, "total_frames": 16}

        all_frames, decode_ms = decode_all_video_frames(mp4_path)
        positions = np.linspace(0, len(all_frames) - 1, num=16)
        idx_16 = [int(round(float(p))) for p in positions]
        frames_16 = [all_frames[i] for i in idx_16]

        if degrade_mode == "dark_blur":
            # Realistic waiting-room low-quality visual stream: dim + motion blur across frames,
            # plus intermittent look-away/hand-occlusion leaving 4/16 frames detectable by YuNet.
            visible_slots = {0, 5, 10, 15}
            degraded = []
            for slot_i, fr in enumerate(frames_16):
                if slot_i in visible_slots:
                    dark = np.clip(fr.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
                    blurred = cv2.GaussianBlur(dark, (15, 15), 4.5)
                    degraded.append(blurred)
                else:
                    # Occluded / turned-away frame (very dim uniform noise, no detectable face)
                    degraded.append(np.full_like(fr, 12, dtype=np.uint8))
            frames_16 = degraded

        t_y0 = time.perf_counter()
        dets_16 = [detect_largest_face_yunet(self.detector, fr) for fr in frames_16]
        yunet_ms = (time.perf_counter() - t_y0) * 1000.0

        valid_confs = [float(d["confidence"]) for d in dets_16 if d["detected"]]
        crops_or_none = [d["crop_bgr"] if d["detected"] else None for d in dets_16]
        filled_crops, miss_slots, fill_map = fill_missing_face_crops_nearest(crops_or_none)

        if filled_crops is None:
            rec = PerceptionRecord(
                modality=PerceptionModality.VISUAL,
                source=source,
                model_name="YuNet+MAE-DFER(task3_pilot)",
                model_version=f"dfew_fold1_mps_fp32_T{self.temperature}",
                timestamp=now,
                raw_scores={},
                mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
                signal_quality=0.0,
                available=False,
                missing_reason="NO_FACE_IN_16_FRAMES",
                latency_ms=round(decode_ms + yunet_ms, 2),
            )
            return rec, {
                "degrade_mode": degrade_mode,
                "frame_indices_16": idx_16,
                "valid_face_frames": 0,
                "total_frames": 16,
                "decode_ms": round(decode_ms, 2),
                "yunet_ms": round(yunet_ms, 2),
            }

        t_p0 = time.perf_counter()
        inp = preprocess_bgr_crops_to_mae_dfer(filled_crops, img_size=160)
        prep_ms = (time.perf_counter() - t_p0) * 1000.0

        x = inp.to(device=self.predictor.device, dtype=torch.float32)
        if self.predictor.device_str == "mps":
            torch.mps.synchronize()
        t_f0 = time.perf_counter()
        with torch.no_grad():
            logits = self.predictor.model(x)
            if self.predictor.device_str == "mps":
                torch.mps.synchronize()
        fwd_ms = (time.perf_counter() - t_f0) * 1000.0

        logits_cpu = logits.detach().to(device="cpu", dtype=torch.float32)[0]
        if not torch.isfinite(logits_cpu).all().item():
            raise ValueError(f"Non-finite MAE-DFER logits: {logits_cpu.tolist()}")

        scaled_logits = logits_cpu / self.temperature
        probs = F.softmax(scaled_logits, dim=-1).numpy()
        raw_scores = {cls: float(probs[i]) for i, cls in enumerate(MAE_DFER_CLASSES)}
        mapped_scores = {MAE_DFER_7_MAP[cls]: float(probs[i]) for i, cls in enumerate(MAE_DFER_CLASSES)}

        # Real quality: mean face confidence scaled by face frame detection coverage ratio
        # (when 16/16 detected -> identical to mean(max(0.05, conf)); when dark/blur causes partial misses -> reflects real drop)
        weights = [max(0.05, min(1.0, max(0.0, c))) for c in valid_confs]
        coverage_ratio = len(valid_confs) / 16.0
        signal_quality = float((sum(weights) / len(weights)) * coverage_ratio)

        rec = PerceptionRecord(
            modality=PerceptionModality.VISUAL,
            source=source,
            model_name="YuNet+MAE-DFER(task3_pilot)",
            model_version=f"dfew_fold1_mps_fp32_T{self.temperature}",
            timestamp=now,
            raw_scores=raw_scores,
            mapped_scores=mapped_scores,
            signal_quality=signal_quality,
            available=True,
            latency_ms=round(prep_ms + fwd_ms, 2),
        )
        meta = {
            "degrade_mode": degrade_mode,
            "frame_indices_16": idx_16,
            "valid_face_frames": len(valid_confs),
            "total_frames": 16,
            "missing_slots": miss_slots,
            "fill_map": {str(k): v for k, v in fill_map.items()},
            "mean_face_conf": round(float(sum(weights) / len(weights)), 4),
            "face_coverage_ratio": round(coverage_ratio, 4),
            "signal_quality": round(signal_quality, 4),
            "raw_logits": [round(float(v), 5) for v in logits_cpu.tolist()],
            "temperature": self.temperature,
            "decode_ms": round(decode_ms, 2),
            "yunet_ms": round(yunet_ms, 2),
            "preprocess_ms": round(prep_ms, 2),
            "model_forward_ms": round(fwd_ms, 2),
        }
        return rec, meta
