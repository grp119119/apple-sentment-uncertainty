"""Session-local YuNet crops and the frozen 16-slot MAE-DFER recipe."""
from collections import deque
from pathlib import Path
import threading
import time

from affective.models import AffectLabel
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource

YUNET = Path(__file__).resolve().parents[2] / "models/visual/face_detection_yunet_2023mar.onnx"


def missing_visual(reason):
    return PerceptionRecord(PerceptionModality.VISUAL, PerceptionSource.CAMERA,
                            "YuNet+MAE-DFER", "dfew_fold1", time.time(), {},
                            {k: 1/7 for k in AffectLabel}, 0., False, reason)


class VisualWindow:
    def __init__(self, camera_index=None, device="auto", *, enabled=True, predictor=None,
                 clock=time.monotonic):
        self.enabled = enabled
        self.indices = [camera_index] if camera_index is not None else [1, 0, 2]
        self.device = device
        self.predictor = predictor
        self.clock = clock
        self.lock = threading.Lock()
        # Cover the longest utterance plus endpoint detection and scheduling slack.
        self.frames = deque(maxlen=320)
        self.absent_since = None
        self.status = "waiting" if enabled else "disabled"
        self.thread = None
        self.stop_event = threading.Event()
        self.last_valid = 0

    def warmup(self):
        if not self.enabled:
            return
        try:
            if self.predictor is None:
                from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import (
                    DEFAULT_MAE_DFER_CKPT, MAEDFERPredictor)
                device = "mps" if self.device == "auto" else self.device
                self.predictor = MAEDFERPredictor(ckpt_path=DEFAULT_MAE_DFER_CKPT,
                                                 device=device, require_mps=False)
            self.predictor.warmup(steps=2)
        except Exception as exc:
            self.enabled = False
            self.status = "model_error:" + type(exc).__name__

    def start(self):
        if self.enabled and not self.thread:
            self.stop_event.clear()
            self.status = "opening"
            self.thread = threading.Thread(target=self._capture, daemon=True, name="study2-yunet")
            self.thread.start()

    def _capture(self):
        try:
            import cv2
            from ie_demo_pilot.task5_visual_model_comparison.run_task5_comparison import (
                detect_largest_face_yunet)
            detector = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), .6, .3, 5000)
            for idx in self.indices:
                if self.stop_event.is_set():
                    return
                cap = None
                try:
                    cap = cv2.VideoCapture(idx)
                    if not cap.isOpened():
                        continue
                    while not self.stop_event.is_set():
                        ts = self.clock()
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        face = detect_largest_face_yunet(detector, frame)
                        if not self.stop_event.is_set():
                            self.push(ts, face["crop_bgr"], face["confidence"])
                            self.status = f"ready:{idx}"
                        del face, frame
                        self.stop_event.wait(max(0., .1 - (self.clock() - ts)))
                except Exception:
                    continue
                finally:
                    if cap is not None:
                        cap.release()
            self.status = "unavailable"
        except Exception as exc:
            self.status = "unavailable:" + type(exc).__name__

    def push(self, ts, crop, confidence):
        # The detector returns an array view. Copy it so the frame is not retained.
        with self.lock:
            if crop is not None or (self.frames and ts - self.frames[-1][0] > .5):
                self.absent_since = None
            if crop is None and self.absent_since is None:
                self.absent_since = ts
            self.frames.append((ts, None if crop is None else crop.copy(), float(confidence)))
            while self.frames and ts - self.frames[0][0] > 30:
                self.frames.popleft()

    @property
    def face_absent_continuous_s(self):
        with self.lock:
            if not self.frames or self.absent_since is None or self.clock()-self.frames[-1][0] > .5:
                return 0.
            return max(0., self.frames[-1][0] - self.absent_since)

    def health(self):
        with self.lock:
            recent = sum(crop is not None for ts, crop, _ in self.frames if ts >= self.clock()-1)
        return dict(camera=self.status, device=getattr(self.predictor, "device_str", None),
                    faces_last_s=recent, valid_face_frames=self.last_valid,
                    face_absent_continuous_s=round(self.face_absent_continuous_s, 3))

    def snapshot_window(self, start_ts, end_ts):
        if start_ts > end_ts:
            raise ValueError("invalid visual window")
        with self.lock:
            frames = [f for f in self.frames if start_ts <= f[0] <= end_ts]
        # Uniform time sampling as in Study 1, but never bridge a device outage.
        slots = []
        for j in range(16):
            target = start_ts + (end_ts-start_ts)*j/15
            nearest = min(frames, key=lambda f: abs(f[0]-target), default=None)
            slots.append(nearest if nearest and abs(nearest[0]-target) <= .15 else (target, None, 0.))
        confs = [max(.05, min(1., conf)) for _, crop, conf in slots if crop is not None]
        self.last_valid = len(confs)
        meta = dict(valid_face_frames=len(confs), total_frames=16, temperature=1.5,
                    device=getattr(self.predictor, "device_str", None), preprocess_ms=0.,
                    model_forward_ms=0., face_absent_continuous_s=self.face_absent_continuous_s)
        if not confs:
            return missing_visual("NO_FACE_IN_16_FRAMES"), meta

        import torch
        from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import (
            MAE_DFER_CLASSES, MAE_DFER_7_MAP, fill_missing_face_crops_nearest,
            preprocess_bgr_crops_to_mae_dfer)
        before = time.perf_counter()
        crops, missing, fill = fill_missing_face_crops_nearest([f[1] for f in slots])
        x = preprocess_bgr_crops_to_mae_dfer(crops, img_size=160)
        x = x.to(device=self.predictor.device, dtype=torch.float32)
        if meta["device"] == "mps":
            torch.mps.synchronize()
        prepared = time.perf_counter()
        with torch.no_grad():
            logits = self.predictor.model(x).detach().to(device="cpu", dtype=torch.float32)[0]
        end = time.perf_counter()
        if not torch.isfinite(logits).all().item():
            raise ValueError("nonfinite logits")
        raw = dict(zip(MAE_DFER_CLASSES, torch.softmax(logits / 1.5, dim=-1).tolist(), strict=True))
        mapped = {MAE_DFER_7_MAP[k]: v for k, v in raw.items()}
        quality = (sum(confs)/len(confs)) * (len(confs)/16.)
        meta.update(preprocess_ms=round(1000*(prepared-before), 3),
                    model_forward_ms=round(1000*(end-prepared), 3),
                    missing_slots=missing, fill_map={str(k): v for k, v in fill.items()})
        record = PerceptionRecord(PerceptionModality.VISUAL, PerceptionSource.CAMERA,
                                  "YuNet+MAE-DFER", "dfew_fold1_fp32_T1.5", time.time(),
                                  raw, mapped, quality, latency_ms=1000*(end-before))
        return record, meta

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
            if not self.thread.is_alive():
                self.thread = None
        with self.lock:
            self.frames.clear()
            self.last_valid = 0
            self.absent_since = None
        if self.enabled:
            self.status = "waiting" if not self.thread else "closing"
