"""Session-local YuNet crops and the frozen 16-slot MAE-DFER recipe."""
from collections import deque
import base64
from pathlib import Path
import threading
import time

from affective.models import AffectLabel
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource

YUNET = Path(__file__).resolve().parents[2] / "models/visual/face_detection_yunet_2023mar.onnx"
_EMOTION_BRIEF = {
    AffectLabel.JOY: ("愉悦 · 开心", "positive"),
    AffectLabel.SADNESS: ("低落 · 难过", "low"),
    AffectLabel.ANGER: ("紧绷 · 不悦", "tense"),
    AffectLabel.DISGUST: ("皱眉 · 抵触", "tense"),
    AffectLabel.FEAR: ("紧张 · 担忧", "tense"),
    AffectLabel.SURPRISE: ("惊讶 · 波动", "active"),
    AffectLabel.NEUTRAL: ("平缓 · 自然", "calm"),
}


def summarize_visual_emotion(mapped: dict) -> tuple[str, str]:
    if not mapped:
        return ("正在识别表情…", "calm")
    ranked = sorted(mapped.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_score = ranked[0]
    if top_label == AffectLabel.NEUTRAL and len(ranked) > 1:
        alt_label, alt_score = ranked[1]
        if alt_score >= 0.24 and alt_score >= top_score * 0.72:
            text, tone = _EMOTION_BRIEF.get(alt_label, ("平缓 · 自然", "calm"))
            return ("微带" + text.split(" · ")[0], tone)
    return _EMOTION_BRIEF.get(top_label, ("平缓 · 自然", "calm"))


def _detect_face_multiscale(detector, frame_bgr, detect_fn):
    face = detect_fn(detector, frame_bgr)
    h, w = frame_bgr.shape[:2]
    if face["detected"] or w <= 800:
        return face
    scale = 640.0 / w
    small = __import__("cv2").resize(frame_bgr, (640, max(32, int(round(h * scale)))))
    sub = detect_fn(detector, small)
    if not sub["detected"] or not sub["bbox"]:
        return face
    sx, sy, sw, sh = sub["bbox"]
    x = max(0, int(round(sx / scale)))
    y = max(0, int(round(sy / scale)))
    fw = min(w - x, int(round(sw / scale)))
    fh = min(h - y, int(round(sh / scale)))
    if fw <= 10 or fh <= 10:
        return face
    return {
        "detected": True,
        "missing_reason": None,
        "confidence": sub["confidence"],
        "bbox": [x, y, fw, fh],
        "crop_bgr": frame_bgr[y : y + fh, x : x + fw],
    }


def _encode_preview_jpeg(cv2, frame_bgr, bbox):
    h, w = frame_bgr.shape[:2]
    if w <= 0 or h <= 0:
        return None
    tw = 240
    th = max(90, int(round(h * tw / w)))
    small = cv2.resize(frame_bgr, (tw, th))
    mirrored = cv2.flip(small, 1)
    if bbox:
        sx, sy = tw / w, th / h
        bx, by, bw, bh = bbox
        x1 = max(0, int(round(tw - (bx + bw) * sx)))
        y1 = max(0, int(round(by * sy)))
        x2 = min(tw - 1, int(round(tw - bx * sx)))
        y2 = min(th - 1, int(round((by + bh) * sy)))
        cv2.rectangle(mirrored, (x1, y1), (x2, y2), (212, 236, 132), 2, lineType=cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", mirrored, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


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
        self.infer_lock = threading.Lock()
        self._epoch = 0
        # Cover the longest utterance plus endpoint detection and scheduling slack.
        self.frames = deque(maxlen=320)
        self.absent_since = None
        self.ready_since = None
        self.ready = threading.Event()
        self.status = "waiting" if enabled else "disabled"
        self.active_index = None
        self.thread = None
        self.stop_event = threading.Event()
        self.last_valid = 0
        self._preview_frame = None
        self._face_detected = False
        self._frame_black = False
        self._live_emotion = None
        self._last_preview_ts = 0.0
        self._last_emotion_ts = 0.0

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
                        face = _detect_face_multiscale(detector, frame, detect_largest_face_yunet)
                        now = self.clock()
                        if not self.stop_event.is_set():
                            self.push(now, face["crop_bgr"], face["confidence"])
                            self.active_index = idx
                            self.status = f"ready:{idx}"
                            self._update_live_preview(cv2, now, frame, face)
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
            if self.stop_event.is_set():
                return
            if self.ready_since is None:
                self.ready_since = ts
                self.ready.set()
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

    def _update_live_preview(self, cv2, now, frame, face):
        detected = face["crop_bgr"] is not None
        black = int(frame.max()) <= 3
        thumb = None
        if now - self._last_preview_ts >= 0.18:
            self._last_preview_ts = now
            thumb = _encode_preview_jpeg(cv2, frame, face["bbox"] if detected else None)
        with self.lock:
            if self.stop_event.is_set():
                return
            self._face_detected = detected
            self._frame_black = black
            if thumb is not None:
                self._preview_frame = thumb
            if not detected and self.absent_since is not None and now - self.absent_since > 1.2:
                self._live_emotion = None
        if detected and self.predictor is not None and now - self._last_emotion_ts >= 0.75:
            self._last_emotion_ts = now
            with self.lock:
                recent = [f for f in self.frames if now - 1.6 <= f[0] <= now]
            slots = []
            start_ts = now - 1.6
            for j in range(16):
                target = start_ts + 1.6 * j / 15
                nearest = min(recent, key=lambda f: abs(f[0] - target), default=None)
                slots.append(nearest if nearest and abs(nearest[0] - target) <= .25 else (target, None, 0.))
            if sum(crop is not None for _, crop, _ in slots) >= 3:
                try:
                    _, mapped, _, _ = self._infer_slots(slots)
                    summary = summarize_visual_emotion(mapped)
                    with self.lock:
                        if not self.stop_event.is_set():
                            self._live_emotion = summary
                except Exception:
                    pass

    def preview(self):
        with self.lock:
            frame = self._preview_frame
            detected = self._face_detected
            black = self._frame_black
            emotion = self._live_emotion
            status = self.status
            idx = self.active_index
        if not self.enabled:
            summary, tone = "摄像头已关闭", "idle"
        elif status == "waiting":
            summary, tone = "待开启 · 点击「开始体验」后启动摄像头", "idle"
        elif status == "opening":
            summary, tone = "正在启动摄像头…", "idle"
        elif status.startswith(("unavailable", "model_error")):
            summary, tone = "摄像头未就绪 · 请检查系统相机权限", "warn"
        elif black:
            summary, tone = "画面全黑 · 请检查镜头遮挡或系统权限", "warn"
        elif not detected:
            summary, tone = "镜头已开 · 未捕捉到正脸（请调整角度）", "warn"
        elif emotion:
            summary, tone = f"已捕捉人脸 · 识别感情：{emotion[0]}", emotion[1]
        else:
            summary, tone = "已捕捉人脸 · 正在识别表情…", "calm"
        return dict(
            enabled=self.enabled,
            status=status,
            camera_index=idx,
            face_detected=detected,
            summary=summary,
            tone=tone,
            frame=frame,
        )

    def cycle_camera(self):
        if not self.enabled:
            return self.preview()
        cur = 0 if self.active_index is None else self.active_index
        self.indices = [(cur + 1) % 3, (cur + 2) % 3, cur % 3]
        if self.thread is not None:
            self.close()
            self.start()
        return self.preview()

    def health(self):
        with self.lock:
            recent = sum(crop is not None for ts, crop, _ in self.frames if ts >= self.clock()-1)
            emotion = self._live_emotion[0] if self._live_emotion else None
        return dict(camera=self.status, camera_index=self.active_index,
                    device=getattr(self.predictor, "device_str", None),
                    faces_last_s=recent, valid_face_frames=self.last_valid,
                    face_absent_continuous_s=round(self.face_absent_continuous_s, 3),
                    live_emotion=emotion)

    def _infer_slots(self, slots):
        import torch
        from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import (
            MAE_DFER_CLASSES, MAE_DFER_7_MAP, fill_missing_face_crops_nearest,
            preprocess_bgr_crops_to_mae_dfer)
        with self.infer_lock:
            before = time.perf_counter()
            crops, missing, fill = fill_missing_face_crops_nearest([f[1] for f in slots])
            x = preprocess_bgr_crops_to_mae_dfer(crops, img_size=160)
            x = x.to(device=self.predictor.device, dtype=torch.float32)
            device_str = getattr(self.predictor, "device_str", None)
            if device_str == "mps":
                torch.mps.synchronize()
            prepared = time.perf_counter()
            with torch.no_grad():
                logits = self.predictor.model(x).detach().to(device="cpu", dtype=torch.float32)[0]
            end = time.perf_counter()
        if not torch.isfinite(logits).all().item():
            raise ValueError("nonfinite logits")
        raw = dict(zip(MAE_DFER_CLASSES, torch.softmax(logits / 1.5, dim=-1).tolist(), strict=True))
        mapped = {MAE_DFER_7_MAP[k]: v for k, v in raw.items()}
        timing_meta = dict(
            preprocess_ms=round(1000*(prepared-before), 3),
            model_forward_ms=round(1000*(end-prepared), 3),
            missing_slots=missing,
            fill_map={str(k): v for k, v in fill.items()},
        )
        return raw, mapped, timing_meta, 1000*(end-before)

    def snapshot_window(self, start_ts, end_ts):
        if start_ts > end_ts:
            raise ValueError("invalid visual window")
        with self.lock:
            epoch = self._epoch
            frames = [f for f in self.frames if start_ts <= f[0] <= end_ts]
            grace = False
            if (self.enabled and self.ready_since is not None
                    and start_ts < self.ready_since <= end_ts + .8
                    and not any(f[1] is not None for f in frames)):
                extended = [f for f in self.frames if start_ts <= f[0] <= end_ts + .8]
                if any(f[1] is not None for f in extended):
                    frames = extended
                    end_ts = max(f[0] for f in frames if f[1] is not None)
                    grace = True
        # Uniform time sampling as in Study 1, but never bridge a device outage.
        slots = []
        for j in range(16):
            target = start_ts + (end_ts-start_ts)*j/15
            nearest = min(frames, key=lambda f: abs(f[0]-target), default=None)
            slots.append(nearest if nearest and abs(nearest[0]-target) <= .15 else (target, None, 0.))
        confs = [max(.05, min(1., conf)) for _, crop, conf in slots if crop is not None]
        with self.lock:
            if epoch == self._epoch:
                self.last_valid = len(confs)
        meta = dict(valid_face_frames=len(confs), total_frames=16, temperature=1.5,
                    device=getattr(self.predictor, "device_str", None), preprocess_ms=0.,
                    model_forward_ms=0., face_absent_continuous_s=self.face_absent_continuous_s)
        if grace:
            meta["cold_start_grace"] = True
        if not confs:
            return missing_visual("NO_FACE_IN_16_FRAMES"), meta

        raw, mapped, timing_meta, latency_ms = self._infer_slots(slots)
        with self.lock:
            if epoch == self._epoch and not self.stop_event.is_set():
                self._live_emotion = summarize_visual_emotion(mapped)
        quality = (sum(confs)/len(confs)) * (len(confs)/16.)
        meta.update(timing_meta)
        record = PerceptionRecord(PerceptionModality.VISUAL, PerceptionSource.CAMERA,
                                  "YuNet+MAE-DFER", "dfew_fold1_fp32_T1.5", time.time(),
                                  raw, mapped, quality, latency_ms=latency_ms)
        return record, meta

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
            if not self.thread.is_alive():
                self.thread = None
        with self.lock:
            self._epoch += 1
            self._last_emotion_ts = self._last_preview_ts = 0.
            self.frames.clear()
            self.ready_since = None
            self.ready.clear()
            self.last_valid = 0
            self.absent_since = None
            self._preview_frame = None
            self._face_detected = False
            self._frame_black = False
            self._live_emotion = None
            self.active_index = None
        if self.enabled:
            self.status = "waiting" if not self.thread else "closing"
