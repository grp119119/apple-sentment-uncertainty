"""Real sensor orchestration. Never hold the HTTP condition during inference."""
from concurrent.futures import ThreadPoolExecutor
import queue
import time

from affective.models import AffectLabel
from affective.perception.adapter import safe_fuse_records
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource

from .audio_capture import AudioCapture, SilenceEvent, SilenceWindow, analyze_utterance
from .visual_window import VisualWindow, missing_visual
from .policy_bridge import Event, transition
from .realizer import delivered_history


def unavailable_audio(reason):
    return tuple(PerceptionRecord(modality, source, "unavailable", "", time.time(), {},
                                  {k: 1/7 for k in AffectLabel}, 0., False, reason)
                 for modality, source in ((PerceptionModality.AUDIO, PerceptionSource.MICROPHONE),
                                          (PerceptionModality.TEXT, PerceptionSource.ASR)))


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, round(1000*(time.perf_counter()-start), 3)


class LiveRunner:
    def __init__(self, app, *, camera_index=None, mic_device=None, visual_device="auto",
                 no_camera=False, no_mic=False):
        self.app = app
        self.visual = VisualWindow(camera_index, visual_device, enabled=not no_camera, clock=app.clock)
        self.audio = AudioCapture(app.config, mic_device, enabled=not no_mic, clock=app.clock)
        self.no_mic = no_mic
        self.detector = None
        self.silence = SilenceWindow(app.config)
        self.inference = ThreadPoolExecutor(max_workers=2, thread_name_prefix="study2-sense")
        self.serial = ThreadPoolExecutor(max_workers=1, thread_name_prefix="study2-turn")
        self.job = None
        self.job_session = None
        self.owner = None
        self.events = queue.Queue(maxsize=2)
        self.last_pulse = 0.
        self.error = None
        self.dropped = 0
        self.reported = 0

    def warmup(self):
        self.visual.warmup()
        if self.audio.enabled:
            try:
                from affective.perception.audio_detector import AudioEmotionDetector
                self.detector = AudioEmotionDetector()
                self.detector.warmup()
            except Exception as exc:
                self.audio.enabled = False
                self.audio.status = "model_error:" + type(exc).__name__

    def health(self):
        return self.visual.health() | self.audio.health() | dict(
            processing=self.job is not None and not self.job.done(), last_error=self.error,
            dropped=self.dropped)

    def _switch(self, session):
        if self.owner is not None:
            self.audio.close()
            self.visual.close()
            with self.app.changed:
                if session is not None and not self._current(session):
                    session = None
        self.owner = session
        self.silence.start = None
        self.events = queue.Queue(maxsize=2)
        self.reported = self.dropped = 0
        if session is None:
            return
        self.error = None
        events = self.events

        def enqueue(event):
            try:
                events.put_nowait(event)
            except queue.Full:
                self.dropped += 1

        self.visual.start()
        self.audio.start(enqueue)

    def _current(self, session):
        return (not self.app.closed and self.app.session is session
                and session.session_status == "running")

    def tick(self):
        # Called at 10 Hz by the loopback server. Hardware opens after consent.
        app = self.app
        with app.changed:
            session = app.session if self._current(app.session) else None
        if session is not self.owner:
            self._switch(session)
        if session is None:
            return
        with app.changed:
            if not self._current(session):
                return
            now = app.clock()
            if self.job is not None and self.job.done():
                exc = self.job.exception()
                if exc and self.job_session is session:
                    self.error = type(exc).__name__
                    app.reject("inference", self.error)
                    app.publish()
                self.job = None
            if self.dropped != self.reported:
                for _ in range(self.dropped-self.reported):
                    app.reject("speech", "queue_full")
                self.reported = self.dropped
            vad = self.audio.vad
            if not app.receipt and now-self.last_pulse >= .095 and (vad.speaking or app.pulse):
                app.pulse = vad.volume if vad.speaking else 0.
                self.last_pulse = now
                app.publish()
            # Do not interpret device failure as a participant's silence.
            observing = (self.audio.health()["mic"] == "ready" or
                         (self.no_mic and self.visual.status.startswith("ready:")))
            eligible = (observing and not self.job and not app.receipt and not vad.speaking
                        and self.events.empty() and not app.state.resting and
                        (not app.state.passive_used or app.state.last_delivered in ("CONFIRM", "TENTATIVE")))
            event = self.silence.poll(now, eligible, self.visual.face_absent_continuous_s)
            if self.job:
                return
            if event is None:
                try:
                    event = self.events.get_nowait()
                except queue.Empty:
                    return
            self.silence.start = None
            self.job_session = session
            self.job = self.serial.submit(self.process, session, event, now)

    def _listen(self, event):
        try:
            return analyze_utterance(self.detector, event)
        except Exception as exc:
            self.error = "audio:" + type(exc).__name__
            return unavailable_audio(self.error)

    def _look(self, start, end):
        try:
            return self.visual.snapshot_window(start, end)
        except Exception as exc:
            self.error = "visual:" + type(exc).__name__
            return missing_visual(self.error), self.visual.health()

    def process(self, session, event, now):
        app = self.app
        passive = isinstance(event, SilenceEvent)
        start, end = (now-4., now) if passive else (event.start_ts, event.end_ts)
        with app.changed:
            if not self._current(session):
                return
        wall = time.perf_counter()
        video = self.inference.submit(timed, self._look, start, end)
        if passive:
            (audio, text), audio_ms = unavailable_audio("PASSIVE_SILENCE"), None
        else:
            audio_job = self.inference.submit(timed, self._listen, event)
            (audio, text), audio_ms = audio_job.result()
        (visual, meta), visual_ms = video.result()
        ready = time.perf_counter()
        records = (visual, audio, text)
        fusion = safe_fuse_records(records)
        phrase = (text.transcript or "").strip() if text.available else ""
        volume = 0. if passive else event.peak_volume
        absent = (event.face_absent_continuous if passive else
                  meta.get("face_absent_continuous_s", 0.) >= end-start)
        ev = Event("silence" if passive else "speech", phrase,
                   event.elapsed_s if passive else app.config.vad_utterance_end_s, absent)
        with app.changed:
            if not self._current(session):
                return
            if not passive and not phrase:
                app.reject("speech", text.missing_reason or "empty_asr")
                app.publish()
                return
            result = transition(app.state, ev, records, fusion, session.condition, app.config)
            if result is None:
                app.reject(ev.kind, "state_gate")
                app.publish()
                return
            decision, inp = result
            if app.receipt:
                app.cancel_pending()
                app.publish()
            history = delivered_history(session.turns, session.session_id)
            index = len(session.turns)
        cues = {k: ("可用" if r.available and r.signal_quality > 0 else "信号缺失")
                for k, r in zip(("画面", "声音", "文字"), records)}
        if passive:
            cues["停顿"] = "持续无语音回应"
        prepared = time.perf_counter()
        reply, generation = timed(app.realizer.generate, decision.guarded_mode,
                                  decision.defer_mode, phrase, cues, history, index)
        timing = dict(audio_ms=audio_ms, visual_ms=visual_ms,
                      perception_wall_ms=round((ready-wall)*1000, 3),
                      fusion_policy_ms=round((prepared-ready)*1000, 3),
                      generation_ms=generation, display_ms=None, total_turn_ms=None)
        with app.changed:
            if not self._current(session):
                return
            app.commit(ev, decision, inp, fusion, reply, cues, volume, ev.kind, True,
                       [r.to_dict() for r in records], timing, end, meta)
            app.publish()

    def close(self):
        self._switch(None)
        self.serial.shutdown(wait=True, cancel_futures=True)
        self.inference.shutdown(wait=True, cancel_futures=True)
