"""Real sensor orchestration. Never hold the HTTP condition during inference."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import queue
import re
import time
import unicodedata

from affective.models import AffectLabel
from affective.perception.adapter import safe_fuse_records
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource

from .audio_capture import AudioCapture, SilenceEvent, SilenceWindow, UtteranceEvent, analyze_utterance
from .visual_window import VisualWindow, missing_visual
from .policy_bridge import Event
from .realizer import build_cues, delivered_history


def unavailable_audio(reason):
    return tuple(PerceptionRecord(modality, source, "unavailable", "", time.time(), {},
                                  {k: 1/7 for k in AffectLabel}, 0., False, reason)
                 for modality, source in ((PerceptionModality.AUDIO, PerceptionSource.MICROPHONE),
                                          (PerceptionModality.TEXT, PerceptionSource.ASR)))


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, round(1000*(time.perf_counter()-start), 3)


@dataclass(frozen=True)
class Snapshot:
    event: UtteranceEvent | SilenceEvent
    phrases: tuple[str, ...]
    records: tuple
    meta: dict
    timing: dict
    rejection: str | None = None


def cough_noise(text):
    compact = "".join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))
    return re.fullmatch(r"[咳呸吭]+", compact) is not None


def transcript_for(phrases):
    return "".join(p + ("，" if i < len(phrases)-1 and not unicodedata.category(p[-1]).startswith("P")
                        else "") for i, p in enumerate(phrases))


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
        # A slow generation must not drop the third queued segment. Drain in order.
        self.events = queue.SimpleQueue()
        self.generation_id = 0
        self.continuation = None
        self.last_pulse = 0.
        self.error = None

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
            dropped=0)

    def _advance(self):
        # All writes, including PortAudio onset and endpoint, hold app.changed.
        self.generation_id += 1
        self.silence.start = None
        return self.generation_id

    def invalidate_session(self):
        self._advance()
        self.continuation = None
        self.events = queue.SimpleQueue()

    def idle(self):
        return (not self.audio.vad.speaking and self.events.empty() and self.continuation is None
                and (self.job is None or self.job.done()))

    def _switch(self, session):
        if self.owner is not None:
            self.audio.close()
            self.visual.close()
        with self.app.changed:
            if session is not None and not self._current(session):
                session = None
            if self.owner is not None:
                self.invalidate_session()
            self.owner = session
        if session is None:
            return
        self.error = None
        events = self.events

        def onset():
            if self._current(session) and events is self.events:
                self._advance()
                if self.app.receipt and not session.turns[-1].boundary["user_initiated"]:
                    # Invalidate an unacknowledged passive caption before a late
                    # seen() can start cooldown or append it to delivered history.
                    self.app.cancel_pending()
                    self.app.publish()

        def enqueue(event):
            if self._current(session) and events is self.events:
                self._advance()
                events.put_nowait(event)

        self.visual.start()
        self.audio.start(enqueue, lock=self.app.changed, on_start=onset)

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
            vad = self.audio.vad
            if not app.receipt and now-self.last_pulse >= .095 and (vad.speaking or app.pulse):
                app.pulse = vad.volume if vad.speaking else 0.
                self.last_pulse = now
                app.publish()
            # Do not interpret device failure as a participant's silence.
            observing = (self.audio.health()["mic"] == "ready" or
                         (self.no_mic and self.visual.status.startswith("ready:")))
            eligible = observing and self.idle() and app.can_observe()
            event = self.silence.poll(now, eligible, self.visual.face_absent_continuous_s)
            if self.job:
                return
            if event is None:
                try:
                    event = self.events.get_nowait()
                except queue.Empty:
                    # A cough can end without ever producing another utterance.
                    if self.continuation is None or vad.speaking:
                        return
            self.job_session = session
            self.job = self.serial.submit(self.process, session, event, now, self._advance())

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

    def _sense(self, event, now, previous):
        if event is None:
            return previous
        passive = isinstance(event, SilenceEvent)
        if passive:
            start, end = now - self.app.config.passive_silence_window_s, now
        else:
            start, end = event.start_ts, event.end_ts
        if previous:
            start = max(end - 25., previous.event.start_ts)
        wall = time.perf_counter()
        # In steady state vision and ASR run concurrently. On the first utterance
        # wait until after ASR so we can use the first real camera frames.
        ready_since = self.visual.ready_since
        cold = not passive and self.visual.enabled and (ready_since is None or ready_since > start)
        video = None if cold else self.inference.submit(timed, self._look, start, end)
        if passive:
            (audio, text), audio_ms = unavailable_audio("PASSIVE_SILENCE"), None
        else:
            (audio, text), audio_ms = timed(self._listen, event)
        if cold:
            if self.visual.status == "opening":
                self.visual.ready.wait(.6)
            (visual, meta), visual_ms = timed(self._look, start, end)
        else:
            (visual, meta), visual_ms = video.result()
        phrase = (text.transcript or "").strip() if text.available else ""
        if cough_noise(phrase):
            return replace(previous, rejection="COUGH_NOISE") if previous else Snapshot(
                event, (), (visual, audio, text), meta, {}, rejection="COUGH_NOISE")
        phrases = (phrase,) if phrase else ()
        if previous:
            if not phrase:
                return previous
            phrases = previous.phrases + phrases
            text = replace(text, transcript=transcript_for(phrases))
            # Keep the latest valid acoustic segment, never resubmit concatenated PCM.
            if not audio.available or audio.signal_quality <= 0:
                audio = previous.records[1]
            event = replace(event, start_ts=start, peak_volume=max(previous.event.peak_volume, event.peak_volume))
        timing = dict(audio_ms=audio_ms, visual_ms=visual_ms,
                      perception_wall_ms=round((time.perf_counter()-wall)*1000, 3))
        return Snapshot(event, phrases, (visual, audio, text), meta, timing)

    def _current_or_stash(self, session, generation_id, snapshot):
        if not self._current(session):
            return False
        if generation_id == self.generation_id and not self.audio.vad.speaking and self.events.empty():
            return True
        if snapshot.phrases:
            self.continuation = snapshot
            session.record("continuation_merged", generation_id=generation_id,
                           merged_segments=len(snapshot.phrases))
        return False

    def process(self, session, event, now, generation_id=None):
        app = self.app
        with app.changed:
            if not self._current(session):
                return
            if generation_id is None:
                generation_id = self._advance()
            previous = None if isinstance(event, SilenceEvent) else self.continuation
        snapshot = self._sense(event, now, previous)
        ready = time.perf_counter()
        event, records, meta = snapshot.event, snapshot.records, snapshot.meta
        passive = isinstance(event, SilenceEvent)
        if snapshot.rejection:
            with app.changed:
                if not self._current(session):
                    return
                app.reject("speech", snapshot.rejection)
                app.publish()
                if not snapshot.phrases:
                    return
            snapshot = replace(snapshot, rejection=None)
        phrase = transcript_for(snapshot.phrases)
        fusion = safe_fuse_records(records)
        end = now if passive else event.end_ts
        volume = 0. if passive else event.peak_volume
        absent = (event.face_absent_continuous if passive else
                  meta.get("face_absent_continuous_s", 0.) >= end-event.start_ts)
        ev = Event("silence" if passive else "speech", phrase,
                   event.elapsed_s if passive else app.config.vad_utterance_end_s, absent)
        with app.changed:
            if not self._current(session):
                return
            if not passive and not phrase:
                app.reject("speech", records[-1].missing_reason or "empty_asr")
                app.publish()
                return
            # The callback shares this lock. The generation remains current through preparation.
            if not self._current_or_stash(session, generation_id, snapshot):
                return
            self.continuation = None
            result = app.decide(ev, records, fusion, automatic=True)
            if result is None:
                app.reject(ev.kind, "state_gate")
                app.publish()
                return
            decision, inp = result
            history = delivered_history(session.turns, session.session_id)
            index = len(session.turns)
            cues = build_cues(decision, fusion.affect, records, text=phrase, passive=passive)
            if app.receipt:
                app.cancel_pending()
                app.publish()
        prepared = time.perf_counter()
        reply, generation = timed(app.realizer.generate, decision.guarded_mode,
                                  decision.defer_mode, phrase, cues, history, index,
                                  no_question=bool(decision.flags.get("question_suppressed")))
        timing = dict(snapshot.timing,
                      fusion_policy_ms=round((prepared-ready)*1000, 3),
                      generation_ms=generation, display_ms=None, total_turn_ms=None)
        with app.changed:
            if not self._current_or_stash(session, generation_id, snapshot):
                return
            app.commit(ev, decision, inp, fusion, reply, cues, volume, ev.kind, True,
                       [r.to_dict() for r in records], timing, end, meta,
                       generation_id=generation_id, merged_segments=len(snapshot.phrases))
            app.publish()

    def close(self):
        self._switch(None)
        self.serial.shutdown(wait=True, cancel_futures=True)
        self.inference.shutdown(wait=True, cancel_futures=True)
