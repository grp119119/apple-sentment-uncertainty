"""Real sensor orchestration. Never hold the HTTP condition during inference."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import queue
import time

import numpy as np

from affective.models import AffectLabel
from affective.perception.adapter import safe_fuse_records
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource

from .audio_capture import RATE, AudioCapture, SilenceEvent, SilenceWindow, UtteranceEvent, analyze_utterance
from .visual_window import VisualWindow, missing_visual
from .policy_bridge import Event, transition
from .realizer import build_cues, delivered_history


def unavailable_audio(reason):
    return tuple(PerceptionRecord(modality, source, "unavailable", "", time.time(), {},
                                  {k: 1/7 for k in AffectLabel}, 0., False, reason)
                 for modality, source in ((PerceptionModality.AUDIO, PerceptionSource.MICROPHONE),
                                          (PerceptionModality.TEXT, PerceptionSource.ASR)))


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, round(1000*(time.perf_counter()-start), 3)


@dataclass(frozen=True)
class Snapshot:
    event: UtteranceEvent | SilenceEvent
    phrases: tuple[str, ...]
    records: tuple
    meta: dict
    timing: dict


def join_audio(first, last):
    pcm = np.concatenate((first.pcm_16k, last.pcm_16k))[-25 * RATE:]
    return UtteranceEvent(pcm, first.start_ts, last.end_ts, max(first.peak_volume, last.peak_volume))


def append_transcript(phrases, transcript):
    """Keep known words when the rolling ASR window drops a prefix."""
    # Only discard a repeated segment, not a coincidental overlap of a few characters.
    for index in range(len(phrases)):
        previous = "".join(phrases[index:]).rstrip("，。！？,.!? ")
        if previous and transcript.startswith(previous):
            transcript = transcript[len(previous):]
            if phrases[-1][-1] in "，。！？,.!? ":
                transcript = transcript.lstrip("，。！？,.!? ")
            break
    return phrases + (transcript,) if transcript.strip("，。！？,.!? ") else phrases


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
        segment = event
        if previous:
            event = join_audio(previous.event, segment)
        start, end = (now-4., now) if passive else (event.start_ts, event.end_ts)
        wall = time.perf_counter()
        video = self.inference.submit(timed, self._look, start, end)
        if passive:
            (audio, text), audio_ms = unavailable_audio("PASSIVE_SILENCE"), None
        else:
            audio_job = self.inference.submit(timed, self._listen, event)
            (audio, text), audio_ms = audio_job.result()
        (visual, meta), visual_ms = video.result()
        phrase = (text.transcript or "").strip() if text.available else ""
        phrases = () if not phrase else (phrase,)
        if previous:
            phrases = append_transcript(previous.phrases, phrase)
            if phrases == previous.phrases:
                # No new words in the joint decode. Try just U2 before falling back to U1.
                (part_audio, part_text), extra = timed(self._listen, segment)
                audio_ms += extra
                new = (part_text.transcript or "").strip() if part_text.available else ""
                if not new:
                    return previous
                phrases += (new,)
                text = part_text
                if not audio.available:
                    audio = part_audio
            text = replace(text, transcript="".join(phrases))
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
        phrase = "".join(snapshot.phrases)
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
            result = transition(app.state, ev, records, fusion, session.condition, app.config)
            if result is None:
                app.reject(ev.kind, "state_gate")
                app.publish()
                return
            decision, inp = result
            history = delivered_history(session.turns, session.session_id)
            index = len(session.turns)
            cues = build_cues(decision, fusion.affect, records, passive=passive)
            if app.receipt:
                app.cancel_pending()
                app.publish()
        prepared = time.perf_counter()
        reply, generation = timed(app.realizer.generate, decision.guarded_mode,
                                  decision.defer_mode, phrase, cues, history, index)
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
