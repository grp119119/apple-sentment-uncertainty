"""Local microphone events. No filesystem access on the PortAudio callback."""
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import os
import tempfile
import time
import wave

import numpy as np

from affective.perception.contracts import PerceptionSource

RATE = 16000
BLOCK = 800


@dataclass(frozen=True)
class UtteranceEvent:
    pcm_16k: np.ndarray
    start_ts: float
    end_ts: float  # Last voiced sample, not the end of the endpoint timer.
    peak_volume: float


@dataclass(frozen=True)
class SilenceEvent:
    elapsed_s: float
    face_absent_continuous: bool


class SilenceWindow:
    def __init__(self, config):
        self.window = config.passive_silence_window_s
        self.start = None

    def poll(self, now, eligible, absent_s=0.):
        if not eligible:
            self.start = None
        elif self.start is None:
            self.start = now
        elif now - self.start >= self.window:
            elapsed = now - self.start
            self.start = None
            return SilenceEvent(elapsed, absent_s >= self.window)
        return None


class EnergyVAD:
    """50 ms frames, 300 ms preroll, 350 ms of voiced audio required."""
    def __init__(self, config, start_threshold=.012, hold_threshold=.006):
        self.config = config
        self.start_threshold = start_threshold
        self.hold_threshold = hold_threshold
        self.pre = deque(maxlen=6)
        self.parts = []
        self.voiced = self.quiet = 0
        self.peak = self.volume = 0.
        self.last_voice = self.start = None

    @property
    def speaking(self):
        return bool(self.parts)

    def feed(self, block, now):
        pcm = np.asarray(block, dtype=np.float32).reshape(-1).copy()
        rms = float(np.sqrt(np.mean(pcm**2, dtype=np.float64)))
        self.volume = min(1., rms/.15)
        if rms >= (self.hold_threshold if self.parts else self.start_threshold):
            if not self.parts:
                self.parts.extend(self.pre)
                self.pre.clear()
                self.start = now - (sum(map(len, self.parts)) + len(pcm))/RATE
            self.voiced += len(pcm)
            self.peak = max(self.peak, self.volume)
            self.last_voice = now
            self.quiet = 0
        elif not self.parts:
            self.pre.append(pcm)
            return None
        else:
            self.quiet += len(pcm)
        self.parts.append(pcm)
        if self.quiet < self.config.vad_utterance_end_s*RATE and sum(map(len, self.parts)) < 25*RATE:
            return None
        event = None
        if self.voiced >= .35*RATE:
            samples = np.concatenate(self.parts)
            tail = min(self.quiet, int(.45 * RATE))
            event = UtteranceEvent(samples[:min(25 * RATE, len(samples) - self.quiet + tail)],
                                   self.start, self.last_voice, self.peak)
        self.parts.clear()
        self.voiced = self.quiet = 0
        self.peak = 0.
        return event


def analyze_utterance(detector, event):
    """Temporary private PCM16 file required by the frozen path-based detector."""
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="study2-")
    try:
        with os.fdopen(fd, "wb") as file, wave.open(file, "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", ""))
            wav.writeframes((np.clip(event.pcm_16k, -1., 1.)*32767).astype("<i2").tobytes())
        return detector.analyze_audio(path, source=PerceptionSource.MICROPHONE, language="zh")
    finally:
        os.unlink(path)


class AudioCapture:
    def __init__(self, config, device=None, *, enabled=True, clock=time.monotonic):
        self.device = device
        self.config = config
        self.clock = clock
        self.enabled = enabled
        self.vad = EnergyVAD(config)
        self.stream = None
        self.status = "waiting" if enabled else "disabled"
        self.overruns = 0

    def start(self, submit, *, lock=None, on_start=None):
        if not self.enabled:
            return
        vad = self.vad = EnergyVAD(self.config)
        self.overruns = 0

        def receive(data, frames, timing, status):
            if status:
                self.overruns += 1
            # Publish the endpoint and the speaking edge atomically with respect to commit.
            with lock or nullcontext():
                speaking = vad.speaking
                event = vad.feed(data[:, 0], self.clock())
                if not speaking and vad.speaking and on_start:
                    on_start()
                if event is not None:
                    submit(event)

        try:
            import sounddevice as sd
            self.stream = sd.InputStream(device=self.device, samplerate=RATE, channels=1,
                                         dtype="float32", blocksize=BLOCK, callback=receive)
            self.stream.start()
            self.status = "ready"
        except Exception as exc:
            self.close()
            self.status = "unavailable:" + type(exc).__name__

    def health(self):
        stream = self.stream
        status = self.status
        if stream is not None:
            try:
                if not stream.active:
                    status = "disconnected"
            except Exception:
                status = "disconnected"
        return dict(mic=status, volume=round(self.vad.volume, 4), overruns=self.overruns)

    def close(self):
        if self.stream is not None:
            try:
                self.stream.close()
            except Exception:
                self.status = "close_error"
            else:
                self.status = "waiting"
            self.stream = None
        self.vad = EnergyVAD(self.config)
