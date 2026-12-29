"""Loopback Digital Garden. Demo and live share the policy and delivery paths."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

from affective.models import AffectLabel
from affective.multimodal import Modality, ModalityEvidence, MultimodalObservation
from affective.fusion import fuse_observation
from .contracts import (Session, Study2Condition, Study2Config, Study2Mechanisms, Turn, GARDEN_DEFAULTS,
                        project_participant_payload, summarize_fps, validate_garden, utc)
from .policy_bridge import BASELINE_NEUTRAL_MIST, Event, State, ambient_signal, displayed_active, transition
from .realizer import Realizer, build_cues, delivered_history
from .semantics import contains_question

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
PRESETS = {
    "A": (dict(sky="sunny", mist=.06, posture="open"), "改了那么多遍，终于听到一句认可。这一刻，值得好好享受。"),
    "B": (dict(sky="wind", mist=.92, posture="listen"), "刚才那段经历里，哪一刻最让你在意？"),
    "C": (dict(sky="rain", mist=.5, posture="rest"), None),
}
SCENES = {
    "vent": ("改了五版，熬到半夜，他又说还是第一版好！", "anger", .83),
    "quiet": ("今天没什么力气。", "sadness", .16),
    "no_face": ("面试结束了，还不知道结果。", "fear", .45),
    "visual": ("", "neutral", 0.),
    "unclear": ("我也不知道怎么讲。", "neutral", .4),
    "silence": ("", "neutral", 0.),
    "hush": ("别说话", "neutral", .35),
    "rest": ("我想静静", "neutral", .3),
    "exit": ("我不想继续了", "neutral", .35),
    "resume": ("我想接着说。", "joy", .52),
    "custom": ("", "neutral", .5),
}


def demo_observation(scene):
    """Synthetic distributions only. No model, no sensors, no inference from history."""
    _, label, _ = SCENES[scene]
    evidence = []
    for m in (Modality.FACE, Modality.VOICE, Modality.TEXT):
        available = not ((scene == "no_face" and m == Modality.FACE) or
                         (scene in ("visual", "silence") and m != Modality.FACE))
        dist = {k: (1/7 if scene == "unclear" else .94 if k.value == label else .01)
                for k in AffectLabel}
        valence = {"joy": .8, "sadness": -.72, "fear": -.4, "anger": -.9}.get(label, 0.)
        energy = {"joy": .65, "sadness": .25, "fear": .75, "anger": .9}.get(label, .4)
        evidence.append(ModalityEvidence(m, dist if available else None, valence=valence,
                                         arousal=energy, quality=.88 if available else 0., available=available))
    return MultimodalObservation(tuple(evidence))


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()


class Demo:
    def __init__(self, config=None, directory=None, clock=time.monotonic, *,
                 mode="demo", lock_growth_stage=None, locked_stage=4, llm_backend="auto",
                 llm_model=None, lock_llm_model=False,
                 camera_index=None, mic_device=None, visual_device="auto", no_camera=False,
                 no_mic=False, policy_profile="v1.0", mechanisms=None, high_h_decoupling=None,
                 inconsistency_cue=None, proactive_care=None, show_camera_preview=None):
        self.mode = mode
        self.live = None
        if mode not in ("demo", "live") or (mode == "demo" and llm_backend == "live"):
            raise ValueError("演示模式不使用云端服务")
        validate_garden({"stage": locked_stage})
        self.config = config or Study2Config()
        if policy_profile not in ("v1.0", "v1.1"):
            raise ValueError("未知策略版本")
        profile = Study2Mechanisms.v1_1() if policy_profile == "v1.1" else Study2Mechanisms.v1_0()
        overrides = dict(high_h_decoupling=high_h_decoupling, inconsistency_cue=inconsistency_cue,
                         proactive_care=proactive_care)
        self.mechanisms = replace(mechanisms or profile, **{k: v for k, v in overrides.items() if v is not None})
        self.directory = Path(directory or HERE / "exports")
        self.clock = clock
        self.changed = threading.Condition()
        self.revision = 0
        self.closed = False
        backend = ("live" if mode == "live" else "mock") if llm_backend == "auto" else llm_backend
        self.realizer = Realizer(backend, model=llm_model, lock_model=lock_llm_model)
        self.archives = {}
        self.live_lock_default = lock_growth_stage is not False
        self.initial_stage = locked_stage
        self.lock_growth_stage = mode == "live" if lock_growth_stage is None else lock_growth_stage
        self.locked_stage = locked_stage
        self.show_camera_preview = (
            (mode == "live" and not no_camera) if show_camera_preview is None else bool(show_camera_preview)
        )
        self.metrics = None
        self.reset(Study2Condition.OURS)
        if mode == "live":
            from .live_runner import LiveRunner
            self.live = LiveRunner(self, camera_index=camera_index, mic_device=mic_device,
                                   visual_device=visual_device, no_camera=no_camera, no_mic=no_mic)

    def reset(self, condition):
        if self.mode == "live":
            self.lock_growth_stage = self.live_lock_default
            self.locked_stage = 4 if self.live_lock_default else self.initial_stage
            if self.live:
                self.live.invalidate_session()
        # Keep the rolling sample window out of Session exports and archives.
        self._fps_samples = deque(maxlen=3600)
        self.session = Session(condition=Study2Condition(condition), config=self.config,
                               mode=self.mode, llm_backend=self.realizer.backend, mechanisms=self.mechanisms,
                               llm_model=self.realizer.model, lock_llm_model=self.realizer.lock_model,
                               lock_growth_stage=self.lock_growth_stage, locked_stage=self.locked_stage)
        self.sent_at = None
        self.state = State()
        self.deadline = None
        self.pulse = 0.
        self.receipt = None
        self.pending_state = None
        self.receipt_paused_at = None
        self.preview = {}
        self.preset = None
        self.stage_floor = 1
        self.session.record("created")

    @property
    def growth_count(self):
        return self.session.growth_count

    def reject(self, kind, reason):
        self.session.rejected_events.append(dict(kind=kind, reason=reason, at=utc(),
                                                 after_turn=len(self.session.turns)))

    @property
    def stage(self):
        if self.lock_growth_stage:
            return self.locked_stage
        return max(self.stage_floor, 1 + sum(self.growth_count >= n for n in (1, 3, 5)))

    def garden(self):
        s = self.session
        source = s.turns[-1].ambient_signal if s.turns else GARDEN_DEFAULTS
        auto = {k: source[k] for k in GARDEN_DEFAULTS}
        if not s.turns and s.condition == Study2Condition.BASELINE_EMOTION_ONLY:
            auto["mist"] = BASELINE_NEUTRAL_MIST
        auto["stage"] = 4 if s.session_status == "ready" else self.stage
        result = auto | self.preview
        if self.lock_growth_stage:
            result["stage"] = self.locked_stage
        return result

    def garden_preview(self, data):
        if self.live:
            raise ValueError("真机模式禁止视觉预演覆盖")
        if data.get("reset") is True and len(data) == 1:
            if not self.preview:
                return
            self.preview, self.preset = {}, None
            self.resume_receipt()
            if not self.receipt:
                self.arm()
            return
        if self.session.session_status not in ("running", "ready"):
            raise ValueError("请新建会话")
        if "preset" in data:
            if (data.keys() - {"preset", "demo_preset"} or data.get("demo_preset", True) is not True
                    or data["preset"] not in PRESETS):
                raise ValueError("预设无效")
            self.preset = data["preset"]
            self.preview = dict(PRESETS[self.preset][0], stage=self.preview.get("stage", 4))
        else:
            patch = dict(data)
            if isinstance(patch.get("mist"), str):
                patch["mist"] = {"low": .06, "moderate": .50, "high": .92}.get(patch["mist"])
            validate_garden(patch)
            if not patch or (self.lock_growth_stage and "stage" in patch):
                raise ValueError("请先解除阶段锁定或选择其他通道")
            self.preview.update(patch)
            if patch.keys() - {"stage"}:
                self.preset = None
        # Do not generate automatic observation turns while previewing.
        self.deadline = None
        if self.receipt and self.receipt_paused_at is None:
            self.receipt_paused_at = self.clock()

    def resume_receipt(self):
        # Exclude time hidden by demo fixtures from caption latency.
        if self.receipt and self.receipt_paused_at is not None:
            revision, origin = self.receipt
            pause = self.clock() - self.receipt_paused_at
            self.receipt = (revision, origin + pause)
            self.sent_at += pause
        self.receipt_paused_at = None

    def growth_lock(self, data):
        locked = data.get("lock_growth_stage")
        if type(locked) is not bool or data.keys() - {"lock_growth_stage","stage"}:
            raise ValueError("锁定参数无效")
        stage = data.get("stage", self.garden()["stage"])
        validate_garden({"stage":stage})
        if locked:
            self.locked_stage = stage
        elif self.lock_growth_stage:
            self.stage_floor = max(self.stage_floor, self.locked_stage)
        self.lock_growth_stage = locked
        self.session.lock_growth_stage = locked
        self.session.locked_stage = self.locked_stage
        self.preview.pop("stage", None)
        if not self.preview:
            self.resume_receipt()
        if not self.live and not self.preview and not self.receipt and self.deadline is None:
            self.arm()

    def update_metrics(self, data):
        if (set(data) != {"fps","frame_ms"} or
                any(type(x) not in (int,float) or not 0 < x <= 10000 for x in data.values())):
            raise ValueError("无效性能样本")
        with self.changed:
            self.metrics = (self.clock(), dict(data))
            if self.session.session_status == "running" and not self.preview:
                self._fps_samples.append((data["fps"], data["frame_ms"]))
                self.session.fps_summary = summarize_fps(self._fps_samples)

    def read_metrics(self):
        sample = self.metrics
        return sample[1] if sample and self.clock()-sample[0] < 5 else {}

    def publish(self):
        self.revision += 1
        if self.receipt:
            self.receipt = (self.revision, self.receipt[1])
        self.changed.notify_all()

    def view(self, public):
        s = self.session
        if not public:
            return s.export() | {"garden": dict(self.garden(), preview=bool(self.preview),
                demo_preset=bool(self.preset), preset=self.preset, lock_growth_stage=self.lock_growth_stage),
                "metrics": self.read_metrics(), "hardware": self.health()}
        screen = s.session_status if s.session_status in ("running", "ready") else "ended"
        turn = s.turns[-1] if s.turns else None
        if self.preview:
            # A detached display fixture cannot acknowledge or edit a real turn.
            turn = {"verbal_reply": PRESETS[self.preset][1] if self.preset else None}
            if s.turns:
                turn["ambient_signal"] = s.turns[-1].ambient_signal
        view = project_participant_payload(turn, screen=screen, pulse=self.pulse, garden=self.garden())
        # Receipt is transport metadata only. No method, session id or turn data.
        view["pending"] = self.receipt is not None and screen == "running" and not self.preview
        return view

    def health(self):
        status = self.live.health() if self.live else dict(camera="disabled", mic="disabled")
        return dict(status, mode=self.mode, llm_backend=self.realizer.backend,
                    llm_model=self.realizer.model, lock_llm_model=self.realizer.lock_model,
                    show_camera_preview=self.show_camera_preview)

    def camera_preview(self, *, public=True):
        if not self.live or (public and not self.show_camera_preview):
            return {"visible": False}
        return {"visible": True, "show_on_participant": self.show_camera_preview} | self.live.visual.preview()

    def can_observe(self):
        s = self.session
        if s.session_status != "running" or self.preview or self.receipt or not s.turns:
            return False
        # One final silent observation after a displayed care turn can only withdraw.
        last = s.turns[-1]
        if (self.state.last_passive and self.state.last_delivered == "TENTATIVE"
                and last.guardrail_flags.get("proactive_care")):
            return (not self.state.resting and not self.state.exited and last.error is None
                    and last.delivery.get("caption") == "displayed" and last.session_id == s.session_id)
        return self.state.allows_auto_silence and displayed_active(s)

    def decide(self, event, observation, fusion, *, automatic):
        s = self.session
        return transition(self.state, event, observation, fusion, s.condition, s.config,
                          mechanisms=s.mechanisms, session=s, automatic=automatic)

    def arm(self):
        self.deadline = None
        eligible = self.can_observe()
        if self.live:
            self.live.silence.start = self.clock() if eligible and self.live.idle() else None
        elif eligible:
            self.deadline = self.clock() + self.config.passive_silence_window_s

    def tick(self):
        if self.live:
            self.live.tick()
            return
        with self.changed:
            if self.deadline is not None and self.clock() >= self.deadline:
                self.deadline = None
                if not self.can_observe():
                    return
                self.run_scene("silence", automatic=True)
                self.publish()

    def cancel_pending(self):
        self.receipt_paused_at = None
        if self.receipt:
            turn = self.session.turns[-1]
            turn.delivery["caption"] = "superseded"
            turn.guardrail_state["after"] = asdict(self.state.guard)
            if turn.boundary["user_initiated"] and turn.defer_mode == "none" and not turn.error:
                self.session.growth_count -= 1
            self.pending_state = None
            self.receipt = None

    def seen(self, revision):
        if self.preview or not self.receipt or revision != self.receipt[0]:
            return
        s = self.session
        turn = s.turns[-1]
        self.state = self.pending_state
        self.pending_state = None
        turn.delivery.update(caption="displayed", at=utc())
        now = self.clock()
        turn.timing_ms["display"] = round((now-self.receipt[1])*1000, 2)
        turn.timing_ms["display_ms"] = round((now-self.sent_at)*1000, 3)
        turn.timing_ms["total_turn_ms"] = round((now-self.receipt[1])*1000, 3)
        if turn.session_id == s.session_id and turn.guarded_mode == "CONFIRM" and turn.error is None:
            self.state = replace(self.state, guard=replace(self.state.guard, consecutive_confirm_count=1))
            turn.guardrail_state["after"]["consecutive_confirm_count"] = 1
        self.receipt = None
        self.pulse = 0.
        asked = bool(turn.error is None and contains_question(turn.verbal_reply))
        self.state = replace(self.state, last_delivered=turn.guarded_mode, last_question=asked)
        s.record("displayed", turn_id=turn.turn_id)
        self.arm()
        self.publish()

    def run_scene(self, scene, text="", automatic=False):
        if self.live:
            raise ValueError("真机模式禁止模拟场景")
        if scene not in SCENES or not isinstance(text, str) or len(text) > 1200:
            raise ValueError("无效情境或发言")
        s = self.session
        if s.session_status != "running":
            raise ValueError("请先从参与端开始体验")
        start = self.clock()
        phrase, _, volume = SCENES[scene]
        if scene == "custom":
            phrase = text.strip()
            if not phrase:
                raise ValueError("请输入模拟发言")
        passive = scene == "silence"
        if passive and self.receipt:
            raise ValueError("字幕尚未确认显示，请打开参与端")
        kind = "silence" if passive else "initiated" if scene == "visual" else "speech"
        elapsed = self.config.passive_silence_window_s if passive else self.config.vad_utterance_end_s
        ev = Event(kind, phrase, elapsed if kind != "initiated" else 0.)
        obs = demo_observation(scene)
        fusion = fuse_observation(obs)
        result = self.decide(ev, obs, fusion, automatic=automatic)
        if result is None:
            self.reject(kind, "state_gate")
            if automatic:
                self.deadline = None
                return
            raise ValueError("已在静默中，请模拟再次开口")
        decision, inp = result
        self.preview, self.preset = {}, None
        cues = build_cues(decision, fusion.affect, obs.evidence, text=phrase, passive=passive, unclear=scene == "unclear")
        history = delivered_history(s.turns, s.session_id)
        prepared = self.clock()
        reply = self.realizer.generate(
            decision.guarded_mode, decision.defer_mode, phrase, cues, history, len(s.turns),
            no_question=bool(decision.flags.get("question_suppressed")),
        )
        generation_ms = round((self.clock()-prepared)*1000, 3)
        timing = {"prepare": round((prepared-start)*1000, 3), "generation_ms": generation_ms,
                  "generation": generation_ms, "display": None}
        self.commit(ev, decision, inp, fusion, reply, cues, volume, scene, automatic,
                    [asdict(item) for item in obs.evidence], timing, start)

    def commit(self, ev, decision, inp, fusion, reply, cues, volume, scene, automatic,
               modalities, timing, start, visual_meta=None, *, generation_id=None, merged_segments=1):
        """Called under changed only for the current session. No network or model work."""
        s = self.session
        passive = ev.kind == "silence"
        self.cancel_pending()
        self.deadline = None
        # The frozen wrapper predicts a count. Commit it only on the matching seen receipt.
        next_state = replace(decision.next_state, guard=replace(
            decision.next_state.guard, consecutive_confirm_count=0))
        decision.guard_state["after"]["consecutive_confirm_count"] = 0
        # Pending speech must not consume a guard or re-arm the timer until seen.
        if reply.text:
            self.pending_state = next_state
        elif not reply.error or passive:
            self.state = next_state
        if next_state.exited:
            s.session_status = "participant_exited"
        u = fusion.uncertainty
        if not passive and decision.defer_mode == "none" and not next_state.exited and reply.error is None:
            s.growth_count += 1
        signal = ambient_signal(s.condition, fusion.affect.valence, volume, decision,
                                arousal=fusion.affect.arousal, uncertainty=u, stage=self.stage)
        measurement = {
            "synthetic": self.mode == "demo", "H": u.predictive_entropy,
            "C": inp.cross_modal_disagreement if inp else None,
            "q_fus": u.signal_quality, "data_coverage": u.data_coverage, "cues": cues,
            "input": inp.to_dict() if inp else None,
            "modalities": modalities, "visual_meta": visual_meta,
            "reasons": list(decision.reasons),
            "token_usage": reply.token_usage,
            "llm_model": reply.llm_model,
        }
        if generation_id is not None:
            measurement.update(generation_id=generation_id, merged_segments=merged_segments)
        trajectory = {"scene": scene, "input_kind": ev.kind, "automatic": automatic,
                      "simulated_window": passive and not automatic, "volume": volume,
                      "valence": fusion.affect.valence, "arousal": fusion.affect.arousal,
                      "growth_count": self.growth_count, "locked_stage": self.locked_stage,
                      "rejected_events": len(s.rejected_events),
                      "lock_growth_stage": self.lock_growth_stage, "stage": self.stage}
        t = Turn(condition=s.condition, config=s.config, mechanisms=s.mechanisms, session_id=s.session_id,
                 session_status=s.session_status, voided=s.voided, turn_id=len(s.turns)+1,
                 boundary={"user_initiated": not passive, "receptive": inp.receptive if inp else False,
                           "elapsed_s": ev.seconds, "face_absent_continuous": ev.face_absent_continuous,
                           "resting": next_state.resting},
                 transcript=ev.text, observation=measurement, core_mode=decision.core_mode,
                 guarded_mode=decision.guarded_mode, mode_changed=decision.mode_changed,
                 guardrail_flags=decision.flags, guardrail_state=decision.guard_state,
                 defer_mode=decision.defer_mode, verbal_reply=reply.text, ambient_signal=signal,
                 journey=trajectory, delivery={"caption": "error" if reply.error is not None else
                                                "pending" if reply.text else "not_requested"},
                 timing_ms=timing,
                 llm_called=reply.llm_called, error=reply.error)
        if reply.fallback:
            t.delivery["fallback"] = t.observation["fallback"] = reply.fallback
        project_participant_payload(t)
        s.turns.append(t)
        s.record("turn", turn_id=t.turn_id, **trajectory)
        self.pulse = volume
        if reply.text:
            self.sent_at = self.clock()
            self.receipt = (self.revision+1, start)
        else:
            self.arm()

    def control(self, action, data):
        with self.changed:
            s = self.session
            if self.live and action in ("scene", "pulse", "garden_preview"):
                raise ValueError("真机模式禁止模拟场景、音量和视觉预演覆盖")
            if action == "seen":
                self.seen(data.get("revision"))
                return
            if action == "garden_preview":
                self.garden_preview(data)
            elif action == "growth_lock":
                self.growth_lock(data)
            elif action == "camera":
                if not self.live:
                    raise ValueError("仅真机模式支持摄像头控制")
                if "show_camera_preview" in data:
                    if type(data["show_camera_preview"]) is not bool:
                        raise ValueError("无效显示开关")
                    self.show_camera_preview = data["show_camera_preview"]
                if data.get("switch") is True:
                    self.live.visual.cycle_camera()
            elif action == "camera_switch":
                if not self.live or not self.show_camera_preview:
                    raise ValueError("摄像头小窗未启用")
                self.live.visual.cycle_camera()
            elif action == "start":
                if s.session_status != "ready" or data.get("revision") != self.revision:
                    raise ValueError("会话已更换，请重新进入")
                s.session_status = "running"
                s.llm_model, s.lock_llm_model = self.realizer.model, self.realizer.lock_model
                s.record("started", config_check=dict(
                    llm_model=s.llm_model, lock_llm_model=s.lock_llm_model,
                    condition=s.condition.value, mode=s.mode, llm_backend=s.llm_backend,
                    lock_growth_stage=s.lock_growth_stage, locked_stage=s.locked_stage, stage=self.stage,
                    **asdict(s.config), policy_core_version=s.policy_core_version,
                    study2_config_version=s.study2_config_version, mechanisms=asdict(s.mechanisms),
                    realizer_version=s.realizer_version))
                self.arm()
            elif action == "new":
                condition = Study2Condition(data.get("condition", s.condition))
                self.cancel_pending()
                if s.session_status == "running":
                    s.session_status = "closed"
                s.record("archived")
                self.archives[s.session_id] = s
                self.reset(condition)
            elif action in ("stop", "void"):
                if self.live:
                    self.live.invalidate_session()
                self.preview, self.preset = {}, None
                self.cancel_pending()
                self.deadline = None
                previous = s.session_status
                if action == "void":
                    s.voided = True
                    s.session_status = "voided"
                elif previous in ("ready", "running"):
                    s.session_status = "emergency_stopped"
                s.record(action, previous_status=previous)
            elif action == "scene":
                self.run_scene(data.get("scene", ""), data.get("text", ""))
            elif action == "pulse" and s.session_status == "running":
                level = data.get("volume", .98)
                if type(level) not in (float, int) or not 0 <= level <= 1:
                    raise ValueError("音量超出范围")
                self.pulse = level
                if not self.preview:
                    s.record("pulse", volume=level)
            else:
                raise ValueError("当前不可执行")
            self.publish()

    def export(self, session_id=None):
        with self.changed:
            s = self.session
            if session_id and session_id != s.session_id:
                s = self.archives[session_id]
            os.makedirs(self.directory, mode=0o700, exist_ok=True)
            name = f"{s.session_id}-{time.time_ns()}.json"
            body = encode(s.export())
            with (self.directory / name).open("xb") as out:
                out.write(body)
            return name, body


ROUTES = {"/": "index.html", "/researcher": "researcher.html",
          "/garden_mapper.js": "garden_mapper.js", "/garden_renderer.js": "garden_renderer.js",
          "/orb.js": "orb.js", "/desk.js": "desk.js", "/style.css": "style.css"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_bytes(self, body, mime="application/json", code=200, name=None):
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(body)))
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        host = self.headers.get("Host", "")
        return host in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}") and (
            self.headers.get("Origin") in (None, "http://"+host))

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        path = urlsplit(self.path).path
        app = self.server.app
        if path in ROUTES:
            file = WEB / ROUTES[path]
            body = file.read_bytes()
            if path == "/" and app.live:
                sensors = "、".join(name for name, enabled in (
                    ("摄像头", app.live.visual.enabled), ("麦克风", app.live.audio.enabled)) if enabled)
                note = ("点击开始后，系统将在本机启用" + sensors + "感知。" if sensors
                        else "当前摄像头与麦克风均已关闭。")
                note += "原始音视频不上传，单句转写所需临时录音会在处理后删除。"
                note += ('仅将转写文本、粗略线索与脱敏上下文摘要发送至云端生成回复。'
                         if app.realizer.backend == "live" else "当前只使用本地测试回复，不调用云服务。")
                stop = ("可随时说「结束」或示意研究者中止。" if app.live.audio.enabled
                        else "请随时示意研究者中止。")
                body = (body.split(b"<!-- consent -->")[0] +
                        f'<p>{note}</p><p class="demo">{stop}</p>'.encode() +
                        body.split(b"<!-- /consent -->")[1])
            self.send_bytes(body, {".html":"text/html", ".js":"text/javascript",
                                                ".css":"text/css"}[file.suffix])
        elif path in ("/events", "/researcher/events"):
            self.stream(app, path == "/events")
        elif path == "/researcher/health":
            self.send_bytes(encode(app.health()))
        elif path in ("/api/camera_preview", "/researcher/camera_preview"):
            self.send_bytes(encode(app.camera_preview(public=path == "/api/camera_preview")))
        elif path == "/researcher/metrics":
            self.send_bytes(encode(app.read_metrics()))
        elif path in ("/api/display", "/researcher/state"):
            with app.changed:
                body = encode(app.view(path == "/api/display"))
            self.send_bytes(body)
        else:
            self.send_error(404)

    def stream(self, app, public):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        revision = -1
        try:
            while True:
                with app.changed:
                    app.changed.wait_for(lambda: app.closed or app.revision != revision, timeout=4)
                    if app.closed:
                        return
                    if app.revision == revision:
                        frame = b": tick\n\n"
                    else:
                        revision = app.revision
                        frame = f"id: {revision}\ndata: ".encode()+encode(app.view(public))+b"\n\n"
                self.wfile.write(frame)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return

    def do_POST(self):
        if not self.local() or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16384:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError
            if self.path == "/api/metrics":
                self.server.app.update_metrics(data)
                return self.send_bytes(b'{"ok":true}')
            if self.path == "/researcher/export":
                name, body = self.server.app.export(data.get("session_id"))
                return self.send_bytes(body, name=name)
            paths = {"/api/start":"start", "/api/seen":"seen", "/api/camera_switch":"camera_switch",
                     **{"/researcher/"+k:k for k in ("new","stop","void","scene","pulse",
                                                       "garden_preview","growth_lock","camera")}}
            if self.path not in paths:
                return self.send_error(404)
            self.server.app.control(paths[self.path], data)
            self.send_bytes(b'{"ok":true}')
        except (ValueError, KeyError, TypeError) as exc:
            self.send_bytes(encode({"error":str(exc) or "请求无效"}), code=400)
        except OSError:
            self.send_bytes(encode({"error":"无法写入导出目录"}), code=500)


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port=8770, **kwargs):
        self.app = Demo(**kwargs)
        super().__init__(("127.0.0.1", port), Handler)

    def service_actions(self):
        self.app.tick()

    def server_close(self):
        with self.app.changed:
            self.app.closed = True
            self.app.changed.notify_all()
        if self.app.live:
            self.app.live.close()
        super().server_close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "live"], default="demo")
    parser.add_argument("--camera-index", type=int)
    parser.add_argument("--mic-device", type=int)
    parser.add_argument("--visual-device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--no-mic", action="store_true")
    parser.add_argument("--llm-backend", choices=("auto", "live", "mock"), default="auto")
    parser.add_argument("--llm-model")
    parser.add_argument("--lock-llm-model", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lock-growth-stage", action=argparse.BooleanOptionalAction)
    parser.add_argument("--locked-stage", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--passive-silence-window-s", type=float, default=10.)
    parser.add_argument("--vad-utterance-end-s", type=float, default=1.8)
    parser.add_argument("--policy-profile", choices=("v1.0", "v1.1"), default="v1.0")
    for name in ("high-h-decoupling", "inconsistency-cue", "proactive-care", "show-camera-preview"):
        parser.add_argument("--" + name, action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    config = Study2Config(args.vad_utterance_end_s, args.passive_silence_window_s)
    if args.mode == "demo" and args.llm_backend == "live":
        parser.error("演示模式禁止使用云端服务")
    with DemoServer(args.port, config=config, mode=args.mode, llm_backend=args.llm_backend,
                    llm_model=args.llm_model, lock_llm_model=args.lock_llm_model,
                    policy_profile=args.policy_profile, high_h_decoupling=args.high_h_decoupling,
                    inconsistency_cue=args.inconsistency_cue, proactive_care=args.proactive_care,
                    show_camera_preview=args.show_camera_preview,
                    camera_index=args.camera_index, mic_device=args.mic_device,
                    visual_device=args.visual_device, no_camera=args.no_camera, no_mic=args.no_mic,
                    lock_growth_stage=args.lock_growth_stage, locked_stage=args.locked_stage) as server:
        if server.app.live:
            server.app.live.warmup()
        print(f"{args.mode.title()} http://127.0.0.1:{server.server_port}/  /researcher", flush=True)
        try:
            server.serve_forever(poll_interval=.1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
