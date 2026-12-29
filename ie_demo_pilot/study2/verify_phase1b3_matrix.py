"""Read-only Study 2 replay, 3-switch ablation and controlled acceptance matrix. No sensors or exports."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import re

from affective.models import AffectLabel
from affective.perception.adapter import build_observation_from_records, safe_fuse_records
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from ie_demo_pilot.policy_v1.policy_v1 import PolicyV1Input
from .audio_capture import SilenceEvent
from .contracts import Study2Condition, Study2Mechanisms
from .live_runner import cough_noise, unavailable_audio
from .policy_bridge import Event, decide_snapshot
from .realizer import Realizer, Reply, build_cues, build_messages, delivered_history
from .semantics import contains_question
from .server import Demo, HERE

ARMS = ("EmotionOnly", "Ours (Policy v1.0)", "Ours (Candidate v1.1)")
MODES = ("DIRECT", "TENTATIVE", "CONFIRM", "WAIT", "DEFER")
BASELINE_COHORT_7 = frozenset({
    "ac448eb4", "1dc6af09", "35edb930", "55835f1e", "9daad347", "05be2aa2", "11a2945d"
})
ABLATION_ARMS = (
    ("EmotionOnly", Study2Condition.BASELINE_EMOTION_ONLY, Study2Mechanisms.v1_0()),
    ("Ours v1.0 (0,0,0)", Study2Condition.OURS, Study2Mechanisms(False, False, False)),
    ("Ours +H_decouple (1,0,0)", Study2Condition.OURS, Study2Mechanisms(True, False, False)),
    ("Ours +inconsistency (0,1,0)", Study2Condition.OURS, Study2Mechanisms(False, True, False)),
    ("Ours +proactive_care (0,0,1)", Study2Condition.OURS, Study2Mechanisms(False, False, True)),
    ("Ours +H+inconsistency (1,1,0)", Study2Condition.OURS, Study2Mechanisms(True, True, False)),
    ("Ours Candidate v1.1 (1,1,1)", Study2Condition.OURS, Study2Mechanisms(True, True, True)),
)


def snapshots():
    by_id = {}
    for p in sorted((HERE / "exports").glob("*.json")):
        obj = json.loads(p.read_text())
        prefix = obj.get("session_id", "")[:8]
        if prefix in BASELINE_COHORT_7:
            by_id[prefix] = obj
    sessions = sorted(by_id.values(), key=lambda s: s["created_at"])
    rows = [t for s in sessions for t in s["turns"]]
    passive = sum(not t["boundary"]["user_initiated"] for t in rows)
    explicit = sum(t["defer_mode"].startswith("explicit") for t in rows)
    if (len(sessions), len(rows), passive, explicit) != (7, 80, 8, 2):
        raise ValueError("Expected the original 7 sessions / 70 active + 2 explicit + 8 passive")
    data = {s["session_id"][:8]: s["turns"] for s in sessions}
    if len(data) != 7 or any([t["turn_id"] for t in turns] != list(range(1, len(turns)+1))
                             for turns in data.values()):
        raise ValueError("Duplicate session or out-of-order turns")
    return data


def records(row):
    result = []
    for raw in row["observation"]["modalities"]:
        data = dict(raw, modality=PerceptionModality(raw["modality"]), source=PerceptionSource(raw["source"]),
                    mapped_scores={AffectLabel(k): v for k, v in raw["mapped_scores"].items()})
        result.append(PerceptionRecord(**data))
    return tuple(result)


def new_session(arm, *, condition=None, mechanisms=None):
    if mechanisms is not None:
        app = Demo(mechanisms=mechanisms)
        if condition == Study2Condition.BASELINE_EMOTION_ONLY:
            app.control("new", {"condition": Study2Condition.BASELINE_EMOTION_ONLY})
    else:
        app = Demo(policy_profile="v1.1" if arm == ARMS[2] else "v1.0")
        if arm == ARMS[0]:
            app.control("new", {"condition": Study2Condition.BASELINE_EMOTION_ONLY})
    app.control("start", {"revision": app.revision})
    return app


def run_turn(app, sample, *, archived=None, error=None):
    """Apply the production decision, realization, commit and matching display receipt."""
    utterance, items = sample
    passive = isinstance(utterance, SilenceEvent)
    ev = (Event("silence", "", utterance.elapsed_s, utterance.face_absent_continuous)
          if passive else Event("speech", utterance, app.config.vad_utterance_end_s))
    s = app.session
    fusion = safe_fuse_records(items)
    if archived is not None:
        # Scores in exported distributions are rounded. Use the actual logged policy
        # input, including its original receptive bit, for the fixed-cohort comparison.
        inp = PolicyV1Input(**archived["observation"]["input"])
        command = "none" if inp.receptive else archived["defer_mode"]
        decision = decide_snapshot(app.state, ev, build_observation_from_records(items), inp,
                                   s.condition, s.mechanisms, s, True, command, config=s.config)
    else:
        result = app.decide(ev, items, fusion, automatic=True)
        if result is None:
            return None
        decision, inp = result
    cues = build_cues(decision, fusion.affect, items, text=ev.text, passive=passive)
    history = delivered_history(s.turns, s.session_id)
    reply = (Reply(error=error) if error else app.realizer.generate(
        decision.guarded_mode, decision.defer_mode, ev.text, cues, history, len(s.turns),
        no_question=bool(decision.flags.get("question_suppressed"))))
    with app.changed:
        app.commit(ev, decision, inp, fusion, reply, cues, 0., "matrix", True,
                   [r.to_dict() for r in items], {}, app.clock())
        app.publish()
        app.seen(app.revision)
    return s.turns[-1]


def replay(data, arm, *, fixed=True, condition=None, mechanisms=None):
    counts = Counter()
    for rows in data.values():
        app = new_session(arm, condition=condition, mechanisms=mechanisms)
        prev_q = False
        for row in rows:
            boundary = row["boundary"]
            passive = not boundary["user_initiated"]
            if not fixed and passive and not app.can_observe():
                counts["state_gate"] += 1
                continue
            if not fixed and not passive and cough_noise(row["transcript"]):
                counts["COUGH_NOISE"] += 1
                continue
            elapsed = max(boundary["elapsed_s"], app.config.passive_silence_window_s) if passive else boundary["elapsed_s"]
            event = (SilenceEvent(elapsed, boundary["face_absent_continuous"])
                     if passive else row["transcript"])
            t = run_turn(app, (event, records(row)), archived=row if fixed else None, error=row["error"])
            if t is None:
                counts["state_gate"] += 1
                continue
            counts[t.guarded_mode] += 1
            counts["confirm_cap"] += t.guardrail_flags["confirm_cap"]
            counts["q_suppressed"] += bool(t.guardrail_flags.get("question_suppressed"))
            if t.delivery["caption"] == "displayed" and t.verbal_reply:
                asked = contains_question(t.verbal_reply)
                counts["questions_asked"] += int(asked)
                counts["consec_questions"] += int(prev_q and asked)
                prev_q = asked
            elif t.guarded_mode in ("WAIT", "DEFER"):
                prev_q = False
            if passive:
                if t.defer_mode == "implicit_silent":
                    counts["implicit_silent"] += 1
                elif t.delivery["caption"] == "displayed":
                    counts["passive_spoken"] += 1
                elif t.guarded_mode == "WAIT":
                    counts["quiet_wait"] += 1
                else:
                    raise ValueError("Unclassified passive event")
    return counts


def replay_table(data, fixed):
    print("Fixed 80 post-boundary snapshots" if fixed else "Current entry rules / 80 events")
    keys = (*MODES, "confirm_cap", "passive_spoken", "quiet_wait", "implicit_silent", "COUGH_NOISE", "state_gate")
    print("|arm|" + "|".join(keys) + "|")
    print("|---|" + "---:|" * len(keys))
    for arm in ARMS:
        c = replay(data, arm, fixed=fixed)
        if sum(c[k] for k in MODES) + c["COUGH_NOISE"] + c["state_gate"] != 80:
            raise ValueError("Incomplete replay")
        if arm != ARMS[0] and not all(c[k] for k in MODES[:3]):
            raise ValueError("Missing active mode")
        cells = [f"{c[k]} ({c[k]/80:.2%})" if k in MODES else str(c[k]) for k in keys]
        print("|" + arm + "|" + "|".join(cells) + "|")


def ablation_table(data, fixed):
    print("Ablation (Fixed 80 snapshots)" if fixed else "Ablation (Current entry rules / 80 events)")
    keys = (*MODES, "confirm_cap", "questions_asked", "consec_questions", "q_suppressed",
            "passive_spoken", "quiet_wait", "implicit_silent", "COUGH_NOISE", "state_gate")
    print("|arm|" + "|".join(keys) + "|")
    print("|---|" + "---:|" * len(keys))
    for label, cond, mech in ABLATION_ARMS:
        c = replay(data, label, fixed=fixed, condition=cond, mechanisms=mech)
        cells = [f"{c[k]} ({c[k]/80:.2%})" if k in MODES else str(c[k]) for k in keys]
        print("|" + label + "|" + "|".join(cells) + "|")


def distribution(**peaks):
    rest = (1 - sum(peaks.values())) / (len(AffectLabel) - len(peaks))
    return {label: peaks.get(label.value, rest) for label in AffectLabel}


def paired(template, visual, audio, text, qualities=(.9, .5, .78), sentence="我今天挺开心的。"):
    items = tuple(replace(r, raw_scores={}, model_name="controlled pair", mapped_scores=d or r.mapped_scores,
                          signal_quality=q if d else 0., available=d is not None,
                          missing_reason=None if d else "NO_FACE_IN_16_FRAMES",
                          transcript=sentence if r.modality == PerceptionModality.TEXT else None)
                  for r, d, q in zip(template, (visual, audio, text), qualities, strict=True))
    return sentence, items


def scenarios(data, *, extended=False):
    def source(prefix, n, phrase=None):
        row = data[prefix][n-1]
        original = records(row)
        if phrase is None:
            return row["transcript"], original
        return phrase, (*original[:2], replace(original[2], transcript=phrase))

    def story(n, phrase=None):
        return source("05be2aa2", n, phrase)

    positive = source("11a2945d", 2)
    contrast = source("11a2945d", 3)
    distress = story(8)
    silence = SilenceEvent(10., False), (story(4)[1][0], *unavailable_audio("PASSIVE_SILENCE"))
    d = distribution
    template = positive[1]
    sad_face = replace(template[0], raw_scores={}, model_name="controlled sad",
                       mapped_scores=d(sadness=.54, disgust=.18), signal_quality=.76, available=True)
    sad_silence = SilenceEvent(10., False), (sad_face, *unavailable_audio("PASSIVE_SILENCE"))
    base_cases = {
        1: ([], positive),
        2: ([], source("1dc6af09", 18)),
        3: ([], contrast),
        4: ([], source("11a2945d", 4)),
        5: ([], source("11a2945d", 3, "我今天其实一点都不觉得开心。")),
        6: ([story(7)], distress),
        7: ([story(i) for i in (7, 8, 9, 10, 11)] +
            [story(15, text) for text in ("阳光照进屋里了。", "我把窗户打开了。", "今天就在家待着。")],
            story(12)),
        8: ([], source("9daad347", 18)),
        9: ([], silence),
        10: ([story(15, "今天在家待着。")], silence),
        11: ([], story(3, "你觉得我的心情怎么样？")),
        12: ([], story(15)),
        13: ([], paired(template, d(joy=.62), d(joy=.95), d(joy=.81))),
        14: ([], paired(template, None, d(joy=.92), d(joy=.81))),
        15: ([], paired(template, d(anger=.60, sadness=.20), d(sadness=.95), d(joy=.81))),
        16: ([], paired(template, d(joy=.36, neutral=.28), d(neutral=.75, joy=.20),
                        d(joy=.78), (1., .20, .35))),
    }
    if not extended:
        return base_cases
    base_cases.update({
        17: ([], paired(template, d(joy=.47, disgust=.23), d(joy=.72, anger=.20),
                        d(sadness=.81), (.73, .76, .78), sentence="我很难过呀。")),
        18: ([story(15, "今天事情有点多。")], sad_silence),
        19: ([story(15, "谢谢你陪我，我现在心里好受多了。")], silence),
        20: ([story(15, "哎，没事，你不用管我，我就是太开心了而已。")], sad_silence),
        21: ([], paired(template, d(joy=.62), d(joy=.95), d(joy=.81))),
        22: ([], paired(template, d(anger=.60, sadness=.20), d(sadness=.95), d(joy=.81))),
    })
    return base_cases


def check(n, arm, app, t, history, backend, items):
    base, candidate = arm == ARMS[0], arm == ARMS[2]
    expected_map = {
        1: "DIRECT", 2: "CONFIRM", 3: "CONFIRM", 4: "TENTATIVE",
        5: "CONFIRM", 6: "TENTATIVE", 7: "CONFIRM", 8: "CONFIRM",
        9: "WAIT", 10: "WAIT", 11: "CONFIRM", 12: "DEFER",
        13: "DIRECT", 14: "TENTATIVE", 15: "CONFIRM", 16: "CONFIRM",
        17: "CONFIRM", 18: "WAIT", 19: "WAIT", 20: "WAIT",
        21: "DIRECT", 22: "CONFIRM",
    }
    expected = expected_map[n]
    if base and n != 12:
        expected = "DIRECT"
    if candidate and n in (7, 8, 9, 11, 16, 17, 18):
        expected = "TENTATIVE"
    core = "CONFIRM" if not base and n == 4 else "WAIT" if candidate and n in (9, 18) else expected
    spoken = expected not in ("WAIT", "DEFER")
    obs, flags, reply = t.observation, t.guardrail_flags, t.verbal_reply or ""
    cues = obs["cues"]
    h, c = obs["H"], obs["C"]
    # S03's original top-1 is NEUTRAL. Keep the high-C CONFIRM but no polarity cue.
    pos_contrast = candidate and n in (4, 15, 22)
    neg_contrast = candidate and n == 17
    contrast = pos_contrast or neg_contrast
    compact = re.sub(r"\s+", "", reply)
    checks = {
        "mode": (t.core_mode, t.guarded_mode, t.mode_changed) == (core, expected, core != expected),
        "defer": t.defer_mode == ("explicit_silent" if n == 12 else "none"),
        "delivery": t.delivery["caption"] == ("displayed" if spoken else "not_requested"),
        "reply": bool(reply) == spoken and not t.error and "fallback" not in t.delivery,
        "length": not spoken or (
            0 < len(compact) <= 85 and (
                backend != "live" or reply.rstrip().endswith(("。", "！", "？", "!", "?", "～", "~", "…", "”", "」"))
            )
        ),
        "backend": t.llm_called == (spoken and backend == "live"),
        "cap": flags["confirm_cap"] == (not base and n == 4),
        "contrast": ("跨模态一致性" in cues) == contrast and ("回应原则" in cues) == contrast,
        "decoupling": bool(flags.get("high_h_decoupled")) == (candidate and n in (7, 8, 11, 16, 17)),
        "care": bool(flags.get("proactive_care")) == (candidate and n in (9, 18)),
    }
    if history and contains_question(history[-1][1]) and spoken:
        checks["no_consec_question"] = (
            not contains_question(reply)
            and (t.guarded_mode == "TENTATIVE" or bool(flags.get("question_suppressed")))
        )
    if n == 3 and candidate:
        checks["neutral_high_C"] = flags.get("disagreement_kind") == "general"
    if backend == "live" and spoken:
        checks["locked_model"] = obs.get("llm_model") == "qwen3.6-plus" and app.realizer.lock_model
        checks["style"] = not re.search("稳稳接住|自然流淌|唤我|便|亦|安住|允许情绪流淌|承载着重量", compact)
        checks["sensory"] = not re.search("看你|听你声音|听见你笑|听到你笑|笑声|皱眉|嘴角|眼神|微笑|叹气", compact)
    if pos_contrast:
        high_key = bool(re.search(r"为你(?:感到)?高兴|替你(?:感到)?高兴|沾沾喜气|小确幸|太棒了", reply))
        nuanced = backend != "live" or bool(
            re.search(r"累|紧绷|疲惫|沉|复杂|勉强|没那么轻松|松一口气|别的事|别的感受|别的情绪|揣着|藏着|缓|压着", reply)
        )
        checks["low_commitment"] = (
            "整体情感倾向" not in cues and "反话" not in reply and not high_key and nuanced
        )
    if neg_contrast:
        checks["reverse_contrast"] = (
            flags.get("disagreement_kind") == "negative_vs_positive"
            and "整体情感倾向" not in cues
            and not contains_question(reply)
            and not re.search(r"装难过|骗我|假装难过|开玩笑吧", reply)
            and (backend != "live" or bool(re.search(r"难过|不好受|委屈|难受|心里|硬撑|强撑", reply)))
        )
    if n == 5:
        checks["negation"] = cues.get("整体情感倾向") != "偏轻快积极" and "你很开心" not in reply
    if n == 7:
        prompt = build_messages(t.guarded_mode, t.transcript, cues, history)
        context = json.loads(prompt[-1]["content"])["最近对话"]
        words = "".join(item["原话摘要"] for item in context)
        checks["history"] = len(context) == 8 and all(w in words for w in ("摔", "湿", "手机"))
        checks["recall"] = all(w in reply for w in ("摔", "湿", "手机"))
    if n == 8:
        checks["support"] = bool(re.search("抱|陪|在呢|辛苦|不容易|心疼|难受|累|委屈|安慰|我在", reply))
    if n == 11:
        checks["uncertain"] = not re.search("你(?:一定|肯定|现在很|看起来很)", reply)
    if n in (9, 10, 18, 19, 20):
        if expected == "WAIT":
            signal = t.ambient_signal
            checks["presence"] = (signal["glow"], signal["posture"], app.state.resting) == (.78, "rest", False)
        elif base:
            checks["pause"] = len(compact) <= 85
        else:
            checks["statement"] = "当前情境" in cues and not contains_question(reply)
            checks["cooldown"] = (app.state.passive_used and app.can_observe()
                                  and app.state.guard.passive_cooldown_turns_remaining == 2)
    if n in (13, 14, 15, 16):
        visual = build_observation_from_records(items).evidence[0]
        checks["distribution"] = {
            13: h < .69 and c < .35,
            14: not visual.available and h < .75 and c < .35,
            15: h >= .75 and c >= .55 and (visual.valence or 0) < -.35,
            16: h >= .78 and c < .35 and (visual.valence or 0) > 0,
        }[n]
    if n in (21, 22):
        checks["question_suppressed"] = bool(flags.get("question_suppressed")) and not contains_question(reply)
    return [name for name, ok in checks.items() if not ok]


def matrix(data, backend, *, extended=False, llm_model=None, lock_llm_model=False):
    if backend == "live" and not (extended and llm_model == "qwen3.6-plus" and lock_llm_model):
        raise ValueError("Live audit requires --scenarios-extended --llm-model qwen3.6-plus --lock-llm-model")
    cases = scenarios(data, extended=extended)
    for arm in ARMS:
        sessions = {}
        for n, (context, sample) in cases.items():
            if n in (4, 9):
                app = sessions[3 if n == 4 else 6]
            else:
                app = new_session(arm)
                for earlier in context:
                    run_turn(app, earlier)
                if n in (21, 22):
                    seed_sample = cases[15 if n == 21 else 13][1]
                    app.realizer = Realizer("live", transport=lambda _m: "最近遇到什么顺心的事了吗？")
                    seeded = run_turn(app, seed_sample)
                    if not app.state.last_question or not contains_question(seeded.verbal_reply):
                        raise ValueError("Missing displayed question seed")
            sessions[n] = app
            app.realizer = Realizer(backend, model=llm_model, lock_model=lock_llm_model)
            history = delivered_history(app.session.turns, app.session.session_id)
            eligible = n not in (9, 10, 18, 19, 20) or app.can_observe()
            t = run_turn(app, sample)
            failures = check(n, arm, app, t, history, backend, sample[1])
            if not eligible:
                failures.append("silence_not_armed")
            extra = {}
            if n in (9, 18) and arm == ARMS[2] and not t.error:
                second = run_turn(app, sample)
                extra["next_silence"] = [second.guarded_mode, second.defer_mode, second.delivery["caption"]]
                if (second.guarded_mode != "WAIT" or second.defer_mode != "none"
                        or second.verbal_reply or second.llm_called or app.can_observe() or app.state.resting):
                    failures.append("repeat")
            yield dict(scenario=f"S{n:02d}", arm=arm, core_mode=t.core_mode, guarded_mode=t.guarded_mode,
                       defer_mode=t.defer_mode, verbal_reply=t.verbal_reply, delivery=t.delivery["caption"],
                       check_pass=not failures, failed=failures, error=t.error, fallback=t.delivery.get("fallback"),
                       llm_model=t.observation["llm_model"], chars=len(re.sub(r"\s+", "", t.verbal_reply or "")),
                       H=round(t.observation["H"], 4), C=t.observation["C"], flags=t.guardrail_flags, **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-80", action="store_true")
    parser.add_argument("--ablation-80", action="store_true")
    parser.add_argument("--scenarios-16", action="store_true")
    parser.add_argument("--scenarios-extended", action="store_true")
    parser.add_argument("--llm-backend", choices=("mock", "live"), default="mock")
    parser.add_argument("--llm-model")
    parser.add_argument("--lock-llm-model", action="store_true")
    args = parser.parse_args()
    if args.llm_backend == "live" and not (
            args.scenarios_extended and args.llm_model == "qwen3.6-plus" and args.lock_llm_model):
        parser.error("Live audit requires --scenarios-extended --llm-model qwen3.6-plus --lock-llm-model")
    if not (args.replay_80 or args.ablation_80 or args.scenarios_16 or args.scenarios_extended):
        parser.error("select --replay-80, --ablation-80, --scenarios-16 and/or --scenarios-extended")
    data = snapshots()
    if args.replay_80:
        for fixed in (True, False):
            replay_table(data, fixed)
    if args.ablation_80:
        for fixed in (True, False):
            ablation_table(data, fixed)
    if args.scenarios_16 or args.scenarios_extended:
        total = 66 if args.scenarios_extended else 48
        passed = 0
        for row in matrix(data, args.llm_backend, extended=args.scenarios_extended, llm_model=args.llm_model,
                          lock_llm_model=args.lock_llm_model):
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if row["error"]:
                raise SystemExit("Generation failed: " + row["error"])
            passed += row["check_pass"]
        print(f"Matrix ({args.llm_backend}): {passed}/{total}")
        if passed != total:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
