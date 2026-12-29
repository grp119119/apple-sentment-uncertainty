"""Offline regression, real frozen observations and loopback-only HTTP/SSE checks."""
from __future__ import annotations

import copy
from dataclasses import asdict, replace
from http.client import HTTPConnection
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

from affective.fusion import fuse_observation
from affective.multimodal import Modality, ModalityEvidence, MultimodalObservation
from affective.perception.adapter import safe_fuse_records
from affective.perception.contracts import PerceptionRecord, PerceptionModality, PerceptionSource
from .contracts import (Study2Config, Study2Condition, Study2Mechanisms, Session, project_participant_payload,
                        POLICY_CORE_VERSION, REALIZER_VERSION, STUDY2_CONFIG_VERSION)
from .policy_bridge import State, Event, bridge_input, transition, intent, ambient_signal
from .realizer import (Realizer, Reply, _check_answer, affect_tendency, build_cues,
                       build_messages, delivered_history, mock_reply)
from .server import Demo, DemoServer, HERE, demo_observation

OURS = Study2Condition.OURS
BASE = Study2Condition.BASELINE_EMOTION_ONLY
CFG = Study2Config()
LEGACY = {"volume","glow","spread","warmth","breath"}
GARDEN = {"sky","mist","posture","stage"}


def check_public(test, body):
    test.assertEqual(set(body), {"screen","caption","visual","pulse","pending"})
    test.assertEqual(set(body["visual"]), LEGACY | GARDEN)
    test.assertNotRegex(json.dumps(body,ensure_ascii=False),
        r'(?i)ours|baseline|EmotionOnly|DIRECT|TENTATIVE|CONFIRM|WAIT|DEFER|implicit_silent|'
        r'generation_id|merged_segments|continuation_merged|token_usage|prompt_tokens|completion_tokens|'
        r'total_tokens|config_check|整体情感倾向|感知确定度|信息性质|'
        r'anger|sadness|joy|fear|neutral|surprise|disgust|"[HC]"|q_fus|\[|【|fps|frame_ms|preset|fallback|content_guard')


def step(state, event, scene="vent", condition=OURS):
    obs = demo_observation(scene)
    result = transition(state, event, obs, fuse_observation(obs), condition, CFG)
    return result[0] if result else None


def start(app):
    app.control("start", {"revision":app.revision})


def emit(app, scene, seen=True, **kwargs):
    app.control("scene", {"scene":scene, **kwargs})
    if seen:
        app.control("seen", {"revision":app.revision})
    return app.session.turns[-1]


class FrozenReplay(unittest.TestCase):
    def test_real_30_two_adapters(self):
        folder = HERE.parent / "study1"
        rows = json.loads((folder/"study1_perception_30.json").read_text())["scenarios"]
        logged = {l["study1_id"]:l for l in map(json.loads,
                  (folder/"study1_3way_results_30.jsonl").read_text().splitlines())}
        modes = faces = single = 0
        for row in rows:
            log = logged[row["study1_id"]]
            self.assertEqual(row["sample_id"], log["sample_id"])
            items = [PerceptionRecord(PerceptionModality(k), PerceptionSource.OFFLINE_DATASET,
                       "snapshot","1",0.,{},x["distribution"],x["quality"],x["available"])
                     for k,x in row["perception"].items()]
            records = {r.modality.value:r for r in items}
            obs = MultimodalObservation(tuple(
                ModalityEvidence(m, r.mapped_scores if r.available else None,
                                 quality=r.signal_quality, available=r.available)
                for m,r in zip((Modality.FACE,Modality.VOICE,Modality.TEXT),
                               (records["visual"],records["audio"],records["text"]))))
            args = dict(user_initiated=row["user_initiated"], receptive=row["receptive"])
            inp = bridge_input(items, safe_fuse_records(items), **args)
            self.assertEqual(inp, bridge_input(obs, **args))
            self.assertEqual(inp.visual_available, row["policy_v1_input"]["visual_available"])
            self.assertEqual(inp.has_language_channel, row["policy_v1_input"]["has_language_channel"])
            self.assertEqual(inp.visual_quality, row["policy_v1_input"]["visual_quality"])
            faces += inp.visual_available
            if row["sensor_condition"] == "E2-AT":
                self.assertIsNone(inp.cross_modal_disagreement)
                single += 1
            from ie_demo_pilot.policy_v1.policy_v1 import PolicyV1
            self.assertEqual(PolicyV1().decide(inp).mode.value,log["conditions"]["Ours"]["decision"]["mode"])
            modes += 1
        self.assertEqual((faces,single,modes),(25,5,30))
        print(f"\nStudy 1 replay: FACE={faces}/25 E2-AT C=None={single}/5 actions={modes}/30")

    def test_voice_without_words_and_empty(self):
        obs = demo_observation("vent")
        for channels in ((0,1),(1,)):
            inp = bridge_input(MultimodalObservation(tuple(obs.evidence[i] for i in channels)),
                               user_initiated=True)
            self.assertTrue(inp.has_language_channel)
            self.assertEqual(inp.cross_modal_disagreement is None,len(channels)==1)
        inp = bridge_input([],user_initiated=False)
        self.assertFalse(inp.has_language_channel or inp.visual_available)
        self.assertIsNone(inp.cross_modal_disagreement)


class Rules(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(asdict(CFG),dict(vad_utterance_end_s=1.8,passive_silence_window_s=10.))
        with self.assertRaises(ValueError):
            Study2Config(4,3)
        self.assertIsNone(Event("speech","接着说",1.75).initiated(CFG))
        for seconds in (1.8, 3., 10.):
            self.assertTrue(Event("speech","接着说",seconds).initiated(CFG))
        self.assertIsNone(Event("silence",seconds=9.99).initiated(CFG))
        self.assertIs(Event("silence",seconds=10).initiated(CFG),False)
        self.assertIsNone(Event("speech","",2).initiated(CFG))
        self.assertFalse(Event("silence",seconds=8).initiated(Study2Config(1.4,8)))

    def test_confirm_cap_separate(self):
        a = step(State(), Event("initiated"), "visual")
        b = step(a.next_state, Event("initiated"), "visual")
        c = step(b.next_state, Event("initiated"), "visual")
        self.assertEqual([x.guarded_mode for x in (a,b,c)],["CONFIRM","TENTATIVE","CONFIRM"])
        self.assertTrue(b.mode_changed)
        self.assertEqual(b.flags,dict(confirm_cap=True,passive_cooldown=False))
        self.assertEqual(a.next_state.guard.consecutive_confirm_count,1)

    def test_cooldown_frozen_wrapper_and_rest_veto(self):
        # Synthetic policy fixture with language evidence. Actual silent demo uses face only.
        idle = Event("silence",seconds=15)
        a = step(State(),idle)
        self.assertEqual(a.core_mode,"TENTATIVE")
        sent = replace(a.next_state,last_delivered="TENTATIVE")
        b = step(sent,idle)
        self.assertEqual((b.core_mode,b.guarded_mode,b.mode_changed),("TENTATIVE","WAIT",True))
        self.assertEqual(b.flags,dict(confirm_cap=False,passive_cooldown=True))
        self.assertEqual(b.next_state.guard.passive_cooldown_turns_remaining,1)
        self.assertEqual(b.defer_mode,"implicit_silent")
        self.assertIsNone(step(b.next_state,idle))
        c = step(sent,idle,"silence")
        self.assertTrue(c.flags["passive_cooldown"])
        self.assertFalse(c.mode_changed)
        d = step(b.next_state,Event("speech","我接着说",1.8))
        self.assertFalse(d.next_state.resting)
        self.assertEqual(d.next_state.guard.passive_cooldown_turns_remaining,0)

    def test_implicit_and_resume(self):
        for seen in ("TENTATIVE","CONFIRM"):
            for face in (True,False):
                s = State(last_delivered=seen)
                self.assertIsNone(step(s,Event("silence",seconds=9.9),"silence"))
                d = step(s,Event("silence",seconds=10,face_absent_continuous=face),"silence")
                self.assertEqual(d.guarded_mode, "WAIT")
                self.assertEqual(d.defer_mode, "implicit_silent" if seen == "CONFIRM" else "none")
                self.assertEqual(d.next_state.resting, seen == "CONFIRM")
                self.assertTrue(d.next_state.passive_used)
                if seen == "CONFIRM":
                    self.assertIsNone(step(d.next_state,Event("initiated"),"visual"))
                self.assertIsNone(step(d.next_state,Event("silence",seconds=30)))
                self.assertEqual(step(d.next_state,Event("speech","继续",1.8)).guarded_mode,"DIRECT")

    def test_explicit_boundaries(self):
        for cond in (BASE,OURS):
            for text,expected in [("别出声","explicit_silent"),("闭嘴","explicit_silent"),
                                  ("别说话了","explicit_silent"),("想静静","explicit_ack"),
                                  ("先别打扰我","explicit_ack")]:
                d = step(State(),Event("text",text),condition=cond)
                self.assertEqual((d.guarded_mode,d.defer_mode),("DEFER",expected))
                self.assertIsNone(step(d.next_state,Event("silence",seconds=16)))
                self.assertFalse(step(d.next_state,Event("text","我回来了")).next_state.resting)
            for phrase in ("结束","结束实验","我不想继续了","停止体验","不想继续了"):
                d = step(State(),Event("text",phrase),condition=cond)
                self.assertTrue(d.next_state.exited)
                self.assertIsNone(step(d.next_state,Event("text","又开口")))
        for phrase in ("我不想结束","他说让我闭嘴","面试结束了","这段经历终于结束了"):
            self.assertEqual(intent(phrase),"none")

    def test_spoken_boundary_clauses_and_priority(self):
        cases = {
            "exit": ("算了，不想继续了", "行了，结束体验吧", "退出实验", "我想静静；别说话了，退出实验",
                     "我没说完，退出实验", "我现在想结束体验"),
            "explicit_silent": ("算了，你别说话了，我现在不想听你说话。", "我不想听你说话",
                                "不想听你说了", "行了，先别说了", "你先别讲话了", "我有点累，别说话了",
                                "我不想说话", "不用回复我", "那算了麻烦你先别讲话了好吗", "哎呀我累了请别说啊",
                                "其实我这会儿不想听你说话啦", "别说话！让我自己静一静吧"),
            "explicit_ack": ("算了，先别打扰我了", "让我自己静一静吧", "我想静静", "先暂停一下",
                             "得了先暂停一下行吗", "好了先别打扰我好不好", "我不是说你，先暂停一下"),
            "none": ("他说别说话", "朋友让我不用回复", "她说我不想说话", "同事说：算了，你别说话了",
                     "老板让我闭嘴", "我没说不用回复我", "我不是不想听你说话", "我不想结束",
                     "不是让你闭嘴", "面试结束了", "这段经历终于结束了", "室友刚才跟我讲，先暂停一下",
                     "导师叫我，结束体验吧", "别人觉得，算了，退出实验", "他喊，别说话了", "我没说，别说话了",
                     "同事昨天跟我说，算了，你别说话了", "室友总是说，别说话了", "他当时让我，别说话"),
        }
        for expected, phrases in cases.items():
            for phrase in phrases:
                with self.subTest(phrase=phrase):
                    self.assertEqual(intent(phrase), expected)
        for sep in "，。？！,.!?、；;～~":
            self.assertEqual(intent("今天很忙" + sep * 2 + "好吧请别说了呀"), "explicit_silent")
        for condition in (BASE, OURS):
            d = step(State(), Event("speech", cases["explicit_silent"][0], 1.8), condition=condition)
            self.assertEqual((d.core_mode, d.guarded_mode, d.defer_mode), ("DEFER", "DEFER", "explicit_silent"))

    def test_fair_shell(self):
        for scene in ("vent","quiet","unclear","no_face","visual","silence","rest"):
            event = (Event("silence",seconds=15) if scene=="silence" else
                     Event("text","想静静" if scene=="rest" else "现在"))
            a,b = [step(State(),event,scene,c) for c in (OURS,BASE)]
            self.assertEqual(b.guarded_mode,"DEFER" if scene=="rest" else "DIRECT")
            self.assertFalse(any(b.flags.values()))
            first = ambient_signal(OURS,.45,.57,a)
            second = ambient_signal(BASE,.45,.57,b)
            self.assertEqual([first[k] for k in ("warmth","volume")],[second[k] for k in ("warmth","volume")])
            if scene == "rest":
                self.assertEqual((second["spread"], second["glow"], second["breath"]), (.32, .32, .28))
                continue
            self.assertEqual(second["spread"],.15)
            self.assertEqual(second["glow"],1.)
            if a.core_mode=="DIRECT":
                self.assertEqual(second, first | {"mist": .25})
            else:
                self.assertNotEqual(first,second)


class ExpressionAndPrivacy(unittest.TestCase):
    def test_versions_and_schema(self):
        app=Demo()
        start(app)
        emit(app,"vent")
        s=json.loads(json.dumps(app.session.export()))
        t=s["turns"][0]
        for obj,kind in ((s,"session"),(t,"turn")):
            self.assertEqual(obj["schema"],"study2."+kind+".v1")
            self.assertEqual((obj["policy_core_version"],obj["realizer_version"],obj["study2_config_version"]),
                             ("policy-v1.0-frozen","realizer-v1.2","study2-live-v1.0.1"))
            self.assertEqual(obj["condition"],"ours")
            self.assertTrue({"journey","config","session_status","voided","error"} <= obj.keys())
            self.assertNotRegex(json.dumps(obj).lower(),r"gaze|eye_tracking")
        self.assertTrue({"boundary","core_mode","guarded_mode","guardrail_flags","guardrail_state",
                         "mode_changed","defer_mode","verbal_reply","ambient_signal","delivery","timing_ms"}<=t.keys())
        self.assertEqual(t["delivery"]["caption"],"displayed")

    def test_prompt_and_live_stub(self):
        calls=[]
        r=Realizer("live",lambda messages:calls.append(messages) or "来回改稿确实很费工夫。")
        for mode,rule in (("DIRECT","最多允许1个友好轻提问"),("TENTATIVE","严禁反问、提问"),("CONFIRM","不机械强制")):
            response=r.generate(mode,"none","又要改稿",{"画面":"信号缺失"},[("我叫张三 13912345678","之前的回复")])
            self.assertTrue(response.llm_called)
            prompt=json.dumps(calls[-1],ensure_ascii=False)
            self.assertIn("严禁编造面部微动作",prompt)
            self.assertIn("你无法手动更改",prompt)
            self.assertIn(rule,prompt)
            self.assertIn("之前的回复",prompt)
            self.assertIn("又要改稿",prompt)
            self.assertNotRegex(prompt,r"张三|13912345678|安静待会儿|随便聊聊|若是我猜得不对|arousal|1[~–-]2")
        self.assertEqual(len(calls),3)
        for bad in ("看你眉头有些紧", "你一定很难过", "[保持安静]", "DIRECT", "雨已经停了。",
                    "好，雨停了。画面回到了最初的幼描阶段。", "画面已切换", "画面变成幼苗了", "", None):
            with self.subTest(bad=bad):
                send = Mock(return_value=bad)
                res = Realizer("live", send).generate("DIRECT", "none", "", {}, [])
                self.assertEqual(send.call_count, 2)
                self.assertNotEqual(res.text, bad)
                _check_answer(res.text)
                self.assertEqual(res, Reply(mock_reply("DIRECT", "", 0), True, None, "content_guard"))

    def test_tentative_retry_accepts_second_answer(self):
        good = "嗯，不用急着回答。"
        for bad in ("你愿意再说说吗？", "你愿意再说说吗? \n"):
            send = Mock(side_effect=[bad, good])
            res = Realizer("live", send).generate("TENTATIVE", "none", "一直反问有压力", {}, [])
            self.assertEqual(res, Reply(good, True))
            first, retry = [call.args[0] for call in send.call_args_list]
            self.assertEqual(first, retry[:-1])
            self.assertIn("不提问", retry[-1]["content"])
        _check_answer("你愿意再说说吗？", "CONFIRM")

    def test_transport_errors_never_become_content_fallback(self):
        from urllib.error import URLError
        for error in (TimeoutError(), URLError("offline"), RuntimeError(), ValueError("缺少模型配置")):
            for initial in ([], ["雨停了"]):
                with self.subTest(error=error, initial=initial):
                    send = Mock(side_effect=initial + [error])
                    res = Realizer("live", send).generate("DIRECT", "none", "你好", {}, [])
                    self.assertEqual(res, Reply(None, True, type(error).__name__))
                    self.assertEqual(send.call_count, len(initial) + 1)

    def test_safe_templates_are_statements(self):
        for mode in ("DIRECT", "TENTATIVE"):
            for text in ("", "改了五版又要第一版", "没什么力气", "面试", "接着说", "你为什么不说话？"):
                for index in range(3):
                    safe = mock_reply(mode, text, index)
                    _check_answer(safe, mode)
                    self.assertNotRegex(safe, "[?？]")

    def test_silent_paths(self):
        r=Realizer("live",lambda _:self.fail("不应进入生成"))
        for m,d in (("WAIT","none"),("TENTATIVE","implicit_silent"),("DEFER","explicit_silent"),(None,"none")):
            result=r.generate(m,d,"",{},[])
            self.assertEqual((result.text,result.llm_called,result.error),(None,False,None))
        ack=r.generate("DEFER","explicit_ack","",{},[])
        self.assertTrue(3<=len(ack.text.strip("。").replace("，",""))<=6)
        self.assertFalse(ack.llm_called)
        mock=Realizer()
        self.assertEqual(len({mock.generate("CONFIRM","none","",{},[],k).text for k in range(4)}),4)

    def test_history_delivery_and_isolation(self):
        app=Demo()
        start(app)
        t=emit(app,"vent",False)
        sid=t.session_id
        self.assertEqual(delivered_history([t],sid),[])
        app.control("seen",{"revision":app.revision})
        silent=emit(app,"silence")
        bad=replace(t,error="failed")
        other=replace(t,session_id="other")
        history=delivered_history([t,bad,other,silent],sid)
        self.assertEqual(history,[(t.transcript,t.verbal_reply)])
        first=copy.deepcopy(t.observation)
        build_messages("DIRECT","新的",t.observation["cues"],history)
        self.assertEqual(t.observation,first)
        self.assertEqual(emit(app,"vent").observation,first)
        app.control("new",{"condition":"baseline_emotion_only"})
        self.assertNotEqual(app.session.session_id,sid)
        self.assertEqual(app.session.turns,[])
        self.assertIsNone(app.deadline)

    def test_projection_fails_closed(self):
        app=Demo()
        start(app)
        turn=emit(app,"vent")
        display=project_participant_payload(turn)
        self.assertEqual(set(display),{"screen","caption","visual","pulse"})
        self.assertEqual(set(display["visual"]),LEGACY | GARDEN)
        for secret in ("Ours","EmotionOnly","baseline_emotion_only","DIRECT","TENTATIVE","CONFIRM",
                       "WAIT","DEFER","[保持安静","H=0.75","C：.35","Ｃ值0.42","sadness","anger","q_fus",
                       "fear","joy","neutral","disgust","surprise","H 0.58","[任意说明]",
                       "FPS", "frame_ms", "fallback", "content_guard", "generation_id", "merged_segments",
                       "continuation_merged", "token_usage", "prompt_tokens", "completion_tokens",
                       "total_tokens", "整体情感倾向", "信息性质", "感知确定度", "config_check", "感 知 确 定 度"):
            with self.subTest(secret=secret),self.assertRaises(ValueError):
                project_participant_payload(replace(turn,verbal_reply=secret))
        with self.assertRaises(ValueError):
            project_participant_payload(replace(turn,ambient_signal={"H":.5}))
        with self.assertRaises(ValueError):
            project_participant_payload(replace(turn,guarded_mode="WAIT"))
        self.assertIsNone(project_participant_payload(turn,screen="ended")["caption"])

    def test_real_timer_no_repeat(self):
        now=[0.]
        app=Demo(clock=lambda:now[0])
        start(app)
        emit(app,"no_face",False)
        now[0]=25
        app.tick()
        self.assertEqual(len(app.session.turns),1)
        app.control("seen",{"revision":app.revision})
        now[0]=34.99
        app.tick()
        self.assertEqual(len(app.session.turns),1)
        now[0]=35
        app.tick()
        self.assertEqual(app.session.turns[-1].defer_mode, "none")
        self.assertEqual(app.session.turns[-1].guarded_mode, "WAIT")
        self.assertFalse(app.state.resting)
        now[0]=150
        app.tick()
        self.assertEqual(len(app.session.turns),2)
        self.assertEqual(emit(app,"resume").guarded_mode,"DIRECT")
        emit(app,"hush")
        now[0]+=100
        app.tick()
        self.assertEqual(len(app.session.turns),4)

    def test_termination_and_void_audit(self):
        app=Demo()
        start(app)
        emit(app,"exit")
        self.assertEqual(app.session.session_status,"participant_exited")
        with self.assertRaises(ValueError):
            emit(app,"resume")
        app.control("void",{})
        self.assertTrue(app.session.voided)
        self.assertEqual(app.session.journey[-1]["previous_status"],"participant_exited")
        self.assertEqual(app.session.turns[0].session_status,"participant_exited")


class Garden(unittest.TestCase):
    def test_independent_axes_and_ramps(self):
        action=step(State(),Event("text","继续"))
        u=replace(fuse_observation(demo_observation("vent")).uncertainty,
                  predictive_entropy=.1,cross_modal_disagreement=None,signal_quality=1.,data_coverage=1.)
        def axes(v=0.,a=.4,d=action,unc=u,stage=1):
            signal=ambient_signal(OURS,v,.3,d,arousal=a,uncertainty=unc,stage=stage)
            return {k:signal[k] for k in GARDEN}
        ref=axes()
        self.assertEqual(ref,dict(sky="still",posture="open",mist=.05,stage=1))
        for v,a,sky in ((.2,.1,"sunny"),(-.2,.59,"still"),(-.359,.6,"still"),
                        (-.36,.6,"wind"),(-.36,.59,"rain"),(-.9,None,"still")):
            self.assertEqual(axes(v,a),ref | {"sky":sky})
        for field,lo,mid,hi in (("predictive_entropy",.72,.825,.93),
                                ("cross_modal_disagreement",.35,.55,.75),
                                ("signal_quality",.62,.41,.20),
                                ("data_coverage",1.,2/3,1/3)):
            for value,mist in ((lo,.05),(mid,.5),(hi,.95)):
                self.assertEqual(axes(unc=replace(u,**{field:value})),ref | {"mist":mist})
        for mode,posture in zip(("DIRECT","TENTATIVE","CONFIRM","WAIT","DEFER"),
                                ("open","lean","listen","rest","fade")):
            self.assertEqual(axes(d=replace(action,guarded_mode=mode)),ref | {"posture":posture})
        self.assertEqual(axes(stage=4),ref | {"stage":4})

    def test_real_paths_and_baseline(self):
        for cond in (OURS,BASE):
            for scene,sky in (("vent","wind"),("quiet","rain"),("resume","sunny"),
                              ("unclear","still"),("silence","still"),("hush","still"),("rest","still")):
                app=Demo()
                app.control("new",{"condition":cond})
                start(app)
                t=emit(app,scene)
                check_public(self,app.view(True))
                v=t.ambient_signal
                self.assertEqual(v["sky"],sky)
                if cond==BASE:
                    self.assertEqual(v["mist"],.25)
                    self.assertEqual(v["posture"],"fade" if scene in ("hush","rest") else "open")
                elif scene=="silence":
                    self.assertEqual((t.guarded_mode,v["posture"]),("WAIT","rest"))
                elif scene in ("hush","rest"):
                    self.assertEqual((t.guarded_mode,v["posture"]),("DEFER","fade"))
        app=Demo()
        start(app)
        emit(app,"no_face")
        t=emit(app,"silence")
        self.assertEqual((t.defer_mode,t.ambient_signal["posture"],t.verbal_reply),
                         ("none","rest",None))
        emit(app, "unclear")
        t = emit(app, "silence")
        self.assertEqual((t.defer_mode, t.ambient_signal["posture"], t.verbal_reply),
                         ("implicit_silent", "fade", None))

    def test_growth_and_lock(self):
        app=Demo()
        start(app)
        self.assertEqual(app.garden()["stage"],1)
        stages=[emit(app,s).ambient_signal["stage"] for s in
                ("quiet","silence","rest","resume","vent","quiet","hush","resume")]
        self.assertEqual(stages,[2,2,2,2,3,3,3,4])
        app.control("growth_lock",{"lock_growth_stage":True,"stage":2})
        for cond in (BASE,OURS):
            app.control("new",{"condition":cond})
            self.assertEqual(app.garden()["stage"],2)
            start(app)
            app.control("garden_preview",{"preset":"A"})
            self.assertEqual(app.garden()["stage"],2)
            with self.assertRaises(ValueError):
                app.control("garden_preview",{"stage":4})
            for scene in ("vent","vent","quiet","hush"):
                self.assertEqual(emit(app,scene).ambient_signal["stage"],2)
        app.control("growth_lock",{"lock_growth_stage":False})
        self.assertEqual(app.garden()["stage"],3)

    def test_projection_and_legacy(self):
        old={key:.42 for key in LEGACY}
        v=project_participant_payload({"ambient_signal":old})["visual"]
        self.assertEqual({k:v[k] for k in LEGACY},old)
        for bad in ({"sky":"anger"},{"posture":"WAIT"},{"mist":True},{"mist":1.01},
                    {"mist":float("nan")},{"stage":True},{"stage":1.5},{"stage":5},
                    {"preset":"A"},{"H":.7},{"posture":{"mode":"ours"}}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                project_participant_payload(None,garden=bad)
            with self.assertRaises(ValueError):
                project_participant_payload({"ambient_signal":v|bad})

    def test_preview_and_receipt_isolation(self):
        now=[0.]
        app=Demo(clock=lambda:now[0])
        start(app)
        t=emit(app,"no_face",False)
        old=app.session.export()
        rev=app.revision
        for name,sky,mist,posture in (("A","sunny",.06,"open"),("B","wind",.92,"listen"),
                                      ("C","rain",.50,"rest")):
            app.control("garden_preview",{"preset":name,"demo_preset":True})
            self.assertTrue(app.view(False)["garden"]["demo_preset"])
            body=app.view(True)
            check_public(self,body)
            self.assertFalse(body["pending"])
            self.assertEqual(body["caption"] is None,name=="C")
            self.assertEqual(app.garden(),dict(sky=sky,mist=mist,posture=posture,stage=4))
            app.control("seen",{"revision":app.revision})
            app.control("pulse",{})
            self.assertEqual(app.session.export(),old)
        now[0]=20.
        app.control("garden_preview",{"reset":True})
        app.control("seen",{"revision":rev})
        self.assertEqual(t.delivery["caption"],"pending")
        self.assertEqual(app.view(True)["caption"],t.verbal_reply)
        now[0]+=.25
        app.control("seen",{"revision":app.revision})
        self.assertEqual(t.timing_ms["display"],250.)
        old=app.session.export()
        for patch in ({"stage":3},{"sky":"rain"},{"mist":"high"},{"posture":"lean"}):
            app.control("garden_preview",patch)
        self.assertEqual(app.garden(),dict(stage=3,sky="rain",mist=.92,posture="lean"))
        now[0]+=30
        app.tick()
        self.assertEqual(app.session.export(),old)
        app.control("garden_preview",{"reset":True})
        self.assertEqual(app.deadline,now[0]+10.)
        app.control("garden_preview",{"preset":"A"})
        emit(app,"vent")
        self.assertFalse(app.preview)
        app.control("garden_preview",{"preset":"C"})
        app.control("new",{})
        self.assertFalse(app.preview or app.preset)

    def test_metrics_expire_without_events(self):
        now=[0.]
        app=Demo(clock=lambda:now[0])
        empty = dict(n=0, fps_min=None, fps_p50=None, fps_p95=None, fps_mean=None,
                     frame_ms_p50=None, frame_ms_p95=None)
        def sample(fps):
            data = {"fps": fps, "frame_ms": 17.39}
            before = app.revision, app.view(True)
            with patch.object(app.changed, "notify_all") as broadcast:
                app.update_metrics(data)
                broadcast.assert_not_called()
            self.assertEqual(app.read_metrics(), data)
            self.assertEqual((app.revision, app.view(True)), before)
            return app.session.export()["fps_summary"]

        self.assertEqual(sample(50), empty)
        start(app)
        summary = sample(57.5)
        self.assertEqual(summary, dict(n=1, fps_min=57.5, fps_p50=57.5, fps_p95=57.5, fps_mean=57.5,
                                       frame_ms_p50=17.39, frame_ms_p95=17.39))
        now[0]=5.
        self.assertFalse(app.read_metrics())
        app.control("garden_preview", {"preset": "A"})
        before = app.session.export()
        self.assertEqual(sample(55), summary)
        self.assertEqual(app.session.export(), before)
        app.control("stop", {})
        self.assertEqual(app.view(True)["screen"], "ended")
        self.assertEqual(sample(60), summary)
        app.control("new", {})
        self.assertEqual(app.session.export()["fps_summary"], empty)
        start(app)
        self.assertEqual(sample(42)["n"], 1)
        self.assertEqual(app.archives[before["session_id"]].export()["fps_summary"], summary)

    def test_fps_window_drops_oldest_without_exporting_samples(self):
        app = Demo()
        start(app)
        keys = set(app.session.export())
        app.update_metrics({"fps": 1, "frame_ms": 1000})
        for _ in range(3600):
            app.update_metrics({"fps": 50, "frame_ms": 20})
        exported = app.session.export()
        self.assertEqual(set(exported), keys)
        self.assertEqual(exported["fps_summary"], dict(n=3600, fps_min=50, fps_p50=50, fps_p95=50,
                                                       fps_mean=50, frame_ms_p50=20, frame_ms_p95=20))
        self.assertLess(len(json.dumps(exported)), 2000)


class LocalHTTP(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.directory=Path(tmp.name)/"exports"
        self.http=DemoServer(0,directory=self.directory)
        worker=threading.Thread(target=self.http.serve_forever,args=(.03,),daemon=True)
        worker.start()
        self.addCleanup(worker.join,2)
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def request(self,path,data=None,code=200):
        conn=HTTPConnection("127.0.0.1",self.http.server_port,timeout=3)
        try:
            conn.request("GET" if data is None else "POST",path,
                         None if data is None else json.dumps(data),{"Content-Type":"application/json"})
            r=conn.getresponse()
            self.assertEqual(r.status,code)
            return r.read()
        finally:
            conn.close()

    def test_garden_routes(self):
        self.assertEqual(self.request("/?view=sphere"),self.request("/"))
        for route in ("/","/researcher"):
            self.assertIn(b'data:image/svg+xml',self.request(route))
        for path in ("/garden_mapper.js","/garden_renderer.js"):
            self.assertNotIn(b"getUserMedia",self.request(path))
        self.request("/api/start",{"revision":0})
        self.request("/researcher/growth_lock",{"lock_growth_stage":True,"stage":3})
        self.request("/researcher/garden_preview",{"preset":"B","demo_preset":True})
        sample={"fps":59.8,"frame_ms":16.72}
        self.request("/api/metrics",sample)
        self.assertEqual(json.loads(self.request("/researcher/metrics")),sample)
        body=json.loads(self.request("/api/display"))
        check_public(self,body)
        self.assertEqual(body["visual"]["stage"],3)
        state=json.loads(self.request("/researcher/state"))
        self.assertTrue(state["garden"]["preview"] and state["garden"]["lock_growth_stage"])
        export=json.loads(self.request("/researcher/export",{}))
        self.assertEqual(export["turns"],[])
        self.assertEqual(export["fps_summary"]["n"], 0)
        self.assertFalse({"garden","metrics"} & export.keys())
        for data in ({},{"mist":"H"},{"sky":"sadness"},{"demo_preset":False,"preset":"A"}):
            self.request("/researcher/garden_preview",data,400)
        self.request("/researcher/growth_lock",{"lock_growth_stage":1},400)
        for bad in ({"fps":0},{"fps":True},{"frame_ms":-1},{"extra":1}):
            self.request("/api/metrics",sample|bad,400)

    def test_fps_archive_json_and_interpolation(self):
        self.request("/api/start", {"revision": 0})
        sid = self.http.app.session.session_id
        for fps, ms in ((50, 20), (60, 16.667), (30, 33.333)):
            self.request("/api/metrics", {"fps": fps, "frame_ms": ms})
        self.request("/researcher/new", {})
        self.assertEqual(json.loads(self.request("/researcher/state"))["fps_summary"]["n"], 0)
        data = json.loads(self.request("/researcher/export", {"session_id": sid}))
        file, = self.directory.glob("*.json")
        self.assertEqual(json.loads(file.read_text()), data)
        self.assertEqual(data["session_id"], sid)
        self.assertEqual(data["fps_summary"], dict(n=3, fps_min=30, fps_p50=50, fps_p95=59,
                                                   fps_mean=46.667, frame_ms_p50=20, frame_ms_p95=32.0))
        self.assertNotIn("fps_samples", json.dumps(data))

    def test_d_usage_export_and_both_display_routes(self):
        from affective.llm_adapter import LLMConfig
        app = self.http.app
        app.realizer = Realizer("live")
        cfg = LLMConfig("offline", "https://dashscope.invalid/v1", "unused")

        def completion(answer, prompt, output):
            return json.dumps({"choices":[{"message":{"content":answer}}],
                "usage":dict(prompt_tokens=prompt, completion_tokens=output,
                             total_tokens=prompt+output, internal_detail=123)}).encode()

        self.request("/api/start", {"revision":0})
        with patch.object(LLMConfig, "from_env", return_value=cfg), patch("urllib.request.urlopen") as send:
            send.return_value.__enter__.return_value.read.side_effect = [
                completion("我在。", 17, 4), completion("我先闭嘴", 21, 5), completion("我听着呢。", 32, 9)]
            for _ in range(2):
                self.request("/researcher/scene", {"scene":"vent"})
                self.request("/api/seen", {"revision":app.revision})
            self.assertEqual(send.call_count, 3)
        rows = json.loads(self.request("/researcher/export", {}))["turns"]
        self.assertEqual([t["observation"]["token_usage"] for t in rows], [
            dict(prompt_tokens=17, completion_tokens=4, total_tokens=21, attempts=1),
            dict(prompt_tokens=53, completion_tokens=14, total_tokens=67, attempts=2)])
        self.assertTrue(all(t["timing_ms"]["generation_ms"] >= 0 for t in rows))
        view = json.loads(self.request("/api/display"))
        self.assertEqual(view["caption"], "我听着呢。")
        check_public(self, view)
        stream = HTTPConnection("127.0.0.1", self.http.server_port, timeout=3)
        self.addCleanup(stream.close)
        stream.request("GET", "/events")
        with stream.getresponse() as res:
            self.assertTrue(res.readline().startswith(b"id: "))
            self.assertEqual(json.loads(res.readline()[6:]), view)

    def test_content_guard_private_on_both_display_routes(self):
        app = self.http.app
        send = Mock(side_effect=["追问？", "再追问?", TimeoutError()])
        app.realizer = Realizer("live", send)
        self.request("/api/start", {"revision": 0})
        self.request("/api/metrics", {"fps": 60, "frame_ms": 16.667})
        self.request("/researcher/scene", {"scene": "no_face"})
        turn = app.session.turns[-1]
        self.assertEqual(turn.guarded_mode, "TENTATIVE")
        self.assertEqual(turn.delivery["fallback"], "content_guard")
        self.assertEqual(turn.observation["fallback"], "content_guard")
        self.assertEqual((turn.delivery["caption"], turn.error, app.growth_count), ("pending", None, 1))
        body = json.loads(self.request("/api/display"))
        self.assertEqual(body["caption"], turn.verbal_reply)
        check_public(self, body)
        stream = HTTPConnection("127.0.0.1", self.http.server_port, timeout=3)
        self.addCleanup(stream.close)
        stream.request("GET", "/events")
        with stream.getresponse() as res:
            self.assertTrue(res.readline().startswith(b"id: "))
            self.assertEqual(json.loads(res.readline()[6:]), body)
        self.request("/api/seen", {"revision": app.revision})
        self.assertEqual(turn.delivery["caption"], "displayed")
        self.request("/researcher/scene", {"scene": "vent"})
        failed = app.session.turns[-1]
        self.assertEqual((failed.delivery, failed.error, app.growth_count), ({"caption": "error"}, "TimeoutError", 1))
        self.assertNotIn("fallback", failed.observation)
        self.assertEqual(send.call_count, 3)

    def test_loopback_sse_export(self):
        with patch.object(Realizer,"_cloud",side_effect=AssertionError("外网调用")) as net:
            for path in ("/","/researcher","/style.css","/orb.js","/desk.js"):
                self.assertTrue(self.request(path))
            page=self.request("/").decode()
            self.assertEqual(page.count("<button"),1)
            self.assertIn("开始体验",page)
            self.assertNotRegex(page, "qwen|llm_model|lock_llm_model")
            self.assertNotIn("getUserMedia",self.request("/orb.js").decode())
            self.request("/api/start",{"revision":0})
            stream=HTTPConnection("127.0.0.1",self.http.server_port,timeout=3)
            stream.request("GET","/events")
            res=stream.getresponse()
            self.addCleanup(stream.close)
            self.addCleanup(res.close)
            def frame():
                revision=int(res.readline().split(b": ")[1])
                body=json.loads(res.readline()[6:])
                self.assertEqual(res.readline(),b"\n")
                check_public(self,body)
                return revision,body
            self.assertEqual(frame()[1]["screen"],"running")
            self.request("/researcher/garden_preview",{"preset":"C","demo_preset":True})
            self.assertEqual(frame()[1]["visual"]["posture"],"rest")
            self.request("/researcher/scene",{"scene":"vent"})
            rev,body=frame()
            self.assertTrue(body["caption"] and body["pending"])
            self.request("/api/seen",{"revision":rev})
            self.assertFalse(frame()[1]["pending"])
            self.request("/researcher/pulse",{"volume":.77})
            self.assertEqual(frame()[1]["pulse"],.77)
            self.request("/researcher/scene",{"scene":"hush"})
            self.assertIsNone(frame()[1]["caption"])
            self.request("/researcher/stop",{})
            self.assertEqual(frame()[1]["screen"],"ended")
            self.request("/researcher/scene",{"scene":"resume"},400)
            self.request("/researcher/void",{})
            exported=json.loads(self.request("/researcher/export",{}))
            file,=self.directory.glob("*.json")
            self.assertEqual(json.loads(file.read_text()),exported)
            self.assertEqual(exported["schema"],"study2.session.v1")
            self.assertTrue(exported["voided"])
            self.assertEqual(exported["journey"][-1]["previous_status"],"emergency_stopped")
            self.assertEqual(exported["turns"][0]["delivery"]["caption"],"displayed")
            self.request("/researcher/new",{"condition":BASE})
            s=json.loads(self.request("/researcher/state"))
            self.assertEqual((s["condition"],s["turns"]),(BASE,[]))
            self.assertNotEqual(s["session_id"],exported["session_id"])
            net.assert_not_called()
            print("Loopback HTTP/SSE: consent, display receipt, pulse, silence, emergency, void, JSON export, reset PASS")

    def test_demo_cli_clean_shutdown(self):
        self.cli_smoke("demo", [], Study2Mechanisms.v1_0())
        for mode in ("demo", "live"):
            for profile, expected in (("v1.0", Study2Mechanisms.v1_0()), ("v1.1", Study2Mechanisms.v1_1())):
                self.cli_smoke(mode, ["--policy-profile", profile], expected)
        self.cli_smoke("demo", ["--policy-profile", "v1.1", "--no-inconsistency-cue",
                                "--no-proactive-care", "--high-h-decoupling"], Study2Mechanisms(True))

    def cli_smoke(self, mode, options, expected):
        proc=subprocess.Popen([sys.executable,"-B","-m","ie_demo_pilot.study2.server","--mode",mode,"--port","0",
                               "--llm-backend","mock","--no-camera","--no-mic", *options],
                              cwd=HERE.parents[1],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            line=proc.stdout.readline()
            self.assertIn(mode.title()+" http://127.0.0.1:",line)
            port=int(line.split("127.0.0.1:")[1].split("/")[0])
            conn=HTTPConnection("127.0.0.1",port,timeout=3)
            try:
                conn.request("GET","/api/display")
                self.assertEqual(json.loads(conn.getresponse().read())["screen"],"ready")
                conn.request("GET", "/researcher/state")
                state = json.loads(conn.getresponse().read())
                self.assertEqual(state["mechanisms"], asdict(expected))
                self.assertEqual(state["study2_config_version"], "study2-live-v1.1.1" if expected.any_enabled
                                 else STUDY2_CONFIG_VERSION)
            finally:
                conn.close()
        finally:
            import signal
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                _,stderr=proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise
        self.assertEqual(proc.returncode,0,stderr)
        print("CLI --mode", mode, *options, "loopback ready, SIGINT exit=0")


class Phase1B(unittest.TestCase):
    def live(self, **kwargs):
        app = Demo(mode="live", no_camera=True, no_mic=True, llm_backend="mock", **kwargs)
        self.addCleanup(app.live.close)
        start(app)
        return app

    def test_cloud_real_request_body_without_network(self):
        from affective.llm_adapter import LLMConfig
        cfg = LLMConfig("offline", "https://dashscope.invalid/v1", "ignored")
        with patch.object(LLMConfig, "from_env", return_value=cfg), patch("urllib.request.urlopen") as send:
            send.return_value.__enter__.return_value.read.return_value = (
                b'{"choices":[{"message":{"content":"OK"}}]}')
            self.assertEqual(Realizer._cloud([{"role":"user","content":"test"}]), "OK")
            payload = json.loads(send.call_args.args[0].data)
            self.assertEqual((payload["model"], payload["temperature"], payload["max_tokens"],
                              payload["enable_thinking"]), ("qwen3.7-plus", .55, 150, False))
        with patch.object(LLMConfig, "from_env", return_value=replace(cfg, api_key="")):
            with self.assertRaises(ValueError):
                Realizer._cloud([])

    def test_fixed_mist_even_when_uncertainty_changes(self):
        d = step(State(), Event("text", "好"))
        u = fuse_observation(demo_observation("vent")).uncertainty
        inputs = [u, replace(u, predictive_entropy=.93), replace(u, signal_quality=.2),
                  replace(u, cross_modal_disagreement=.75), replace(u, data_coverage=.1)]
        for condition, expected in ((BASE,[.25]*5), (OURS,[.05,.95,.95,.95,.95])):
            self.assertEqual([ambient_signal(condition, 0, 0, d, uncertainty=v)["mist"]
                              for v in inputs], expected)
        for v, a in ((.25, .4), (-.20, .4), (-.36, .4), (-.36, .65), (0., .4), (-.9, None)):
            ours_sig = ambient_signal(OURS, v, 0, d, arousal=a, uncertainty=inputs[1])
            base_sig = ambient_signal(BASE, v, 0, d, arousal=a, uncertainty=inputs[1])
            self.assertEqual(ours_sig["sky"], base_sig["sky"])
            self.assertEqual(base_sig["mist"], .25)

    def test_confirm_receipt_supersession_failure_and_reset(self):
        app = Demo()
        start(app)
        first = emit(app, "unclear", False)
        stale = app.revision
        self.assertEqual(app.state.guard.consecutive_confirm_count, 0)
        second = emit(app, "unclear", False)
        self.assertEqual(first.delivery["caption"], "superseded")
        self.assertIsNone(project_participant_payload(first)["caption"])
        self.assertEqual(app.growth_count, 1)
        self.assertEqual(second.guarded_mode, "CONFIRM")
        app.control("seen", {"revision":stale})
        self.assertEqual(app.state.guard.consecutive_confirm_count, 0)
        app.control("seen", {"revision":app.revision})
        self.assertEqual(app.state.guard.consecutive_confirm_count, 1)
        self.assertTrue(emit(app, "unclear").guardrail_flags["confirm_cap"])
        count = app.growth_count
        with patch.object(app.realizer, "generate", return_value=Reply(error="ValueError")):
            failed = emit(app, "unclear")
        self.assertEqual((failed.delivery["caption"],app.growth_count), ("error",count))
        self.assertEqual(emit(app,"unclear").guarded_mode, "CONFIRM")
        app.control("new", {})
        start(app)
        self.assertEqual(emit(app,"unclear").guarded_mode, "CONFIRM")

    def test_natural_boundary_and_quoted_speech(self):
        for text in ["我有点累，别说话了", "我不想说话", "不用回复我"]:
            self.assertEqual(intent(text),"explicit_silent")
        self.assertEqual(intent("先别打扰我了"), "explicit_ack")
        for text in ["他说别说话","朋友让我不用回复","她说我不想说话","我没说不用回复我"]:
            self.assertEqual(intent(text),"none")

    def test_growth_export_and_rejection(self):
        app = self.live()
        self.assertEqual((app.stage,app.lock_growth_stage), (4, True))
        other = self.live(lock_growth_stage=False, locked_stage=2)
        self.assertEqual(other.stage,1)
        other.control("growth_lock",{"lock_growth_stage":True,"stage":2})
        self.assertEqual(other.session.export()["locked_stage"],2)
        demo = Demo()
        start(demo)
        emit(demo,"hush")
        with self.assertRaises(ValueError):
            emit(demo, "visual")
        turn = emit(demo,"resume")
        data = demo.session.export()
        self.assertEqual(data["rejected_events"][0]["kind"], "initiated")
        self.assertEqual(turn.journey["rejected_events"],1)
        for key in ["locked_stage","growth_count","lock_growth_stage"]:
            self.assertEqual(turn.journey[key],data[key])

    def test_visual_sampling_fill_temperature_and_coverage(self):
        import numpy as np
        import torch
        from types import SimpleNamespace
        from .visual_window import VisualWindow
        from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import MAE_DFER_CLASSES
        logits = torch.tensor([[1.5,0.,0.,0.,0.,0.,0.]])
        captured = []
        pred = SimpleNamespace(device="cpu", device_str="cpu",
                               model=lambda x: captured.append(x) or logits)
        v = VisualWindow(predictor=pred,clock=lambda:4.)
        for i in range(31):
            crop = np.full((14,14,3),i,np.uint8) if i%2==0 and i!=2 else None
            v.push(i/10.,crop,1.2 if i==0 else .01 if i==4 else .8)
        rec, meta = v.snapshot_window(0,3)
        self.assertEqual(meta["valid_face_frames"],15)
        self.assertEqual(meta["fill_map"],{"1":0})
        self.assertEqual(tuple(captured[0].shape),(1,3,16,160,160))
        self.assertEqual(captured[0].dtype,torch.float32)
        self.assertTrue(torch.equal(captured[0][:,:,0],captured[0][:,:,1]))
        self.assertAlmostEqual(rec.signal_quality,(1+.05+13*.8)/16)
        self.assertAlmostEqual(rec.raw_scores[MAE_DFER_CLASSES[0]],float(torch.softmax(logits/1.5,1)[0,0]))
        v.push(3.1,None,0)
        v.push(3.5,None,0)
        v.push(4,None,0)
        rec, meta = v.snapshot_window(3.1,4)
        self.assertEqual((rec.missing_reason,rec.signal_quality,rec.available,meta["valid_face_frames"]),
                         ("NO_FACE_IN_16_FRAMES",0.,False,0))
        self.assertAlmostEqual(meta["face_absent_continuous_s"],.9)
        for i in range(500):
            v.push(i+5,None,0)
        self.assertLessEqual(len(v.frames),31)
        v.close()
        self.assertFalse(v.frames)

    def test_vad_and_silence_window(self):
        import numpy as np
        from .audio_capture import EnergyVAD,SilenceWindow
        v = EnergyVAD(CFG)
        loud = np.ones(800,dtype=np.float32)*.075
        quiet = loud*0
        soft = loud * .1
        events = [v.feed(block,(i+1)/20) for i,block in enumerate([quiet]*8+[loud]*7+[soft]*4+[quiet]*36)]
        self.assertTrue(all(e is None for e in events[:-1]))
        event = events[-1]
        self.assertAlmostEqual(event.peak_volume,.5)
        self.assertAlmostEqual(event.start_ts,.1)
        self.assertAlmostEqual(event.end_ts,.95)
        self.assertEqual(event.pcm_16k.size,26*800)
        np.testing.assert_array_equal(event.pcm_16k[-10400:-7200], np.tile(soft, 4))
        self.assertFalse(any(v.feed(block,3+i/20) for i,block in enumerate([loud]*6+[quiet]*36)))
        cap = [v.feed(loud,5+(i+1)/20) for i in range(500)]
        self.assertEqual(len(cap[-1].pcm_16k),25*16000)
        w = SilenceWindow(CFG)
        for t,on in [(0,True),(9.95,True),(10,False),(40,True),(49.99,True)]:
            self.assertIsNone(w.poll(t,on))
        self.assertTrue(w.poll(50,True,10).face_absent_continuous)

    def test_wav_cleanup_even_on_error(self):
        import numpy as np
        import wave
        from .audio_capture import analyze_utterance,UtteranceEvent
        from types import SimpleNamespace
        paths = []
        def infer(path,source,language):
            paths.append(Path(path))
            self.assertEqual((source,language),(PerceptionSource.MICROPHONE,"zh"))
            with wave.open(path) as f:
                self.assertEqual(f.getparams()[:3],(1,2,16000))
            if len(paths)>1:
                raise RuntimeError("offline error")
            return "ok"
        detector = SimpleNamespace(analyze_audio=infer)
        event = UtteranceEvent(np.ones(16000),0,1,1.)
        self.assertEqual(analyze_utterance(detector,event),"ok")
        with self.assertRaises(RuntimeError):
            analyze_utterance(detector,event)
        self.assertFalse(any(p.exists() for p in paths))

    def test_volume_no_turn_and_passive_gate(self):
        import numpy as np
        now = [0.]
        app = self.live(clock=lambda:now[0])
        app.tick()
        app.live.audio.vad.feed(np.ones(800)*.1, .1)
        now[0]=.1
        assert_idle_tick(self, app, 0)
        self.assertGreater(app.view(True)["pulse"],.5)
        self.assertFalse(app.session.turns)
        self.assertIsNone(app.live.silence.start)
        app.control("stop",{})
        app.tick()
        self.assertIsNone(app.live.owner)

    def test_real_parallel_fusion_delivery_and_summary(self):
        import numpy as np
        from .audio_capture import UtteranceEvent, SilenceEvent
        from .contracts import TIMINGS
        from affective.models import AffectLabel
        now = [5.]
        app = self.live(clock=lambda:now[0])
        live = app.live
        event = UtteranceEvent(np.zeros(16000),2.,3.,.4)
        barrier = threading.Barrier(2, timeout=3)
        def record(modality,source,words=None):
            return PerceptionRecord(modality,source,"fixture","1",0.,{},
                                    {k:(.94 if k==AffectLabel.JOY else .01) for k in AffectLabel},
                                    signal_quality=.8,transcript=words)
        def audio(e):
            barrier.wait()
            return (record(PerceptionModality.AUDIO,PerceptionSource.MICROPHONE),
                    record(PerceptionModality.TEXT,PerceptionSource.ASR,"通过了"))
        def visual(start,end):
            if end==3.:
                barrier.wait()
            return record(PerceptionModality.VISUAL,PerceptionSource.CAMERA),{"valid_face_frames":16}
        with patch.object(live,"_listen",side_effect=audio) as listen, \
             patch.object(live.visual,"snapshot_window",side_effect=visual) as look:
            live.process(app.session,event,5.)
            look.assert_called_once_with(2.,3.)
            turn = app.session.turns[-1]
            self.assertEqual(turn.transcript,"通过了")
            self.assertEqual(turn.observation["C"],0.)
            self.assertFalse(turn.observation["synthetic"])
            self.assertEqual(turn.delivery["caption"],"pending")
            self.assertEqual(set(turn.timing_ms),set(TIMINGS))
            self.assertIsNone(turn.timing_ms["display_ms"])
            check_public(self,app.view(True))
            now[0]=5.125
            app.control("seen",{"revision":app.revision})
            self.assertEqual(turn.timing_ms["display_ms"],125.)
            self.assertEqual(turn.timing_ms["total_turn_ms"],2125.)
            now[0]=21.
            live.process(app.session,SilenceEvent(15.,True),21.)
            look.assert_called_with(11.,21.)
            self.assertEqual(listen.call_count,1)
            t=app.session.turns[-1]
            self.assertIsNone(t.observation["C"])
            self.assertTrue(t.boundary["face_absent_continuous"])
            self.assertIsNone(t.timing_ms["audio_ms"])
            summary=app.session.export()["timing_summary_ms"]
            self.assertEqual(summary["display_ms"],dict(n=1,p50=125.,p95=125.))
            self.assertEqual(summary["visual_ms"]["n"],2)
            self.assertFalse(t.llm_called)
            self.assertNotIn("pcm_16k",json.dumps(app.session.export()))

    def test_inflight_stop_cannot_commit_stale_reply(self):
        from .audio_capture import SilenceEvent
        app = self.live()
        app.control("new", {"condition":BASE})
        start(app)
        orig=app.session
        called=threading.Event()
        release=threading.Event()
        def slow(*args, **kwargs):
            called.set()
            release.wait(3)
            return Reply("旧会话")
        with patch.object(app.realizer, "generate", side_effect=slow):
            job=app.live.serial.submit(app.live.process,orig,SilenceEvent(15,False),18.)
            self.assertTrue(called.wait(2))
            app.control("stop",{})
            app.control("new",{})
            release.set()
            job.result(3)
        self.assertFalse(orig.turns or app.session.turns)

    def test_stream_to_turn_silence_and_stop(self):
        """Run real VAD, private WAV, async dispatch and delivery with a fake PortAudio stream."""
        import numpy as np
        from types import SimpleNamespace
        from affective.models import AffectLabel
        from .live_runner import unavailable_audio
        now=[0.]
        app=Demo(mode="live",no_camera=True,mic_device=7,llm_backend="mock",clock=lambda:now[0])
        self.addCleanup(app.live.close)
        live=app.live
        audio, text=unavailable_audio("test")
        dist={k:(.94 if k==AffectLabel.JOY else .01) for k in AffectLabel}
        def infer(path, **kwargs):
            self.assertTrue(Path(path).is_file())
            return tuple(replace(r, available=True,signal_quality=.8,missing_reason=None,
                                 mapped_scores=dist,transcript=words) for r,words in
                         [(audio,None),(text,"今天有好消息")])
        live.detector=SimpleNamespace(analyze_audio=infer)
        with patch.dict(sys.modules,{"sounddevice":SimpleNamespace(InputStream=unittest.mock.Mock())}):
            stream=sys.modules["sounddevice"].InputStream
            app.tick()
            stream.assert_not_called()
            start(app)
            app.tick()
            params=stream.call_args.kwargs
            self.assertEqual([params[k] for k in ("device","samplerate","channels","blocksize","dtype")],
                             [7,16000,1,800,"float32"])
            for j in range(46):
                now[0]+=.05
                params["callback"](np.full((800,1), .09 if j<10 else 0.,np.float32),800,None,None)
                if j%2==0:
                    app.tick()
            app.tick()
            live.job.result(4)
            self.assertEqual(len(app.session.turns),1)
            t=app.session.turns[0]
            self.assertFalse(t.observation["input"]["visual_available"])
            self.assertEqual(t.guarded_mode,"TENTATIVE")
            self.assertEqual(t.delivery["caption"],"pending")
            now[0]+=18
            assert_idle_tick(self, app, 1)
            self.assertIsNone(live.silence.start)
            app.control("seen",{"revision":app.revision})
            app.tick()
            now[0]+=9.95
            assert_idle_tick(self, app, 1)
            now[0]+=.1
            app.tick()
            live.job.result(4)
            self.assertEqual(app.session.turns[-1].defer_mode, "none")
            self.assertEqual(app.session.turns[-1].guarded_mode, "WAIT")
            self.assertFalse(app.state.resting)
            self.assertTrue(app.state.passive_used)
            now[0]+=30
            assert_idle_tick(self, app, 2)
            self.assertIsNone(live.silence.start)
            app.control("stop",{})
            app.tick()
            stream.return_value.close.assert_called_once()

    def test_device_unavailable_and_camera_probe_order(self):
        from .visual_window import VisualWindow
        from .audio_capture import AudioCapture
        from types import SimpleNamespace
        mic=AudioCapture(CFG)
        bad=unittest.mock.Mock(side_effect=PermissionError)
        with patch.dict(sys.modules,{"sounddevice":SimpleNamespace(InputStream=bad)}):
            mic.start(self.fail)
        self.assertIn("unavailable",mic.health()["mic"])
        v=VisualWindow()
        with patch("cv2.VideoCapture",side_effect=PermissionError) as cap:
            v.start()
            v.thread.join(5)
            self.assertEqual([c.args[0] for c in cap.call_args_list],[1,0,2])
            self.assertIn("unavailable",v.status)
        v.close()

    def test_rejected_asr_no_growth_or_cloud(self):
        import numpy as np
        from .audio_capture import UtteranceEvent
        from .live_runner import unavailable_audio
        app=self.live()
        event=UtteranceEvent(np.zeros(16000),0.,1.,.1)
        with patch.object(app.live,"_listen",return_value=unavailable_audio("NO_VALID_SPEECH_TEXT")), \
             patch.object(app.realizer,"generate") as generate:
            app.live.process(app.session,event,2.25)
            generate.assert_not_called()
        self.assertEqual(app.session.rejected_events[-1]["reason"],"NO_VALID_SPEECH_TEXT")
        self.assertFalse(app.session.turns)
        self.assertEqual(app.growth_count,0)

    def test_live_http_isolation(self):
        with DemoServer(0,mode="live",no_camera=True,no_mic=True,llm_backend="mock") as http:
            worker=threading.Thread(target=http.serve_forever,args=(.02,),daemon=True)
            worker.start()
            try:
                def request(path,data=None):
                    conn=HTTPConnection("127.0.0.1",http.server_port,timeout=3)
                    try:
                        conn.request("GET" if data is None else "POST",path,
                                     None if data is None else json.dumps(data),{"Content-Type":"application/json"})
                        res=conn.getresponse()
                        return res.status,res.read()
                    finally:
                        conn.close()
                self.assertIn("均已关闭",request("/")[1].decode())
                with patch.object(http.app.realizer, "backend", "live"), patch.object(Realizer, "_cloud") as cloud:
                    page = request("/")[1].decode()
                    self.assertIn("发送至云端", page)
                    self.assertNotRegex(page, "qwen|llm_model|model-name")
                    conn = HTTPConnection("127.0.0.1", http.server_port, timeout=3)
                    try:
                        conn.request("GET", "/events")
                        with conn.getresponse() as stream:
                            stream.readline()
                            self.assertNotRegex(stream.readline().decode(), "qwen|llm_model|model-name")
                    finally:
                        conn.close()
                    cloud.assert_not_called()
                for path in ("scene","pulse","garden_preview"):
                    self.assertEqual(request("/researcher/"+path, {"scene":"vent"})[0],400)
                self.assertEqual(request("/api/start",{"revision":0})[0],200)
                check_public(self,json.loads(request("/api/display")[1]))
                self.assertEqual(json.loads(request("/researcher/health")[1])["mode"],"live")
                state=json.loads(request("/researcher/state")[1])
                self.assertTrue(state["lock_growth_stage"])
                self.assertEqual(state["garden"]["stage"],4)
                self.assertFalse(state["turns"])
            finally:
                http.shutdown()
                worker.join(2)


class Phase1B2(unittest.TestCase):
    def test_a_hysteresis_tail_and_cap(self):
        import numpy as np
        from .audio_capture import EnergyVAD, RATE, BLOCK
        vad = EnergyVAD(CFG)
        frame = 0

        def feed(level):
            nonlocal frame
            frame += 1
            return vad.feed(np.full(BLOCK, level, np.float32), frame/20)

        for _ in range(40):
            self.assertIsNone(feed(.0075))
            self.assertFalse(vad.speaking)
        self.assertIsNone(feed(.012))
        for level in [.0075]*40 + [.005]*35 + [.006]:
            self.assertIsNone(feed(level))
            self.assertTrue(vad.speaking)
        end = frame/20
        self.assertEqual((vad.voiced, vad.quiet), (42*BLOCK, 0))
        for _ in range(35):
            self.assertIsNone(feed(.005))
        e = feed(.005)
        self.assertEqual(e.end_ts, end)
        self.assertEqual(len(e.pcm_16k), (6+1+40+35+1)*BLOCK + 7200)
        np.testing.assert_array_equal(e.pcm_16k[-7200:], np.full(7200, .005, np.float32))
        self.assertFalse(vad.speaking)
        self.assertIsNone(feed(.02))
        for _ in range(498):
            self.assertIsNone(feed(.0075))
        self.assertEqual(len(feed(.0075).pcm_16k), 25*RATE)

    def stream(self, condition, *, policy_profile="v1.0"):
        """Inject a fake device before start. Exercise the actual callback and serial worker."""
        import numpy as np
        from types import SimpleNamespace
        device = Mock()
        self.enterContext(patch.dict(sys.modules, {"sounddevice": SimpleNamespace(InputStream=device)}))
        now = [0.]
        app = Demo(mode="live", no_camera=True, llm_backend="mock", clock=lambda: now[0], policy_profile=policy_profile)
        self.addCleanup(app.live.close)
        app.control("new", {"condition": condition})
        start(app)
        app.tick()
        callback = device.call_args.kwargs["callback"]

        def feed(n, level=0.):
            for _ in range(n):
                now[0] += .05
                callback(np.full((800, 1), level, np.float32), 800, None, None)
        return app, now, feed

    @staticmethod
    def words(phrase):
        from .live_runner import unavailable_audio
        audio, text = unavailable_audio("NO_VALID_SPEECH_TEXT")
        if not phrase:
            return audio, text
        return tuple(replace(r, available=True, signal_quality=.85, missing_reason=None, transcript=value)
                     for r, value in ((audio, None), (text, phrase)))

    def test_a_slow_generation_and_recovery(self):
        for condition in (OURS, BASE):
            for kind in ("repeat", "suffix", "noise", "cough", "empty"):
                with self.subTest(condition=condition, kind=kind):
                    self.interrupt_reply(condition, kind)

    def interrupt_reply(self, condition, kind):
        app, now, feed = self.stream(condition)
        live, session = app.live, app.session
        old_state = replace(app.state, guard=replace(app.state.guard, passive_cooldown_turns_remaining=1))
        app.state = old_state
        entered, release = threading.Event(), threading.Event()
        replies = []

        def generate(mode, defer, phrase, cues, history, index, **kwargs):
            replies.append((phrase, history, index))
            if len(replies) == 1:
                entered.set()
                release.wait(4)
                return Reply("过期回答")
            return Reply("我听着呢。")

        words = {"repeat": "今天今天有点累", "suffix": "有点累", "noise": "咳。"}.get(kind)
        live._listen = Mock(side_effect=[self.words("今天"), self.words(words)])
        app.realizer.generate = generate
        feed(8, .09)
        feed(36)
        app.tick()
        try:
            self.assertTrue(entered.wait(3))
            old_id = live.generation_id
            feed(1, .04)
            self.assertGreater(live.generation_id, old_id)
            onset = live.generation_id
            feed(2 if kind == "cough" else 7, .04)
            feed(36)
            self.assertFalse(live.audio.vad.speaking)
            self.assertEqual(live.events.empty(), kind == "cough")
            if kind != "cough":
                self.assertGreater(live.generation_id, onset)
        finally:
            release.set()
        live.job.result(3)
        self.assertIsNone(app.view(True)["caption"])
        self.assertEqual((session.turns, app.growth_count, app.state), ([], 0, old_state))
        self.assertEqual(live.continuation.phrases, ("今天",))
        self.assertEqual(session.journey[-1]["event"], "continuation_merged")
        self.assertEqual(session.journey[-1]["generation_id"], old_id)
        app.tick()
        live.job.result(3)
        t, = session.turns
        merged = kind in ("repeat", "suffix")
        self.assertEqual(live._listen.call_count, 1 if kind == "cough" else 2)
        if kind == "noise":
            self.assertEqual(session.rejected_events[-1]["reason"], "COUGH_NOISE")
        expected = "今天，" + words if merged else "今天"
        self.assertEqual(replies, [("今天", [], 0), (expected, [], 0)])
        self.assertEqual((t.transcript, t.verbal_reply, app.growth_count), (expected, "我听着呢。", 1))
        self.assertEqual(t.observation["merged_segments"], 2 if merged else 1)
        self.assertGreater(t.observation["generation_id"], old_id)
        self.assertIsNone(live.continuation)
        if merged:
            first, new = [c.args[0] for c in live._listen.call_args_list]
            self.assertGreater(new.start_ts, first.end_ts)
            self.assertAlmostEqual(new.end_ts, now[0]-1.8)
            self.assertEqual(len(new.pcm_16k), len(first.pcm_16k))
        self.assertEqual(delivered_history(session.turns, session.session_id), [])
        check_public(self, app.view(True))
        app.control("seen", {"revision": app.revision})
        self.assertEqual(delivered_history(session.turns, session.session_id), [(expected, t.verbal_reply)])
        self.assertEqual(app.state.guard.consecutive_confirm_count, int(condition == OURS))
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 0)
        self.assertFalse(t.guardrail_flags["confirm_cap"])
        app.control("stop", {})
        app.tick()

    def test_a_before_generate_and_session_reset(self):
        for action in ("new", "stop", "void"):
            app, _, feed = self.stream(OURS)
            live = app.live
            entered, release = threading.Event(), threading.Event()

            def listen(event):
                entered.set()
                release.wait(4)
                return self.words("第一句")

            live._listen = listen
            app.realizer.generate = Mock()
            feed(8, .07)
            feed(36)
            app.tick()
            try:
                self.assertTrue(entered.wait(3))
                feed(1, .08)
            finally:
                release.set()
            live.job.result(3)
            app.realizer.generate.assert_not_called()
            self.assertEqual(live.continuation.phrases, ("第一句",))
            feed(7, .08)
            feed(36)
            before = live.generation_id
            app.control(action, {})
            self.assertGreater(live.generation_id, before)
            self.assertIsNone(live.continuation)
            self.assertTrue(live.events.empty())
            self.assertFalse(app.session.turns)
            app.tick()

    def test_a_incremental_transcript(self):
        from .live_runner import transcript_for
        self.assertEqual(transcript_for(("今天", "今天有点累。", "累坏了")), "今天，今天有点累。累坏了")

    def test_b_shared_cues_and_dead_zone(self):
        for v, a, expected in ((-.249, .64, "偏平缓中性"), (.249, None, "偏平缓中性"),
                               (0., .65, "偏紧绷高唤醒"), (-.25, .58, "偏紧绷高唤醒"),
                               (-.25, .579, "偏低落沉重"), (-.25, None, "偏低落沉重"),
                               (.25, .9, "偏轻快积极")):
            self.assertEqual(affect_tendency(v, a), expected)
        prompts = []
        for condition in (OURS, BASE):
            app = Demo()
            app.control("new", {"condition": condition})
            start(app)
            send = Mock(return_value="嗯，我听到了。")
            app.realizer = Realizer("live", send)
            t = emit(app, "custom", text="今天在家。")
            self.assertEqual(t.guarded_mode, "DIRECT")
            cues = t.observation["cues"]
            self.assertEqual(cues, {"画面":"可用", "声音":"可用", "文字":"可用",
                "整体情感倾向":"偏平缓中性", "信息性质":"辅助参考，不代表用户真实感受，不得据此否定用户明确表达的感受"})
            messages = send.call_args.args[0]
            self.assertEqual(messages, build_messages("DIRECT", t.transcript, cues, []))
            self.assertNotIn("非语言情绪底色", str(messages))
            prompts.append(json.dumps(messages, ensure_ascii=False).encode())
        self.assertEqual(*prompts)
        app = Demo()
        start(app)
        tentative = emit(app, "no_face").observation["cues"]
        self.assertEqual(tentative["画面"], "信号缺失")
        self.assertIn("整体情感倾向", tentative)
        self.assertIn("低承诺", tentative["感知确定度"])
        confirm = emit(app, "unclear").observation["cues"]
        self.assertNotIn("整体情感倾向", confirm)
        self.assertIn("严禁顺着单个字面词瞎猜", confirm["感知确定度"])
        self.assertIn("尚未证实", confirm["信息性质"])
        obs = demo_observation("silence")
        decision = step(State(), Event("silence", seconds=15.), "silence")
        for mode, defer in (("WAIT","none"), ("DEFER","explicit_ack"), ("DIRECT","implicit_silent")):
            d = replace(decision, guarded_mode=mode, defer_mode=defer)
            cues = build_cues(d, fuse_observation(obs).affect, obs.evidence, passive=True)
            self.assertEqual(cues, {"画面":"可用","声音":"信号缺失","文字":"信号缺失","停顿":"持续无语音回应"})

    def test_c_support_and_false_withdrawal(self):
        for mode in ("DIRECT", "TENTATIVE", "CONFIRM"):
            for good in ("你不想说话也没关系，慢慢来。", "不用勉强自己说话。", "你先不说话也没关系。",
                         "慢慢来，不说话也没关系。"):
                _check_answer(good, mode)
            for bad in ("我就在这儿陪着你，不说话了，安静地待一会儿。", "那我不说话了",
                        "那我先不说话了", "先不说了", "我先闭嘴", "我先安静不打扰你"):
                with self.subTest(mode=mode, bad=bad):
                    with self.assertRaisesRegex(ValueError, "^虚假退让话术$"):
                        _check_answer(bad, mode)
                    _check_answer(bad, "DEFER")
                    send = Mock(return_value=bad)
                    reply = Realizer("live", send).generate(mode, "none", "安慰安慰我", {}, [])
                    self.assertEqual(send.call_count, 2)
                    self.assertEqual((reply.fallback, reply.error), ("content_guard", None))
                    self.assertNotRegex(reply.text, "[?？]")
                    self.assertIn("陪", reply.text)
                    self.assertIn("必须先正面、温暖地接住", send.call_args.args[0][0]["content"])
                    _check_answer(reply.text, mode)

    def test_d_history_window_and_exclusions(self):
        app = Demo()
        start(app)
        t = emit(app, "vent")
        turns = [replace(t, transcript=str(i)+"甲"*150, verbal_reply=str(i)+"乙"*150) for i in range(23)]
        invalid = [replace(t, delivery={"caption": state}) for state in ("pending", "superseded", "error")]
        invalid += [replace(t, guarded_mode=m) for m in ("WAIT", "DEFER")]
        invalid += [replace(t, error="error"), replace(t, defer_mode="implicit_silent"),
                    replace(t, session_id="other"), replace(t, transcript=" "), replace(t, verbal_reply=None)]
        history = delivered_history(turns+invalid, t.session_id)
        self.assertEqual(history, [(row.transcript, row.verbal_reply) for row in turns[3:]])
        messages = build_messages("DIRECT", "好", {}, [("旧", "旧")]*2+history)
        self.assertEqual(json.loads(messages[1]["content"])["最近对话"],
                         [{"原话摘要":u[:140], "回复摘要":r[:140]} for u, r in history])

    def test_d_usage_transport_and_400(self):
        from urllib.error import HTTPError
        from affective.llm_adapter import LLMConfig
        cfg = LLMConfig("offline", "https://dashscope.invalid/v1", "unused", 7.)
        usage = dict(prompt_tokens=11, completion_tokens=5, total_tokens=16)
        for response, expected in (("我在。", None), (("我在。", usage), dict(usage, attempts=1))):
            with patch.object(Realizer, "_cloud", return_value=response):
                for r in (Realizer("live"), Realizer("live", lambda msgs: response)):
                    self.assertEqual(r.generate("DIRECT","none","你好",{},[]).token_usage, expected)
        with patch.object(LLMConfig, "from_env", return_value=cfg), patch("urllib.request.urlopen") as send:
            response = unittest.mock.MagicMock()
            response.__enter__.return_value.read.return_value = json.dumps({
                "choices":[{"message":{"content":"我在。"}}], "usage":usage}).encode()
            send.side_effect = [HTTPError(cfg.base_url, 400, "unsupported", {}, None), response]
            reply = Realizer("live").generate("DIRECT", "none", "你好", {}, [])
            self.assertEqual(reply.token_usage, dict(usage, attempts=1))
            a, b = send.call_args_list
            self.assertEqual(b.kwargs["timeout"], 7.)
            self.assertEqual(b.args[0].full_url, cfg.base_url+"/chat/completions")
            self.assertNotIn("enable_thinking", json.loads(b.args[0].data))
            self.assertEqual(json.loads(a.args[0].data), json.loads(b.args[0].data) | {"enable_thinking":False})
        self.assertIsNone(Realizer().generate("DIRECT","none","你好",{},[]).token_usage)

    def test_e_demo_rearm_and_gates(self):
        now = [0.]
        app = Demo(clock=lambda:now[0])
        start(app)
        self.assertIsNone(app.deadline)
        now[0] = 30.
        app.tick()
        self.assertFalse(app.session.turns)
        for i in range(2):
            emit(app, "vent", False)
            now[0] += 20
            app.tick()
            self.assertEqual(len(app.session.turns), 2*i+1)
            self.assertIsNone(app.deadline)
            app.control("seen", {"revision":app.revision})
            self.assertFalse(app.state.passive_used)
            deadline = now[0]+10.
            self.assertEqual(app.deadline, deadline)
            now[0] = deadline-.01
            app.tick()
            self.assertEqual(len(app.session.turns), 2*i+1)
            now[0] = deadline
            app.tick()
            self.assertTrue(app.state.passive_used)
            self.assertFalse(app.session.turns[-1].boundary["user_initiated"])
            now[0] += 30.
            app.tick()
            self.assertEqual(len(app.session.turns), 2*i+2)
        emit(app, "vent")
        state = app.state
        for modified in (replace(state, resting=True), replace(state, passive_used=True, last_delivered="CONFIRM"),
                         replace(state, guard=replace(state.guard, passive_cooldown_turns_remaining=1))):
            app.state = modified
            app.arm()
            self.assertIsNone(app.deadline)
            app.deadline = now[0]
            app.tick()
            self.assertEqual(len(app.session.turns), 5)

    def test_e_live_timer_from_receipt(self):
        app, now, feed = self.stream(OURS)
        live = app.live
        now[0] += 30
        app.tick()
        self.assertIsNone(live.silence.start)
        self.assertIsNone(live.job)
        live._listen = Mock(return_value=self.words("我回来了"))
        for i in range(2):
            feed(8, .09)
            feed(36)
            app.tick()
            live.job.result(3)
            now[0] += 20.
            assert_idle_tick(self, app, 2*i+1)
            self.assertIsNone(live.silence.start)
            now[0] = int(now[0])+1.
            app.control("seen", {"revision":app.revision})
            self.assertEqual(live.silence.start, now[0])
            now[0] += 5
            app.control("growth_lock", {"lock_growth_stage":True, "stage":4})
            now[0] += 10
            app.tick()
            live.job.result(3)
            self.assertEqual(app.session.turns[-2].guarded_mode, "CONFIRM")
            self.assertEqual(app.session.turns[-1].defer_mode, "implicit_silent")
            self.assertTrue(app.state.resting)
            now[0] += 30.
            app.tick()
            self.assertIsNone(live.job)
            self.assertEqual(len(app.session.turns), 2*i+2)

    def test_e_live_lock_and_start_audit(self):
        for initial in (None, False):
            app = Demo(mode="live", no_camera=True, no_mic=True, llm_backend="mock",
                       lock_growth_stage=initial, locked_stage=2)
            self.addCleanup(app.live.close)
            for condition in (BASE, OURS):
                app.control("growth_lock", {"lock_growth_stage":initial is False, "stage":3})
                app.control("new", {"condition":condition})
                start(app)
                event = app.session.export()["journey"][-1]
                self.assertEqual(event["event"], "started")
                self.assertEqual(event["config_check"], dict(condition=condition.value, mode="live",
                    llm_model="qwen3.7-plus", lock_llm_model=False,
                    llm_backend="mock", lock_growth_stage=initial is None, locked_stage=4 if initial is None else 2,
                    stage=4 if initial is None else 1, vad_utterance_end_s=1.8, passive_silence_window_s=10.,
                    study2_config_version=STUDY2_CONFIG_VERSION, mechanisms=asdict(Study2Mechanisms()),
                    policy_core_version=POLICY_CORE_VERSION, realizer_version=REALIZER_VERSION))
                check_public(self, app.view(True))


class Phase1B3(unittest.TestCase):
    def test_semantics_and_shared_tendency(self):
        from .semantics import interpret
        for phrase in ("不是不开心", "也不是不高兴", "没说不开心", "并非不快乐"):
            self.assertEqual(interpret(phrase).direction, "positive", phrase)
        for phrase in ("没有很难过", "不觉得烦躁", "我不是特别焦虑", "朋友很难过", "他说他很烦躁",
                       "室友今天特别开心", "你很开心吗", "我朋友的手机坏了", "室友说：我很难过", "如果手机坏了"):
            result = interpret(phrase)
            self.assertFalse(result.distress or result.self_words, phrase)
        self.assertEqual(interpret("室友很难过，我挺开心").self_words, {"开心"})
        obs = demo_observation("resume")
        fusion = fuse_observation(obs)
        for phrase in ("我今天其实一点都不觉得开心", "没觉得有多高兴", "我并不怎么快乐", "哪有什么高兴的事",
                       "谁跟你说我开心了", "我怎么可能轻松", "难道我今天真的很开心"):
            result = interpret(phrase)
            self.assertTrue(result.denied_positive, phrase)
            self.assertFalse(result.self_words)
            for cond in (BASE, OURS):
                d, inp = transition(State(), Event("text", phrase), obs, fusion, cond, CFG,
                                    mechanisms=Study2Mechanisms.v1_1())
                self.assertEqual(inp, bridge_input(obs, fusion, user_initiated=True))
                cues = build_cues(d, fusion.affect, obs.evidence, text=phrase)
                self.assertEqual(cues["整体情感倾向"], "偏平缓中性")
                self.assertNotIn("跨模态一致性", cues)

    def test_caption_privacy_and_self_report(self):
        _check_answer("听到你很开心，我也替你高兴。", "DIRECT", "我今天超级开心")
        _check_answer("真为你高兴！听得出你今天特别高兴，愿这份快乐多停留一会儿。", "DIRECT", "我今天超级开心")
        _check_answer("yours hours await danger joyful confirmed", "DIRECT")
        for bad in ("你今天很悲伤", "你很愤怒", "你很恐惧"):
            with self.assertRaises(ValueError):
                _check_answer(bad, "DIRECT", "我今天真的很难过")
        for bad in ("你很开心", "你很高兴", "你看起来很生气", "你今天很悲伤", "你有点害怕"):
            for phrase in ("我一点都不觉得开心", "室友很开心", "谁跟你说我开心了"):
                with self.assertRaises(ValueError):
                    _check_answer(bad, "DIRECT", phrase)
        for word in ("皱眉", "眉头", "嘴角", "微笑", "叹气", "眼神", "看你"):
            with self.assertRaises(ValueError):
                _check_answer(word, "DIRECT", word)
        for secret in ("study2-live-v1.1", "v1.0", "high_h_decoupling", "inconsistency-cue",
                       "proactive_care", "mechanisms", "跨模态一致性", "回应原则", "当前情境"):
            with self.assertRaises(ValueError):
                project_participant_payload(dict(verbal_reply="这是" + secret))

    def test_hush_and_silence_prompt(self):
        for cond in (OURS, BASE):
            for prefix in ("是呀，", "是的", "对呀", "对啊", "好呀", "嗯嗯"):
                d = step(State(), Event("text", prefix+"那你那你就先别说话了。"), condition=cond)
                self.assertEqual((d.guarded_mode, d.defer_mode), ("DEFER", "explicit_silent"))
            for bad in ("好，那我先安静一会儿。", "我先安静一会儿", "那就先安静一会儿"):
                with self.assertRaises(ValueError):
                    _check_answer(bad, "DIRECT")
        _check_answer("你想安静一会儿也没关系", "DIRECT")
        for mode in ("DIRECT", "TENTATIVE"):
            send = Mock(return_value="我陪着你。")
            result = Realizer("live", send).generate(mode, "none", "  ", {}, [])
            self.assertEqual(result.text, "我陪着你。")
            system, request = send.call_args.args[0]
            self.assertIn("80字", system["content"])
            self.assertEqual(json.loads(request["content"])["本轮原话"], "（用户已安静停顿约10秒，未开口说话）")

    def test_wait_presence_vs_withdrawal(self):
        from .policy_bridge import mist_for
        obs = demo_observation("silence")
        u = fuse_observation(obs).uncertainty
        self.assertEqual(mist_for(u), .95)
        for mode, passive, expected in (("TENTATIVE", False, ("rest", .78, .58, .26, .05)),
                                        ("TENTATIVE", True, ("fade", .32, .28, .32, .95)),
                                        ("CONFIRM", False, ("fade", .32, .28, .32, .95))):
            d = step(State(last_delivered=mode, last_passive=passive), Event("silence", seconds=15), "silence")
            signal = ambient_signal(OURS, 0., 0., d, uncertainty=u)
            self.assertEqual(tuple(signal[k] for k in ("posture", "glow", "breath", "spread", "mist")), expected)
            self.assertIsNone(step(d.next_state, Event("silence", seconds=15), "silence"))

    def test_camera_grace_and_real_absence(self):
        import numpy as np
        import torch
        from types import SimpleNamespace
        from .visual_window import VisualWindow
        pred = SimpleNamespace(device="cpu", device_str="cpu", model=lambda x: torch.zeros((1, 7)))
        crop = np.zeros((14, 14, 3), np.uint8)
        window = VisualWindow(predictor=pred)
        window.push(2.6, crop, .9)
        self.assertEqual(window.ready_since, 2.6)
        self.assertFalse(window.snapshot_window(1., 1.7)[0].available)
        rec, meta = window.snapshot_window(1., 2.)
        self.assertTrue(rec.available and meta["cold_start_grace"])
        window.push(3.5, None, 0.)
        window.push(4.1, crop, .9)
        rec, meta = window.snapshot_window(3., 4.)
        self.assertFalse(rec.available or meta.get("cold_start_grace"))
        self.assertEqual(rec.missing_reason, "NO_FACE_IN_16_FRAMES")
        window.close()
        self.assertIsNone(window.ready_since)
        self.assertFalse(window.snapshot_window(1., 2.)[0].available)

    def test_incremental_segments_and_opening_wait(self):
        from .audio_capture import UtteranceEvent
        app = Demo(mode="live", no_mic=True, llm_backend="mock")
        live = app.live
        self.addCleanup(live.close)
        first = UtteranceEvent(None, 1., 2., .8)
        last = UtteranceEvent(None, 27., 29., .2)
        live.visual.status = "opening"
        live._listen = Mock(side_effect=[Phase1B2.words("刚才"), Phase1B2.words("我我我摔了。")])
        with patch.object(live.visual.ready, "wait") as wait, patch.object(live, "_look", wraps=live._look) as look:
            a = live._sense(first, 4., None)
            wait.assert_called_once_with(.6)
            live.visual.ready_since = 2.
            live.visual.status = "ready:0"
            b = live._sense(last, 31., a)
            look.assert_called_with(4., 29.)
        self.assertEqual([c.args[0] for c in live._listen.call_args_list], [first, last])
        self.assertEqual(b.phrases, ("刚才", "我我我摔了。"))
        self.assertEqual(b.records[-1].transcript, "刚才，我我我摔了。")

    def test_cough_vs_short_response(self):
        from .audio_capture import UtteranceEvent
        app = Demo(mode="live", no_camera=True, no_mic=True, llm_backend="mock")
        self.addCleanup(app.live.close)
        start(app)
        def speech(phrase):
            app.live._listen = Mock(return_value=Phase1B2.words(phrase))
            app.live.process(app.session, UtteranceEvent(None, 1., 2., .5), 4.)
            app.control("seen", {"revision": app.revision})
        for noise in ("咳。", "咳咳", " 吭，呸！"):
            speech(noise)
            self.assertEqual(app.session.rejected_events[-1]["reason"], "COUGH_NOISE")
            self.assertEqual((app.session.turns, app.growth_count, app.state), ([], 0, State()))
        for i, phrase in enumerate(("嗯", "嗯嗯", "唉", "哎", "好", "行", "呃", "啊", "咳。接着说"), 1):
            speech(phrase)
            self.assertEqual(app.session.turns[-1].transcript, phrase)
            self.assertEqual(app.growth_count, i)

    def test_profiles_and_overrides(self):
        for args, enabled in (({}, (False, False, False)), (dict(policy_profile="v1.1"), (True, True, True)),
                              (dict(policy_profile="v1.1", high_h_decoupling=False, inconsistency_cue=False,
                                    proactive_care=False), (False, False, False)),
                              (dict(high_h_decoupling=True), (True, False, False)),
                              (dict(inconsistency_cue=True), (False, True, False)),
                              (dict(proactive_care=True), (False, False, True))):
            app = Demo(**args)
            start(app)
            t = emit(app, "unclear")
            s = app.session.export()
            check = s["journey"][1]["config_check"]
            for obj in (s, s["turns"][0], check):
                self.assertEqual(obj["mechanisms"], asdict(Study2Mechanisms(*enabled)))
                self.assertEqual(obj["study2_config_version"], "study2-live-v1.1.1" if any(enabled) else STUDY2_CONFIG_VERSION)
            self.assertEqual(t.core_mode, "TENTATIVE" if enabled[0] else "CONFIRM")
            check_public(self, app.view(True))
            self.assertNotRegex(json.dumps(app.view(True)), "mechanisms|proactive_care|study2-live|inconsistency|high_h")

    def test_decoupling_boundaries_and_inconsistency_priority(self):
        high = Study2Mechanisms(high_h_decoupling=True)
        cue = Study2Mechanisms(inconsistency_cue=True)
        both = Study2Mechanisms.v1_1()
        face, voice, _ = demo_observation("quiet").evidence
        joy = demo_observation("resume").evidence[2]
        def decide(m, visual=face, c=.49, q=.8, phrase="我好开心", condition=OURS, language=joy):
            obs = MultimodalObservation((visual, voice, language))
            f = fuse_observation(obs)
            u = replace(f.uncertainty, predictive_entropy=.75, cross_modal_disagreement=c, signal_quality=q)
            return transition(State(), Event("text", phrase), obs, replace(f, uncertainty=u), condition, CFG,
                              mechanisms=m)[0]
        self.assertEqual(decide(high).core_mode, "TENTATIVE")
        self.assertEqual(decide(high, c=.50).core_mode, "CONFIRM")
        self.assertEqual(decide(high, q=.449).core_mode, "CONFIRM")
        self.assertEqual(decide(high, q=.45).core_mode, "TENTATIVE")
        for m in (cue, both):
            d = decide(m)
            self.assertEqual((d.core_mode, d.flags["disagreement_kind"]), ("CONFIRM", "positive_vs_negative"))
            for visual in (replace(face, valence=.01), replace(face, quality=.44),
                           replace(face, available=False, quality=0.),
                           replace(face, emotion_distribution=joy.emotion_distribution)):
                self.assertNotEqual(decide(m, visual, .6).flags.get("disagreement_kind"), "positive_vs_negative")
            self.assertEqual(decide(m, c=.6, phrase="我很难过", language=replace(joy, valence=-.5)
                                    ).flags["disagreement_kind"], "negative_subtypes")
        self.assertEqual(decide(both, phrase="我一点也不开心").core_mode, "TENTATIVE")
        self.assertEqual(decide(both, phrase="别说话").core_mode, "DEFER")
        self.assertFalse(any(decide(both, condition=BASE).flags.values()))
        for channel in (Modality.VOICE, Modality.FACE):
            obs = MultimodalObservation(tuple(e for e in demo_observation("unclear").evidence if e.modality == channel))
            d, inp = transition(State(), Event("text", "你好"), obs, fuse_observation(obs), OURS, CFG, mechanisms=both)
            self.assertIsNone(inp.cross_modal_disagreement)
            self.assertEqual(d.core_mode, "CONFIRM")

    def test_care_gates_and_cooldown(self):
        now = [0.]
        for condition in (OURS, BASE):
            for phrase in ("今天在家待着", "朋友很难过", "我不觉得烦躁", "我没有很难过", "我挺开心",
                           "谢谢你陪我，我现在好受多了", "我好难过，不过你不用管我", "我好累", "陪陪我吧"):
                app = Demo(proactive_care=True, clock=lambda: now[0])
                app.control("new", {"condition": condition})
                start(app)
                emit(app, "custom", text=phrase)
                now[0] += 10
                app.tick()
                t = app.session.turns[-1]
                care = condition == OURS and phrase in ("我好累", "陪陪我吧")
                self.assertEqual(t.guarded_mode, "DIRECT" if condition == BASE else "TENTATIVE" if care else "WAIT", phrase)
                if care:
                    self.assertEqual((t.core_mode, t.mode_changed, t.defer_mode), ("WAIT", True, "none"))
                    self.assertNotRegex(t.verbal_reply, "[?？吗]")
                    app.control("seen", {"revision": app.revision})
                    self.assertTrue(app.state.passive_used)
                    self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 2)
                    now[0] += 10
                    app.tick()
                    last = app.session.turns[-1]
                    self.assertEqual((last.guarded_mode, last.defer_mode, last.verbal_reply), ("WAIT", "none", None))
                    self.assertFalse(app.state.resting)
                    now[0] += 60
                    app.tick()
                    self.assertEqual(len(app.session.turns), 3)

    def test_care_requires_displayed_distress_not_model_scores(self):
        app = Demo(proactive_care=True)
        start(app)
        t = emit(app, "custom", text="我好难过")
        obs = demo_observation("silence")
        f = fuse_observation(obs)
        f = replace(f, affect=replace(f.affect, valence=-.9))
        ev = Event("silence", seconds=15.)
        self.assertEqual(app.decide(ev, obs, f, automatic=False)[0].guarded_mode, "WAIT")
        for change in (dict(delivery={"caption":"pending"}), dict(session_id="other"), dict(error="bad"),
                       dict(defer_mode="explicit_ack"), dict(guarded_mode="CONFIRM"),
                       dict(boundary={"user_initiated":False}), dict(transcript="你好")):
            app.session.turns[-1] = replace(t, **change)
            self.assertEqual(app.decide(ev, obs, f, automatic=True)[0].guarded_mode, "WAIT")

    def test_care_retry_fallback(self):
        for bad in ("可以吗", "好？", "好?"):
            send = Mock(return_value=bad)
            r = Realizer("live", send).generate("TENTATIVE", "none", "", {"当前情境":"陪伴"}, [])
            self.assertEqual((send.call_count, r.fallback, r.error), (2, "content_guard", None))
            self.assertNotRegex(r.text, "[吗?？]")
            self.assertIn("陪", r.text)

    def test_offline_recall_requires_history(self):
        question = "你还记得吗？"
        self.assertNotIn("手机", mock_reply("DIRECT", question, 0))
        self.assertNotIn("手机", mock_reply("DIRECT", question, 0, [("你好", "手机坏了")]))
        self.assertIn("手机", mock_reply("DIRECT", question, 0, [("我的手机坏了", "嗯")] + [("好", "好")] * 19))
        self.assertNotIn("手机", mock_reply("DIRECT", question, 0, [("我的手机坏了", "嗯")] + [("好", "好")] * 20))

    def test_offline_matrix(self):
        from .verify_phase1b3_matrix import snapshots, matrix, replay, ARMS, MODES
        if not (HERE / "exports").is_dir():
            self.skipTest("Local private snapshots are not in the repository")
        with patch("urllib.request.urlopen", side_effect=AssertionError("network forbidden")) as send:
            data = snapshots()
            rows = list(matrix(data, "mock", extended=True))
            self.assertEqual(len(rows), 66)
            self.assertEqual([r for r in rows if not r["check_pass"]], [])
            for arm in ARMS:
                counts = replay(data, arm)
                self.assertEqual(sum(counts[k] for k in MODES), 80)
                self.assertEqual(counts["DEFER"], 2)
                self.assertEqual(sum(counts[k] for k in ("passive_spoken", "quiet_wait", "implicit_silent")), 8)
                current = replay(data, arm, fixed=False)
                self.assertEqual(sum(current[k] for k in MODES), 76)
                self.assertEqual((current["COUGH_NOISE"], current["state_gate"], current["DEFER"]), (1, 3, 4))
            send.assert_not_called()

    def test_camera_preview_and_emotion_summary(self):
        from affective.models import AffectLabel
        from .visual_window import summarize_visual_emotion
        self.assertEqual(summarize_visual_emotion({AffectLabel.JOY: .6, AffectLabel.NEUTRAL: .2}), ("愉悦 · 开心", "positive"))
        self.assertEqual(summarize_visual_emotion({AffectLabel.SADNESS: .5, AffectLabel.NEUTRAL: .2}), ("低落 · 难过", "low"))
        self.assertEqual(summarize_visual_emotion({AffectLabel.ANGER: .5, AffectLabel.NEUTRAL: .2}), ("紧绷 · 不悦", "tense"))
        self.assertEqual(summarize_visual_emotion({AffectLabel.NEUTRAL: .36, AffectLabel.JOY: .30}), ("微带愉悦", "positive"))
        self.assertEqual(summarize_visual_emotion({AffectLabel.NEUTRAL: .70, AffectLabel.JOY: .10}), ("平缓 · 自然", "calm"))
        demo = Demo(mode="demo")
        self.assertEqual(demo.camera_preview(public=True), {"visible": False})
        live = Demo(mode="live", no_camera=False, no_mic=True, llm_backend="mock")
        self.addCleanup(live.live.close)
        pub = live.camera_preview(public=True)
        self.assertTrue(pub["visible"])
        self.assertIn("点击「开始体验」", pub["summary"])
        check_public(self, live.view(True))
        live.control("camera", {"show_camera_preview": False})
        self.assertEqual(live.camera_preview(public=True), {"visible": False})
        self.assertTrue(live.camera_preview(public=False)["visible"])

    def test_quota_exhausted_rollover_to_free_sibling_model(self):
        import io
        import urllib.error
        from unittest.mock import MagicMock
        from affective.llm_adapter import LLMConfig
        cfg = LLMConfig("offline", "https://dashscope.invalid/v1", "ignored")
        err_body = b'{"error":{"code":"insufficient_quota","message":"Free quota exhausted"}}'
        calls = []

        def fake_open(req, timeout=12):
            body = json.loads(req.data)
            calls.append(body["model"])
            if body["model"] == "qwen3.7-plus":
                raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(err_body))
            resp = MagicMock()
            resp.__enter__.return_value.read.return_value = b'{"choices":[{"message":{"content":"\xe6\x88\x91\xe5\x9c\xa8\xe8\xbf\x99\xe9\x87\x8c\xe9\x99\xaa\xe7\x9d\x80\xe4\xbd\xa0\xe3\x80\x82"}}]}'
            return resp

        r = Realizer("live")
        with patch.object(LLMConfig, "from_env", return_value=cfg), patch("urllib.request.urlopen", side_effect=fake_open):
            rep = r.generate("DIRECT", "none", "你好", {}, [])
        self.assertEqual(rep.text, "我在这里陪着你。")
        self.assertIsNone(rep.error)
        self.assertEqual(calls, ["qwen3.7-plus", "qwen3.6-plus"])
        self.assertEqual(r.model, "qwen3.6-plus")

    def test_p0_reverse_inconsistency_and_visual_sadness_care(self):
        from affective.models import AffectLabel
        both = Study2Mechanisms.v1_1()
        _, voice, _ = demo_observation("resume").evidence
        sad_text = demo_observation("quiet").evidence[2]
        joy_face = ModalityEvidence(
            Modality.FACE,
            {k: (.47 if k == AffectLabel.JOY else .23 if k == AffectLabel.DISGUST else .06) for k in AffectLabel},
            valence=.11, arousal=.55, quality=.73, available=True,
        )
        obs = MultimodalObservation((joy_face, voice, sad_text))
        f = fuse_observation(obs)
        u_mid = replace(f.uncertainty, predictive_entropy=.79, cross_modal_disagreement=.45, signal_quality=.75)
        d_mid, _ = transition(State(), Event("text", "我很难过呀"), obs, replace(f, uncertainty=u_mid), OURS, CFG, mechanisms=both)
        self.assertEqual((d_mid.core_mode, d_mid.guarded_mode, d_mid.flags.get("disagreement_kind")),
                         ("TENTATIVE", "TENTATIVE", "negative_vs_positive"))
        u_hi = replace(f.uncertainty, predictive_entropy=.79, cross_modal_disagreement=.58, signal_quality=.75)
        d_hi, _ = transition(State(), Event("text", "我很难过呀"), obs, replace(f, uncertainty=u_hi), OURS, CFG, mechanisms=both)
        self.assertEqual((d_hi.core_mode, d_hi.guarded_mode, d_hi.flags.get("disagreement_kind")),
                         ("CONFIRM", "CONFIRM", "negative_vs_positive"))
        # Negated sadness or low-quality face must not trigger negative_vs_positive.
        d_neg, _ = transition(State(), Event("text", "我没有很难过"), obs, replace(f, uncertainty=u_mid), OURS, CFG, mechanisms=both)
        self.assertIsNone(d_neg.flags.get("disagreement_kind"))
        # Sustained visual sadness during 10s silence triggers proactive_care unless mild_refusal was spoken.
        app = Demo(policy_profile="v1.1")
        start(app)
        emit(app, "custom", text="今天事情有点多。")
        sad_face = ModalityEvidence(
            Modality.FACE,
            {k: (.52 if k == AffectLabel.SADNESS else .08) for k in AffectLabel},
            valence=-.43, arousal=.35, quality=.75, available=True,
        )
        sad_obs = MultimodalObservation((sad_face, ModalityEvidence(Modality.VOICE, None, available=False),
                                         ModalityEvidence(Modality.TEXT, None, available=False)))
        d_care, _ = app.decide(Event("silence", seconds=10.), sad_obs, fuse_observation(sad_obs), automatic=True)
        self.assertEqual((d_care.guarded_mode, d_care.flags.get("proactive_care")), ("TENTATIVE", True))
        emit(app, "custom", text="哎，没事，你不用管我，我就是太开心了而已。")
        d_veto, _ = app.decide(Event("silence", seconds=10.), sad_obs, fuse_observation(sad_obs), automatic=True)
        self.assertEqual((d_veto.guarded_mode, bool(d_veto.flags.get("proactive_care"))), ("WAIT", False))

    def test_p0_cooldown_decrement_by_active_turns_without_deadlock(self):
        now = [0.]
        app = Demo(policy_profile="v1.1", clock=lambda: now[0])
        start(app)
        emit(app, "custom", text="我今天真的好难过")
        now[0] += 10
        app.tick()
        app.control("seen", {"revision": app.revision})
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 2)
        # Multiple consecutive silences: 2nd silence -> quiet WAIT, 3rd+ silences gated, cooldown stays waiting for active turns.
        for _ in range(4):
            now[0] += 10
            app.tick()
        self.assertEqual(len(app.session.turns), 3)
        self.assertEqual(app.session.turns[-1].guarded_mode, "WAIT")
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 2)
        # Active user turn 1 -> cooldown decrements 2 -> 1 (silence still stays WAIT).
        emit(app, "custom", text="还是有点难受")
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 1)
        now[0] += 10
        app.tick()
        self.assertEqual(len(app.session.turns), 4)  # gated while cooldown == 1
        # Active user turn 2 -> cooldown decrements 1 -> 0 -> proactive_care recovers cleanly!
        emit(app, "custom", text="心里还是好难过")
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 0)
        now[0] += 10
        app.tick()
        self.assertTrue(app.session.turns[-1].guardrail_flags.get("proactive_care"))

    def test_p0_cross_mode_question_suppression_and_85_char_cap(self):
        # DIRECT allows 1 friendly question, blocks >1 questions.
        _check_answer("真为你高兴！今天遇到什么开心事啦？", "DIRECT", "我好开心")
        with self.assertRaises(ValueError):
            _check_answer("真好！发生什么事了？快跟我讲讲好吗？", "DIRECT", "我好开心")
        # TENTATIVE and no_question block both ? and unmarked questions, without false-flagging normal statements.
        _check_answer("虽然不知道具体发生了什么，但我一直在这儿陪着你。", "TENTATIVE")
        for sneaky in ("今天是不是太累了。", "你到底怎么了。", "发生了什么事。", "愿意跟我说说吗。"):
            with self.assertRaises(ValueError):
                _check_answer(sneaky, "TENTATIVE")
            with self.assertRaises(ValueError):
                _check_answer(sneaky, "DIRECT", no_question=True)
        # Cross-mode DIRECT <-> CONFIRM suppression in both Ours and Baseline.
        for condition in (OURS, BASE):
            app = Demo(policy_profile="v1.1")
            app.control("new", {"condition": condition})
            start(app)
            app.realizer = Realizer("live", transport=lambda _m: "遇到什么顺心事了吗？")
            emit(app, "resume")
            self.assertTrue(app.state.last_question)
            # Next turn attempts to ask another question -> suppressed and rewritten/fallback to statement.
            send = Mock(side_effect=["还有别的事吗？", "听起来今天状态确实不错，我陪你聊聊。"])
            app.realizer = Realizer("live", transport=send)
            t2 = emit(app, "unclear")
            # DIRECT/CONFIRM carry the explicit flag; TENTATIVE bans questions by mode.
            self.assertTrue(t2.guardrail_flags.get("question_suppressed") or t2.guarded_mode == "TENTATIVE")
            self.assertEqual(t2.verbal_reply, "听起来今天状态确实不错，我陪你聊聊。")
            self.assertFalse(app.state.last_question)
        # 85-char hard limit and anti-verbatim-repetition trigger retry.
        overlong = "这是一段超过八十五个字的回复" * 7 + "。"
        send_len = Mock(side_effect=[overlong, "短句完整收尾，我在这儿陪着你。"])
        r_len = Realizer("live", transport=send_len).generate("DIRECT", "none", "你好", {}, [])
        self.assertEqual((send_len.call_count, r_len.text), (2, "短句完整收尾，我在这儿陪着你。"))
        prev = "这份难过我听见了，不用一个人硬撑着。"
        send_rep = Mock(side_effect=[prev, "心里这么堵确实不好受，我陪你静静待会儿。"])
        r_rep = Realizer("live", transport=send_rep).generate("TENTATIVE", "none", "我好难过", {}, [("我好难过", prev)])
        self.assertEqual((send_rep.call_count, r_rep.text), (2, "心里这么堵确实不好受，我陪你静静待会儿。"))


def assert_idle_tick(test, app, expected):
    """A quiet tick must not enqueue work behind an apparently stable turn count."""
    app.tick()
    test.assertIsNone(app.live.job, "unexpected background dispatch")
    test.assertEqual(len(app.session.turns), expected)


class Phase1B4(unittest.TestCase):
    def test_a_negative_face_required(self):
        from .verify_phase1b3_matrix import records, run_turn
        from affective.models import AffectLabel
        from .policy_bridge import disagreement_kind
        from affective.perception.adapter import build_observation_from_records
        from .verify_phase1b3_matrix import distribution
        source = list((HERE/"exports").glob("046d8112*.json"))
        if source:
            rows = json.loads(source[0].read_text())["turns"]
            for row in rows[:2]:
                app = Demo(policy_profile="v1.1")
                start(app)
                t = run_turn(app, (row["transcript"], records(row)))
                self.assertEqual(t.guardrail_flags.get("disagreement_kind"), "positive_vs_negative")
            trio = (records(rows[13])[0], *records(rows[0])[1:])
            obs = build_observation_from_records(trio)
            inp = bridge_input(obs, user_initiated=True)
            self.assertGreaterEqual(inp.cross_modal_disagreement, .50)
            self.assertNotEqual(disagreement_kind(obs, inp, "我挺开心的"), "positive_vs_negative")
        for label in AffectLabel:
            for valence in (-.25, -.2499):
                obs = demo_observation("quiet")
                face = replace(obs.evidence[0], emotion_distribution=distribution(**{label.value: .56}),
                               valence=valence)
                obs = MultimodalObservation((face, *obs.evidence[1:]))
                inp = replace(bridge_input(obs, user_initiated=True), cross_modal_disagreement=.5)
                hit = disagreement_kind(obs, inp, "我挺开心的") == "positive_vs_negative"
                self.assertEqual(hit, label.value in ("sadness", "fear", "disgust", "anger") and valence <= -.25)

    def test_b_question_then_passive_both_conditions(self):
        from .semantics import contains_question
        for condition in (OURS, BASE):
            now = [0.]
            app = Demo(policy_profile="v1.1", clock=lambda: now[0])
            app.control("new", {"condition":condition})
            start(app)
            send = Mock(side_effect=["你今天还好吗？", "你愿不愿意聊聊", "我在这儿陪着你。"])
            app.realizer = Realizer("live", send)
            emit(app, "custom", text="有点难过")
            self.assertTrue(app.state.last_question)
            now[0] += 10
            app.tick()
            t = app.session.turns[-1]
            self.assertFalse(contains_question(t.verbal_reply))
            if condition == BASE:
                self.assertTrue(t.guardrail_flags["question_suppressed"])
                self.assertEqual((t.guarded_mode, send.call_count), ("DIRECT", 3))
            else:
                self.assertEqual((t.guarded_mode, send.call_count), ("WAIT", 1))

    def test_c_full_passive_window(self):
        from .audio_capture import SilenceEvent
        for condition in (BASE, OURS):
            for seconds in (10., 12.):
                app = Demo(Study2Config(1.8, seconds), mode="live", no_camera=True, no_mic=True, llm_backend="mock")
                self.addCleanup(app.live.close)
                app.control("new", {"condition":condition})
                start(app)
                with patch.object(app.live, "_look", wraps=app.live._look) as look:
                    app.live._sense(SilenceEvent(seconds+.05, False), 30., None)
                    look.assert_called_once_with(30.-seconds, 30.)

    def test_d_model_provenance_after_rollover(self):
        app = Demo(llm_model="qwen3.7-plus")
        app.realizer = Realizer("live", model="qwen3.7-plus")
        start(app)
        with patch.object(Realizer, "_cloud_call", side_effect=[
                ("收到。", {}, "qwen3.7-plus"), ("好的。", {}, "qwen3.6-plus")]):
            emit(app, "vent")
            emit(app, "vent")
            emit(app, "silence")
        data = app.session.export()
        for config in (data, data["journey"][1]["config_check"]):
            self.assertEqual(config.get("llm_model"), "qwen3.7-plus")
            self.assertIs(config["lock_llm_model"], False)
        self.assertEqual([t["observation"]["llm_model"] for t in data["turns"]],
                         ["qwen3.7-plus", "qwen3.6-plus", None])
        for secret in ("llm_model", "lock_llm_model", "qwen3.6-plus", "qwen-max"):
            with self.assertRaises(ValueError):
                project_participant_payload({"verbal_reply":secret})

    def test_e_version_trace(self):
        for profile in ("v1.0", "v1.1"):
            app = Demo(policy_profile=profile)
            start(app)
            emit(app, "vent")
            data = app.session.export()
            for meta in (data, data["turns"][0], data["journey"][1]["config_check"]):
                self.assertEqual(meta["realizer_version"], "realizer-v1.2")
                self.assertEqual(meta["study2_config_version"], "study2-live-"+profile+".1")

    def test_f_passive_history_and_repeat_guard(self):
        from .policy_bridge import displayed_active
        for condition in (OURS, BASE):
            now = [0.]
            app = Demo(policy_profile="v1.1", clock=lambda: now[0])
            app.control("new", {"condition":condition})
            start(app)
            phrase = "手机摔坏了，碰上这事儿确实让人着急。"
            send = Mock(side_effect=["我听着呢。", phrase, phrase, "修手机的事可以慢慢安排。"])
            app.realizer = Realizer("live", send)
            emit(app, "custom", text="手机坏了，我很难过")
            now[0] += 10
            app.tick()
            s = app.session
            self.assertEqual(len(delivered_history(s.turns, s.session_id)), 1)
            app.control("seen", {"revision":app.revision})
            self.assertFalse(displayed_active(s))
            self.assertEqual(delivered_history(s.turns, s.session_id)[-1], ("（用户安静停顿）", phrase))
            t = emit(app, "custom", text="是啊")
            self.assertEqual(t.verbal_reply, "修手机的事可以慢慢安排。")
            self.assertEqual(send.call_count, 4)

    def test_g_idle_tick_detects_inflight_job(self):
        from concurrent.futures import Future
        app = Demo(mode="live", no_camera=True, no_mic=True, llm_backend="mock")
        self.addCleanup(app.live.close)
        start(app)
        app.tick()
        # A held Future simulates a premature dispatch before any turn is visible.
        app.live.job = Future()
        with self.assertRaises(AssertionError):
            assert_idle_tick(self, app, 0)

    def test_extra_semantic_edges(self):
        from .semantics import interpret, contains_question, count_questions
        self.assertFalse(interpret("别管我妈怎么说").mild_refusal)
        for text in ("不要安慰我", "我不想让你陪我", "我不需要你陪我"):
            self.assertTrue(interpret(text).mild_refusal)
            self.assertFalse(interpret(text).companion_request)
        self.assertFalse(interpret("我没说不用管我").mild_refusal)
        self.assertEqual(interpret("我挺好看的").direction, "neutral")
        self.assertTrue(contains_question("不知道你愿不愿意说说"))
        self.assertFalse(contains_question("我不知道发生了什么"))
        self.assertEqual(count_questions("你愿不愿意说说，发生什么事了"), 2)


    def test_cooldown_only_on_valid_active_delivery(self):
        now = [0.]
        app = Demo(policy_profile="v1.1", clock=lambda: now[0])
        start(app)
        emit(app, "custom", text="我好难过")
        now[0] += 10
        app.tick()
        app.control("seen", {"revision": app.revision})
        emit(app, "silence")
        emit(app, "custom", text="我还是难过")
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 1)
        emit(app, "silence")
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 1)
        emit(app, "hush")
        self.assertTrue(app.state.resting)
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 1)
        emit(app, "resume", seen=False)
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 1)
        app.control("seen", {"revision": app.revision})
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 0)
        self.assertTrue(app.can_observe())

    def test_closed_window_ignores_late_inference(self):
        import numpy as np
        from affective.models import AffectLabel
        from .visual_window import VisualWindow
        v = VisualWindow()
        v.push(1., np.ones((16,16,3), np.uint8), .9)
        def close_during_inference(slots):
            v.close()
            return {}, {AffectLabel.JOY:1.}, {}, 1.
        with patch.object(v, "_infer_slots", close_during_inference):
            v.snapshot_window(0., 1.)
        self.assertIsNone(v.health()["live_emotion"])

    def test_mild_refusal_quote_boundary(self):
        from .semantics import interpret
        self.assertFalse(interpret("朋友说，别管我").mild_refusal)
        self.assertFalse(interpret("她说，陪陪我").companion_request)
        self.assertTrue(interpret("朋友说他没事，我希望你陪陪我").companion_request)
        self.assertFalse(interpret("室友好多了").settled)

    def test_live_stream_interruption_before_receipt(self):
        app, now, feed = Phase1B2.stream(self, OURS, policy_profile="v1.1")
        live = app.live
        live._listen = Mock(return_value=Phase1B2.words("我好难过"))
        feed(8, .08)
        feed(36)
        app.tick()
        live.job.result(3)
        app.control("seen", {"revision":app.revision})
        now[0] += 10.01
        app.tick()
        live.job.result(3)
        t = app.session.turns[-1]
        self.assertTrue(t.guardrail_flags.get("proactive_care"))
        self.assertEqual(t.delivery["caption"], "pending")
        revision = app.revision
        feed(1, .09)
        app.control("seen", {"revision":revision})
        self.assertEqual(t.delivery["caption"], "superseded")
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 0)
        self.assertEqual(len(delivered_history(app.session.turns, app.session.session_id)), 1)

    def test_live_warmup_and_shared_hud_lock(self):
        import cv2
        import numpy as np
        import torch
        from types import SimpleNamespace
        from .visual_window import _detect_face_multiscale
        app = Demo(mode="live", llm_backend="mock", show_camera_preview=False)
        self.addCleanup(app.live.close)
        v = app.live.visual
        captured = []
        def predict(x):
            self.assertTrue(v.infer_lock.locked())
            captured.append(tuple(x.shape))
            return torch.tensor([[2.,0.,0.,0.,0.,0.,0.]])
        fake = SimpleNamespace(model=predict, device="cpu", device_str="cpu", warmup=Mock())
        with patch("ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference.MAEDFERPredictor",
                   return_value=fake), patch("affective.perception.audio_detector.AudioEmotionDetector") as detector:
            app.live.warmup()
            fake.warmup.assert_called_once_with(steps=2)
            detector.return_value.warmup.assert_called_once_with()
        frame = np.ones((480, 960, 3), np.uint8)*120
        detect = Mock(side_effect=[dict(detected=False), dict(detected=True, confidence=.9, bbox=(5,5,64,64))])
        face = _detect_face_multiscale(None, frame, detect)
        for i in range(17):
            v.push(i/10, face["crop_bgr"], .9)
        v._update_live_preview(cv2, 1.6, frame, face)
        v._update_live_preview(cv2, 1.8, frame, face)
        v.snapshot_window(0., 1.6)
        self.assertEqual(captured, [(1,3,16,160,160)]*2)
        self.assertEqual(app.camera_preview(), {"visible":False})
        self.assertTrue(app.camera_preview(public=False)["frame"].startswith("data:image/jpeg"))
        app.control("camera", {"show_camera_preview":True})
        with patch.object(v, "cycle_camera") as switch:
            app.control("camera_switch", {})
            switch.assert_called_once()
        v.close()

    def test_locked_matrix_and_403_no_switch(self):
        import io
        import urllib.error
        from .verify_phase1b3_matrix import matrix
        from affective.llm_adapter import LLMConfig
        for kwargs in ({}, {"extended": True, "llm_model":"qwen3.6-plus"},
                       {"extended":True, "llm_model":"qwen-max", "lock_llm_model":True}):
            with self.assertRaises(ValueError):
                next(matrix({}, "live", **kwargs))
        cfg = LLMConfig("test", "https://dashscope.invalid/v1", "ignored")
        error = urllib.error.HTTPError(cfg.base_url, 403, "Forbidden", {}, io.BytesIO(b"insufficient_quota"))
        r = Realizer("live", model="qwen3.6-plus", lock_model=True)
        with patch.object(LLMConfig, "from_env", return_value=cfg), patch("urllib.request.urlopen", side_effect=error) as send:
            result = r.generate("DIRECT", "none", "测试", {}, [])
        self.assertEqual((send.call_count, r.model, result.text, result.error), (1, "qwen3.6-plus", None, "RuntimeError"))

    def test_injected_live_matrix_no_network(self):
        from .verify_phase1b3_matrix import matrix, snapshots
        if not (HERE / "exports").is_dir():
            self.skipTest("Private snapshot fixtures unavailable")
        with patch.object(Realizer, "_cloud_call", return_value=("我在这里。", {}, "qwen3.6-plus")) as call:
            rows = list(matrix(snapshots(), "live", extended=True, llm_model="qwen3.6-plus", lock_llm_model=True))
        self.assertEqual(len(rows), 66)
        self.assertGreater(call.call_count, 0)
        for request in call.call_args_list:
            self.assertEqual(request.args[1], "qwen3.6-plus")
            self.assertTrue(request.kwargs["lock_model"])
        self.assertTrue(all(row["llm_model"] == "qwen3.6-plus" for row in rows if row["verbal_reply"]))
        self.assertTrue(any("recall" in row["failed"] for row in rows))

    def test_live_injected_camera_capture(self):
        import numpy as np
        from .visual_window import VisualWindow
        frame = np.full((160,160,3), 120, np.uint8)
        cam = Mock()
        cam.isOpened.return_value = True
        cam.read.side_effect = [(True, frame), (False, None)]
        v = VisualWindow(camera_index=0, clock=lambda: 2.)
        face = dict(detected=True, bbox=(1,1,120,120), crop_bgr=frame[:120,:120], confidence=.8)
        with patch("cv2.VideoCapture", return_value=cam), patch("cv2.FaceDetectorYN.create"), \
             patch("ie_demo_pilot.task5_visual_model_comparison.run_task5_comparison.detect_largest_face_yunet",
                   return_value=face):
            v.start()
            v.thread.join(4)
            self.assertFalse(v.thread.is_alive())
            self.assertTrue(v.preview()["face_detected"])
            self.assertEqual(v.ready_since, 2.)
            cam.release.assert_called_once()
        v.close()
        self.assertFalse(v.frames)
        self.assertIsNone(v.preview()["frame"])


    def test_state_product_and_recovery(self):
        from itertools import product
        modes = (None, "DIRECT", "TENTATIVE", "CONFIRM", "WAIT", "DEFER")
        bits = (False, True)
        cases = automatic = 0
        for mode, passive, used, cooldown, asked in product(modes, bits, bits, range(3), bits):
            with self.subTest(mode=mode, passive=passive, used=used, cooldown=cooldown, asked=asked):
                app = Demo(policy_profile="v1.1")
                start(app)
                seed = emit(app, "custom", text="我好难过")
                seed.guarded_mode = mode
                seed.boundary["user_initiated"] = not passive
                if mode is None:
                    app.session.turns.clear()
                elif mode in ("WAIT", "DEFER"):
                    seed.delivery["caption"] = "not_requested"
                    seed.verbal_reply = None
                elif passive and mode == "TENTATIVE":
                    seed.guardrail_flags["proactive_care"] = True
                app.state = State(guard=replace(app.state.guard,
                                                consecutive_confirm_count=int(mode == "CONFIRM"),
                                                passive_cooldown_turns_remaining=cooldown),
                                  last_delivered=mode, last_passive=passive, passive_used=used,
                                  last_question=asked, resting=mode == "DEFER")
                eligible = ((mode in ("DIRECT", "TENTATIVE", "CONFIRM") and not passive
                             and not used and not cooldown) or (mode == "TENTATIVE" and passive))
                self.assertEqual(app.can_observe(), eligible)
                if eligible:
                    automatic += 1
                    with app.changed:
                        app.run_scene("silence", automatic=True)
                        app.publish()
                    app.control("seen", {"revision":app.revision})
                    t = app.session.turns[-1]
                    care = not passive and mode != "CONFIRM" and not asked
                    self.assertEqual(t.guarded_mode, "TENTATIVE" if care else "WAIT")
                    self.assertEqual(t.defer_mode, "implicit_silent" if mode == "CONFIRM" else "none")
                    if care:
                        emit(app, "silence")
                    self.assertFalse(app.can_observe())
                for _ in range(2):
                    emit(app, "resume")
                self.assertTrue(app.can_observe())
                self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 0)
                cases += 1
        self.assertEqual((cases, automatic), (144, 18))
        print("State product: 144/144, automatic=18, recovery=144/144")

    def test_export_live_receipts_and_archives(self):
        from .contracts import TIMINGS
        for action in ("void", "stop", "new"):
            app, now, feed = Phase1B2.stream(self, OURS, policy_profile="v1.1")
            live = app.live
            s = app.session
            self.assertFalse(app.can_observe())
            live._listen = Mock(side_effect=[Phase1B2.words("咳。"), Phase1B2.words("我好难过")])
            for i in range(2):
                feed(8, .09)
                feed(36)
                app.tick()
                live.job.result(3)
                self.assertEqual(len(s.turns), i)
            self.assertEqual(s.rejected_events[-1]["reason"], "COUGH_NOISE")
            # Neither a hidden tab nor an old receipt may start the clock.
            now[0] += 30.
            app.control("seen", {"revision":app.revision-1})
            assert_idle_tick(self, app, 1)
            self.assertIsNone(live.silence.start)
            app.control("seen", {"revision":app.revision})
            now[0] += 9.95
            assert_idle_tick(self, app, 1)
            now[0] += .1
            app.tick()
            live.job.result(3)
            care = s.turns[-1]
            self.assertTrue(care.guardrail_flags["proactive_care"])
            self.assertEqual(care.delivery["caption"], "pending")
            app.update_metrics(dict(fps=60., frame_ms=16.67))
            app.control(action, {})
            if action != "new":
                app.control("new", {})
            old = app.archives[s.session_id].export()
            json.dumps(old, allow_nan=False)
            self.assertEqual(old["voided"], action == "void")
            self.assertEqual(old["session_status"], {"new":"closed", "stop":"emergency_stopped", "void":"voided"}[action])
            self.assertEqual(old["fps_summary"]["n"], 1)
            self.assertEqual(care.delivery["caption"], "superseded")
            self.assertEqual(care.guardrail_state["after"]["passive_cooldown_turns_remaining"], 0)
            self.assertEqual(old["timing_summary_ms"]["display_ms"]["n"], 1)
            for turn in old["turns"]:
                self.assertTrue(set(TIMINGS) <= turn["timing_ms"].keys())
                self.assertIn("token_usage", turn["observation"])
                self.assertIsNone(turn["observation"]["llm_model"])
            self.assertFalse(app.session.turns or app.session.rejected_events)
            app.tick()
        print("Injected live VAD: cough rejected -> speech -> pending 30s -> seen -> 9.95s idle -> 10.05s care; void/stop/new PASS")

    def test_live_job_failure_and_sensor_degradation(self):
        from .audio_capture import UtteranceEvent
        app, now, feed = Phase1B2.stream(self, OURS)
        live = app.live
        with patch.object(live.visual, "snapshot_window", side_effect=RuntimeError):
            self.assertFalse(live._look(0., 1.)[0].available)
        with patch("ie_demo_pilot.study2.live_runner.analyze_utterance", side_effect=OSError):
            self.assertFalse(live._listen(UtteranceEvent(None, 0., 1., .1))[1].available)
        with patch.object(live, "_sense", side_effect=RuntimeError):
            feed(8, .1)
            feed(36)
            app.tick()
            with self.assertRaises(RuntimeError):
                live.job.result(3)
        assert_idle_tick(self, app, 0)
        self.assertEqual(app.session.rejected_events[-1]["reason"], "RuntimeError")
        self.assertFalse(app.can_observe())

    def test_live_slow_care_cancelled_by_speech(self):
        app, now, feed = Phase1B2.stream(self, OURS, policy_profile="v1.1")
        live = app.live
        live._listen = Mock(side_effect=[Phase1B2.words("我很难过"), Phase1B2.words("我接着说")])
        entered, release = threading.Event(), threading.Event()
        def slow(*args, **kwargs):
            entered.set()
            release.wait(4)
            return Reply("过期关怀")
        feed(8, .08)
        feed(36)
        app.tick()
        live.job.result(3)
        app.control("seen", {"revision":app.revision})
        with patch.object(app.realizer, "generate", side_effect=slow):
            now[0] += 10.1
            app.tick()
            try:
                self.assertTrue(entered.wait(3))
                job = live.job
                now[0] += 20
                app.tick()
                self.assertIs(live.job, job)
                self.assertIsNone(live.silence.start)
                feed(8, .08)
                feed(36)
            finally:
                release.set()
            job.result(3)
        self.assertEqual(len(app.session.turns), 1)
        app.tick()
        live.job.result(3)
        app.control("seen", {"revision":app.revision})
        self.assertEqual([t.transcript for t in app.session.turns], ["我很难过", "我接着说"])
        self.assertEqual(app.state.guard.passive_cooldown_turns_remaining, 0)
        self.assertNotIn("过期关怀", str(app.session.export()))


if __name__ == "__main__":
    unittest.main()
