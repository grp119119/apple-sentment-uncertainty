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
from .contracts import (Study2Config, Study2Condition, Session, project_participant_payload,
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
        self.assertEqual(asdict(CFG),dict(vad_utterance_end_s=1.8,passive_silence_window_s=15.))
        with self.assertRaises(ValueError):
            Study2Config(4,3)
        self.assertIsNone(Event("speech","接着说",1.75).initiated(CFG))
        for seconds in (1.8, 3., 15.):
            self.assertTrue(Event("speech","接着说",seconds).initiated(CFG))
        self.assertIsNone(Event("silence",seconds=14.99).initiated(CFG))
        self.assertIs(Event("silence",seconds=15).initiated(CFG),False)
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
                self.assertIsNone(step(s,Event("silence",seconds=14.9),"silence"))
                d = step(s,Event("silence",seconds=15,face_absent_continuous=face),"silence")
                self.assertEqual(d.defer_mode,"implicit_silent")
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
                             ("policy-v1.0-frozen","realizer-v1.1","study2-live-v1.0"))
            self.assertEqual(obj["condition"],"ours")
            self.assertTrue({"journey","config","session_status","voided","error"} <= obj.keys())
            self.assertNotRegex(json.dumps(obj).lower(),r"gaze|eye_tracking")
        self.assertTrue({"boundary","core_mode","guarded_mode","guardrail_flags","guardrail_state",
                         "mode_changed","defer_mode","verbal_reply","ambient_signal","delivery","timing_ms"}<=t.keys())
        self.assertEqual(t["delivery"]["caption"],"displayed")

    def test_prompt_and_live_stub(self):
        calls=[]
        r=Realizer("live",lambda messages:calls.append(messages) or "来回改稿确实很费工夫。")
        for mode,rule in (("DIRECT","不以提问结尾"),("TENTATIVE","严禁反问、提问"),("CONFIRM","不机械强制")):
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
        now[0]=39.99
        app.tick()
        self.assertEqual(len(app.session.turns),1)
        now[0]=40
        app.tick()
        self.assertEqual(app.session.turns[-1].defer_mode,"implicit_silent")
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
                         ("implicit_silent","fade",None))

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
        self.assertEqual(app.deadline,now[0]+15.)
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
            self.assertIn("qwen3.7-plus",page)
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
        proc=subprocess.Popen([sys.executable,"-B","-m","ie_demo_pilot.study2.server","--mode","demo","--port","0"],
                              cwd=HERE.parents[1],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            line=proc.stdout.readline()
            self.assertIn("Demo http://127.0.0.1:",line)
            port=int(line.split("127.0.0.1:")[1].split("/")[0])
            conn=HTTPConnection("127.0.0.1",port,timeout=3)
            try:
                conn.request("GET","/api/display")
                self.assertEqual(json.loads(conn.getresponse().read())["screen"],"ready")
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
        print("CLI --mode demo --port 0: loopback ready, SIGINT exit=0")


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
                              payload["enable_thinking"]), ("qwen3.7-plus", .45, 360, False))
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
        for t,on in [(0,True),(14.95,True),(15,False),(40,True),(54.99,True)]:
            self.assertIsNone(w.poll(t,on))
        self.assertTrue(w.poll(55,True,15).face_absent_continuous)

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
        app.tick()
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
            look.assert_called_with(17.,21.)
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
        def slow(*args):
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
            app.tick()
            self.assertIsNone(live.silence.start)
            app.control("seen",{"revision":app.revision})
            app.tick()
            now[0]+=14.95
            app.tick()
            self.assertEqual(len(app.session.turns),1)
            now[0]+=.1
            app.tick()
            live.job.result(4)
            self.assertEqual(app.session.turns[-1].defer_mode,"implicit_silent")
            self.assertTrue(app.state.resting)
            now[0]+=30
            app.tick()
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
                    self.assertIn('<span class="model-name">qwen3.7-plus</span>', request("/")[1].decode())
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

    def stream(self, condition):
        """Inject a fake device before start. Exercise the actual callback and serial worker."""
        import numpy as np
        from types import SimpleNamespace
        device = Mock()
        self.enterContext(patch.dict(sys.modules, {"sounddevice": SimpleNamespace(InputStream=device)}))
        now = [0.]
        app = Demo(mode="live", no_camera=True, llm_backend="mock", clock=lambda: now[0])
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
            for kind in ("joint", "suffix", "empty_joint", "cough", "empty"):
                with self.subTest(condition=condition, kind=kind):
                    self.interrupt_reply(condition, kind)

    def interrupt_reply(self, condition, kind):
        app, now, feed = self.stream(condition)
        live, session = app.live, app.session
        old_state = replace(app.state, guard=replace(app.state.guard, passive_cooldown_turns_remaining=1))
        app.state = old_state
        entered, release = threading.Event(), threading.Event()
        replies = []

        def generate(mode, defer, phrase, cues, history, index):
            replies.append((phrase, history, index))
            if len(replies) == 1:
                entered.set()
                release.wait(4)
                return Reply("过期回答")
            return Reply("我听着呢。")

        words = {"joint": "今天有点累", "suffix": "有点累"}.get(kind)
        live._listen = Mock(side_effect=[self.words("今天"), self.words(words),
                                         self.words("有点累" if kind == "empty_joint" else None)])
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
        merged = kind not in ("cough", "empty")
        expected = "今天有点累" if merged else "今天"
        self.assertEqual(replies, [("今天", [], 0), (expected, [], 0)])
        self.assertEqual((t.transcript, t.verbal_reply, app.growth_count), (expected, "我听着呢。", 1))
        self.assertEqual(t.observation["merged_segments"], 2 if merged else 1)
        self.assertGreater(t.observation["generation_id"], old_id)
        self.assertIsNone(live.continuation)
        if merged:
            first, joint = [c.args[0] for c in live._listen.call_args_list[:2]]
            self.assertEqual((joint.start_ts, joint.peak_volume), (first.start_ts, first.peak_volume))
            self.assertAlmostEqual(joint.end_ts, now[0]-1.8)
            self.assertEqual(len(joint.pcm_16k), 2*len(first.pcm_16k))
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

    def test_a_rolling_audio_and_transcript(self):
        import numpy as np
        from .audio_capture import RATE, UtteranceEvent
        from .live_runner import join_audio, append_transcript
        first = UtteranceEvent(np.ones(24*RATE), 1., 25., .2)
        last = UtteranceEvent(np.zeros(2*RATE), 27., 29., .6)
        joint = join_audio(first, last)
        self.assertEqual((joint.start_ts, joint.end_ts, joint.peak_volume), (1., 29., .6))
        np.testing.assert_array_equal(joint.pcm_16k, np.r_[np.ones(23*RATE), np.zeros(2*RATE)])
        for transcript in ("今天有点累", "有点累", "累"):
            self.assertEqual(append_transcript(("今天", "有点"), transcript), ("今天", "有点", "累"))
        self.assertEqual(append_transcript(("今天",), "天快黑了"), ("今天", "天快黑了"))
        self.assertEqual(append_transcript(("今天",), "今天，别说话"), ("今天", "，别说话"))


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
        turns = [replace(t, transcript=str(i)+"甲"*150, verbal_reply=str(i)+"乙"*150) for i in range(12)]
        invalid = [replace(t, delivery={"caption": state}) for state in ("pending", "superseded", "error")]
        invalid += [replace(t, guarded_mode=m) for m in ("WAIT", "DEFER")]
        invalid += [replace(t, error="error"), replace(t, defer_mode="implicit_silent"),
                    replace(t, session_id="other"), replace(t, transcript=" "), replace(t, verbal_reply=None)]
        history = delivered_history(turns+invalid, t.session_id)
        self.assertEqual(history, [(row.transcript, row.verbal_reply) for row in turns[2:]])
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
            deadline = now[0]+15.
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
            app.tick()
            self.assertIsNone(live.silence.start)
            self.assertEqual(len(app.session.turns), 2*i+1)
            now[0] = int(now[0])+1.
            app.control("seen", {"revision":app.revision})
            self.assertEqual(live.silence.start, now[0])
            now[0] += 5
            app.control("growth_lock", {"lock_growth_stage":True, "stage":4})
            now[0] += 10
            app.tick()
            live.job.result(3)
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
                    llm_backend="mock", lock_growth_stage=initial is None, locked_stage=4 if initial is None else 2,
                    stage=4 if initial is None else 1, vad_utterance_end_s=1.8, passive_silence_window_s=15.,
                    policy_core_version=POLICY_CORE_VERSION, realizer_version=REALIZER_VERSION))
                check_public(self, app.view(True))


if __name__ == "__main__":
    unittest.main()
