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
from unittest.mock import patch

from affective.fusion import fuse_observation
from affective.multimodal import Modality, ModalityEvidence, MultimodalObservation
from affective.perception.adapter import safe_fuse_records
from affective.perception.contracts import PerceptionRecord, PerceptionModality, PerceptionSource
from .contracts import (Study2Config, Study2Condition, Session, project_participant_payload,
                        POLICY_CORE_VERSION, REALIZER_VERSION, STUDY2_CONFIG_VERSION)
from .policy_bridge import State, Event, bridge_input, transition, intent, ambient_signal
from .realizer import Realizer, build_messages, delivered_history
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
        r'anger|sadness|joy|fear|neutral|surprise|disgust|"[HC]"|q_fus|\[|【|fps|frame_ms|preset')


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
        self.assertEqual(asdict(CFG),dict(vad_utterance_end_s=1.25,passive_silence_window_s=15.))
        with self.assertRaises(ValueError):
            Study2Config(4,3)
        self.assertIsNone(Event("speech","接着说",1.2).initiated(CFG))
        for seconds in (1.25, 3., 15.):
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
        d = step(b.next_state,Event("speech","我接着说",1.5))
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
                self.assertEqual(step(d.next_state,Event("speech","继续",1.25)).guarded_mode,"DIRECT")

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
        r=Realizer("live",lambda messages:calls.append(messages) or "是哪个部分让你挂心？")
        for mode in ("DIRECT","TENTATIVE","CONFIRM"):
            response=r.generate(mode,"none","又要改稿",{"画面":"信号缺失"},[("我叫张三 13912345678","之前的回复")])
            self.assertTrue(response.llm_called)
            prompt=json.dumps(calls[-1],ensure_ascii=False)
            self.assertIn("严禁编造面部微动作",prompt)
            self.assertIn("之前的回复",prompt)
            self.assertIn("又要改稿",prompt)
            self.assertNotRegex(prompt,r"张三|13912345678|安静待会儿|随便聊聊|若是我猜得不对|arousal|1[~–-]2")
        self.assertEqual(len(calls),3)
        for bad in ("看你眉头有些紧","你一定很难过","[保持安静]","DIRECT"):
            invalid=Realizer("live",lambda _:bad).generate("DIRECT","none","",{},[])
            self.assertIsNone(invalid.text)
            self.assertIsNotNone(invalid.error)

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
                       "fear","joy","neutral","disgust","surprise","H 0.58","[任意说明]"):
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
        for v,a,sky in ((.2,.1,"sunny"),(-.2,.6,"wind"),(-.2,.59,"rain"),(-.9,None,"still")):
            self.assertEqual(axes(v,a),ref | {"sky":sky})
        for field,mid,hi in (("predictive_entropy",.70,.90),("cross_modal_disagreement",.40,.65),
                             ("signal_quality",.55,.25),("data_coverage",2/3,1/3)):
            for value,mist in ((mid,.5),(hi,.95)):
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
        start(app)
        before=app.revision,app.session.export(),app.view(True)
        sample={"fps":57.5,"frame_ms":17.39}
        app.update_metrics(sample)
        self.assertEqual(app.read_metrics(),sample)
        self.assertEqual((app.revision,app.session.export(),app.view(True)),before)
        now[0]=5.
        self.assertFalse(app.read_metrics())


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
        self.assertFalse({"garden","metrics"} & export.keys())
        for data in ({},{"mist":"H"},{"sky":"sadness"},{"demo_preset":False,"preset":"A"}):
            self.request("/researcher/garden_preview",data,400)
        self.request("/researcher/growth_lock",{"lock_growth_stage":1},400)
        for bad in ({"fps":0},{"fps":True},{"frame_ms":-1},{"extra":1}):
            self.request("/api/metrics",sample|bad,400)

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
        inputs = [u, replace(u, predictive_entropy=.9), replace(u, signal_quality=.2),
                  replace(u, cross_modal_disagreement=.7), replace(u, data_coverage=.1)]
        for condition, expected in ((BASE,[.25]*5), (OURS,[.05,.95,.95,.95,.95])):
            self.assertEqual([ambient_signal(condition, 0, 0, d, uncertainty=v)["mist"]
                              for v in inputs], expected)

    def test_confirm_receipt_supersession_failure_and_reset(self):
        from .realizer import Reply
        app = Demo()
        start(app)
        first = emit(app, "unclear", False)
        stale = app.revision
        self.assertEqual(app.state.guard.consecutive_confirm_count, 0)
        second = emit(app, "unclear", False)
        self.assertEqual(first.delivery["caption"], "superseded")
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
        events = [v.feed(block,(i+1)/20) for i,block in enumerate([quiet]*8+[loud]*7+[quiet]*25)]
        self.assertTrue(all(e is None for e in events[:-1]))
        event = events[-1]
        self.assertAlmostEqual(event.peak_volume,.5)
        self.assertAlmostEqual(event.start_ts,.1)
        self.assertAlmostEqual(event.end_ts,.75)
        self.assertEqual(event.pcm_16k.size,13*800)
        self.assertFalse(any(v.feed(block,3+i/20) for i,block in enumerate([loud]*6+[quiet]*25)))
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
        from .realizer import Reply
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
            for j in range(35):
                now[0]+=.05
                params["callback"](np.full((800,1), .09 if j<10 else 0.,np.float32),800,None,None)
                if j%2==1:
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


if __name__ == "__main__":
    unittest.main()
