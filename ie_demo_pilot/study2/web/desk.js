"use strict";
const byId=id=>document.getElementById(id);
const write=(id,value)=>{byId(id).textContent=value??"—";};
let current, pending=false;
function render(s){
  const live=s.mode==="live";
  const mode=live?"LIVE 真机":"LOCAL DEMO";
  write("runMode",mode);
  write("phase","STUDY 02　/　PHASE 1B　·　"+mode);
  write("deskTitle",live?"实时交互监测":"实时交互演练");
  byId("healthPanel").hidden=!live;
  if(live) renderHealth(s.hardware);
  write("previewNote",live?"真机模式已禁用视觉预演覆盖，保留成长阶段锁。":"仅 DEMO 视觉调试，不写入正式轮次");
  write("sceneNote",live?"真机模式已禁用":"模拟信号");
  const unchanged=current?.session_id===s.session_id && current.journey.length===s.journey.length;
  current=s;
  if(live && unchanged && s.session_status==="running" && !s.garden.preview &&
     byId("growthLock").checked===s.garden.lock_growth_stage &&
     Number(byId("stage").value)===s.garden.stage) return;
  renderGarden(s);
  const t=s.turns.at(-1), m=t?.observation, ready=s.session_status==="ready", running=s.session_status==="running";
  const ms=k=>t?.timing_ms?.[k]==null?"—":Math.round(t.timing_ms[k])+" ms";
  write("latency","感知 "+ms("perception_wall_ms")+"　 /　LLM "+ms("generation_ms")+
    "　 /　显示 "+ms("display_ms")+"　 /　总耗时 "+ms("total_turn_ms"));
  byId("condition").value=s.condition;
  write("status",s.session_status);write("session",s.session_id.slice(0,10));
  write("window","快进 "+s.config.passive_silence_window_s+" 秒静默");
  write("round","TURN  "+String(s.turns.length).padStart(2,"0"));
  write("entropy",m?.H?.toFixed(4));write("conflict",m?.C?.toFixed(4)??(t?"不可比":"—"));write("quality",m?.q_fus?.toFixed(4));
  write("core",t?.core_mode);write("guarded",t?.guarded_mode);write("deferMode",t?.defer_mode);
  write("flags","guardrail_flags　 confirm_cap "+(t?.guardrail_flags.confirm_cap??"—")+"　·　passive_cooldown "+(t?.guardrail_flags.passive_cooldown??"—"));
  write("guards","连续确认 "+(t?.guardrail_state.after.consecutive_confirm_count??0)+"　/　冷却剩余 "+(t?.guardrail_state.after.passive_cooldown_turns_remaining??0)+"　/　动作改变 "+(t?.mode_changed??"—"));
  write("exchange",t?("发言　"+(t.transcript||"无语音")+"\n字幕　"+(t.verbal_reply||"无字幕")+"　·　"+t.delivery.caption):"开始后，发言和字幕会同步出现在这里。");
  write("versions",[s.policy_core_version,s.realizer_version,s.study2_config_version,"断句 "+s.config.vad_utterance_end_s+" s","观察 "+s.config.passive_silence_window_s+" s"].join("　 /　 "));
  write("hint",ready?"请在参与端点击「开始体验」。切换条件将开启新会话。":running?
    (live?"真机会话中。切换条件会新建会话，换人前请导出记录。":"本地模拟中。切换条件会新建会话，换人前请导出记录。"):"体验已停止，记录已保留。可以导出或开启新会话。");
  write("count",s.journey.length+" EVENTS");
  const trail=byId("trail");
  trail.replaceChildren();
  for(const item of [...s.journey].reverse()){
    const row=document.createElement("details"),head=document.createElement("summary"),body=document.createElement("pre");
    const turn=item.turn_id?s.turns[item.turn_id-1]:null;
    head.textContent=new Date(item.at).toLocaleTimeString("zh-CN",{hour12:false})+"　"+item.event+
      (turn?"　#"+turn.turn_id+"　"+turn.journey.scene+"　"+(turn.guarded_mode??s.session_status):"");
    body.textContent=JSON.stringify(item.event==="turn"?turn:item,null,2);
    row.append(head,body);trail.append(row);
  }
  for(const b of document.querySelectorAll(".scenes button,.scenes input")) b.disabled=live||!running;
  byId("stop").disabled=!ready&&!running; byId("void").disabled=s.voided;
}
const stream=new EventSource("/researcher/events");
stream.onmessage=e=>{write("link","● 已连接");render(JSON.parse(e.data));};
stream.onerror=()=>write("link","● 重新连接中");
async function act(action,data={}){
  if(pending&&action!=="stop"&&action!=="void") return;
  pending=true;
  try{
    const res=await fetch("/researcher/"+action,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
    if(!res.ok) throw new Error((await res.json()).error);
    if(action==="export"){
      const link=document.createElement("a");
      link.href=URL.createObjectURL(await res.blob());
      link.download="study2-"+current.session_id+".json";link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),2000);
      write("hint","已导出当前会话，同时保留在 study2/exports/。");
    }
    return true;
  }catch(e){write("hint",e.message);}
  finally{pending=false;}
}
function newSession(){
  const condition=byId("condition").value;
  if(current?.turns.length&&!confirm("当前会话将保留在本次服务内存中。已导出需要的记录，继续新建吗？")){
    byId("condition").value=current.condition;return;
  }
  act("new",{condition});
}
byId("new").onclick=newSession;
byId("condition").onchange=newSession;
byId("stop").onclick=()=>act("stop");
byId("void").onclick=()=>{if(confirm("作废当前会话并保留审计记录？"))act("void");};
byId("export").onclick=()=>act("export");
byId("pulse").onclick=()=>act("pulse");
document.querySelectorAll("[data-scene]").forEach(b=>b.onclick=()=>act("scene",{scene:b.dataset.scene}));
byId("custom").onsubmit=async e=>{
  e.preventDefault();
  if(await act("scene",{scene:"custom",text:byId("words").value})) byId("words").value="";
};

const channels={skyMode:"sky",mist:"mist",posture:"posture",stage:"stage"};
function renderGarden({garden:g,session_status,mode}){
  const off=mode==="live" || !["ready","running"].includes(session_status);
  for(const [id,key] of Object.entries(channels)){
    byId(id).value=key==="mist"?(g.mist<.3?"low":g.mist<.7?"moderate":"high"):g[key];
    byId(id).disabled=off || (key==="stage" && g.lock_growth_stage);
  }
  byId("growthLock").checked=g.lock_growth_stage;
  byId("previewFlag").classList.toggle("overridden",g.preview);
  write("previewFlag",g.preview?"DEMO 视觉预演覆盖中"+(g.demo_preset?" · "+g.preset:""):"自动映射");
  byId("autoMap").disabled=off||!g.preview;
  for(const b of document.querySelectorAll("[data-preset]")){
    b.setAttribute("aria-pressed",String(b.dataset.preset===g.preset));
    b.disabled=off;
  }
}
for(const [id,key] of Object.entries(channels)){
  byId(id).onchange=e=>act("garden_preview",{[key]:key==="stage"?Number(e.target.value):e.target.value});
}
byId("growthLock").onchange=e=>{
  if(current?.mode==="live" && !e.target.checked &&
     !confirm("真机模式默认锁定成长阶段 4 以保证双条件对照公平，确认解除锁定吗？")){
    e.target.checked=true;
    return;
  }
  act("growth_lock",{lock_growth_stage:e.target.checked,stage:Number(byId("stage").value)});
};
byId("autoMap").onclick=()=>act("garden_preview",{reset:true});
for(const b of document.querySelectorAll("[data-preset]")){
  b.onclick=()=>act("garden_preview",{preset:b.dataset.preset,demo_preset:true});
}
function renderHealth(h){
  write("workState",h.last_error || (h.processing?"处理中":"待命"));
  write("camera",h.camera+" · "+(h.device||"—"));
  write("faces","近 1 秒检出 "+h.faces_last_s+" 帧 · 最近窗口 "+h.valid_face_frames+"/16");
  write("microphone",h.mic+" · "+Math.round(100*h.volume)+"%");
  byId("level").value=h.volume;
  write("backend",h.llm_backend==="live"?(h.llm_model||"qwen3.7-plus"):"本地 mock");
  write("drops","队列丢弃 "+h.dropped+" · 音频异常 "+h.overruns);
  if(typeof h.show_camera_preview==="boolean") byId("showCamHud").checked=h.show_camera_preview;
}
if(byId("showCamHud")){
  byId("showCamHud").onchange=e=>act("camera",{show_camera_preview:e.target.checked});
}
if(byId("deskCamSwitch")){
  byId("deskCamSwitch").onclick=()=>act("camera",{switch:true});
}
async function updatePerf(){
  try{
    if(current?.mode==="live"){
      renderHealth(await (await fetch("/researcher/health")).json());
      const cam=await (await fetch("/researcher/camera_preview")).json();
      const img=byId("deskCamFrame"),empty=byId("deskCamEmpty");
      if(cam.visible){
        write("deskCamSummary",cam.summary);
        if(cam.frame){img.src=cam.frame;img.hidden=false;empty.hidden=true;}
        else{img.hidden=true;empty.hidden=false;empty.textContent=cam.status==="waiting"?"等待开始体验开启镜头…":"无实时画面";}
      }
    }
    const sample=await (await fetch("/researcher/metrics")).json();
    write("perf",sample.fps?"参与端 "+sample.fps.toFixed(1)+" FPS / "+sample.frame_ms.toFixed(1)+" ms":"参与端 — FPS / — ms");
  }catch{write("perf","参与端 — FPS / — ms");}
  setTimeout(updatePerf,1200);
}
updatePerf();
