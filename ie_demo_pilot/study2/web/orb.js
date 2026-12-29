"use strict";
const canvas = document.querySelector("#sky"), ctx = canvas.getContext("2d", {alpha:false});
const welcome = document.querySelector("#welcome"), begin = document.querySelector("#begin");
const caption = document.querySelector("#caption"), connection = document.querySelector("#connection");
let revision = -1, screen = "ready", target = {warmth:.5,spread:.15,glow:1,breath:.85,volume:0};
let pulse=0, lastCaption=null, fadeTimer, eraseTimer, lastSeen=-1, pending=false;
let incomingCaption=null;
const smooth = {...target};
const sphere = new URLSearchParams(location.search).get("view")==="sphere";
function post(path, id) {
  return fetch("/api/"+path,{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({revision:id})}).then(r=>{if(!r.ok) throw new Error("请重新进入");});
}
begin.onclick=()=>{
  begin.disabled=true;
  post("start",revision).catch(()=>{begin.disabled=false;connection.textContent="连接中断，请再试一次";});
};
function receipt(id) {
  if(!pending || document.hidden || screen!=="running" || !lastCaption || id===lastSeen) return;
  requestAnimationFrame(()=>requestAnimationFrame(()=>{
    if(id!==revision || document.hidden || id===lastSeen) return;
    lastSeen=id;
    post("seen",id).catch(()=>{lastSeen=-1;setTimeout(()=>receipt(revision),700);});
  }));
}
document.addEventListener("visibilitychange",()=>{
  if(!document.hidden && pending && incomingCaption){
    setCaption(incomingCaption);
    receipt(revision);
  }
});
function setCaption(text) {
  clearTimeout(fadeTimer); clearTimeout(eraseTimer);
  lastCaption=text;
  if(!text) {
    caption.classList.remove("visible");
    eraseTimer=setTimeout(()=>{caption.textContent="";},650);
    return;
  }
  caption.textContent=text;
  caption.classList.add("visible");
  fadeTimer=setTimeout(()=>setCaption(null),Math.max(4300,text.length*265));
}
const stream = new EventSource("/events");
stream.onmessage=e=>{
  const data=JSON.parse(e.data);
  revision=Number(e.lastEventId);
  pending=data.pending;
  screen=data.screen;
  target=data.visual;
  document.body.dataset.screen=screen;
  welcome.hidden=screen!=="ready";
  begin.disabled=welcome.hidden;
  connection.textContent="";
  document.querySelector("#goodbye").hidden=screen!=="ended";
  if(screen!=="running"){
    incomingCaption=null; setCaption(null); caption.textContent=""; pulse=0;
    return;
  }
  pulse=Math.max(pulse,data.pulse);
  if(pending || data.caption!==incomingCaption) setCaption(data.caption);
  incomingCaption=data.caption;
  receipt(revision);
};
stream.onerror=()=>{
  begin.disabled=true; connection.textContent="正在重新连接…";
  incomingCaption=null; setCaption(null);
};

// Both views share the same stream, subtitle, acknowledgment and timing code.
let frameStart=0,frames=0;
function sampleFrame(now){
  if(!frameStart || document.hidden || now-frameStart>3000){
    frameStart=now;frames=0;return;
  }
  frames++;
  const ms=now-frameStart;
  if(ms<1200)return;
  const sample={fps:+(frames*1000/ms).toFixed(2),frame_ms:+(ms/frames).toFixed(3)};
  frameStart=now;frames=0;
  fetch("/api/metrics",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify(sample)}).catch(()=>{});
}
document.addEventListener("visibilitychange",()=>{frameStart=0;});
let camEls=null;
function ensureCamHud(){
  if(camEls) return camEls;
  const hud=document.createElement("aside");
  hud.id="camHud"; hud.className="cam-hud"; hud.dataset.tone="idle";
  hud.setAttribute("aria-label","摄像头感知小窗");
  hud.innerHTML='<div class="cam-bar"><span class="cam-dot" aria-hidden="true"></span>'+
    '<strong id="camTitle">摄像头感知</strong><div class="cam-tools">'+
    '<button type="button" id="camSwitch" title="切换摄像头设备">⇄</button>'+
    '<button type="button" id="camFold" title="收起或展开画面">—</button></div></div>'+
    '<div id="camViewport" class="cam-viewport"><img id="camFrame" alt="摄像头实时人脸画面" hidden>'+
    '<span id="camPlaceholder">等待摄像头画面…</span></div>'+
    '<small id="camSummary" class="cam-summary">正在检测摄像头状态…</small>';
  document.body.append(hud);
  const fold=hud.querySelector("#camFold"),sw=hud.querySelector("#camSwitch");
  fold.onclick=()=>{const folded=hud.classList.toggle("folded");fold.textContent=folded?"＋":"—";};
  sw.onclick=()=>{
    sw.disabled=true;
    fetch("/api/camera_switch",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"})
      .catch(()=>{}).finally(()=>setTimeout(()=>{sw.disabled=false;},500));
  };
  camEls={hud,frame:hud.querySelector("#camFrame"),placeholder:hud.querySelector("#camPlaceholder"),
          summary:hud.querySelector("#camSummary"),title:hud.querySelector("#camTitle")};
  return camEls;
}
async function pollCamera(){
  if(!document.hidden){
    try{
      const res=await fetch("/api/camera_preview",{cache:"no-store"});
      if(res.ok){
        const cam=await res.json();
        if(!cam.visible){
          if(camEls) camEls.hud.hidden=true;
        }else{
          const el=ensureCamHud();
          el.hud.hidden=false;
          el.hud.dataset.tone=cam.tone||"idle";
          el.title.textContent=cam.camera_index==null?"摄像头感知":("摄像头 #"+cam.camera_index);
          el.summary.textContent=cam.summary||"";
          if(cam.frame){
            el.frame.src=cam.frame;
            el.frame.hidden=false;
            el.placeholder.hidden=true;
          }else{
            el.frame.hidden=true;
            el.placeholder.hidden=false;
            el.placeholder.textContent=cam.status==="waiting"?"点击「开始体验」后开启镜头":"等待镜头画面…";
          }
        }
      }
    }catch{}
  }
  setTimeout(pollCamera,240);
}
pollCamera();
if(!sphere){
  const garden=new GardenRenderer(canvas,ctx);
  addEventListener("resize",()=>garden.resize());
  let then=performance.now();
  function paint(now){
    const dt=Math.max(0,Math.min(.075,(now-then)/1000));
    then=now;
    garden.draw(dt,target,screen,pulse);
    pulse*=Math.exp(-dt*2.2);
    sampleFrame(now);
    requestAnimationFrame(paint);
  }
  requestAnimationFrame(paint);
}else{
// Original sphere, initialized only for the fallback view.
let w,h,dpr,centerX,centerY,radius;
function resize(){
  w=innerWidth; h=innerHeight; dpr=Math.min(devicePixelRatio||1,2);
  canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr);
  ctx.setTransform(dpr,0,0,dpr,0,0);
}
resize(); addEventListener("resize",resize);
const TAU=2*Math.PI;
const particles=Array.from({length:4300},(_,i)=>{
  const z=1-2*(i+.5)/4300, r=Math.sqrt(1-z*z), a=i*2.39996323;
  return {x:r*Math.cos(a),y:r*Math.sin(a),z,a:a%TAU,
    layer:i%8,seed:Math.random(),size:.55+Math.random()*1.35};
});
const stars=Array.from({length:135},()=>[Math.random(),Math.random(),Math.random()]);
const ease=(a,b,k)=>a===undefined?b:a+(b-a)*k;
function haze(x,y,r,stops){
  const g=ctx.createRadialGradient(x,y,0,x,y,r);
  for(const [pos,color] of stops) g.addColorStop(pos,color);
  ctx.fillStyle=g; ctx.fillRect(x-r,y-r,2*r,2*r);
}
let prev=performance.now(), t=0;
function draw(now){
  sampleFrame(now);
  const dt=Math.max(.001,Math.min(.055,(now-prev)/1000)); prev=now;
  const k=1-Math.exp(-dt*2.25);
  for(const key in smooth) smooth[key]=ease(smooth[key],target[key],k);
  const ready=screen==="ready", narrow=w<800;
  centerX=ease(centerX,ready&&!narrow?w*.72:w*.5,k);
  centerY=ease(centerY,ready?(narrow?h*.155:h*.49):h*.45,k);
  radius=ease(radius,ready?(narrow?Math.min(h*.092,w*.2):Math.min(h*.23,w*.154)):Math.min(h*.224,w*.32),k);
  t+=dt*(.22+.88*smooth.breath);
  pulse*=Math.exp(-dt*1.75);
  const vibration=pulse*(.5+.5*Math.cos(now*.021));
  const R=radius*(1+.045*Math.sin(t*1.44)+.115*vibration);
  const hue=224-62*smooth.warmth+9*Math.sin(t*.32), spread=smooth.spread;
  const glow=screen==="ended"?.1:smooth.glow;
  ctx.globalAlpha=1; ctx.globalCompositeOperation="source-over";
  ctx.fillStyle="#07101d"; ctx.fillRect(0,0,w,h);
  haze(centerX,centerY,Math.max(10,R*3.4),[[0,"hsla("+hue+",62%,26%,"+(.7*glow)+")"],[1,"transparent"]]);
  ctx.fillStyle="#c6e8ff";
  for(const [x,y,z] of stars){
    ctx.globalAlpha=.12+.13*z+.06*Math.sin(1.2*t+z*12);
    ctx.fillRect(x*w,y*h,z*1.4+.35,z*1.4+.35);
  }
  ctx.save();ctx.translate(centerX,centerY);ctx.globalCompositeOperation="lighter";
  ctx.globalAlpha=glow;
  haze(-R*.14,-R*.12,R*1.6,[[0,"hsla("+hue+",85%,58%,.11)"],[.5,"hsla("+hue+",86%,64%,.09)"],[1,"transparent"]]);
  const ct=Math.cos(t*.23),st=Math.sin(t*.23), tilt=.42+.25*Math.sin(t*.44);
  const cb=Math.cos(tilt),sb=Math.sin(tilt);
  const colors=[hue-21,hue-9,hue,hue+18,hue+33,hue+49,32,41].map(
    (v,i)=>"hsl("+v+",80%,"+(i<6?72:81)+"%)");
  // Longer, coherently deformed orbits interleave with a translucent particle body.
  for(let j=0;j<24;j++){
    ctx.beginPath();
    for(let i=0;i<=144;i++){
      const a=TAU*i/144, phi=t*.46+j*.07;
      const rr=R*(.87+.065*Math.sin(3*a+phi)+.055*Math.cos(2*a-t*.78)+j*.004);
      const x=rr*Math.cos(a),y=rr*Math.sin(a)*(.82+.14*Math.sin(phi+a))+.09*R*Math.sin(a*3+phi);
      const u=.42*Math.sin(t*.31)+j*.033;
      ctx.lineTo(x*Math.cos(u)-y*Math.sin(u),x*Math.sin(u)+y*Math.cos(u));
    }
    ctx.strokeStyle=colors[j%8];ctx.lineWidth=.68;ctx.globalAlpha=glow*(.085-.036*spread);ctx.stroke();
  }
  for(const p of particles){
    const x=p.x*ct+p.z*st, zz=p.z*ct-p.x*st;
    const y=p.y*cb-zz*sb,z=p.y*sb+zz*cb;
    const drift=.08*Math.sin(3.7*y+t)+.055*Math.sin(4*x+3*z-t*.72);
    const turbulence=spread*(.15+p.seed*.33)*Math.sin(t*(1+p.seed)+p.a);
    const shell=(.85+.13*p.seed+drift+turbulence)*(1+z*.074);
    const px=R*(x*shell+.052*Math.sin(y*5+t)+spread*.013*Math.sin(6*t+p.a));
    const py=R*(y*shell+.074*Math.sin(x*4-t*.68)+spread*.012*Math.cos(7*t+p.a));
    const size=p.size*(.82+z*.28+vibration*.38)*Math.max(.65,Math.min(1.28,R/175));
    ctx.globalAlpha=Math.min(1,glow*(.31+.29*p.seed+.18*z+.11*Math.cos(p.a+t)));
    ctx.fillStyle=colors[p.layer];
    ctx.fillRect(px,py,size,size);
  }
  ctx.restore(); requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
}
