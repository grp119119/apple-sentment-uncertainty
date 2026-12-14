"use strict";
// A standalone visual study. Same inhabitants, camera and lighting for every wind level.
// Numbers here are preview controls, never policy inputs or experiment observations.
(() => {
  const canvas = document.querySelector("canvas");
  const c = canvas.getContext("2d", {alpha:false});
  const {sin,cos,PI,pow,min,max,sqrt,exp} = Math;
  const TAU = PI*2;
  const clamp = v => min(1,max(0,v));
  const smooth = v => { v=clamp(v); return v*v*(3-2*v); };
  let seed=736147;
  const rand = () => (seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296;
  const particle = () => ({a:rand(),b:rand(),d:rand(),p:TAU*rand(),e:rand()});
  const field = Array.from({length:720},particle);
  const samples = Array.from({length:3000},particle);
  const H=900;
  let W,scale,sky,edges,ground;
  const presets = [
    {wind:0,bud:0},{wind:.43,bud:0},{wind:1,bud:0},{wind:.24,bud:1}
  ];
  const search=new URLSearchParams(location.search);
  let index=({calm:0,breeze:1,gust:2,sprout:3})[search.get("scene")]??0;
  let {wind,bud}=presets[index];
  let paused=search.has("at"), time=Number(search.get("at"))||0, previous=0;
  function step(n) {
    index=(n+presets.length)%presets.length;
    paused=false;
  }
  addEventListener("keydown",e=>{
    if(e.key==="ArrowRight") step(index+1);
    if(e.key==="ArrowLeft") step(index-1);
    if(/^[1-4]$/.test(e.key)) step(Number(e.key)-1);
    if(e.code==="Space") paused=!paused;
  });
  canvas.addEventListener("click",()=>step(index+1));

  function plate(w,h,paint) {
    const pic=document.createElement("canvas");
    pic.width=w;pic.height=h;
    paint(pic.getContext("2d"),w,h);
    return pic;
  }
  // Fine cores and very wide penumbrae have separate falloffs.
  const colors=["#6ba7ff","#60edeb","#fff1bb","#c3c2ff"];
  const lamps=colors.map(color=>plate(64,64,g=>{
    const a=g.createRadialGradient(32,32,0,32,32,32);
    for(const [z,col] of [[0,"#ffffff"],[.11,"#f7ffff"],[.18,color+"e6"],
          [.31,color+"6e"],[.56,color+"1e"],[1,color+"00"]])a.addColorStop(z,col);
    g.fillStyle=a;g.fillRect(0,0,64,64);
  }));
  const halos=["#116fda","#0aa6ab","#ffb459","#6862e8","#9fdaff"].map(color=>
    plate(192,192,g=>{
      const a=g.createRadialGradient(96,96,0,96,96,96);
      for(const [z,v] of [[0,"d0"],[.16,"79"],[.39,"33"],[.7,"0c"],[1,"00"]])
        a.addColorStop(z,color+v);
      g.fillStyle=a;g.fillRect(0,0,192,192);
    }));
  function imprint(g,pic,x,y,w,h,a){
    if(a<.001)return;
    g.globalAlpha=min(a,1);
    g.drawImage(pic,x-w*.5,y-h*.5,w,h);
  }
  const dot=(x,y,r,a,t)=>imprint(c,lamps[t],x,y,r,r,a);
  const halo=(x,y,w,h,a,t)=>imprint(c,halos[t],x,y,w,h,a);

  function resize() {
    const dpr=min(devicePixelRatio||1,2);
    canvas.width=Math.round(innerWidth*dpr); canvas.height=Math.round(innerHeight*dpr);
    scale=canvas.height/H; W=canvas.width/scale;
    c.setTransform(scale,0,0,scale,0,0);
    sky=plate(W,H,g=>{
      const bg=g.createLinearGradient(0,0,0,H);
      for(const [v,col] of [[0,"#020610"],[.29,"#051326"],[.64,"#08213b"],
        [.84,"#06142b"],[1,"#020716"]])bg.addColorStop(v,col);
      g.fillStyle=bg;g.fillRect(0,0,W,H);
      g.globalCompositeOperation="lighter";
      imprint(g,halos[1],W*.36,432,W*1.15,1100,.26);
      imprint(g,halos[3],W*.78,570,W*.92,1100,.35);
      imprint(g,halos[0],W*.09,700,W*.7,800,.27);
      // Wide underwater shafts, masked above the garden floor.
      g.save(); g.transform(1,0,-.52,1,0,0);
      for(let i=0;i<17;i++){
        const x=W*(.5+field[i].a*.36), width=W*(.018+field[i].d*.14);
        const a=g.createLinearGradient(x-width,0,x+width,0);
        a.addColorStop(0,"#447caa00");a.addColorStop(.5,"#71bddb");a.addColorStop(1,"#437aaf00");
        g.globalAlpha=.006+field[i].b*.015;
        g.fillStyle=a;g.fillRect(x-width,0,2*width,H);
      }
      g.restore();
      // Faint depth layers. These remain behind all active particles.
      for(let i=0;i<50;i++){
        const p=field[55+i],x=p.a*W,y=H-70-p.b*235;
        g.beginPath();g.moveTo(x+42*sin(p.p),H);
        g.bezierCurveTo(x-18,H-140,x+36*sin(p.p),y+48,x,y);
        g.strokeStyle=i%2?"#488aeb":"#40ccd9";g.lineWidth=1+5*p.e;
        g.globalAlpha=.018+p.d*.032;g.stroke();
        imprint(g,halos[i%2],x,y,48+p.e*80,65+p.e*85,.12*p.b);
        imprint(g,lamps[i%2],x,y,10+p.e*21,10+p.e*21,.13*p.b);
      }
    });
    edges=plate(W,H,g=>{
      const v=g.createRadialGradient(W*.49,H*.51,H*.18,W*.49,H*.51,max(W*.63,H*.74));
      v.addColorStop(0,"#01051000");v.addColorStop(.65,"#01051115");v.addColorStop(1,"#00030dd2");
      g.fillStyle=v;g.fillRect(0,0,W,H);
      const low=g.createLinearGradient(0,712,0,H);
      low.addColorStop(0,"#01051000");low.addColorStop(.7,"#01051039");low.addColorStop(1,"#010510e8");
      g.fillStyle=low;g.fillRect(0,712,W,H-712);
    });
    ground=plate(W,H,g=>{
      g.globalCompositeOperation="lighter";
      for(let i=0;i<42;i++){
        const x=i*W/41,y=835+29*sin(i*.34)-17*cos(i*.51);
        imprint(g,halos[i%2],x,y,W*.28,134,.083);
      }
    });
    draw();
  }

  // Each fan is rooted at the waterline. Heights, handedness, spring, width
  // and twisting amplitude differ. The individual identities persist through gusts.
  const groups=[
    // root x, root y, length, reach, tilt, shoots, stiffness, family, depth, phase
    [.026,903,312,178,-.06,5,.84,0,.53,2.4],
    [.601,914,375,151,.01,5,.92,1,.36,4.8],
    [.894,909,426,163,.06,6,.78,2,.62,5.6],
    [.173,925,552,208,-.08,8,.86,1,.88,1.3],
    [.749,936,641,245,-.10,9,.97,2,.96,3.2],
    [.409,928,791,315,.04,12,1.04,0,1,0],
    [.275,957,352,193,.06,5,.71,2,.77,4.0],
    [.956,966,331,187,-.17,5,.72,1,.73,1.7]
  ];
  const families=[
    ["#2366f2","#44aaff","#50ebf0","#a2fff4","#ffdfaf"],
    ["#12579e","#128cbc","#28dfd0","#acffff","#b6ddff"],
    ["#393cc4","#6378ed","#83bdff","#d3d1ff","#ffdda8"]
  ];
  let sampleIndex=0;
  const shoots=[];
  for(const [x,y,h,w,lean,n,spring,family,light,phase] of groups){
    const main=h>700;
    for(let i=0;i<n;i++){
      const a=((i+.5)/n-.5)*2;
      const sign=a<0?-1:1;
      const filament=i%3===1 || i===0 || i===n-1;
      const length=h*(1-.43*pow(Math.abs(a),1.46))*(.78+.23*rand())*(filament?1.12:1);
      const span=(a*w*(.93+.21*rand())+lean*h);
      const width=filament?1+2*rand():h*(.036+.043*rand());
      const count=(filament?21:58)+(main?40:0);
      shoots.push({x,y,h,span,length,width,spring,light,family,phase,main,filament,
        side:sign,branch:a,roll:rand()*3,shift:rand()*TAU,twist:rand(),start:sampleIndex,count});
      sampleIndex+=count;
    }
  }
  // Parameterize a membrane by its spine and two rotating section vectors.
  // Wind bends the whole spine first. Loose motes then travel in the same field.
  const N=46;
  const sections=Array.from({length:N+1},()=>new Float64Array(7));
  const drift=(t,x)=>.67+.22*sin(t*1.28-x*5.4)+.11*sin(t*2.53-x*8.3+.7);
  function shoot(s,t,spread) {
    const {x,y,h,span,length,width,spring,light,family,phase,main,filament,
           side,branch,roll,shift,twist,start,count}=s;
    const root=x*W;
    const palette=families[family];
    const loose=wind*drift(t,x);
    const tall=length*(1-bud*(.21+.26*twist));
    const reach=span*(1-.23*bud)*spread;
    const lateral=wind*spring*tall*.59*spread;
    const breath=.87+.13*sin(.8*t+shift);
    const alpha=light*(filament?.87:1)*breath;
    const gauze=(1-.94*bud)*(1-.29*loose);
    for(let j=0;j<=N;j++){
      const u=j/N, u2=u*u;
      const gust=drift(t-u*.34,x);
      const unfurl=sin(PI*u);
      const ripple=sin(t*(.52+.12*twist)+phase+shift+u*4);
      const flex=side*tall*(.065+.071*twist)*sin(u*TAU+roll)*unfurl;
      const push=lateral*gust*u2;
      const sway=tall*(.032*sin(t*.76+phase-u)+.024*ripple)*u2;
      const curl=tall*(filament?.077:.046)*sin(u*7.2+shift+.63*t)*u2;
      const bow=filament?side*tall*.092*sin(u*PI)*u:0;
      const px=root+reach*u2+spread*(flex+sway+curl+bow)+push;
      const py=y-tall*u+push*.36*u+u2*tall*(.028*ripple+.068*sin(shift)*u2+
              (filament?.071:0)*sin(shift+u*4+.52*t));
      const wave=sin(u*PI*(1.46+twist)+roll+t*.32);
      const flare=pow(max(0,sin(PI*pow(u,2.32))),.75);
      const r=width*(filament?unfurl:.1*unfurl+flare*gauze)*(1+.21*sin(u*13+shift+t*.71));
      const q=sections[j];
      q[0]=px; q[1]=py;
      q[2]=r*(.23+.84*wave)*spread;
      q[3]=r*(.68*sin(roll+u*4.1+.23*t)+branch*.39);
      q[4]=r*.69*cos(roll+u*5.6+.27*t)*spread;
      q[5]=r*.55*wave;
      q[6]=r*.13*sin(shift+u*19-.7*t);
    }
    const middle=sections[34];
    if(!filament)halo(middle[0],middle[1],width*6,tall*.58,.31*alpha*gauze,family);
    const strands=filament?3:23;
    for(let i=0;i<strands;i++){
      const v=2*i/(strands-1)-1, edge=i===0||i===strands-1;
      const fold=(1-v*v), rib=sin(8*v+shift);
      c.beginPath();
      for(let j=0;j<=N;j++){
        const q=sections[j];
        const dx=q[0]+v*q[2]+fold*q[4]+rib*q[6],dy=q[1]+v*q[3]+fold*q[5];
        if(!j)c.moveTo(dx,dy);else c.lineTo(dx,dy);
      }
      c.lineWidth=filament?.74:edge?1.04:i%4===0?.87:.52;
      c.strokeStyle=palette[filament?(i===1?3:1):edge?(i?3:2):i%4===0?2:i%3===1?1:0];
      c.globalAlpha=alpha*(filament?(i===1?.48:.16):edge?.51:.155+.089*rib)*(filament?1:.20+.8*gauze);
      c.stroke();
    }
    const tip=sections[N];
    const pearl=filament?(main?19:14):9;
    const tint=filament&&twist>.34?2:family===2?3:family;
    halo(tip[0],tip[1],pearl*4,pearl*4,.47*alpha,tint);
    dot(tip[0],tip[1],pearl*(.9+.24*sin(t*1.1+shift)),alpha,tint);
    for(let i=0;i<count;i++){
      const p=samples[start+i];
      const u=(p.a+t*(.013+.019*p.d))%1;
      const k=u*N|0, mix=u*N-k;
      const a=sections[k],b=sections[k+1];
      const v=i%4===0?1:i%4===1?-1:2*p.b-1,fold=1-v*v,rib=sin(8*v+shift);
      const w0=(1-mix);
      const xx=w0*(a[0]+v*a[2]+fold*a[4]+rib*a[6])+mix*(b[0]+v*b[2]+fold*b[4]+rib*b[6]);
      const yy=w0*(a[1]+v*a[3]+fold*a[5])+mix*(b[1]+v*b[3]+fold*b[5]);
      const fraction=smooth((loose*.94-p.e)*6)*u;
      const travel=sqrt(wind)*fraction*(.13+.87*p.b)*(.7+.3*sin(t*1.3+p.p));
      const blown=travel*W*.41;
      const arc=travel*(73*sin(xx*.009+t*1.29+p.d*2.8)+p.d*120+47*cos(p.p+t*.81));
      const sparkle=(.62+.38*sin(t*1.5+p.p));
      const strength=alpha*(.62+.79*sparkle)*smooth(u*4)*smooth((1-u)*17);
      const radius=(3.35+8.7*pow(p.d,3))*(1+travel*.56);
      dot(xx+blown+sin(p.p)*p.d*9,yy-arc+cos(p.p)*p.d*9,radius,strength,
          i%11===0?2:i%3===1?0:family===2?3:1);
    }
    // A denser seam of luminous motes peels away from a few leading edges.
    // Their staggered flight phases keep the plume attached to the moving tip.
    if(!filament && h>500){
      const flow=smooth(wind*1.58)*(.32+.68*drift(t,x));
      const dx=flow*min(W*.32,tall*.83);
      const dy=flow*tall*(.12+.15*twist);
      for(let i=0;i<21;i++){
        const p=samples[start+i];
        const f=(p.b+t*(.17+.056*p.e))%1;
        const z=clamp(1-(1-flow)*f*15/N)*N;
        const k=min(N-1,Math.floor(z)), q=sections[k],next=sections[k+1], s=z-k;
        const trail=f*dx, curl=sin(f*5+shift+t*1.06);
        const xx=(1-s)*(q[0]+q[2]*side)+s*(next[0]+next[2]*side)+trail+(p.a-.5)*(9+42*f);
        const yy=(1-s)*(q[1]+q[3]*side)+s*(next[1]+next[3]*side)-f*dy+f*flow*(curl*68+(p.d-.5)*74);
        const a=alpha*(.71+p.e*.49)*smooth(f*10)*smooth((1-f)*3);
        dot(xx,yy,4.6+7*p.a,a,i%7===0?2:family===2?3:1);
      }
    }
  }

  function draw(){
    const t=time;
    c.globalCompositeOperation="source-over"; c.globalAlpha=1;
    c.drawImage(sky,0,0,W,H);
    c.globalCompositeOperation="lighter";
    const spread=min(1.2,W/1540);
    for(let i=0;i<545;i++){
      const p=field[i], low=i>=235;
      const y=low?843+36*sin(p.a*16)+p.b*93-105*p.d:((p.b+1-(t*.012*p.e)%1)%1)*H;
      const x=(p.a*W+12*sin(p.p+t*.45)+W+wind*drift(t,p.a)*p.d*p.d*122)%W;
      const bright=(.59+.39*sin(t*.74+p.p))*(low?.77:.37);
      const rad=(low?3:2)+pow(p.d,4)*(low?13:9);
      dot(x,y,rad,bright,i%8===0?2:i%2);
      if(i%17===0)halo(x,y,rad*4,rad*4,bright*.6,i%2);
    }
    imprint(c,ground,W/2,H/2,W,H,.92);
    for(const s of shoots)shoot(s,t,spread);
    for(const [x,y,h,w,lean,n,spring,family,light,phase] of groups){
      const height=y-h*.115;
      halo(x*W,height,w*1.48,200,.32*light,family);
      halo(x*W,height,w*.43,135,.54*light,1);
    }
    c.globalCompositeOperation="source-over";c.globalAlpha=1;c.drawImage(edges,0,0,W,H);
  }
  function frame(now){
    const dt=previous?min(.06,(now-previous)/1000):0;
    previous=now;
    if(!paused){
      time+=dt;
      wind+=(presets[index].wind-wind)*(1-exp(-dt*1.75));
      bud+=(presets[index].bud-bud)*(1-exp(-dt*1.75));
      draw();
    }
    requestAnimationFrame(frame);
  }
  addEventListener("resize",resize);
  resize(); requestAnimationFrame(frame);
})();
