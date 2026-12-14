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
  // A travelling gust has a leading edge and a trailing edge. Between gusts
  // the finite set of motes all converge on their own moving surface again.
  const presets=[0,.83,1,0];
  const search=new URLSearchParams(location.search);
  let index=({calm:0,breeze:1,gust:2,sprout:3})[search.get("scene")]??1;
  let wind=presets[index],bud=Number(index===3);
  let paused=search.has("at"), time=Number(search.get("at"))||0, previous=0;
  let clock=time, restart=false;
  function step(n) {
    index=(n+presets.length)%presets.length;
    if(index===1||index===2)restart=true;
    paused=false;
  }
  addEventListener("keydown",e=>{
    if(e.key==="ArrowRight")step(index+1);
    if(e.key==="ArrowLeft")step(index-1);
    if(/^[1-4]$/.test(e.key))step(Number(e.key)-1);
    if(e.code==="Space")paused=!paused;
  });
  canvas.addEventListener("click",()=>step(index+1));

  function plate(w,h,paint) {
    const pic=document.createElement("canvas");
    pic.width=w;pic.height=h;
    paint(pic.getContext("2d"),w,h);
    return pic;
  }
  // Fine cores and very wide penumbrae have separate falloffs.
  const colors=["#6ba7ff","#60edeb","#fff1bb","#cbacff"];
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

  const palettes=[
    ["#3466ed","#63bcff","#60f5ff","#fff3d2"],
    ["#156bba","#48ccdc","#91fff2","#ffe6ad"],
    ["#5251d7","#aa93ff","#ffc3ed","#ffe2b0"]
  ];
  // root, neck, elevation, radius, angle, view elevation, colour, luminance, rings, motes per lobe
  const garden=[
    [.025,.008,644,98,.21,.48,0,.42,[6,4],9],
    [.594,.619,653,93,-.17,.58,1,.45,[7,4],9],
    [.936,.964,708,94,.24,.41,1,.64,[6,4],10],
    [.197,.148,531,163,-.24,.52,1,.9,[7,5,3],26],
    [.737,.788,497,199,.27,.58,2,.93,[7,5,3],35],
    [.436,.457,366,251,-.105,.60,0,1,[8,6,4],59],
    [.302,.276,749,83,-.43,.56,2,.72,[6,4],11]
  ];
  let used=0;
  const plants=garden.map(([root,x,y,r,angle,tilt,colour,light,rings,n],i)=>{
    const lobes=[];
    rings.forEach((size,layer)=>{
      for(let k=0;k<size;k++){
        const azimuth=(k+.36*layer+.12*i)*TAU/size+.16*(rand()-.5);
        lobes.push({layer,azimuth,long:.92+.16*rand(),width:.30+.085*rand(),
          twist:rand()-.5,phase:rand()*TAU,start:used,n});
        used+=n;
      }
    });
    // Far petals precede the raised inner whorl and near lip.
    lobes.sort((a,b)=>sin(a.azimuth)-sin(b.azimuth)+.24*(a.layer-b.layer));
    const neck=used;
    used+=r>120?66:26;
    return {root,x,y,r,angle,tilt,colour,light,lobes,neck,phase:i*1.94};
  });
  if(used>samples.length)throw Error("insufficient sample identities");
  const cycle=10;
  function gust(local){
    return wind*smooth(local/1.36)*smooth((4.38-local)/2.32);
  }

  // The pressure wave travels across the garden. Each mote stays in a small
  // neighbourhood of its own moving surface, without downwind transport.
  function mote(x,y,p,local,r,z,tint,alpha,size,depth){
    const a=local-(p.e-.5)*.56;
    const pressure=gust(a);
    const radius=r*.16*pressure*pressure*depth*(.15+.85*sqrt(p.b));
    const direction=p.p+.67*sin(1.63*a+z+p.d*TAU);
    dot(x+radius*cos(direction),y+radius*sin(direction),size,alpha,tint);
  }

  function base(g,X,Y,R,force,local){
    const {root,colour,light,phase,r,neck}=g;
    const palette=palettes[colour],bottom=root*W,L=928-Y;
    const twist=R*(.26*sin(phase+.58*time)+.18);
    const bend=-R*(.25*cos(phase)+force*.045);
    const paths=r>120?16:9;
    for(let i=0;i<paths;i++){
      const v=2*i/(paths-1)-1;
      c.beginPath(); c.moveTo(bottom+v*.085*R,930);
      c.bezierCurveTo(bottom+twist+v*R*.36,928-L*.47,
        X+bend-v*R*.14,Y+L*.24,X+v*R*.026,Y);
      c.strokeStyle=palette[i%6===0?2:i%4===0?1:0];
      c.globalAlpha=light*(i%6===0?.5:.17); c.lineWidth=i%6===0?1:.66;c.stroke();
    }
    for(let i=0;i<(r>120?66:26);i++){
      const p=samples[neck+i],u=(p.a+time*.042)%1,v=1-u,k=p.b*2-1;
      const x=v*v*v*(bottom+k*.085*R)+3*u*v*v*(bottom+twist+k*R*.36)
        +3*u*u*v*(X+bend-k*R*.14)+u*u*u*(X+k*R*.026);
      const y=928-L*(3*u*v*v*.47+3*u*u*v*.76+u*u*u);
      mote(x,y,p,local,R,phase,colour===2?3:colour,light*sin(u*PI),3+6*p.e,u*u*.23);
    }
    // Smaller, trailing streamers branch from the lower part of the stem.
    for(let j=0;j<4;j++){
      const s=j%2?1:-1,extent=.56+.29*sin(phase+j*1.59);
      const dx=s*R*extent+force*R*.035;
      const height=L*(.21+.28*(.5+.5*cos(phase+j*1.69)))+bud*R*.37;
      const end=bottom+dx+.07*R*sin(time+phase+j);
      for(let k=-4;k<=4;k++){
        c.beginPath();c.moveTo(bottom,920);
        c.bezierCurveTo(bottom+twist*.38+k*R*.023,920-height*.6,
          end-s*.39*R+k*R*.024,920-height*1.16,end,920-height);
        c.strokeStyle=palette[k===0?2:1];c.lineWidth=.66;
        c.globalAlpha=light*(k===0?.31:.071);c.stroke();
      }
      dot(end,920-height,9,light*.67,j===2?2:colour===2?3:1);
    }
  }
  const steps=32;
  const rows=Array.from({length:steps+1},()=>new Float64Array(6));
  function lobe(g,b,R,local,rot){
    const {layer,azimuth,long,width,twist,phase,start,n}=b;
    const {colour,tilt,light}=g;
    const pal=palettes[colour];
    const a=azimuth+.042*sin(time*.58+phase),dx=cos(a),dz=sin(a);
    const reach=R*long*[1,.756,.46][layer]*(1-.88*bud);
    const tall=R*[.075,.26,.31][layer]*(1-.63*bud);
    const lag=local-.55*dx*R/250;
    const cohesion=1-(.77-.13*layer)*smooth(gust(lag));
    const open=1-smooth(bud);
    const strength=light*cohesion*(.84+.14*sin(time*.67+phase));
    const pulse=.025*sin(.87*time+phase);
    const curl=.12+.08*twist+pulse;
    for(let j=0;j<=steps;j++){
      const u=j/steps;
      const f=sin(PI*u),ridge=pow(max(0,f),.62);
      const widthAt=reach*width*ridge*(.49+1.01*u);
      const radius=reach*(u+.018*sin(PI*u*2));
      // The flared rim turns back; the front lip reveals the warm central disc.
      const up=tall*u+R*open*(curl*f+.046*u*u*sin(phase)+.036*layer*f)
               +bud*R*(.17+.11*sin(phase))*u;
      const slant=.20*sin(phase+u*3.6+.34*time)+.19*twist;
      const q=rows[j];
      q[0]=radius*dx-dz*twist*reach*.2*f;
      q[1]=radius*dz*tilt-up;
      q[2]=widthAt*(-dz+slant*dx*.42);
      q[3]=widthAt*(dx*tilt+slant);
      q[4]=widthAt*.17*sin(phase+4*u);
      q[5]=widthAt*(.24+.11*cos(4*u+phase));
    }
    if(strength>.005){
      const mid=rows[20];
      halo(mid[0],mid[1],reach*.82,reach*.64,.34*strength*open,colour===2?3:colour);
      const veins=g.r>120?21:11;
      for(let j=0;j<veins;j++){
        const v=j*2/(veins-1)-1,edge=j===0||j===veins-1;
        const fold=1-v*v;
        c.beginPath();
        for(let k=0;k<=steps;k++){
          const q=rows[k],x=q[0]+q[2]*v+fold*q[4],y=q[1]+q[3]*v+fold*q[5];
          if(k)c.lineTo(x,y);else c.moveTo(x,y);
        }
        c.strokeStyle=pal[edge?(layer===2?3:2):j%5===0?2:j%2?1:0];
        c.lineWidth=edge?1.05:.64;
        c.globalAlpha=strength*(edge?.50:.14+.07*cos(10*v+phase))*(open+.035);
        c.stroke();
      }
    }
    for(let i=0;i<n;i++){
      const p=samples[start+i];
      const u=clamp(.045+.92*sqrt(p.a)+.024*sin(time*.67+p.p));
      const k=min(steps-1,Math.floor(u*steps)),m=u*steps-k;
      const v=i%4===0?1:i%4===1?-1:2*p.b-1,fold=1-v*v;
      const q=rows[k],s=rows[k+1];
      const x=(1-m)*(q[0]+q[2]*v+q[4]*fold)+m*(s[0]+s[2]*v+s[4]*fold);
      const y=(1-m)*(q[1]+q[3]*v+q[5]*fold)+m*(s[1]+s[3]*v+s[5]*fold);
      const flick=.81+.19*sin(time*1.34+p.p);
      const tint=i%12===0||layer===2&&i%4===0?2:colour===2?(i%3?3:0):i%3===0?0:1;
      mote(x+2*cos(p.p),y+2*sin(p.p),p,local-.54*(x*cos(rot)-y*sin(rot))/250,
         R,a,tint,light*flick*(.28+.72*open),(4.2+8.4*p.d*p.d)*(.54+.46*open),
         (.32+.68*u)*(1-.24*layer));
    }
  }

  function plant(g){
    const {root,x,y,r,angle,phase,light,colour}=g;
    const R=r*min(1.13,W/1570);
    const local=clock%cycle-.86-3.14*x;
    const force=gust(local);
    const lean=sin(time*.72+phase)*.058;
    const X=W*(x+(root-x)*bud*.35)+R*lean;
    const Y=y+(910-y)*.47*bud+R*.02*sin(time*.73+phase);
    base(g,X,Y,R,force,local);
    const rot=angle+lean*.37;
    c.save();c.translate(X,Y);c.rotate(rot);
    const coherent=1-.12*smooth(force);
    const opening=1-bud;
    halo(0,0,R*2.1,R*1.5,.46*light*coherent,colour===2?3:colour);
    for(const b of g.lobes)lobe(g,b,R,local,rot);
    const n=r>120?13:6;
    for(let i=0;i<n;i++){
      const a=i*2.39996+phase, u=i/n;
      const dx=R*((.12+.24*u)*cos(a)+.05*sin(time+a));
      const dy=-R*(.17+.25*u+.16*sin(a+time*.54)+bud*.17);
      const factor=light*coherent;
      c.beginPath(); c.moveTo(0,0);
      c.bezierCurveTo(-dx*.2,dy*.48,dx*.78,dy*.9,dx,dy);
      c.lineWidth=.81; c.strokeStyle=i%3?"#ffdfa3":"#bcffff";
      c.globalAlpha=factor*.71;c.stroke();
      halo(dx,dy,37,37,.49*factor,i%3?2:1);
      dot(dx,dy,6+5*u,factor,i%3?2:1);
    }
    const hot=light*(.31+.69*coherent);
    halo(0,0,R*.84,R*.57,hot,2);
    halo(0,0,R*.45,R*.29,hot,4);
    for(let i=0;i<(r>120?50:17);i++){
      const a=2.39996*i+.14*sin(time*.7+i);
      const radius=R*(.08+.054*opening)*sqrt((i+1)/(r>120?50:17));
      dot(radius*cos(a),.53*radius*sin(a),4+4.6*sin(i*.73)**2,hot,i%4?2:1);
    }
    c.restore();
  }

  function draw(){
    c.globalCompositeOperation="source-over";c.globalAlpha=1;
    c.drawImage(sky,0,0,W,H);
    c.globalCompositeOperation="lighter";
    for(let i=0;i<385;i++){
      const p=field[i],low=i>=168;
      const y=low?843+36*sin(p.a*16)+p.b*93-105*p.d:((p.b+1-(time*.012*p.e)%1)%1)*H;
      const x=p.a*W+12*sin(p.p+time*.45);
      const bright=(.59+.39*sin(time*.74+p.p))*(low?.77:.37);
      const rad=(low?3:2)+pow(p.d,4)*(low?13:9);
      dot(x,y,rad,bright,i%8===0?2:i%2);
    }
    imprint(c,ground,W/2,H/2,W,H,.92);
    for(const g of plants)plant(g);
    c.globalCompositeOperation="source-over";c.globalAlpha=1;c.drawImage(edges,0,0,W,H);
  }
  function frame(now){
    const dt=previous?min(.06,(now-previous)/1000):0;
    previous=now;
    if(!paused){
      time+=dt;
      clock+=dt;
      const k=1-exp(-dt*2.1);
      // Settle the current displacement before replaying the wave.
      wind+=((restart?0:presets[index])-wind)*k;
      if(restart&&(wind<.02||clock%cycle>8.6||clock%cycle<.6)){
        clock=0;restart=false;
      }
      bud+=(Number(index===3)-bud)*k;
      draw();
    }
    requestAnimationFrame(frame);
  }
  addEventListener("resize",resize);
  resize(); requestAnimationFrame(frame);
})();
