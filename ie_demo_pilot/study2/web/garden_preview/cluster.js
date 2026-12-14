"use strict";
// A standalone visual study. Same inhabitants, camera and lighting for every wind level.
// Numbers here are preview controls, never policy inputs or experiment observations.
(() => {
  const canvas = document.querySelector("#garden");
  const c = canvas.getContext("2d");
  const air = document.querySelector("#air");
  const {sin,cos,PI,pow,min,max,sqrt,exp} = Math;
  const TAU = PI*2;
  const clamp = v => min(1,max(0,v));
  const smooth = v => { v=clamp(v); return v*v*(3-2*v); };
  let seed=736147;
  const rand = () => (seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296;
  const particle = () => ({a:rand(),b:rand(),d:rand(),p:TAU*rand(),e:rand()});
  const field = Array.from({length:720},particle);
  const samples = Array.from({length:3400},particle);
  const H=900;
  let W,scale;
  // A travelling gust has a leading edge and a trailing edge. Between gusts
  // the finite set of motes all converge on their own moving surface again.
  const presets=[0,.83,1,0];
  const search=new URLSearchParams(location.search);
  let index=({calm:0,breeze:1,gust:2,sprout:3})[search.get("scene")]??1;
  const moods=["still","sunny","rain","wind"];
  const mapper=GardenMapper.make();
  let atmosphere=!search.has("black"),grassLines=!search.has("points");
  let visual={sky:moods.includes(search.get("sky"))?search.get("sky"):"still",mist:.52};
  let weather=mapper.update(visual,20).weather;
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
    const mood=["KeyQ","KeyW","KeyE","KeyR"].indexOf(e.code);
    if(mood>=0){
      visual={...visual,sky:moods[mood]};
      if(paused){weather=mapper.update(visual,20).weather;draw();}
    }
    if(e.code==="Space")paused=!paused;
    if(e.code==="KeyG"){atmosphere=!atmosphere;draw();}
    if(e.code==="KeyL"){grassLines=!grassLines;draw();}
  });
  canvas.addEventListener("click",()=>step(index+1));

  const themes={
    still:["#539bff","#63f5f2","#ffe7aa","#ac9cff"],
    sunny:["#ed9468","#ffcd8a","#fff3bc","#e9afce"],
    rain: ["#377be0","#8bd8ff","#e8f2ff","#819fee"],
    wind: ["#2fbaee","#62f8ce","#ceffe8","#88dbe6"]
  };
  const rgb=hex=>[1,3,5].map(k=>parseInt(hex.slice(k,k+2),16));
  const swatches=moods.map(m=>themes[m].map(rgb));
  // All flowers and stems use only these radial points, including their cores.
  const lamps=Array.from({length:5},()=>{
    const node=document.createElement("canvas");
    node.width=node.height=32;
    const ctx=node.getContext("2d");
    return {node,ctx,pixels:ctx.createImageData(32,32)};
  });
  const falloff=Array.from({length:32*32},(_,i)=>{
    const d=((i%32-15.5)**2+(Math.floor(i/32)-15.5)**2)/256;
    return [Math.min(1,1.45*exp(-17*d)+.38*exp(-5.4*d)),.64*exp(-30*d)];
  });
  let previousInk="";
  function tintSprites(){
    const cols=lamps.map((_,i)=>i===4?[255,123,175]:[0,1,2].map(j=>
      Math.round(moods.reduce((v,m,k)=>v+weather[m]*swatches[k][i][j],0))));
    const key=cols.join();
    if(key===previousInk)return;
    previousInk=key;
    lamps.forEach(({ctx,pixels},i)=>{
      const dst=pixels.data, rgb=cols[i];
      for(let p=0;p<falloff.length;p++){
        const [opacity,white]=falloff[p];
        for(let j=0;j<3;j++)dst[4*p+j]=rgb[j]+(255-rgb[j])*white;
        dst[4*p+3]=255*opacity;
      }
      ctx.putImageData(pixels,0,0);
    });
  }
  function dot(x,y,r,a,t){
    if(a<.001)return;
    c.globalAlpha=min(a,1);
    c.drawImage(lamps[t].node,x-r*.5,y-r*.5,r,r);
  }
  // Independent atmospheric canvas. Only this layer contains the pools of
  // light, three oblique shafts and slow drifting mist. No plant geometry.
  air.width=640;air.height=360;
  const back=air.getContext("2d");
  const skies=moods.map(m=>{
    const tile=document.createElement("canvas");
    tile.width=air.width;tile.height=air.height;
    const g=tile.getContext("2d");
    const [top,bottom,light,shine]=GardenMapper.palettes[m];
    const bg=g.createLinearGradient(0,0,0,360);
    bg.addColorStop(0,top);bg.addColorStop(.62,bottom);bg.addColorStop(1,"#020613");
    g.fillStyle=bg;g.fillRect(0,0,640,360);
    g.globalCompositeOperation="lighter";
    const tints=[themes[m][1],themes[m][3],themes[m][0]];
    for(let i=0;i<3;i++){
      const x=[257,514,83][i],y=[140,238,260][i];
      const glow=g.createRadialGradient(x,y,0,x,y,225);
      glow.addColorStop(0,tints[i]+"29");glow.addColorStop(.55,tints[i]+"0c");
      glow.addColorStop(1,tints[i]+"00");
      g.fillStyle=glow;g.fillRect(0,0,640,360);
    }
    const shaft=document.createElement("canvas");
    shaft.width=640;shaft.height=360;
    const b=shaft.getContext("2d");
    b.save();b.transform(1,0,-.55,1,0,0);
    for(const [x,width] of [[303,39],[381,73],[470,26]]){
      const beam=b.createLinearGradient(x-width,0,x+width,0);
      beam.addColorStop(0,light+"00");beam.addColorStop(.48,shine+(m==="sunny"?"26":"12"));
      beam.addColorStop(1,light+"00");b.fillStyle=beam;b.fillRect(x-width,0,2*width,360);
    }
    b.restore();b.globalCompositeOperation="destination-in";
    const fall=b.createLinearGradient(0,0,0,330);
    fall.addColorStop(0,"#ffffffde");fall.addColorStop(1,"#ffffff00");
    b.fillStyle=fall;b.fillRect(0,0,640,360);g.drawImage(shaft,0,0);
    return tile;
  });
  const fog=document.createElement("canvas");
  fog.width=360;fog.height=160;
  const vapor=fog.getContext("2d");
  vapor.scale(1,.42);
  for(let i=0;i<18;i++){
    const x=180+79*sin(i*1.05),y=190+72*cos(i*2.32);
    const haze=vapor.createRadialGradient(x,y,0,x,y,94);
    haze.addColorStop(0,"#9cbcdc42");haze.addColorStop(1,"#bddeff00");
    vapor.fillStyle=haze;vapor.fillRect(0,0,360,381);
  }
  function drawAir(){
    air.hidden=!atmosphere;
    if(!atmosphere)return;
    back.globalCompositeOperation="source-over";
    let total=0;
    for(let i=0;i<moods.length;i++){
      const weight=weather[moods[i]];
      if(weight<.0001)continue;
      total+=weight;back.globalAlpha=weight/total;back.drawImage(skies[i],0,0);
    }
    back.globalCompositeOperation="lighter";
    back.globalAlpha=mapper.value.clarity.veil*.76;
    for(let i=0;i<4;i++){
      back.drawImage(fog,-190+197*i+87*sin(.12*time+i*3),112+68*cos(.14*time+i*1.42),458,205);
    }
  }
  function resize() {
    const dpr=min(devicePixelRatio||1,2);
    canvas.width=Math.round(innerWidth*dpr); canvas.height=Math.round(innerHeight*dpr);
    scale=canvas.height/H; W=canvas.width/scale;
    c.setTransform(scale,0,0,scale,0,0);
    tintSprites();
    draw();
  }

  // Retain the first meadow's flexible blades, tip lights and advected particles.
  // Shorter tufts occupy the openings between the three branching plants.
  const groups=[
    [.025,922,431,165,-.06,6,.84,0,.60,2.4],
    [.316,932,359,165,-.12,7,.86,1,.82,1.3],
    [.633,944,429,168,-.09,7,.87,0,.71,3.2],
    [.947,927,374,146,-.12,6,.79,2,.82,5.6],
    [.449,929,236,134,.035,5,.72,1,.72,4.8]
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
      const count=(filament?18:46)+(main?40:0);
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
  function shoot(s,t,spread,wind) {
    const {x,y,h,span,length,width,spring,light,family,phase,main,filament,
           side,branch,roll,shift,twist,start,count}=s;
    const root=x*W;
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
    const tip=sections[N];
    if(grassLines && filament){
      c.beginPath();c.moveTo(sections[0][0],sections[0][1]);
      for(let k=1;k<=N;k++)c.lineTo(sections[k][0],sections[k][1]);
      c.strokeStyle="#cce9ff";c.lineWidth=.69;
      c.globalAlpha=.32*alpha;c.stroke();
    }
    const pearl=filament?(main?13:11):9;
    const tint=filament&&twist>.34?2:family===2?3:family;
    dot(tip[0],tip[1],pearl*(.9+.24*sin(t*1.1+shift)),alpha,tint);
    for(let i=0;i<count;i++){
      const p=samples[start+i];
      const u=((i+.91*p.a)/count+t*(.015+.004*p.d))%1;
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
      const strength=alpha*(.86+.86*sparkle)*smooth(u*8)*smooth((1-u)*17);
      const radius=(6.1+6.4*pow(p.d,2))*(1+travel*.38);
      dot(xx+blown+sin(p.p)*p.d*9,yy-arc+cos(p.p)*p.d*9,radius,strength,
          i%11===0?2:i%3===1?0:family===2?3:1);
    }
    // A denser seam of luminous motes peels away from a few leading edges.
    // Their staggered flight phases keep the plume attached to the moving tip.
    if(!filament && h>400){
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

  let used=sampleIndex;
  // A branch starts at a material coordinate on its parent's curved stem.
  // Each row gives the foot, then two or three flower centres in world space.
  const beds=[
    [.213, [.154,461,150,-.42,1,45,.96], [.252,584,96,.39,.39,24,.75]],
    [.742, [.782,410,169,.30,1,52,.95], [.890,597,105,.48,.35,27,.70]],
    [.444, [.469,307,220,.11,1,81,1], [.318,437,114,-.47,.48,33,.80],
            [.590,513,122,.42,.31,35,.82]]
  ];
  // Positions of the six filament bundles. Only the outward sweep and
  // recurved tip of a lily are retained. No solid surface or enclosing path.
  const arcs=[
    [-.12,-.43,-.21,-1.16,-.46,-.86],
    [-.32,-.51,-.96,-.69,-1,-.21],
    [.22,-.45,.78,-.79,.88,-.35],
    [.39,-.26,1.07,-.29,1,.15],
    [.25,.02,.57,.44,.18,.55],
    [-.47,-.16,-.92,.14,-.68,.41]
  ];
  const plants=beds.map(([root,...heads],i)=>heads.map(([x,y,r,angle,fork,n,openness],j)=>{
    const phase=2.25*i+j*3.46,neck=used,neckCount=j?32:72;
    used+=neckCount;
    const plumes=arcs.map((curve,l)=>{
      const start=used;
      used+=n;
      return {curve,l,start,n,phase:phase+l*2.32,twist:rand()-.5,span:.85+.24*rand()};
    });
    return {root,x,y,r,angle,fork,openness,phase,neck,neckCount,plumes,mirror:i===0?-1:1};
  }));
  if(used>samples.length)throw Error("too few particle identities");
  function cubic(u,a,b,c,d){
    const v=1-u;
    return a*v*v*v+3*b*u*v*v+3*c*u*u*v+d*u*u*u;
  }
  function stem(g,parent){
    const {root,x,y,r,phase,neck,neckCount,fork}=g;
    const R=r*min(1.15,W/1600),local=clock%cycle-.86-3.14*x;
    const u=fork,branch=!!parent;
    const X0=branch?cubic(u,parent.X0,parent.X1,parent.X2,parent.X):W*root;
    const Y0=branch?cubic(u,parent.Y0,parent.Y1,parent.Y2,parent.Y):928;
    const X=x*W+R*.069*sin(time*.69+phase)-bud*(x-root)*W*.27;
    const Y=y+(907-y)*.42*bud+R*.021*sin(.76*time+phase);
    const s=Math.sign(X-X0),height=Y0-Y;
    const turn=g.mirror*(.43+.13*sin(time*.66+phase));
    const X1=X0+(branch?-.18*s:turn)*R,Y1=Y0-height*.64;
    const X2=X+(branch?.12*s:-turn*.84)*R,Y2=Y+height*.52;
    const rot=g.angle+.065*sin(time*.69+phase);
    for(let j=0;j<neckCount;j++){
      const p=samples[neck+j],s=((j+.15+.68*p.b)/neckCount+time*.027)%1;
      const side=R*.39*(p.d-.5);
      dot(cubic(s,X0,X1+side,X2-side*.79,X),cubic(s,Y0,Y1+side*.49,Y2+side*.47,Y),
          6.1+5.2*p.a,.61+.26*sin(s*PI),j%3?1:0);
    }
    return {X0,Y0,X1,Y1,X2,Y2,X,Y,R,local,rot};
  }

  const knots=36;
  const stream=Array.from({length:knots+1},()=>new Float64Array(6));
  function spray(g,head,b){
    const {R,local,rot}=head,{curve,l,start,n,phase,twist,span}=b;
    const open=(1-bud)*g.openness;
    const [ax,ay,bx,by,tx,ty]=curve;
    const sx=R*g.mirror*span*(.14+.86*open);
    const swing=.06*sin(time*.72+phase);
    const pulse=.055*sin(.86*time+phase);
    for(let j=0;j<=knots;j++){
      const u=j/knots;
      const x=sx*cubic(u,0,ax,bx+swing,tx+swing*1.3);
      const y=R*(open*cubic(u,0,ay,by+pulse,ty+.15*twist+pulse)-(1-open)*(.34+.12*cos(phase))*u);
      // A loosely twisting cross section opens toward the rim. Its strands
      // terminate at different points instead of closing into a petal outline.
      const w=R*(.022+.147*open)*sin(PI*u*.935)*(.95+.17*sin(PI*u+phase));
      const turn=.85*sin(u*3+phase+time*.36);
      const p=stream[j];
      p[0]=x;p[1]=y;
      p[2]=w*(-ty+.3*turn);
      p[3]=w*(tx+.31*cos(phase+3*u));
      p[4]=w*.53*cos(4*u+twist);
      p[5]=w*turn;
    }
    for(let j=0;j<n;j++){
      const p=samples[start+j],u=.064+.91*((j+.89*p.a)/n)**.96+.019*sin(time*.61+p.p);
      const k=u*knots|0,d=u*knots-k;
      const a=stream[k],b=stream[k+1];
      const v=sin((p.e-.5)*PI),fold=1-v*v,grain=(.022+.054*u)*R*(p.d-.5);
      const x=(1-d)*(a[0]+a[2]*v+a[4]*fold)+d*(b[0]+b[2]*v+b[4]*fold)+grain*cos(p.p);
      const y=(1-d)*(a[1]+a[3]*v+a[5]*fold)+d*(b[1]+b[3]*v+b[5]*fold)+grain*sin(p.p);
      const localTime=local-.54*(x*cos(rot)-y*sin(rot))/250;
      const sparkle=.8+.2*cos(time*1.24+p.p);
      const accent=j%9===0||j%17===4;
      const tint=accent&&bud<.45?(j%9===0?4:2):j%5===1?3:j%2;
      const size=(6.8+7.6*p.d*p.d)*(accent?1.15:1)*(.62+.38*open);
      mote(x,y,p,localTime,R,phase,tint,sparkle*(.49+.51*open)*smooth(7*u),size,.34+.66*u);
    }
  }
  function bloom(g,head){
    const {X,Y,R,rot,local}=head;
    const {phase}=g;
    const hot=1-.13*gust(local);
    c.save();c.translate(X,Y);c.rotate(rot);
    for(const b of g.plumes)spray(g,head,b);
    for(let i=0;i<6;i++){
      const a=i*2.4+phase;
      const x=R*(.28*cos(a)+.068*sin(a+time*.7));
      const y=-R*(.29+.16*sin(a)+.08*sin(a+time*.58)+.2*bud);
      dot(x,y,9+3*sin(a),hot,i%2?1:bud<.45?4:0);
    }
    for(let i=0;i<19;i++){
      const a=2.39996*i+.17*sin(.72*time+i),r=R*.137*sqrt(i/19);
      dot(r*cos(a),.66*r*sin(a),6+4*cos(i)**2,hot,i%4===0&&bud<.45?2:i%2);
    }
    c.restore();
  }
  function plant(group){
    const parent=stem(group[0]);
    for(let i=1;i<group.length;i++)bloom(group[i],stem(group[i],parent));
    bloom(group[0],parent);
  }
  function draw(){
    drawAir();
    c.globalCompositeOperation="source-over";c.globalAlpha=1;
    tintSprites();
    c.clearRect(0,0,W,H);
    c.globalCompositeOperation="lighter";
    for(let i=0;i<144;i++){
      const p=field[i],low=i>=93;
      const y=low?843+36*sin(p.a*16)+p.b*93-105*p.d:((p.b+1-(time*.012*p.e)%1)%1)*H;
      const x=p.a*W+12*sin(p.p+time*.45);
      const bright=(.59+.39*sin(time*.74+p.p))*(low?.77:.37);
      const rad=(low?3:2)+pow(p.d,4)*(low?13:9);
      dot(x,y,rad,bright,i%8===0?2:i%2);
    }
    const spread=min(1.17,W/1540);
    for(const g of plants)plant(g);
    // Preserve the original meadow's 0 / .43 / 1 wind levels. The passing
    // local loss of cohesion affects the lilies independently.
    const grassWind=wind<=.83?wind*.43/.83:.43+.57*(wind-.83)/.17;
    for(const s of shoots)shoot(s,time,spread,grassWind);
  }
  function frame(now){
    const dt=previous?min(.06,(now-previous)/1000):0;
    previous=now;
    if(!paused){
      weather=mapper.update(visual,dt).weather;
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
