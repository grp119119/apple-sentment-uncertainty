"use strict";
// Bouquet geometry from garden_preview/bouquet.js. Only orb.js drives the clock
// and the current public visual state. No preview controls on this page.
class GardenRenderer {
  constructor(canvas,c){
    const mapper=GardenMapper.make();
    const {pose,weather,clarity,layers}=mapper.value;
    let time=0, clock=0, phaseClock=0, pulse=0, entry=1, intensity=1;
    let wind=0, bud=0, growth=1, visibility=1;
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
    let W,scale,sky,edges,ground;
    function plate(w,h,paint) {
      const pic=document.createElement("canvas");
      pic.width=w;pic.height=h;
      paint(pic.getContext("2d"),w,h);
      return pic;
    }
    // Fine cores and very wide penumbrae have separate falloffs.
    const colors=["#6ba7ff","#60edeb","#fff1bb","#cbacff","#ff84b4"];
    const lamps=colors.map(color=>plate(64,64,g=>{
      const a=g.createRadialGradient(32,32,0,32,32,32);
      for(const [z,col] of [[0,"#ffffff"],[.11,"#f7ffff"],[.18,color+"e6"],
            [.31,color+"6e"],[.56,color+"1e"],[1,color+"00"]])a.addColorStop(z,col);
      g.fillStyle=a;g.fillRect(0,0,64,64);
    }));
    const halos=["#116fda","#0aa6ab","#ffb459","#6862e8","#9fdaff","#ff7298"].map(color=>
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
    const dot=(x,y,r,a,t)=>imprint(c,lamps[t],x,y,r,r,a*visibility);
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

    }

    // Retain the first meadow's flexible blades, tip lights and advected particles.
    // Shorter tufts occupy the openings between the three high corollas.
    const groups=[
      [.025,922,431,165,-.06,6,.84,0,.60,2.4],
      [.316,932,359,165,-.12,7,.86,1,.82,1.3],
      [.617,944,506,172,-.09,7,.87,0,.71,3.2],
      [.947,927,374,146,-.12,6,.79,2,.82,5.6],
      [.449,929,236,134,.035,5,.72,1,.72,4.8]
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
    function shoot(s,t,spread,wind) {
      const {x,y,h,span,length,width,spring,light,family,phase,main,filament,
             side,branch,roll,shift,twist,start,count}=s;
      const root=x*W;
      const palette=families[family];
      const loose=wind*drift(t,x);
      const tall=length*growth*(1-bud*(.21+.26*twist));
      const reach=span*growth*(1-.23*bud)*spread;
      const lateral=wind*spring*tall*.59*spread;
      const breath=.87+.13*sin(.8*t+shift);
      const alpha=light*(filament?.87:1)*breath*growth*(.4+.6*clarity.line);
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

    const palettes=families;
    const cycle=10;
    function gust(local){
      return wind*smooth(local/1.36)*smooth((4.38-local)/2.32);
    }

    // The pressure wave travels across the garden. Each mote stays in a small
    // neighbourhood of its own moving surface, without downwind transport.
    function mote(x,y,p,local,r,z,tint,alpha,size,depth){
      const a=local-(p.e-.5)*.56;
      const pressure=gust(a);
      const radius=r*(.16*pressure*pressure+.22*clarity.distance+.12*pose.release)*depth*(.15+.85*sqrt(p.b));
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
      // Two folds of light sprout from points on the same curved stem.
      for(const side of [-1,1]){
        const u=.45+.15*side+.04*sin(phase),v=1-u;
        const x=bottom*v*v*v+3*u*v*v*(bottom+twist)+3*u*u*v*(X+bend)+u*u*u*X;
        const y=928-L*(3*u*v*v*.47+3*u*u*v*.76+u*u*u);
        const span=side*R*(.57+.17*sin(phase+side))*(1-.53*bud);
        const lift=R*(.29+.11*sin(.86*time+phase+side)-.07*force);
        for(let j=-8;j<=8;j++){
          const d=j*.01*R;
          c.beginPath();c.moveTo(x,y);
          c.bezierCurveTo(x+span*.15+d,y-R*.36,x+span*.78,y-lift-R*.23+d*1.7,
                          x+span+.035*R*force,y-lift);
          c.strokeStyle=j===0?"#9cf5ff":"#4cbee0";c.lineWidth=.65;
          c.globalAlpha=j===0?.42:Math.abs(j)===8?.31:.095;c.stroke();
        }
      }
      return {bottom,twist,L,X,Y,bend};
    }
    // Attach to the current main stem, even as it bends or retracts.
    function branch(parent,g,X,Y,R,local){
      const {bottom,twist,L,X:px,bend}=parent;
      const u=g.joint,v=1-u;
      const ax=bottom*v*v*v+3*u*v*v*(bottom+twist)+3*u*u*v*(px+bend)+u*u*u*px;
      const ay=928-L*(3*u*v*v*.47+3*u*u*v*.76+u*u*u);
      X=ax+(X-ax)*layers.outer;
      Y=ay+(Y-ay)*layers.outer;
      const dx=X-ax,dy=Y-ay;
      const bow=.15*sin(g.phase+time*.51);
      const bx=ax+(.31+bow)*dx,by=ay+.63*dy,cx=X-(.08+bow)*dx,cy=Y-.39*dy;
      const palette=palettes[g.colour];
      for(let i=-3;i<=3;i++){
        const w=i*R*.047;
        c.beginPath();c.moveTo(ax,ay);
        c.bezierCurveTo(bx+w,by,cx-.45*w,cy,X,Y);
        c.strokeStyle=palette[i===0?2:i%3===0?1:0];
        c.globalAlpha=visibility*(i===0?.38:.2);c.lineWidth=.72;c.stroke();
      }
      for(let i=0;i<16;i++){
        const p=samples[g.neck+i],t=(p.a+time*.065)%1,s=1-t;
        const x=ax*s**3+3*t*s*s*bx+3*t*t*s*cx+t**3*X;
        const y=ay*s**3+3*t*s*s*by+3*t*t*s*cy+t**3*Y;
        mote(x,y,p,local,R,g.phase,g.colour===2?3:g.colour,.85,4+6*p.e,.19);
      }
      return {X,Y};
    }
    // Three longitudinal rails per tepal, from the throat through the recurved lip.
    // The edge rails fold back independently of the midrib.
    const petals=[
      [ [0,5,-20,-17,-32,-46,-33,-71,-44,-86,-48,-80],
        [0,5,-6,-16,-12,-46,-20,-75,-34,-93,-48,-80],
        [0,5,14,-20,11,-47,-2,-78,-29,-91,-48,-80] ],
      [ [0,5,-12,-25,-39,-47,-68,-49,-86,-37,-94,-16],
        [0,5,-21,-16,-43,-32,-68,-38,-87,-31,-94,-16],
        [0,5,-15,0,-47,-9,-67,-21,-91,-27,-94,-16] ],
      [ [0,5,6,-24,31,-47,58,-52,76,-39,74,-21],
        [0,5,16,-9,40,-28,62,-39,77,-34,74,-21],
        [0,5,21,1,48,-13,66,-25,78,-29,74,-21] ],
      [ [0,5,26,-12,55,-27,78,-18,94,0,92,20],
        [0,5,28,0,54,-12,79,-9,94,4,92,20],
        [0,5,22,21,53,15,71,9,87,10,92,20] ],
      [ [0,5,-21,-11,-49,-13,-69,4,-76,26,-65,40],
        [0,5,-21,1,-44,1,-63,10,-73,28,-65,40],
        [0,5,-18,20,-41,16,-57,17,-69,31,-65,40] ],
      [ [0,5,9,-3,40,0,53,21,44,46,27,56],
        [0,5,13,6,29,13,38,31,38,48,27,56],
        [0,5,-8,19,12,32,28,34,36,51,27,56] ]
    ];
    function rail(row,u,axis){
      const j=min(4,u*5|0),t=u*5-j;
      const a=row[2*max(j-1,0)+axis],b=row[2*j+axis];
      const d=row[2*(j+1)+axis],e=row[2*min(j+2,5)+axis];
      return b+.5*t*(d-a+t*(2*a-5*b+4*d-e+t*(3*(b-d)+e-a)));
    }
    const steps=38;
    const forms=petals.map(shape=>Array.from({length:steps+1},(_,j)=>
      shape.flatMap(row=>[rail(row,j/steps,0),rail(row,j/steps,1)])));
    // Cache warm throat to cool lip gradients for the fine refracted threads.
    function silk(stops){
      const g=c.createRadialGradient(0,0,0,0,0,98);
      stops.forEach((color,i)=>g.addColorStop(i/(stops.length-1),color));
      return g;
    }
    const fibres=silk(["#ffc076","#ffb885","#ff8b96","#e880bb","#a289ed"]);
    const rim=silk(["#ffde95","#fff5d4","#ffdaec","#ffcbf6","#a9b5ff"]);
    const rows=Array.from({length:steps+1},()=>new Float64Array(8));
    let used=sampleIndex;
    const plants=[
      // root, throat x/y, radius, tilt, phase, handedness, profile, motes, colour,
      // optional mother index and attachment parameter along that stem.
      [.204,.139,460,152,-.34,1.62,-1,.84,46,1],
      [.765,.768,402,157,.32,4.13,1,1.04,49,2],
      [.448,.461,282,201,.13,.36,1,.96,66,0],
      [.204,.236,596,91,.42,2.3,1,.86,26,1,0,.32],
      [.765,.888,596,98,.54,3.41,-1,.89,28,2,1,.29],
      [.448,.325,467,109,-.56,1.15,-1,.91,28,0,2,.40],
      [.448,.604,467,107,.48,5.9,1,.83,30,0,2,.29]
    ].map(([root,x,y,r,angle,phase,mirror,profile,n,colour,parent,joint])=>{
      const neck=used;used+=parent===undefined?66:16;
      const spans=petals.map((_,j)=>{
        const start=used; used+=n;
        return {start,n,j,phase:phase+j*2.31,w:.92+.15*rand(),h:.9+.2*rand()};
      });
      return {root,x,y,r,angle,phase,mirror,profile,colour,neck,spans,parent,joint,light:.9};
    });
    if(used>samples.length)throw Error("particle capacity");

    function surface(g,b,R,local){
      const {j,phase,start,n}=b;
      const f=forms[j], open=(1-smooth(bud))*(.26+.74*pose.aperture);
      const light=gust(local-.42*g.mirror*f[steps][2]/100);
      const cohesion=visibility*(1-.60*smooth(light))*(1-clarity.loose)*clarity.line;
      const k=R/100;
      const flutter=sin(time*.83+phase)*.044;
      const width=b.w*g.mirror*(.14+.86*open);
      for(let i=0;i<=steps;i++){
        const u=i/steps,q=rows[i],v=f[i];
        const turn=1+.12*sin(phase+.66*time+2.8*u)+.2*sin(PI*u);
        const tip=u*u*(flutter*90+3*cos(time*.54+phase));
        const fold=sin(PI*u)*u;
        q[0]=v[2]*width+g.mirror*tip*.47;
        q[1]=(v[3]*g.profile*b.h+tip+u*u*8*sin(phase*1.7))*open-40*u*(1-open);
        q[2]=(v[0]-v[2])*width*turn;
        q[3]=(v[1]-v[3])*g.profile*turn*open;
        q[4]=(v[4]-v[2])*width;
        q[5]=(v[5]-v[3])*g.profile*open;
        q[6]=fold*(3.8*sin(u*21+phase+time*.52)+1.9*cos(u*32+phase))*open;
        q[7]=fold*1.4*sin(phase+11*u+time*.36)*width;
      }
      // Open mesh only. No filled silhouettes beneath the motes.
      c.save();c.scale(k,k);
      if(open*cohesion>.003) for(let i=-15;i<=15;i++){
        const v=i/15,edge=Math.abs(v),lip=edge*edge;
        const riffle=sin(10*v+phase)*.7;
        const gloss=.5+.5*cos(12*v+phase+sin(.6*time+phase)*.46);
        c.strokeStyle=edge===1||i===0?rim:fibres;
        c.globalAlpha=open*cohesion*(edge===1?.42:i===0?.31:.079+.235*gloss**3);
        c.lineWidth=(edge===1?.87:i===0?.79:.62)/k;
        c.beginPath();
        for(let m=0;m<=steps;m++){
          const q=rows[m];
          const x=q[0]+edge*q[v<0?2:4]+q[7]*(lip+riffle);
          const y=q[1]+edge*q[v<0?3:5]+q[6]*(lip+.24*riffle);
          if(!m)c.moveTo(x,y);else c.lineTo(x,y);
        }
        c.stroke();
      }
      c.restore();
      for(let i=0;i<n;i++){
        const p=samples[start+i],u=.054+.918*((i+p.a)/n)**.87+.018*sin(time*.76+p.p);
        const m=u*steps|0,mix=u*steps-m,v=i%6===0?1:i%6===1?-1:p.e*2-1;
        const t=Math.abs(v),q=rows[m],d=rows[m+1],side=v<0?2:4;
        const x=k*((1-mix)*(q[0]+t*q[side]+q[7]*t*t)+mix*(d[0]+t*d[side]+d[7]*t*t));
        const y=k*((1-mix)*(q[1]+t*q[side+1]+q[6]*t*t)+mix*(d[1]+t*d[side+1]+d[6]*t*t));
        mote(x,y,p,local-.54*x/250,R,phase,i%7===0?2:i%2?3:4,
          (.78+.21*sin(time*1.36+p.p))*(.26+.74*open+.19*clarity.loose)*layers.bud,
          (5+10*p.d**3)*(.65+.35*sqrt(k)),.31+.69*u);
      }
    }

    const stamens=[[-12,-47],[-4,-56],[6,-51],[17,-44],
      [23,-34],[1,-39],[11,-61]];
    function plant(g,parent){
      const {root,x,y,r,angle,phase,mirror,spans}=g;
      if(parent && layers.outer<.005)return;
      visibility=parent?layers.outer:1;
      const R=r*min(1.12,W/1570)*growth*visibility,k=R/100;
      const local=clock%cycle-.86-3.14*x,force=gust(local);
      const sway=.058+.085*weather.wind+.058*weather.rain;
      const lean=sin(time*.72+phase)*sway*pose.motion+pose.tilt+.08*force;
      let X=W*(x+(root-x)*bud*.35)+R*lean;
      let Y=y+(910-y)*(.47*bud+.39*layers.seed+.12*pose.release*(1-layers.seed))+R*.02*sin(time*.73+phase);
      const stem=parent?branch(parent,g,X,Y,R,local):base(g,X,Y,R,force,local);
      if(parent)({X,Y}=stem);
      c.save();c.translate(X,Y);c.rotate(angle+lean*.54);
      halo(0,-R*.22,2.65*R,1.9*R,.43*visibility,3);
      halo(0,-R*.09,1.53*R,1.26*R,.42*(1-bud)*visibility,5);
      const breath=.5+.5*sin(phaseClock+.2*phase);
      if(!parent)resonance(R,breath);
      if(layers.bud>.001){
        for(let j=0;j<3;j++)surface(g,spans[j],R,local);
        for(let i=0;i<stamens.length;i++){
          const [dx,dy]=stamens[i];
          const sx=k*mirror*(dx+sin(i+time*.65+phase)*2.2)*(1+.65*bud);
          const sy=k*(dy*g.profile+3*sin(i*2.1+.47*time+phase))*(1+.52*pose.probe);
          c.beginPath();c.moveTo(0,8*k);c.bezierCurveTo(-4*k,-R*.19,sx*.67,sy*.92,sx,sy);
          c.strokeStyle="#ffe49c";c.lineWidth=.48*k;c.globalAlpha=.46*visibility*layers.bud;c.stroke();
          halo(sx,sy,21*k,17*k,.64*visibility*layers.bud,2);
          dot(sx,sy,(i===6?6:8)*sqrt(k),.97*layers.bud,2);
        }
        for(let j=3;j<6;j++)surface(g,spans[j],R,local);
      }
      const voice=parent?0:pulse;
      halo(0,0,R*.66,R*.51,(.75+.17*breath)*visibility,2);
      halo(0,0,R*1.07,R*.92,voice*.85,4);
      halo(0,0,R*.28,R*.22,.54*visibility,4);
      for(let i=0;i<18;i++){
        const a=2.39996*i+.14*sin(time*.7+i),d=R*(.084+.11*voice+.23*layers.seed)*sqrt((i+1)/18);
        dot(d*cos(a),d*sin(a)*.57,4+3*sin(i*.73)**2+3*voice,.7+.25*voice,i%4?2:3);
      }
      c.restore();
      visibility=1;
      return stem;
    }
    // Listening and resting are different, localized motions of light.
    function resonance(r,breath){
      if(pose.rings>.005){
        for(let j=0;j<2;j++){
          const v=(phaseClock/TAU+.5*j)%1;
          for(let i=0;i<54;i++){
            const a=i*TAU/54, radius=r*(.26+.67*v);
            dot(radius*cos(a),radius*.64*sin(a),7,pose.rings*.84*sin(PI*v),1);
          }
        }
      }
      if(pose.repose>.005){
        for(let i=0;i<48;i++){
          const a=i*TAU/48+.17*time;
          dot(r*.76*cos(a),r*(.27+.12*sin(a)),6,pose.repose*(.46+.27*breath),2);
        }
      }
      halo(0,0,r*2,r*1.7,(.32+.12*breath)*layers.seed,1);
    }

    // Cache weather light and haze separately from the botanical geometry.
    const washes=["sunny","rain","wind"].map(name=>{
      const [top,bottom,hue]=GardenMapper.palettes[name];
      const pic=plate(480,300,(g,w,h)=>{
        const a=g.createLinearGradient(0,0,0,h);
        a.addColorStop(0,top);a.addColorStop(.68,bottom);a.addColorStop(1,"#010612");
        g.fillStyle=a;g.fillRect(0,0,w,h);
        const x=w*(name==="sunny"?.69:.48),y=h*(name==="rain"?.18:.42);
        const light=g.createRadialGradient(x,y,0,x,y,w*.67);
        light.addColorStop(0,hue+"63");light.addColorStop(1,hue+"00");
        g.fillStyle=light;g.fillRect(0,0,w,h);
      });
      return [name,pic];
    });
    const fog=plate(480,260,(g,w,h)=>{
      for(let i=0;i<16;i++){
        const x=w*(.5+.31*sin(i*2.1)),y=h*(.5+.18*sin(i*3.7));
        const a=g.createRadialGradient(x,y,0,x,y,95);
        a.addColorStop(0,"#b6deff34");a.addColorStop(1,"#76adcc00");
        g.fillStyle=a;g.fillRect(0,0,w,h);
      }
    });
    function atmosphere(){
      for(const [name,pic] of washes)imprint(c,pic,W/2,H/2,W,H,.77*weather[name]);
      c.globalCompositeOperation="lighter";
      if(weather.rain>.003){
        for(let i=230;i<435;i++){
          const p=field[i],y=(p.b+clock*(.19+.15*p.d))%1;
          dot(p.a*W-29*y,H*y,4+p.e*6,.63*weather.rain*sin(PI*y),0);
        }
      }
      if(weather.sunny>.003){
        c.save();c.transform(1,0,-.47,1,0,0);
        for(let i=0;i<6;i++)
          halo(W*(.51+.098*i+.02*sin(time*.4+i)),165,W*.15,1550,.24*weather.sunny,2);
        c.restore();
      }
    }
    function garden(){
      const spread=min(1.17,W/1540);
      const stems=[];
      for(const g of plants)stems.push(plant(g,stems[g.parent]));
      const grassWind=wind<=.83?wind*.43/.83:.43+.57*(wind-.83)/.17;
      for(const s of shoots)shoot(s,time,spread,grassWind);
    }
    function draw(){
      c.globalCompositeOperation="source-over";c.globalAlpha=1;
      c.drawImage(sky,0,0,W,H);
      atmosphere();
      for(let i=0;i<224;i++){
        const p=field[i],low=i>=148;
        const y=low?843+36*sin(p.a*16)+p.b*93-105*p.d:((p.b+1-(time*.012*p.e)%1)%1)*H;
        const x=p.a*W+12*sin(p.p+time*.45);
        const bright=(.59+.39*sin(time*.74+p.p))*(low?.77*layers.shore:.37);
        const rad=(low?3:2)+pow(p.d,4)*(low?13:9);
        dot(x,y,rad,bright,i%8===0?2:i%2);
      }
      imprint(c,ground,W/2,H/2,W,H,.92*layers.shore);
      // Move the whole garden clear of the consent copy, then restore full width.
      const full=W, compact=innerWidth<800;
      const zoom=1-entry*(compact?.65:.24);
      c.save();
      W=full*(compact?1:1-.51*entry)/zoom;
      c.translate(full-W*zoom,compact?0:H*(1-zoom));
      c.scale(zoom,zoom);
      garden();
      W=full;
      c.restore();
      c.globalCompositeOperation="source-over";
      if(clarity.veil>.001){
        for(let i=0;i<3;i++){
          const x=W*(.14+.36*i+.095*sin(time*.23+i));
          imprint(c,fog,x,H*(.45+.13*cos(time*.34+2*i)),W*.98,H*.96,.86*clarity.veil);
        }
      }
      c.globalAlpha=1;c.drawImage(edges,0,0,W,H);
      c.globalAlpha=1-intensity*pose.light;
      if(c.globalAlpha>.001)c.drawImage(sky,0,0,W,H);
      c.globalAlpha=1;
    }

    this.resize=resize;
    this.draw=(dt,visual,screen,amplitude)=>{
      mapper.update(visual,dt);
      time+=dt*pose.motion*(1+.62*weather.wind+.43*weather.rain);
      clock+=dt*(1+.53*weather.wind+.24*weather.rain);
      phaseClock+=dt*TAU/pose.period;
      pulse+=(clamp(amplitude)-pulse)*(1-exp(-dt*9));
      const k=1-exp(-dt*1.9);
      entry+=((screen==="ready"?1:0)-entry)*k;
      intensity+=((screen==="ended"?.06:1)-intensity)*k;
      wind=(.83+.17*weather.wind+.11*weather.rain-.27*weather.sunny)*(.24+.76*pose.motion);
      bud=1-layers.petals;
      growth=.19+.56*layers.bud+.25*layers.petals;
      draw();
    };
    resize();
  }
}
