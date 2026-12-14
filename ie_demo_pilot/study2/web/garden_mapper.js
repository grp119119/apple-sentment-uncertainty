"use strict";
// Optical parameters only. No policy identifiers or sensor measurements in the browser.
const GardenMapper = (() => {
  const palettes = {
    sunny: ["#09111f", "#1e2128", "#ffd89b", "#fff0cf"],
    rain:  ["#040c18", "#0a1f36", "#8cc8ff", "#c9e8ff"],
    wind:  ["#04141c", "#0b2932", "#7ef0d8", "#c7fff3"],
    still: ["#050b17", "#0a1929", "#b9dcff", "#e8f5ff"]
  };
  const shape = {
    // aperture, tilt, brightness, period in seconds, sway, listening, probes, release, repose
    open:   [1,    0,   1,   4.3, 1,   0, 0, 0, 0],
    lean:   [.55, .29, .92,  4.9, .74, 0, 1, 0, 0],
    listen: [.42,-.02, .94,  3.6, .56, 1, 0, 0, 0],
    rest:   [1,    0,  .79,  6.4, .21, 0, 0, 0, 1],
    fade:   [.64,-.13, .43,  7.1, .35, 0, 0, 1, 0]
  };
  const clamp=x=>Math.max(0,Math.min(1,x));
  function targets({sky="still",mist=0,posture="open",stage=4}={}){
    const [aperture,tilt,light,period,motion,rings,probe,release,repose] = shape[posture];
    const veil=clamp((mist-.15)/.85);
    return {
      weather: Object.fromEntries(Object.keys(palettes).map(k=>[k,Number(k===sky)])),
      clarity: {veil:veil*veil, loose:.8*veil, distance:veil*(.19+.43*veil), line:1-.96*veil},
      pose: {aperture,tilt,light,period,motion,rings,probe,release,repose},
      layers: {bud:+(stage>=2), petals:+(stage>=3), outer:+(stage===4),
               shore:[.065,.16,.55,1][stage-1], seed:+(stage===1)}
    };
  }
  function make(){
    const value=targets();
    let goal=targets(), previous;
    const keys=Object.entries(value).map(([group,fields])=>[group,Object.keys(fields)]);
    return {value, update(visual,dt){
      if(visual!==previous){goal=targets(visual); previous=visual;}
      // 95% settling in 1.7 s, independent of display refresh.
      const k=1-Math.exp(-1.8*dt);
      for(const [g,names] of keys) for(const n of names){
        const delta=goal[g][n]-value[g][n];
        value[g][n]+=Math.abs(delta)<.0003?delta:delta*k;
      }
      return value;
    }};
  }
  return {palettes, targets, make};
})();
