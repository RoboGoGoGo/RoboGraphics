"use strict";
const $ = id => document.getElementById(id);
const all = q => Array.from(document.querySelectorAll(q));
const paths = {
  help:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 4 3q-1 .5-1 2M12 17h.01",
  download:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  grid:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  image:"M3 4h18v16H3zM3 16l6-6 6 6 3-3 3 3M16 9h.2",
  video:"M2 5h14v14H2zM16 10l6-4v12l-6-4",
  search:"M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0M15 15l6 6",
  cube:"M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10",
  layers:"M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  normal:"M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 12l5-5M12 12v9M12 12l-9-2",
  play:"M6 4l13 8-13 8z", pause:"M6 5h4v14H6zM14 5h4v14h-4z",
  next:"M5 5l10 7L5 19zM19 5v14",prev:"M19 5 9 12l10 7zM5 5v14",
  tune:"M3 6h5m4 0h9M3 12h10m4 0h4M3 18h4m4 0h10M8 4h4v4H8zM13 10h4v4h-4zM7 16h4v4H7z",
  reset:"M4 5v6h6M4 11a8 8 0 1 1 2 7",
  loop:"M3 11V9a3 3 0 0 1 3-3h14l-3-3M20 6l-3 3M21 13v2a3 3 0 0 1-3 3H4l3-3M4 18l3 3",
  close:"M5 5l14 14M19 5 5 19",expand:"M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"
};
function icon(key) {
  return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" aria-hidden="true"><path d="'+paths[key]+'"/></svg>';
}
all("[data-icon]").forEach(el=>el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
let meta,items,playing=false,repeat=true,rendering=false,dirty=false,seq=0,objectURL,lastParams;
const defaults={zoom:1,yaw:0,pitch:0,exposure:0,angle:0,warm:0,power:3.2,soft:1.4};
const state={...defaults,scene:"workbench",channel:"rgb",frame:0,size:"standard"};
const params=()=>new URLSearchParams(state).toString();
let hideTimer;
function note(text,ms=4000) {
  clearTimeout(hideTimer);
  $("notice").textContent=text;
  $("notice").hidden=false;
  if(ms) hideTimer=setTimeout(()=>$("notice").hidden=true,ms);
}
async function get(path) {
  const res=await fetch("/"+path);
  if(!res.ok) throw new Error((await res.text()).slice(0,280));
  return res;
}
function highlight(sel,attr,val) {
  all(sel).forEach(el=> {
    const on=el.dataset[attr]===val;
    el.classList.toggle("selected",on);
    el.setAttribute("aria-pressed",String(on));
  });
}
function fill(el) {
  el.style.setProperty("--fill",100*(Number(el.value)-Number(el.min))/(Number(el.max)-Number(el.min)||1)+"%");
}
const fields=[
 ["camera","fov","Field of view",12,95,1,"°"],
 ["camera","zoom","Distance",.3,4,.01,"×"],
 ["camera","exposure","Exposure",-3,3,.1," EV"],
 ["light","angle","Direction",-180,180,1,"°"],
 ["light","power","Intensity",0,8,.1,""],
 ["light","soft","Softness",0,5,.1,""],
 ["light","warm","Warmth",-1,1,.05,""]
];
for(const [group,id,title,min,max,step] of fields) {
  const div=document.createElement("div");
  div.className="param";
  div.innerHTML='<label for="'+id+'">'+title+'<output id="'+id+'Out"></output></label><input type="range" id="'+id+'" min="'+min+'" max="'+max+'" step="'+step+'">';
  $(group).append(div);
  $(id).oninput=e=>{
    state[id]=Number(e.target.value);
    if(group==="light") highlight("[data-light]","light","");
    if(group==="camera"&&id!=="exposure") highlight("[data-view]","view","");
    controls(); refresh();
  };
}
function controls() {
  for(const [,id,,, ,step,unit] of fields){
    $(id).value=state[id];
    $(id+"Out").textContent=Number(state[id]).toFixed(step===1?0:step<.1?2:1)+unit;
    fill($(id));
  }
}
function timeline() {
  $("scrub").value=state.frame;fill($("scrub"));
  $("time").textContent=(state.frame/meta.hz).toFixed(2)+" s";
  $("position").textContent="Frame "+(state.frame+1)+" / "+meta.frames;
  $("duration").textContent=((meta.frames-1)/meta.hz).toFixed(2)+" s";
}
let pendingPreview;
function refresh() {
  $("pixel").hidden=true;
  if(!meta) return;
  dirty=true;
  if(rendering) return;
  rendering=true;
  view.setAttribute("aria-busy","true");
  pendingPreview=renderQueue();
}
async function renderQueue() {
  while(dirty&&meta) {
    dirty=false;
    const query=params(), id=seq;
    try {
      const image=await get("preview?"+query);
      const url=URL.createObjectURL(await image.blob());
      const buffer=new Image();buffer.src=url;
      await buffer.decode();
      if(id!==seq) {URL.revokeObjectURL(url);continue;}
      $("view").src=url;$("view").hidden=false;$("loading").hidden=true;
      if(objectURL) URL.revokeObjectURL(objectURL);
      objectURL=url;lastParams=query;
    } catch(e) {
      if(id===seq){play(false);note(e.message);$("loading").hidden=true;}
    }
  }
  rendering=false;
  view.setAttribute("aria-busy","false");
}
function list() {
  const q=$("search").value.trim().toLowerCase();
  $("list").replaceChildren();
  let prev="",n=0;
  for(const [key,title] of items) {
    if(!(key+" "+title).toLowerCase().includes(q)) continue;
    const stock=!key.startsWith("physics-");
    const group=stock?"Featured":"RoboPhysics";
    if(prev!==group){
      const g=document.createElement("div");g.className="group";g.textContent=group;
      $("list").append(g);prev=group;
    }
    const btn=document.createElement("button");
    btn.className="scene"+(stock?" feature":"");
    btn.dataset.scene=key;
    if(stock) {
      const img=new Image();img.alt="";img.loading="lazy";
      img.src="/thumb?scene="+encodeURIComponent(key);
      btn.append(img);
    }
    const label=document.createElement(stock?"strong":"span");
    label.textContent=title;btn.append(label);btn.onclick=()=>choose(key);
    $("list").append(btn);n++;
  }
  if(!n) $("list").textContent="No matching scenes";
  $("count").textContent=n;
  highlight("[data-scene]","scene",state.scene);
}
function reset(){
  if(!meta)return;
  Object.assign(state,defaults,{fov:meta.fov});
  highlight("[data-light]","light","home");
  highlight("[data-view]","view","home");
  controls();refresh();
}
function glassTarget(id=0){
  $("glass").disabled=!id;
  $("glass").checked=false;
  $("glass").value=id;
  $("glassName").textContent=id?"Glass on part "+id:"Pick a part for glass";
}
async function choose(key){
  glassTarget();lastParams=undefined;
  const current=++seq;play(false);meta=null;
  state.scene=key;state.frame=0;
  $("loading").hidden=false;$("pixel").hidden=true;
  $("loading").textContent="Preparing view…";
  highlight("[data-scene]","scene",key);
  try{
    const data=await (await get("scene?scene="+encodeURIComponent(key))).json();
    if(current!==seq)return;
    meta=data;
    $("name").textContent=meta.name;$("summary").textContent=meta.instruction;
    $("scrub").max=meta.frames-1;
    $("parts").textContent=meta.parts.toLocaleString();
    $("triangles").textContent=meta.triangles.toLocaleString();
    $("fps").textContent=meta.hz+" fps";
    for(const id of ["scrub","prev","next","play","loop","speed"]) $(id).disabled=meta.frames===1;
    document.querySelector("[data-type=clip]").disabled=meta.frames===1;
    timeline();reset();
  }catch(e){if(current===seq)$("loading").textContent=e.message;}
}
let start,base,tick;
function step(n) {
  if(!meta)return;
  state.frame=Math.max(0,Math.min(meta.frames-1,n));
  timeline();refresh();
}
function advance(t) {
  if(!playing)return;
  let n=base+Math.floor((t-start)*meta.hz*Number($("speed").value)/1000);
  if(n>=meta.frames&&!repeat){play(false);step(meta.frames-1);return;}
  n%=meta.frames;
  if(state.frame!==n)step(n);
  tick=requestAnimationFrame(advance);
}
function play(on){
  playing=!!(on&&meta&&meta.frames>1);cancelAnimationFrame(tick);
  $("play").innerHTML=icon(playing?"pause":"play");
  $("play").setAttribute("aria-label",playing?"Pause":"Play");
  if(playing){
    if(state.frame===meta.frames-1)step(0);
    start=performance.now();base=state.frame;tick=requestAnimationFrame(advance);
  }
}
$("speed").onchange=()=>play(playing);
$("play").onclick=()=>play(!playing);
$("loop").onclick=()=>$("loop").setAttribute("aria-pressed",String(repeat=!repeat));
$("prev").onclick=()=>{play(false);step(state.frame-1);};
$("next").onclick=()=>{play(false);step(state.frame+1);};
$("scrub").oninput=e=>{play(false);step(+e.target.value);};
$("search").oninput=list;
$("sensor").onchange=e=>{state.sensor=e.target.value;refresh();};
$("size").onchange=e=>{state.size=e.target.value;refresh();};
$("expand").onclick=()=>document.body.classList.toggle("focus");
$("help").onclick=()=>$("shortcuts").showModal();
$("close").onclick=()=>$("shortcuts").close();
$("reset").onclick=reset;
all("[data-channel]").forEach(el=>el.onclick=()=>{
  state.channel=el.dataset.channel;highlight("[data-channel]","channel",state.channel);refresh();
});
all("[data-view]").forEach(el=>el.onclick=()=>{
  if(!meta)return;
  const mode=el.dataset.view;
  Object.assign(state,{yaw:mode==="front"?-90-meta.azimuth:0,pitch:mode==="top"?85-meta.elevation:mode==="front"?-meta.elevation:0,zoom:1,fov:meta.fov});
  highlight("[data-view]","view",mode);controls();refresh();
});
all("[data-light]").forEach(el=>el.onclick=()=>{
  const mode=el.dataset.light;
  Object.assign(state,mode==="home"?{warm:0,power:3.2,angle:0,soft:1.4}:mode==="warm"?{warm:.85,power:4.3,angle:42,soft:2.5}:{warm:-.95,power:3.9,angle:-67,soft:.8});
  highlight("[data-light]","light",mode);controls();refresh();
});
const view=$("view");
let drag;
view.onpointerdown=e=>{
  if(e.button!==0)return;
  drag={x:e.clientX,y:e.clientY,yaw:state.yaw,pitch:state.pitch};
  view.setPointerCapture(e.pointerId);
};
view.onpointermove=e=>{
  if(!drag)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if(Math.hypot(dx,dy)<3&&!drag.moved)return;
  drag.moved=true;
  state.yaw=((drag.yaw-dx*.35)%360);
  state.pitch=Math.max(-85,Math.min(85,drag.pitch+dy*.3));
  highlight("[data-view]","view","");refresh();
};
view.onpointercancel=()=>drag=null;
view.onpointerup=async e=>{
  if(!drag)return;
  const clicked=!drag.moved;drag=null;
  if(!clicked||!meta)return;
  play(false);
  const query=params();
  if(rendering){
    await pendingPreview;
    if(query!==params()||query!==lastParams)return;
    try{await view.decode();}catch{return;}
  }
  if(query!==lastParams)return;
  const rect=view.getBoundingClientRect();
  const scale=Math.min(rect.width/view.naturalWidth,rect.height/view.naturalHeight);
  const x=Math.floor((e.clientX-rect.left-rect.width/2)/scale+view.naturalWidth/2);
  const y=Math.floor((e.clientY-rect.top-rect.height/2)/scale+view.naturalHeight/2);
  if(x<0||y<0||x>=view.naturalWidth||y>=view.naturalHeight)return;
  try{
    const v=await (await get("inspect?"+query+"&x="+x+"&y="+y)).json();
    if(query!==lastParams||query!==params())return;
    glassTarget(v.depth?v.instance:0);
    $("pixel").textContent=(v.name||("ID "+v.instance))+"   ·   "+(v.depth?v.depth.toFixed(4)+" m":"Background")+"   ·   RGB "+v.rgb.join(" ");
    $("pixel").hidden=false;
  }catch(e){note(e.message);}
};
$("stage").addEventListener("wheel",e=>{
  e.preventDefault();
  if(!meta)return;
  state.zoom=Math.min(4,Math.max(.3,state.zoom*Math.exp(e.deltaY*.001)));
  highlight("[data-view]","view","");controls();refresh();
},{passive:false});
$("export").onclick=()=>{play(false);$("downloads").hidden=!$("downloads").hidden;};
document.addEventListener("click",e=>{if(!e.target.closest("#export,#photoOptions label"))$("downloads").hidden=true;});
all("[data-type]").forEach(el=>el.onclick=async()=>{
  if(!meta)return;
  const type=el.dataset.type, scene=state.scene, channel=state.channel, frame=state.frame;
  $("downloads").hidden=true;
  $("export").disabled=true;note(type==="photo"?"Path tracing RGB…":type==="clip"?"Rendering animation…":"Preparing download…",0);
  try{
    const query=new URLSearchParams(state);
    if(type==="photo"){
      query.set("samples",$("samples").value);
      if($("glass").checked)query.set("glass",$("glass").value);
    }
    const data=await get(type+"?"+query);
    const link=document.createElement("a");
    link.href=URL.createObjectURL(await data.blob());
    link.download=scene+"-"+(type==="photo"?"photo":channel)+"-"+frame+"."+(type==="clip"?"mp4":type==="photo"?"png":type);
    link.click();setTimeout(()=>URL.revokeObjectURL(link.href),60000);
    note("Download ready",1800);
  }catch(e){note(e.message);}
  finally{$("export").disabled=false;}
});
window.addEventListener("keydown",e=>{
  if($("shortcuts").open||e.target.matches("input,select")||e.ctrlKey||e.altKey||e.metaKey)return;
  const id={ArrowLeft:"prev",ArrowRight:"next",Space:"play",KeyR:"reset",KeyF:"expand"}[e.code];
  if(id){e.preventDefault();$(id).click();}
  if(/^[1-4]$/.test(e.key))all("[data-channel]")[Number(e.key)-1].click();
  if(e.key==="Escape"){$("downloads").hidden=true;$("pixel").hidden=true;document.body.classList.remove("focus");}
});
(async()=>{
  try{
    const catalog=await (await get("catalog")).json();
    $("photoOptions").hidden=!catalog.photo;
    items=catalog.items;
    $("adapter").textContent=catalog.adapter.replace(" (Vulkan)","");
    list();await choose(state.scene);
  }catch(e){$("loading").textContent=e.message;}
})();