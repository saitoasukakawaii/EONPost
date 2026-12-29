"use strict";
(() => {
const $ = id => document.getElementById(id);
const D = JSON.parse($("records").textContent), S = D.summary, H = D.timeline, C = D.charts;
const T = H.map(r=>r.time_s), U = S.fluctuations, P = S.pod, B = S.spod, A = S.pod_holdout;
const tinyProjection=A?.test_relative_error!=null&&A.test_relative_error<1e-12;
// Keep one display scale for the entire time record, including CSV downloads.
const bounds = S.mesh.reference_bounds_m;
const smallDomain = Math.max(...bounds[1].map((x,i)=>x-bounds[0][i])) < 1;
const units = smallDomain
  ? {length:"mm",area:"mm²",volume:"mL",flux:"mL/s",energy:"mJ",power:"mW",lengthScale:1e3,areaScale:1e6,volumeScale:1e6,energyScale:1e3}
  : {length:"m",area:"m²",volume:"m³",flux:"m³/s",energy:"J",power:"W",lengthScale:1,areaScale:1,volumeScale:1,energyScale:1};
const indices = Object.keys(D.flow).map(Number).sort((a,b)=>a-b);
const number = (x,k=4) => {
  if(x==null || !Number.isFinite(x)) return "—";
  if(x===0) return "0";
  return Math.abs(x)<1e-3 || Math.abs(x)>=1e5 ? x.toExponential(Math.max(1,k-1)) : String(+x.toPrecision(k));
};
const pct = x => x==null?"—":number(100*x,5)+"%";
const stamp = t => number(t,6)+" s";
const fmt = x=>Number(x).toLocaleString("en-US");
const nearest = (a,x) => a.reduce((i,y,j)=>Math.abs(y-x)<Math.abs(a[i]-x)?j:i,0);
const dom = (tag,cls,text) => {
  const node = document.createElement(tag);
  if(cls) node.className=cls;
  if(text!=null) node.textContent=text;
  return node;
};
const setOptions=(select,options,value)=>{
  select.replaceChildren(...options.map(([key,name])=>new Option(name,key)));
  if(options.some(o=>o[0]===value)) select.value=value;
};
const download=(url,name)=>{
  const link = dom("a"); link.href=url;link.download=name;
  document.body.append(link);link.click();link.remove();
};
const fields = {
  pod_holdout_error_rms_m_s:["留出段投影误差 RMS","m/s"],
  pod_holdout_signal_rms_m_s:["留出段相对训练均值的速度 RMS","m/s"],
  speed_m_s:["速度模","m/s"],pressure:["压力","Pa"],Q_s2_inv:["Q 判据","s⁻²",1],
  lambda2_s2_inv:["λ₂ 判据","s⁻²",1],lambda_ci_s_inv:["旋转强度 λci","s⁻¹"],
  vorticity_magnitude_s_inv:["涡量模","s⁻¹"],helicity_m_s2:["螺旋度密度","m/s²",1],
  divergence_s_inv:["散度","s⁻¹",1],mean_speed_m_s:["平均速度的模","m/s"],
  total_k_m2_s2:["总波动能","m²/s²"],residual_k_m2_s2:["跨拍残差能","m²/s²"],
  coherent_k_m2_s2:["相干波动能","m²/s²"],
  mean_pressure_Pa:["平均压力","Pa"],
  total_pressure_rms_Pa:["压力波动 RMS","Pa"],
  coherent_pressure_rms_Pa:["相干压力 RMS","Pa"],
  residual_pressure_rms_Pa:["跨拍压力残差 RMS","Pa"],
  residual_intensity:["跨拍残差强度","比值",0,"residual_intensity_valid"],
  total_intensity:["总波动强度","比值",0,"total_intensity_valid"],
  reference_production_m2_s3:["参考域生产率","m²/s³",1],
  reference_dissipation_m2_s3:["参考域耗散率","m²/s³"],
  TAWSS_Pa:["时间平均壁面剪切应力","Pa"],OSI:["振荡剪切指数","无量纲",0,"OSI_defined"],
  RRT_Pa_inv:["相对停留时间","Pa⁻¹",0,"RRT_finite"]
};
const components={};
function component(source,i,size,name,unit,diverging=0,mask=null,multiplier=1){
  const k=source+"_"+i+"_"+unit;
  components[k]={source,i,size,multiplier};
  fields[k]=[name,unit,diverging,mask];
}
for(const [prefix,label] of [["residual_","跨拍残差"],["total_","总波动"]]){
  for(const [i,axis] of Array.from("XYZ").entries()){
    component(prefix+"rms_m_s",i,3,label+" · "+axis+" 分量 RMS","m/s");
  }
  for(const [i,axis] of [[1,"xy"],[2,"xz"],[5,"yz"]]){
    const key=prefix+"covariance_m2_s2";
    component(key,i,9,label+" · R"+axis,"m²/s²",1);
    if(S.options.density)component(key,i,9,label+" · −ρR"+axis,"Pa",1,null,-S.options.density);
  }
  for(let i=0;i<3;i++){
    component(prefix+"barycentric",i,3,label+" · "+(i+1)+" 分量权重","比值",0,prefix+"anisotropy_valid");
  }
}
const labels = {flow:"瞬时流场",stats:"波动与湍流",probes:"固定探针",pod:"POD",holdout:"POD 检验",spod:"SPOD",dmd:"DMD",wall:"壁面剪切",sections:"截面波形"};
let sensor=0;
const probeData=()=>C.probes[sensor];
const previewTab=()=>["flow","sections","probes"].includes(tab);
let tab="flow",kind="cut",field="speed_m_s",trace="",frame=D.peak,mode=0,band=0;
let dynamic=Math.max(0,C.dmd?.findIndex(r=>r.frequency_Hz>0)??0),sample=0;
const moving=()=>["pod","dmd"].includes(tab)&&field.startsWith("motion");
const sampleCount=()=>moving()?C.t.length:indices.length;
const cursor=()=>moving()?sample:indices.indexOf(frame);
const motionAxis=()=>"XYZ".indexOf(field.slice(-1));
let section=Object.keys(C.sections||{})[0],clock=null,chartData=null,lastPointer=null;
const axes = [[1,2,0],[0,2,1],[0,1,2]][D.normal], axis="XYZ"[D.normal];
const catalog = ["flow",...(D.stats?["stats"]:[]),...(C.probes?.length?["probes"]:[]),...(P?.retained_modes?["pod"]:[]),...(A?["holdout"]:[]),
  ...(B?.retained_modes?["spod"]:[]),...(C.dmd?.length?["dmd"]:[]),...(D.wall?["wall"]:[]),...(C.sections?["sections"]:[])];
$("title").textContent=S.name;
document.title=S.name+" · EON Post";
const meta=[S.mesh.ale?"ALE 动网格":"固定网格",fmt(S.mesh.active_nodes)+" 个流体节点",fmt(S.mesh.cells)+" 个体单元",fmt(S.frames)+" 帧",stamp(S.first_s)+" – "+stamp(S.last_s)];
if(S.sampling?.cycles) meta.push(S.sampling.cycles+" 拍 × "+S.sampling.phases+" 个相位");
meta.forEach((v,i)=>{if(i) $("meta").append(dom("i")); $("meta").append(dom(i?"span":"strong","",v));});
$("version").textContent="EON Post "+S.software.eonpost+"  ·  VTK "+S.software.vtk+"  /  PyVista "+S.software.pyvista;
for(const key of catalog){
  const b=dom("button","",labels[key]); b.dataset.tab=key;b.onclick=()=>activate(key);$("tabs").append(b);
}
const keyForMode=i=>"pod_"+String(i+1).padStart(3,"0");
const keyForFreq=i=>"spod_"+String(i+1).padStart(3,"0")+"_amplitude";
const keyForDMD=i=>"dmd_"+String(i+1).padStart(3,"0");
const scalarKey=()=>tab==="dmd"?keyForDMD(dynamic)+"_amplitude":tab==="pod"?keyForMode(mode)+(field==="amp"?"_rms_m_s":""):tab==="spod"?keyForFreq(band):components[field]?.source||field;
const description=()=>moving()?["单模态速度 · "+(motionAxis()<0?"模":field.slice(-1)),"m/s",motionAxis()>=0]:
  tab==="dmd"?["复模态幅值","m⁻³ᐟ²"]:tab==="pod"?[field==="amp"?"模态 RMS 幅值":"模态 "+field+" 分量",field==="amp"?"m/s":"m⁻³ᐟ²",field!=="amp"]:
  tab==="spod"?["复模态幅值","m⁻³ᐟ²"]:fields[field];
const sequential=["#303d89","#276bbd","#069cbd","#0ec5a7","#a3df69","#f9df50","#fa963a","#ec5837"];
const diverging=["#2857a5","#3a9bd1","#a6d7ea","#f1f4ed","#f3cca0","#e98a56","#bb374f"];
const rgb = hex=>[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)/255);
const palette=()=>description()[2]?diverging:sequential;
const decoded=[new Map(),new Map()];
function array(raw,integer=false){
  const cache=decoded[integer?1:0];
  if(cache.has(raw)) return cache.get(raw);
  const binary=atob(raw), bytes=new Uint8Array(binary.length);
  for(let i=0;i<binary.length;i++) bytes[i]=binary.charCodeAt(i);
  const a=integer?new Uint32Array(bytes.buffer):new Float32Array(bytes.buffer);
  cache.set(raw,a);return a;
}
const pair=()=>tab==="wall"?{shell:D.wall}:["pod","spod","dmd","stats","holdout"].includes(tab)?D.stats:D.flow[frame];
function currentMesh(){
  if(kind==="paths") return D.paths;
  return pair()[kind]||pair().shell;
}
function getValues(mesh){
  if(moving()){
    const pod=tab==="pod",base=pod?keyForMode(mode):keyForDMD(dynamic);
    const real=array(mesh.p[base+(pod?"":"_real")]),imag=pod?null:array(mesh.p[base+"_imag"]);
    const u=pod?C.coefficients[mode][sample]:C.dmdReal[dynamic][sample],v=pod?0:C.dmdImag[dynamic][sample];
    const component=k=>u*real[k]-(imag?v*imag[k]:0);
    const c=motionAxis();
    const a=Float32Array.from({length:real.length/3},(_,i)=>c>=0?component(3*i+c):
      Math.hypot(component(3*i),component(3*i+1),component(3*i+2)));
    return {cell:false,a,mask:null};
  }
  const key=scalarKey(),cell=key in mesh.c;
  const tag=description()[3],data=array((cell?mesh.c:mesh.p)[key]);
  const mask=tag?array((cell?mesh.c:mesh.p)[tag]):null;
  const info=components[field],stride=info?.size||3;
  const c=tab==="pod"?"XYZ".indexOf(field):(info?.i??-1);
  const a=c<0?data:Float32Array.from({length:data.length/stride},(_,i)=>data[stride*i+c]*(info?.multiplier??1));
  return {cell,a,mask};
}
const limits=new Map();
function range(mesh){
  const lock=$("lock").checked && previewTab() && kind!=="paths";
  const key=[tab,scalarKey(),field,kind,lock?"*":frame].join("/");
  if(limits.has(key)) return limits.get(key);
  if(moving()){
    // Shared envelope over time. A conjugate DMD pair is displayed one
    // member at a time, using Re(a phi), never double-counting its partner.
    const pod=tab==="pod",base=pod?keyForMode(mode):keyForDMD(dynamic);
    const real=array(mesh.p[base+(pod?"":"_real")]),imag=pod?null:array(mesh.p[base+"_imag"]);
    const co=pod?C.coefficients[mode]:C.dmdReal[dynamic],ci=pod?null:C.dmdImag[dynamic];
    const c=motionAxis(),amp=co.reduce((m,v,i)=>Math.max(m,Math.hypot(v,ci?ci[i]:0)),0);
    const length=k=>Math.hypot(real[k],imag?imag[k]:0);
    let max=0;
    for(let i=0;i<real.length;i+=3)
      max=Math.max(max,c>=0?length(i+c):Math.hypot(length(i),length(i+1),length(i+2)));
    const result=[c>=0?-max*amp:0,max*amp];limits.set(key,result);return result;
  }
  let lo=Infinity,hi=-Infinity;
  for(const m of (lock?indices.map(i=>D.flow[i][kind]||D.flow[i].shell):[mesh])){
    const {a,mask}=getValues(m);
    for(let i=0;i<a.length;i++) if(!mask||mask[i]>=.99999){lo=Math.min(lo,a[i]);hi=Math.max(hi,a[i]);}
  }
  if(!Number.isFinite(lo)) lo=hi=0;
  if(description()[2]) {hi=Math.max(-lo,hi);lo=-hi;}
  if(field==="OSI") {lo=0;hi=.5;}
  if(scalarKey().endsWith("_barycentric")){lo=0;hi=1;}
  const result=[lo,hi];limits.set(key,result);return result;
}
function color(v,lo,hi,ramp){
  if(v===null) return [.39,.46,.53];
  const f=Math.min(1,Math.max(0,hi===lo?.5:(v-lo)/(hi-lo)))*(ramp.length-1);
  const i=Math.min(ramp.length-2,Math.floor(f)),d=f-i;
  return ramp[i].map((x,j)=>x+(ramp[i+1][j]-x)*d);
}

// VTK supplies the triangles and line segments. The preview uses orthographic
// projection and GPU depth testing. A 2D path supports browsers without WebGL.
const canvas=$("scene");
const gl=canvas.getContext("webgl",{antialias:true,alpha:true,preserveDrawingBuffer:true});
let gpu=null,ctx=null;
if(gl){
  const program=gl.createProgram();
  for(const [type,src] of [[gl.VERTEX_SHADER,"attribute vec3 p;attribute vec3 c;varying vec3 v;void main(){gl_Position=vec4(p,1.);v=c;}"],
       [gl.FRAGMENT_SHADER,"precision mediump float;varying vec3 v;void main(){gl_FragColor=vec4(v,1.);}"]]){
    const shader=gl.createShader(type);gl.shaderSource(shader,src);gl.compileShader(shader);
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program,shader);
  }
  gl.linkProgram(program);gl.useProgram(program);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);
  const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
  for(const [name,offset] of [["p",0],["c",12]]){
    const k=gl.getAttribLocation(program,name);gl.vertexAttribPointer(k,3,gl.FLOAT,false,24,offset);gl.enableVertexAttribArray(k);
  }
  gpu=(vertices,lines)=>{
    gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.DYNAMIC_DRAW);
    gl.drawArrays(lines?gl.LINES:gl.TRIANGLES,0,vertices.length/6);
  };
}else ctx=canvas.getContext("2d");
let yaw=0,pitch=0,zoom=1,panX=0,panY=0,projected=null;
function reset(){
  yaw=kind==="shell"||kind==="paths"?-.34:0;pitch=yaw?.13:0;zoom=1;panX=panY=0;
}
function draw(){
  const mesh=currentMesh(),w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio||1,2.5);
  if(!mesh||!w||!h)return;
  const x=array(mesh.x),tri=array(mesh.tri,true),lines=!!mesh.lines;
  const {cell,a,mask}=getValues(mesh),[lo,hi]=range(mesh),ramp=palette().map(rgb);
  const [label,unit]=description();
  $("scale").style.background="linear-gradient(90deg,"+palette().join(",")+")";
  $("min").textContent=number(lo);$("max").textContent=number(hi);$("unit").textContent=unit;
  const info=$("viewInfo");info.replaceChildren(dom("strong","",label));
  const timeLabel=tab==="wall"?stamp(S.wall.start_s)+" – "+stamp(S.wall.end_s):tab==="pod"?"POD  "+(mode+1):tab==="dmd"?"DMD  "+(dynamic+1)+"  ·  "+number(C.dmd[dynamic].frequency_Hz)+" Hz":tab==="spod"?number(B.selected_frequency_Hz)+" Hz  ·  第 "+(band+1)+" 阶":tab==="stats"?"参考构形":tab==="holdout"?stamp(A.test_s[0])+" – "+stamp(A.test_s[1])+"  ·  "+A.retained_modes+" 阶":stamp(T[frame]);
  info.append(dom("span","",timeLabel+(moving()?"  ·  "+stamp(C.t[sample]):"")));
  const step=lines?2:3;
  $("orientation").textContent=kind==="cut"?axis+" = "+number(D.center[D.normal]*units.lengthScale)+" "+units.length:lines?"瞬时流线":"外表面";
  $("stamp").textContent=fmt(tri.length/step)+(lines?" 条线段":" 个三角面")+" · 拖动旋转，滚轮缩放";
  const [l,r]=S.mesh.reference_bounds_m;
  const scaleX=r[axes[0]]-l[axes[0]],scaleY=r[axes[1]]-l[axes[1]];
  const ratio=Math.min((w-62)/scaleX,(h-110)/scaleY)*zoom;
  const depth=1.7*Math.hypot(...r.map((v,j)=>v-l[j]));
  const ca=Math.cos(yaw),sa=Math.sin(yaw),cb=Math.cos(pitch),sb=Math.sin(pitch);
  const pos=new Float32Array(x.length);
  for(let i=0;i<x.length;i+=3){
    const u=x[i+axes[0]]-D.center[axes[0]],v=x[i+axes[1]]-D.center[axes[1]],z=x[i+axes[2]]-D.center[axes[2]];
    const q=sa*u+ca*z;
    pos[i]=w/2+panX+ratio*(ca*u-sa*z);
    pos[i+1]=h/2+panY-ratio*(cb*v-sb*q);
    pos[i+2]=(sb*v+cb*q)/depth;
  }
  const pin=$("fixedPoint");
  pin.hidden=tab!=="probes";
  if(!pin.hidden){
    const reading=probeData().history[frame],xyz=[reading.x_m,reading.y_m,reading.z_m];
    const [u,v,z]=axes.map(k=>xyz[k]-D.center[k]);
    pin.style.left=(w/2+panX+ratio*(ca*u-sa*z))+"px";
    pin.style.top=(h/2+panY-ratio*(cb*v-sb*(sa*u+ca*z)))+"px";
    pin.classList.toggle("missing",!reading.valid);
    pin.dataset.id="P"+(sensor+1);
  }
  projected={pos,tri,step,cell,a,mask,unit};
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
  const wire=$("wire").checked&&!lines;
  const vertices=new Float32Array(tri.length*6),edges=wire?new Float32Array(tri.length*12):null;
  const faces=ctx?[]:null;
  let ix=0,e=0;
  for(let j=0;j<tri.length;j+=step){
    let shade=1;
    if(kind==="shell"){
      const ia=tri[j]*3,ib=tri[j+1]*3,ic=tri[j+2]*3;
      const dx=pos[ib]-pos[ia],dy=pos[ib+1]-pos[ia+1],dz=(pos[ib+2]-pos[ia+2])*depth*ratio;
      const bx=pos[ic]-pos[ia],by=pos[ic+1]-pos[ia+1],bz=(pos[ic+2]-pos[ia+2])*depth*ratio;
      const nx=dy*bz-dz*by,ny=dz*bx-dx*bz,nz=dx*by-dy*bx;
      shade=.64+.36*Math.abs((nz-.25*nx-.4*ny)/(1.11*Math.hypot(nx,ny,nz)||1));
    }
    let mean=[0,0,0],z=0;
    for(let k=0;k<step;k++){
      const p=tri[j+k]*3,q=cell?j/step:tri[j+k];
      const c=color(mask&&mask[q]<.99999?null:a[q],lo,hi,ramp);
      vertices[ix++]=2*pos[p]/w-1;vertices[ix++]=1-2*pos[p+1]/h;vertices[ix++]=pos[p+2];
      for(let t=0;t<3;t++){vertices[ix++]=c[t]*shade;mean[t]+=c[t]*shade/step;}
      if(wire){
        for(const o of [p,tri[j+(k+1)%step]*3]){
          edges[e++]=2*pos[o]/w-1;edges[e++]=1-2*pos[o+1]/h;edges[e++]=pos[o+2]-.00002;
          edges[e++]=.085;edges[e++]=.155;edges[e++]=.23;
        }
      }
      z+=pos[p+2];
    }
    if(ctx)faces.push([z,j,mean]);
  }
  if(gl){
    gl.viewport(0,0,canvas.width,canvas.height);
    gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gpu(vertices,lines);if(edges)gpu(edges,true);
  }else{
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
    for(const [,j,c] of faces.sort((a,b)=>b[0]-a[0])){
      ctx.beginPath();for(let k=0;k<step;k++){const p=tri[j+k]*3;ctx.lineTo(pos[p],pos[p+1]);}
      const col="rgb("+c.map(x=>Math.round(x*255)).join(",")+")";
      if(!lines){ctx.closePath();ctx.fillStyle=col;ctx.fill();}
      ctx.strokeStyle=wire?"#163651":col;ctx.lineWidth=lines?1.45:.65;ctx.stroke();
    }
  }
}

function absorb(e){
  const {left,top}=canvas.getBoundingClientRect();
  return [e.clientX-left,e.clientY-top];
}
function probe(e){
  if(!projected)return;
  const {pos,tri,step,cell,a,mask,unit}=projected,[x,y]=absorb(e);
  let best=Infinity,value=null;
  for(let j=0;j<tri.length;j+=step){
    const i=tri[j]*3,b=tri[j+1]*3,c=step===3?tri[j+2]*3:b;
    const u=pos[b]-pos[i],v=pos[b+1]-pos[i+1],m=pos[c]-pos[i],n=pos[c+1]-pos[i+1];
    const p=x-pos[i],q=y-pos[i+1],det=u*n-m*v;
    let s,t;
    if(step===2){
      s=(p*u+q*v)/(u*u+v*v||1);t=0;
      if(Math.hypot(p-s*u,q-s*v)>3)continue;
    }else{
      if(Math.abs(det)<1e-7)continue;
      s=(p*n-q*m)/det;t=(q*u-p*v)/det;
    }
    if(s<0||t<0||s+t>1)continue;
    const mix=(arr,mult=1,off=0)=>(1-s-t)*arr[i/3*mult+off]+s*arr[b/3*mult+off]+t*arr[c/3*mult+off];
    const z=mix(pos,3,2);
    if(z<best){
      best=z;
      const lookup=arr=>cell?arr[j/step]:mix(arr);
      value=mask&&lookup(mask)<.99999?"未定义":number(lookup(a),6)+" "+unit;
    }
  }
  $("readout").hidden=value==null;
  if(value!=null){
    $("readout").textContent=value;
    $("readout").style.left=Math.max(4,Math.min(x+14,canvas.clientWidth-172))+"px";
    $("readout").style.top=Math.max(2,y-35)+"px";
  }
}
canvas.onpointerdown=e=>{lastPointer=absorb(e);canvas.setPointerCapture(e.pointerId);$("readout").hidden=true;};
canvas.onpointerup=canvas.onpointercancel=()=>lastPointer=null;
canvas.onpointerleave=()=>$("readout").hidden=true;
canvas.onpointermove=e=>{
  if(!lastPointer){probe(e);return;}
  const [u,v]=absorb(e),dx=u-lastPointer[0],dy=v-lastPointer[1];
  if(e.shiftKey){panX+=dx;panY+=dy;}else{yaw+=dx*.009;pitch+=dy*.009;}
  lastPointer=[u,v];draw();
};
canvas.addEventListener("wheel",e=>{
  e.preventDefault();zoom=Math.min(9,Math.max(.25,zoom*Math.exp(-.0015*e.deltaY)));draw();
},{passive:false});
canvas.ondblclick=$("reset").onclick=()=>{reset();draw();};
$("wire").onchange=$("lock").onchange=draw;
$("field").onchange=()=>{pause();field=$("field").value;$("readout").hidden=true;plot();draw();};
$("export").onclick=()=>{
  const out=dom("canvas"),w=out.width=canvas.width,h=out.height=canvas.height;
  const g=out.getContext("2d");g.fillStyle="#102638";g.fillRect(0,0,w,h);g.drawImage(canvas,0,0);
  if(tab==="probes"){
    const pin=$("fixedPoint"),s=w/canvas.clientWidth;
    const x=parseFloat(pin.style.left)*s,y=parseFloat(pin.style.top)*s;
    g.beginPath();g.arc(x,y,6*s,0,2*Math.PI);
    g.fillStyle=pin.classList.contains("missing")?"#52697c":"#ffb947";g.fill();
    g.strokeStyle="#fff";g.lineWidth=2*s;g.stroke();
    g.font="600 "+(12*s)+"px sans-serif";g.fillStyle="white";g.fillText(pin.dataset.id,x+11*s,y+4*s);
  }
  const size=Math.max(14,Math.round(h*.03));
  g.fillStyle="#ebf7ff";g.font="600 "+size+"px sans-serif";
  g.fillText("EON Post    "+S.name+"   ·   "+description()[0]+"    "+$("viewInfo").lastChild.textContent,size,1.8*size,w-2*size);
  const grad=g.createLinearGradient(.28*w,0,.72*w,0);
  palette().forEach((s,j)=>grad.addColorStop(j/(palette().length-1),s));
  g.fillStyle=grad;g.fillRect(.28*w,h-1.4*size,w*.44,.45*size);
  g.fillStyle="white";g.font=".9em sans-serif";g.font=Math.round(size*.9)+"px sans-serif";
  const [lo,hi]=range(currentMesh());
  g.fillText(number(lo),.28*w,h-1.8*size);g.textAlign="right";g.fillText(number(hi),.72*w,h-1.8*size);
  g.textAlign="center";g.fillText(description()[1],w/2,h-1.8*size);
  const filename="eonpost-"+tab+".png";
  out.toBlob(blob=>{
    if(!blob)return;
    const url=URL.createObjectURL(blob);
    download(url,filename);
    setTimeout(()=>URL.revokeObjectURL(url),60000);
  },"image/png");
};

function card(title,badge){
  const p=dom("section","panel"),row=dom("div","row");row.append(dom("h2","",title));
  if(badge) row.append(dom("div","tag",badge));
  p.append(row);$("side").append(p);return p;
}
function metric(p,name,value,unit=""){
  const row=dom("div","metric"),v=dom("b","",value);
  if(unit&&value!=="—")v.append(dom("small","",unit));
  row.append(dom("span","",name),v);p.append(row);
}
function big(p,num,unit,hint){
  const row=dom("div","big",num);row.append(dom("small","",unit));p.append(row);
  if(hint)p.append(dom("div","hint",hint));
}
function sidebar(){
  $("side").replaceChildren();
  const r=H[frame];
  if(tab==="flow"){
    const a=card("当前流场",frame===D.peak?"动能峰值帧":"第 "+(frame+1)+" 帧");
    if(r.kinetic_J!=null)big(a,number(r.kinetic_J*units.energyScale,5),units.energy,"全域动能");
    else big(a,number(r.kinetic_integral_m5_s2/r.volume_m3,5),"m²/s²","单位质量动能的体积平均");
    metric(a,"流体体积",number(r.volume_m3*units.volumeScale,6),units.volume);
    if(r.mean_pressure_Pa!=null)metric(a,"平均压力",number(r.mean_pressure_Pa,6),"Pa");
    if(r.viscous_loss_W!=null)metric(a,"黏性耗散功率",number(r.viscous_loss_W*units.energyScale),units.power);
    metric(a,"散度 RMS",number(r.rms_divergence_s_inv),"s⁻¹");
    const b=card("旋转与螺旋运动");
    metric(b,"平均涡量平方的一半",number(r.mean_enstrophy_s2_inv),"s⁻²");
    metric(b,"绝对螺旋度积分",number(r.H_absolute_m4_s2),"m⁴/s²");
    metric(b,"归一化螺旋度",number(r.mean_LNH));
    metric(b,"有效体积占比",pct(r.LNH_valid_volume_fraction));
    b.append(dom("p","",kind==="paths"?"流线来自全域动能最高时刻的速度场，沿流线的颜色表示速度模。":"Q > 0 和 λ₂ < 0 可用于观察涡结构。二者不能单独证明流动已转捩。"));
  }else if(tab==="stats"){
    const phase=S.sampling.phases>0;
    const a=card("波动能量",phase?S.sampling.cycles+" 拍":"时间平均");
    if(phase)big(a,pct(U.residual_fraction),"","跨拍残差占总波动能的比例");
    metric(a,"总波动能",number(U.total_k_m2_s2,5),"m²/s²");
    if(phase){
      metric(a,"相干波动能",number(U.coherent_k_m2_s2,5),"m²/s²");
      metric(a,"跨拍残差能",number(U.residual_k_m2_s2,5),"m²/s²");
      const w=U.equal_windows;
      if(w){
        metric(a,"前 "+w.cycles_each+" 拍残差能",number(w.early_residual_k_m2_s2,5),"m²/s²");
        metric(a,"后 "+w.cycles_each+" 拍残差能",number(w.late_residual_k_m2_s2,5),"m²/s²");
      }
    }
    const source=components[field]?.source||"";
    a.append(dom("p","",source.endsWith("_barycentric")?"显示各向异性的分量权重。三个权重之和为 1，零波动点无定义。":
      source.endsWith("_covariance_m2_s2")?"R 表示速度协方差。−ρR 使用平均动量方程应力侧的符号。":
      U.equal_windows?"前后等长时窗分别计算相位均值。若两段残差能相差很大，请检查启动过程和统计收敛。":
      "波动能按参考体积积分。图中节点场用于定位局部变化。"));
    const b=card(phase?"相邻心拍对照":"统计口径");
    if(phase){
      const list=U.successive_cycle_rms_m_s;
      list.slice(-4).forEach((v,i)=>{const j=i+1+Math.max(0,list.length-4);metric(b,"第 "+j+" → "+(j+1)+" 拍",number(1e3*v),"mm/s");});
      metric(b,"加入末拍后均值变化",number(1e3*U.last_phase_mean_change_rms_m_s),"mm/s");
      b.append(dom("p","","同相位速度之差的均方根。若仍有明显漂移，应先排查启动过程与周期收敛。"));
    }else b.append(dom("p","",S.notes.find(n=>n.includes("整段波动"))));
    if(S.reference_budget){
      metric(b,"参考域生产率",number(S.reference_budget.reference_production_m2_s3),"m²/s³");
      if(S.reference_budget.reference_dissipation_m2_s3!=null)
        metric(b,"参考域耗散率",number(S.reference_budget.reference_dissipation_m2_s3),"m²/s³");
    }
  }else if(tab==="pod"){
    const a=card("模态能量",P.center==="phase"?"同相位残差":"去时间均值");
    big(a,pct(C.fractions[mode]),"","第 "+(mode+1)+" 阶占"+(P.center==="phase"?"跨拍残差能":"总波动能")+"的比例");
    metric(a,"累计至本阶",pct(Math.min(1,C.fractions.slice(0,mode+1).reduce((x,y)=>x+y,0))));
    metric(a,"达到 99% 所需阶数",P.modes_for_99pct??"—");
    metric(a,"保留 "+P.retained_modes+" 阶的相对误差",pct(P.relative_reconstruction_error));
    const b=card("空间模态","选阶查看");
    const list=dom("div","modeList");b.append(list);
    C.fractions.slice(0,Math.min(24,P.retained_modes)).forEach((v,i)=>{
      const btn=dom("button","mode"+(mode===i?" active":""));
      const bar=dom("i"),fill=dom("em");fill.style.width=v*100+"%";bar.append(fill);
      btn.append(dom("b","","POD "+(i+1)),bar,dom("span","",pct(v)));
      btn.onclick=()=>{mode=i;sidebar();plot();draw();};list.append(btn);
    });
    b.append(dom("div","hint","线性占比 · 数值秩 "+P.rank+" · 正交误差 "+number(P.gram_max_error,3)));
  }else if(tab==="holdout"){
    const a=card("后段投影误差",A.retained_modes+" 阶");
    big(a,number(A.test_rms_m_s,5),"m/s","留出段速度误差 RMS");
    metric(a,"训练段误差 RMS",number(A.train_rms_m_s,5),"m/s");
    metric(a,"训练段相对误差",pct(A.train_relative_error));
    metric(a,"留出段相对误差",pct(A.test_relative_error));
    metric(a,"留出段信号 RMS",number(A.test_signal_rms_m_s,5),"m/s");
    if(tinyProjection)a.append(dom("p","","相对误差小于 10⁻¹²，默认显示信号。误差图单独缩放，可能放大数值舍入。"));
    const b=card("时窗划分",A.center==="phase"?"训练段相位均值":"训练段时间均值");
    const windowText=times=>times.map(t=>number(t,5)).join(" – ");
    metric(b,"训练 · "+A.training_samples+" 帧",windowText(A.training_s),"s");
    metric(b,"留出 · "+A.test_samples+" 帧",windowText(A.test_s),"s");
    if(A.test_cycles)metric(b,"周期数 · 训练 / 留出",A.training_cycles+" / "+A.test_cycles);
    metric(b,"训练数值秩",A.training_rank);
    b.append(dom("p","","参考构形上的节点图显示留出段时间 RMS。全域数值按质量矩阵积分。信号为零时不计算相对误差。"));
  }else if(tab==="spod"){
    const a=card("频域模态","SPOD");
    big(a,number(B.selected_frequency_Hz),"Hz","空间模态导出频点");
    const pick=dom("select");pick.setAttribute("aria-label","频域模态阶数");
    setOptions(pick,Array.from({length:B.retained_modes},(_,i)=>[String(i),"第 "+(i+1)+" 阶"]),String(band));
    pick.onchange=()=>{band=Number(pick.value);draw();sidebar();};a.append(pick);
    metric(a,"本频点第一阶占比",pct(C.trace[C.selected]?C.spectral[C.selected]/C.trace[C.selected]:null));
    metric(a,"频率分辨率",number(B.frequency_resolution_Hz),"Hz");
    const b=card("频谱估计");
    metric(b,"每段样本",B.segment_length);metric(b,"重叠样本",B.overlap_samples);
    metric(b,"样本段数",B.blocks);
    metric(b,"能量积分相对差",number(B.parseval_relative_error));
    b.append(dom("p","","使用周期 Hann 窗估计单边谱。样本段重叠，相邻段不能当作相互独立的重复实验。"));
  }else if(tab==="dmd"){
    const data=S.dmd,d=C.dmd[dynamic];
    const a=card("动态模态",({raw:"原始速度",time:"去时间均值",phase:"同相位残差"})[data.center]);
    big(a,number(d.frequency_Hz,6),"Hz","有符号振荡频率");
    const pick=dom("select");pick.setAttribute("aria-label","动态模态阶数");
    setOptions(pick,C.dmd.map((v,i)=>[String(i),"DMD "+(i+1)+"  ·  "+number(v.frequency_Hz)+" Hz"]),String(dynamic));
    pick.onchange=()=>{dynamic=Number(pick.value);draw();sidebar();plot();};a.append(pick);
    metric(a,"增长率",number(d.growth_s_inv,5),"s⁻¹");
    metric(a,"特征值的模",number(d.modulus,6));
    metric(a,"系数 RMS",number(d.coefficient_rms_m5_2_s),"m⁵ᐟ²/s");
    const b=card("拟合核对","输入秩 "+data.source_rank);
    metric(b,"每个状态的连续帧数",data.delays);
    metric(b,"单步相对误差",pct(data.one_step_relative_error));
    metric(b,"全时窗相对误差",pct(data.fit_relative_error));
    metric(b,"特征方程残差",number(d.eigen_residual));
    b.append(dom("p","","按系数 RMS 排列，显示前 "+C.dmd.length+" 个模态。非正交模态的幅值不能直接当作能量贡献。请对比不同阶数和时窗。"));
  }else if(tab==="probes"){
    const data=probeData(),r=data.history[frame],m=data.stats;
    const a=card("固定空间探针",r.valid?"域内":"域外");
    const pick=dom("select");pick.setAttribute("aria-label","选择固定探针");
    setOptions(pick,C.probes.map(({history:[p]},i)=>[String(i),"P"+(i+1)+"　"+[p.x_m,p.y_m,p.z_m].map(v=>number(v*units.lengthScale)).join(", ")+" "+units.length]),String(sensor));
    pick.onchange=()=>{sensor=Number(pick.value);trace="";$("readout").hidden=true;sidebar();draw();plot();};a.append(pick);
    big(a,number(r.speed_m_s,5),r.valid?"m/s":"",r.valid?"当前速度模":"此帧无有效观测");
    if(S.mesh.pressure)metric(a,"当前压力",number(r.pressure_Pa,6),"Pa");
    for(const k of "xyz")metric(a,k.toUpperCase()+" 向速度",number(r["velocity_"+k+"_m_s"]),"m/s");
    if(C.probes.length<S.options.probes.length)a.append(dom("p","","仅预览前 64 个探针，完整记录见 probes.csv。"));
    if(m){
      const b=card("统计窗",m.valid_samples+" / "+m.samples+" 帧");
      metric(b,"加权覆盖率",pct(m.coverage));
      if(m.status==="complete"){
        metric(b,"总波动能",number(m.total_k_m2_s2),"m²/s²");
        if(m.residual_k_m2_s2!=null)metric(b,"跨拍残差能",number(m.residual_k_m2_s2),"m²/s²");
        if(m.total_pressure_rms_Pa!=null)metric(b,"压力 RMS",number(m.total_pressure_rms_Pa),"Pa");
        if(S.probes.segment_length)metric(b,"Welch · "+S.probes.blocks+" 段",number(S.probes.frequency_resolution_Hz),"Hz / 格");
      }else b.append(dom("p","","存在缺测。曲线保留空缺，仅显示覆盖率与原始读数。"));
    }
  }else if(tab==="wall"){
    const a=card("壁面剪切",fmt(S.wall.faces)+" 面");
    big(a,number(S.wall.TAWSS_Pa,5),"Pa","按参考面积加权的 TAWSS");
    metric(a,"平均 OSI",number(S.wall.OSI,5));
    metric(a,"OSI 有效面积",pct(S.wall.OSI_valid_area_fraction));
    metric(a,"有限 RRT 平均值",number(S.wall.RRT_Pa_inv),"Pa⁻¹");
    metric(a,"RRT 有限面积",pct(S.wall.RRT_finite_area_fraction));
    const b=card("移动壁面");
    metric(b,"开始",stamp(S.wall.start_s));metric(b,"结束",stamp(S.wall.end_s));
    metric(b,"参考面积",number(S.wall.area0_m2*1e4),"cm²");
    b.append(dom("p","","剪切方向随材料边移动。净剪切接近零时，RRT 对微小误差很敏感。灰色表示该指标无定义或发散。"));
  }else{
    const a=card("定向截面","编号 "+section);
    const pick=dom("select");pick.setAttribute("aria-label","截面编号");
    setOptions(pick,Object.keys(C.sections).map(k=>[k,"截面 "+k]),section);
    pick.onchange=()=>{section=pick.value;sidebar();plot();};a.append(pick);
    const [t,q,qr,p,area]=C.sections[section][frame];
    big(a,number(q*units.volumeScale,5),units.flux,"空间流量 · "+stamp(t));
    metric(a,"相对流量",qr==null?"—":number(qr*units.volumeScale,5),units.flux);
    metric(a,"面积",number(area*units.areaScale,6),units.area);
    metric(a,"平均压力",number(p,6),"Pa");
    const b=card("方向与参考系");
    b.append(dom("p","","正向由映射文件中的所属四面体指向面外。相对流量扣除网格在快照间隔内的后向差分速度。第一帧没有前一时刻，保留为空。"));
    b.append(dom("p","","左侧显示当前三维流场。下方曲线对应所选截面。"));
  }
}
function traces(){
  const all=[];
  const add=(key,name,unit,values,x=T,at=frame)=>{
    if(values?.some(v=>v!=null)) all.push({key,name,unit,x,y:values,at});
  };
  if(tab==="holdout"){
    const ranks=C.pod_holdout_ranks,frames=C.pod_holdout;
    const addRanks=(key,label,unit,column,scale)=>{
      const series=k=>ranks.map(r=>r[k+"_"+column]==null?null:r[k+"_"+column]*scale);
      const y=series("test"),train=series("train");
      if(y.some(v=>v!=null))all.push({key,name:label,unit,x:ranks.map(r=>r.rank),y,at:ranks.length-1,train});
    };
    addRanks("rank_rms","各阶投影误差 RMS","m/s","rms_m_s",1);
    addRanks("rank_relative","各阶相对误差","%","relative_error",100);
    add("test_error","留出段逐帧误差 RMS","m/s",frames.map(r=>r.error_rms_m_s),frames.map(r=>r.time_s),frames.length-1);
    add("test_signal","留出段逐帧信号 RMS","m/s",frames.map(r=>r.signal_rms_m_s),frames.map(r=>r.time_s),frames.length-1);
    return all;
  }
  if(tab==="pod"){
    add("coefficient","第 "+(mode+1)+" 阶时间系数","m⁵ᐟ²/s",C.coefficients[mode],C.t,sample);
    return all;
  }
  if(tab==="dmd"){
    const a=C.dmdReal[dynamic],b=C.dmdImag[dynamic];
    add("real","系数实部","m⁵ᐟ²/s",a,C.t,sample);
    add("imag","系数虚部","m⁵ᐟ²/s",b,C.t,sample);
    add("envelope","系数包络","m⁵ᐟ²/s",a.map((v,i)=>Math.hypot(v,b[i])),C.t,sample);
    return all;
  }
  if(tab==="spod"){
    add("spectral","第一阶 SPOD 能谱","m⁵/(s²·Hz)",C.spectral,C.frequency,C.selected);
    add("trace","全部模态能谱","m⁵/(s²·Hz)",C.trace,C.frequency,C.selected);
    return all;
  }
  if(tab==="probes"){
    const {history,spectrum}=probeData();
    const prefix="P"+(sensor+1)+" · ";
    const label=k=>k.toUpperCase()+" 向速度";
    add("speed",prefix+"速度模","m/s",history.map(r=>r.speed_m_s));
    for(const k of "xyz")add("velocity_"+k,prefix+label(k),"m/s",history.map(r=>r["velocity_"+k+"_m_s"]));
    add("pressure",prefix+"压力","Pa",history.map(r=>r.pressure_Pa));
    add("valid",prefix+"域内有效性","0 / 1",history.map(r=>r.valid));
    for(const [part,rows] of Object.entries(spectrum)){
      const title=prefix+(part==="total"?"总波动":"跨拍残差");
      const power=(key,name,unit="m²/(s²·Hz)")=>{
        const values=rows.map(r=>r[key]);
        if(values.every(v=>v!=null)){
          const at=values.reduce((j,v,i)=>i>0&&v>values[j]?i:j,1);
          add("psd_"+part+"_"+key,title+" · "+name,unit,values,rows.map(r=>r.frequency_Hz),at);
        }
      };
      power("k_psd_m2_s2_Hz","波动能谱");
      for(const k of "xyz")power("velocity_"+k+"_psd_m2_s2_Hz",label(k)+"谱");
      power("pressure_psd_Pa2_Hz","压力谱","Pa²/Hz");
    }
    return all;
  }
  if(tab==="sections"){
    const a=C.sections[section],v=(i,k=1)=>a.map(row=>row[i]==null?null:row[i]*k);
    add("spatial","截面 "+section+" · 空间流量",units.flux,v(1,units.volumeScale));
    add("relative","截面 "+section+" · 相对流量",units.flux,v(2,units.volumeScale));
    add("pressure","截面 "+section+" · 平均压力","Pa",v(3));
    add("area","截面 "+section+" · 面积",units.area,v(4,units.areaScale));
    return all;
  }
  if(tab==="stats"){
    const e=D.energy;
    for(const [k,n] of [["residual","跨拍残差能"],["coherent","相干波动能"],["total","总波动能"]]){
      if(e[k])add(k,n,"m²/s²",e[k],T.slice(0,e[k].length),Math.min(frame,e[k].length-1));
    }
    if(C.cycles){
      const c=C.cycles,p=C.phases,tc=c.map(r=>r.through_s),tp=p.map(r=>r.phase_offset_s);
      add("accumulated","累计各拍的残差能","m²/s²",c.map(r=>r.residual_k_m2_s2),tc,c.length-1);
      const tail=c.slice().reverse();
      add("trailing","从各拍起点至末拍的残差能","m²/s²",tail.map(r=>r.trailing_residual_k_m2_s2),tail.map(r=>r.trailing_from_s),0);
      add("change","新增一拍后的相位均值变化","mm/s",c.map(r=>r.phase_mean_change_rms_m_s==null?null:1e3*r.phase_mean_change_rms_m_s),tc,c.length-1);
      add("adjacent","相邻拍速度差 RMS","mm/s",c.map(r=>r.adjacent_rms_m_s==null?null:1e3*r.adjacent_rms_m_s),tc,c.length-1);
      add("phase_residual","各相位残差能","m²/s²",p.map(r=>r.residual_k_m2_s2),tp,frame%p.length);
      if(U.equal_windows){
        const n=U.equal_windows.cycles_each;
        add("phase_early","前 "+n+" 拍 · 各相位残差能","m²/s²",p.map(r=>r.early_residual_k_m2_s2),tp,frame%p.length);
        add("phase_late","后 "+n+" 拍 · 各相位残差能","m²/s²",p.map(r=>r.late_residual_k_m2_s2),tp,frame%p.length);
      }
      add("phase_coherent","各相位相干波动能","m²/s²",p.map(r=>r.coherent_k_m2_s2),tp,frame%p.length);
    }
  }
  if(tab==="wall")return all;
  if(H[0].kinetic_J!=null)add("kinetic","全域动能",units.energy,H.map(r=>r.kinetic_J*units.energyScale));
  else add("kinetic","单位质量动能","m²/s²",H.map(r=>r.kinetic_integral_m5_s2/r.volume_m3));
  add("p","平均压力","Pa",H.map(r=>r.mean_pressure_Pa));
  add("volume","流体体积",units.volume,H.map(r=>r.volume_m3*units.volumeScale));
  add("enstrophy","平均涡量平方的一半","s⁻²",H.map(r=>r.mean_enstrophy_s2_inv));
  add("helicity","绝对螺旋度积分","m⁴/s²",H.map(r=>r.H_absolute_m4_s2));
  add("div","散度均方根","s⁻¹",H.map(r=>r.rms_divergence_s_inv));
  if(H[0].viscous_loss_W!=null)add("loss","黏性耗散功率",units.power,H.map(r=>r.viscous_loss_W*units.energyScale));
  return all;
}
function plot(){
  const list=traces();
  $("trend").hidden=list.length===0||(tab!=="holdout"&&list[0].x.length<2);
  if($("trend").hidden)return;
  const rec=list.find(d=>d.key===trace)||list[0];trace=rec.key;
  setOptions($("trace"),list.map(d=>[d.key,d.name]),trace);
  $("trace").hidden=list.length===1;
  const probePSD=trace.startsWith("psd_"),spec=tab==="spod"||probePSD;
  const {x,y,at,train}=rec,valid=y.concat(train||[]).filter(v=>v!=null);
  $("chartTitle").textContent=rec.name+"  ·  "+rec.unit;
  const playback=(previewTab()&&!probePSD)||moving();
  const phaseAxis=trace.startsWith("phase_"),running=["accumulated","change","adjacent"].includes(trace);
  $("chartNote").textContent=probePSD?"频率 / Hz · 仅用完整统计窗 · 周期 Hann 窗，标出直流以外的最大谱值":train?
    "横轴为保留阶数 · 0 阶仅用均值 · 绿实线为留出段，蓝虚线为训练段":spec?"频率 / Hz · 标记为导出频点":moving()?
    "时间 / s · 点击曲线查看该时刻的单模态速度贡献":playback?
    "时间 / s · "+x.length+" 个样本，"+indices.length+" 帧三维预览，点击曲线定位最近预览帧":
    trace==="trailing"?"保留时窗的起点 / s · 固定末端，只剩一拍时无跨拍统计":
    phaseAxis?"相位偏移 / s · 以第一帧为零点":running?"每拍最后一个样本的时间 / s · 首拍没有跨拍统计":
    "时间 / s · "+x.length+" 个样本，移动指针读取数值";
  $("playbar").hidden=!playback||kind==="paths"||sampleCount()<2;
  $("time").max=sampleCount()-1;$("time").value=cursor();
  $("cursor").textContent=stamp(moving()?C.t[sample]:T[frame])+"  ·  "+(cursor()+1)+"/"+sampleCount();
  const root=$("graph"),w=root.clientWidth,h=root.clientHeight;
  if(w<=0)return;
  const L=w<500?62:80,R=24,top=21,base=h-23;
  let lo=valid.reduce((a,v)=>Math.min(a,v),Infinity),hi=valid.reduce((a,v)=>Math.max(a,v),-Infinity);
  // Do not turn rounding noise in a constant-amplitude mode into an
  // apparent slope with four identical labels.
  const size=Math.max(Math.abs(lo),Math.abs(hi));
  if(hi-lo<=1e-4*size){lo-=size*.05||1;hi+=size*.05||1;}
  if(tab==="holdout"||probePSD){lo=0;hi=size?size*1.04:1;}
  if(tab==="probes"&&trace==="valid"){lo=0;hi=1;}
  const px=v=>x.length===1?(L+w-R)/2:L+(w-L-R)*(v-x[0])/(x.at(-1)-x[0]),py=v=>base-(base-top)*(v-lo)/(hi-lo);
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  const shape=(tag,attr,text)=>{
    const node=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attr))node.setAttribute(k,v);
    if(text!=null)node.textContent=text;svg.append(node);return node;
  };
  for(let j=0;j<4;j++){
    const value=lo+j*(hi-lo)/3,pos=py(value);
    shape("line",{x1:L,y1:pos,x2:w-R,y2:pos,stroke:"#e4ebef"});
    shape("text",{x:L-10,y:pos+4,"text-anchor":"end"},number(value,4));
  }
  const ticks=Math.max(3,Math.floor((w-L-R)/95));
  const n=x.length===1?0:train?Math.min(ticks,x.length-1):ticks;
  for(let j=0;j<=n;j++){
    const step=x[0]+(x.at(-1)-x[0])*j/(n||1),v=train?Math.round(step):step;
    shape("text",{x:px(v),y:h-3,"text-anchor":"middle"},number(v,4));
  }
  if(lo<0&&hi>0)shape("line",{x1:L,y1:py(0),x2:w-R,y2:py(0),stroke:"#a3b6c3","stroke-dasharray":"3 3"});
  const drawCurve=(values,color,dashed)=>{
    let d="",move=true;
    values.forEach((v,j)=>{if(v==null){move=true;return;}d+=(move?"M":"L")+px(x[j])+" "+py(v);move=false;});
    if(!d)return;
    shape("path",{d,fill:"none",stroke:color,"stroke-dasharray":dashed?"5 4":"none","stroke-linecap":"round","stroke-linejoin":"round","stroke-width":dashed?1.7:2.15});
    if(running||train||x.length===1||(tab==="probes"&&values.includes(null))) values.forEach((v,i)=>{if(v!=null)shape("circle",{cx:px(x[i]),cy:py(v),r:dashed?1.8:3,fill:color});});
  };
  drawCurve(y,"#087e76",false);
  if(train)drawCurve(train,"#3353a0",true);
  const line=shape("line",{y1:top-2,y2:base,stroke:"#35768a","stroke-dasharray":"3 3"});
  const point=shape("circle",{r:4.5,stroke:"white","stroke-width":2,fill:"#006a62"});
  const text=shape("text",{y:12,class:"dataLabel"});
  const mark=i=>{
    const p=px(x[i]);line.setAttribute("x1",p);line.setAttribute("x2",p);
    point.setAttribute("cx",p);point.setAttribute("cy",y[i]==null?base:py(y[i]));point.style.display=y[i]==null?"none":"";
    text.textContent=train?x[i]+" 阶  ·  留出 "+number(y[i],4)+"  ·  训练 "+number(train[i],4)+" "+rec.unit:
      number(x[i],5)+(spec?" Hz":" s")+"   ·   "+number(y[i],5)+" "+rec.unit;
    text.setAttribute("x",Math.min(Math.max(p,w<460?w/2:164),w<460?w/2:w-164));text.setAttribute("text-anchor","middle");
  };
  mark(at);root.replaceChildren(svg);
  const atEvent=e=>x[0]+(x.at(-1)-x[0])*(e.clientX-root.getBoundingClientRect().left-L)/(w-L-R);
  root.onpointermove=e=>mark(nearest(x,atEvent(e)));
  root.onpointerleave=()=>mark(at);
  root.onclick=playback?e=>{
    pause();if(kind==="paths"){kind="cut";setup();}
    seek(nearest(moving()?C.t:indices.map(j=>T[j]),atEvent(e)));
  }:null;
  root.style.cursor=playback?"pointer":"crosshair";chartData=rec;
}
$("trace").onchange=()=>{trace=$("trace").value;plot();};
$("csv").onclick=()=>{
  const {x,y,key,unit,train}=chartData;
  const text=train?["rank,test_"+key+"_"+unit+",train_"+key+"_"+unit,...x.map((v,i)=>[v,y[i],train[i]].join(","))].join("\n"):
    [(tab==="spod"||key.startsWith("psd_")?"frequency_Hz":key.startsWith("phase_")?"phase_offset_s":"time_s")+","+key+"_"+unit,...x.map((v,i)=>v+","+(y[i]??""))].join("\n");
  const url=URL.createObjectURL(new Blob(["\uFEFF"+text],{type:"text/csv;charset=utf-8"}));
  download(url,"eonpost-"+tab+"-"+(tab==="probes"?"P"+(sensor+1)+"-":"")+key+".csv");setTimeout(()=>URL.revokeObjectURL(url),60000);
};
function pause(){clearInterval(clock);clock=null;$("play").textContent="▶";}
function seek(j){
  if(moving()){
    sample=(j+C.t.length)%C.t.length;
    $("readout").hidden=true;draw();plot();return;
  }
  frame=indices[(j+indices.length)%indices.length];$("readout").hidden=true;
  if(kind==="cut"&&!pair().cut){kind="shell";setup();}
  draw();plot();sidebar();
}
$("time").oninput=e=>{pause();seek(Number(e.target.value));};
$("prev").onclick=()=>{pause();seek(cursor()-1);};
$("next").onclick=()=>{pause();seek(cursor()+1);};
$("play").onclick=()=>{
  if(clock)return pause();
  $("play").textContent="Ⅱ";
  clock=setInterval(()=>seek(cursor()+1),175);
};
function setup(){
  const playback=previewTab();
  if(kind==="cut"&&!pair().cut)kind="shell";
  if(tab==="wall")kind="shell";
  for(const b of $("geometry").children){
    const k=b.dataset.kind;
    b.hidden=k==="paths"?!(tab==="flow"&&D.paths):k==="cut"&&!pair().cut;
    b.classList.toggle("active",kind===k);b.setAttribute("aria-pressed",kind===k);
    b.onclick=()=>{pause();kind=k;if(kind==="paths"){frame=D.peak;field="speed_m_s";}setup();};
  }
  $("geometry").hidden=tab==="wall";
  $("lockLabel").hidden=!playback||kind==="paths"||indices.length<2;
  $("wire").parentElement.hidden=kind==="paths";
  const motion=[["motion","单模态速度 · 模"],...Array.from("XYZ",k=>["motion"+k,"单模态速度 · "+k])];
  const list=tab==="pod"?[["amp","模态 RMS 幅值"],...Array.from("XYZ",k=>[k,k+" 分量"]),...motion]:
    tab==="dmd"?[["amp","复模态幅值"],...motion]:
    tab==="spod"?[["amplitude","复模态幅值"]]:
    Object.keys(fields).filter(k=>k.startsWith("pod_holdout_")===(tab==="holdout")&&((components[k]?.source||k) in currentMesh().p||k in currentMesh().c)).map(k=>[k,fields[k][0]]);
  setOptions($("field"),list,field);field=$("field").value;
  $("field").disabled=list.length===1;
  $("readout").hidden=true;
  reset();sidebar();plot();draw();
}
function activate(value){
  pause();tab=value;trace="";kind="cut";
  if(tab==="pod"||tab==="dmd")sample=Math.min(frame,C.t.length-1);
  field=tab==="holdout"?(tinyProjection?"pod_holdout_signal_rms_m_s":"pod_holdout_error_rms_m_s"):["pod","dmd"].includes(tab)?"amp":tab==="wall"?"TAWSS_Pa":tab==="stats"?(S.sampling.phases?"residual_k_m2_s2":"total_k_m2_s2"):"speed_m_s";
  for(const b of $("tabs").children){
    b.classList.toggle("active",b.dataset.tab===tab);b.setAttribute("aria-pressed",b.dataset.tab===tab);
  }
  const msg=tab==="holdout"?"前段数据独立确定均值和基底，后段使用真实速度作正交投影。该检验衡量基底的表示能力，不能据此推断预测精度。":tab==="pod"?"模态按参考质量内积归一化。RMS 幅值为模态矢量的模乘对应特征值的平方根。":
    tab==="spod"?"空间图显示选定频点的归一化复模态，能谱由所有重叠段估计。":
    tab==="dmd"?"单模态速度取该阶系数与空间模态乘积的实部，不含共轭伙伴。增长率依赖截断秩和时窗，不能单独判定流动稳定性。":
    tab==="wall"?"壁面量由速度梯度重新积分。极小剪切区域请结合有效面积、网格及时间步复核。":
    tab==="probes"?"圆点表示固定空间坐标在视图上的投影，可能位于剖面之外。曲线按每帧实际网格采样。灰色虚线圆表示该帧在域外。":
    tab==="sections"?"保持原始符号。截面标签、物理区域与边界标签有各自的含义。":
    U?.residual_fraction!=null?"跨拍残差包含启动过程、非周期运动和离散误差，不能直接按湍流强度解读。":
    S.notes.find(v=>v.includes("整段波动"))||S.notes.at(-1);
  $("caution").replaceChildren(dom("strong","","解读提示"),document.createTextNode(msg||""));
  setup();
}
$("details").onclick=()=>{
  const b=$("bodyText");b.replaceChildren(dom("h3","","数据来源"),dom("code","",S.source));
  const paragraph=s=>b.append(dom("p","",s));
  paragraph(S.frames+" 个原始快照。三维预览取 "+indices.length+" 帧，使用 VTK 生成三角面与插值切面。图中数值为单精度显示，定量分析请查阅 CSV 与 VTU。");
  S.notes.forEach(paragraph);
  if(S.verification?.verified){
    const v=S.verification;
    b.append(dom("h3","","计算结果复核"));
    paragraph("发布前读回 "+v.frames_read_back+" 帧原始数据，导出量核对通过。此检查不判断空间、时间或统计收敛性。");
    if(v.velocity_mean_defect_m_s!=null)paragraph("加权速度均值的最大偏差为 "+number(v.velocity_mean_defect_m_s,4)+" m/s。速度协方差的最大偏差为 "+number(v.covariance_max_error_m2_s2,4)+" m²/s²。");
    if(v.pod_relative_reconstruction_error!=null)paragraph("从导出模态和系数重算的 POD 相对误差为 "+number(100*v.pod_relative_reconstruction_error,5)+"%。");
    if(v.dmd_fit_relative_error!=null)paragraph("从复模态和系数重算的 DMD 样本内误差为 "+number(100*v.dmd_fit_relative_error,5)+"%。");
  }
  if(S.sampling){
    b.append(dom("h3","","时间与空间权重"));
    const uniform=S.sampling.scheme.includes("uniform");
    const t=uniform?"样本等权":"时间梯形积分";
    const ends=S.sampling.phases?"，周期首尾相接。":(uniform?"。":"，两端各取相邻时间间隔的一半。");
    paragraph(t+ends+(S.sampling.mass==="lumped"?"行和集总质量。":"有限元一致质量。")+"处理了 "+S.sampling.count+" 个样本。");
    paragraph("强度以 √(2k/3) 除以"+(S.options.reference_speed!=null?S.options.reference_speed+" m/s":"局部平均速度模")+"。小于等于 "+S.options.speed_floor+" m/s 的分母标记为无效。协方差采用总体归一化。");
    if(P)paragraph("POD 减去"+(P.center==="time"?"时间均值":"同相位均值")+"。完整特征值表见 pod_energy.csv，时间系数见 pod_coefficients.csv。");
    const w=U?.equal_windows;
    if(w){
      const span=t=>number(t[0],6)+" 至 "+number(t[1],6)+" s";
      paragraph("等长时窗各含 "+w.cycles_each+" 拍，采样范围为 "+span(w.early_s)+" 和 "+span(w.late_s)+"。两段独立去除相位均值。"+(S.sampling.cycles%2?"中间一拍只在该对照中跳过。":"")+"残差能随时窗变化并不能单独说明流动转捩。");
    }
  }
  b.append(dom("h3","","物理量"));
  paragraph("速度单位 m/s，压力单位 Pa。Q 取旋转与应变张量模平方之差的一半，λ₂ 取 S² + Ω² 的中间特征值。");
  if(S.options.density)paragraph("密度 "+S.options.density+" kg/m³。");
  if(S.options.viscosity)paragraph("动力黏度 "+S.options.viscosity+" Pa·s。");
  paragraph("映射单元中的场按体积平均，涡判据存储在单元上。流线对应单帧速度场，不能代替时间演化的粒子轨迹。");
  b.append(dom("h3","","操作"));
  paragraph("拖动旋转，按住 Shift 拖动平移，滚轮缩放，双击恢复视角。指针悬停可读数。播放时按预览帧依次切换，播放速度与物理时间无关。");
  $("dialog").showModal();
};
$("close").onclick=()=>$("dialog").close();
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
new ResizeObserver(()=>{draw();plot();}).observe($("stage"));
activate("flow");document.body.dataset.ready="true";
})();
