(function (root) {
  'use strict';
  const cache = new Map(), pending = new Map();
  const axisColors = ['#d62728', '#2ca02c', '#1f77b4'];
  const runColors = ['#0072b2', '#e69f00', '#009e73', '#cc79a7', '#56b4e9', '#d55e00'];
  function decode(value, type) {
    const bytes = Uint8Array.from(atob(value), c => c.charCodeAt(0));
    return new type(bytes.buffer);
  }
  function cursor(times, time) {
    let lo = 0, hi = times.length;
    while (lo < hi) { const m = (lo + hi) >>> 1; if (times[m] <= time) lo = m + 1; else hi = m; }
    return lo - 1;
  }
  function columns(q, i) {
    const x=q[4*i], y=q[4*i+1], z=q[4*i+2], w=q[4*i+3];
    return [[1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)],
            [2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)],
            [2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)]];
  }
  function prepare(payload) {
    const s={...payload,t:decode(payload.time_f64,Float64Array),p:decode(payload.position_mm_f64,Float64Array),
      q:decode(payload.quaternion_xyzw_f64,Float64Array),valid:decode(payload.valid_u8,Uint8Array),sample:decode(payload.sample_index_u32,Uint32Array)};
    s.path=[[],[],[]]; s.ends=new Uint32Array(s.t.length); s.history=new Map();
    for (let i=0;i<s.t.length;i++) {
      if (!s.valid[i] || i && (!s.valid[i-1] || s.t[i]-s.t[i-1]>s.max_gap_s)) {
        if (s.path[0].length && s.path[0].at(-1)!==null) s.path.forEach(a=>a.push(null));
      }
      if (s.valid[i]) for (let k=0;k<3;k++) s.path[k].push(s.p[3*i+k]);
      s.ends[i]=s.path[0].length;
    }
    return s;
  }
  function register(key,payload) {
    try {const s=prepare(payload);cache.set(key,s);if(pending.has(key))pending.get(key).resolve(s);}
    catch(e){if(pending.has(key))pending.get(key).reject(e);else throw e;}
  }
  function load(key,catalog) {
    if(cache.has(key))return Promise.resolve(cache.get(key));
    if(pending.has(key))return pending.get(key).promise;
    let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});pending.set(key,{promise,resolve,reject});
    const script=document.createElement('script');script.src=catalog.streams[key];
    script.onerror=()=>reject(new Error('回放数据加载失败：'+key));document.head.appendChild(script);return promise;
  }
  function historyIndices(s,spacing) {
    if(!spacing)return [];
    if(s.history.has(spacing))return s.history.get(spacing);
    const a=[];let next=-Infinity;
    for(let i=0;i<s.t.length;i++)if(s.valid[i]&&s.t[i]>=next){a.push(i);next=s.t[i]+spacing;}
    s.history.set(spacing,a);return a;
  }
  function axes(s,indices,axis,length,labels) {
    const out={x:[],y:[],z:[],text:[]};
    for(const i of indices){const p=Array.from(s.p.slice(3*i,3*i+3)),d=columns(s.q,i)[axis];
      for(let k=0;k<3;k++)out['xyz'[k]].push(p[k],p[k]+length*d[k],null);
      out.text.push('',labels?'+'+'XYZ'[axis]+'_T':'',null);
    }return out;
  }
  function geometry(s,time,length,spacing,keys) {
    const i=cursor(s.t,time),end=i<0?0:s.ends[i];
    const current=i>=0&&!!s.valid[i]&&(i===s.t.length-1||time-s.t[i]<=s.max_gap_s);
    const h=historyIndices(s,spacing).filter(j=>s.t[j]<=time&&(!current||j!==i));
    const kp=keys?s.keyframes.filter(p=>p.time_s<=time):[];
    return {index:i,current,ended:time>=s.t.at(-1),path:{x:s.path[0].slice(0,end),y:s.path[1].slice(0,end),z:s.path[2].slice(0,end)},
      point:{x:current?[s.p[3*i]]:[],y:current?[s.p[3*i+1]]:[],z:current?[s.p[3*i+2]]:[],customdata:current?[[s.sample[i],s.t[i]]]:[]},
      live:[0,1,2].map(a=>axes(s,current?[i]:[],a,length,true)),past:[0,1,2].map(a=>axes(s,h,a,length,false)),
      keys:{x:kp.map(k=>k.p_mm[0]),y:kp.map(k=>k.p_mm[1]),z:kp.map(k=>k.p_mm[2]),text:kp.map(k=>String(k.key))}};
  }
  function install(catalog) {
    const el=id=>document.getElementById(id),viewId=new URLSearchParams(root.location.search).get('view')||catalog.default_view;
    const view=catalog.views[viewId];if(!view){el('status').textContent='没有找到此回放视图';return;}
    el('title').textContent=view.title;el('meaning').textContent=catalog.meaning;
    for(const r of view.runs){const o=document.createElement('option');o.value=r;o.textContent='第'+r+'轮';el('run').appendChild(o);}
    if(view.runs.length>1){const o=document.createElement('option');o.value='all';o.textContent='全部'+view.runs.length+'轮叠加（各轮自身t=0）';el('run').appendChild(o);}
    let streams=[],descriptors=[],background=[],time=0,duration=0,playing=false,epoch=0,anchor=0,raf=null,lastFrame=-Infinity,generation=0,initialized=false,rendering=null,dirty=false;
    const gd=el('plot');
    function pause(){playing=false;if(raf!==null)cancelAnimationFrame(raf);raf=null;el('play').textContent='播放';}
    function status(){
      el('time').value=String(time);el('timeLabel').textContent=time.toFixed(3)+' / '+duration.toFixed(3)+' s';
      el('status').textContent=streams.map(({s})=>{const i=cursor(s.t,time),current=i>=0&&!!s.valid[i]&&(i===s.t.length-1||time-s.t[i]<=s.max_gap_s);
        return s.frame+' 第'+s.run+'轮：'+(time>=s.t.at(-1)?'已到本轮末尾；':'')+(current?'源t='+s.t[i].toFixed(6)+'s，样本'+s.sample[i]:'此时无有效姿态（不补位）');}).join(' ｜ ');
    }
    function parts(g){return [g.path,g.point,...g.live,...g.past,g.keys];}
    async function render(){
      if(!initialized)return;const update={x:[],y:[],z:[],text:[],customdata:[]},indices=[];
      const length=Math.max(10,Math.min(200,Number(el('axis').value)||80));
      for(const {s,indices:ii} of descriptors){const g=geometry(s,time,length,+el('history').value,el('keys').checked);
        parts(g).forEach((v,k)=>{indices.push(ii[k]);for(const a of ['x','y','z'])update[a].push(v[a]);update.text.push(v.text||[]);update.customdata.push(v.customdata||[]);});}
      status();await Plotly.restyle(gd,update,indices);
    }
    function redraw(){
      dirty=true;if(rendering)return rendering;
      rendering=(async()=>{while(dirty){dirty=false;await render();}})().finally(()=>{rendering=null;});return rendering;
    }
    function tick(now){
      if(!playing)return;time=Math.min(duration,anchor+(now-epoch)*.001*+el('speed').value);
      if(now-lastFrame>=100){lastFrame=now;redraw().catch(e=>{pause();el('status').textContent=e.message;});}
      if(time>=duration){pause();redraw();return;}
      raf=requestAnimationFrame(tick);
    }
    function play(){if(playing){pause();return;}if(time>=duration)time=0;playing=true;anchor=time;epoch=performance.now();el('play').textContent='暂停';raf=requestAnimationFrame(tick);}
    async function choose(){
      pause();const token=++generation;el('play').disabled=true;el('status').textContent='正在加载原始时间采样…';
      const runs=el('run').value==='all'?view.runs:[el('run').value];
      const wanted=view.scenes.flatMap(scene=>runs.map(run=>({scene,skey:scene.frame+'/'+run})));
      try{
        const loaded=await Promise.all(wanted.map(async x=>({...x,s:await load(x.skey,catalog)})));if(token!==generation)return;
        if(rendering)await rendering;if(token!==generation)return;
        streams=loaded;time=0;duration=Math.max(...loaded.map(x=>x.s.t.at(-1)));descriptors=[];background=[];
        el('time').max=String(duration);el('time').disabled=false;
        const traces=[],layout={template:'plotly_white',uirevision:'tracker-playback-camera',margin:{l:0,r:0,t:35,b:0},legend:{orientation:'h',groupclick:'togglegroup',font:{size:11}},annotations:[],showlegend:true};
        const count=view.scenes.length,cols=count>3?Math.ceil(count/2):count,rows=Math.ceil(count/cols);
        for(let ci=0;ci<count;ci++){
          const scene=view.scenes[ci],id=ci?'scene'+(ci+1):'scene',group=loaded.filter(x=>x.scene===scene),lo=[0,0,0],hi=[0,0,0];
          for(const {s} of group)for(let i=0;i<s.t.length;i++)if(s.valid[i])for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],s.p[3*i+k]);hi[k]=Math.max(hi[k],s.p[3*i+k]);}
          const x=ci%cols,y=Math.floor(ci/cols),domain={x:[x/cols+.01,(x+1)/cols-.01],y:[1-(y+1)/rows+.02,1-y/rows-.04]};
          layout[id]={domain,aspectmode:'data',xaxis:{title:'X / mm',range:[lo[0]-220,hi[0]+220]},yaxis:{title:'Y / mm',range:[lo[1]-220,hi[1]+220]},zaxis:{title:'Z / mm',range:[lo[2]-220,hi[2]+220]}};
          layout.annotations.push({text:scene.label,x:(domain.x[0]+domain.x[1])/2,y:domain.y[1]+.04,xref:'paper',yref:'paper',showarrow:false});
          traces.push({type:'scatter3d',scene:id,x:[0],y:[0],z:[0],mode:'markers+text',text:['O'],name:scene.label+'原点',marker:{color:'#222',size:3},showlegend:false});
          for(let a=0;a<3;a++){const q=[0,0,0];q[a]=150;traces.push({type:'scatter3d',scene:id,x:[0,q[0]],y:[0,q[1]],z:[0,q[2]],text:['','+'+'XYZ'[a]],mode:'lines+text',line:{color:axisColors[a],width:3},showlegend:false,hoverinfo:'skip'});}
          for(const {s} of group){
            const color=runColors[view.runs.indexOf(s.run)%runColors.length],legendgroup=s.run,g=geometry(s,0,+el('axis').value,+el('history').value,el('keys').checked);
            background.push(traces.length);traces.push({type:'scatter3d',scene:id,x:s.path[0],y:s.path[1],z:s.path[2],mode:'lines',line:{color:'#b9c5d2',width:2},opacity:.3,visible:el('background').checked,showlegend:false,hoverinfo:'skip'});
            const ii=[];parts(g).forEach((part,k)=>{
              ii.push(traces.length);const trace={type:'scatter3d',scene:id,...part,legendgroup,showlegend:ci===0&&k===0,name:'第'+s.run+'轮',connectgaps:false};
              if(k===0)Object.assign(trace,{mode:'lines',line:{color,width:5},hoverinfo:'skip'});
              else if(k===1)Object.assign(trace,{mode:'markers',marker:{color,size:6},hovertemplate:s.frame+' 第'+s.run+'轮<br>样本=%{customdata[0]}，源t=%{customdata[1]:.6f}s<br>%{x:.5f}, %{y:.5f}, %{z:.5f} mm<extra></extra>'});
              else if(k<8){const axis=(k-2)%3;Object.assign(trace,{mode:k<5?'lines+text':'lines',line:{color:axisColors[axis],width:k<5?7:2},opacity:k<5?1:.28,hoverinfo:'skip'});}
              else Object.assign(trace,{mode:'markers+text',marker:{color,size:3,symbol:'diamond'},hovertemplate:'编号%{text}：原中段均值<br>%{x:.4f}, %{y:.4f}, %{z:.4f} mm<extra></extra>'});
              traces.push(trace);
            });descriptors.push({s,indices:ii});
          }
        }
        gd.style.height=(rows===2?940:640)+'px';
        if(initialized)await Plotly.react(gd,traces,layout,{responsive:true,displaylogo:false,scrollZoom:true});else await Plotly.newPlot(gd,traces,layout,{responsive:true,displaylogo:false,scrollZoom:true});
        initialized=true;el('play').disabled=false;status();
      }catch(e){if(token===generation)el('status').textContent=e.message;}
    }
    el('play').addEventListener('click',play);
    el('restart').addEventListener('click',()=>{pause();time=0;redraw();});
    el('time').addEventListener('input',()=>{pause();time=+el('time').value;redraw();});
    el('speed').addEventListener('change',()=>{anchor=time;epoch=performance.now();});
    el('run').addEventListener('change',choose);
    for(const id of ['axis','history','keys'])el(id).addEventListener('change',()=>redraw());
    el('background').addEventListener('change',()=>Plotly.restyle(gd,{visible:el('background').checked},background));
    el('resetView').addEventListener('click',()=>{const u={};view.scenes.forEach((_,i)=>{u[(i?'scene'+(i+1):'scene')+'.camera']={eye:{x:1.25,y:1.25,z:1.25}};});Plotly.relayout(gd,u);});
    choose();
    return {getState:()=>({time,duration,playing,streams:streams.length,view:viewId}),seek:async t=>{pause();time=Math.max(0,Math.min(duration,t));await redraw();}};
  }
  root.TrackerPlayback={register,install,prepare,cursor,columns,geometry,historyIndices,axes,cache};
})(window);
