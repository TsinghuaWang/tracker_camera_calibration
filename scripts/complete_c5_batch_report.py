#!/usr/bin/env python3
"""Complete the configured C5 ten-run report without changing calibration inputs."""
import argparse,json,shutil,html,re
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs
import handeye_pipeline as p
ROOT=Path(__file__).resolve().parents[1]
STYLE='body{font:15px/1.7 system-ui;margin:24px;color:#223}table{border-collapse:collapse;margin:14px 0}td,th{border:1px solid #ccd;padding:6px 10px}th{background:#eef3f8}section{margin:28px 0}a{color:#1263a0}select,button{font:inherit;margin:6px;padding:5px}pre{white-space:pre-wrap}.plots{display:grid;grid-template-columns:1fr 1fr}.plot{min-width:0;height:560px}.scroll{overflow:auto}'
def table(headers,rows):return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</table></div>'
def cov(x):
 x=np.asarray(x,float);n=len(x)
 if not n:return dict(n=0,mean_mm=None,covariance_mm2=None,variance_xyz_mm2=None,std_xyz_mm=None,spatial_std_mm=None)
 C=np.cov(x,rowvar=False,ddof=1) if n>1 else None
 return dict(n=n,mean_mm=x.mean(0).tolist(),covariance_mm2=C.tolist() if C is not None else None,variance_xyz_mm2=np.diag(C).tolist() if C is not None else None,std_xyz_mm=np.sqrt(np.diag(C)).tolist() if C is not None else None,spatial_std_mm=float(np.sqrt(np.trace(C))) if C is not None else None)
def csvrows(rows):
 values=[]
 for row in rows:
  r={k:v for k,v in row.items() if not isinstance(v,(dict,list))}
  for key,stem in [('mean_mm','mean'),('variance_xyz_mm2','variance'),('std_xyz_mm','std')]:
   if row.get(key) is not None:
    for a,v in zip('xyz',row[key]):r[stem+'_'+a+('_mm2' if stem=='variance' else '_mm')]=v
  if row.get('covariance_mm2') is not None:
   for i in range(3):
    for j in range(3):r['cov_'+ 'xyz'[i]+'xyz'[j]+'_mm2']=row['covariance_mm2'][i][j]
  values.append(r)
 keys=list(dict.fromkeys(k for r in values for k in r));return [{k:r.get(k) for k in keys} for r in values]
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/cameras/C5/pipeline_2026-11-13.json');args=parser.parse_args();cfg=p.read_configuration(p.path(args.config));base=cfg['_paths']['handeye_directory'].parent;out=base/'complete_analysis';out.mkdir(exist_ok=True)
 references=p.load(base/'four_station_comparison/results.json')['stations'];runs=[r.name for r in cfg['_runs']];protected={};windows=[];camposes=[];extrinsics=[];errors=[];stats=[]
 def protect(f):protected[str(f.relative_to(ROOT))]=p.sha(f)
 protect(p.path(args.config));protect(base/'four_station_comparison/results.json')
 def load(f):protect(f);return p.load(f)
 def npz(f):protect(f);return np.load(f)
 for ref in references:
  station=ref['station'];folder=Path(ref['station_data_directory']);cal=Path(ref['report']).parent;Xlist=[]
  for run in runs:
   keys=load(folder/run/'keyframes.json');manifest=load(cfg['_paths']['keyframes_directory']/run/'manifest.json');ex=load(cal/run/'extrinsics.json');inp=load(cal/run/'input_poses.json');X=np.array(ex['T_tracker_camera']);Xlist.append(X)
   extrinsics.append(dict(station=station,run=run,T_tracker_camera=X.tolist(),T_camera_tracker=np.linalg.inv(X).tolist()))
   with npz(folder/run/'trajectory.npz') as z:T=z['T_station_tracker'];valid=z['valid'];idx=z['sample_index'];time=z['time_relative_s']
   C=np.array(inp['C_camera_board_m']);H=np.array(inp['H_station_tracker_m']);Y=H@X@C;old=np.array(ex['stationary_board_closure']['T_station_board_each_keyframe']);assert np.allclose(Y,old,atol=1e-10)
   for ki,k in enumerate(keys):
    number=k['keyframe'];row=dict(frame=station,run=run,keyframe=number,status=k['status'],source_sample_index_range=k.get('source_sample_index_range'),sample_indices=[],time_relative_s=[],positions_mm=[])
    if k['status']=='ok':
     lo,hi=k['source_sample_index_range'];take=valid&(idx>=lo)&(idx<=hi);points=T[take,:3,3]*1000;assert int(take.sum())==k['sample_count'];assert np.allclose(points.mean(0),np.array(k['T_station_tracker'])[:3,3]*1000,atol=1e-9)
     row.update(sample_indices=idx[take].tolist(),time_relative_s=time[take].tolist(),positions_mm=points.tolist(),**cov(points))
     TC=np.array(k['T_station_tracker'])@X;camposes.append(dict(station=station,run=run,keyframe=number,status='ok',T_station_camera=TC.tolist(),position_mm=(TC[:3,3]*1000).tolist()))
    else:row.update(cov([]));camposes.append(dict(station=station,run=run,keyframe=number,status=k['status'],T_station_camera=None,position_mm=None))
    windows.append(row)
   closure=ex['stationary_board_closure'];loo=ex['leave_one_keyframe_out'];error=dict(station=station,run=run,used_frames=ex['used_keyframe_count'],missing_frames=ex['missing_keyframe_numbers'],closure_translation_p95_mm=closure['translation_p95_mm'],closure_rotation_p95_deg=closure['rotation_p95_deg'],loo_translation_p95_mm=loo['translation_p95_mm'],loo_rotation_p95_deg=loo['rotation_p95_deg']);errors.append(error)
   # Native raw/standing are saved once; reuse precisely the selected midpoint-window source range.
   if station==cfg['reference_station']:
    with npz(folder.parent/'tracker_world'/run/'trajectory.npz') as z:
     for frame,field,vfield in [('raw','T_raw_tracker','raw_valid'),('standing','T_standing_tracker','standing_valid')]:
      A=z[field];v=z[vfield];ii=z['sample_index'];tt=z['time_relative_s']
      for k in keys:
       row=dict(frame=frame,run=run,keyframe=k['keyframe'],status=k['status'],source_sample_index_range=k.get('source_sample_index_range'),sample_indices=[],time_relative_s=[],positions_mm=[])
       if k['status']=='ok':
        lo,hi=k['source_sample_index_range'];take=v&(ii>=lo)&(ii<=hi);points=A[take,:3,3]*1000;row.update(sample_indices=ii[take].tolist(),time_relative_s=tt[take].tolist(),positions_mm=points.tolist(),**cov(points))
       else:row.update(cov([]))
       windows.append(row)
  Xs=np.array(Xlist);position=Xs[:,:3,3]*1000;rotation=R.from_matrix(Xs[:,:3,:3]);meanR=rotation.mean();angles=(meanR.inv()*rotation).magnitude()*180/np.pi;cc=cov(position)
  assert np.isclose(np.sqrt(np.mean(np.sum((position-position.mean(0))**2,axis=1))),ref['position_rms_mm'],atol=1e-9)
  stats.append(dict(kind='extrinsic_camera_in_tracker',station=station,keyframe=None,runs=runs,position_rms_mm=ref['position_rms_mm'],rotation_rms_deg=float(np.sqrt(np.mean(angles**2))),**cc))
  for k in range(1,cfg['expected_keyframes']+1):
   rr=[s for s in camposes if s['station']==station and s['keyframe']==k and s['status']=='ok'];stats.append(dict(kind='same_keyframe_camera_in_station',station=station,keyframe=k,runs=[s['run'] for s in rr],**cov([s['position_mm'] for s in rr])))
 p.save(out/'tracker_midpoint_samples.json',dict(window_definition='Exact saved keyframe source_sample_index_range intersected with native validity; station frame transforms performed before averaging',rows=windows));p.write_csv(out/'tracker_midpoint_variance.csv',csvrows([{k:v for k,v in r.items() if k not in ['sample_indices','time_relative_s','positions_mm','source_sample_index_range']} for r in windows]))
 p.save(out/'camera_position_statistics.json',dict(extrinsic_definition='Each run camera origin in fixed tracker, X=T_tracker_camera',station_definition='Same-number keyframe: T_station_camera=H_keyframe@X_run; includes tracker/reference and motion repeatability',covariance_definition='Sample covariance ddof=1, mm^2; spatial std=sqrt(trace(C)); no covariance of the mean',rows=stats,poses=camposes,extrinsics=extrinsics));p.write_csv(out/'camera_position_variance.csv',csvrows(stats));p.save(out/'error_statistics.json',errors);p.write_csv(out/'error_statistics.csv',csvrows(errors))
 (out/'plotly.min.js').write_text(get_plotlyjs())
 payload=json.dumps(windows,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
 body='''<h1>Tracker关键帧中段实际采样散点</h1><p><a href="index.html">返回完整分析</a> · 使用原标定输入的中段采样窗口（通常约0.5秒，实际裁剪范围以记录为准）。四站分别逐样本转换后显示；保留全部缺失编号。默认显示相对窗口均值的偏移，便于观察毫米级抖动。</p><label>坐标系<select id="frame"></select></label><label>轮次<select id="run"></select></label><label>关键帧<select id="key"></select></label><label><input type="checkbox" id="center" checked>减去本窗口均值</label><div id="info"></div><div class="plots"><div id="scatter" class="plot"></div><div id="times" class="plot"></div></div><p><a href="tracker_midpoint_variance.csv">全部窗口方差表</a> · <a href="tracker_midpoint_samples.json">全部采样点、时间、原始编号及协方差</a></p>'''
 js='''const rows=PAYLOAD;const el=id=>document.getElementById(id);for(const id of ['frame','run','key']){const field=id==='key'?'keyframe':id;for(const value of [...new Set(rows.map(x=>x[field]))].sort((a,b)=>typeof a==='number'?a-b:String(a).localeCompare(String(b))))el(id).add(new Option(value,value));el(id).onchange=draw;}el('frame').value=DEFAULT;el('center').onchange=draw;
function draw(){const r=rows.find(x=>x.frame===el('frame').value&&x.run===el('run').value&&x.keyframe===+el('key').value);const pts=r.positions_mm,origin=el('center').checked&&r.mean_mm?r.mean_mm:[0,0,0];const q=pts.map(p=>p.map((v,i)=>v-origin[i]));const fmt=v=>v===null||v===undefined?'—':typeof v==='number'?v.toFixed(5):v.map(x=>x.toFixed(5)).join(', ');el('info').textContent=`状态: ${r.status} | N=${r.n} | 来源编号=${r.source_sample_index_range||'缺失'} | 均值XYZ(mm)=${fmt(r.mean_mm)} | 方差XYZ(mm²)=${fmt(r.variance_xyz_mm2)} | 三维标准差(mm)=${fmt(r.spatial_std_mm)}`;
const tr={x:q.map(p=>p[0]),y:q.map(p=>p[1]),z:q.map(p=>p[2]),customdata:r.sample_indices,type:'scatter3d',mode:'markers',marker:{size:4,color:r.time_relative_s,colorscale:'Viridis',colorbar:{title:'time s'}},hovertemplate:'样本=%{customdata}<br>%{x:.6f}, %{y:.6f}, %{z:.6f} mm<extra></extra>'};Plotly.react('scatter',[tr],{title:'窗口内全部有效位置采样',scene:{aspectmode:'data',xaxis:{title:'X mm'},yaxis:{title:'Y mm'},zaxis:{title:'Z mm'}}});Plotly.react('times',[0,1,2].map((k)=>({x:r.time_relative_s,y:q.map(p=>p[k]),name:'XYZ'[k],mode:'lines+markers'})),{title:'同一窗口XYZ随时间变化',xaxis:{title:'tracker relative time / s'},yaxis:{title:'position / mm'}});}draw();'''.replace('PAYLOAD',payload).replace('DEFAULT',json.dumps(cfg['reference_station']))
 (out/'tracker_midpoint_scatter.html').write_text('<!doctype html><meta charset="utf-8"><style>'+STYLE+'</style><script src="plotly.min.js"></script>'+body+'<script>'+js+'</script>')
 # Camera scatter: fixed tracker calibration origins AND each numbered station pose, explicitly separate meanings.
 fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'}]*2],subplot_titles=['相机原点在固定tracker中（10轮外参）','同号关键帧相机原点在基站中'])
 for ri,ref in enumerate(references):
  station=ref['station'];xs=[s for s in extrinsics if s['station']==station];xyz=np.array([s['T_tracker_camera'] for s in xs])[:,:3,3]*1000
  fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],text=runs,mode='markers+text',name=station,visible=ri==0,hovertemplate='run %{text}<br>%{x:.4f}, %{y:.4f}, %{z:.4f} mm<extra></extra>'),row=1,col=1)
  for k in range(1,cfg['expected_keyframes']+1):
   rr=[s for s in camposes if s['station']==station and s['keyframe']==k and s['status']=='ok'];xyz=np.array([s['position_mm'] for s in rr]);fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],text=[s['run'] for s in rr],mode='markers',name='关键帧'+str(k),visible=ri==0,hovertemplate='关键帧'+str(k)+' · run %{text}<br>%{x:.4f}, %{y:.4f}, %{z:.4f} mm<extra></extra>'),row=1,col=2)
 count=1+cfg['expected_keyframes'];fig.update_layout(height=800,title='多轮相机原点空间分布（mm）',scene=dict(aspectmode='data',xaxis_title='X mm',yaxis_title='Y mm',zaxis_title='Z mm'),scene2=dict(aspectmode='data',xaxis_title='X mm',yaxis_title='Y mm',zaxis_title='Z mm'),updatemenus=[dict(buttons=[dict(label=ref['station'],method='restyle',args=[dict(visible=[j//count==i for j in range(len(fig.data))])]) for i,ref in enumerate(references)],x=0,y=1.15)])
 camintro='<p><a href="index.html">返回完整分析</a> · 左：固定tracker的外参重复性；右：H_keyframe @ X_run，同号位置包含机器人/跟踪/基站参考与外参共同波动，不能视为独立绝对相机精度。板允许轮间移动，因此未混合不同轮次的板坐标。</p><p><a href="camera_position_variance.csv">全部相机位置方差表</a> · <a href="camera_position_statistics.json">完整协方差、位姿与有效轮次</a></p>'
 (out/'camera_position_scatter.html').write_text(fig.to_html(include_plotlyjs='plotly.min.js').replace('<body>','<body><style>'+STYLE+'</style>'+camintro,1))
 # Error plots: original fitted closure, leave-one out, full missing map.
 errfig=make_subplots(rows=2,cols=2,subplot_titles=['板闭合平移P95 / mm','留一平移P95 / mm','板闭合旋转P95 / deg','留一旋转P95 / deg'])
 for ref in references:
  rr=[e for e in errors if e['station']==ref['station']]
  for row,col,field in [(1,1,'closure_translation_p95_mm'),(1,2,'loo_translation_p95_mm'),(2,1,'closure_rotation_p95_deg'),(2,2,'loo_rotation_p95_deg')]:errfig.add_trace(go.Scatter(x=runs,y=[e[field] for e in rr],mode='lines+markers',name=ref['station'],legendgroup=ref['station'],showlegend=row==col==1),row=row,col=col)
 errfig.update_layout(height=850,title='四基站独立手眼标定：原始板闭合及留一误差')
 (out/'handeye_errors.html').write_text(errfig.to_html(include_plotlyjs='plotly.min.js').replace('<body>','<body><style>'+STYLE+'</style><p><a href="index.html">返回完整分析</a> · P95来自每轮有效帧。闭合是拟合内残差，留一是删去该帧重新标定后评估。两者都不等于真值误差。</p>',1))
 heat=make_subplots(rows=2,cols=1,subplot_titles=['主参考A：逐关键帧板闭合平移 / mm（缺失留空）','主参考A：逐关键帧留一平移 / mm（缺失留空）'])
 z1=[];z2=[]
 for run in runs:
  e=load(cfg['_paths']['handeye_directory']/run/'extrinsics.json');a=[None]*cfg['expected_keyframes'];b=a.copy()
  for k,v in zip(e['used_keyframe_numbers'],e['stationary_board_closure']['per_keyframe_translation_mm']):a[k-1]=v
  for item in e['leave_one_keyframe_out']['per_keyframe']:
   if item.get('translation_mm') is not None:b[item['held_out_keyframe']-1]=item['translation_mm']
  z1.append(a);z2.append(b)
 for row,z in [(1,z1),(2,z2)]:heat.add_trace(go.Heatmap(z=z,x=list(range(1,20)),y=runs,colorscale='YlOrRd',hoverongaps=False,colorbar=dict(x=1.02,y=.78 if row==1 else .2,len=.4)),row=row,col=1)
 heat.update_layout(height=800,title='19个关键帧编号始终保留')
 (out/'keyframe_error_heatmap.html').write_text(heat.to_html(include_plotlyjs='plotly.min.js'))
 # Main entry organizes existing and new results into all requested sections.
 links=lambda name,label:f'<a href="../{name}">{label}</a>'
 page='<h1>C5 · 2026-11-13 · 10轮手眼标定完整分析</h1><p>相机 '+cfg['camera_serial']+'；tracker '+cfg['tracker_serial']+'。每轮19个中途位姿，190条编号全部保留，160个有效配对，30个缺失。四站分别求解，不平均或换站；默认参考A38BF5AB。新页面只补充统计和展示，没有重新拟合外参。</p>'
 page+='<section><h2>1．Standing：基站位姿与tracker完整轨迹</h2>'+links('tracker_world_standing.html','Standing四站位置/朝向与10轮tracker轨迹')+'<p>基站默认标记为每轮首个共同有效时刻；图例可打开整轮基站位置记录曲线。含起始、返回、有效性缺口。</p></section>'
 page+='<section><h2>2．Raw：基站位姿与tracker完整轨迹</h2>'+links('tracker_world_raw.html','Raw四站位置/朝向与10轮tracker轨迹')+' · '+links('tracker_world_station_comparison.html','Raw / Standing / A站三窗口对比')+' · '+links('station_world_positions.csv','基站坐标表')+'</section>'
 page+='<section><h2>3．Tracker相对各基站的轨迹变化</h2>'+links('four_station_comparison/tracker_four_stations.html','四基站参考、10轮完整tracker轨迹四窗口')+' · '+links('four_station_comparison/index.html','四站独立手眼标定对照')+' · '+links('station_world_drift/index.html','基站共同漂移与相对几何调查')+'<p>H(t)=inverse(T_raw_station(t))@T_raw_tracker(t)，同一记录完整位姿；先转换，再平均静止窗口。</p><a href="../../../tracking_frame_audit/station_relative_variance.html">全部批次的基站相对位置方差</a></section>'
 page+='<section><h2>5．手眼结果、误差和tracker—camera相对位姿</h2><a href="handeye_errors.html">四站闭合/留一误差图</a> · <a href="keyframe_error_heatmap.html">主参考A逐关键帧误差热图</a> · <a href="error_statistics.csv">逐轮误差数据</a>'+table(['参考站','位置RMS mm','旋转RMS °','固定tracker看相机','固定相机看tracker','全部矩阵与诊断'],[[ref['station'],f"{ref['position_rms_mm']:.4f}",f"{ref['rotation_rms_deg']:.4f}",f'<a href="{"../"+str(Path(ref["report"]).parent.relative_to(base))}/tracker_fixed_pipeline.html">空间位姿图</a>',f'<a href="../{Path(ref["report"]).parent.relative_to(base)}/camera_fixed_pipeline.html">空间位姿图</a>',f'<a href="../{Path(ref["report"]).relative_to(base)}">标定结果</a>'] for ref in references])+'<p>RMS为跨轮重复性，不等于绝对精度。X=T_tracker_camera表示相机→tracker，矩阵平移m、图表mm、四元数xyzw。</p></section>'
 page+='<section><h2>6．Tracker关键帧中段采样散点</h2><a href="tracker_midpoint_scatter.html">选择轮次/关键帧/参考系：3D散点与XYZ时间曲线</a> · <a href="tracker_midpoint_variance.csv">全部窗口方差表</a><p>四基站参考及raw/standing，共1140个编号记录；只用实际有效中段采样，缺失窗口显示缺失，不填充。</p></section>'
 page+='<section><h2>7．多轮相机空间定位散点与方差</h2><a href="camera_position_scatter.html">固定tracker外参散点 / 同号关键帧在基站中的相机散点</a> · <a href="camera_position_variance.csv">方差数据</a> · <a href="camera_position_statistics.json">3×3协方差、逐帧位姿和有效轮次</a><p>样本协方差分母N−1；三维综合标准差=sqrt(trace(Cov))，方差mm²、标准差mm。缺失帧不补位，不混合不同编号或不同轮板坐标。</p>'+table(['参考站','方差X mm²','方差Y mm²','方差Z mm²','三维标准差 mm'],[[s['station'],*[f'{v:.5f}' for v in s['variance_xyz_mm2']],f"{s['spatial_std_mm']:.5f}"] for s in stats if s['kind']=='extrinsic_camera_in_tracker'])+'</section>'
 page+='<section><h2>逐轮图像、同步和来源</h2>'+links('index.html','原批次总览')+' · '+links('处理流程与结果.md','已有流程说明')+'<p>各轮同步、原图/矫正图、角点、运动条件和留一结果沿用原结果：</p>'+table(['轮次','有效帧','缺失编号','详细结果'],[[e['run'],e['used_frames'],e['missing_frames'],links('runs/'+e['run']+'/index.html','查看第'+e['run']+'轮')] for e in errors if e['station']==cfg['reference_station']])+'<p><a href="provenance.json">输入/代码哈希及统计定义</a> · <a href="verification.json">补充分析核验</a></p></section>'
 (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>'+STYLE+'</style>'+page)
 assert all(p.sha(ROOT/f)==h for f,h in protected.items())
 p.save(out/'provenance.json',dict(config=str(p.path(args.config)),source_files_sha256=protected,script_sha256=p.sha(Path(__file__)),no_recalibration=True,window_policy='Original saved source index range; jointly valid station samples, inverse(S)G before averaging',camera_distribution_policy='Separate extrinsic camera-in-tracker and same-key camera-in-station, no cross-run board alignment'))
 p.save(out/'verification.json',dict(status='passed',all_source_hashes_unchanged=True,original_station_keyframe_means_reconstructed=True,saved_board_closure_reconstructed=True,extrinsic_repeatability_independently_reconstructed=True,window_records=len(windows),valid_station_windows=sum(s['frame'].startswith('LHB-') and s['n']>0 for s in windows),missing_station_windows=sum(s['frame'].startswith('LHB-') and s['n']==0 for s in windows),camera_pose_records=len(camposes),camera_covariance_rows=len(stats)))
 shutil.copy2(Path(__file__),out/Path(__file__).name)
 home=base/'index.html';s=home.read_text();link='<p id="complete-analysis-entry"><b><a href="complete_analysis/index.html">完整分析入口：世界/四站轨迹、手眼误差、中段采样散点、相机位置方差</a></b></p>'
 if 'id="complete-analysis-entry"' not in s:home.write_text(s.replace('<body>','<body>'+link,1))
 print(out/'index.html',flush=True)
if __name__=='__main__':main()
