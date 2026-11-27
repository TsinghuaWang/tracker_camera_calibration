#!/usr/bin/env python3
"""Build fresh native-world/station views and the generic reviewed seven-section report."""
import argparse,copy,json,subprocess,sys,shutil,os
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.colors import qualitative
from plotly.offline import get_plotlyjs
import handeye_pipeline as p
from complete_c5_batch_report import cov,csvrows,STYLE,table
from plot_tracker_station_batch import load_run
ROOT=p.PROJECT

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args();file=p.path(args.config);cfg=p.read_configuration(file);base=cfg['_paths']['handeye_directory'].parent;stations=p.load(base/'station_inventory.json')['unique_station_serials'];runs=[r.name for r in cfg['_runs']]
 assets=base/'assets';assets.mkdir(exist_ok=True);(assets/'plotly.min.js').write_text(get_plotlyjs());(base/'scripts_snapshot').mkdir(exist_ok=True)
 source={str(file.relative_to(ROOT)):p.sha(file)}
 for run in cfg['_runs']:
  for name in ['job.json','export.json','tracker/metadata.json','tracker/poses.jsonl']:f=run/name;source[str(f)]=p.sha(f)
 p.save(base/'source_files_sha256.json',source)
 subprocess.run([sys.executable,str(ROOT/'scripts/report_handeye_single_batch.py'),'--config',str(file)],cwd=ROOT,check=True)
 # World view helper is generic over actual station serials, and stores native raw/standing matrices for every record.
 subprocess.run([sys.executable,str(ROOT/'scripts/plot_tracker_world_batch.py'),'--config',str(file)],cwd=ROOT,check=True)
 refout=base/'station_comparison';refout.mkdir(exist_ok=True);cols=min(2,len(stations));nrows=(len(stations)+cols-1)//cols;fig=make_subplots(rows=nrows,cols=cols,specs=[[{'type':'scene'}]*cols for _ in range(nrows)],subplot_titles=stations);refs=[];labels=[];windows=[];errors=[]
 for panel,cf in enumerate(cfg['reference_configs']):
  rc=p.read_configuration(p.path(cf));station=rc['reference_station'];folder=rc['_paths']['station_poses_directory'];cal=rc['_paths']['handeye_directory'];result=p.load(cal/'extrinsics_all_runs.json')['results'];rep=p.load(cal/'repeatability_pipeline.json')['tracker_fixed_all_runs'];row=dict(station=station,run_count=len(result),used_frames=sum(r['used_keyframe_count'] for r in result),missing_frames=sum(len(r['missing_keyframe_numbers']) for r in result),position_rms_mm=rep['position_rms_about_mean_mm'],rotation_rms_deg=rep['rotation_rms_about_mean_deg'],report=str(cal/'index_pipeline.html'),station_data_directory=str(folder),T_tracker_camera_mean=rep['T_mean']);refs.append(row)
  for ri,run in enumerate(runs):
   d=load_run(folder,run)
   for tr in p.station.run_traces(d,qualitative.Dark24[ri%24],True,False):tr.showlegend=panel==0 and len(labels)%4==0;labels.append(run);fig.add_trace(tr,row=panel//cols+1,col=panel%cols+1)
   with np.load(folder/run/'trajectory.npz') as z:T=z['T_station_tracker'];v=z['valid'];idx=z['sample_index'];t=z['time_relative_s']
   for key in p.load(folder/run/'keyframes.json'):
    w=dict(frame=station,run=run,keyframe=key['keyframe'],status=key['status'],source_sample_index_range=key['source_sample_index_range'],sample_indices=[],time_relative_s=[],positions_mm=[])
    if key['status']=='ok':
     lo,hi=key['source_sample_index_range'];take=v&(idx>=lo)&(idx<=hi);points=T[take,:3,3]*1000;assert int(take.sum())==key['sample_count'];assert np.allclose(points.mean(0),np.array(key['T_station_tracker'])[:3,3]*1000,atol=1e-9);w.update(sample_indices=idx[take].tolist(),time_relative_s=t[take].tolist(),positions_mm=points.tolist(),**cov(points))
    else:w.update(cov([]))
    windows.append(w)
   ex=p.load(cal/run/'extrinsics.json');c=ex['stationary_board_closure'];loo=ex['leave_one_keyframe_out'];errors.append(dict(station=station,run=run,used_frames=ex['used_keyframe_count'],missing_frames=ex['missing_keyframe_numbers'],closure_translation_p95_mm=c['translation_p95_mm'],closure_rotation_p95_deg=c['rotation_p95_deg'],loo_translation_p95_mm=loo['translation_p95_mm'],loo_rotation_p95_deg=loo['rotation_p95_deg']))
 for run in runs:
  with np.load(cfg['_paths']['station_poses_directory'].parent/'tracker_world'/run/'trajectory.npz') as z:
   idx=z['sample_index'];t=z['time_relative_s']
   for frame in ['raw','standing']:
    T=z['T_'+frame+'_tracker'];v=z[frame+'_valid']
    for key in p.load(cfg['_paths']['station_poses_directory']/run/'keyframes.json'):
     w=dict(frame=frame,run=run,keyframe=key['keyframe'],status=key['status'],source_sample_index_range=key['source_sample_index_range'],sample_indices=[],time_relative_s=[],positions_mm=[])
     if key['status']=='ok':lo,hi=key['source_sample_index_range'];take=v&(idx>=lo)&(idx<=hi);points=T[take,:3,3]*1000;w.update(sample_indices=idx[take].tolist(),time_relative_s=t[take].tolist(),positions_mm=points.tolist(),**cov(points))
     else:w.update(cov([]))
     windows.append(w)
 p.save(base/'keyframe_samples.json',dict(window_definition='Original freshly extracted middle-time windows intersected with native/reference joint validity; no interpolation',rows=windows));p.save(refout/'results.json',dict(primary_reference=cfg['reference_station'],stations=refs,independent_references_not_averaged=True))
 fig.update_layout(height=700*nrows,legend=dict(groupclick='togglegroup'),title=f"{cfg['camera_id']} · {cfg['source_batch']} · 各基站参考tracker完整轨迹",updatemenus=[dict(buttons=[dict(label='全部轮次',method='restyle',args=[dict(visible=True)])]+[dict(label=run,method='restyle',args=[dict(visible=[x==run for x in labels])]) for run in runs],x=0,y=1.08)])
 for i in range(len(stations)):fig.update_layout(**{('scene' if i==0 else 'scene'+str(i+1)):dict(aspectmode='data',xaxis_title='Station X mm',yaxis_title='Station Y mm',zaxis_title='Station Z mm')})
 intro='<h1>3．Tracker相对各基站的完整轨迹</h1><p>H(t)=inverse(T_raw_station(t))@T_raw_tracker(t)，逐样本完整变换，不是只减位置。实线为全部有效采样，编号点为各停留中段均值；含起始/返回，缺失断线。各窗分别是对应站本体坐标系，不能直接混用坐标。</p><a href="../reviewed_analysis/index.html">返回7项总览</a>'
 (refout/'tracker_stations.html').write_text(fig.to_html(include_plotlyjs='../assets/plotly.min.js').replace('<body>','<body><style>'+STYLE+'</style>'+intro,1))
 diag=base/'diagnostics';diag.mkdir(exist_ok=True);p.save(diag/'error_statistics.json',errors);p.write_csv(diag/'error_statistics.csv',csvrows(errors));ef=make_subplots(rows=2,cols=2,subplot_titles=['板闭合平移P95 / mm','留一平移P95 / mm','板闭合旋转P95 / degree','留一旋转P95 / degree'])
 for station in stations:
  rr=[r for r in errors if r['station']==station]
  for row,col,k in [(1,1,'closure_translation_p95_mm'),(1,2,'loo_translation_p95_mm'),(2,1,'closure_rotation_p95_deg'),(2,2,'loo_rotation_p95_deg')]:ef.add_trace(go.Scatter(x=runs,y=[r[k] for r in rr],mode='lines+markers',name=station,legendgroup=station,showlegend=row==col==1),row=row,col=col)
 ef.update_layout(height=800);(diag/'handeye_errors.html').write_text(ef.to_html(include_plotlyjs='../assets/plotly.min.js').replace('<body>','<body><a href="../reviewed_analysis/index.html">返回7项总览</a><p>板闭合为拟合内残差；留一误差来自删去该帧重新拟合后的检查。横轴轮次，P95只统计该轮有效帧。两者不等于真值误差。</p>',1))
 hf=make_subplots(rows=2,cols=1,subplot_titles=['主参考站逐关键帧板闭合 / mm','主参考站逐关键帧留一 / mm']);z1=[];z2=[]
 for run in runs:
  ex=p.load(cfg['_paths']['handeye_directory']/run/'extrinsics.json');a=[None]*cfg['expected_keyframes'];b=a.copy()
  for k,v in zip(ex['used_keyframe_numbers'],ex['stationary_board_closure']['per_keyframe_translation_mm']):a[k-1]=v
  for e in ex['leave_one_keyframe_out']['per_keyframe']:
   if e.get('translation_mm') is not None:b[e['held_out_keyframe']-1]=e['translation_mm']
  z1.append(a);z2.append(b)
 for row,z in [(1,z1),(2,z2)]:hf.add_trace(go.Heatmap(z=z,x=list(range(1,cfg['expected_keyframes']+1)),y=runs,colorscale='YlOrRd',hoverongaps=False),row=row,col=1)
 hf.update_layout(height=800);(diag/'keyframe_error_heatmap.html').write_text(hf.to_html(include_plotlyjs='../assets/plotly.min.js'))
 subprocess.run([sys.executable,str(ROOT/'scripts/report_reviewed_batch.py'),'--config',str(file)],cwd=ROOT,check=True)
 # Preserve original overview as details; make the seven-section dashboard the main camera/date/group entry.
 shutil.copy2(base/'index.html',base/'pipeline_details.html');(base/'index.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=reviewed_analysis/index.html"><a href="reviewed_analysis/index.html">打开本批7项分析</a> · <a href="pipeline_details.html">原主版本逐轮细节</a>')
 from explain_html_reports import annotate_file
 for html in base.rglob('*.html'):annotate_file(html)
 from add_tracker_keyframe_axes import apply_config
 apply_config(file)
 p.save(base/'unified_report_verification.json',dict(status='passed',reference_count=len(stations),native_world_handeye_frames=['standing','raw'],standard_sections=7,jump_timeline_in_standard=False,run_count=len(runs),window_count=len(windows),source_hashes_unchanged=all(p.sha(Path(f))==h for f,h in source.items()),robot_comparison_available=bool(cfg.get('robot_sources')),config=str(file)))
 from add_tracker_playback import apply_config as apply_playback
 apply_playback(file)
 print('UNIFIED REPORT COMPLETE',base,flush=True)
if __name__=='__main__':main()
