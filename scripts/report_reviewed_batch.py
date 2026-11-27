#!/usr/bin/env python3
"""C5 report revision: explicit keypoint variability, own robot logs, board-relative camera."""
import json,itertools,shutil,re,argparse,subprocess,sys
from pathlib import Path
from html import escape
import numpy as np
from scipy.spatial.transform import Rotation as R
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import handeye_pipeline as p
from resolve_path import resolve_recorded_path
import calibrate_robot_tracker as robot
from complete_c5_batch_report import cov,csvrows,table,STYLE
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args();config=p.path(args.config);cfg=p.read_configuration(config)
BASE=cfg['_paths']['handeye_directory'].parent;OUT=BASE/'reviewed_analysis';OUT.mkdir(exist_ok=True)
refs=p.load(BASE/'station_comparison/results.json')['stations'];runs=[r.name for r in cfg['_runs']];hashes={str(config.relative_to(ROOT)):p.sha(config)}
for ref in refs:
 ref['report']=str(resolve_recorded_path(ref['report']))
 ref['station_data_directory']=str(resolve_recorded_path(ref['station_data_directory']))
board_note=('用户确认本组各轮间标定板保持固定；跨轮位置重复性仍包含机械臂重复定位与PnP波动，不等于绝对精度。' if cfg.get('board_fixed_across_runs') else '本组轮间标定板是否移动未建立；本页统计相机相对各轮标定板的位置分布，不把它当作孤立定位噪声或绝对精度。')
board_note=cfg.get('board_distribution_note') or board_note
def load(file):hashes[str(file.relative_to(ROOT))]=p.sha(file);return p.load(file)
def savefig(fig,name,intro):
 fig.update_layout(template='plotly_white');(OUT/name).write_text(fig.to_html(include_plotlyjs='../assets/plotly.min.js').replace('<body>','<body><style>'+STYLE+'</style><p><a href="index.html">返回修订总览</a></p>'+intro,1))
# 4: native window samples are exactly those used in the prior input; compare corresponding window means across runs.
w=load(BASE/'keyframe_samples.json')['rows'];key_stats=[];keyfig=make_subplots(rows=2,cols=1,subplot_titles=['跨轮：每个关键点的三维标准差 / mm','轮内：每个关键点去各轮均值后合并标准差 / mm'])
for frame in [cfg['reference_station'],'raw','standing']+[r['station'] for r in refs if r['station']!=cfg['reference_station']]:
 cross=[];within=[]
 for k in range(1,cfg['expected_keyframes']+1):
  rr=[r for r in w if r['frame']==frame and r['keyframe']==k and r['n']>0]
  if not rr:
   key_stats.append(dict(frame=frame,keyframe=k,valid_runs=[],missing_runs=runs,kind='cross_run_window_means',**cov([])))
   key_stats.append(dict(frame=frame,keyframe=k,kind='within_runs_pooled',degrees_of_freedom=0,**cov([])));cross.append(None);within.append(None);continue
  points=np.array([r['mean_mm'] for r in rr]);c=cov(points);centered=np.concatenate([np.array(r['positions_mm'])-r['mean_mm'] for r in rr]);dof=sum(r['n']-1 for r in rr);C=centered.T@centered/dof
  item=dict(frame=frame,keyframe=k,valid_runs=[r['run'] for r in rr],missing_runs=[run for run in runs if run not in [r['run'] for r in rr]],kind='cross_run_window_means',**c);key_stats.append(item)
  key_stats.append(dict(frame=frame,keyframe=k,kind='within_runs_pooled',n=len(centered),degrees_of_freedom=dof,mean_mm=None,covariance_mm2=C.tolist(),variance_xyz_mm2=np.diag(C).tolist(),std_xyz_mm=np.sqrt(np.diag(C)).tolist(),spatial_std_mm=float(np.sqrt(np.trace(C)))))
  cross.append(c['spatial_std_mm']);within.append(float(np.sqrt(np.trace(C))))
 keyfig.add_trace(go.Scatter(x=list(range(1,cfg['expected_keyframes']+1)),y=cross,name=frame,mode='lines+markers',legendgroup=frame),row=1,col=1);keyfig.add_trace(go.Scatter(x=list(range(1,cfg['expected_keyframes']+1)),y=within,name=frame,mode='lines+markers',legendgroup=frame,showlegend=False),row=2,col=1)
for i,tr in enumerate(keyfig.data):
 cross_rows=[s for s in key_stats if s['frame']==tr.name and s['kind']=='cross_run_window_means']
 selected=[s for s in key_stats if s['frame']==tr.name and s['kind']==('cross_run_window_means' if i%2==0 else 'within_runs_pooled')]
 tr.customdata=[[len(c['valid_runs']),s['n']] for c,s in zip(cross_rows,selected)]
 tr.hovertemplate='关键点编号=%{x}<br>三维标准差=%{y:.4f} mm<br>有效轮数=%{customdata[0]}<br>统计样本数=%{customdata[1]}<extra>%{fullData.name}</extra>'
keyfig.update_xaxes(title_text=f'关键点编号（每轮1–{cfg["expected_keyframes"]}号，不是轮次）',tickmode='linear',dtick=1)
keyfig.update_yaxes(title_text='三维标准差 / mm')
keyfig.update_layout(title='关键点编号与轮次数分开：同编号跨轮统计',height=950,margin=dict(t=100))
from plot_report_style import keypoint_std_legends
keypoint_std_legends(keyfig)
p.save(OUT/'tracker_keypoint_statistics.json',dict(definition='Same-number original midpoint-window means, in native standing/raw or each station body; no alignment of runs',rows=key_stats));p.write_csv(OUT/'tracker_keypoint_statistics.csv',csvrows(key_stats));keyfig.update_layout(height=1000);savefig(keyfig,'tracker_keypoint_std.html',f'<h1>4．关键点波动与标准差</h1><p><b>本组各轮、每轮{cfg["expected_keyframes"]}个关键点；横轴1–{cfg["expected_keyframes"]}是关键点编号，不是轮次。悬停可看有效轮数。</b></p><p>上图：同号关键点每轮只有一个中段均值，分母有效轮数−1；下图：先减去各轮本窗口均值，再按Σ(n−1)合并。两者含义不同。方差mm²、标准差mm，σ3D=√(varX+varY+varZ)。</p><a href="tracker_keypoint_scatter.html">逐关键点跨轮散点与三轴标准差</a> · <a href="tracker_keypoint_statistics.csv">数据表</a>')
# Per-key scatter uses all corresponding run means with optional centering.
def selector_page(filename,title,records,keys,description):
 payload=json.dumps(records,ensure_ascii=False,allow_nan=False).replace('<','\\u003c');controls=''.join('<label>'+key+'<select id="'+key+'"></select></label>' for key in keys)
 body='<h1>'+title+'</h1><p><a href="index.html">返回修订总览</a></p><p>'+description+'</p>'+controls+'<label><input id="center" type="checkbox" checked>减去本组均值（放大分布）</label><div id="info"></div><div class="plots"><div id="plot" class="plot"></div><div id="bar" class="plot"></div></div>'
 js='''const records=DATA,keys=KEYS;const el=x=>document.getElementById(x);for(const key of keys){for(const value of [...new Set(records.map(r=>r[key]))].sort((a,b)=>typeof a==='number'?a-b:String(a).localeCompare(String(b))))el(key).add(new Option(value,value));el(key).onchange=draw;}el('center').onchange=draw;function draw(){const r=records.find(r=>keys.every(k=>String(r[k])===el(k).value));const mu=r.mean_mm||[0,0,0],origin=el('center').checked?mu:[0,0,0],q=r.positions_mm.map(p=>p.map((x,i)=>x-origin[i]));el('info').textContent='有效轮数='+r.n+'；有效轮次='+r.runs+'；方差XYZ(mm²)='+r.variance_xyz_mm2+'；标准差XYZ(mm)='+r.std_xyz_mm+'；三维标准差(mm)='+r.spatial_std_mm;Plotly.react('plot',[{type:'scatter3d',x:q.map(p=>p[0]),y:q.map(p=>p[1]),z:q.map(p=>p[2]),text:r.runs,mode:'markers+text',marker:{size:5},hovertemplate:'轮次 %{text}<br>%{x:.5f}, %{y:.5f}, %{z:.5f} mm<extra></extra>'}],{scene:{aspectmode:'data',xaxis:{title:'X mm'},yaxis:{title:'Y mm'},zaxis:{title:'Z mm'}}});Plotly.react('bar',[{type:'bar',x:['σX','σY','σZ','σ3D'],y:[...(r.std_xyz_mm||[]),r.spatial_std_mm]}],{yaxis:{title:'标准差 mm'}});}draw();'''.replace('DATA',payload).replace('KEYS',json.dumps(keys))
 (OUT/filename).write_text('<!doctype html><meta charset="utf-8"><style>'+STYLE+'</style><script src="../assets/plotly.min.js"></script>'+body+'<script>'+js+'</script>')
scatter=[]
for st in key_stats:
 if st['kind']!='cross_run_window_means':continue
 rr=[r for r in w if r['frame']==st['frame'] and r['keyframe']==st['keyframe'] and r['n']>0];scatter.append(dict(**st,runs=[r['run'] for r in rr],positions_mm=[r['mean_mm'] for r in rr]))
selector_page('tracker_keypoint_scatter.html','4．同号关键点跨轮中段均值散点',scatter,['frame','keyframe'],'每个点是一轮的实际中段采样均值；不把窗口内几十个采样当作几十轮独立重复实验。可关闭去均值查看原坐标。')
# 7: native PnP board<-camera, not H X and not extrinsic tracker<-camera.
camera_rows=[];camera_points=[]
camera_runs=runs;camera_quality_note=''
camera_quality_file=BASE.parent/'camera_pose_quality.json'
if cfg.get('pipeline_type')=='ego_stereo_eye' and camera_quality_file.exists():
 quality=load(camera_quality_file);camera_runs=quality['run_ids']
 camera_quality_note='本页仅使用正式轮次'+str(camera_runs)+'、且通过角点覆盖和跨轮2mm门限的相机输入；筛选前标准差、被拒绝/不可评估编号见<a href="../../camera_pose_quality.html">相机输入门限报告</a>。筛选后较小的波动受到门限选择影响，不能当作独立真值精度验证。'
for run in camera_runs:
 d=load(cfg['_paths']['camera_poses_directory']/run/'camera_poses.json')
 for cp in d['poses']:
  if cp['keyframe']<=0:continue
  if cp['status']!='ok':continue
  T=np.array(cp['T_camera_board']);inv=np.linalg.inv(T);assert np.allclose(inv,cp['T_board_camera'],atol=1e-9)
  camera_points.append(dict(run=run,keyframe=cp['keyframe'],T_board_camera=inv.tolist(),position_mm=(inv[:3,3]*1000).tolist(),reprojection_rms_px=cp['reprojection_rms_px']))
for k in range(1,cfg['expected_keyframes']+1):
 rr=[r for r in camera_points if r['keyframe']==k];camera_rows.append(dict(keyframe=k,runs=[r['run'] for r in rr],positions_mm=[r['position_mm'] for r in rr],**cov([r['position_mm'] for r in rr])))
p.save(OUT/'camera_board_statistics.json',dict(definition='T_board_camera=inverse(T_camera_board_PnP); each coordinate is expressed in its own run board body',board_movement_between_runs=board_note,run_ids=camera_runs,camera_quality_note=camera_quality_note,rows=camera_rows,poses=camera_points));p.write_csv(OUT/'camera_board_variance.csv',csvrows(camera_rows));selector_page('camera_board_scatter.html','7．相机相对标定板：同号关键帧跨轮分布',camera_rows,['keyframe'],'直接使用每帧PnP的逆变换，不调用tracker外参。'+board_note+camera_quality_note)
# 5: each C5 run has its own actual robot feedback, use successful hold sequence and central 0.5 s.
robot_data={};robot_records=[];robot_solutions=[];comparison=[];registrations=[]
robot_skip_reason = escape(cfg.get('robot_skip_reason') or '未提供本批各轮机械臂记录')
if cfg.get('robot_sources'):
 robot_data={};robot_records=[]
 for run in runs:
  file=ROOT/cfg['robot_sources'][run];hashes[str(file.relative_to(ROOT))]=p.sha(file);events=[json.loads(l) for l in file.open()];samples=[e for e in events if e['kind']=='pose'];assert all(e['source']=='fairino_native' and not e['simulated'] for e in samples);assert all(np.allclose(e['tcp_offset'],0) for e in samples);assert any(e.get('details',{}).get('execution_plan',{}).get('SI_to_controller')=='m/rotvec-rad -> mm/fixed-XYZ-Euler-deg' for e in events)
  t=np.array([e['elapsed_s'] for e in samples]);v=np.array([e['tcp_pose'] for e in samples]);E=np.tile(np.eye(4),(len(t),1,1));E[:,:3,3]=v[:,:3];E[:,:3,:3]=R.from_rotvec(v[:,3:]).as_matrix();starts={e['details']['step']:e for e in events if e.get('message')=='轨迹指令进入'};ends={e['details']['step']:e for e in events if e.get('message')=='轨迹指令执行完成'}
  result=load(file.parent/'trajectory_result.json');moves=[e for e in result['step_evidence'] if e['payload']['kind']=='move' and e['state']=='success'];holds=[];records=[]
  for move in moves[:-1]:
   step=move['step']+1;assert starts[step]['details']['payload']['kind']=='delay';a=starts[step]['elapsed_s'];b=ends[step]['elapsed_s'];mid=(a+b)/2
   margin=min(.2,(b-a)/4)
   half_window=cfg.get('extraction',{}).get('tracker_mean_half_window_seconds',.25)
   mask=(t>=max(a+margin,mid-half_window))&(t<=min(b-margin,mid+half_window))
   p.require(mask.sum()>5, f'{run}: mechanical arm pause {step} has too few valid midpoint samples')
   H=robot.math.mean_pose(E[mask]);holds.append(H);records.append(dict(point=move['payload']['name'],robot_step=move['step'],delay_start_s=a,delay_end_s=b,sample_count=int(mask.sum()),source_indices=np.flatnonzero(mask).tolist(),T_base_end=H.tolist()))
  assert len(holds[1:])==cfg['expected_keyframes'];robot_data[run]=(E,np.array(holds[1:]),t);robot_records.append(dict(run=run,robot_source=str(file.relative_to(ROOT)),interior_holds=records[1:],initial_hold=records[0],skipped_steps=[s['step'] for s in result['step_evidence'] if s['state']!='success']))
 robot_solutions=[];comparison=[];registrations=[];rfig=make_subplots(rows=(len(refs)+1)//2,cols=2,specs=[[{'type':'scene'}]*2]*((len(refs)+1)//2),subplot_titles=[r['station'] for r in refs]);colours=['#377eb8','#e41a1c','#4daf4a','#984ea3','#ff7f00','#a65628','#f781bf','#999999','#00bcd4','#616161']
 for si,ref in enumerate(refs):
  station=ref['station'];folder=Path(ref['station_data_directory']);sol=[];pairs=[];keystore={}
  for run in runs:
   keys=load(folder/run/'keyframes.json');keystore[run]=keys;ok=[k for k in keys if k['status']=='ok'];numbers=[k['keyframe'] for k in ok];H=np.array([k['T_station_tracker'] for k in ok]);E=robot_data[run][1][np.array(numbers)-1];C=np.linalg.inv(H);X,diag=robot.math.solve(E,C);cv=robot.math.cv_solution(E,C,__import__('cv2').CALIB_HAND_EYE_PARK);diff=robot.math.difference(X,cv);assert diff['translation_mm']<1e-5 if 'translation_mm' in diff else True
   sol.append(X);pairs.append((run,numbers,E,H));robot_solutions.append(dict(station=station,run=run,valid_keyframes=numbers,missing_keyframes=[k['keyframe'] for k in keys if k['status']!='ok'],T_end_tracker=X.tolist(),conditioning=diag,opencv_check=diff))
  meanX=robot.math.mean_pose(np.array(sol));pred=np.concatenate([(E@meanX)[:,:3,3] for _,_,E,H in pairs]);observed=np.concatenate([H[:,:3,3] for _,_,E,H in pairs]);Q=robot.rigid(pred,observed);matched=pred@Q[:3,:3].T+Q[:3,3];metric=robot.error(matched,observed);registrations.append(dict(station=station,T_end_tracker_mean=meanX.tolist(),T_station_base_registration=Q.tolist(),keypoint_in_sample_position_error=metric,registration_scope='One rigid position-only equal-keypoint least squares across all valid run/keyframe pairs; no scale, no per-run registration',mean_method=f'Arithmetic translation and SO(3) rotation mean of {len(sol)} per-run end-tracker handeye solutions'))
  for ri,(run,numbers,E,H) in enumerate(pairs):
   prediction=Q@(E@meanX);error=robot.error(prediction[:,:3,3],H[:,:3,3]);comparison.append(dict(station=station,run=run,keyframes=numbers,predicted_keypoint_positions_mm=(prediction[:,:3,3]*1000).tolist(),observed_midpoint_positions_mm=(H[:,:3,3]*1000).tolist(),**error))
   f=folder/run/'trajectory.npz';hashes[str(f.relative_to(ROOT))]=p.sha(f)
   with np.load(f) as z:curve=robot.plot_curve(z['time_relative_s'],z['T_station_tracker'],z['valid'],.1)
   fullrobot=Q@(robot_data[run][0]@meanX);rt=robot_data[run][2];rp=robot.plot_curve(rt,fullrobot,np.ones(len(rt),bool),.1);row=si//2+1;col=si%2+1
   for xyz,name,dash,width in [(curve,run+' tracker@station','solid',3),(rp,run+' robot×平均外参','dot',1)]:rfig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='lines',line=dict(color=colours[ri],dash=dash,width=width),name=name,legendgroup=run,showlegend=si==0),row=row,col=col)
   for xyz,symbol,name in [(prediction[:,:3,3]*1000,'diamond','robot'),(H[:,:3,3]*1000,'circle','tracker')]:rfig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',marker=dict(color=colours[ri],symbol=symbol,size=3),text=numbers,name=run+' '+name,legendgroup=run,showlegend=False,hovertemplate=run+' '+name+' · key %{text}<br>%{x:.3f}, %{y:.3f}, %{z:.3f} mm<extra></extra>'),row=row,col=col)
  for scene in (['scene']+['scene'+str(i) for i in range(2,len(refs)+1)]):rfig.update_layout(**{scene:dict(aspectmode='data',xaxis_title='X mm',yaxis_title='Y mm',zaxis_title='Z mm')})
 indices=list(range(len(rfig.data)));rfig.update_layout(height=1100,title='5．机械臂平均手眼外参预测 vs tracker相对各站轨迹',updatemenus=[dict(buttons=[dict(label='全部轮次',method='restyle',args=[dict(visible=True)])]+[dict(label=run,method='restyle',args=[dict(visible=[j%(len(runs)*4)//4==i for j in indices])]) for i,run in enumerate(runs)],x=0,y=1.12)])
 p.save(OUT/'robot_tracker_results.json',dict(convention='X=T_end_tracker; robot prediction in base E(t)X_mean; registered Q E(t)X_mean in station; observed H=inv(S_raw)G_raw',per_run=robot_solutions,mean_and_registration=registrations,keypoint_comparison=comparison,robot_holds=robot_records,time_note='3D spatial comparison uses same-number executed holds; independent clocks not assumed synchronized; full robot and tracker curves retain their native samples',warning='Registration and handeye use same keypoints; errors are fitted consistency, not held-out accuracy'))
 p.write_csv(OUT/'robot_tracker_errors.csv',csvrows(comparison));savefig(rfig,'robot_tracker_comparison.html','<p>虚线：每轮机械臂实际反馈×本组各轮平均末端—tracker外参；实线：tracker相对物理固定站的逐时刻轨迹。菱形/圆形为同号关键点。每个参考站只做一次汇集本组各轮有效关键点的整体刚体最小二乘匹配，无缩放、无逐轮配准。</p><p>Tracker关键点取原中段时间窗口均值；机械臂取实际停留中段，窗口受本批平均时长设置和停留边界约束。对比是空间轨迹，不假设硬件时间同步。误差使用了参与拟合的数据，不是独立精度。</p><a href="robot_tracker_errors.csv">误差表</a> · <a href="robot_tracker_results.json">逐轮求解、本组各轮平均、配准矩阵和采样来源</a>'+table(['基站','有效关键点','匹配后RMS mm','P95 mm'],[[r['station'],r['keypoint_in_sample_position_error']['count'],f"{r['keypoint_in_sample_position_error']['rms_mm']:.4f}",f"{r['keypoint_in_sample_position_error']['p95_mm']:.4f}"] for r in registrations]))
else:
 (OUT/'robot_tracker_comparison.html').write_text(f'<!doctype html><meta charset="utf-8"><h1>5．机械臂对照已跳过</h1><p>{robot_skip_reason}。</p><a href="index.html">返回其余6项分析</a>', encoding='utf-8')
# Dedicated section 6: sensor extrinsic and residuals, distinct from board-relative camera positions.
if not (BASE/'handeye_world/results.json').exists():
 subprocess.run([sys.executable,str(ROOT/'scripts/calibrate_handeye_world.py'),'--config',str(config)],cwd=ROOT,check=True)
world=load(BASE/'handeye_world/results.json')['frames']
reference_errors=[]
for name,folder in [(ref['station'],Path(ref['report']).parent) for ref in refs]+[(ref['reference_frame'].title(),BASE/'handeye_world'/ref['reference_frame']) for ref in world]:
 for run in runs:
  ex=load(folder/run/'extrinsics.json')
  reference_errors.append(dict(reference=name,run=run,status=ex.get('status','ok'),used_frames=ex['used_keyframe_count'],missing_frames=';'.join(map(str,ex['missing_keyframe_numbers'])),
   **{label+'_'+key:ex.get(block,{}).get(key) for label,block in [('closure','stationary_board_closure'),('loo','leave_one_keyframe_out')] for key in ['translation_p95_mm','rotation_p95_deg']}))
combined=make_subplots(rows=2,cols=2,subplot_titles=['全部输入：板闭合平移P95 / mm','全部输入：留一平移P95 / mm','全部输入：板闭合旋转P95 / °','全部输入：留一旋转P95 / °'])
for i,name in enumerate(dict.fromkeys(r['reference'] for r in reference_errors)):
 rr=[r for r in reference_errors if r['reference']==name]
 for row,col,key in [(1,1,'closure_translation_p95_mm'),(1,2,'loo_translation_p95_mm'),(2,1,'closure_rotation_p95_deg'),(2,2,'loo_rotation_p95_deg')]:
  combined.add_trace(go.Scatter(x=[r['run'] for r in rr],y=[r[key] for r in rr],mode='lines+markers',connectgaps=False,name=name,legendgroup=name,showlegend=row==col==1,line=dict(color=['#0072b2','#e69f00','#009e73','#cc79a7','#56b4e9','#d55e00'][i%6])),row=row,col=col)
combined.update_layout(height=900,legend=dict(groupclick='togglegroup'));combined.update_xaxes(title_text='轮次')
p.write_csv(OUT/'handeye_reference_errors.csv',reference_errors)
savefig(combined,'handeye_reference_errors.html','<h1>6．各站＋Standing＋Raw：逐轮误差对照</h1><p>每条线是一种Tracker输入参考；同色跨4个子图保持一致，图例可整组开关。横轴轮次，每点取本轮有效关键帧误差P95（95%分位，线性插值），平移mm、旋转°。板闭合对比G_i X C_i与本轮平均板位姿；留一去掉该帧重新求解后评估留出帧。全部输出均为相机→Tracker，不同参考按各自有效样本；缺失/失败留空，实际帧数见表。均为拟合一致性或留一检查，不是外部真值误差。</p><a href="handeye_camera.html">返回手眼结果</a> · <a href="handeye_reference_errors.csv">全部参考误差数据表</a>')
handeye=f'<h1>6．Tracker—camera手眼标定及误差</h1><p><a href="index.html">返回修订总览</a></p><p>{cfg["camera_id"]} · {cfg["source_batch"]} · {cfg["group"]}；{len(runs)}轮（{", ".join(runs)}），每轮原定{cfg["expected_keyframes"]}个中途关键帧，不含S/E。分别使用各基站参考、原生Standing和原生Raw的Tracker位姿独立求解。</p><p>所有输出统一为X=T_tracker_camera，即相机→Tracker；表中“输入参考系”指Tracker轨迹的表达，不改变输出外参的两个传感器坐标系。相机PnP、关键帧及原中段窗口共用；每种表达按自身有效样本求均值，实际帧数/缺失数见表和逐轮来源。标定板只需本轮内固定。</p>'
comparison=[[ref['station']+'本体',f"{ref['used_frames']} / {ref['missing_frames']}",f"{ref['position_rms_mm']:.4f}",f"{ref['rotation_rms_deg']:.4f}",f'<a href="../{Path(ref["report"]).parent.relative_to(BASE)}/tracker_fixed_pipeline.html">相对位姿图</a>',f'<a href="../{Path(ref["report"]).parent.relative_to(BASE)}/camera_fixed_pipeline.html">相对位姿图</a>',f'<a href="../{Path(ref["report"]).relative_to(BASE)}">结果与误差</a>'] for ref in refs]
for ref in world:
 frame=ref['reference_frame'];rep=ref['repeatability'];fmt=lambda key:f'{rep[key]:.4f}' if rep else '未解出'
 comparison.append(['原生'+frame.title(),f"{ref['used_frames']} / {ref['missing_frames']}",fmt('position_rms_about_mean_mm'),fmt('rotation_rms_about_mean_deg'),f'<a href="../handeye_world/{frame}/tracker_fixed.html">相对位姿图</a>',f'<a href="../handeye_world/{frame}/camera_fixed.html">相对位姿图</a>',f'<a href="../handeye_world/{frame}/index.html">逐轮外参/诊断</a>'])
handeye+=table(['输入参考系','有效帧 / 缺失帧（全轮合计）','外参位置RMS mm','外参旋转RMS °','固定Tracker看相机','固定相机看Tracker','逐轮矩阵/诊断'],comparison)
handeye+='<p><a href="handeye_reference_errors.html"><b>各站＋Standing＋Raw：同图比较逐轮闭合/留一误差</b></a> · <a href="handeye_reference_errors.csv">全部输入误差表</a></p>'
handeye+='<p>站参考：逐样本H(t)=inverse(T_raw_station(t))@T_raw_tracker(t)，再对共同有效中段样本平均。Standing/Raw：直接对对应原生T_world_tracker的中段有效样本平均，不使用station位姿。平移取算术均值、旋转取SO(3)均值；每轮Park旋转SVD＋平移最小二乘，N个有效帧使用N(N−1)/2组相关运动约束。</p><p>位置RMS=√(Σ||t_r−t_mean||²/R)，旋转RMS为各轮旋转到SO(3)均值的最短角均方根，分母R为成功求解轮数；失败轮单列保留、不自动删异常。RMS反映外参重复性，不是绝对精度。Standing/Raw固定换系理论上会抵消；结果接近不能证明内部世界坐标完全稳定。</p>'
handeye+='<h2>Standing / Raw误差及波动</h2><p><a href="../handeye_world/errors.html">两系逐轮闭合与留一P95</a> · <a href="../handeye_world/repeatability.html">两系外参跨轮波动图</a> · <a href="../handeye_world/standing/keyframe_errors.html">Standing逐帧误差热图</a> · <a href="../handeye_world/raw/keyframe_errors.html">Raw逐帧误差热图</a> · <a href="../handeye_world/error_statistics.csv">误差数据表</a> · <a href="../handeye_world/verification.json">来源和代码哈希、OpenCV核验</a></p><p>各输入的板闭合均计算Y_i=G_i X C_i，与本轮平均板位姿比较；站参考时G_i=H_i。留一逐帧删去后重新求解，再评估留出帧。平移mm、旋转°，P95取本轮有效误差的95%分位数。缺失留空，失败单列，不自动换站、不插值。</p><h2>各站参考误差与相机观测检查</h2>'
handeye+='<p><a href="../diagnostics/handeye_errors.html">各站闭合/留一平移与旋转误差图</a> · <a href="../diagnostics/keyframe_error_heatmap.html">主参考A逐帧误差热图</a> · <a href="../diagnostics/error_statistics.csv">误差数据表</a></p><p>板闭合：H_i X C_i在本轮应恒定。留一：删去该帧重新标定再评估该帧。两个指标均不等于真值误差。PnP图像与角点重投影见逐轮报告。</p>'+table(['轮次','相机矫正/角点/同步/重投影'],[[run,f'<a href="../runs/{run}/index.html">第{run}轮原始报告</a>'] for run in runs])
(OUT/'handeye_camera.html').write_text('<!doctype html><meta charset="utf-8"><style>'+STYLE+'</style>'+handeye)
page=f'<h1>{cfg["camera_id"]} · {cfg["source_batch"]} · {cfg["group"]} · {len(runs)}轮：7项分析</h1><p>这里将不同物理量分开命名。原手眼标定结果保留；第4、5、7项新增独立统计。没有以“相机在tracker中”或“相机在station中”替代相机相对标定板的位置。</p>'
items=[('1．Standing下station位姿与tracker轨迹','../tracker_world_standing.html','各站位置/朝向、本组全部轮次完整tracker路径；含起始/返回，失效断线。'),('2．Raw下station位姿与tracker轨迹','../tracker_world_raw.html','直接读取raw；不减站、不配准。'),('3．Tracker相对各station的轨迹','../station_comparison/tracker_stations.html','同一时刻完整变换inverse(S_raw)@G_raw；各站分别展示。'),('4．上述各系关键点波动及标准差','tracker_keypoint_std.html',f'raw、standing、各站本体坐标共{len(refs)+2}种表达：同号关键点跨轮中段均值散点和方差，与窗口内抖动分开。'),('5．机械臂＋tracker标定平均后的轨迹对比','robot_tracker_comparison.html',('使用此前用户授权复用的同一份实际机械臂记录；' if cfg.get('robot_reuse_authorized') else '各轮使用配置所列本轮机械臂实际反馈；')+'各轮求末端—tracker外参后取均值；关键点只做一次整体刚体最小二乘匹配。'),('6．Tracker—camera手眼结果、误差和相对空间位姿','handeye_camera.html','各基站参考与原生Standing/Raw分别求解；全部外参、固定Tracker/相机空间图、跨轮波动、闭合/留一误差；不是第7项的板参考位置。'),('7．相机相对标定板的跨轮位置散点与方差','camera_board_scatter.html','直接对每帧PnP求逆：T_board_camera=inverse(T_camera_board)。每个关键帧编号一组本组各轮散点。')]
for title,link,desc in items:
 if title.startswith('5．') and not cfg.get('robot_sources'):title+='（本组跳过）';desc=robot_skip_reason+'。其余6项照常分析。'
 page+='<section><h2>'+title+'</h2><a href="'+link+'">打开可视化</a><p>'+desc+'</p></section>'
page+='<p>基站“静止”指物理固定，不表示冻结记录的站位姿。方差mm²、标准差mm，协方差分母有效轮数−1；</p><p>'+board_note+'</p><p><a href="tracker_keypoint_statistics.csv">第4项方差表</a> · <a href="camera_board_variance.csv">第7项方差表</a> · <a href="verification.json">来源与核验</a></p>'
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>'+STYLE+'</style>'+page)
assert all(p.sha(ROOT/f)==h for f,h in hashes.items());p.save(OUT/'verification.json',dict(status='passed',source_sha256=hashes,script_sha256=p.sha(Path(__file__)),robot_runs=len(robot_data),unique_robot_recordings=len(set(cfg.get('robot_sources',{}).values())),robot_handeye_solutions=len(robot_solutions),robot_keypoint_pair_count=sum(x['keypoint_in_sample_position_error']['count'] for x in registrations),keypoint_stat_rows=len(key_stats),camera_board_frames=len(camera_points),camera_board_stats=len(camera_rows),all_source_unchanged=True,board_between_runs_confirmation_pending=not cfg.get('board_fixed_across_runs',False),board_fixed_across_runs=cfg.get('board_fixed_across_runs',False)));shutil.copy2(Path(__file__),OUT/Path(__file__).name)
if cfg.get('robot_reuse_authorized'):
 note='<p><b>机械臂来源：本组明确复用同一份独立机械臂执行记录，未把它当作各轮独立测量；这是此前用户授权的C2第06–15轮对照。</b></p>'
 for name in ['index.html','robot_tracker_comparison.html']:
  f=OUT/name;f.write_text(note+f.read_text())
from explain_html_reports import annotate_file
for report_file in OUT.glob('*.html'):annotate_file(report_file)
from add_tracker_keyframe_axes import apply_config
apply_config(config,scope='reviewed')
print('DONE',OUT,flush=True)
