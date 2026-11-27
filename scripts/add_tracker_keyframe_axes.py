#!/usr/bin/env python3
"""Add tracker body axes to current interactive trajectories without changing plot data."""
import argparse
import base64
import gzip
import json
import os
import re
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import handeye_pipeline as p
import explain_html_reports as explanations

ROOT=p.PROJECT
START='<!-- tracker-keyframe-axes:v1:start -->'
END='<!-- tracker-keyframe-axes:v1:end -->'
PAT=re.compile(re.escape(START)+r'.*?'+re.escape(END),re.S)
GUIDE=('关键点处的短三轴为Tracker本体正向：红色+X_T、绿色+Y_T、蓝色+Z_T；默认轴长40 mm，可调。'
       '轴原点保持现有关键点位置，末端为p+L·R[:,j]；旋转来自该点对应静止窗口的SO(3)均值，'
       '基站参考直接使用已保存的T_station_tracker。Raw/Standing在各自原窗口平均旋转，'
       '不将基站轴或相机轴当作Tracker轴。缺失位姿不补造；S/E为额外检查姿态，不计入正式关键帧数。'
       '轴随轮次、图例同步显示，也可单独开关、选择关键点和显示轴端标签。机械臂对照中的预测轴'
       '表示预测的Tracker本体朝向，由既有机械臂位姿、平均末端—Tracker外参及配准矩阵计算。'
       '本显示保留既有输入和有效性规则，不重算手眼外参，也不将有轴标识视为精度保证。')


def array(v):
    if isinstance(v,dict) and 'bdata' in v:
        a=np.frombuffer(base64.b64decode(v['bdata']),dtype=np.dtype(v['dtype']))
        if 'shape' in v:a=a.reshape(tuple(map(int,v['shape'].replace(' ','').split(','))))
        return a
    return np.asarray(v)


class PoseBank:
    def __init__(self,file):
        self.file=p.path(file);self.cfg=p.read_configuration(self.file);self.base=self.cfg['_paths']['handeye_directory'].parent
        self.refs={self.cfg['reference_station']:self.cfg['_paths']['station_poses_directory']};self.cache={};self.sources={str(self.file.relative_to(ROOT)):p.sha(self.file)}
        for rc in self.cfg.get('reference_configs',[str(self.file)]):
            c=p.read_configuration(p.path(rc));self.refs[c['reference_station']]=c['_paths']['station_poses_directory']
        self.primary=self.cfg['reference_station'];self.robot=None

    def load(self,file):
        file=Path(file);self.sources[str(file.relative_to(ROOT))]=p.sha(file);return p.load(file)

    def poses(self,frame,run):
        key=(frame,run)
        if key in self.cache:return self.cache[key]
        poses={}
        if frame in self.refs:
            folder=self.refs[frame]/run
            for r in self.load(folder/'keyframes.json')+self.load(folder/'start_end.json'):
                if r['status']=='ok':poses[r['keyframe'] if r['keyframe'] else r['name']]=np.asarray(r['T_station_tracker'])
        elif frame in ['raw','standing']:
            folder=self.cfg['_paths']['station_poses_directory'].parent/'tracker_world'/run;file=folder/'trajectory.npz'
            self.sources[str(file.relative_to(ROOT))]=p.sha(file)
            with np.load(file) as z:T=z['T_'+frame+'_tracker'];v=z[frame+'_valid'];idx=z['sample_index']
            manifest=self.load(self.cfg['_paths']['keyframes_directory']/run/'manifest.json')
            for r in manifest['keyframes']+manifest['boundary_check']:
                if not r.get('tracker_pose'):continue
                avg=r['tracker_pose']['static_window_average'];take=v&(idx>=avg['first_source_sample_index'])&(idx<=avg['last_source_sample_index'])
                if not take.any():continue
                M=np.eye(4);M[:3,:3]=Rotation.from_matrix(T[take,:3,:3]).mean().as_matrix();M[:3,3]=T[take,:3,3].mean(0)
                poses[r['keyframe'] if r['keyframe'] else Path(r['image_file']).stem]=M
        else:raise ValueError(frame)
        self.cache[key]=poses;return poses

    def predicted(self,frame,run):
        if self.robot is None:self.robot=self.load(self.base/'reviewed_analysis/robot_tracker_results.json')
        hold=next(r for r in self.robot['robot_holds'] if r['run']==run)['interior_holds']
        ref=next(r for r in self.robot['mean_and_registration'] if r['station']==frame)
        Q=np.asarray(ref['T_station_base_registration']);X=np.asarray(ref['T_end_tracker_mean'])
        return {i+1:Q@np.asarray(r['T_base_end'])@X for i,r in enumerate(hold)}

    def tasks(self):
        tasks={}
        def add(file,scenes):
            if file.exists():tasks[file]=scenes
        scenes={'scene':self.primary}
        for name in ['tracker_trajectories_interactive.html','tracker_keyframes_interactive.html']:add(self.base/name,scenes)
        for run in self.cfg['_runs']:
            for name in ['tracker_trajectory_interactive.html','tracker_keyframes_interactive.html']:add(self.base/'runs'/run.name/name,scenes)
        add(self.base/'tracker_world_raw.html',{'scene':'raw'});add(self.base/'tracker_world_standing.html',{'scene':'standing'})
        add(self.base/'tracker_world_station_comparison.html',{'scene':'raw','scene2':'standing','scene3':self.primary})
        station_scenes={('scene' if i==0 else 'scene'+str(i+1)):s for i,s in enumerate(self.refs)}
        add(self.base/'station_comparison/tracker_stations.html',station_scenes)
        add(self.base/'reviewed_analysis/robot_tracker_comparison.html',station_scenes)
        for station,folder in self.refs.items():
            for file in folder.rglob('*.html'):
                if file.name in ['tracker_trajectories_interactive.html','tracker_keyframes_open_interactive.html','trajectory_interactive.html','keyframes_open_interactive.html']:
                    add(file,{'scene':station})
        return tasks


def key_group(trace,index,scenes,bank):
    if trace.get('type')!='scatter3d' or 'markers' not in trace.get('mode',''):return None
    name=trace.get('name','') or '';group=str(trace.get('legendgroup',''));text=trace.get('text')
    frame=scenes.get(trace.get('scene','scene'))
    if not frame:return None
    run=None
    for candidate in [group,name]:
        m=re.search(r'第\s*(\d+)\s*轮',candidate) or re.match(r'^(\d{1,2})(?:\s|关键|$)',candidate)
        if m:run=f'{int(m.group(1)):02d}';break
    if run not in {r.name for r in bank.cfg['_runs']}:return None
    if isinstance(text,list) and text and all(str(k).isdigit() for k in text):keys=[int(k) for k in text]
    elif 'start' in name or 'S起始' in name:keys=['start']
    elif 'end' in name or 'E结束' in name:keys=['end']
    else:return None
    predicted=bool(re.search(r'\brobot$',name))
    poses=bank.predicted(frame,run) if predicted else bank.poses(frame,run)
    xyz=np.column_stack([array(trace.get(k,[])).astype(float) for k in 'xyz']);assert len(xyz)==len(keys),(name,len(xyz),len(keys))
    rows=[];missing=[];error=0.0
    for k,point in zip(keys,xyz):
        if not np.isfinite(point).all():missing.append(k);continue
        if k not in poses:raise ValueError(f'{name}: visible point {k} has no source pose in {frame}')
        M=poses[k];delta=float(np.max(np.abs(point-M[:3,3]*1000)));error=max(error,delta)
        if delta>1e-6:raise ValueError(f'{name}: key {k} does not match {frame} source pose: {delta} mm')
        R=M[:3,:3];assert np.allclose(R.T@R,np.eye(3),atol=1e-8) and np.linalg.det(R)>0
        rows.append(dict(key=k,p=point.tolist(),R=R.tolist()))
    if not rows:return None
    return dict(source=index,scene=trace.get('scene','scene'),frame=frame,run=run,
        role='机械臂预测Tracker' if predicted else '观测Tracker',poses=rows,missing_keys=missing,max_position_source_difference_mm=error)


def decorate(file,scenes,bank):
    raw=file.read_text();clean=PAT.sub('',explanations.original(raw));plots=explanations.plots(clean);configs=[]
    for ident,traces,layout in plots:
        groups=[]
        for i,tr in enumerate(traces):
            group=key_group(tr,i,scenes,bank)
            if group:groups.append(group)
        if groups:configs.append(dict(figure=ident,groups=groups))
    if not configs:return None
    rel=str(file.relative_to(ROOT));backup=(ROOT/'.cache/tracker_keyframe_axes_before'/rel).with_suffix('.html.gz')
    if not backup.exists():backup.parent.mkdir(parents=True,exist_ok=True);backup.write_bytes(gzip.compress(raw.encode()))
    asset=os.path.relpath(ROOT/'assets/tracker_keyframe_axes.js',file.parent)
    block=START+'<aside id="tracker-keyframe-axes-guide" style="font:14px/1.8 system-ui;padding:12px;background:#f5f9ff">'+GUIDE+'</aside><script src="'+asset+'"></script>'
    for c in configs:
        ident='tracker-poses-'+c['figure'];payload=json.dumps(c,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
        block+='<script type="application/json" id="'+ident+'">'+payload+'</script><script>window.TrackerKeyframeAxes.install(JSON.parse(document.getElementById("'+ident+'").textContent));</script>'
    block+=END
    result=clean.replace('</body>',block+'</body>',1) if '</body>' in clean else clean+block
    # Appending the overlay leaves every original figure payload unchanged.
    assert explanations.plots(result)==plots
    assert PAT.sub('',result)==clean
    if result!=explanations.original(raw):file.write_text(result)
    entry=explanations.annotate_file(file)
    return dict(path=rel,figures=len(configs),source_trace_groups=sum(len(c['groups']) for c in configs),
        displayed_tracker_poses=sum(len(g['poses']) for c in configs for g in c['groups']),
        max_position_source_difference_mm=max(g['max_position_source_difference_mm'] for c in configs for g in c['groups']),
        original_plot_payloads_unchanged=True,backup=str(backup.relative_to(ROOT)),explanation=entry)


def apply_config(file,scope='all'):
    bank=PoseBank(file);records=[]
    for html,scenes in bank.tasks().items():
        if scope=='single_batch' and not (html.parent==bank.base and html.name in ['tracker_trajectories_interactive.html','tracker_keyframes_interactive.html'] or html.parent.parent==bank.base/'runs'):continue
        if scope=='world' and not (html.parent==bank.base and html.name.startswith('tracker_world_')):continue
        if scope=='reviewed' and html!=bank.base/'reviewed_analysis/robot_tracker_comparison.html':continue
        record=decorate(html,scenes,bank)
        if record:records.append(record)
    return records,bank.sources


def apply_station_views(cfg,out):
    """Decorate just-created station-stage views, before any report/world stages."""
    bank=PoseBank(cfg['_config_file']);bank.refs[cfg['reference_station']]=Path(out)/cfg['_subdir']
    for name in ['tracker_trajectories_interactive.html','tracker_keyframes_open_interactive.html']:
        file=Path(out)/name
        if file.exists():decorate(file,{'scene':cfg['reference_station']},bank)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',action='append');args=parser.parse_args()
    files=args.config or [b['config'] for b in p.analysis_batches()]
    records=[];sources={}
    for file in files:
        rr,ss=apply_config(file);records+=rr;sources.update(ss);print(file,len(rr),'pages',flush=True)
    audit=ROOT/'results/_verification/tracker_keyframe_axes_2026-11-18.json'
    p.save(audit,dict(status='passed',pages=len(records),records=[{k:v for k,v in r.items() if k!='explanation'} for r in records],
        source_sha256=sources,script_sha256=p.sha(Path(__file__)),javascript_sha256=p.sha(ROOT/'assets/tracker_keyframe_axes.js'),
        axis_default_length_mm=40,axis_length_range_mm=[10,120],all_original_plot_payloads_unchanged=True,
        source_policy='Original displayed keypoint position and matching saved/window-mean orientation; SO(3) average in native raw/standing, saved per-sample-station key pose in station views; robot prediction from saved Q E Xmean',
        scope='Current active 9 analysis groups and derived station views; archives old-C1/log not rewritten'))
    explanations.write_coverage([r['explanation'] for r in records],merge=True)
    print('UPDATED',len(records),'pages',sum(r['displayed_tracker_poses'] for r in records),'displayed poses',flush=True)


if __name__=='__main__':main()
