#!/usr/bin/env python3
"""Express every tracker sample in one connected base station's local coordinates."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'.mplconfig'))
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import plotly.graph_objects as go
from plotly.colors import qualitative

ROOT=Path('手眼标定实验/2026-11-10 - 静态手眼标定-raw/C1')
KEYS=Path('手眼标定实验/2026-11-10 - 静态手眼标定-keyframes/C1')


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def usable(pose,required_tracking_result=None):
    return pose is not None and all(pose.get(k,False) for k in ['connected','pose_valid','usable']) and np.isfinite(pose['matrix']).all() and (required_tracking_result is None or pose.get('tracking_result')==required_tracking_result)


def matrices(poses):
    out=np.repeat(np.eye(4)[None],len(poses),axis=0)
    arr=np.array([p['matrix'] for p in poses],float)
    out[:,:3,:3]=Rotation.from_matrix(arr[:,:3,:3]).as_matrix()
    out[:,:3,3]=arr[:,:3,3]
    return out


def inverse(T):
    out=np.repeat(np.eye(4)[None],len(T),axis=0)
    out[:,:3,:3]=T[:,:3,:3].transpose(0,2,1)
    out[:,:3,3]=-np.einsum('nij,nj->ni',out[:,:3,:3],T[:,:3,3])
    return out


def intervals(mask,t):
    e=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return [[float(t[a]),float(t[b-1])] for a,b in zip(e[::2],e[1::2])]


def mean_pose(T):
    out=np.eye(4);out[:3,:3]=Rotation.from_matrix(T[:,:3,:3]).mean().as_matrix();out[:3,3]=T[:,:3,3].mean(0)
    return out


def convert_run(run,station,tracker_serial=None,expected_keyframes=12,required_tracking_result=None):
    source=run/'tracker/poses.jsonl';meta=json.loads((run/'tracker/metadata.json').read_text());serial=tracker_serial or meta['serials'][0]
    records=[json.loads(l) for l in source.open()];n=len(records)
    raw_tracker=[r['devices'].get(serial,{}).get('raw') for r in records]
    raw_station=[r['devices'].get(station,{}).get('raw') for r in records]
    tv=np.array([usable(p,required_tracking_result) for p in raw_tracker]);sv=np.array([usable(p,required_tracking_result) for p in raw_station]);valid=tv&sv
    assert valid.any(),f'No common valid samples: {run.name}'
    ns=np.array([int(r['capture_monotonic_ns']) for r in records],np.int64);t=(ns-ns[0])*1e-9;assert (np.diff(t)>0).all()
    idx=np.array([r['sample_index'] for r in records],int)
    G=matrices([raw_tracker[i] for i in np.flatnonzero(valid)])
    S=matrices([raw_station[i] for i in np.flatnonzero(valid)])
    relative=inverse(S)@G
    assert np.allclose(S@relative,G,atol=1e-10)
    assert np.allclose(inverse(S)@S,np.eye(4),atol=1e-10)
    full=np.full((n,4,4),np.nan);full[valid]=relative
    p=full[:,:3,3]*1000
    q=np.full((n,4),np.nan);q[valid]=Rotation.from_matrix(relative[:,:3,:3]).as_quat()
    rv=np.full((n,3),np.nan);R=Rotation.from_matrix(relative[:,:3,:3]);rv[valid]=(R*R[0].inv()).as_rotvec(degrees=True)
    links=valid[:-1]&valid[1:]&(np.diff(t)<=.1)
    edges=np.stack([p[:-1][links],p[1:][links]],axis=1)
    curve=[];custom=[]
    for i in range(n):
        if i and not links[i-1]:curve.append([None]*3);custom.append([None,None])
        if valid[i]:curve.append(p[i].tolist());custom.append([float(t[i]),int(idx[i])])
    assert sum(x[0] is not None for x in curve)==int(valid.sum())
    m=json.loads((KEYS/run.name/'manifest.json').read_text());keyposes=[];boundaries=[]
    for row in m['keyframes']+m['boundary_check']:
        if row.get('tracker_pose') is None:
            entry=dict(keyframe=row['keyframe'],time_s=float(row['tracker_time_target_relative_s']),sample_count=0,
                original_tracker_window_sample_count=0,source_sample_index_range=None,position_unit='m',reference_station=station,
                source_pose_file=str((KEYS/run.name/row['pose_file']).resolve()),status='missing_valid_tracker_pair',T_station_tracker=None)
            if row['keyframe']:keyposes.append(entry)
            else:entry['name']=Path(row['image_file']).stem;boundaries.append(entry)
            continue
        avg=row['tracker_pose']['static_window_average'];low,high=avg['first_source_sample_index'],avg['last_source_sample_index']
        select=valid&(idx>=low)&(idx<=high)
        entry=dict(keyframe=row['keyframe'],time_s=float(row['tracker_time_target_relative_s']),
            sample_count=int(select.sum()),original_tracker_window_sample_count=avg['sample_count'],
            source_sample_index_range=[low,high],position_unit='m',reference_station=station,
            source_pose_file=str((KEYS/run.name/row['pose_file']).resolve()))
        if select.any():
            T=mean_pose(full[select]);entry.update(status='ok',T_station_tracker=T.tolist(),mean_sample_time_s=float(t[select].mean()))
        else:entry.update(status='no_common_valid_samples',T_station_tracker=None)
        if row['keyframe']:
            keyposes.append(entry)
        else:
            entry['name']=Path(row['image_file']).stem;boundaries.append(entry)
    assert [k['keyframe'] for k in keyposes]==list(range(1,expected_keyframes+1))
    boundaries.sort(key=lambda b:0 if b['name']=='start' else 1)
    first,last=np.flatnonzero(valid)[[0,-1]]
    fixed=inverse(S[:1])@G
    frame_difference=np.linalg.norm(fixed[:,:3,3]-relative[:,:3,3],axis=1)*1000
    station_stats=dict(first_T_raw_station=S[0].tolist(),last_T_raw_station=S[-1].tolist(),
        valid_station_position_range_raw_mm=np.ptp(S[:,:3,3]*1000,axis=0).tolist(),
        max_station_rotation_to_first_deg=float((Rotation.from_matrix(S[0,:3,:3]).inv()*Rotation.from_matrix(S[:,:3,:3])).magnitude().max()*180/np.pi),
        maximum_dynamic_vs_frozen_station_position_difference_mm=float(frame_difference.max()))
    counts={}
    for r in records:
        for name,d in r['devices'].items():
            if d.get('device_class')!=4:continue
            c=counts.setdefault(name,dict(present=0,connected=0,usable=0));c['present']+=1;c['connected']+=bool(d['raw']['connected']);c['usable']+=bool(usable(d['raw']))
    info=dict(run=run.name,tracker_serial=serial,reference_station=station,total_samples=n,tracker_valid_samples=int(tv.sum()),
        station_valid_samples=int(sv.sum()),common_valid_samples=int(valid.sum()),invalid_for_relative_trajectory=int((~valid).sum()),
        tracker_valid_but_station_invalid_samples=int((tv&~sv).sum()),duration_s=float(t[-1]),
        keyframe_count=expected_keyframes,keyframes_available=sum(k['status']=='ok' for k in keyposes),
        boundary_frames_available=sum(k['status']=='ok' for k in boundaries),
        first_last_valid_record_position_distance_mm=float(np.linalg.norm(p[last]-p[first])),
        position_range_station_mm=np.ptp(p[valid],axis=0).tolist(),invalid_intervals=intervals(~valid,t),
        devices=counts,station_diagnostics=station_stats,source_file=str(source.resolve()),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    if all(b['status']=='ok' for b in boundaries):
        a,b=[np.array(x['T_station_tracker']) for x in boundaries]
        info.update(start_end_hold_position_difference_mm=float(np.linalg.norm(a[:3,3]-b[:3,3])*1000),
            start_end_hold_rotation_difference_deg=float((Rotation.from_matrix(a[:3,:3]).inv()*Rotation.from_matrix(b[:3,:3])).magnitude()*180/np.pi))
    return dict(run=run.name,records=records,t=t,ns=ns,idx=idx,p=p,q=q,rv=rv,T=full,valid=valid,
        tracker_valid=tv,station_valid=sv,curve=curve,custom=custom,edges=edges,edge_times=(t[:-1][links]+t[1:][links])/2,
        keys=keyposes,boundaries=boundaries,info=info,station=station)


def save(fig,dest,name):
    fig.savefig(dest/f'{name}.png',dpi=160,bbox_inches='tight',pad_inches=.25)
    fig.savefig(dest/f'{name}.svg',bbox_inches='tight',pad_inches=.25);plt.close(fig)


def plots(d,dest):
    p,t,v=d['p'],d['t'],d['valid'];keys=[k for k in d['keys'] if k['status']=='ok']
    kp=np.array([k['T_station_tracker'] for k in keys])[:,:3,3]*1000
    fig=plt.figure(figsize=(14,7.2))
    for panel in [1,2]:
        ax=fig.add_subplot(1,2,panel,projection='3d');points=list(p[v])
        line=Line3DCollection(d['edges'],cmap='viridis',linewidth=1.1);line.set_array(d['edge_times']);line.set_clim(0,t[-1]);ax.add_collection3d(line)
        if panel==1:
            ax.scatter(0,0,0,c='#333333',marker='s',s=50);ax.text(0,0,0,'Reference station',fontsize=8);points.append(np.zeros(3))
            for k,c in enumerate(['#bd4949','#398350','#3d70b1']):
                e=np.eye(3)[k]*250;ax.quiver(0,0,0,*e,color=c);points.append(e)
        ax.scatter(*kp.T,c='#cc8528',s=18)
        if panel==2:
            for k,point in zip(keys,kp):ax.text(*point,str(k['keyframe']),fontsize=8)
        for b,col,mark,label in zip(d['boundaries'],['#218b49','#d34242'],['s','^'],['Start S','End E']):
            if b['status']!='ok':continue
            bp=np.array(b['T_station_tracker'])[:3,3]*1000;ax.scatter(*bp,c=col,marker=mark,s=65,label=label);ax.text(*bp,' '+label[-1],color=col,fontsize=9)
        points=np.array(points);c=(points.max(0)+points.min(0))/2;r=max(float(np.ptp(points,axis=0).max())*.6,10)
        ax.set_xlim(c[0]-r,c[0]+r);ax.set_ylim(c[1]-r,c[1]+r);ax.set_zlim(c[2]-r,c[2]+r);ax.set_box_aspect([1,1,1])
        ax.set(xlabel='Station X (mm)',ylabel='Station Y (mm)',zlabel='Station Z (mm)',title='Reference station and tracker' if panel==1 else 'Tracker trajectory detail')
        ax.view_init(elev=23,azim=-65)
        if panel==2:ax.legend(fontsize=8)
    fig.suptitle(f'Run {d["run"]} - tracker in {d["station"]} local coordinates',fontsize=13)
    fig.subplots_adjust(left=.06,right=.95,wspace=.18,top=.85,bottom=.12);save(fig,dest,'trajectory_3d')
    fig,axes=plt.subplots(4,1,figsize=(13,10),sharex=True,constrained_layout=True)
    for k,c in enumerate(['#bd4949','#398350','#3d70b1']):
        axes[k].plot(t,p[:,k],color=c,lw=.85);axes[k].set_ylabel(f'Station {"XYZ"[k]} (mm)')
        axes[k].scatter([x['time_s'] for x in keys],kp[:,k],c='#ce8825',s=15,zorder=4)
        axes[3].plot(t,d['rv'][:,k],c=c,lw=.85,label='XYZ'[k])
    axes[3].set_ylabel('Relative rotvec (deg)');axes[3].legend(ncol=3,fontsize=8)
    for ax in axes:
        for a,b in d['info']['invalid_intervals']:ax.axvspan(a,b+1/60,color='#bd4949',alpha=.12)
        for k in keys:ax.axvline(k['time_s'],c='#ce8825',lw=.4,alpha=.5)
        for b,c in zip(d['boundaries'],['#218b49','#d34242']):ax.axvline(b['time_s'],c=c,lw=.9)
        ax.set_xlim(t[0],t[-1]);ax.grid(alpha=.2)
    for k in keys:axes[0].text(k['time_s'],.98,str(k['keyframe']),transform=axes[0].get_xaxis_transform(),ha='center',va='top',fontsize=8)
    for b,c,label in zip(d['boundaries'],['#218b49','#d34242'],['S','E']):axes[0].text(b['time_s'],.98,label,color=c,transform=axes[0].get_xaxis_transform(),ha='center',va='top',fontsize=9)
    axes[0].set_title(f'Run {d["run"]} - station-relative pose, no smoothing\nRed shading = tracker or reference station unavailable')
    axes[3].set_xlabel('Seconds since first tracker record');save(fig,dest,'pose_timeseries')


def run_traces(d,c,visible=True,open_only=False):
    if open_only:
        # None preserves any unavailable keyframe as a gap, not a bridge.
        p=[(np.array(k['T_station_tracker'])[:3,3]*1000).tolist() if k['status']=='ok' else [None]*3 for k in d['keys']]
        return [go.Scatter3d(x=[a[0] for a in p],y=[a[1] for a in p],z=[a[2] for a in p],mode='lines+markers+text',connectgaps=False,
            text=[str(k['keyframe']) for k in d['keys']],textposition='top center',line=dict(color=c,width=4),marker=dict(color=c,size=4),
            name=f'第 {d["run"]} 轮：1→…→{len(d["keys"])}',visible=visible,
            hovertemplate=f'第 {d["run"]} 轮关键位姿 %{{text}}<br>X=%{{x:.3f}} mm<br>Y=%{{y:.3f}} mm<br>Z=%{{z:.3f}} mm<extra></extra>')]
    curve=d['curve'];run=d['run'];group=run
    line=go.Scatter3d(x=[p[0] for p in curve],y=[p[1] for p in curve],z=[p[2] for p in curve],mode='lines',connectgaps=False,
        line=dict(color=c,width=3),marker=dict(color=c,size=1.5),name=f'第 {run} 轮（完整轨迹、S/E、1–{len(d["keys"])}）',legendgroup=group,visible=visible,customdata=d['custom'],
        hovertemplate=f'第 {run} 轮<br>t=%{{customdata[0]:.3f}} s<br>样本=%{{customdata[1]}}<br>X=%{{x:.3f}} mm<br>Y=%{{y:.3f}} mm<br>Z=%{{z:.3f}} mm<extra></extra>')
    keys=[k for k in d['keys'] if k['status']=='ok'];kp=np.array([k['T_station_tracker'] for k in keys])[:,:3,3]*1000
    key=go.Scatter3d(x=kp[:,0],y=kp[:,1],z=kp[:,2],mode='markers+text',text=[str(k['keyframe']) for k in keys],textposition='top center',marker=dict(color=c,size=4),
        name=f'第 {run} 轮关键位姿',legendgroup=group,showlegend=False,visible=visible,
        hovertemplate=f'第 {run} 轮关键位姿 %{{text}}<br>X=%{{x:.3f}} mm<br>Y=%{{y:.3f}} mm<br>Z=%{{z:.3f}} mm<extra></extra>')
    result=[line,key]
    for b,c,sym,label,textpos in zip(d['boundaries'],['#218b49','#d34242'],['square','diamond'],['S起始','E结束'],['top center','bottom center']):
        bp=(np.array(b['T_station_tracker'])[:3,3]*1000).tolist() if b['status']=='ok' else [None]*3
        result.append(go.Scatter3d(x=[bp[0]],y=[bp[1]],z=[bp[2]],mode='markers+text',text=[f'{run}-{label}'],textposition=textpos,
            textfont=dict(color=c,size=12),marker=dict(color=c,size=7,symbol=sym),showlegend=False,name=f'第 {run} 轮 {label}',legendgroup=group,visible=visible,
            hovertemplate=f'第 {run} 轮 {label}<br>t={b["time_s"]:.3f} s<br>X=%{{x:.3f}} mm<br>Y=%{{y:.3f}} mm<br>Z=%{{z:.3f}} mm<extra></extra>'))
    return result


def nav(path,description):
    text=path.read_text();head=f'<div style="font-family:Arial,sans-serif;padding:12px 18px;line-height:1.6">{description}</div>'
    path.write_text(text.replace('<body>','<body>'+head,1))


def html_views(all_data,out,station):
    for open_only,name in [(False,'tracker_trajectories_interactive.html'),(True,'tracker_keyframes_open_interactive.html')]:
        fig=go.Figure();count=1 if open_only else 4
        for i,d in enumerate(all_data):
            for tr in run_traces(d,qualitative.Dark24[i],True if 6<=int(d['run'])<=18 else 'legendonly',open_only):fig.add_trace(tr)
        buttons=[]
        for label,lo,hi in [('第6–18轮',6,18),('全部19轮',1,19)]+[(f'只看第 {d["run"]} 轮',int(d['run']),int(d['run'])) for d in all_data]:
            visible=[lo<=int(d['run'])<=hi for d in all_data for _ in range(count)]
            assert len(visible)==len(fig.data);buttons.append(dict(label=label,method='update',args=[dict(visible=visible)]))
        kind='仅12关键位姿：11段示意线，不闭合' if open_only else '完整原始采样轨迹：含起始S和返回E'
        fig.update_layout(title=f'参考基站 {station}｜{kind}',scene=dict(aspectmode='data',xaxis_title='Station X (mm)',yaxis_title='Station Y (mm)',zaxis_title='Station Z (mm)'),
            height=850,margin=dict(t=110,l=0,r=0,b=0),legend=dict(groupclick='togglegroup'),updatemenus=[dict(buttons=buttons,x=.01,y=1.05)])
        path=out/name;fig.write_html(path,include_plotlyjs=True,config=dict(displaylogo=False,scrollZoom=True,responsive=True))
        nav(path,f'基站 {station} 的本体坐标系，原点为基站原点，坐标单位 mm；默认放大 tracker 运动区域，基站原点可能位于当前视野外。<br><a href="tracker_trajectories_interactive.html">完整轨迹（含S/E）</a>　|　<a href="tracker_keyframes_open_interactive.html">仅12关键位姿（不闭合）</a>')
    for d in all_data:
        dest=out/'C1'/d['run']
        for open_only,name in [(False,'trajectory_interactive.html'),(True,'keyframes_open_interactive.html')]:
            fig=go.Figure(run_traces(d,'#2775ad',True,open_only))
            # Explicit station origin and axes can be toggled as one group.
            fig.add_trace(go.Scatter3d(x=[0],y=[0],z=[0],mode='markers+text',text=['参考基站原点'],marker=dict(color='#222222',size=6),
                name='显示基站原点和坐标轴',legendgroup='station',visible='legendonly'))
            for k,c in enumerate(['#bd4949','#398350','#3d70b1']):
                e=np.eye(3)[k]*250;fig.add_trace(go.Scatter3d(x=[0,e[0]],y=[0,e[1]],z=[0,e[2]],mode='lines+text',text=['','XYZ'[k]],line=dict(color=c,width=5),
                    legendgroup='station',showlegend=False,visible='legendonly'))
            fig.update_layout(title=f'第 {d["run"]} 轮｜基站 {station} 坐标系'+('｜仅12关键位姿、不闭合' if open_only else '｜完整轨迹（含S/E）'),
                scene=dict(aspectmode='data',xaxis_title='Station X (mm)',yaxis_title='Station Y (mm)',zaxis_title='Station Z (mm)'),height=820,margin=dict(t=80,l=0,r=0,b=0),legend=dict(groupclick='togglegroup'))
            path=dest/name;fig.write_html(path,include_plotlyjs='directory',config=dict(displaylogo=False,scrollZoom=True,responsive=True))
            nav(path,'<a href="trajectory_interactive.html">完整轨迹（含S/E）</a>　|　<a href="keyframes_open_interactive.html">仅12关键位姿（不闭合）</a>；在图例中可显示位于(0,0,0)的基站原点和坐标轴。')


def verification():
    rng=np.random.default_rng(20261111);n=5
    S=np.repeat(np.eye(4)[None],n,axis=0);G=S.copy();Q=S.copy()
    for T in [S,G,Q]:T[:,:3,:3]=Rotation.from_rotvec(rng.normal(0,.7,(n,3))).as_matrix();T[:,:3,3]=rng.normal(0,2,(n,3))
    relative=inverse(S)@G
    assert np.allclose(inverse(Q@S)@(Q@G),relative,atol=1e-12)
    assert np.allclose(inverse(S)@S,np.eye(4),atol=1e-12)
    assert np.allclose(S@relative,G,atol=1e-12)
    return dict(reference_self_transform_identity=True,world_coordinate_change_cancels=True,roundtrip_transform=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--station',default='STATION_REFERENCE');args=parser.parse_args();station=args.station
    out=Path(f'手眼标定实验/2026-11-10 - 静态手眼标定-tracker-station-{station}');out.mkdir(parents=True,exist_ok=True)
    all_data=[];summary=[]
    for run in sorted(ROOT.iterdir()):
        if not (run/'tracker/poses.jsonl').exists():continue
        d=convert_run(run,station);dest=out/'C1'/run.name;dest.mkdir(parents=True,exist_ok=True);plots(d,dest)
        with (dest/'trajectory.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['sample_index','capture_monotonic_ns','capture_unix_ns','time_relative_s','tracker_valid','station_valid','relative_pose_valid',
                'x_station_mm','y_station_mm','z_station_mm','qx','qy','qz','qw']+[f'T_station_tracker_{i}{j}' for i in range(4) for j in range(4)])
            for i,r in enumerate(d['records']):w.writerow([r['sample_index'],r['capture_monotonic_ns'],r['capture_unix_ns'],d['t'][i],bool(d['tracker_valid'][i]),bool(d['station_valid'][i]),bool(d['valid'][i]),*d['p'][i],*d['q'][i],*d['T'][i].ravel()])
        np.savez_compressed(dest/'trajectory.npz',T_station_tracker=d['T'],valid=d['valid'],time_relative_s=d['t'],sample_index=d['idx'],capture_monotonic_ns=d['ns'])
        write_json(dest/'keyframes.json',d['keys']);write_json(dest/'start_end.json',d['boundaries']);write_json(dest/'metadata.json',d['info'])
        summary.append(d['info']);del d['records'];all_data.append(d)
        print(f'CONVERT {run.name}: {d["valid"].sum()} common valid samples, {d["info"]["keyframes_available"]}/12 keyframes',flush=True)
    assert len(all_data)==19
    html_views(all_data,out,station)
    write_json(out/'summary.json',summary)
    config=dict(reference_station=station,tracker_serial=summary[0]['tracker_serial'],source_frame='OpenVR raw; tracker and station from the same JSONL record / raw API snapshot',
        target_frame=f'{station} local coordinates',transform='T_station_tracker(t) = inverse(T_raw_station(t)) @ T_raw_tracker(t)',
        reference_mode='per-sample instantaneous station pose, not first-pose frozen reference',translation_unit_in_matrices='m',translation_unit_in_plots_and_csv='mm',quaternion_order='xyzw',
        validity='tracker and station must both be connected, pose_valid, usable, and finite',no_interpolation_over_gaps=True,
        window_mean='Convert each common-valid sample in the original tracker averaging window, then average translation and SO(3) rotation',
        source_paths=[r['source_file'] for r in summary])
    write_json(out/'config.json',config)
    audit=verification();audit.update(all_runs_roundtrip_checked=True,run_count=19,total_common_valid_samples=sum(s['common_valid_samples'] for s in summary),
        all_keyframe_windows_valid=all(s['keyframes_available']==12 for s in summary),all_start_end_windows_valid=all(s['boundary_frames_available']==2 for s in summary))
    write_json(out/'verification.json',audit)
    report=f'''# 以基站 {station} 为参考的 tracker 轨迹

19 轮均独立处理；主交互图默认显示第6–18轮，可选全部19轮或任意单轮。原始 raw 轨迹及手眼标定结果保留，本任务只转换和绘制 tracker 位姿。

## 基站选择

本次统一选用 **{station}**。两台在线基站各轮有效覆盖相同，本次选择其中一台固定序列号跨轮使用，不按轮次自动切换基站。

## 转换定义

```text
S(t) = T_raw_station(t)       # 基站本体坐标 → raw 世界坐标
G(t) = T_raw_tracker(t)       # tracker 本体坐标 → raw 世界坐标
H(t) = inverse(S(t)) @ G(t)   # tracker 本体坐标 → 所选基站本体坐标
p_station = H(t) @ p_tracker
```

使用同一条 JSONL、同一轮 raw API 查询中的 tracker 和基站记录，避免混用 raw/standing 的顺序查询。对整个位姿求逆再复合，**同时转换平移与朝向，不是只减去基站位置**。原3×4矩阵扩展为4×4；输入 float32 旋转先投影回 SO(3)，修正数值非正交误差。输出矩阵平移为 m，绘图/CSV位置为 mm，四元数为 xyzw。

## 有效性与采样

- 两设备在该条记录中均 connected、pose_valid、usable，且矩阵有限，才输出有效相对位姿。
- 基站无效时不采用上一次位置、不冻结第一帧、不用另一基站替换；轨迹断开，CSV 保留该行并标明有效性，NPZ/CSV的相对位姿填 NaN。
- 使用全部共同有效采样，未平滑、未按跳变大小删点。无效段或采样间隔>0.1秒均不跨越连接。
- 12个关键位姿及S/E，使用此前相同的静止均值窗口：**先逐样本转到基站系，再对共同有效样本求均值**。不把已经在raw系平均的tracker位姿与任意一个时刻的基站位姿混合相乘。

## 视图含义

- [完整轨迹](tracker_trajectories_interactive.html)：包含绿色S（起始等待）、1–12（中途停留）、红色E（结束返回）。实验返回起始姿态时，完整路径可以近似成环。
- [仅12关键位姿](tracker_keyframes_open_interactive.html)：只按1→2→…→12画11段示意直线，不画12→1，不包含S/E；直线不代表实际运动路径。
- 每轮有独立交互图、3D PNG/SVG 和 XYZ/姿态时序图，均以所选基站的本体轴为坐标轴。该轴不是房间的水平/地面轴。
- 基站在该坐标系中恒为单位位姿（位置0、姿态I）。单轮交互图可点击图例显示基站原点和轴。默认放大tracker所在区域，基站原点可能位于默认视野外。

## 参考位姿本身的变化

这里采用**每个采样时刻报告的基站位姿**，而不是把本轮首个基站位姿固定不变。两种做法不同：冻结首帧只是对raw轨迹作一次固定刚体变换；逐帧求相对位姿则会抵消双方共有的世界参考变化，但也会受基站位姿估计误差影响。由于驱动报告的基站位姿在部分轮次会变化，不能将新图直接理解为已经校正到绝对真值。

每轮 `metadata.json → station_diagnostics` 记录基站在raw中的位置范围、相对首帧朝向变化、以及逐帧参考与冻结首帧参考的最大位置差。这些量用于理解参考系处理，不作为追踪精度指标。

本次没有让不同轮次的起点强行重合，没有做轨迹配准，也没有重新标定手眼外参。跨轮轨迹比较还需结合基站实物是否移动、安装方向是否变化等实验条件。

## 每轮可用数据

| 轮次 | 原始样本 | tracker可用 | 基站可用 | 共同可用 | 12关键位姿可用 | S/E可用 |
|---|---:|---:|---:|---:|---:|---:|
'''
    for s in summary:report+=f'| {s["run"]} | {s["total_samples"]} | {s["tracker_valid_samples"]} | {s["station_valid_samples"]} | {s["common_valid_samples"]} | {s["keyframes_available"]}/12 | {s["boundary_frames_available"]}/2 |\n'
    report+=f'''
## 输出与验证

`C1/01 ... 19` 下分别包含 `trajectory.csv`、`trajectory.npz`（完整4×4相对位姿及有效性）、`keyframes.json`、`start_end.json`、`metadata.json`、交互图与PNG/SVG。`config.json` 保存参考站和方法；`summary.json` 保存基站连接情况与各轮统计。

已检查所有共同有效样本满足 `S(t) @ H(t) = G(t)`；基站自身转换为单位矩阵；合成数据中对双方施加任意相同世界变换后，相对位姿不变。验证结果见 `verification.json`。

复现：

```sh
python plot_tracker_station_trajectories.py --station {station}
```

也可指定另一在线基站 `--station STATION_REFERENCE`，会输出到另一独立目录。
'''
    (out/'基站参考轨迹说明.md').write_text(report)
    print(json.dumps(dict(output=str(out),reference_station=station,common_valid_samples=audit['total_common_valid_samples'],all_keyframe_windows_valid=audit['all_keyframe_windows_valid'],all_start_end_windows_valid=audit['all_start_end_windows_valid']),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
