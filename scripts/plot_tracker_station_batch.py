#!/usr/bin/env python3
"""Add full station-frame tracker trajectories to an existing calibration batch report."""
import argparse
import hashlib
import html
import json
import math
import os
from pathlib import Path
import numpy as np
import handeye_pipeline as pipeline


COLORS=['#2775b5','#d17a21','#2a936a','#b34756','#8964ad']


def load_run(folder,run):
    dest=folder/run
    with np.load(dest/'trajectory.npz') as z:
        T=z['T_station_tracker'];valid=z['valid'];t=z['time_relative_s'];idx=z['sample_index']
    xyz=T[:,:3,3]*1000
    assert len(T)==len(valid)==len(t)==len(idx) and np.isfinite(xyz[valid]).all()
    curve=[];custom=[]
    for i in range(len(valid)):
        if i and (not valid[i-1] or not valid[i] or t[i]-t[i-1]>.1):
            curve.append([None]*3);custom.append([None,None])
        if valid[i]:curve.append(xyz[i].tolist());custom.append([float(t[i]),int(idx[i])])
    # Every usable raw sample appears once, with no bridging of invalid samples/time gaps.
    finite=np.array([p for p in curve if p[0] is not None])
    assert len(finite)==int(valid.sum()) and np.array_equal(finite,xyz[valid])
    edges=sum(a[0] is not None and b[0] is not None for a,b in zip(curve[:-1],curve[1:]))
    expected_edges=int((valid[:-1]&valid[1:]&(np.diff(t)<=.1)).sum())
    assert edges==expected_edges
    keys=pipeline.load(dest/'keyframes.json');boundaries=pipeline.load(dest/'start_end.json');meta=pipeline.load(dest/'metadata.json')
    return dict(run=run,keys=keys,boundaries=boundaries,curve=curve,custom=custom,xyz=xyz,valid=valid,t=t,
        meta=meta,source=dest,edge_count=edges)


def reference_traces(cid):
    import plotly.graph_objects as go
    group=f'station_{cid}'
    traces=[go.Scatter3d(x=[0],y=[0],z=[0],mode='markers+text',text=['station 原点'],name=f'{cid}：显示基站原点与轴',
        marker=dict(color='#222',size=5),legendgroup=group,visible='legendonly')]
    for i,color in enumerate(['#bf4646','#328353','#3c6cab']):
        e=np.eye(3)[i]*250
        traces.append(go.Scatter3d(x=[0,e[0]],y=[0,e[1]],z=[0,e[2]],mode='lines+text',text=['','XYZ'[i]],
            line=dict(color=color,width=4),legendgroup=group,showlegend=False,visible='legendonly'))
    return traces


def make_views(cameras,out):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    nrows=math.ceil(len(cameras)/2)
    fig=make_subplots(rows=nrows,cols=2,specs=[[{'type':'scene'},{'type':'scene'}] for _ in range(nrows)],
        subplot_titles=[f"{c['camera_id']} · {c['tracker_serial']} · {c['run_count']}轮" for c in cameras],vertical_spacing=.09)
    static=plt.figure(figsize=(15,7*nrows));trace_runs=[];run_indices=[];key_indices=[];audit=[];source_hashes={}
    run_labels=sorted({r['run'] for c in cameras for r in c['results']})
    for panel,c in enumerate(cameras):
        cid=c['camera_id'];cfg=pipeline.read_configuration(pipeline.PROJECT/f'configs/cameras/{cid}/pipeline_{out.name}.json')
        folder=cfg['_paths']['station_poses_directory'];ax=static.add_subplot(nrows,2,panel+1,projection='3d');points=[]
        for item in c['results']:
            run=item['run'];d=load_run(folder,run);color=COLORS[run_labels.index(run)%len(COLORS)]
            assert d['meta']['reference_station']==c['reference_station'] and d['meta']['tracker_serial']==c['tracker_serial']
            traces=pipeline.station.run_traces(d,color,True,False)
            for role,tr in enumerate(traces):
                tr.legendgroup=f'{cid}_{run}'
                if role==0:tr.name=f'{cid} / 第{run}轮'
                if role==1:tr.mode='markers';tr.marker.size=3;key_indices.append(len(fig.data))
                run_indices.append(len(fig.data));trace_runs.append(run)
                fig.add_trace(tr,row=panel//2+1,col=panel%2+1)
            curve=np.array([[np.nan]*3 if p[0] is None else p for p in d['curve']],float)
            ax.plot(*curve.T,c=color,lw=.85,alpha=.85,label=f'Run {run}')
            points.extend(d['xyz'][d['valid']])
            for b,marker in zip(d['boundaries'],['s','^']):
                if b['status']=='ok':
                    p=np.array(b['T_station_tracker'])[:3,3]*1000;ax.scatter(*p,c=color,marker=marker,s=25,edgecolors='#333',linewidths=.4)
            for key in d['keys']:
                if key['status']=='ok':
                    p=np.array(key['T_station_tracker'])[:3,3]*1000;ax.scatter(*p,c=color,s=5,alpha=.6)
            missing=[k['keyframe'] for k in d['keys'] if k['status']!='ok']
            audit.append(dict(camera=cid,run=run,tracker_serial=c['tracker_serial'],reference_station=c['reference_station'],
                total_samples=len(d['valid']),plotted_common_valid_samples=int(d['valid'].sum()),
                continuous_edges=d['edge_count'],missing_keyframes=missing,keyframes=len(d['keys']),
                start_end_status={b['name']:b['status'] for b in d['boundaries']}))
            for name in ['trajectory.npz','keyframes.json','start_end.json','metadata.json']:
                f=d['source']/name;source_hashes[str(f.relative_to(pipeline.PROJECT))]=pipeline.sha(f)
        for tr in reference_traces(cid):fig.add_trace(tr,row=panel//2+1,col=panel%2+1)
        scene='scene' if panel==0 else f'scene{panel+1}'
        fig.update_layout(**{scene:dict(aspectmode='data',xaxis_title='Station X (mm)',yaxis_title='Station Y (mm)',zaxis_title='Station Z (mm)')})
        points=np.asarray(points);center=(points.max(0)+points.min(0))/2;radius=max(float(np.ptp(points,axis=0).max())*.58,50.)
        ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius);ax.set_zlim(center[2]-radius,center[2]+radius)
        ax.set_box_aspect([1,1,1]);ax.set(xlabel='Station X (mm)',ylabel='Station Y (mm)',title=f'{cid} | {len(c["results"])} runs')
        ax.text2D(-.1,.5,'Station Z (mm)',transform=ax.transAxes,rotation=90,fontsize=10)
        ax.view_init(elev=25,azim=40);ax.legend(loc='upper right',fontsize=8)
    buttons=[dict(label='全部轮次',method='restyle',args=[dict(visible=[True]*len(run_indices)),run_indices])]
    for run in run_labels:buttons.append(dict(label=f'只看第{run}轮',method='restyle',args=[dict(visible=[r==run for r in trace_runs]),run_indices]))
    fig.update_layout(title='Tracker 在基站 STATION_REFERENCE 坐标系中的完整轨迹',height=650*nrows,legend=dict(groupclick='togglegroup'),
        margin=dict(l=0,r=0,t=175,b=10),updatemenus=[dict(type='buttons',direction='right',buttons=buttons,x=0,y=1.075),
            dict(type='buttons',direction='right',buttons=[dict(label='关键位姿编号：显示',method='restyle',args=[dict(mode='markers+text'),key_indices]),
                dict(label='隐藏编号',method='restyle',args=[dict(mode='markers'),key_indices])],x=0,y=1.035)],
        annotations=list(fig.layout.annotations)+[dict(text='相同颜色表示同一轮次；方形 S=起始等待，菱形 E=返回等待；缺失处断线；未做跨轮配准或首尾补线。',xref='paper',yref='paper',x=0,y=1.12,showarrow=False)])
    fig.write_html(out/'tracker_station_trajectories.html',include_plotlyjs=True,config=dict(displaylogo=False,scrollZoom=True,responsive=True))
    static.suptitle('Tracker trajectories in station STATION_REFERENCE coordinates\nComplete recorded paths; gaps preserved; square = start hold, triangle = end hold',fontsize=15)
    static.subplots_adjust(left=.08,right=.97,bottom=.04,top=.91,hspace=.12,wspace=.14)
    static.savefig(out/'tracker_station_trajectories.png',dpi=170,bbox_inches='tight');plt.close(static)
    pipeline.save(out/'tracker_trajectory_visualization.json',dict(reference_station='STATION_REFERENCE',position_unit='mm',
        formula='T_station_tracker(t) = inverse(T_raw_station(t)) @ T_raw_tracker(t)',
        no_resampling=True,no_cross_run_alignment=True,no_closing_segment_added=True,invalid_samples_break_lines=True,
        source_files_sha256=source_hashes,runs=audit,total_plotted_valid_samples=sum(r['plotted_common_valid_samples'] for r in audit),
        script_sha256=pipeline.sha(Path(__file__))))
    return audit


def attach_to_report(cameras,out):
    # Updating navigation never changes or recomputes the calibration matrices.
    links=[]
    for c in cameras:
        cfg=pipeline.read_configuration(pipeline.PROJECT/f'configs/cameras/{c["camera_id"]}/pipeline_{out.name}.json')
        uri=os.path.relpath(cfg['_paths']['station_poses_directory']/'tracker_trajectories_interactive.html',out)
        links.append(f'<a href="{html.escape(uri)}">{c["camera_id"]}：单独查看{c["run_count"]}轮轨迹</a>')
        camera_page=cfg['_paths']['handeye_directory']/'index_pipeline.html'
        if camera_page.is_file():
            import re
            text=camera_page.read_text();text=re.sub(r'<!-- tracker-station-links:start -->.*?<!-- tracker-station-links:end -->','',text,flags=re.S)
            full=os.path.relpath(cfg['_paths']['station_poses_directory']/'tracker_trajectories_interactive.html',camera_page.parent)
            keys=os.path.relpath(cfg['_paths']['station_poses_directory']/'tracker_keyframes_open_interactive.html',camera_page.parent)
            batch=os.path.relpath(out/'tracker_station_trajectories.html',camera_page.parent)
            section=f'<!-- tracker-station-links:start --><section><h2>Tracker在station坐标系下的{c["run_count"]}轮轨迹</h2><p>基站{html.escape(c["reference_station"])}；单位mm；包含起始和返回，失效区间断线。</p><p><a href="{html.escape(full)}">本相机：完整轨迹（含S/E）</a> · <a href="{html.escape(keys)}">仅关键位姿（开放折线）</a> · <a href="{html.escape(batch)}">四相机轨迹与轮次筛选</a></p></section><!-- tracker-station-links:end -->'
            camera_page.write_text(text.replace('</html>',section+'</html>'),encoding='utf-8')
    section='''<!-- tracker-station-section:start --><section id="tracker-trajectories"><h2>Tracker 在 station 坐标系下的各轮完整轨迹</h2><p>同一基站 STATION_REFERENCE 本体坐标系，位置单位 mm。每种颜色代表一轮；包含起始 S、返回 E 和所有共同有效的原始采样点。无效区间保持断线，未作跨轮平移或旋转配准，未添加末点回首点的线。</p><p><a href="tracker_station_trajectories.html">打开四相机交互轨迹图（可筛选轮次、显示关键位姿编号）</a></p><a href="tracker_station_trajectories.html"><img src="tracker_station_trajectories.png" alt="四个tracker各5轮基站参考轨迹"></a><p>'''+ ' · '.join(links)+'''</p></section><!-- tracker-station-section:end -->'''
    page=out/'index.html'
    if page.exists():
        import re
        s=page.read_text();s=re.sub(r'<!-- tracker-station-section:start -->.*?<!-- tracker-station-section:end -->','',s,flags=re.S)
        if 'href="#tracker-trajectories"' not in s:s=s.replace('<nav>','<nav><a href="#tracker-trajectories">Tracker 5轮轨迹</a> ',1)
        s=s.replace('</html>',section+'</html>');page.write_text(s,encoding='utf-8')
    md=out/'四相机手眼标定处理流程与结果.md'
    if md.exists():
        import re
        s=md.read_text();s=re.sub(r'<!-- tracker-station-section:start -->.*?<!-- tracker-station-section:end -->','',s,flags=re.S)
        s+='\n<!-- tracker-station-section:start -->\n## Tracker 的基站参考完整轨迹\n\n[四相机各轮交互图](tracker_station_trajectories.html)，支持全部轮次/单轮、关键位姿编号与基站原点。包含S/E，断线保留失效区间，不对齐不同轮次、不补首尾连接。图中单位mm，各相机分别展示。\n\n![基站参考轨迹](tracker_station_trajectories.png)\n<!-- tracker-station-section:end -->\n';md.write_text(s,encoding='utf-8')


def add_tracker_visualization(cameras,out):
    files=[out/'four_cameras_results.json',out/'mean_extrinsics.json']
    files.extend(pipeline.PROJECT/c['source_summary'] for c in cameras)
    before={str(f):pipeline.sha(f) for f in files if f.is_file()}
    audit=make_views(cameras,out);attach_to_report(cameras,out)
    assert all(pipeline.sha(Path(f))==digest for f,digest in before.items())
    print(f'Tracker visualization: {len(audit)} trajectories; calibration matrices unchanged.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--date',required=True);args=parser.parse_args()
    out=pipeline.PROJECT/'results'/args.date;cameras=pipeline.load(out/'four_cameras_results.json')['cameras']
    add_tracker_visualization(cameras,out)


if __name__=='__main__':main()
