#!/usr/bin/env python3
"""Add raw/standing world tracker trajectories to a configured batch report."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import handeye_pipeline as p
from world_frame_markers import add_reference_frames, DESCRIPTION as FRAME_DESCRIPTION


def series(records,serial,frame,required_tracking_result=None):
    values=[r['devices'].get(serial,{}).get(frame) for r in records];valid=np.array([p.station.usable(v,required_tracking_result) for v in values])
    T=np.full((len(records),4,4),np.nan);T[valid]=p.station.matrices([v for v,ok in zip(values,valid) if ok])
    return T,valid


def main():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plotly.colors import qualitative
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);args=parser.parse_args()
    cfgfile=p.path(args.config);cfg=p.read_configuration(cfgfile);out=cfg['_paths']['handeye_directory'].parent
    worldroot=cfg['_paths']['station_poses_directory'].parent/'tracker_world';worldroot.mkdir(exist_ok=True)
    names=['Raw 世界坐标系','Standing 世界坐标系','当前基站 '+cfg['reference_station']];labels=['raw','standing','station'];protected={str(cfgfile):p.sha(cfgfile)}
    for folder in [cfg['_paths']['handeye_directory'],cfg['_paths']['station_poses_directory']]:
        for f in folder.rglob('*'):
            if f.is_file() and f.suffix in ['.json','.npz']:protected[str(f)]=p.sha(f)
    fig=make_subplots(rows=1,cols=3,specs=[[dict(type='scene')]*3],subplot_titles=names,horizontal_spacing=.025)
    static=plt.figure(figsize=(21,7));axes=[static.add_subplot(1,3,i+1,projection='3d') for i in range(3)]
    clouds=[[] for _ in range(3)];indices=[];defaults=[];keyindices=[];alltraces=[[] for _ in range(3)];allruns=[[] for _ in range(3)];alldefaults=[[] for _ in range(3)];audit=[];station_rows=[]
    inventory=p.load(out/'station_inventory.json');station_serials=inventory['unique_station_serials']
    for ri,run in enumerate(cfg['_runs']):
        source=run/'tracker/poses.jsonl';protected[str(source)]=p.sha(source);records=[json.loads(l) for l in source.open()]
        idx=np.array([r['sample_index'] for r in records]);ns=np.array([int(r['capture_monotonic_ns']) for r in records],np.int64);t=(ns-ns[0])*1e-9
        G,vg=series(records,cfg['tracker_serial'],'raw',cfg.get('tracking_result_required'));GS,vgs=series(records,cfg['tracker_serial'],'standing',cfg.get('tracking_result_required'));S,vs=series(records,cfg['reference_station'],'raw',cfg.get('tracking_result_required'))
        baseposes={frame:{serial:series(records,serial,frame,cfg.get('tracking_result_required')) for serial in station_serials} for frame in ['raw','standing']}
        joint=vg&vgs
        for values in baseposes.values():
            for SS,vv in values.values():joint=joint&vv
        anchor=int(np.flatnonzero(joint)[0])
        dest=cfg['_paths']['station_poses_directory']/run.name
        with np.load(dest/'trajectory.npz') as z:
            H=z['T_station_tracker'];vh=z['valid'];assert np.array_equal(t,z['time_relative_s']) and np.array_equal(idx,z['sample_index'])
        assert np.array_equal(vh,vg&vs) and np.allclose(H[vh],np.linalg.inv(S[vh])@G[vh],atol=1e-12)
        keys=p.load(dest/'keyframes.json');boundaries=p.load(dest/'start_end.json');manifestfile=cfg['_paths']['keyframes_directory']/run.name/'manifest.json'
        protected[str(manifestfile)]=p.sha(manifestfile);manifest=p.load(manifestfile);rows=manifest['keyframes']+manifest['boundary_check']
        target=worldroot/run.name;target.mkdir(exist_ok=True)
        np.savez_compressed(target/'trajectory.npz',T_raw_tracker=G,T_standing_tracker=GS,raw_valid=vg,standing_valid=vgs,time_relative_s=t,sample_index=idx,capture_monotonic_ns=ns)
        item=dict(run=run.name,total_records=len(t),frames={})
        for frame,(T,valid,label) in enumerate(zip([G,GS,H],[vg,vgs,vh],labels)):
            xyz=T[:,:3,3]*1000;curve=[];custom=[]
            for j in range(len(t)):
                if j and (not valid[j-1] or not valid[j] or t[j]-t[j-1]>.1):curve.append([None]*3);custom.append([None,None])
                if valid[j]:curve.append(xyz[j].tolist());custom.append([float(t[j]),int(idx[j])])
            finite=np.array([v for v in curve if v[0] is not None]);assert np.array_equal(finite,xyz[valid])
            edges=sum(a[0] is not None and b[0] is not None for a,b in zip(curve[:-1],curve[1:]))
            assert edges==int((valid[:-1]&valid[1:]&(np.diff(t)<=.1)).sum())
            kp=[];bp=[]
            for row in rows:
                k=row['keyframe'];take=np.array([],int)
                if row.get('tracker_pose'):
                    avg=row['tracker_pose']['static_window_average'];take=np.flatnonzero(valid&(idx>=avg['first_source_sample_index'])&(idx<=avg['last_source_sample_index']))
                if frame==2:
                    entry=keys[k-1] if k else next(v for v in boundaries if v['name']==Path(row['image_file']).stem)
                    pos=np.array(entry['T_station_tracker'])[:3,3]*1000 if entry['status']=='ok' else [None]*3
                else:pos=xyz[take].mean(0) if len(take) else [None]*3
                if k:kp.append(pos)
                else:bp.append((Path(row['image_file']).stem,pos))
            color=qualitative.Dark24[ri];traces=[go.Scatter3d(x=[v[0] for v in curve],y=[v[1] for v in curve],z=[v[2] for v in curve],mode='lines',connectgaps=False,
                line=dict(color=color,width=3),name='第'+run.name+'轮',legendgroup=run.name,customdata=custom,
                hovertemplate=names[frame]+' · 第'+run.name+'轮<br>t=%{customdata[0]:.3f}s 样本=%{customdata[1]}<br>X=%{x:.3f} Y=%{y:.3f} Z=%{z:.3f} mm<extra></extra>')]
            points=np.array(kp,float)
            traces.append(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='markers',text=[str(k) for k in range(1,cfg['expected_keyframes']+1)],
                marker=dict(color=color,size=3),name=run.name+'关键点',legendgroup=run.name,showlegend=False,
                hovertemplate='第'+run.name+'轮关键点 %{text}<br>%{x:.3f}, %{y:.3f}, %{z:.3f} mm<extra></extra>'))
            for name,pos in bp:
                traces.append(go.Scatter3d(x=[pos[0]],y=[pos[1]],z=[pos[2]],mode='markers',marker=dict(color=color,size=6,symbol='square' if name=='start' else 'diamond'),
                    name=run.name+' '+name,legendgroup=run.name,showlegend=False,hovertemplate='第'+run.name+'轮 '+name+'<br>%{x:.3f}, %{y:.3f}, %{z:.3f} mm<extra></extra>'))
            for j,tr in enumerate(traces):
                alltraces[frame].append(tr);allruns[frame].append(run.name);alldefaults[frame].append(True);copy=go.Scatter3d(tr);copy.showlegend=(frame==0 and j==0);indices.append((len(fig.data),run.name));defaults.append(True)
                if j==1:keyindices.append(len(fig.data))
                fig.add_trace(copy,row=1,col=frame+1)
            arr=np.array([[np.nan]*3 if v[0] is None else v for v in curve]);axes[frame].plot(*arr.T,color=color,lw=.7,label='Run '+run.name)
            for name,pos in bp:
                # A video boundary midpoint may predate the Tracker recorder.
                # Keep that boundary missing; do not pass None coordinates to Matplotlib.
                if np.isfinite(np.asarray(pos,float)).all():axes[frame].scatter(*pos,color=color,s=13,marker='s' if name=='start' else '^')
            clouds[frame].append(xyz[valid]);item['frames'][label]=dict(plotted_points=int(valid.sum()),continuous_edges=edges,keypoint_positions_mm=[[None if not np.isfinite(v) else float(v) for v in row] for row in points])
            for si,serial in enumerate(station_serials):
                SS,vv=baseposes['standing' if frame==1 else 'raw'][serial];basevalid=vv.copy();TT=SS.copy()
                if frame==2:
                    basevalid=basevalid&vs;TT[:]=np.nan;TT[basevalid]=np.linalg.inv(S[basevalid])@SS[basevalid]
                pose=TT[anchor];pos=pose[:3,3]*1000;station_color=['#212121','#b5484b','#6e4f9b','#2c8990'][si%4]
                station_rows.append(dict(run=run.name,frame=label,station_serial=serial,source_sample_index=int(idx[anchor]),time_s=float(t[anchor]),
                    x_mm=float(pos[0]),y_mm=float(pos[1]),z_mm=float(pos[2]),quaternion_xyzw=p.math.proper_pose(pose)[:3,:3].tolist(),
                    rotation_matrix=pose[:3,:3].tolist(),T_frame_station=pose.tolist()))
                marker=go.Scatter3d(x=[pos[0]],y=[pos[1]],z=[pos[2]],mode='markers',marker=dict(size=7,color=station_color,symbol=['square','diamond','cross','circle'][si%4]),
                    name='基站 '+serial,legendgroup='station_'+serial,showlegend=ri==0,
                    hovertemplate=serial+' · 第'+run.name+'轮 · 首个共同有效记录<br>t='+f'{t[anchor]:.3f}'+'s<br>X=%{x:.3f} Y=%{y:.3f} Z=%{z:.3f} mm<extra></extra>')
                axis=[]
                for k in range(3):axis.extend([pos.tolist(),(pos+pose[:3,k]*150).tolist(),[None]*3])
                axes_trace=go.Scatter3d(x=[v[0] for v in axis],y=[v[1] for v in axis],z=[v[2] for v in axis],mode='lines+text',text=['','X','', '','Y','', '','Z',''],
                    line=dict(color=station_color,width=3),legendgroup='station_'+serial,showlegend=False,hoverinfo='skip')
                curve=[]
                for j in range(len(t)):
                    if j and (not basevalid[j-1] or not basevalid[j] or t[j]-t[j-1]>.1):curve.append([None]*3)
                    if basevalid[j]:curve.append((TT[j,:3,3]*1000).tolist())
                assert sum(v[0] is not None for v in curve)==int(basevalid.sum())
                history=go.Scatter3d(x=[v[0] for v in curve],y=[v[1] for v in curve],z=[v[2] for v in curve],mode='lines',connectgaps=False,
                    name='基站记录位置曲线 '+serial,legendgroup='station_history_'+serial,showlegend=ri==0,visible='legendonly',line=dict(color=station_color,width=2),
                    hovertemplate=serial+' · 第'+run.name+'轮记录位置<br>%{x:.3f}, %{y:.3f}, %{z:.3f} mm<extra></extra>')
                for tr,default in [(marker,True),(axes_trace,True),(history,'legendonly')]:
                    alltraces[frame].append(tr);allruns[frame].append(run.name);alldefaults[frame].append(default);copy=go.Scatter3d(tr)
                    copy.showlegend=frame==0 and bool(tr.showlegend);indices.append((len(fig.data),run.name));defaults.append(default);fig.add_trace(copy,row=1,col=frame+1)
                clouds[frame].append(np.array([pos]+[(pos+pose[:3,k]*150).tolist() for k in range(3)]))
                axes[frame].scatter(*pos,color=station_color,s=18,marker='s');
                if ri==0:axes[frame].text(*pos,' '+serial.replace('LHB-',''),fontsize=7)
        station_arrays={}
        for frame,values in baseposes.items():
            for serial,(SS,vv) in values.items():station_arrays['T_'+frame+'_'+serial]=SS;station_arrays['valid_'+frame+'_'+serial]=vv
        np.savez_compressed(target/'station_poses.npz',sample_index=idx,time_relative_s=t,**station_arrays)
        common=vg&vgs;item['raw_vs_standing_position_max_mm']=float(np.linalg.norm(G[common,:3,3]-GS[common,:3,3],axis=1).max()*1000) if common.any() else None
        audit.append(item);print(run.name,{k:v['plotted_points'] for k,v in item['frames'].items()},flush=True)
    clouds=[np.concatenate(v) for v in clouds];radius=max(float(np.ptp(v,axis=0).max()) for v in clouds)*.55;scenes=[]
    for frame,(cloud,ax) in enumerate(zip(clouds,axes)):
        center=(cloud.min(0)+cloud.max(0))/2;ranges=[[float(v-radius),float(v+radius)] for v in center]
        scene=dict(aspectmode='cube',xaxis=dict(title='X (mm)',range=ranges[0]),yaxis=dict(title='Y (mm)',range=ranges[1]),zaxis=dict(title='Z (mm)',range=ranges[2]),camera=dict(eye=dict(x=1.45,y=1.45,z=.9)))
        scenes.append(scene);fig.update_layout(**{['scene','scene2','scene3'][frame]:scene})
        ax.set_xlim(ranges[0]);ax.set_ylim(ranges[1]);ax.set_zlim(ranges[2]);ax.set_box_aspect((1,1,1));ax.view_init(elev=23,azim=40)
        ax.set(title=['Raw world','Standing world','Station '+cfg['reference_station']][frame],xlabel='X (mm)',ylabel='Y (mm)');ax.text2D(-.02,.5,'Z (mm)',transform=ax.transAxes,rotation=90)
    ids=[i for i,r in indices];buttons=[dict(label='全部轮次',method='restyle',args=[dict(visible=defaults),ids])]
    for run in cfg['_runs']:buttons.append(dict(label='第'+run.name+'轮',method='restyle',args=[dict(visible=[default if r==run.name else False for (i,r),default in zip(indices,defaults)]),ids]))
    fig.update_layout(title=cfg['camera_id']+'｜tracker原始世界坐标与基站参考轨迹',height=790,margin=dict(t=145,l=0,r=0,b=0),legend=dict(orientation='h',groupclick='togglegroup'),
        updatemenus=[dict(buttons=buttons,x=.01,y=1.14),dict(type='buttons',direction='right',x=.22,y=1.14,buttons=[
            dict(label='显示关键点编号',method='restyle',args=[dict(mode='markers+text'),keyindices]),dict(label='隐藏编号',method='restyle',args=[dict(mode='markers'),keyindices])])])
    intro='<div style="font:16px/1.7 system-ui;padding:16px"><a href="index.html">返回当前标定结果</a> · <a href="tracker_world_raw.html">Raw单独窗口</a> · <a href="tracker_world_standing.html">Standing单独窗口</a> · <a href="tracker_world_station_comparison.html">三窗口对照</a> · <a href="station_world_positions.csv">基站坐标表</a><br>Raw/Standing直接读取原始JSONL相应字段；右窗沿用现有raw基站参考轨迹。单位mm；同色tracker线表示同轮，方形S起始、菱形E返回。各站默认标记取各轮首个tracker与各站raw/standing共同有效的同一记录，坐标轴长150mm；悬停查看序列号、时间与坐标。图例“基站记录位置曲线”可显示整轮基站位置记录的变化，不能据此断言基站物理移动。<br>三窗等坐标跨度，无配准/平滑/抽稀，缺失断线，基站A在右窗原点。各世界系保留全部自身有效tracker采样；关键点沿用原平均窗口，缺失不补位。默认可通过下拉只看某一轮，减少基站标记重叠。</div>'
    if cfg.get('tracking_result_required') is not None:intro+='<p>本批严格有效性：Tracker与对应Station均须原布尔有效、矩阵有限且tracking_result=200（Running_OK）。101即使布尔有效也不参加轨迹与窗口均值，无效处断线。</p>'
    intro+='<p id="world-frame-markers-guide" style="font:16px/1.7 system-ui;padding:12px;background:#eef5ff">'+FRAME_DESCRIPTION+'</p>'
    add_reference_frames(fig,{'scene':'Raw','scene2':'Standing','scene3':cfg['reference_station']})
    (out/'tracker_world_station_comparison.html').write_text(fig.to_html(include_plotlyjs=True,config=dict(displaylogo=False,scrollZoom=True)).replace('<body>','<body>'+intro,1))
    for frame,filename in [(0,'tracker_world_raw.html'),(1,'tracker_world_standing.html')]:
        standalone=go.Figure(alltraces[frame]);n=len(standalone.data);buttons=[dict(label='全部轮次',method='restyle',args=[dict(visible=alldefaults[frame])])]
        for ri,run in enumerate(cfg['_runs']):buttons.append(dict(label='第'+run.name+'轮',method='restyle',args=[dict(visible=[default if r==run.name else False for r,default in zip(allruns[frame],alldefaults[frame])])]))
        standalone.update_layout(title=cfg['camera_id']+'｜tracker直接记录于'+names[frame],scene=scenes[frame],height=850,legend=dict(groupclick='togglegroup'),updatemenus=[dict(buttons=buttons,x=.01,y=1.12)])
        add_reference_frames(standalone,{'scene':['Raw','Standing'][frame]})
        (out/filename).write_text(standalone.to_html(include_plotlyjs=True,config=dict(displaylogo=False,scrollZoom=True)).replace('<body>','<body>'+intro,1))
    axes[-1].legend(fontsize=7);static.suptitle(cfg['camera_id']+' | Full recorded tracker paths: Raw world / Standing world / Station reference\nIdentical axis span; original coordinates; no registration or smoothing',fontsize=14)
    static.subplots_adjust(left=.025,right=.98,top=.85,bottom=.06,wspace=.12);static.savefig(out/'tracker_world_station_comparison.png',dpi=160,bbox_inches='tight');plt.close(static)
    assert all(p.sha(Path(f))==sha for f,sha in protected.items())
    metadata=dict(camera_id=cfg['camera_id'],reference_station=cfg['reference_station'],source_frames=['raw','standing'],runs=audit,
        source_files_sha256=protected,no_handeye_recalibration=True,all_saved_calibration_and_station_data_unchanged=True,
        all_native_samples_and_gaps_verified=True,identical_axis_span_mm=float(fig.layout.scene.xaxis.range[1]-fig.layout.scene.xaxis.range[0]),
        static_png_axis_span_mm=radius*2,reference_origin_axes_length_mm=300,
        world_pose_directory=str(worldroot),script_sha256=p.sha(Path(__file__)),reference_markers_script_sha256=p.sha(Path(__file__).with_name('world_frame_markers.py')))
    for row in station_rows:
        from scipy.spatial.transform import Rotation
        row['quaternion_xyzw']=Rotation.from_matrix(row['rotation_matrix']).as_quat().tolist()
    p.save(out/'station_world_positions.json',dict(position_definition='First joint-valid sample in each run, same source sample for all frames and stations',position_unit='mm',rows=station_rows))
    p.write_csv(out/'station_world_positions.csv',[{k:v for k,v in r.items() if k not in ['quaternion_xyzw','rotation_matrix','T_frame_station']} for r in station_rows])
    metadata.update(station_reference_sample_policy='first tracker+all recorded stations raw/standing common-valid record per run',station_marker_count=len(station_rows),
        full_station_poses_saved=True,calibration_mean_origin_not_used_for_station_markers=True)
    p.save(out/'tracker_world_visualization.json',metadata);shutil.copy2(Path(__file__),out/'scripts_snapshot'/Path(__file__).name)
    shutil.copy2(Path(__file__).with_name('world_frame_markers.py'),out/'scripts_snapshot'/'world_frame_markers.py')
    home=out/'index.html';html=home.read_text()
    if 'tracker_world_station_comparison.html' not in html:
        links='<p><a href="tracker_world_raw.html">Raw世界tracker轨迹</a> · <a href="tracker_world_standing.html">Standing世界tracker轨迹</a> · <a href="tracker_world_station_comparison.html">世界/基站三窗口对照</a></p>'
        home.write_text(html.replace('</nav>','</nav>'+links,1))
    doc=out/'处理流程与结果.md';text=doc.read_text()
    if 'tracker_world_station_comparison.html' not in text:doc.write_text(text+'\n\n## 原始世界坐标系下tracker轨迹\n\n[Raw世界轨迹](tracker_world_raw.html) · [Standing世界轨迹](tracker_world_standing.html) · [与默认基站参考的三窗口对照](tracker_world_station_comparison.html)。世界轨迹直接读取各记录devices[tracker].raw/standing矩阵的平移，未减基站或进行配准；失效处断线、全部有效采样保留，含S/E。原手眼外参和基站参考输入未改变。raw和standing是OpenVR分别命名的跟踪空间；此图不保证其跨轮原点始终不变或代表外部测量真值。两种世界位姿及有效性另存data中的tracker_world目录，来源哈希及核验见tracker_world_visualization.json。\n')
    from add_tracker_keyframe_axes import apply_config
    apply_config(cfgfile,scope='world')
    print(out/'tracker_world_station_comparison.html',flush=True)


if __name__=='__main__':main()
