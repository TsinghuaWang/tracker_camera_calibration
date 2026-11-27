#!/usr/bin/env python3
"""Package a configured single-camera main-pipeline batch and all its visualizations."""
import argparse
import html
import json
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import handeye_pipeline as p
from plot_tracker_station_batch import load_run, reference_traces


def url(file,base):return os.path.relpath(file,base)


def page(title,body):
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+html.escape(title)+'''</title><style>body{font:16px/1.7 system-ui;max-width:1280px;margin:30px auto;padding:0 24px;color:#234}a{color:#16738f}img{max-width:100%;height:auto}table{width:100%;border-collapse:collapse;margin:18px 0}td,th{border:1px solid #ccd;padding:8px;text-align:left}.note{padding:14px;background:#edf3f8}nav{display:flex;gap:16px;flex-wrap:wrap}details{margin:15px 0}</style><h1>'''+html.escape(title)+'</h1>'+body+'</html>'


def motion_views(cfg,data,out):
    import plotly.graph_objects as go
    from plotly.colors import qualitative
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    figstatic=plt.figure(figsize=(11,9));ax=figstatic.add_subplot(111,projection='3d');points=[]
    for open_only,name in [(False,'tracker_trajectories_interactive.html'),(True,'tracker_keyframes_interactive.html')]:
        fig=go.Figure();indices=[];labels=[];key_indices=[]
        for i,d in enumerate(data):
            color=qualitative.Dark24[i%24]
            traces=p.station.run_traces(d,color,True,open_only)
            for j,tr in enumerate(traces):
                if not open_only and j==1:tr.mode='markers';key_indices.append(len(fig.data))
                indices.append(len(fig.data));labels.append(d['run']);fig.add_trace(tr)
            if not open_only:
                curve=np.array([[np.nan]*3 if v[0] is None else v for v in d['curve']],float)
                ax.plot(*curve.T,c=color,lw=.9,label='Run '+d['run']);points.extend(d['xyz'][d['valid']])
                for b in d['boundaries']:
                    if b['status']=='ok':
                        q=np.array(b['T_station_tracker'])[:3,3]*1000;ax.scatter(*q,c=color,s=25,marker='s' if b['name']=='start' else '^')
        for tr in reference_traces(cfg['camera_id']):fig.add_trace(tr)
        buttons=[dict(label='全部轮次',method='restyle',args=[dict(visible=[True]*len(indices)),indices])]
        for d in data:buttons.append(dict(label='只看第'+d['run']+'轮',method='restyle',args=[dict(visible=[r==d['run'] for r in labels]),indices]))
        menus=[dict(buttons=buttons,x=.01,y=1.1)]
        if key_indices:menus.append(dict(type='buttons',direction='right',x=.25,y=1.1,buttons=[
            dict(label='显示关键点编号',method='restyle',args=[dict(mode='markers+text'),key_indices]),
            dict(label='隐藏编号',method='restyle',args=[dict(mode='markers'),key_indices])]))
        fig.update_layout(title=f"{cfg['camera_id']} · {cfg['reference_station']} · "+('关键位姿开放折线' if open_only else '完整tracker轨迹（含S/E）'),
            scene=dict(aspectmode='data',xaxis_title='Station A X (mm)',yaxis_title='Station A Y (mm)',zaxis_title='Station A Z (mm)'),
            height=900,margin=dict(t=130,l=0,r=0,b=10),legend=dict(groupclick='togglegroup'),updatemenus=menus)
        text=fig.to_html(include_plotlyjs=True,full_html=True,config=dict(displaylogo=False,scrollZoom=True,responsive=True))
        intro=f'<div style="font:16px/1.7 system-ui;padding:14px 20px"><a href="index.html">返回批次总览</a> · 参考基站{cfg["reference_station"]}本体坐标，单位mm。完整采样不平滑、不配准，失效处断线；S/E单独标记。关键点图只画按编号相邻的示意边，不补首尾边。</div>'
        (out/name).write_text(text.replace('<body>','<body>'+intro,1),encoding='utf-8')
    pts=np.array(points);center=(pts.max(0)+pts.min(0))/2;radius=max(np.ptp(pts,axis=0).max()*.58,50)
    ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius);ax.set_zlim(center[2]-radius,center[2]+radius)
    ax.set_box_aspect((1,1,1));ax.view_init(elev=25,azim=40);ax.set(xlabel='Station A X (mm)',ylabel='Station A Y (mm)',title=f"{cfg['camera_id']} | Complete tracker trajectories | runs {data[0]['run']}-{data[-1]['run']}")
    ax.text2D(-.06,.5,'Station A Z (mm)',transform=ax.transAxes,rotation=90);ax.legend(fontsize=8)
    figstatic.savefig(out/'tracker_trajectories.png',dpi=170,bbox_inches='tight');plt.close(figstatic)


def quality_plots(row,poses,dest):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    numbers=row['used_keyframe_numbers'];closure=row['stationary_board_closure']
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    axes[0,0].plot(numbers,closure['per_keyframe_translation_mm'],'o-',ms=3);axes[0,0].set(title='Board closure translation',ylabel='mm')
    axes[0,1].plot(numbers,closure['per_keyframe_rotation_deg'],'o-',ms=3);axes[0,1].set(title='Board closure rotation',ylabel='deg')
    loo=row['leave_one_keyframe_out']
    if 'per_keyframe' in loo:
        axes[1,0].plot([x['held_out_keyframe'] for x in loo['per_keyframe']],[x['translation_mm'] for x in loo['per_keyframe']],'o-',ms=3)
    else:axes[1,0].text(.05,.5,'Leave-one-out diagnostic failed; see JSON',transform=axes[1,0].transAxes)
    axes[1,0].set(title='Held-out frame board prediction',ylabel='mm')
    good=[x for x in poses if x['kind']=='keyframe' and x['status']=='ok']
    axes[1,1].plot([x['keyframe'] for x in good],[x['reprojection_rms_px'] for x in good],'o-',ms=3)
    axes[1,1].set(title='Camera reprojection RMS (original fisheye pixels)',ylabel='px')
    for ax in axes.ravel():ax.set_xticks(range(1,row['requested_keyframe_count']+1));ax.tick_params(axis='x',labelsize=8);ax.set_xlabel('Original keyframe number');ax.grid(alpha=.2)
    fig.suptitle(f"Run {row['run']} | {len(numbers)} valid pairs | missing {row['missing_keyframe_numbers']}")
    fig.savefig(dest/'quality_diagnostics.png',dpi=170,bbox_inches='tight');plt.close(fig)
    n=row['requested_keyframe_count'];mt=np.full((n,n),np.nan);mr=mt.copy()
    for pair in row['AX_XB_residuals']['pairs']:
        i,j=pair['keyframe_i']-1,pair['keyframe_j']-1
        mt[i,j]=mt[j,i]=pair['translation_mm'];mr[i,j]=mr[j,i]=pair['rotation_deg']
    fig,axes=plt.subplots(1,2,figsize=(14,6.5),constrained_layout=True)
    for ax,m,title,unit in [(axes[0],mt,'AX=XB translation residual','mm'),(axes[1],mr,'AX=XB rotation residual','deg')]:
        im=ax.imshow(m,cmap='magma',vmin=0);ax.set_xticks(range(n),range(1,n+1));ax.set_yticks(range(n),range(1,n+1));ax.tick_params(labelsize=8);ax.set(title=title,xlabel='Keyframe j',ylabel='Keyframe i');fig.colorbar(im,ax=ax,label=unit)
    fig.savefig(dest/'pair_residuals.png',dpi=170,bbox_inches='tight');plt.close(fig)


def station_audit_plot(out):
    file=out/'station_geometry_audit.json'
    if not file.is_file():return
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    data=p.load(file);rows=data['runs'];x=np.arange(len(rows))
    fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True,constrained_layout=True)
    for ax,field,title,unit in [(axes[0],'mean_baseline_length_mm','Recorded A-to-B distance','mm'),
        (axes[1],'relative_translation_rms_mm','Within-run A-to-B translation scatter','mm'),
        (axes[2],'relative_rotation_rms_deg','Within-run A-to-B rotation scatter','deg')]:
        ax.plot(x,[r[field] for r in rows],'o-',c='#277b9b',ms=4);ax.axvline(4.5,c='#c17643',ls='--',lw=1)
        ax.axvspan(-.4,4.5,color='#ddd',alpha=.35);ax.set(title=title,ylabel=unit);ax.grid(alpha=.2)
    axes[-1].set_xticks(x,[r['run'] for r in rows]);axes[-1].set_xlabel('Run; previous arrangement 01-05 | current fixed arrangement 06-15')
    fig.savefig(out/'station_geometry.png',dpi=170,bbox_inches='tight');plt.close(fig)


def run_page(cfg,row,d,out):
    import plotly.graph_objects as go
    dest=out/'runs'/row['run'];dest.mkdir(parents=True,exist_ok=True)
    keydir=cfg['_paths']['keyframes_directory']/row['run'];camdir=cfg['_paths']['camera_poses_directory']/row['run']
    manifest=p.load(keydir/'manifest.json');camera=p.load(camdir/'camera_poses.json');poses=camera['poses']
    copies=[(keydir/'synchronization.png','synchronization.png'),(keydir/'contact_sheet.jpg','keyframes_original.jpg'),
        (camdir/'contact_sheet_rectified.jpg','keyframes_rectified.jpg'),(camdir/'camera_poses_3d.png','camera_poses_3d.png'),
        (d['source']/'trajectory_3d.png','tracker_trajectory_3d.png'),(d['source']/'pose_timeseries.png','tracker_pose_timeseries.png')]
    for source,name in copies:shutil.copy2(source,dest/name)
    for open_only,name in [(False,'tracker_trajectory_interactive.html'),(True,'tracker_keyframes_interactive.html')]:
        fig=go.Figure(p.station.run_traces(d,'#277b9b',True,open_only))
        for tr in reference_traces(cfg['camera_id']):fig.add_trace(tr)
        fig.update_layout(title=f"Run {row['run']} · "+('关键位姿（不闭合）' if open_only else '完整tracker轨迹（含S/E）'),
            scene=dict(aspectmode='data',xaxis_title='Station A X (mm)',yaxis_title='Station A Y (mm)',zaxis_title='Station A Z (mm)'),height=820,legend=dict(groupclick='togglegroup'))
        fig.write_html(dest/name,include_plotlyjs=True,config=dict(displaylogo=False,scrollZoom=True))
    quality_plots(row,poses,dest)
    cal=cfg['_paths']['handeye_directory']/row['run'];cl=row['stationary_board_closure'];sync=manifest['synchronization']
    info=f"<p>{row['used_keyframe_count']}/{row['requested_keyframe_count']}有效配对；缺失{row['missing_keyframe_numbers']}；{row['primary_motion_pairs']}组两两运动；板闭合P95 {cl['translation_p95_mm']:.3f} mm / {cl['rotation_p95_deg']:.3f}°。</p>"
    links=f'<nav><a href="../../index.html">批次总览</a><a href="tracker_trajectory_interactive.html">完整tracker交互轨迹</a><a href="tracker_keyframes_interactive.html">关键点交互图</a><a href="{url(cal/"extrinsics.json",dest)}">完整外参</a><a href="{url(cal/"input_poses.json",dest)}">求解输入</a><a href="{url(keydir/"manifest.json",dest)}">关键帧提取记录</a></nav>'
    body=info+links+f'<p>tracker时间=视频PTS+{sync["offset_seconds"]:.6f}s；相关系数{sync["correlation"]:.6f}。未补偿时钟漂移，前后半段最优偏移差{abs(sync["first_half_offset_seconds"]-sync["second_half_offset_seconds"])*1000:.1f}ms。</p>'
    for title,file in [('同步与静止段','synchronization.png'),('逐关键帧误差与重投影','quality_diagnostics.png'),('运动对残差','pair_residuals.png'),
        ('完整tracker与基站坐标','tracker_trajectory_3d.png'),('Tracker位置/姿态时间曲线','tracker_pose_timeseries.png'),('本轮板坐标中的相机位姿','camera_poses_3d.png'),
        ('原始关键帧','keyframes_original.jpg'),('矫正和角点重投影关键帧','keyframes_rectified.jpg')]:body+=f'<h2>{title}</h2><a href="{file}"><img src="{file}" alt="{title}"></a>'
    body+='<h2>每帧原图、矫正图与角点叠加</h2><table><tr><th>编号</th><th>相机状态</th><th>原图</th><th>矫正图</th><th>角点叠加</th></tr>'
    for r in poses:
        if r['kind']!='keyframe':continue
        body+=f'<tr><td>{r["keyframe"]}</td><td>{r["status"]}</td><td><a href="{url(Path(r["source_image"]),dest)}">原图</a></td><td><a href="{url(camdir/r["rectified_image"],dest)}">矫正图</a></td><td><a href="{url(camdir/r["overlay_image"],dest)}">角点叠加</a></td></tr>'
    (dest/'index.html').write_text(page(f"{cfg['camera_id']} 第{row['run']}轮：全流程可视化",body+'</table>'),encoding='utf-8')
    return dict(run=row['run'],manifest=manifest,camera=camera,summary=dict(run=row['run'],used_frames=row['used_keyframe_count'],missing_frames=row['missing_keyframe_numbers'],
        motion_pairs=row['primary_motion_pairs'],offset_s=sync['offset_seconds'],sync_correlation=sync['correlation'],
        half_offset_difference_ms=abs(sync['first_half_offset_seconds']-sync['second_half_offset_seconds'])*1000,
        closure_p95_mm=cl['translation_p95_mm'],closure_p95_deg=cl['rotation_p95_deg'],
        camera_rms_median_px=float(np.median([x['reprojection_rms_px'] for x in poses if x['kind']=='keyframe' and x['status']=='ok'])),
        tx_mm=row['camera_origin_in_tracker_mm'][0],ty_mm=row['camera_origin_in_tracker_mm'][1],tz_mm=row['camera_origin_in_tracker_mm'][2]))


def batch_documentation(cfg,rows,details,out):
    folder=cfg['_paths']['handeye_directory'];rep=p.load(folder/'repeatability_pipeline.json')['tracker_fixed_all_runs'];mean=np.array(rep['T_mean'])
    used=sum(r['used_keyframe_count'] for r in rows);requested=sum(r['requested_keyframe_count'] for r in rows)
    summary=[x['summary'] for x in details];p.write_csv(out/'summary.csv',summary)
    p.save(out/'batch_summary.json',dict(camera_id=cfg['camera_id'],runs=[r['run'] for r in rows],reference_station=cfg['reference_station'],
        retained_all_runs=True,pair_mode='all',requested_frames=requested,used_frames=used,missing_frames=requested-used,
        repeatability=rep,station_fixed_within_and_across_selected_runs=cfg.get('station_fixed_across_selected_runs'),
        station_relocation_note=cfg.get('station_relocation_note'),per_run=summary))
    p.save(out/'mean_extrinsics.json',dict(camera_id=cfg['camera_id'],camera_serial=cfg['camera_serial'],tracker_serial=cfg['tracker_serial'],
        convention='p_tracker = T_tracker_camera @ p_camera',translation_unit='m',quaternion_order='xyzw',
        T_tracker_camera=mean.tolist(),T_camera_tracker=p.math.inverse(mean).tolist(),translation_mm=(mean[:3,3]*1000).tolist(),
        quaternion_xyzw=Rotation.from_matrix(mean[:3,:3]).as_quat().tolist(),run_count=len(rows),
        interpretation='Independent run mean for repeatability; all configured runs included; not external truth'))
    md=f'''# {cfg['camera_id']} 第{rows[0]['run']}–{rows[-1]['run']}轮：主版本手眼标定

## 批次与基站布置

来源为{cfg['paths']['raw_camera_directory']}中的第{rows[0]['run']}–{rows[-1]['run']}轮，共{len(rows)}轮。{cfg.get('station_relocation_note','本批独立计算统计，不与其他日期或基站布置的数据混合，也不对各轮tracker轨迹强制配准。')}

相机{cfg['camera_serial']}，tracker {cfg['tracker_serial']}，参考基站{cfg['reference_station']}。所有轮次保留，采用主版本全部两两运动约束；没有应用删跳变/离群轮次、基站切换、standing位置相减或相邻N−1边的副本方法。

## 实际处理流程

1. 核对各轮job中的设备序列号、视频{cfg["_intrinsics"]["image_size"][0]}×{cfg["_intrinsics"]["image_size"][1]}、相机鱼眼K/D及板参数。6×6 AprilTag36h11，标签外黑边55mm、间距16.5mm、pitch71.5mm、borderBits2。原始采集文件、内参和设置的SHA256保存在source_files_sha256.json。
2. 约10Hz扫描视频，背景光流阈值4px/s和最短0.65s检测静止段；排除起始和返回等待，保留{cfg["expected_keyframes"]}个中途位姿。以相机/原始tracker转动速率相关性估计每轮常数时间偏移，50ms粗搜、2ms细搜；正式时间比例固定1。记录前后半段和仿射时钟诊断，未把2ms搜索步长当作同步精度。
3. 优先选择静止段中点附近原始视频帧，正常要求距离运动边界≥0.2s。tracker最近有效样本与转换后的目标时间差≤25ms；允许受记录的配对退让。原窗口通常±0.25s，裁剪到静止段及连续有效记录。原始图、来源帧号、PTS、时差、窗口样本及图片哈希均记录。
4. 用{cfg['camera_id']}鱼眼内参输出矫正图；相机位姿在原始鱼眼图上检测并细化角点，反投影归一化后IPPE/ITERATIVE初始化，再按原始鱼眼像素重投影Huber细化；输出T_camera_board、逆矩阵、角点和叠加图。不是对矫正图重复施加鱼眼畸变。
5. 同一JSONL记录逐样本计算`H(t)=inverse(T_raw_station(t)) @ T_raw_tracker(t)`，含完整旋转和平移；tracker与基站均须connected/pose_valid/usable且矩阵有限。先逐样本转换，再在同一静止窗口对平移及SO(3)旋转求均值。不冻结基站、不仅减位置、不混用standing、不跨无效记录插值。
6. 每轮独立以`A_ij=inverse(H_j)@H_i`、`B_ij=C_j@inverse(C_i)`构造所有i<j，Park旋转SVD+平移线性最小二乘求AX=XB。完整{cfg["expected_keyframes"]}帧{cfg["expected_keyframes"]*(cfg["expected_keyframes"]-1)//2}组相关约束，实际N帧用N(N−1)/2，不将这些边当作独立观测。单轮标定板固定，允许轮间板位置不同。
7. 保留全部{cfg["expected_keyframes"]}帧编号及缺失标记，按本批已授权策略只用有效相机/tracker/基站配对；不插值补位，不自动删除残差较大轮次。执行OpenCV Park独立检查、同样样本raw/冻结基站不变性对照、逐帧留一、相邻边与最近单样本敏感性、AX−XB残差和板闭合。

## 结果

保留{requested}个正式关键帧记录，实际有效配对{used}帧，缺失{requested-used}帧，全部{len(rows)}轮计入统计。

T_tracker_camera表示camera→对应tracker。均值（平移m）：

```text
{np.array2string(mean,precision=9,suppress_small=True)}
```

位置均值/mm：{(mean[:3,3]*1000).tolist()}；四元数xyzw：{Rotation.from_matrix(mean[:3,:3]).as_quat().tolist()}。

跨轮位置RMS **{rep['position_rms_about_mean_mm']:.6f}mm**，旋转RMS **{rep['rotation_rms_about_mean_deg']:.6f}°**。最大两两平移 **{str(rep.get('max_translation_pair',{}).get('translation_mm','不可评估（仅一轮）'))}**，旋转 **{str(rep.get('max_rotation_pair',{}).get('rotation_deg','不可评估（仅一轮）'))}**。两两平移单位mm，旋转单位°；只有一轮时到自身均值的RMS为0，不构成跨轮重复性评估。

位置RMS是各轮相机原点到平均位置的三维距离RMS；旋转RMS是到Rotation.mean()平均旋转的最短角RMS，分母均为轮数。板闭合P95是本轮各帧H_i X C_i到该轮平均板位姿的误差95%分位数，NumPy默认线性插值。指标描述重复性与内部一致性，不是绝对精度。

| 轮次 | 有效帧 | 缺失编号 | 运动对数 | 同步偏移/s | 相关性 | 板闭合P95/mm | 板闭合P95/° |
|---|---:|---|---:|---:|---:|---:|---:|
'''
    if cfg.get('tracking_result_required') is not None:
        md=md.replace('## 实际处理流程','## 实际处理流程\n\n本批另要求所有Tracker/Station记录tracking_result=200（Running_OK），贯穿时间对齐、提帧/中段窗口、Raw/Standing和逐样本站参考；布尔有效的101也排除，不插值或使用失效矩阵补位。旧配置未指定该项时沿用原规则。')
    for r in summary:md+=f"| {r['run']} | {r['used_frames']} | {r['missing_frames']} | {r['motion_pairs']} | {r['offset_s']:.6f} | {r['sync_correlation']:.6f} | {r['closure_p95_mm']:.4f} | {r['closure_p95_deg']:.4f} |\n"
    md+='\n## 全部可视化入口\n\n[主程序同版式报告](handeye_station_STATION_REFERENCE/index_pipeline.html) · [固定tracker：相机外参](handeye_station_STATION_REFERENCE/tracker_fixed_pipeline.html) · [固定camera：tracker外参](handeye_station_STATION_REFERENCE/camera_fixed_pipeline.html) · [完整tracker轨迹](tracker_trajectories_interactive.html) · [关键点开放折线](tracker_keyframes_interactive.html)\n\n![外参波动与闭合](handeye_station_STATION_REFERENCE/fluctuations_pipeline.png)\n\n![完整tracker轨迹](tracker_trajectories.png)\n\n'
    for r in summary:md+=f"- [第{r['run']}轮完整诊断页](runs/{r['run']}/index.html)：时间同步、原始/矫正关键帧、角点叠加、相机板系位姿、tracker完整/关键点交互轨迹、XYZ/旋转时间曲线、逐帧误差和运动对残差热图。\n"
    md+=f'''\n## 配置与复现

批次配置：{cfg['_config_file']}。派生图像及位姿按配置保存于data/{cfg['camera_id']}，所有报告、交互图、关键帧总览图与误差图打包于本结果目录；逐帧高清原图/矫正图通过诊断页链接到派生数据，不重复复制。主程序完整矩阵与输入位于handeye_station_LHB-A38BF5AB各轮目录，另有均值完整矩阵mean_extrinsics.json、逐轮表summary.csv。

```sh
python scripts/handeye_pipeline.py --config {os.path.relpath(cfg['_config_file'],p.PROJECT)} --stage all
python scripts/report_handeye_single_batch.py --config {os.path.relpath(cfg['_config_file'],p.PROJECT)}
```

raw中基站记录的变化可能包含跟踪估计/世界参考更新，不能仅凭记录变化推断发生物理移动。视频/跟踪软件对齐不代表曝光级硬同步，局部跳变或漂移仍可能影响结果。
'''
    if (out/'station_geometry_audit.json').is_file():
        md+='\n## 基站布置记录对照\n\n[两站相对几何审计](station_geometry_audit.json)按同一raw记录计算inverse(T_raw_A) @ T_raw_B，单独展示旧布置01–05与新布置06–15，不用于重配准tracker轨迹，也不修改手眼输入。该记录同时包含实际布置和跟踪估计误差，不据此识别具体哪一个基站被移动。\n\n![两站记录几何](station_geometry.png)\n'
    if (out/'handeye_world/results.json').exists():
        md+='\n## 标准第6项：原生Standing/Raw手眼对照\n\n同一相机PnP及原中段采样范围，分别直接读取原生T_standing_tracker、T_raw_tracker，按各自有效样本求平移/SO(3)均值，每轮独立Park＋平移最小二乘。输出仍为相机→Tracker外参，不将世界系作为输出传感器坐标系。各站主结果保持逐样本inverse(S_raw)G_raw；原生对照不使用基站位姿。\n\n[全部输入参考手眼对照](reviewed_analysis/handeye_camera.html) · [Standing/Raw详细结果](handeye_world/index.html) · [闭合/留一P95](handeye_world/errors.html) · [外参波动](handeye_world/repeatability.html) · [原始记录及OpenCV留一核验](handeye_world/independent_verification.json)。标准分析仍为7项，跳变时间轴不在默认流程内，仅在另行请求时运行专项。\n'
    md=md.replace('handeye_station_STATION_REFERENCE',folder.name)
    (out/'处理流程与结果.md').write_text(md,encoding='utf-8')
    table=f'<table><tr><th>轮次</th><th>有效/{cfg["expected_keyframes"]}</th><th>缺失编号</th><th>运动对数</th><th>板闭合P95/mm</th><th>板闭合P95/°</th><th>全流程图</th></tr>'+''.join(
        f'<tr><td>{r["run"]}</td><td>{r["used_frames"]}/{cfg["expected_keyframes"]}</td><td>{r["missing_frames"]}</td><td>{r["motion_pairs"]}</td><td>{r["closure_p95_mm"]:.3f}</td><td>{r["closure_p95_deg"]:.3f}</td><td><a href="runs/{r["run"]}/index.html">全部可视化</a></td></tr>' for r in summary)+'</table>'
    body=f'<p class="note">主版本逐样本使用参考基站{cfg["reference_station"]}完整位姿变换，全部两两运动求解，全部{len(rows)}轮保留。实际有效配对{used}/{requested}帧，缺失{requested-used}帧均保留编号。</p>'
    body+='<nav><a href="handeye_station_STATION_REFERENCE/index_pipeline.html">主程序同版式报告</a><a href="handeye_station_STATION_REFERENCE/tracker_fixed_pipeline.html">固定tracker的相机外参</a><a href="handeye_station_STATION_REFERENCE/camera_fixed_pipeline.html">固定camera的tracker外参</a><a href="tracker_trajectories_interactive.html">完整tracker轨迹</a><a href="tracker_keyframes_interactive.html">关键点开放折线</a></nav>'
    body+=f'<p>跨轮位置RMS <strong>{rep["position_rms_about_mean_mm"]:.4f}mm</strong>；旋转RMS <strong>{rep["rotation_rms_about_mean_deg"]:.4f}°</strong>。仅表示重复性与内部一致性。</p><p><a href="mean_extrinsics.json">均值完整矩阵</a> · <a href="handeye_station_STATION_REFERENCE/extrinsics_pipeline.csv">逐轮外参表</a> · <a href="summary.csv">逐轮质量与同步表</a> · <a href="处理流程与结果.md">详细说明</a> · <a href="verification.json">独立检查和来源哈希</a></p>'+table
    body+='<h2>外参波动与板闭合</h2><img src="handeye_station_STATION_REFERENCE/fluctuations_pipeline.png" alt="外参波动和板闭合"><h2>本批完整Tracker轨迹</h2><a href="tracker_trajectories_interactive.html"><img src="tracker_trajectories.png" alt="第06至15轮完整轨迹"></a>'
    if (out/'station_geometry_audit.json').is_file():body+='<h2>基站布置记录对照</h2><p>仅展示旧/新布置的记录几何，不用于配准轨迹或改写输入。<a href="station_geometry_audit.json">审计数值</a></p><img src="station_geometry.png" alt="基站布置与记录散布">'
    body=body.replace('handeye_station_STATION_REFERENCE',folder.name).replace('第06至15轮完整轨迹',f'第{rows[0]["run"]}至{rows[-1]["run"]}轮完整轨迹')
    (out/'index.html').write_text(page(f"{cfg['camera_id']} 第{rows[0]['run']}–{rows[-1]['run']}轮：主版本结果与全部可视化",body),encoding='utf-8')
    return rep


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True,type=Path);args=parser.parse_args()
    cfg=p.read_configuration(p.path(str(args.config)));folder=cfg['_paths']['handeye_directory'];out=folder.parent;rows=p.load(folder/'extrinsics_all_runs.json')['results']
    before={str(f):p.sha(f) for f in [folder/'extrinsics_all_runs.json',folder/'repeatability_pipeline.json',folder/'verification_pipeline.json']}
    data=[];details=[]
    for row in rows:
        d=load_run(cfg['_paths']['station_poses_directory'],row['run']);data.append(d);details.append(run_page(cfg,row,d,out))
        print(f"REPORT-RUN {row['run']}: complete visualizations",flush=True)
    motion_views(cfg,data,out);station_audit_plot(out);rep=batch_documentation(cfg,rows,details,out)
    for f,digest in before.items():assert p.sha(Path(f))==digest
    # Check all embedded full-trajectory samples agree with the stored NPZ arrays.
    text=(out/'tracker_trajectories_interactive.html').read_text();tail=text[text.rindex('Plotly.newPlot(')+len('Plotly.newPlot('):].lstrip()
    decoder=json.JSONDecoder();_,end=decoder.raw_decode(tail);traces,_=decoder.raw_decode(tail[end:].lstrip()[1:].lstrip());total=0
    for i,d in enumerate(data):
        tr=traces[i*4];points=np.array([q for q in zip(tr['x'],tr['y'],tr['z']) if q[0] is not None]);assert np.array_equal(points,d['xyz'][d['valid']]);total+=len(points)
    protected=p.load(out/'prior_outputs_sha256.json') if (out/'prior_outputs_sha256.json').is_file() else {}
    assert all(p.sha(Path(f))==digest for f,digest in protected.items())
    originals=p.load(out/'source_files_sha256.json') if (out/'source_files_sha256.json').is_file() else {}
    assert all(p.sha(Path(f))==digest for f,digest in originals.items())
    p.save(out/'verification.json',dict(all_requested_runs=[r['run'] for r in rows],all_runs_retained=True,
        primary_calibration_unchanged_by_reporting=True,embedded_trajectory_points_match_saved_npz=True,total_plotted_points=total,
        source_files_unchanged=True,source_files_sha256=originals,prior_results_unchanged=True,prior_results_sha256=protected,
        pipeline_verification_file=str(folder/'verification_pipeline.json'),report_script_sha256=p.sha(Path(__file__))))
    snap=out/'scripts_snapshot';snap.mkdir(exist_ok=True)
    for f in [Path(__file__),p.PROJECT/'scripts/handeye_pipeline.py',p.PROJECT/'scripts/legacy_c1/calibrate_handeye_19.py',
        p.PROJECT/'scripts/legacy_c1/extract_static_keyframes.py',p.PROJECT/'scripts/legacy_c1/estimate_camera_poses.py',p.PROJECT/'scripts/legacy_c1/plot_tracker_station_trajectories.py']:
        (snap/f.name).write_bytes(f.read_bytes())
    from add_tracker_keyframe_axes import apply_config
    apply_config(cfg['_config_file'],scope='single_batch')
    print(f"COMPLETE {out/'index.html'}; position RMS={rep['position_rms_about_mean_mm']:.6f}mm, rotation RMS={rep['rotation_rms_about_mean_deg']:.6f}deg",flush=True)


if __name__=='__main__':main()
