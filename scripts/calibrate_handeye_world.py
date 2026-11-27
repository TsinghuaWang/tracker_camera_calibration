#!/usr/bin/env python3
"""Native Standing/Raw hand-eye controls for the standard seven-section report."""
import argparse
import html
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs

import handeye_pipeline as p
from plot_tracker_world_batch import series
from complete_c5_batch_report import STYLE, table

FRAMES = ('standing', 'raw')


def window_samples(row, indices, valid):
    """Reuse the selected middle window; never expand to a different hold."""
    average = (row.get('tracker_pose') or {}).get('static_window_average')
    if not average:
        return np.zeros(len(indices), bool), None
    bounds = [average['first_source_sample_index'], average['last_source_sample_index']]
    return valid & (indices >= bounds[0]) & (indices <= bounds[1]), bounds


def compute(cfg):
    base = cfg['_paths']['handeye_directory'].parent
    out = base/'handeye_world'
    out.mkdir(exist_ok=True)
    source = {}
    results = {frame: [] for frame in FRAMES}

    def load(file):
        source[str(file.relative_to(p.PROJECT))] = p.sha(file)
        return p.load(file)

    for raw in cfg['_runs']:
        manifest_file = cfg['_paths']['keyframes_directory']/cfg['_subdir']/raw.name/'manifest.json'
        camera_file = cfg['_paths']['camera_poses_directory']/cfg['_subdir']/raw.name/'camera_poses.json'
        manifest, camera_data = load(manifest_file), load(camera_file)
        camera = [r for r in camera_data['poses'] if r['kind'] == 'keyframe']
        rows = manifest['keyframes']
        expected = list(range(1, cfg['expected_keyframes']+1))
        p.require([r['keyframe'] for r in rows] == [r['keyframe'] for r in camera] == expected,
                  raw.name+': camera/manifest frame numbers differ')
        raw_file = raw/'tracker/poses.jsonl'
        source[str(raw_file.relative_to(p.PROJECT))] = p.sha(raw_file)
        records = [json.loads(line) for line in raw_file.open()]
        indices = np.array([r['sample_index'] for r in records])
        ns = np.array([int(r['capture_monotonic_ns']) for r in records], np.int64)
        times = (ns-ns[0])*1e-9
        for frame in FRAMES:
            T, valid = series(records, cfg['tracker_serial'], frame, cfg.get('tracking_result_required'))
            quality, tracker_means, cameras, samples = [], [], [], []
            for row, cam in zip(rows, camera):
                take, bounds = window_samples(row, indices, valid)
                reasons = []
                if cam['status'] != 'ok':
                    reasons.append('camera_pose:'+cam['status'])
                if bounds is None:
                    reasons.append('original_middle_window_unavailable')
                elif not take.any():
                    reasons.append('no_valid_'+frame+'_tracker_samples_in_original_window')
                quality.append(dict(keyframe=row['keyframe'], used=not reasons, reasons=reasons,
                                    window_sample_index_bounds=bounds, valid_sample_count=int(take.sum())))
                if reasons:
                    continue
                tracker_means.append(p.math.mean_pose(T[take]))
                cameras.append(p.math.proper_pose(cam['T_camera_board']))
                samples.append(dict(keyframe=row['keyframe'], window_sample_index_bounds=bounds,
                                    sample_indices=indices[take].tolist(), time_relative_s=times[take].tolist(),
                                    sample_count=int(take.sum()), target_tracker_time_s=row['tracker_time_target_relative_s']))
            dest = out/frame/raw.name
            p.save(dest/'keyframe_quality.json', dict(requested_keyframes=len(rows), frames=quality))
            used = [r['keyframe'] for r in quality if r['used']]
            missing = [r['keyframe'] for r in quality if not r['used']]
            p.require(p.allow_missing(cfg) or not missing, f'{raw.name}/{frame}: missing pairs {missing}')
            inp = dict(reference_frame=frame, keyframe_numbers=used, requested_keyframe_numbers=expected,
                       G_world_tracker_m=np.asarray(tracker_means).tolist(), C_camera_board_m=np.asarray(cameras).tolist(),
                       samples=samples, camera_source_file=str(camera_file.relative_to(p.PROJECT)),
                       manifest_source_file=str(manifest_file.relative_to(p.PROJECT)),
                       tracker_source_file=str(raw_file.relative_to(p.PROJECT)),
                       window_definition='Original extraction middle-window bounds; own native validity, no station mask, no interpolation')
            p.save(dest/'input_poses.json', inp)
            row = dict(run=raw.name, reference_frame=frame, camera_id=cfg['camera_id'],
                       requested_keyframe_count=len(rows), used_keyframe_count=len(used), used_keyframe_numbers=used,
                       missing_keyframe_numbers=missing, keyframe_quality=quality, primary_motion_pairs=len(used)*(len(used)-1)//2)
            try:
                p.require(len(used) >= 4, 'Fewer than four valid native tracker/camera pairs')
                G, C = np.array(tracker_means), np.array(cameras)
                X, conditioning = p.math.solve(G, C)
                park = p.math.cv_solution(G, C, cv2.CALIB_HAND_EYE_PARK)
                p.require(np.allclose(X, park, atol=1e-8), 'Independent OpenCV Park mismatch')
                closure = p.math.closure(G, C, X)
                closure['T_world_board_mean'] = closure.pop('T_raw_board_mean')
                closure['T_world_board_each_keyframe'] = closure.pop('T_raw_board_each_keyframe')
                closure.update(reference_frame=frame, keyframe_numbers=used)
                residuals = p.math.pair_residuals(G, C, X)
                for pair in residuals['pairs']:
                    pair['keyframe_i'], pair['keyframe_j'] = used[pair['keyframe_i']-1], used[pair['keyframe_j']-1]
                loo = p.diagnostic(lambda: p.math.leave_one_out(G, C))
                for item in loo.get('per_keyframe', []):
                    item['held_out_keyframe'] = used[item['held_out_keyframe']-1]
                # A constant change of world reference must cancel from relative motions.
                Q = np.eye(4)
                Q[:3,:3] = Rotation.from_rotvec([.4,-.2,.3]).as_matrix()
                Q[:3,3] = [1.2,-.5,.8]
                changed, _ = p.math.solve(Q@G, C)
                p.require(np.allclose(X, changed, atol=1e-8), 'Constant-world-frame invariance failed')
                row.update(status='ok', T_tracker_camera=X.tolist(), T_camera_tracker=p.math.inverse(X).tolist(),
                           translation_unit='m', quaternion_order='xyzw',
                           camera_origin_in_tracker_mm=(X[:3,3]*1000).tolist(),
                           quaternion_tracker_camera_xyzw=Rotation.from_matrix(X[:3,:3]).as_quat().tolist(),
                           conditioning=conditioning, stationary_board_closure=closure, AX_XB_residuals=residuals,
                           leave_one_keyframe_out=loo, opencv_park=p.math.difference(X, park),
                           constant_world_frame_control=p.math.difference(X, changed))
            except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
                row.update(status='failed', reason=str(error))
            p.save(dest/'extrinsics.json', row)
            results[frame].append(row)
            print('WORLD HANDEYE', frame, raw.name, row['status'], len(used), flush=True)
    summaries = []
    for frame, rows in results.items():
        ok = [r for r in rows if r['status']=='ok']
        rep = p.repeatability(np.array([r['T_tracker_camera'] for r in ok]), [r['run'] for r in ok]) if ok else None
        row = dict(reference_frame=frame, requested_run_count=len(rows), solved_run_count=len(ok),
                   failed_runs=[dict(run=r['run'],reason=r['reason']) for r in rows if r['status']!='ok'],
                   used_frames=sum(r['used_keyframe_count'] for r in rows),
                   missing_frames=sum(len(r['missing_keyframe_numbers']) for r in rows), repeatability=rep)
        summaries.append(row)
        p.save(out/frame/'extrinsics_all_runs.json', dict(reference_frame=frame, results=rows))
        p.save(out/frame/'repeatability.json', rep)
        if rep:
            mean = np.array(rep['T_mean'])
            p.save(out/frame/'mean_extrinsics.json',dict(reference_frame_of_input=frame, T_tracker_camera=mean.tolist(),
                   T_camera_tracker=p.math.inverse(mean).tolist(), translation_unit='m',
                   convention='camera -> tracker; input world coordinates do not change the output sensor-frame convention'))
    for f in [Path(cfg['_config_file']), p.path(cfg['board_config_file']), cfg['_paths']['intrinsics_file']]:
        source[str(f.relative_to(p.PROJECT))] = p.sha(f)
    p.save(out/'results.json', dict(frames=summaries, method='Park rotation SVD + linear translation, all pairwise relative motions; independent per run',
                                  original_station_solutions_unchanged=True, source_sha256=source))
    p.save(out/'verification.json', dict(status='passed' if all(r['status']=='ok' for rows in results.values() for r in rows) else 'completed_with_failures',
                                       source_sha256=source, source_scripts_sha256={str(f.relative_to(p.PROJECT)):p.sha(f) for f in [Path(__file__), p.LEGACY/'calibrate_handeye_19.py', p.PROJECT/'scripts/plot_tracker_world_batch.py']},
                                       synthetic=p.math.synthetic_checks(), all_runs_retained=True))
    p.save(out/'config_resolved.json', {k:v for k,v in cfg.items() if not k.startswith('_')})
    shutil.copy2(Path(__file__), out/'calibrate_handeye_world.py')
    return out, results, summaries


def explain(frame, runs):
    return (f'<p>输入参考：<b>{frame.title()}</b>；轮次{", ".join(runs)}。直接读取同一原始记录的'
            f'<code>T_{frame}_tracker</code>，在原提帧中段窗口按有效标记/配置状态码筛选，平移取算术均值、旋转取SO(3)均值。'
            '不减station、不乘station逆矩阵、不跨轮配准。每轮独立构造全部N(N−1)/2个相关运动约束；板只需本轮内固定。'
            '缺失编号保留，失败明确标记，不自动剔除异常轮。</p>'
            '<p>输出始终为X=T_tracker_camera（相机→Tracker），矩阵平移m、图表mm、角度°。'
            '参考世界系的固定平移/旋转理论上会抵消；时变参考和不同有效样本可影响结果。不能由两种解接近就推断世界系绝对稳定。</p>')


def render(out, results, summaries):
    (out/'plotly.min.js').write_text(get_plotlyjs())
    errors = make_subplots(rows=2,cols=2,subplot_titles=['板闭合平移P95 / mm','留一平移P95 / mm','板闭合旋转P95 / °','留一旋转P95 / °'])
    flat = []

    def page(file,title,body):
        file.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style><h1>'+title+'</h1>'+body+'</html>')

    def plot(file,fig,intro):
        fig.update_layout(template='plotly_white')
        prefix='../' if file.parent!=out else ''
        file.write_text(fig.to_html(include_plotlyjs=prefix+'plotly.min.js').replace('<body>','<body><style>'+STYLE+'</style><p><a href="'+prefix+'index.html">返回Standing/Raw手眼对照</a></p>'+intro,1))

    for summary in summaries:
        frame=summary['reference_frame'];rows=results[frame];ok=[r for r in rows if r['status']=='ok'];runs=[r['run'] for r in rows]
        intro=explain(frame,runs)
        for inverse in [False,True]:
            fig=go.Figure();fixed='Camera' if inverse else 'Tracker';moving='Tracker' if inverse else 'Camera'
            fig.add_trace(go.Scatter3d(x=[0],y=[0],z=[0],mode='markers+text',text=['固定'+fixed+'原点O'],marker=dict(size=4,color='black'),name='固定原点'))
            for axis,color in enumerate(['#d62728','#2ca02c','#1f77b4']):
                q=np.eye(3)[axis]*5
                fig.add_trace(go.Scatter3d(x=[0,q[0]],y=[0,q[1]],z=[0,q[2]],mode='lines+text',text=['','+'+'XYZ'[axis]],line=dict(color=color,width=5),name='固定+'+'XYZ'[axis],hoverinfo='skip'))
            for i,row in enumerate(ok):
                T=np.array(row['T_camera_tracker'] if inverse else row['T_tracker_camera']);pos=T[:3,3]*1000;color=['#0072b2','#e69f00','#009e73','#cc79a7','#56b4e9'][i%5]
                fig.add_trace(go.Scatter3d(x=[pos[0]],y=[pos[1]],z=[pos[2]],text=[row['run']],mode='markers+text',marker=dict(size=5,color=color),name='轮次'+row['run'],legendgroup=row['run']))
                for j,col in enumerate(['#d62728','#2ca02c','#1f77b4']):
                    tip=pos+3*T[:3,j]
                    fig.add_trace(go.Scatter3d(x=[pos[0],tip[0]],y=[pos[1],tip[1]],z=[pos[2],tip[2]],mode='lines+text',text=['','+'+'XYZ'[j]],line=dict(color=col,width=3),legendgroup=row['run'],showlegend=False,hoverinfo='skip'))
            fig.update_layout(title=frame.title()+'输入 · 固定'+fixed+'看'+moving,scene=dict(aspectmode='data',xaxis_title=fixed+' X / mm',yaxis_title=fixed+' Y / mm',zaxis_title=fixed+' Z / mm'),height=800,legend=dict(groupclick='togglegroup'))
            note='<p>每个编号点是一轮外参中的'+moving+'原点；轮次用点颜色区分。红/绿/蓝短轴为该传感器+X/+Y/+Z，显示长3mm；固定原点轴长5mm。它们是传感器相对位姿，不是世界轨迹。'
            note+=('矩阵为X⁻¹，原点为−R_Xᵀt_X。' if inverse else '矩阵为X，原点为t_X。')+'</p>'
            plot(out/frame/('camera_fixed.html' if inverse else 'tracker_fixed.html'),fig,intro+note)
        for r,c,key,block in [(1,1,'translation_p95_mm','stationary_board_closure'),(1,2,'translation_p95_mm','leave_one_keyframe_out'),(2,1,'rotation_p95_deg','stationary_board_closure'),(2,2,'rotation_p95_deg','leave_one_keyframe_out')]:
            errors.add_trace(go.Scatter(x=runs,y=[row.get(block,{}).get(key) for row in rows],name=frame.title(),legendgroup=frame,showlegend=r==c==1,line=dict(color='#0072b2' if frame=='standing' else '#d55e00'),mode='lines+markers',connectgaps=False),row=r,col=c)
        heat=make_subplots(rows=2,cols=2,subplot_titles=['逐帧闭合平移 / mm','逐帧留一平移 / mm','逐帧闭合旋转 / °','逐帧留一旋转 / °'])
        for r,c,block,unit in [(1,1,'stationary_board_closure','translation_mm'),(1,2,'leave_one_keyframe_out','translation_mm'),(2,1,'stationary_board_closure','rotation_deg'),(2,2,'leave_one_keyframe_out','rotation_deg')]:
            Z=[]
            for row in rows:
                z=[None]*row['requested_keyframe_count']
                if row['status']=='ok':
                    if block=='stationary_board_closure':
                        for number,value in zip(row['used_keyframe_numbers'],row[block]['per_keyframe_'+unit]):z[number-1]=value
                    else:
                        for item in row[block].get('per_keyframe',[]):z[item['held_out_keyframe']-1]=item.get(unit)
                Z.append(z)
            heat.add_trace(go.Heatmap(z=Z,x=list(range(1,rows[0]['requested_keyframe_count']+1)),y=runs,hoverongaps=False,colorscale='YlOrRd',showscale=False),row=r,col=c)
        heat.update_layout(height=850);heat.update_xaxes(title_text='关键帧编号');heat.update_yaxes(title_text='轮次')
        plot(out/frame/'keyframe_errors.html',heat,intro+'<p>热图每格为本轮一帧的误差；缺失留空。闭合对比G_i X C_i与本轮平均板位姿；留一去掉该帧后重新求解，用其余帧平均板位姿评估留出帧。颜色越深误差越大，各窗独立色域，仅看数字比较。均为一致性检查，不是外部真值误差。</p>')
        for row in rows:
            item=dict(reference_frame=frame,run=row['run'],status=row['status'],used_frames=row['used_keyframe_count'],missing_keyframes=';'.join(map(str,row['missing_keyframe_numbers'])),motion_pairs=row['primary_motion_pairs'])
            for name,block in [('closure','stationary_board_closure'),('loo','leave_one_keyframe_out'),('ax_xb','AX_XB_residuals')]:
                for key in ['translation_p95_mm','rotation_p95_deg']:item[name+'_'+key]=row.get(block,{}).get(key)
            flat.append(item)
        body=intro+'<p><a href="tracker_fixed.html">固定Tracker看相机</a> · <a href="camera_fixed.html">固定相机看Tracker</a> · <a href="keyframe_errors.html">逐帧闭合/留一热图</a> · <a href="../errors.html">两系逐轮误差对照</a> · <a href="mean_extrinsics.json">平均外参</a> · <a href="repeatability.json">跨轮重复性</a> · <a href="extrinsics_all_runs.json">全部外参</a></p>'
        body+=table(['轮次','状态','有效帧','缺失编号','运动约束数','外参及诊断','实际采样输入'],[[row['run'],row['status'],row['used_keyframe_count'],row['missing_keyframe_numbers'],row['primary_motion_pairs'],f'<a href="{row["run"]}/extrinsics.json">矩阵/闭合/留一/条件数</a>',f'<a href="{row["run"]}/input_poses.json">样本来源</a>'] for row in rows])
        page(out/frame/'index.html',frame.title()+'原生世界位姿手眼标定', '<a href="../index.html">返回两系对照</a>'+body)
    errors.update_layout(height=850);errors.update_xaxes(title_text='轮次')
    plot(out/'errors.html',errors,'<p>每点是一轮内有效关键帧误差的P95（95%分位，线性插值）；颜色区分Standing/Raw输入，不同真实位置不混合统计。闭合：G_i X C_i相对本轮平均板位姿；留一：每次删帧重求解后检查留出帧。缺失/失败留空。平移mm，旋转°；均非外部精度。<a href="error_statistics.csv">数据表</a></p>')
    p.write_csv(out/'error_statistics.csv',flat)
    trend=make_subplots(rows=2,cols=2,subplot_titles=['Standing：外参位置相对本组均值 / mm','Raw：外参位置相对本组均值 / mm','Standing：外参旋转到均值 / °','Raw：外参旋转到均值 / °'])
    for col,s in enumerate(summaries,1):
        ok=[r for r in results[s['reference_frame']] if r['status']=='ok']
        if not ok:continue
        rep=s['repeatability'];T=np.array([r['T_tracker_camera'] for r in ok]);mean=np.array(rep['T_mean']);runs=[r['run'] for r in ok]
        for j,color in enumerate(['#d62728','#2ca02c','#1f77b4']):
            trend.add_trace(go.Scatter(x=runs,y=(T[:,j,3]-mean[j,3])*1000,name='XYZ'[j],legendgroup='XYZ'[j],showlegend=col==1,line=dict(color=color),mode='lines+markers'),row=1,col=col)
        angles=(Rotation.from_matrix(mean[:3,:3]).inv()*Rotation.from_matrix(T[:,:3,:3])).magnitude()*180/np.pi
        trend.add_trace(go.Bar(x=runs,y=angles,name=s['reference_frame']+'旋转',showlegend=False,marker_color='#0072b2'),row=2,col=col)
    trend.update_layout(height=850);trend.update_xaxes(title_text='成功求解轮次')
    plot(out/'repeatability.html',trend,'<p>每点/柱是一轮外参；上图红X、绿Y、蓝Z为相机原点在Tracker中相对本组平移均值的各轴偏差mm；下图是该轮旋转到本组SO(3)均值的最短角°。Standing/Raw分别求均值。失败轮在总表保留并明确记录，此图只绘成功解；线仅帮助看轮次变化。RMS分母为成功轮数，不能视为绝对误差。</p>')
    body='<p><a href="../reviewed_analysis/handeye_camera.html">返回第6项：各基站＋Standing＋Raw总对照</a></p>'
    body+='<p>两组结果均直接使用原生Tracker世界位姿；同一轮、同一相机PnP、同一提帧中段范围，各表达按自身有效掩码采样。有效样本不强制与station取交集，因此帧数/样本数须一起查看。基站主结果仍为逐样本inverse(S_raw)G_raw。</p>'
    body+=table(['输入坐标','求解/原定轮数','有效/缺失帧','位置RMS / mm','旋转RMS / °','详细结果'],[[s['reference_frame'],f'{s["solved_run_count"]}/{s["requested_run_count"]}',f'{s["used_frames"]}/{s["missing_frames"]}',f'{s["repeatability"]["position_rms_about_mean_mm"]:.6f}' if s['repeatability'] else '未解出',f'{s["repeatability"]["rotation_rms_about_mean_deg"]:.6f}' if s['repeatability'] else '未解出',f'<a href="{s["reference_frame"]}/index.html">外参/空间图/逐帧误差</a>'] for s in summaries])
    body+='<p>跨轮位置RMS=√(Σ||t_r−t_mean||²/R)，旋转RMS取各轮旋转相对SO(3)均值最短角的均方根，分母为成功轮数R；失败轮明确保留，不自动删异常。只有一轮的零自偏差不代表重复性。</p><p><a href="errors.html">Standing/Raw逐轮闭合与留一误差</a> · <a href="repeatability.html">外参跨轮波动图</a> · <a href="error_statistics.csv">误差表</a> · <a href="verification.json">来源/代码哈希及核验</a> · <a href="independent_verification.json">原始记录重建及OpenCV逐帧留一核验</a></p>'
    page(out/'index.html','Standing / Raw原生位姿手眼标定对照',body)
    from explain_html_reports import annotate_file, write_coverage
    write_coverage([annotate_file(file) for file in out.rglob('*.html')],merge=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    cfg=p.read_configuration(p.path(args.config))
    out,results,summaries=compute(cfg)
    render(out,results,summaries)
    from verify_handeye_world import verify
    verify(cfg)
    print('WORLD HANDEYE COMPLETE',out,flush=True)


if __name__=='__main__':
    main()
