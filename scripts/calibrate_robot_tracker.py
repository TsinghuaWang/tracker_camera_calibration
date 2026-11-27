#!/usr/bin/env python3
"""Robot/tracker analysis, invoked by handeye_pipeline.py --stage robot."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/legacy_c1'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import calibrate_handeye_19 as math


def read(p):
    return json.loads(Path(p).read_text())


def save(p, d):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rigid(a, b):
    """Equal-weight position-only SE(3) least squares: b ~= T a."""
    ac, bc = a.mean(0), b.mean(0)
    u, s, vt = np.linalg.svd((a-ac).T @ (b-bc))
    r = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, bc-r @ ac
    assert s[1] > 1e-10, 'Position registration is degenerate'
    return t


def error(a, b):
    e = np.linalg.norm(a-b, axis=-1)*1000
    e = e[np.isfinite(e)]
    if not len(e):
        return dict(count=0)
    return dict(count=len(e), rms_mm=float(np.sqrt(np.mean(e**2))),
                median_mm=float(np.median(e)), p95_mm=float(np.percentile(e, 95)), max_mm=float(e.max()))


def nearest(t, target):
    i = np.clip(np.searchsorted(t, target), 1, len(t)-1)
    return np.where(np.abs(t[i-1]-target) <= np.abs(t[i]-target), i-1, i)


def plot_curve(t, T, valid, gap):
    p = T[:, :3, 3]*1000
    # Explicit NaN separators prevent lines bridging invalid samples or time gaps.
    ans = []
    for i in range(len(t)):
        if i and (not valid[i-1] or t[i]-t[i-1] > gap):
            ans.append([np.nan]*3)
        ans.append(p[i] if valid[i] else [np.nan]*3)
    return np.asarray(ans)


def run(config_file):
    cfg = read(config_file)
    pipe_file = ROOT / cfg['source_pipeline_config']
    pipe = read(pipe_file)
    excluded = cfg.get('excluded_runs', [])
    assert set(excluded).issubset(pipe['runs'])
    pipe['runs'] = [r for r in pipe['runs'] if r not in excluded]
    n = len(pipe['runs'])
    assert n >= 2
    out = ROOT / cfg['output_directory']
    out.mkdir(parents=True, exist_ok=True)
    rd = ROOT / cfg['robot_directory']
    events = [json.loads(l) for l in (rd/'run.jsonl').open()]
    samples = [r for r in events if r['kind'] == 'pose']
    assert all(r['source'] == 'fairino_native' and not r['simulated'] for r in samples)
    assert all(np.allclose(r['tcp_offset'], 0) for r in samples), 'Nonzero TCP offset needs explicit review'
    assert any(r.get('details', {}).get('execution_plan', {}).get('SI_to_controller') ==
               'm/rotvec-rad -> mm/fixed-XYZ-Euler-deg' for r in events), 'Unverified orientation convention'
    rt = np.array([r['elapsed_s'] for r in samples])
    assert np.all(np.diff(rt) > 0)
    v = np.array([r['tcp_pose'] for r in samples])
    E = np.tile(np.eye(4), (len(v), 1, 1))
    E[:, :3, 3], E[:, :3, :3] = v[:, :3], Rotation.from_rotvec(v[:, 3:]).as_matrix()
    starts = {r['details']['step']: r for r in events if r.get('message') == '轨迹指令进入'}
    ends = {r['details']['step']: r for r in events if r.get('message') == '轨迹指令执行完成'}
    result = read(rd/'trajectory_result.json')
    moves = [s for s in result['step_evidence'] if s['payload']['kind'] == 'move' and s['state'] == 'success']
    skipped = [s for s in result['step_evidence'] if s['state'] != 'success']
    holds, hold_records, robot_breaks = [], [], []
    for s in moves[:-1]:
        step = s['step']+1
        assert starts[step]['details']['payload']['kind'] == 'delay'
        a, b = starts[step]['elapsed_s'], ends[step]['elapsed_s']
        mask = (rt >= a+cfg['stationary_margin_s']) & (rt <= b-cfg['stationary_margin_s'])
        assert mask.sum() > 5
        avg = math.mean_pose(E[mask])
        holds.append(avg)
        hold_records.append(dict(point=s['payload']['name'], step=s['step'], start_s=a, end_s=b,
                                 sample_count=int(mask.sum()), sample_indices=np.flatnonzero(mask).tolist(),
                                 T_base_end=avg.tolist(),
                                 translation_scatter=error(E[mask, :3, 3], avg[:3, 3])))
        robot_breaks.extend([a, b])
    robot_breaks.append(float(rt[-1]))
    robot_breaks = np.array(robot_breaks)
    G = np.array(holds[1:])
    assert len(G) == pipe['expected_keyframes'] == 19
    paths = pipe['paths']
    sources = {str(p.relative_to(ROOT)): digest(p) for p in [Path(config_file), pipe_file, *rd.iterdir()] if p.is_file()}
    if cfg.get('exclusion_evidence'):
        evidence = ROOT / cfg['exclusion_evidence']
        sources[str(evidence.relative_to(ROOT))] = digest(evidence)
        baseline = read(evidence)
        save(out/'exclusions.json', dict(excluded_runs=excluded, retained_runs=pipe['runs'],
             reason=cfg['exclusion_rule'], baseline_metrics=[r for r in baseline['per_run'] if r['run'] in excluded],
             baseline_sha256=digest(evidence), original_data_preserved=True))
    run_rows, Hs, Xs, trajectories, mapped, masks = [], [], [], [], [], []
    # Robot clock is used only as a phase parameter, not as synchronized hardware time.
    grid = np.arange(robot_breaks[0], robot_breaks[-1], cfg['phase_sample_step_s'])
    ri = nearest(rt, grid)
    for run_id in pipe['runs']:
        print('ROBOT TRACKER', run_id, flush=True)
        sp = ROOT / paths['station_poses_directory'] / run_id
        mf = ROOT / paths['keyframes_directory'] / run_id / 'manifest.json'
        key_file = sp/'keyframes.json'
        keys = read(key_file)
        H = np.array([r['T_station_tracker'] for r in keys])
        assert H.shape == G.shape and all(r['status'] == 'ok' for r in keys)
        C = np.array([math.inverse(h) for h in H])
        X, diag = math.solve(G, C)
        cross = math.cv_solution(G, C, cv2.CALIB_HAND_EYE_PARK)
        closure = math.closure(G, C, X)
        # X=T_end_tracker, Y=E X inverse(H)=T_base_station.
        row = dict(run=run_id, valid_keyframes=[r['keyframe'] for r in keys], missing=[],
                   T_end_tracker=X.tolist(), T_tracker_end=math.inverse(X).tolist(),
                   quaternion_xyzw=Rotation.from_matrix(X[:3, :3]).as_quat().tolist(),
                   diagnostics=diag, opencv_park_difference=math.difference(X, cross),
                   base_station_closure={k:v for k,v in closure.items() if not k.startswith('T_raw')},
                   T_base_station_mean=closure['T_raw_board_mean'],
                   leave_one_keyframe_out=math.leave_one_out(G, C))
        # Recompute raw means over exactly the main common-valid window samples.
        raw_file = ROOT / paths['raw_camera_directory'] / run_id / 'tracker/poses.jsonl'
        raw_records = [json.loads(l) for l in raw_file.open()]
        z = np.load(sp/'trajectory.npz')
        tt, T, valid, idx = [z[k] for k in ['time_relative_s', 'T_station_tracker', 'valid', 'sample_index']]
        common = np.flatnonzero(valid)
        S0 = np.eye(4)
        S0[:3] = raw_records[common[0]]['devices'][pipe['reference_station']]['raw']['matrix']
        raw_means = []
        for k, h in zip(keys, H):
            lo, hi = k['source_sample_index_range']
            chosen = np.flatnonzero(valid & (idx >= lo) & (idx <= hi))
            raw, station_rel = [], []
            for j in chosen:
                d = raw_records[j]['devices']
                g, s = np.eye(4), np.eye(4)
                g[:3] = d[pipe['tracker_serial']]['raw']['matrix']
                s[:3] = d[pipe['reference_station']]['raw']['matrix']
                raw.append(g)
                station_rel.append(math.inverse(s) @ g)
            assert np.allclose(math.mean_pose(np.array(station_rel)), h, atol=1e-8)
            raw_means.append(math.mean_pose(np.array(raw)))
        raw_means = np.array(raw_means)
        frozen = math.inverse(S0) @ raw_means
        xr, _ = math.solve(G, np.array([math.inverse(h) for h in raw_means]))
        xf, _ = math.solve(G, np.array([math.inverse(h) for h in frozen]))
        row['frozen_control'] = dict(raw_vs_frozen=math.difference(xr, xf),
                                     main_vs_frozen=math.difference(X, xf))
        manifest = read(mf)
        order = [manifest['boundary_check'][0], *manifest['keyframes'], manifest['boundary_check'][1]]
        tb = []
        for k in order[:-1]:
            off = k['time_alignment_offset_s']
            tb.extend([k['plateau_start_video_s']+off, k['plateau_end_video_s']+off])
        tb.append(order[-1]['plateau_start_video_s']+order[-1]['time_alignment_offset_s'])
        tb = np.array(tb)
        assert len(tb) == len(robot_breaks) and np.all(np.diff(tb) > 0)
        target = np.interp(grid, robot_breaks, tb)  # time mapping only; never interpolates poses
        ti = nearest(tt, target)
        ok = valid[ti] & (np.abs(tt[ti]-target) <= cfg['maximum_nearest_time_error_s'])
        p = T[ti, :3, 3].copy()
        p[~ok] = np.nan
        row['phase_alignment'] = dict(robot_boundaries_s=robot_breaks.tolist(), tracker_boundaries_s=tb.tolist(),
                                       valid_grid_points=int(ok.sum()), missing_grid_points=int((~ok).sum()))
        save(out/'runs'/run_id/'calibration.json', row)
        run_rows.append(row); Hs.append(H); Xs.append(X)
        trajectories.append((run_id, tt, T, valid))
        mapped.append(p); masks.append(ok)
        for pth in [key_file, mf, sp/'trajectory.npz', raw_file]:
            sources[str(pth.relative_to(ROOT))] = digest(pth)
    Hs, Xs, mapped = np.array(Hs), np.array(Xs), np.array(mapped)
    Xmean = math.mean_pose(Xs)
    pred_base = E @ Xmean
    count = np.isfinite(mapped[:, :, 0]).sum(0)
    all_valid = count == len(pipe['runs'])
    assert all_valid.sum() > 100, 'Insufficient complete 10-run correspondence'
    avg = np.full((len(grid), 3), np.nan)
    avg[all_valid] = mapped[:, all_valid].mean(0)
    # A single rigid alignment shared by all ten measured trajectories.
    phase_fit = rigid(pred_base[ri[all_valid], :3, 3], avg[all_valid])
    key_avg = Hs[:, :, :3, 3].mean(0)
    key_fit = rigid((G @ Xmean)[:, :3, 3], key_avg)
    B = key_fit if cfg.get('registration') == 'rigid_position_least_squares_to_keyframe_mean' else phase_fit
    predicted = B @ pred_base
    key_pred = (B @ G @ Xmean)[:, :3, 3]
    if cfg.get('registration') == 'rigid_position_least_squares_to_keyframe_mean':
        assert np.allclose(key_pred.mean(0), key_avg.mean(0), atol=1e-12)
    with (out/'keyframe_registration.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['keyframe', 'averaged_runs', 'mean_tracker_x_mm', 'mean_tracker_y_mm', 'mean_tracker_z_mm',
                    'predicted_x_mm', 'predicted_y_mm', 'predicted_z_mm', 'residual_mm'])
        for k,(a,b) in enumerate(zip(key_avg,key_pred),1):
            w.writerow([k,n,*(a*1000),*(b*1000),np.linalg.norm(a-b)*1000])
    errors = np.linalg.norm(mapped-predicted[ri, :3, 3], axis=-1)*1000
    rr = np.linalg.norm(Xs[:, :3, 3]-Xmean[:3, 3], axis=1)*1000
    angles = (Rotation.from_matrix(Xmean[:3, :3]).inv()*Rotation.from_matrix(Xs[:, :3, :3])).magnitude()*180/np.pi
    summary = dict(config_file=str(Path(config_file).relative_to(ROOT)), retained_runs=pipe['runs'], excluded_runs=excluded, run_count=n, T_end_tracker_mean=Xmean.tolist(), T_tracker_end_mean=math.inverse(Xmean).tolist(),
                   registration=cfg['registration'],
                   mean_quaternion_xyzw=Rotation.from_matrix(Xmean[:3, :3]).as_quat().tolist(),
                   T_station_base_position_fit=B.tolist(), T_station_base_keyframe_only_fit=key_fit.tolist(),
                   complete_mean_phase_samples=int(all_valid.sum()), phase_samples=len(grid),
                   phase_coverage_histogram={str(i):int((count==i).sum()) for i in range(n+1)},
                   phase_mean_registration_error=error(predicted[ri, :3, 3], avg),
                   keyframe_mean_registration_error=error(key_pred, key_avg),
                   keyframe_mean_error_after_keyframe_only_fit=error((key_fit @ G @ Xmean)[:, :3, 3], key_avg),
                   extrinsic_across_runs_translation_rms_mm=float(np.sqrt(np.mean(rr**2))),
                   extrinsic_across_runs_rotation_rms_deg=float(np.sqrt(np.mean(angles**2))),
                   per_run=[dict(run=r['run'], keyframe_error=error(key_pred, H[:, :3, 3]),
                                 phase_error=error(predicted[ri, :3, 3], p)) for r,H,p in zip(run_rows,Hs,mapped)],
                   caveat='Same robot execution reused across retained runs, not independent robot measurements. Phase correspondence is not hardware synchronization. Registration residuals are fitted agreement, not absolute accuracy.',
                   camera_reprojection_and_board_closure='Not applicable: robot-tracker calibration uses no camera images or calibration board.',
                   per_run_extrinsic_definition='E=T_base_end; H=T_station_tracker; E X = Y H; X=T_end_tracker (tracker -> end); Y=T_base_station',
                   trajectory_definition='predicted T_station_tracker = T_station_base_position_fit @ T_base_end @ T_end_tracker_mean')
    # Check both the calibration equation and rigid-registration direction with known data.
    rng = np.random.default_rng(20261112)
    test_points = rng.normal(size=(40, 3))
    known = np.eye(4)
    known[:3, :3] = Rotation.from_rotvec([.2, -.4, .3]).as_matrix()
    known[:3, 3] = [.1, -.2, .4]
    target = test_points @ known[:3, :3].T + known[:3, 3]
    recovery = math.difference(rigid(test_points, target), known)
    assert recovery['translation_mm'] < 1e-8 and recovery['rotation_deg'] < 1e-8
    assert max(r['opencv_park_difference']['translation_mm'] for r in run_rows) < 1e-6
    assert max(r['frozen_control']['raw_vs_frozen']['translation_mm'] for r in run_rows) < 1e-3
    save(out/'verification.json', dict(calibration_synthetic=math.synthetic_checks(),
                                      rigid_registration_recovery=recovery,
                                      all_runs_opencv_park_checks_passed=True,
                                      all_runs_frozen_invariance_checks_passed=True,
                                      station_keyframes_recomputed_from_raw=n*len(G)))
    save(out/'summary.json', summary)
    save(out/'robot_holds.json', dict(holds=hold_records, skipped=skipped,
                                     interior_pairing=[dict(keyframe=i+1, point=r['point'], robot_step=r['step']) for i,r in enumerate(hold_records[1:])]))
    save(out/'provenance.json', dict(config=cfg, input_sha256=sources,
         code_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__), ROOT/'scripts/handeye_pipeline.py', ROOT/'scripts/legacy_c1/calibrate_handeye_19.py']},
         numpy_version=np.__version__, opencv_version=cv2.__version__))
    np.savez_compressed(out/'trajectories.npz', robot_time_s=rt, T_base_end=E, T_station_tracker_predicted=predicted,
                        phase_robot_time_s=grid, phase_robot_sample_index=ri, measured_phase_positions_m=mapped,
                        mean_positions_m=avg, contributing_runs=count, complete_all_runs=all_valid,
                        keyframe_measured=Hs, keyframe_robot=G, keyframe_mean_positions_m=key_avg,
                        keyframe_predicted_positions_m=key_pred, per_run_T_end_tracker=Xs)
    with (out/'phase_errors.csv').open('w') as f:
        w = csv.writer(f); w.writerow(['robot_phase_s','valid_runs','mean_error_mm',*[f'run_{r}_error_mm' for r in pipe['runs']]])
        for j,t in enumerate(grid):
            e = np.linalg.norm(predicted[ri[j], :3, 3]-avg[j])*1000 if all_valid[j] else None
            w.writerow([t,int(count[j]),e,*[float(x) if np.isfinite(x) else '' for x in errors[:,j]]])
    render(out, cfg, summary, trajectories, rt, predicted, grid, avg, key_pred, key_avg, errors, count, run_rows, hold_records, Hs)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def render(out, cfg, summary, trajectories, rt, predicted, grid, avg, key_pred, key_avg, errors, count, run_rows, hold_records, Hs):
    import plotly.graph_objects as go
    import plotly.io as pio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = summary['run_count']
    colors = ['#2563eb','#16a34a','#9333ea','#eab308','#0891b2','#db2777','#84cc16','#f97316','#64748b','#a16207']
    fig = go.Figure()
    for (run_id,t,T,valid),color in zip(trajectories, colors):
        curve = plot_curve(t,T,valid,cfg['maximum_contiguous_gap_s'])
        fig.add_trace(go.Scatter3d(x=curve[:,0],y=curve[:,1],z=curve[:,2],mode='lines',name=f'Tracker 第{run_id}轮 · station A',line=dict(color=color,width=2),opacity=.55,connectgaps=False))
    p = predicted[:, :3, 3]*1000
    fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',name='机械臂 + 平均手眼外参 · 刚体匹配',line=dict(color='#dc2626',width=2),customdata=rt,hovertemplate='机械臂 t=%{customdata:.2f}s<br>X=%{x:.2f} Y=%{y:.2f} Z=%{z:.2f} mm'))
    a = avg*1000
    fig.add_trace(go.Scatter3d(x=a[:,0],y=a[:,1],z=a[:,2],mode='lines',name=f'Tracker {n}轮均值 · 共同有效进度点',line=dict(color='#111827',width=2,dash='dash'),connectgaps=False))
    for pts,name,color in [(key_pred,'机械臂预测的19个停留位姿','#dc2626'),(key_avg,f'Tracker 19个停留位姿的{n}轮均值','#111827')]:
        pts=pts*1000
        fig.add_trace(go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='markers+text',text=list(range(1,20)),textposition='top center',name=name,marker=dict(color=color,size=4)))
    fig.update_layout(title=f'C2 · 机械臂预测轨迹与{n}轮tracker轨迹（station A坐标系）',height=820,scene=dict(aspectmode='data',xaxis_title='Station X (mm)',yaxis_title='Station Y (mm)',zaxis_title='Station Z (mm)'),legend=dict(orientation='h'),margin=dict(l=0,r=0,b=20))
    zoom_metadata = local_plots(out, trajectories, rt, predicted, run_rows, hold_records, Hs, colors)
    save(out/'zoom_regions.json', zoom_metadata)
    report = make_report(summary)
    if summary['registration'] == 'rigid_position_least_squares_to_keyframe_mean':
        report += '\n本次最终按用户更正：刚体变换B仅拟合19个关键帧的保留轮次平均位置；连续轨迹不参加B的求解。关键帧使用等权。连续进度误差仅作观察，不作为配准目标。\n'
        report = report.replace('B使用这些'+str(n)+'轮均值点作位置最小二乘匹配。', 'B仅使用19个关键帧平均位置作等权刚体最小二乘匹配。')
        report = report.replace('主可视化仍使用连续轨迹拟合B', '主可视化使用关键帧位置拟合B')
    report += '\n局部放大见local_zoom.png（静止）与motion_zoom.png（运动），均为原样本、等比例XY/XZ/YZ投影，有毫米比例尺；局部区域中心、范围和选择规则保存在zoom_regions.json。红色预测线宽0.65pt，未平滑tracker。\n'
    (out/'分析说明.md').write_text(report)
    intro = f'<h1>机械臂末端—Tracker 标定与轨迹匹配</h1><p>红：机械臂+平均手眼外参；彩色：第06–15轮实测tracker；黑虚线：{n}轮共同有效轨迹均值。单位mm。点击图例隐藏/显示；拖动旋转、滚轮缩放。</p>'
    intro += f'<p><b>19关键帧平均位置匹配 RMS：{summary["keyframe_mean_registration_error"]["rms_mm"]:.3f} mm</b>；连续轨迹均值的进度对应 RMS：{summary["phase_mean_registration_error"]["rms_mm"]:.3f} mm。仅{summary["complete_mean_phase_samples"]}/{summary["phase_samples"]}进度点{n}轮共同有效，其余均值留空，不补失效数据。</p>'
    intro += f'<p>同一机械臂实测复用于{n}轮；连续运动按停留起止事件分段对齐时间进度，未证明硬件同步。匹配只估计一个共享刚体变换，不缩放或变形。</p><p><a href="分析说明.md">方法与结果</a> · <a href="summary.json">平均外参与指标</a> · <a href="overlay.png">静态轨迹图</a> · <a href="phase_errors.png">误差图</a> · <a href="phase_errors.csv">逐点误差CSV</a></p>'
    intro += f'<p>本次排除轮次：{summary["excluded_runs"]}；保留轮次：{summary["retained_runs"]}。原始结果与数据保留，未平滑剩余轨迹。</p>'
    if summary['registration'] == 'rigid_position_least_squares_to_keyframe_mean':
        intro += '<p><b>配准基准：19个关键帧的保留8轮平均位置，等权刚体最小二乘；连续轨迹均值不参加配准。</b></p>'
    import base64
    for filename, title in [('local_zoom.png','静止关键帧局部放大'),('motion_zoom.png','运动轨迹局部放大')]:
        data = base64.b64encode((out/filename).read_bytes()).decode()
        intro += f'<h2>{title}</h2><p>等比例投影；红色细线：机械臂预测；彩色细线：各轮原始tracker。坐标单位mm，图内黑线为比例尺。</p><a href="{filename}"><img style="width:100%;max-width:1500px" src="data:image/png;base64,{data}"></a>'
    page = pio.to_html(fig, include_plotlyjs=True, full_html=True)
    page = page.replace('<body>', '<body style="font-family:system-ui;margin:24px">'+intro)
    (out/'index.html').write_text(page)
    f = plt.figure(figsize=(14,6)); ax=f.add_subplot(121,projection='3d'); ay=f.add_subplot(122)
    for (run_id,t,T,valid),color in zip(trajectories,colors):
        c=plot_curve(t,T,valid,cfg['maximum_contiguous_gap_s'])
        ax.plot(*c.T,color=color,alpha=.45,lw=.6,label=f'Tracker {run_id}')
        ay.plot(c[:,0],c[:,2],color=color,alpha=.45,lw=.6)
    ax.plot(*p.T,color='#dc2626',lw=.65,label='Robot + mean hand-eye')
    ax.plot(*a.T,color='#111827',ls='--',lw=.8,label=f'{n}-run mean')
    ay.plot(p[:,0],p[:,2],color='#dc2626',lw=.65,label='Robot + mean hand-eye')
    ay.plot(a[:,0],a[:,2],color='#111827',ls='--',lw=.8,label=f'{n}-run mean')
    ax.set(xlabel='Station X (mm)',ylabel='Station Y (mm)',zlabel='Station Z (mm)')
    ranges=np.ptp(p,axis=0);ax.set_box_aspect(ranges)
    ay.set(xlabel='Station X (mm)',ylabel='Station Z (mm)',title='XZ projection');ay.set_aspect('equal');ay.grid(alpha=.2)
    ax.legend(fontsize=6,loc='upper left');f.suptitle(f'C2 06–15 | Robot-predicted tracker vs {n} measured tracker paths')
    f.tight_layout();f.savefig(out/'overlay.png',dpi=180);plt.close(f)
    f,(ax,ay)=plt.subplots(2,1,figsize=(13,6),sharex=True)
    for e,(run_id,*_) ,color in zip(errors,trajectories,colors):ax.plot(grid,e,lw=.6,alpha=.6,label=f'{run_id}')
    em=np.linalg.norm(predicted[nearest(rt,grid),:3,3]-avg,axis=1)*1000
    ax.plot(grid,em,color='black',lw=1.3,label=f'{n}-run mean');ax.set(ylabel='Position residual (mm)',title='Piecewise phase correspondence; fitted residual, not absolute accuracy');ax.legend(ncol=11,fontsize=7);ax.grid(alpha=.2)
    ay.plot(grid,count,color='#2563eb',lw=.8);ay.set(xlabel='Robot execution phase (s)',ylabel='Valid tracker runs',ylim=(-.2,n+.5));ay.grid(alpha=.2)
    f.tight_layout();f.savefig(out/'phase_errors.png',dpi=180);plt.close(f)
    from robot_tracker_single_run_view import add_single_run_comparison
    add_single_run_comparison(out)


def local_plots(out, trajectories, rt, predicted, rows, holds, Hs, colors):
    """Original samples in three metric orthographic views, without smoothing."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    means = Hs[:, :, :3, 3].mean(0)
    spread = np.sqrt(np.mean(np.sum((Hs[:, :, :3, 3]-means)**2, axis=2), axis=0))*1000
    k = int(np.argmax(spread))
    stop = holds[k+1]
    center_t = (stop['start_s']+stop['end_s'])/2
    robot_p = predicted[:, :3, 3]*1000
    metadata = dict(stationary_keyframe=k+1, stationary_selection='Largest across-retained-run keyframe position RMS',
                    stationary_across_runs_rms_mm=float(spread[k]), no_smoothing=True, metric_equal_aspect=True)
    for mode, filename in [('stationary','local_zoom.png'),('motion','motion_zoom.png')]:
        if mode == 'stationary':
            center = means[k]*1000
            robot_mask = np.abs(rt-center_t) <= .35
            half_width, scale = max(10., np.ceil((spread[k]*3+4)/5)*5), 5.
            title = f'Stationary keyframe {k+1} | original 0.7 s windows | metric scale bars'
        else:
            # First move from initial pose to keyframe 1; exclude crossing paths by time.
            center_t = (holds[0]['end_s']+holds[1]['start_s'])/2
            center = robot_p[nearest(rt, np.array([center_t]))[0]]
            robot_mask = (rt >= holds[0]['end_s']) & (rt <= holds[1]['start_s'])
            robot_mask &= np.linalg.norm(robot_p-center, axis=1) <= 30
            half_width, scale = 35., 10.
            title = 'Initial pose to keyframe 1 | local 60 mm path | 10 mm scale bars'
        f, axes = plt.subplots(1,3,figsize=(15,5.8))
        local_sets = []
        info = []
        for row,(run_id,t,T,valid),color in zip(rows,trajectories,colors):
            tb = np.array(row['phase_alignment']['tracker_boundaries_s'])
            if mode == 'stationary':
                lo, hi = tb[2*(k+1):2*(k+1)+2]
                tc = (lo+hi)/2
                mask = np.abs(t-tc) <= .35
            else:
                lo, hi = tb[1:3]
                mask = (t >= lo) & (t <= hi)
                mask &= np.linalg.norm(T[:,:3,3]*1000-center,axis=1) <= 30
            local = plot_curve(t,T,valid & mask,.1)-center
            local_sets.append((run_id,local,color))
            info.append(dict(run=run_id, sample_count=int((valid & mask).sum()), time_range_s=[float(t[mask].min()),float(t[mask].max())] if mask.any() else None))
        rp = robot_p.copy()-center
        rp[~robot_mask]=np.nan
        panels = []
        for ax,(a,b) in zip(axes,[(0,1),(0,2),(1,2)]):
            for run_id,local,color in local_sets:
                ax.plot(local[:,a],local[:,b],color=color,lw=.65,alpha=.85,label=f'Tracker {run_id}')
            ax.plot(rp[:,a],rp[:,b],color='#dc2626',lw=.65,label='Robot + mean hand-eye',zorder=10)
            ax.set(xlabel=f'Delta {"XYZ"[a]} (mm)',ylabel=f'Delta {"XYZ"[b]} (mm)',title=f'{"XYZ"[a]}{"XYZ"[b]} projection',xlim=(-half_width,half_width),ylim=(-half_width,half_width))
            if mode == 'stationary':
                points = np.concatenate([rp, *[v for _,v,_ in local_sets]])[:,[a,b]]
                points = points[np.isfinite(points).all(axis=1)]
                low,high = points.min(0),points.max(0)
                mid=(low+high)/2
                width=max(float(np.max(high-low))*1.4,4.)
                ax.set_xlim(mid[0]-width/2,mid[0]+width/2)
                ax.set_ylim(mid[1]-width/2,mid[1]+width/2)
                scale=1. if width < 10 else 5.
            ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.18)
            bar=AnchoredSizeBar(ax.transData,scale,f'{scale:g} mm','lower right',pad=.6,color='black',frameon=True,size_vertical=.15,fontproperties={'size':10})
            bar.patch.set_facecolor('white');bar.patch.set_alpha(.95);ax.add_artist(bar)
            panels.append(dict(projection='XYZ'[a]+'XYZ'[b], xlim_mm=list(ax.get_xlim()), ylim_mm=list(ax.get_ylim()), scale_bar_mm=scale))
        handles, labels=axes[0].get_legend_handles_labels()
        f.legend(handles,labels,loc='lower center',ncol=5,fontsize=8)
        f.suptitle(title,fontsize=13)
        f.text(.5,.12,'Origin = selected region center in station A; all axes in mm; no smoothing or individual-run alignment.',ha='center',fontsize=9)
        f.subplots_adjust(left=.06,right=.98,top=.83,bottom=.24,wspace=.28)
        f.savefig(out/filename,dpi=220);plt.close(f)
        metadata[mode]=dict(center_station_mm=center.tolist(), half_width_mm=half_width, scale_bar_mm=scale,
                            panels=panels, robot_center_time_s=center_t, raw_samples=info, filename=filename)
    return metadata


def make_report(s):
    rows='\n'.join(f'| {r["run"]} | {r["keyframe_error"]["rms_mm"]:.3f} | {r["phase_error"]["rms_mm"]:.3f} | {r["phase_error"]["max_mm"]:.3f} |' for r in s['per_run'])
    n=s['run_count']
    matrix=np.array(s['T_end_tracker_mean'])
    return f'''# C2 06–15 机械臂末端—Tracker 标定与轨迹匹配

机械臂日志只有一轮，采集时间与tracker不同。根据用户授权，将这一轮实测复用于{n}轮标定；这不构成{n}轮独立机械臂重复性证据。

## 定义与配对

E=T_base_end；H=T_station_tracker；X=T_end_tracker（tracker→机械臂末端）；Y=T_base_station。满足 E X = Y H。
H来自主版本：同一raw记录逐样本 inverse(T_raw_station) @ T_raw_tracker。代码重算原静止窗口共同有效样本，与已有H逐项核验。
日志明确SI姿态为旋转向量rad，平移m；TCP offset为零。P012屏蔽，不占配对编号；初始P001与返回P015不参与外参求解。其余实际19个中途停留按执行顺序对应tracker关键帧1–19。每个机械臂delay起止内各去掉0.3s后平均反馈位姿，配对和样本索引见robot_holds.json。

## 外参

每轮使用19位姿、171组相关运动约束，Park独立求解；保存条件数、OpenCV Park交叉检查、逐帧留一及基站闭合。原流程的相机重投影与板闭合不适用于本次无相机输入任务，改为检查E X inverse(H)的基站闭合。
{n}轮平移算术均值、旋转SO(3)均值：

```text
T_end_tracker_mean（平移m）
{np.array2string(matrix,precision=9)}
```

外参跨轮平移RMS {s['extrinsic_across_runs_translation_rms_mm']:.3f} mm，旋转RMS {s['extrinsic_across_runs_rotation_rms_deg']:.4f}°。本次保留轮次{s["retained_runs"]}，排除轮次{s["excluded_runs"]}；重复性不等于绝对精度。
同样本raw均值及冻结首站坐标变换对照保存在每轮calibration.json。冻结仅为坐标不变性对照，未用于主解。

## 轨迹匹配与均值

以机械臂实测完整轨迹和均值外参生成 T_base_tracker=E X_mean。随后仅估计一个全{n}轮共享的SE(3)刚体位置最小二乘变换B：T_station_tracker_predicted=B E X_mean；不估计尺度、不对每轮各自对齐、不对轨迹变形。
连续轨迹按初始/19停留的起止边界及返回到位建立分段线性时间进度对应。只映射查询时间，取最近原样本（≤25ms），不对位姿插值；落在无效样本的查询保持缺失。原始轨迹在失效或>0.1s采样间隙断线。
每20ms机械臂进度采样；只有{n}轮全部共同有效的点求{n}轮均值，其他均值留空。完整覆盖{s['complete_mean_phase_samples']}/{s['phase_samples']}点；覆盖分布见summary.json。B使用这些{n}轮均值点作位置最小二乘匹配。每轮误差仅使用该轮有效查询，覆盖可能不同。

连续进度{n}轮均值匹配 RMS **{s['phase_mean_registration_error']['rms_mm']:.3f} mm**，P95 {s['phase_mean_registration_error']['p95_mm']:.3f} mm。
同一B下19停留位姿{n}轮均值 RMS **{s['keyframe_mean_registration_error']['rms_mm']:.3f} mm**。
作为时间对应敏感性检查，另仅用19停留均值求刚体匹配，停留均值RMS **{s['keyframe_mean_error_after_keyframe_only_fit']['rms_mm']:.3f} mm**；该矩阵另存summary.json，主可视化仍使用连续轨迹拟合B。

| 轮次 | 19停留误差RMS mm | 连续进度误差RMS mm | 连续进度最大误差 mm |
|---|---:|---:|---:|
{rows}

本次按用户要求整轮排除{s["excluded_runs"]}，依据原结果的连续进度最大残差>100 mm；排除名单、原误差和来源哈希见exclusions.json。剩余轨迹不做逐点裁剪或平滑。

## 解读与文件

连续运动未硬件同步，分段进度也不能保证完全相同的运动速度曲线。动态误差同时包含时间对应误差、跟踪误差和机械臂跨次执行差异。用于拟合的误差描述匹配一致性，不能当独立验证或绝对精度。静止19点和逐帧留一应同时查看。
原始日志和已有结果未改写。index.html为自包含交互3D；overlay.png、phase_errors.png为静态图；trajectories.npz保存完整预测、原始机械臂和对应样本；phase_errors.csv含逐点误差；summary.json含均值外参及两个匹配矩阵；provenance.json保存配置、代码和输入SHA256。

复现：
```sh
python scripts/handeye_pipeline.py --config {s["config_file"]} --stage robot
```
'''
