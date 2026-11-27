"""Add per-run stationary-point registration to an existing robot/tracker report."""
import hashlib
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from calibrate_robot_tracker import ROOT, error, plot_curve, read, rigid, save

START = '<!-- single-run-comparison:start -->'
END = '<!-- single-run-comparison:end -->'


def add_single_run_comparison(out):
    out = Path(out)
    summary = read(out/'summary.json')
    provenance = read(out/'provenance.json')
    cfg = provenance['config']
    pipeline_file = ROOT/cfg['source_pipeline_config']
    pipeline = read(pipeline_file)
    run_ids = [r['run'] for r in summary['per_run']]
    source_files = [out/'summary.json', out/'trajectories.npz', pipeline_file]
    with np.load(out/'trajectories.npz') as z:
        robot = z['T_base_end']
        robot_t = z['robot_time_s']
        robot_keys = z['keyframe_robot']
        measured_keys = z['keyframe_measured']
    X = np.array(summary['T_end_tracker_mean'])
    base_trajectory = robot @ X
    base_keys = (robot_keys @ X)[:, :3, 3]
    raw_keys = robot_keys[:, :3, 3]
    traces_per_run = 7
    fig = go.Figure()
    rows, buttons = [], []
    for i, run_id in enumerate(run_ids):
        target = measured_keys[i, :, :3, 3]
        B = rigid(base_keys, target)
        predicted = B @ base_trajectory
        fitted_keys = base_keys @ B[:3, :3].T + B[:3, 3]
        metrics = error(fitted_keys, target)
        raw_B = rigid(raw_keys, target)
        raw_trajectory = raw_B @ robot
        raw_fitted_keys = raw_keys @ raw_B[:3, :3].T + raw_B[:3, 3]
        raw_metrics = error(raw_fitted_keys, target)
        raw_residuals = np.linalg.norm(raw_fitted_keys-target,axis=1)*1000
        residuals = np.linalg.norm(fitted_keys-target, axis=1)*1000
        assert np.allclose(fitted_keys.mean(0), target.mean(0), atol=1e-12)
        assert np.isclose(np.linalg.det(B[:3,:3]), 1)
        file = ROOT/pipeline['paths']['station_poses_directory']/run_id/'trajectory.npz'
        source_files.append(file)
        with np.load(file) as z:
            t, T, valid = z['time_relative_s'], z['T_station_tracker'], z['valid']
            curve = plot_curve(t, T, valid, cfg['maximum_contiguous_gap_s'])
        p, fk, tk = predicted[:, :3, 3]*1000, fitted_keys*1000, target*1000
        visible = i == 0
        fig.add_trace(go.Scatter3d(x=curve[:,0], y=curve[:,1], z=curve[:,2],
            mode='lines', name=f'Tracker 第{run_id}轮 · station A', visible=visible,
            line=dict(color='#2563eb', width=2), connectgaps=False))
        fig.add_trace(go.Scatter3d(x=p[:,0], y=p[:,1], z=p[:,2],
            mode='lines', name='机械臂＋平均手眼外参 · 本轮静止点对齐', visible=visible,
            line=dict(color='#dc2626', width=1.5), customdata=robot_t,
            hovertemplate='机械臂 t=%{customdata:.3f}s<br>X=%{x:.3f} Y=%{y:.3f} Z=%{z:.3f} mm<extra></extra>'))
        fig.add_trace(go.Scatter3d(x=tk[:,0], y=tk[:,1], z=tk[:,2],
            mode='markers+text', name='Tracker 静止关键点（窗口均值）', visible=visible,
            marker=dict(color='#2563eb',size=4,symbol='circle'), text=list(range(1,len(tk)+1)),
            textposition='top center'))
        fig.add_trace(go.Scatter3d(x=fk[:,0], y=fk[:,1], z=fk[:,2],
            mode='markers', name='机械臂预测静止关键点', visible=visible,
            marker=dict(color='#dc2626',size=4,symbol='diamond'), customdata=residuals,
            hovertemplate='X=%{x:.3f} Y=%{y:.3f} Z=%{z:.3f} mm<br>配对误差=%{customdata:.3f} mm<extra></extra>'))
        segments = []
        for a,b in zip(tk,fk):
            segments.extend([a.tolist(),b.tolist(),[None,None,None]])
        fig.add_trace(go.Scatter3d(x=[p[0] for p in segments],y=[p[1] for p in segments],z=[p[2] for p in segments],
            mode='lines',name='静止关键点配对残差',visible=visible,connectgaps=False,
            line=dict(color='#9ca3af',width=1,dash='dot')))
        raw_p = raw_trajectory[:, :3, 3]*1000
        raw_k = raw_fitted_keys*1000
        fig.add_trace(go.Scatter3d(x=raw_p[:,0],y=raw_p[:,1],z=raw_p[:,2],
            mode='lines',name='机械臂原始末端轨迹 · 独立静止点对齐',visible=visible,
            line=dict(color='#16a34a',width=1.5),customdata=robot_t,
            hovertemplate='原始末端 t=%{customdata:.3f}s<br>X=%{x:.3f} Y=%{y:.3f} Z=%{z:.3f} mm<extra></extra>'))
        fig.add_trace(go.Scatter3d(x=raw_k[:,0],y=raw_k[:,1],z=raw_k[:,2],
            mode='markers',name='机械臂原始末端静止关键点',visible=visible,
            marker=dict(color='#16a34a',size=4,symbol='cross'),customdata=raw_residuals,
            hovertemplate='原始末端<br>X=%{x:.3f} Y=%{y:.3f} Z=%{z:.3f} mm<br>配对误差=%{customdata:.3f} mm<extra></extra>'))
        rows.append(dict(run=run_id, keyframe_count=len(target),
            T_station_base_stationary_fit=B.tolist(), static_position_error=metrics,
            per_keyframe_residual_mm=residuals.tolist(),
            target_station_tracker_keypoint_positions_m=target.tolist(),
            aligned_robot_tracker_keypoint_positions_m=fitted_keys.tolist(),
            raw_robot_T_station_base_stationary_fit=raw_B.tolist(),
            raw_robot_static_position_error=raw_metrics,
            raw_robot_per_keyframe_residual_mm=raw_residuals.tolist(),
            aligned_raw_robot_keypoint_positions_m=raw_fitted_keys.tolist()))
        title = f'第{run_id}轮 · 静止点RMS：加手眼外参 {metrics["rms_mm"]:.3f} mm；原始末端 {raw_metrics["rms_mm"]:.3f} mm'
        buttons.append(dict(label=f'第{run_id}轮',method='update',
            args=[dict(visible=[j//traces_per_run == i for j in range(len(run_ids)*traces_per_run)]),dict(title=dict(text=title))]))
    fig.update_layout(title=buttons[0]['args'][1]['title'], height=800,
        uirevision='single-run-comparison-camera',
        scene=dict(aspectmode='data', xaxis_title='Station X (mm)',yaxis_title='Station Y (mm)',zaxis_title='Station Z (mm)'),
        legend=dict(orientation='h',y=-.03,itemclick=False,itemdoubleclick=False),margin=dict(l=0,r=0,b=80,t=80))
    # Keep a deterministic figure artifact for inspection and future page updates.
    pio.write_json(fig,out/'single_run_comparison_figure.json')
    description = '''<p><b>对齐方法：</b>保持本页已有的平均手眼外参 X 不变，先由机械臂位姿 E 计算预测轨迹 E·X。
    对所选轮次，将19个编号对应的静止关键点配对：机械臂静止窗口均值生成的预测tracker位置，与该轮tracker相对station A的静止窗口平均位置。
    求一个旋转和平移，使19对位置的平方距离之和最小（等权SE(3)刚体最小二乘），实现静止点的最佳整体重合。</p>
    <p><b>绿色原始轨迹：</b>直接使用日志中的机械臂末端位置，不乘手眼外参。为比较轨迹形状，原始末端的19个静止点也与同一轮tracker关键点独立做刚体最小二乘对齐，使用自己的旋转和平移。
    绿色表示末端原点，红色表示预测tracker原点；它们是两个不同的物理点。两条机械臂曲线分别对齐，不能将红绿之间的距离直接解释为手眼安装偏移。未进行缩放或逐点修正。</p>
    <p>这里只匹配<b>该轮的静止关键点</b>，不使用跨轮平均位置或连续轨迹拟合；不缩放、不变形、不平滑轨迹，也不重新估计手眼外参。
    同一个刚体变换应用于整条机械臂预测轨迹。每轮独立对齐，用于观察本轮轨迹形状和波动；不能用此视图判断不同轮次间的整体坐标偏移。
    静止点RMS为参与拟合的残差，不代表绝对精度；连续运动没有硬件同步，不作逐时刻重合假定。第07、15轮的异常仍保留。</p>'''
    table = '<table style="border-collapse:collapse"><tr><th>轮次</th><th>加手眼外参RMS（mm）</th><th>原始末端RMS（mm）</th><th>加手眼外参最大误差（mm）</th></tr>'
    for row in rows:
        m=row['static_position_error']
        table+=f'<tr><td style="padding:4px 24px">{row["run"]}</td><td>{m["rms_mm"]:.3f}</td><td style="padding:4px 24px">{row["raw_robot_static_position_error"]["rms_mm"]:.3f}</td><td style="padding:4px 24px">{m["max_mm"]:.3f}</td></tr>'
    table+='</table>'
    controls = '<fieldset id="single-run-controls" style="display:flex;flex-wrap:wrap;gap:20px;align-items:center;padding:16px;border:1px solid #ddd;border-radius:8px"><legend>选择轮次与显示轨迹</legend><label>轮次 <select id="single-run-select" style="font:inherit;padding:4px">'
    controls += ''.join(f'<option value="{i}">第{run_id}轮</option>' for i,run_id in enumerate(run_ids))
    controls += '</select></label>'
    for key,label,color in [('tracker','Tracker','#2563eb'),('handeye','机械臂＋平均手眼外参','#dc2626'),('raw','机械臂原始末端轨迹','#16a34a')]:
        controls += f'<label style="color:{color};cursor:pointer"><input type="checkbox" id="single-run-show-{key}" checked> {label}</label>'
    controls += '</fieldset><p style="color:#555">勾选显示、取消隐藏；静止关键点随对应轨迹一起显示。灰色残差线仅在tracker和手眼预测同时显示时出现。切换轮次保留勾选状态。</p>'
    titles = [b['args'][1]['title']['text'] for b in buttons]
    post_script = '''(function () {
      const graph = document.getElementById('{plot_id}');
      const select = document.getElementById('single-run-select');
      const tracker = document.getElementById('single-run-show-tracker');
      const handeye = document.getElementById('single-run-show-handeye');
      const raw = document.getElementById('single-run-show-raw');
      const titles = TITLES_JSON;
      function refresh() {
        const run = Number(select.value);
        const groups = [tracker.checked, handeye.checked, tracker.checked,
          handeye.checked, tracker.checked && handeye.checked, raw.checked, raw.checked];
        const visible = graph.data.map((trace, i) => Math.floor(i / 7) === run && groups[i % 7]);
        Plotly.update(graph, {visible: visible}, {'title.text': titles[run]});
      }
      [select, tracker, handeye, raw].forEach(control => control.addEventListener('change', refresh));
    })();'''.replace('TITLES_JSON',json.dumps(titles,ensure_ascii=False))
    fragment = START+'<section id="single-run-comparison" style="border-top:2px solid #ddd;margin-top:40px"><h2>单轮轨迹对比 · 按本轮静止点最佳重合对齐</h2><p>蓝线：该轮tracker；红色细线：机械臂＋平均手眼外参预测轨迹；绿色细线：机械臂原始末端轨迹。蓝圆点、红菱形、绿十字为静止关键点，灰虚线显示预测tracker关键点配对残差。</p>'+description+controls
    fragment+=pio.to_html(fig,include_plotlyjs=False,full_html=False,div_id='robot-tracker-single-run',post_script=post_script)
    fragment+=table+'<p><a href="single_run_comparison.json">各轮对齐矩阵、静止点与残差</a></p></section>'+END
    html_file=out/'index.html'
    html=html_file.read_text()
    if START in html:
        start=html.index(START);end=html.index(END,start)+len(END)
        html=html[:start]+fragment+html[end:]
    else:
        before,after=html.rsplit('</body>',1)
        html=before+fragment+'</body>'+after
    nav='<p id="single-run-comparison-link"><a href="#single-run-comparison">查看单轮轨迹对比（静止点最佳重合对齐） ↓</a></p>'
    if 'id="single-run-comparison-link"' not in html:
        pos=html.index('>',html.index('<body'))+1
        html=html[:pos]+nav+html[pos:]
    html_file.write_text(html)
    save(out/'single_run_comparison.json',dict(
        method='equal-weight SE(3) position least squares over 19 corresponding stationary keyframe positions per run',
        fixed_T_end_tracker=X.tolist(), independent_alignment_per_run=True,
        continuous_trajectory_used_for_registration=False, rows=rows,
        sources_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    return rows
