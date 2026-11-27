#!/usr/bin/env python3
"""Render canonical per-eye handeye pages from the same accepted-run summary as chat."""
import html
import json
import os
from pathlib import Path
import re
import shutil
from urllib.parse import unquote, urlsplit

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import analyze_ego_stereo as e
import handeye_pipeline as p


def preserve_diagnostic(c, eye, page):
    dest=c['_out']/'diagnostics/five_run_handeye'/eye
    names=['handeye_camera.html','handeye_reference_errors.html','handeye_reference_errors.csv']
    if (dest/'handeye_camera.html').exists():return dest
    assert 'name="handeye-run-scope"' not in (page/'handeye_camera.html').read_text(), 'Missing original diagnostic generation'
    dest.mkdir(parents=True,exist_ok=True)
    hashes={}
    for name in names:
        source=page/name;hashes[str(source.relative_to(e.ROOT))]=e.sha(source)
        if source.suffix!='.html':shutil.copy2(source,dest/name);continue
        def url(value):
            parsed=urlsplit(value)
            if parsed.scheme or parsed.netloc or not parsed.path or '${' in value:return value
            target=Path(os.path.normpath(source.parent/unquote(parsed.path)))
            if target.parent==page and target.name in names:target=dest/target.name
            return os.path.relpath(target,dest)+('?' + parsed.query if parsed.query else '')+('#' + parsed.fragment if parsed.fragment else '')
        text=re.sub(r'\b(href|src)=(\x22|\x27)([^\x22\x27]*)\2',lambda m:m[1]+'='+m[2]+url(m[3])+m[2],source.read_text())
        text=re.sub(r'(</h1>)',lambda m:m[0]+'<p><strong>本页保留06–10五轮诊断口径，包含标准同步未通过的第10轮，不是默认四轮结果。</strong></p>',text,count=1)
        (dest/name).write_text(text)
    e.save(dest/'provenance.json',dict(original_page_sha256=hashes,run_scope=c['runs'],purpose='Preserve five-run diagnostic views before canonical accepted-four-run scope correction; matrices unchanged.'))
    return dest


def sensor_figure(c, eye, data):
    runs=data['accepted_runs'];fig=go.Figure();groups=[];labels=[]
    for ref,mean in data['means'][eye].items():
        transforms=np.array([e.read(e.ROOT/f)['T_tracker_camera'] for f in mean['source_extrinsics']]);M=np.array(mean['T_tracker_camera'])
        for fixed in ['Tracker','Camera']:
            start=len(fig.data);e.axes(fig,np.eye(4),.035,'固定'+fixed+' O',True)
            fig.add_trace(go.Scatter3d(x=[0],y=[0],z=[0],mode='markers+text',text=[fixed+' O'],name='固定'+fixed+'原点',marker=dict(color='#222',size=6)))
            Ts=transforms if fixed=='Tracker' else np.linalg.inv(transforms);mu=M if fixed=='Tracker' else np.linalg.inv(M);xyz=Ts[:,:3,3]*1000;color='#2679aa' if fixed=='Tracker' else '#e87c28'
            fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],text=runs,mode='markers+text',name='通过轮次移动传感器原点',marker=dict(color=color,size=5)))
            for run,T in zip(runs,Ts):e.axes(fig,T,.015,eye+' '+run)
            e.axes(fig,mu,.03,'平均外参'+('' if fixed=='Tracker' else '的逆'))
            fig.add_trace(go.Scatter3d(x=[mu[0,3]*1000],y=[mu[1,3]*1000],z=[mu[2,3]*1000],mode='markers',name='平均外参'+('' if fixed=='Tracker' else '的逆'),marker=dict(color=color,size=8,symbol='diamond')))
            groups.append(list(range(start,len(fig.data))));labels.append(ref+' | 固定'+fixed)
    for i,t in enumerate(fig.data):t.visible=i in groups[0]
    buttons=[]
    for label,group in zip(labels,groups):
        fixed='Tracker' if label.endswith('Tracker') else 'Camera'
        buttons.append(dict(label=label,method='update',args=[dict(visible=[i in group for i in range(len(fig.data))]),dict(title=eye+' · '+label,scene=dict(aspectmode='data',xaxis_title=fixed+' X / mm',yaxis_title=fixed+' Y / mm',zaxis_title=fixed+' Z / mm'))]))
    fig.update_layout(height=800,title=eye+' · '+labels[0],scene=dict(aspectmode='data',xaxis_title='Tracker X / mm',yaxis_title='Tracker Y / mm',zaxis_title='Tracker Z / mm'),updatemenus=[dict(buttons=buttons,x=0,y=1.1)])
    return fig


def render(c,data):
    runs=data['accepted_runs'];R=len(runs);requested=c['runs'];bad=[r['run'] for r in data['not_standard_accepted_runs']]
    for eye in c['eyes']:
        page=c['_out']/eye/'reviewed_analysis';diag=preserve_diagnostic(c,eye,page);standard=c['_out']/'standard_mean_extrinsics.json'
        link=lambda f:os.path.relpath(f,page)
        eye_label='左目' if eye=='left_optical' else '右目'
        scope=dict(eye=eye,scope='standard_accepted',run_ids=runs,run_count=R,requested_run_ids=requested,not_standard_accepted_run_ids=bad,source_summary=str(standard.relative_to(e.ROOT)),source_summary_sha256=e.sha(standard),renderer=str(Path(__file__).relative_to(e.ROOT)),renderer_sha256=e.sha(__file__))
        body=f'<p><a href="index.html">本批7项导航</a> · <a href="{link(c["_out"]/"index.html")}">双目总览</a> · <a href="{link(standard)}">本页四轮均值矩阵/来源JSON</a> · <a href="{link(diag/"handeye_camera.html")}">另看包含10的五轮诊断页面</a></p>'
        body+=f'<p><strong>本页默认统计范围：{eye_label}，{html.escape(str(runs))}，共{R}轮。</strong>请求数据为{html.escape(str(requested))}；{html.escape(str(bad))}未通过原同步检查，仅保留诊断，不进入本页表格、均值、外参空间图、板闭合/留一误差。每轮原定{c["detected_keyframes"]}个中途姿态，用户排除原编号{e.excluded_keyframes(c,eye)}，其余原编号保留、缺失不插值。硬件与11月25日相同，与11月24日第一批不同，使用本批XML。</p>'
        body+=f'<p>所有外参统一X=T_tracker_camera（相机→Tracker）。站参考逐样本H(t)=inv(S_raw(t))G_raw(t)，再对中段共同有效样本平均；Standing/Raw直接用自身原生Tracker位姿。与C2相同，原average_pose取中点±0.25s的有效样本；每轮独立Park全部N(N−1)/2相关运动约束，无固定Z。位置RMS=sqrt(Σ||t_r−t_mean||²/{R})，t为相机原点在Tracker中的位置；旋转RMS为到SO(3)均值最短角的RMS，分母{R}，样本协方差分母{R-1}。描述重复性，不是绝对精度。矩阵平移m，图表mm，角度°，四元数xyzw。</p>'
        body+='<table border="1" cellpadding="8" style="border-collapse:collapse"><thead><tr><th>Tracker输入参考</th><th>轮次</th><th>有效帧/缺失帧（仅本页轮次）</th><th>外参位置RMS / mm</th><th>外参旋转RMS / °</th></tr></thead><tbody>'
        refs=list(data['means'][eye])
        for ref in refs:
            mean=data['means'][eye][ref];rep=mean['repeatability'];used=sum(mean['used_keyframe_counts']);missing=R*c['detected_keyframes']-used
            body+=f'<tr data-reference="{html.escape(ref,quote=True)}" data-run-count="{R}"><td>{ref}</td><td>{", ".join(runs)}</td><td>{used} / {missing}</td><td class="position-rms">{rep["position_rms_about_mean_mm"]:.6f}</td><td class="rotation-rms">{rep["rotation_rms_about_mean_deg"]:.6f}</td></tr>'
        body+='</tbody></table>'
        errors=[r for r in data['per_run_errors'] if r['eye']==eye];p.write_csv(page/'handeye_reference_errors.csv',errors)
        ef=make_subplots(rows=2,cols=2,subplot_titles=['板闭合平移P95 / mm','留一平移P95 / mm','板闭合旋转P95 / °','留一旋转P95 / °'])
        colors=['#0072b2','#d55e00','#009e73','#cc79a7']
        for ref,color in zip(refs,colors):
            rr=[r for r in errors if r['reference']==ref];assert [r['run'] for r in rr]==runs
            for row,col,key in [(1,1,'closure_translation_p95_mm'),(1,2,'loo_translation_p95_mm'),(2,1,'closure_rotation_p95_deg'),(2,2,'loo_rotation_p95_deg')]:ef.add_trace(go.Scatter(x=runs,y=[r[key] for r in rr],mode='lines+markers',name=ref,legendgroup=ref,showlegend=row==col==1,line=dict(color=color)),row=row,col=col)
        ef.update_layout(height=850,legend=dict(groupclick='togglegroup'));ef.update_xaxes(title_text='独立采集轮次（不是帧编号）')
        error_caption='仅本页通过轮次。每个颜色是一种Tracker输入参考，四子图保持同色。板闭合Y_i=G_i X C_i对比本轮平均板位姿；留一删除该帧重新拟合，再评估其预测误差。本轮P95对实际N个有效关键帧误差取95百分位；横轴独立轮次，mm/°分别显示，不是跨轮方差或绝对精度。'
        source_table='<h2>逐轮数值与实际输入</h2><table border="1" cellpadding="7"><tr><th>参考</th><th>轮次</th><th>有效帧</th><th>运动约束数</th><th>闭合P95/mm</th><th>留一P95/mm</th><th>矩阵/输入</th></tr>'
        for row in errors:
            ref,run=row['reference'],row['run'];folder=c['_out']/eye/(f'handeye_station_{ref}' if ref in c['stations'] else f'handeye_world/{ref}')/run
            source_table+=f'<tr><td>{ref}</td><td>{run}</td><td>{row["used_frames"]}</td><td>{row["motion_pairs"]}</td><td>{row["closure_translation_p95_mm"]:.4f}</td><td>{row["loo_translation_p95_mm"]:.4f}</td><td><a href="{link(folder/"extrinsics.json")}">逐轮矩阵与全部诊断</a> / <a href="{link(folder/"input_poses.json")}">实际样本</a></td></tr>'
        source_table+='</table>'
        body+='<p><a href="handeye_reference_errors.html">同口径误差对照图</a> · <a href="handeye_reference_errors.csv">同口径逐轮误差CSV</a></p><p>传感器空间图：固定Tracker时散点为X的平移，蓝色；固定Camera时散点为inv(X)的平移−Rᵀt，橙色。文字是独立轮次，菱形是平均外参（固定Camera时为该平均外参的逆，不另平均逆矩阵）。红X绿Y蓝Z正轴，单轮15mm、均值30mm、固定坐标原点35mm。下拉切换参考与固定传感器，不改变本页的轮次范围；上表RMS始终统计X的平移。</p>'
        metadata='<meta name="handeye-run-scope" content="standard-accepted"><script type="application/json" id="handeye-report-scope">'+json.dumps(scope,ensure_ascii=False)+'</script>'
        e.write_page(page/'handeye_camera.html',f'6．{eye_label}手眼标定及误差 · 仅{R}轮标准通过结果',metadata+body+source_table,[('仅'+', '.join(runs)+f'共{R}轮；与上表使用同一个standard_mean_extrinsics.json，不含未通过同步检查的轮次。',sensor_figure(c,eye,data)),(error_caption,ef)])
        e.write_page(page/'handeye_reference_errors.html',f'{eye_label}各参考误差 · 仅{R}轮',metadata+'<p><a href="handeye_camera.html">返回同口径手眼结果</a> · <a href="handeye_reference_errors.csv">误差CSV</a></p>'+source_table,[(error_caption,ef)])

