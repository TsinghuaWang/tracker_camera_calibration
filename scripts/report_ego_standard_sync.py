#!/usr/bin/env python3
"""Separate original-standard synchronization acceptance from exploratory Ego solves."""
import hashlib
import html
import json
import os
from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import analyze_ego_stereo as e
import handeye_pipeline as p


def report(c):
    if not c.get('strict_standard_sync_only'):return
    out=c['_out'];sync=e.read(out/'synchronization_audit.json')['runs'];threshold=c['extraction']['minimum_sync_correlation']
    accepted=[r['run'] for r in sync if r.get('method','angular_speed_pearson')=='angular_speed_pearson' and r['correlation']>=threshold]
    rejected=[dict(run=r['run'],status='not_passed_original_sync_gate',original_best_angular_pearson=r.get('original_angular_best_correlation',r['correlation']),minimum_angular_pearson=threshold,alternative_sync_is_diagnostic_only=True) for r in sync if r['run'] not in accepted]
    assert accepted and rejected
    refs=[*c['stations'],'standing','raw'];means={};rows=[];errors=[];source={};fig=go.Figure();groups=[]
    for ref in refs:
        start=len(fig.data);e.axes(fig,np.eye(4),.035,'固定Tracker O',True)
        fig.add_trace(go.Scatter3d(x=[0],y=[0],z=[0],mode='markers+text',text=['Tracker O'],name='固定Tracker原点',marker=dict(size=6,color='#222')))
        for eye,color in [('left_optical','#2679aa'),('right_optical','#e87c28')]:
            means.setdefault(eye,{})
            folder=out/eye/(f'handeye_station_{ref}' if ref in c['stations'] else f'handeye_world/{ref}')
            results=[]
            for run in accepted:
                file=folder/run/'extrinsics.json';source[str(file.relative_to(e.ROOT))]=e.sha(file);ex=e.read(file);results.append(ex)
                errors.append(dict(eye=eye,reference=ref,run=run,used_frames=ex['used_keyframe_count'],motion_pairs=ex['primary_motion_pairs'],closure_translation_p95_mm=ex['stationary_board_closure']['translation_p95_mm'],closure_rotation_p95_deg=ex['stationary_board_closure']['rotation_p95_deg'],loo_translation_p95_mm=ex['leave_one_keyframe_out']['translation_p95_mm'],loo_rotation_p95_deg=ex['leave_one_keyframe_out']['rotation_p95_deg']))
            T=np.array([r['T_tracker_camera'] for r in results]);rep=p.repeatability(T,accepted);M=np.array(rep['T_mean'])
            assert np.allclose(M[:3,3],T[:,:3,3].mean(0),atol=1e-14)
            assert np.allclose(M[:3,:3],Rotation.from_matrix(T[:,:3,:3]).mean().as_matrix(),atol=1e-14)
            means[eye][ref]=dict(T_tracker_camera=M.tolist(),T_camera_tracker=np.linalg.inv(M).tolist(),accepted_runs=accepted,reference=ref,repeatability=rep,used_keyframe_counts=[r['used_keyframe_count'] for r in results],source_extrinsics=[str((folder/run/'extrinsics.json').relative_to(e.ROOT)) for run in accepted])
            rows.append(dict(eye=eye,reference=ref,runs=accepted,position_rms_mm=rep['position_rms_about_mean_mm'],rotation_rms_deg=rep['rotation_rms_about_mean_deg'],used_keyframe_counts=[r['used_keyframe_count'] for r in results]))
            xyz=T[:,:3,3]*1000
            fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],text=accepted,mode='markers+text',name=eye+'标准通过各轮相机原点',marker=dict(color=color,size=5)))
            for run,t in zip(accepted,T):e.axes(fig,t,.015,eye+' '+run)
            e.axes(fig,M,.03,eye+'标准通过均值')
            fig.add_trace(go.Scatter3d(x=[M[0,3]*1000],y=[M[1,3]*1000],z=[M[2,3]*1000],mode='markers',name=eye+'四轮均值',marker=dict(color=color,size=8,symbol='diamond')))
        groups.append(list(range(start,len(fig.data))))
    for i,t in enumerate(fig.data):t.visible=i in groups[0]
    fig.update_layout(height=800,title='原标准同步通过轮次的相机—Tracker空间关系',scene=dict(aspectmode='data',xaxis_title='Tracker X / mm',yaxis_title='Tracker Y / mm',zaxis_title='Tracker Z / mm'),updatemenus=[dict(buttons=[dict(label=ref,method='update',args=[dict(visible=[i in group for i in range(len(fig.data))])]) for ref,group in zip(refs,groups)],x=0,y=1.1)])
    result=dict(status='standard_summary_with_reported_sync_failures',requested_runs=c['runs'],accepted_runs=accepted,not_standard_accepted_runs=rejected,means=means,repeatability=rows,source_sha256=source,rule='Original C2 automatic angular-speed synchronization Pearson>=configured.9; same existing static midpoint plus +/-0.25s average; no new user timing rule. Failed run retained, never marked standard passed. Position mean arithmetic, rotation SO3 mean; RMS denominator accepted run count, sample covariance denominator count-1.',hardware_identity=c.get('hardware_identity'),full_five_run_files_are_diagnostic_when_containing_failed_run=True)
    result['per_run_errors']=errors;result['excluded_keyframe_numbers_by_eye']={eye:e.excluded_keyframes(c,eye) for eye in c['eyes']};e.save(out/'standard_mean_extrinsics.json',result)
    for file in [out/'mean_extrinsics_all_references.json',out/'summary.json',*list((out/'mean_extrinsics').rglob('*.json'))]:
        if file.exists():
            data=e.read(file);data.update(standard_acceptance_status='diagnostic_aggregate_contains_nonstandard_run10',standard_accepted_runs=accepted,not_standard_accepted_runs=rejected,standard_mean_file=str((out/'standard_mean_extrinsics.json').relative_to(e.ROOT)));e.save(file,data)
    R=len(accepted)
    intro='<p><a href="index.html">批次入口</a> · <a href="standard_mean_extrinsics.json">标准通过轮次均值矩阵/来源</a></p><p>按用户要求沿用原C2处理方式，不采用新提出的同步接受规则：视频静止段取中点一帧，Tracker仍用原average_pose函数取中点±0.25s有效样本；逐样本H=inv(S_raw)G_raw后对共同有效位置/SO(3)平均。原同步自动检查Pearson≥0.9。通过轮次'+html.escape(str(accepted))+'；未通过'+html.escape(str(rejected))+'。未删除第10轮原数据；其替代同步与候选外参只作诊断。</p>'
    intro+=f'<p>左右目用户排除编号：{ {eye:e.excluded_keyframes(c,eye) for eye in c["eyes"]} }，原编号保留。以下表格和空间图只汇总{R}个标准通过的独立轮次。位置RMS=sqrt(Σ||t_r−t_mean||²/{R})，旋转为相对SO(3)均值最短角的RMS，样本方差分母{R-1}。这些是重复性，不是绝对精度。固定Tracker原点，散点为X=T_tracker_camera平移（相机原点在Tracker中），蓝/橙区分两目，文字为轮次，菱形为均值；红X绿Y蓝Z正轴，单轮15mm、均值30mm、固定原点35mm。下拉只切换原Tracker输入参考，不混合两目或参考。矩阵平移m，图表mm，角度°，四元数xyzw。</p><table border="1" cellpadding="8"><tr><th>光学目</th><th>输入参考</th><th>有效轮次</th><th>各轮有效帧</th><th>位置RMS/mm</th><th>旋转RMS/°</th></tr>'
    for r in rows:intro+=f'<tr><td>{r["eye"]}</td><td>{r["reference"]}</td><td>{r["runs"]}</td><td>{r["used_keyframe_counts"]}</td><td>{r["position_rms_mm"]:.6f}</td><td>{r["rotation_rms_deg"]:.6f}</td></tr>'
    intro+='</table><p>其他现有包含5轮的均值和空间图是包含第10轮候选的诊断结果，不能与本标准通过汇总混称。该轮原始视频/PnP与连续Tracker轨迹本身保留；只有跨传感器配对的标准资格未通过。</p>'
    errorfig=make_subplots(rows=2,cols=2,subplot_titles=['板闭合平移P95 / mm','留一平移P95 / mm','板闭合旋转P95 / °','留一旋转P95 / °'])
    for eye in c['eyes']:
        for ref in refs:
            rr=[r for r in errors if r['eye']==eye and r['reference']==ref];name=eye+' / '+ref
            for row,col,key in [(1,1,'closure_translation_p95_mm'),(1,2,'loo_translation_p95_mm'),(2,1,'closure_rotation_p95_deg'),(2,2,'loo_rotation_p95_deg')]:errorfig.add_trace(go.Scatter(x=accepted,y=[r[key] for r in rr],mode='lines+markers',name=name,legendgroup=name,showlegend=row==col==1),row=row,col=col)
    errorfig.update_layout(height=850);errorfig.update_xaxes(title_text='独立采集轮次（不是帧编号）')
    e.write_page(out/'standard_handeye.html','Ego第二批：原标准同步通过结果',intro,[('标准同步通过轮次各目安装位置/朝向，两个光学目独立求解，不代表多相机在实验室中的真实布局。',fig),('仅06–09标准通过轮次。每条图例表示一个光学目/Tracker输入参考，横轴独立轮次。板闭合Y_i=G_i X C_i与本轮SE(3)平均板姿态比较，平移为板原点距离；留一为删去该帧重新求解后预测其板位姿。每轮P95取本轮实际N个有效关键帧误差95百分位，mm/°分别显示；不是跨轮标准差或绝对精度。',errorfig)])
    notice='<aside id="original-standard-sync-status" style="padding:16px;margin:18px;background:#fff1d8;border:1px solid #d3a257"><strong>当前按原C2标准：'+html.escape(str(accepted))+'同步通过，'+html.escape(str([r['run'] for r in rejected]))+'未通过原0.9检查。</strong>中段0.5s均值方法没有改。未通过轮次的替代对齐只作诊断；包含它们的全部轮次手眼均值/配对图不作标准合格结果。<a href="URL">查看标准通过轮次的外参及空间图</a>。原数据、独立PnP和连续Tracker轨迹仍保留全部请求轮次。</aside>'
    for file in out.rglob('*.html'):
        if file.name=='standard_handeye.html':continue
        text=file.read_text();text=re.sub(r'<aside id="original-standard-sync-status"[\s\S]*?</aside>','',text)
        link=os.path.relpath(out/'standard_handeye.html',file.parent);banner=notice.replace('URL',link)
        text=re.sub(r'(</h1>)',lambda m:m[0]+banner,text,count=1);file.write_text(text)
    from render_ego_accepted_eye_report import render as render_accepted_eye_pages
    render_accepted_eye_pages(c,result)
    return result


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True,type=Path);args=ap.parse_args();report(e.load_config(args.config))
