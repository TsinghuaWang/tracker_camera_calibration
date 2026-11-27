#!/usr/bin/env python3
"""Combine reviewed optical-eye reports, matrices and stereo consistency in one Ego entry."""
import argparse
import html
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial.transform import Rotation
import handeye_pipeline as p
import analyze_ego_stereo as ego


STYLE='body{font:16px/1.75 system-ui;max-width:1450px;margin:28px auto;padding:0 24px;color:#253c50}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{border:1px solid #c6d4df;padding:8px;text-align:left}th{background:#edf4fa}a{color:#126d9b}section{padding:12px 0}.note{background:#eef6fb;padding:15px;border-left:4px solid #3489b4}code{white-space:pre-wrap}'


def write(out,title,body):
    out.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style><h1>'+html.escape(title)+'</h1>'+body+'</html>')


def explain_pages(c):
    from explain_html_reports import annotate_file,write_coverage,END,original
    records=[]
    used=[p.load(c['_out']/'left_optical'/f'handeye_station_{c["reference_station"]}'/r/'extrinsics.json')['used_keyframe_count'] for r in c['runs']]
    exclusions={eye:ego.excluded_keyframes(c,eye) for eye in c['eyes']}
    guide=f'<section><h3>Ego本批专属说明</h3><p>{c["source_batch"]} · {c.get("batch_label","")}：轮次{c["runs"]}，每轮{c["detected_keyframes"]}个中途停留；按目排除编号{exclusions}，原编号不重排。主站左目各轮有效帧数{used}，各参考/目实际帧数以自身表格为准。左右目对应视频半边以本批配置的XML索引映射为准；它们是逻辑身份。实际基站{c["stations"]}。</p><p>Standing/Raw读取原生位姿；站本体逐样本inv(S_raw)G_raw后平均中段。完整轨迹含起始/返回及经过被排除姿态的原始采样，关键点是窗口均值。PnP位置为T_board_camera；外参图为T_tracker_camera或其逆。外参跨轮RMS分母为成功轮数，关键点样本方差分母为有效轮数−1；轮内方差按原采样，不能混当多轮。红X绿Y蓝Z为正轴，颜色/轮次以各图图例为准。矩阵m、图表mm、方差mm²、角度°、四元数xyzw；缺失不插值，拟合残差与重复性不是绝对精度。</p></section>'
    if c.get('automatic_ego_parameters'):
        guide += '<p>设备身份、参考站和双目映射来自本批输入。采集按相机与 Tracker 刚性固定、标定板和基站固定、各轮姿态顺序一致处理。</p>'
    elif c.get('hardware_identity'):
        guide+='<p><strong>硬件身份：</strong>用户确认本批与2026-11-25为同一双目相机，与2026-11-24第一批01–05为不同相机。复用的采集UUID不是物理相机序列号；只使用本批XML与本批独立数据求解。</p>'
    # A date root may also contain other batches and immutable parameter studies.
    # Annotate only this configuration's generated optical-eye stages.
    derived_roots=[c['_derived']/'camera_poses',*[c['_derived']/'groups'/eye for eye in c['eyes']]]
    derived_pages={file for directory in derived_roots for file in directory.rglob('*.html')}
    for file in sorted(set(c['_out'].rglob('*.html'))|derived_pages):
        rec=annotate_file(file);text=file.read_text();clean=original(text)
        notice=(f'<p><strong>当前手眼输入按目排除：{html.escape(str(exclusions))}。</strong>原编号不重排；被排除姿态在该目的派生关键点统计中显示为缺失/空值，不能读作0毫米波动。完整原轨迹及独立相机PnP/极线检查仍保留原观测。</p>' if any(exclusions.values()) else '')
        folded=notice+'<details><summary>Ego本批：双目映射、排除策略及采样口径（展开）</summary>'+guide+'</details>'
        text=text.replace(END,folded+END,1);assert original(text)==clean;file.write_text(text)
        rec['after_sha256']=p.sha(file);rec['ego_specific_addendum']=True;records.append(rec)
    write_coverage(records,merge=True)


def main(c):
    count=len(c['runs'])
    total_keyframes=count*c['detected_keyframes']
    selection = c.get('_round_selection', {})
    requested = selection.get('requested_run_ids', c['runs'])
    skipped = selection.get('skipped_runs', [])
    exclusions={eye:ego.excluded_keyframes(c,eye) for eye in c['eyes']}
    eye_names={eye:('左光学目' if eye=='left_optical' else '右光学目')+'（视频'+('左' if v['video_half']=='left' else '右')+'半）' for eye,v in c['eyes'].items()}
    refs=[*c['stations'],'standing','raw'];stats=[];rows=[];matrices={};sources={}
    for eye in c['eyes']:
        matrices[eye]={}
        for ref in refs:
            folder=c['_out']/eye/(f'handeye_station_{ref}' if ref in c['stations'] else f'handeye_world/{ref}')
            if ref in c['stations']:rep=p.load(folder/'repeatability_pipeline.json')['tracker_fixed_all_runs']
            else:rep=next(r for r in p.load(c['_out']/eye/'handeye_world/results.json')['frames'] if r['reference_frame']==ref)['repeatability']
            per_run=[p.load(folder/run/'extrinsics.json') for run in c['runs']]
            for run,r in zip(c['runs'],per_run):
                sources[str((folder/run/'extrinsics.json').relative_to(p.PROJECT))]=p.sha(folder/run/'extrinsics.json')
                assert set(exclusions[eye]).isdisjoint(r['used_keyframe_numbers'])
            T=np.array(rep['T_mean']);Tinverse=np.linalg.inv(T)
            matrices[eye][ref]=dict(T_tracker_camera=T.tolist(),T_camera_tracker=Tinverse.tolist(),quaternion_tracker_camera_xyzw=Rotation.from_matrix(T[:3,:3]).as_quat().tolist(),
                 camera_origin_in_tracker_mm=(T[:3,3]*1000).tolist(),tracker_origin_in_camera_mm=(Tinverse[:3,3]*1000).tolist(),
                 repeatability=rep,run_ids=c['runs'],eye=eye,excluded_keyframe_numbers=exclusions[eye],xml_camera_index=c['eyes'][eye]['xml_camera_index'],source_video_half=c['eyes'][eye]['video_half'],reference=ref,source_extrinsics_files=[str((folder/run/'extrinsics.json').relative_to(p.PROJECT)) for run in c['runs']])
            p.save(c['_out']/f'mean_extrinsics/{eye}/{ref}.json',matrices[eye][ref])
            rows.append(dict(eye=eye,reference=ref,run_count=len(per_run),used_frames=sum(r['used_keyframe_count'] for r in per_run),
                             position_rms_mm=rep['position_rms_about_mean_mm'],rotation_rms_deg=rep['rotation_rms_about_mean_deg'],
                             position_std_sample_xyz_mm=rep['position_std_sample_mm'],
                             mean_board_closure_translation_p95_mm=float(np.mean([r['stationary_board_closure']['translation_p95_mm'] for r in per_run]))))
            for r in per_run:stats.append(dict(eye=eye,reference=ref,run=r['run'],used_keyframes=r['used_keyframe_count'],missing_keyframes=r['missing_keyframe_numbers'],
                 motion_pairs=r['primary_motion_pairs'],closure_p95_mm=r['stationary_board_closure']['translation_p95_mm'],closure_p95_deg=r['stationary_board_closure']['rotation_p95_deg'],
                 loo_p95_mm=r['leave_one_keyframe_out']['translation_p95_mm'],loo_p95_deg=r['leave_one_keyframe_out']['rotation_p95_deg']))
    S=np.array(c['T_right_optical_left_optical']);stereo=[]
    for ref in refs:
        L=np.array(matrices['left_optical'][ref]['T_tracker_camera']);R=np.array(matrices['right_optical'][ref]['T_tracker_camera'])
        measured=np.linalg.inv(R)@L
        delta=p.math.difference(S,measured)
        stereo.append(dict(reference=ref,T_right_left_from_handeye_means=measured.tolist(),provided_T_right_left=S.tolist(),
                           translation_difference_mm=delta['translation_mm'],rotation_difference_deg=delta['rotation_deg'],
                           implied_baseline_mm=float(np.linalg.norm(measured[:3,3])*1000)))
    p.save(c['_out']/'mean_extrinsics_all_references.json',dict(camera_id='ego',device_uuid=c['device_uuid'],camera_serial_kind='Physical serial not recorded; optical-eye labels are logical identities.',
        tracker_serial=c['tracker_serial'],hardware_identity=c.get('hardware_identity'),convention='p_tracker = T_tracker_camera @ p_optical_eye',translation_unit='m',quaternion_order='xyzw',
        eye_mapping={eye:dict(xml_camera_index=v['xml_camera_index'],video_half=v['video_half'],video_x_range=v['video_x_range']) for eye,v in c['eyes'].items()},primary_reference=c['reference_station'],excluded_keyframe_numbers=c.get('excluded_keyframe_numbers',[]),excluded_keyframe_numbers_by_eye=exclusions,all_requested_runs_retained=not skipped,requested_run_count=len(requested),
        requested_run_ids=requested, used_run_ids=c['runs'], skipped_runs=skipped, means=matrices,stereo_consistency=stereo,
        average_definition=f'{count} independent run translations arithmetic mean and rotations Rotation.mean(); no averaging across reference alternatives or two eyes.',source_sha256=sources))
    p.save(c['_out']/'summary.json',dict(repeatability=rows,per_run=stats,stereo_consistency=stereo,
                                       requested_run_ids=requested, used_run_ids=c['runs'], skipped_runs=skipped))
    p.write_csv(c['_out']/'summary_per_run.csv',[dict(r,missing_keyframes=';'.join(map(str,r['missing_keyframes']))) for r in stats])
    # Fixed physical Tracker coordinates: both optical eyes and all five calibrations for every input reference.
    fig=go.Figure();groups=[]
    for ref in refs:
        start=len(fig.data);ego.axes(fig,np.eye(4),.035,'Tracker原点',True)
        fig.add_trace(go.Scatter3d(x=[0],y=[0],z=[0],mode='markers+text',text=['Tracker O'],name='固定Tracker原点',marker=dict(color='#222',size=6)))
        for ei,eye in enumerate(c['eyes']):
            folder=c['_out']/eye/(f'handeye_station_{ref}' if ref in c['stations'] else f'handeye_world/{ref}')
            Ts=np.array([p.load(folder/run/'extrinsics.json')['T_tracker_camera'] for run in c['runs']]);M=np.array(matrices[eye][ref]['T_tracker_camera']);xyz=Ts[:,:3,3]*1000
            fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],text=c['runs'],mode='markers+text',name=eye_names[eye]+'各轮相机原点',marker=dict(size=4,color=['#2583b5','#e47630'][ei]),textposition='top center'))
            for run,T in zip(c['runs'],Ts):ego.axes(fig,T,.015,eye+' '+run)
            fig.add_trace(go.Scatter3d(x=[M[0,3]*1000],y=[M[1,3]*1000],z=[M[2,3]*1000],mode='markers',name=eye_names[eye]+f'{count}轮均值',marker=dict(size=8,symbol='diamond',color=['#2583b5','#e47630'][ei])))
            ego.axes(fig,M,.03,eye+'均值')
        groups.append(list(range(start,len(fig.data))))
    for i,tr in enumerate(fig.data):tr.visible=i in groups[0]
    buttons=[dict(label=ref.title() if ref in ['standing','raw'] else ref,method='update',args=[dict(visible=[i in g for i in range(len(fig.data))]),dict(title=f'Ego双目外参 · 固定Tracker · 输入参考 {ref}')]) for ref,g in zip(refs,groups)]
    fig.update_layout(title='Ego双目外参 · 固定Tracker · 输入参考 '+refs[0],height=850,updatemenus=[dict(buttons=buttons,x=0,y=1.1)],
                      scene=dict(aspectmode='data',xaxis_title='Tracker X / mm',yaxis_title='Tracker Y / mm',zaxis_title='Tracker Z / mm'))
    intro='<p><a href="index.html">返回总览</a></p><p>固定同一个Tracker物理坐标系，蓝/橙散点分别为左/右光学目在Tracker中的原点：X=T_tracker_camera的平移。01–05是独立标定轮次，不是同一次录制的采样。菱形为各目五轮均值，细轴长15mm、均值轴长30mm、Tracker原点轴长35mm。红X、绿Y、蓝Z始终表示对应坐标系的正轴；线段从原点向正轴端延伸。下拉只切换Tracker输入参考，不把不同参考/左右目平均为一个传感器。两目的相对外参未知于求解，各自独立求解后再与提供的双目外参核验。</p>'
    intro=intro.replace('01–05',str(c['runs'])).replace('五轮',f'{count}轮')
    write(c['_out']/'tracker_camera_stereo.html','Ego双目与Tracker相对空间位姿',intro+fig.to_html(full_html=False,include_plotlyjs=True))
    sync = {row['run']: row for row in p.load(c['_out']/'synchronization_audit.json')['runs']}
    leftbase=c['_out']/'left_optical'
    body = (f'<p class="note">{html.escape(str(c["source_batch"]))} · 采集 {len(requested)} 轮，'
            f'纳入计算 {count} 轮 {html.escape(str(c["runs"]))}，每轮 {c["detected_keyframes"]} 个中途停留。'
            f'按目排除的编号为 {html.escape(str(exclusions))}。</p>')
    if skipped:
        body += '<h2>跳过的轮次</h2><ul>'
        for failure in skipped:
            detail = f'{failure["run"]} 轮 · {failure["stage"]} · {failure["reason"]}'
            body += f'<li>{html.escape(detail)}</li>'
        body += '</ul><p><a href="round_selection.json">轮次筛选记录</a></p>'
    if c.get('automatic_ego_parameters'):
        body += (f'<p class="note">自动输入使用本批原始 XML 和采集记录，按图像高度选用检测配置 '
                 f'{html.escape(c["detector_profile"])}。同步、双目几何和跨轮质量检查采用既有门限。'
                 '采集按相机与 Tracker 刚性固定、标定板和基站固定、各轮姿态顺序一致处理。</p>')
    elif c.get('hardware_identity'):
        body+='<p class="note">硬件：用户确认本批与'+html.escape(str(c['hardware_identity'].get('same_physical_stereo_camera_as','本批配置所记硬件组')))+'使用同一实际双目相机；相机物理序列号未记录。使用本批实际XML、尺寸和半边映射。采集UUID不等于物理序列号，原已选外参不作为本次求解输入。</p>'
    if c.get('actual_eye_order'):
        audit_path = c['_out'] / 'input_audit.json'
        audit_rows = p.load(audit_path)['runs'] if audit_path.is_file() else []
        configured_order = c.get('recorded_job_eye_order')
        orders = {row['run']: row.get('recorded_eye_order', configured_order) or '未记录' for row in audit_rows}
        recorded = html.escape(str(orders) if orders else configured_order or '未记录')
        mapping = html.escape(str({eye: (value['xml_camera_index'], value['video_half'])
                                   for eye, value in c['eyes'].items()}))
        body += (f'<p class="note">本批XML的相机编号映射为{mapping}。原始采集记录的目顺序为{recorded}。'
                 '使用两目PnP和双目R/t独立判别。<a href="diagnostics/eye_mapping/eye_mapping_verification.json">映射核验</a>'
                 ' · <a href="diagnostics/eye_mapping/xml_eye_assignment_diagnostic.json">两种假设的逐帧结果</a>。</p>')
    camera_summary=p.load(c['_out']/'camera_only/summary.json')
    checks=camera_summary['stereo_checks']
    primary=[x for x in stats if x['reference']==c['reference_station']]
    quality=dict(camera_valid_frames_by_eye={eye:{x['run']:x['valid_pnp_count'] for x in camera_summary['eyes_and_runs'] if x['eye']==eye} for eye in c['eyes']},
                 primary_closure_p95_translation_mm_range=[min(x['closure_p95_mm'] for x in primary),max(x['closure_p95_mm'] for x in primary)],
                 stereo_pnp_paired_frame_count=len(checks),
                 stereo_pnp_median_translation_mm=float(np.median([x['board_origin_prediction_distance_mm'] for x in checks])) if checks else None,
                 stereo_pnp_median_rotation_deg=float(np.median([x['rotation_prediction_difference_deg'] for x in checks])) if checks else None,
                 interpretation='PnP residual, stationary-board closure and independent stereo consistency are separate checks. Low mono pixel residual or low repeatability RMS alone does not prove absolute accuracy. No input intrinsics or stereo constraints adjusted to improve these checks.')
    p.save(c['_out']/'quality_summary.json',quality)
    body+='<section><h2>数据质量与适用限制</h2><p>各目通过PnP检查的中途帧数：'+html.escape(str(quality['camera_valid_frames_by_eye']))+'。实际手眼还要与本参考下有效Tracker窗口配对，可能更少；没有降低标签数量、空间覆盖或2px重投影门槛补帧。</p>'
    if checks:body+=f'<p>同帧两目独立PnP相对所给XML双目外参的板原点预测距离，中位数{quality["stereo_pnp_median_translation_mm"]:.3f}mm，角差中位数{quality["stereo_pnp_median_rotation_deg"]:.3f}°（{len(checks)}个两目均通过的帧）。主参考站两目逐轮板闭合平移P95范围{quality["primary_closure_p95_translation_mm_range"]}mm。这些是内部一致性检查，不是外部真值误差；明显偏大时不能仅凭跨轮RMS宣布标定准确。</p>'
    body+='<p><a href="quality_summary.json">完整质量摘要</a>。未据此删轮、改内参或强制使用XML基线约束求解；本批分析不自动替换已经选用的Tracker—Ego外参。</p></section>'
    body+='<section><h2>分析与交互入口</h2><p><a href="left_optical/reviewed_analysis/index.html">左光学目：完整7项标准分析</a> · <a href="right_optical/reviewed_analysis/index.html">右光学目：完整7项标准分析</a> · <a href="tracker_camera_stereo.html">固定Tracker看左右目5轮外参</a></p><p><a href="left_optical/tracker_world_standing.html">Standing：两站位姿和Tracker轨迹</a> · <a href="left_optical/tracker_world_raw.html">Raw：两站位姿和Tracker轨迹</a> · <a href="left_optical/station_comparison/tracker_stations.html">Tracker相对两基站轨迹</a> · <a href="left_optical/reviewed_analysis/tracker_keypoint_std.html">各参考关键点跨轮/窗口内波动</a> · <a href="left_optical/tracker_playback.html">四坐标表达完整时间回放</a></p><p>上述Tracker源和原始时间窗口两目共用，轨迹不重复统计为10轮；手眼排除按目独立应用，排除点不进入该目各参考拟合或拟合残差。每个轨迹窗口包含参考原点、方向轴、关键点均值姿态轴和离线回放；失效/间隔&gt;0.1s断线、不插值。没有对应机械臂日志，仅跳过第5项，其余6项照常。</p><p><a href="left_optical/reviewed_analysis/handeye_camera.html">左目各参考手眼、误差和空间图</a> · <a href="right_optical/reviewed_analysis/handeye_camera.html">右目各参考手眼、误差和空间图</a> · <a href="camera_only/index.html">双目矫正、PnP、原图和双目一致性</a> · <a href="camera_only/static_segments.html">停留段和关键帧时刻</a></p></section>'
    body+='<h2>五轮外参重复性</h2><p>各行分别独立求解，每轮Park旋转对数SVD＋平移线性最小二乘，使用有效N帧的N(N−1)/2个相关运动对；无非线性初值，无固定Z。位置RMS=√(Σ||t_r−t̄||²/5)，旋转RMS是相对SO(3)均值的最短角RMS，单位mm和°。样本三轴标准差分母4。它们描述重复性，不是绝对精度。板闭合/留一误差见各目标准第6项。</p><table><tr><th>光学目</th><th>Tracker输入参考</th><th>轮数</th><th>有效配对/120</th><th>外参位置RMS/mm</th><th>旋转RMS/°</th><th>样本σXYZ/mm</th></tr>'
    for r in rows:body+=f'<tr><td>{eye_names[r["eye"]]}</td><td>{r["reference"]}</td><td>{r["run_count"]}</td><td>{r["used_frames"]}</td><td>{r["position_rms_mm"]:.4f}</td><td>{r["rotation_rms_deg"]:.4f}</td><td>'+', '.join(f'{v:.4f}' for v in r['position_std_sample_xyz_mm'])+'</td></tr>'
    body+='</table><h2>实际配对与时间对齐</h2><p>视频中段最近一帧不随Tracker状态移动；Tracker最近有效要求与目标≤25ms，窗口约±0.25s，裁剪于静止段及连续有效区间。缺失会明确保留：既包括整段丢失，也包括中点附近没有合格样本；不把后者说成整个停留无数据。每个站分别筛共同有效样本，先逐样本H=inv(T_raw_station)T_raw_tracker，再对平移/SO(3)平均。Standing/Raw直接平均自身原生Tracker输入。全部要求connected、pose_valid、usable、有限矩阵、状态200。</p><table><tr><th>轮次</th><th>视频→Tracker偏移/s</th><th>角速度Pearson</th><th>对齐方法/独立验证</th><th>左目有效/原定</th><th>右目有效/原定</th><th>不参与编号：左 / 右</th><th>运动对数：左 / 右</th></tr>'
    for run in c['runs']:
        s = sync[run]
        r=next(r for r in stats if r['eye']=='left_optical' and r['reference']==c['reference_station'] and r['run']==run)
        rr=next(x for x in stats if x['eye']=='right_optical' and x['reference']==c['reference_station'] and x['run']==run)
        method=('整场景运动状态；宏F1='+format(s['motion_state_verification']['macro_f1'],'.6f')) if s.get('method')=='scene_tracker_motion_state_fallback' else '角速度Pearson主方法'
        body+=f'<tr><td>{run}</td><td>{s["offset_seconds"]:.4f}</td><td>{s["correlation"]:.6f}</td><td>{method}</td><td>{r["used_keyframes"]}/{c["detected_keyframes"]}</td><td>{rr["used_keyframes"]}/{c["detected_keyframes"]}</td><td>{r["missing_keyframes"]} / {rr["missing_keyframes"]}</td><td>{r["motion_pairs"]} / {rr["motion_pairs"]}</td></tr>'
    body+='</table><p>tracker相对单调时间=视频PTS+上表偏移，正式时间尺度固定1。对旋转速度按本批配置范围搜索；前后半段、仿射漂移诊断保存在synchronization_audit.json。软件运动匹配不等于曝光硬同步，原始双目曝光同步没有被证明。S/E如无合格Tracker样本保持缺失，不补造。</p>'
    alternative=[sync[run] for run in c['runs'] if sync[run].get('method')=='scene_tracker_motion_state_fallback']
    if alternative:
        body+='<p class="note">部分轮次原角速度Pearson未通过0.9，未降低该门限。配置显式允许独立整场景/Tracker运动状态检验：两类及宏F1≥0.95、前后半宏F1≥0.9、偏移差≤0.15s才通过；两种分数不混用。<a href="camera_only/synchronization_fallback/'+alternative[0]['run']+'.html">运动状态对齐曲线、原失败分数、公式及局限</a>。仍是软件对齐，0.4s中心差分、10Hz图像限制时间分辨率，不能据此宣称曝光硬同步或毫秒级精度。</p>'
    body+='<h2>两目求解后的独立几何核验</h2><p>X_L为左目→Tracker，X_R为右目→Tracker，则S_HE=inv(X_R)X_L为右目←左目。下表比较五轮均值导出的S_HE与内参文件提供的S（基线以本批XML为准）：平移为两变换平移向量距离，旋转为最短角。是两种估计的一致性残差，不是绝对精度，也没有用已给S约束手眼求解。</p><table><tr><th>Tracker输入参考</th><th>基线/mm</th><th>相对已给双目外参平移差/mm</th><th>旋转差/°</th></tr>'
    for s in stereo:body+=f'<tr><td>{s["reference"]}</td><td>{s["implied_baseline_mm"]:.4f}</td><td>{s["translation_difference_mm"]:.4f}</td><td>{s["rotation_difference_deg"]:.4f}</td></tr>'
    body+='</table><h2>矩阵、数据和核验</h2><p><a href="mean_extrinsics_all_references.json">左右目所有参考的5轮平均外参、逆矩阵及重复性</a> · <a href="summary_per_run.csv">40次独立求解的逐轮结果表</a> · <a href="independent_verification.json">独立原始数据重建、OpenCV/留一/回放核验</a> · <a href="input_audit.json">当前输入哈希</a> · <a href="normalization_manifest.json">规范副本及复制SHA核验</a> · <a href="synchronization_audit.json">同步诊断</a></p><p>所有T_tracker_camera都是光学目→Tracker，矩阵平移m、图表mm、角度°、四元数xyzw。相机光学轴X右/Y下/Z前。物理序列号未记录，EGO-UUID-eye只为逻辑目身份。每种参考单独保存均值，不跨参考混合，不覆盖GoPro正式外参。</p><p><a href="../../../docs/archive/previous_pipelines/Ego双目手眼标定流程.md">本批流程与说明</a> · <a href="../../../configs/cameras/ego/pipeline_2026-11-24.json">主配置</a></p>'
    body=body.replace('../../../configs/cameras/ego/pipeline_2026-11-24.json',__import__('os').path.relpath(c['_config_path'],c['_out']))
    body=body.replace('../../../docs/archive/previous_pipelines/Ego双目手眼标定流程.md',__import__('os').path.relpath(p.PROJECT/'docs/PIPELINE.md',c['_out']))
    body+=f'<p>时间匹配分数为视频粗板姿态与Tracker旋转差分角速度的Pearson相关：两者先按本批配置上限{c.get("sync_angular_speed_clip_rad_s",1.2)}rad/s限幅，只使用双方有效端点，时间比例固定1。同步图保留差分曲线，不将搜索步长当作同步精度。可用采样覆盖口径、原始上限分数、半段及仿射诊断见synchronization_audit.json。</p>'
    if (c['_out']/'diagnostics/stereo_epipolar_rectification/index.html').exists():
        body+='<p><a href="diagnostics/stereo_epipolar_rectification/index.html">双目极线校正原图/横线/角点放大检查</a>：该独立图像检查沿用原始PnP观测，保留本批配置中可能主动排除姿态的原始图像观测，不因手眼筛选改变像素残差统计。</p>'
    if c.get('handeye_revision', {}).get('previous_results_archive'):
        body+='<p><a href="diagnostics/keyframe11_exclusion/index.html">本批11号排除前后对照</a> · <a href="diagnostics/keyframe11_exclusion/comparison.json">矩阵与逐轮核验</a>。原版本与来源哈希见'+html.escape(c['handeye_revision']['previous_results_archive'])+'；左右目各自排除范围见本批配置与本页说明。</p>'
    body=body.replace('轨迹不重复统计为10轮',f'轨迹不重复统计为{count*2}轮').replace('五轮',f'{count}轮').replace('5轮',f'{count}轮').replace('||²/5)',f'||²/{count})').replace('样本三轴标准差分母4',f'样本三轴标准差分母{count-1}').replace('有效配对/120',f'有效配对/{total_keyframes}').replace('40次独立求解',f'{count*len(c["eyes"])*len(refs)}次独立求解')
    write(c['_out']/'index.html',f'Ego双目—Tracker · {c["source_batch"]} · {len(c["runs"])}轮标准分析',body)
    explain_pages(c)
    if c.get('strict_standard_sync_only'):
        from report_ego_standard_sync import report as report_original_standard_acceptance
        report_original_standard_acceptance(c)
    if not c.get('automatic_ego_parameters') and not c.get('portable_analysis'):
        if c.get('result_catalog_root','results/ego')!='results/ego':
            from build_ego_results_catalog import build
            build(ego.ROOT/c['result_catalog_root'],c['camera_id'])
        else:
            from build_ego_results_overview import main as build_ego_overview
            build_ego_overview()
    print('EGO SUMMARY',c['_out']/'index.html',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True,type=Path);args=parser.parse_args();main(ego.load_config(args.config))
