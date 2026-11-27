#!/usr/bin/env python3
"""Append measured-corner evidence to Ego final reports without altering calibration."""
import argparse,html,json,os,re
from pathlib import Path
import numpy as np
import analyze_ego_stereo as e
from render_ego_corner_observations import render

def report(c):
    render(c['_config_path']);payload=e.read(c['_out']/'corner_observations.json');rows=[]
    accepted=e.read(c['_out']/'standard_mean_extrinsics.json')['accepted_runs'] if c.get('strict_standard_sync_only') else c['runs']
    for eye in c['eyes']:
        records=[x for x in payload['frames'] if x['eye']==eye];valid=[r for r in records if r['status']=='ok'];sources=[]
        for run in c['runs']:
            f=c['_out']/eye/f'handeye_station_{c["reference_station"]}'/run/'extrinsics.json'
            if f.exists():sources.append(e.read(f))
        missing=[]
        for result in sources:
            for item in result['keyframe_quality']:
                if not item['used']:missing.append(dict(run=result['run'],keyframe=item['keyframe'],standard_run=result['run'] in accepted,user_excluded=item['keyframe'] in e.excluded_keyframes(c,eye),reasons=item['reasons']))
        rows.append(dict(eye=eye,runs=c['runs'],standard_handeye_runs=accepted,intended_keyframes=len(records),raw_pnp_pass=len(valid),raw_pnp_failed=len(records)-len(valid),actual_handeye_used=sum(x['used_keyframe_count'] for x in sources if x['run'] in accepted),diagnostic_handeye_used=sum(x['used_keyframe_count'] for x in sources if x['run'] not in accepted),handeye_missing_records=missing,excluded_keyframes=e.excluded_keyframes(c,eye),median_detected_corners=float(np.median([r['detected_corner_count'] for r in records])),median_pnp_used_corners=float(np.median([r['pnp_used_corner_count'] for r in records])),mean_pnp_used_corners=float(np.mean([r['pnp_used_corner_count'] for r in records])),median_pnp_rms_px=float(np.median([r['reprojection_rms_px'] for r in valid])) if valid else None,remaining_camera_failures=[dict(run=r['run'],keyframe=r['keyframe'],reason=r['status']) for r in records if r['status']!='ok']))
    summary=dict(version='ego_aprilgrid_native_2bit_v1',status='frozen_user_adopted',definition='Raw camera statistics cover all requested runs/keyframes including manual exclusions. Standard handeye count covers only standard-sync-accepted runs; diagnostic paired count separately. Corner retention is zero for frames failing overall PnP gates even when a candidate fit/mask exists. Exact candidate masks are retained for visualization/provenance. No virtual corner filling.',rows=rows,unit='counts; per-frame reprojection RMS in original px',per_frame_observations='corner_observations.json',frozen_detector_profile=c.get('frozen_detector_profile','configs/cameras/ego/frozen_detector_native_2bit_v1.json'))
    if c.get('selected_processing_profile'):
        summary.update(version='ego_parameter_optimization_2026-11-26',status='validated_optimization_copy',selected_processing_profile=c['selected_processing_profile'],frozen_detector_profile=None,baseline_frozen_detector_profile=c.get('baseline_frozen_detector_profile'))
    if c.get('frozen_optimized_profile'):
        summary.update(version=c['adopted_processing_version'],status='frozen_user_adopted',
                       frozen_optimized_profile=c['frozen_optimized_profile'],
                       frozen_optimized_profile_sha256=e.sha(e.ROOT/c['frozen_optimized_profile']))
    quality_file=c['_out']/'camera_pose_quality.json'
    quality=e.read(quality_file) if quality_file.exists() else None
    summary['configured_quality_acceptance']=c['_defaults'].get('quality_acceptance')
    summary['cross_run_quality_assessment']=e.relative(quality_file) if quality else None
    e.save(c['_out']/'camera_detection_summary.json',summary)
    table='<table><tr><th>光学目</th><th>全部原定姿态</th><th>全部PnP成功/失败</th><th>标准手眼有效帧 / 另存诊断帧</th><th>全部实测角点中位数/帧</th><th>全部PnP保留角点中位数/帧</th><th>PnP成功帧RMS中位数/px</th></tr>'
    for r in rows:table+=f'<tr><td>{r["eye"]}</td><td>{r["intended_keyframes"]}</td><td>{r["raw_pnp_pass"]} / {r["raw_pnp_failed"]}</td><td>{r["actual_handeye_used"]} / {r["diagnostic_handeye_used"]}</td><td>{r["median_detected_corners"]:.1f}</td><td>{r["median_pnp_used_corners"]:.1f}</td><td>{r["median_pnp_rms_px"]:.3f}</td></tr>'
    table+='</table>'
    frame_note='；'.join(r['eye']+'：主动排除'+str(r['excluded_keyframes'])+'，PnP未通过'+str([(v['run'],v['keyframe']) for v in r['remaining_camera_failures']]) for r in rows)
    table+='<p>'+html.escape(frame_note)+'</p>'
    table+='<p>标准手眼轮次：'+html.escape(str(accepted))+'；相机检测和角点统计则覆盖全部请求轮次。主参考实际未配对原因见下表及JSON：同帧可有多个原因；主动排除造成的空Tracker字段不解释为真实跟踪丢失。</p><details><summary>逐轮未参与手眼的原编号与原因</summary><table><tr><th>光学目</th><th>轮次</th><th>原编号</th><th>原因</th></tr>'
    for r in rows:
        for m in r['handeye_missing_records']:table+='<tr><td>'+r['eye']+'</td><td>'+m['run']+('（仅诊断）' if not m['standard_run'] else '')+'</td><td>'+str(m['keyframe'])+'</td><td>'+('用户主动排除' if m['user_excluded'] else html.escape(str(m['reasons'])))+'</td></tr>'
    table+='</table></details>'
    for file in [c['_out']/'index.html',*[c['_out']/eye/'reviewed_analysis'/name for eye in c['eyes'] for name in ['index.html','handeye_camera.html']]]:
        if not file.exists():continue
        link=lambda rel:html.escape(os.path.relpath(c['_out']/rel,file.parent),quote=True)
        body='<section id="ego-detection-evidence" style="padding:18px;margin:20px 0;background:#f0f7ff;border:1px solid #bcd"><h2>相机标签、真实角点与PnP筛选：已固化版本</h2>'
        if c.get('frozen_optimized_profile'):
            body+=f'<p>本批{html.escape(c["source_batch"])}，轮次{html.escape(str(c["runs"]))}，每轮{c["detected_keyframes"]}姿态。采用2026-11-26用户正式固化的优化参数：{html.escape(str(c["selected_processing_profile"]))}。旧1080相机采用宽窗实测角点方案，新1200相机采用按光学目固定的AprilTag边缘拟合/原生实测回退方案；同硬件同目跨批共用。入口核对实际检测通道参数、码字字典、算法代码和质量门限的冻结指纹。使用本批原XML/K/D、正确视频半边和原静止中点帧；不按跨轮方差逐帧选参数，不补造投影角点。下方空心圆大小仅显示，SUBPIX真实细化窗口和AprilTag分支由已冻结配置控制。</p>'
        elif c.get('selected_processing_profile'):
            body+=f'<p>本批{html.escape(c["source_batch"])}，轮次{html.escape(str(c["runs"]))}，每轮{c["detected_keyframes"]}姿态。2026-11-26参数优化副本，按物理硬件及光学目固定配置：{html.escape(str(c["selected_processing_profile"]))}。板仍为36h11/6×6、55mm黑边、16.5mm间隔、borderBits=2；使用各目原XML/K/D和视频半边。原始像素实测角点，多尺度仅作图像处理并按像素中心还原；不补造投影角点。配置中的扩展纠错、APRILTAG/SUBPIX及固定回退规则见本批配置，不将该副本误称为旧的冻结单次2位版本。此节只按已保存观测绘图。</p>'
        else:
            body+=f'<p>本批{html.escape(c["source_batch"])}，轮次{html.escape(str(c["runs"]))}，每轮{c["detected_keyframes"]}个中途姿态。采用第一次优化版：AprilGrid36h11、6×6、55mm外黑边、16.5mm间隔、borderBits=2；原图单次检测＋SUBPIX角点，最多2位编码纠错。使用本批XML及逐目配置的索引、视频半边和实际分辨率。未采用后续多次检测实验；本节按已保存观测与位姿绘图，不额外改变角点、PnP或外参。</p>'
        body+='<p><b>标签框/ID不等于逐角点图。</b>每标签最多4个真实角点，整板理论144个；图中只展示实际检测，不把模型投影当成新增观测。<a href="'+link('corner_observations.html')+'">查看真正的角点检测、PnP保留/剔除和重投影图</a> · <a href="'+link('corner_observations.json')+'">逐角点像素与掩码</a> · <a href="'+link('camera_detection_summary.json')+'">统计与缺失原因</a></p>'
        body+=table
        if quality:
            from ego_camera_pose_quality import required_corner_count
            total,minimum=required_corner_count(c['_board'],quality['policy'])
            body+=f'<p><b>新增相机输入门限：</b>整板{total}角点，检测及最终保留的不同物理角点均至少{minimum}个（2/3）。随后按同号姿态、每目独立，在固定板坐标系计算跨轮相机原点的s_3D=√(s_x²+s_y²+s_z²)，样本方差分母n−1，要求≤{quality["policy"]["maximum_cross_run_position_std_3d_mm"]}mm、至少2个有效正式轮次。超限或样本不足时整组同号姿态不参与正式手眼，候选位姿和原因保留；不是单PnP不确定度、双目差或手眼RMS。<a href="'+link('camera_pose_quality.html')+'">查看逐号标准差和筛选结果</a>。原始PnP成功数与最终手眼数仍分别统计，绿色角点不代表已通过跨轮门限。</p>'
        elif c['_defaults'].get('quality_acceptance'):
            body+='<p>程序已配置新的角点/跨轮标准差门限；此代结果未保存camera_pose_quality.json，不能称为已按新门限重算。仅补图不会重新筛选手眼输入。</p>'
        body+='<p>实测角点：原图实际检出的标签四顶点；PnP保留：通过原3px角点外点门限、最终用于该帧拟合的点；剔除：已观测但不用于最终拟合。整帧PnP失败时不把任何点称为可靠PnP内点。拟合初始化仍要求至少4标签、2行2列、16角点、正深度、保留角点RMS≤2px；本代正式输入还须通过上方至少96实测角点及跨轮2mm门限，不能把16角点当作最终接纳数。图例：绿色保留实测点，红×剔除点，橙圈仅检测未可靠拟合，蓝＋为重投影，黄色为原像素残差线；图层独立开关。</p>'
        body+='<p>角点数量中位数对该目表中全部原定姿态统计，失败帧PnP保留数记0，偶数样本中位数可为小数；每帧角点不当成独立标定轮。RMS分布仅对该目原始PnP成功帧统计，单帧RMS=sqrt(Σ保留点||u_obs−project(K,D,T,P)||²/M)，M为该帧最终角点数，单位原像素px。PnP成功数可能包含本批主动排除姿态；手眼有效数另按实际配对统计，按本批配置保留各目的主动排除，缺失不补位，不等于视频丢帧。这里的像素一致性、角点数量、跨轮重复性均不等于绝对定位精度。</p></section>'
        text=file.read_text();text=re.sub(r'<section id="ego-detection-evidence"[\s\S]*?</section>','',text);text=text.replace('</h1>','</h1>'+body,1);file.write_text(text)
    print('EGO DETECTION EVIDENCE',json.dumps(rows,ensure_ascii=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',required=True,type=Path);a=ap.parse_args();report(e.load_config(a.config))
