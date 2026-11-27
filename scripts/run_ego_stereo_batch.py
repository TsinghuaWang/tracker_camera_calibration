#!/usr/bin/env python3
"""Adapt flat SBS Ego recordings to the reviewed hand-eye math and seven-section reports."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

import handeye_pipeline as p
import analyze_ego_stereo as ego
import ego_round_selection as rounds
from portable_progress import emit


def copy_checked(source, target, records):
    target.parent.mkdir(parents=True, exist_ok=True)
    digest=p.sha(source)
    if target.exists():
        p.require(p.sha(target)==digest, f'Existing normalized source differs: {target}; archive before replacing')
    else:
        shutil.copy2(source,target)
    p.require(p.sha(target)==digest,f'Copy verification failed: {target}')
    records.append(dict(source=str(source.relative_to(p.PROJECT)),target=str(target.relative_to(p.PROJECT)),sha256=digest,bytes=source.stat().st_size))


def normalize(c,audit,selected_eyes=None):
    p.require(not audit['handeye_blocked'] and audit['independent_tracker_streams']==len(c['runs']), 'Distinct per-run Tracker inputs required')
    raw=c['_derived']/'raw';copies=[]
    serials={eye:f'EGO-{c["device_uuid"]}-{eye}' for eye in c['eyes']}
    for index, rr in enumerate(audit['runs']):
        run=rr['run'];_,src=ego.recording(c,run);dest=raw/run
        emit('normalize', index, len(audit['runs']), f'第 {run} 轮，生成规范文件')
        original_job=ego.source_job_path(c,run,src);job=ego.source_job_document(c,run,src)
        p.require(job['tracker_serial']==c['tracker_serial'],f'{run}: wrong Tracker identity')
        recorded_order = job['eye_order']
        p.require(job['layout']=='side_by_side' and (c.get('automatic_ego_parameters') or recorded_order is None or
                  recorded_order==c.get('recorded_job_eye_order','right_left')), f'{run}: unexpected recorded stereo layout')
        for name in ['poses.jsonl','metadata.json','timings.jsonl','manifest.json','archive.json']:
            copy_checked(src/name,dest/'tracker'/name,copies)
        copy_checked(original_job,dest/'source_job.json',copies)
        copy_checked(p.PROJECT/rr['video'],dest/'video/stereo'/Path(rr['video']).name,copies)
        # The original recorder JSON is preserved. These explicit fields adapt the current export schema.
        adapted=copy.deepcopy(job)
        adapted['cameras']={eye:dict(serial=serial,identity_kind='logical_eye_not_hardware_serial',device_uuid=c['device_uuid']) for eye,serial in serials.items()}
        adapted['tracker']=dict(serial=c['tracker_serial'])
        adapted['eye_order']=c.get('actual_eye_order',job['eye_order'])
        adapted['ego_adapter']=dict(source_job_file=str((dest/'source_job.json').relative_to(p.PROJECT)),source_job_sha256=p.sha(original_job),
                                   source_format='SBS recorder',video_resolution=c.get('source_video_size',[3840,1080]),eye_size=c['eyes']['left_optical']['intrinsics']['image_size'],recorded_eye_order=recorded_order,resolved_eye_order=adapted['eye_order'],synthetic_schema_fields=['cameras','tracker','eye_order'])
        p.save(dest/'job.json',adapted)
        p.save(dest/'export.json',dict(format='ego_flat_to_reviewed_adapter_v1',source_directory=str(src.relative_to(p.PROJECT)),
                                      source_manifest_sha256=p.sha(src/'manifest.json'),capture_id=job['capture_id'],source_video_sha256=next(f['sha256'] for f in rr['files'] if f['path']==rr['video'])))
    emit('normalize', len(audit['runs']), len(audit['runs']), '规范输入已准备')
    p.save(c['_out']/'normalization_manifest.json',dict(copies=copies,all_sha256_verified=True,original_sources_preserved=True,
           note='Full SBS videos copied once; no re-encoding, symlinks or fabricated physical serials. Per-eye pixels are cropped from source decoded frames.'))
    intr={serials[eye]:dict(opts['intrinsics'],identity_kind='logical_optical_eye',device_uuid=c['device_uuid'],eye=eye,
                          intrinsics_xml=str((p.PROJECT/c['intrinsics_source']).relative_to(p.PROJECT)),intrinsics_xml_sha256=p.sha(p.PROJECT/c['intrinsics_source'])) for eye,opts in c['eyes'].items()}
    intr_file=ego.configuration_directory(c)/f'intrinsics_{c["config_key"]}.json';p.save(intr_file,intr)
    configs={}
    for eye,serial in serials.items():
        if selected_eyes is not None and eye not in selected_eyes:
            continue
        derived=c['_derived']/'groups'/eye;base=c['_out']/eye
        references=[]
        for station in c['stations']:
            config=dict(schema_version=1,pipeline_type='ego_stereo_eye',stereo_parent_config=str(c['_config_path'].relative_to(p.PROJECT)),stereo_eye=eye,
                camera_id=c.get('camera_id','ego'),camera_serial=serial,camera_identity_kind='logical_optical_eye_not_hardware_serial',tracker_serial=c['tracker_serial'],
                reference_station=station,reference_mode='per_sample_station',board_config_file=c['board_config'],camera_pose_defaults_file=c['camera_pose_defaults'],
                expected_keyframes=c['detected_keyframes'],runs=c['runs'],camera_subdirectory='',source_batch=c['source_batch'],group=c.get('batch_label','')+' '+eye,
                dataset_label=c.get('camera_id','ego')+' '+eye,tracking_result_required=200,invalid_keyframe_policy=c['invalid_keyframe_policy'],
                hardware_identity=c.get('hardware_identity'),
                excluded_keyframe_numbers=ego.excluded_keyframes(c,eye),exclusion_reason=ego.eye_exclusion_reason(c,eye),board_fixed_across_runs=True,
                station_fixed_across_selected_runs=c['user_confirmations'].get('stations_fixed_within_and_across_runs',False),
                station_relocation_note=('Automatic input assumes fixed stations throughout the batch.'
                                         if c.get('automatic_ego_parameters') else
                                         f'User confirmed configured stations fixed within/across {len(c["runs"])} runs'),
                robot_sources=c.get('robot_sources',{}),robot_allow_disabled_skipped_steps=c.get('robot_allow_disabled_skipped_steps',False),
                extraction=dict(c['extraction']),quality_annotation=dict(closure_translation_p95_mm_max=20.,closure_rotation_p95_deg_max=3.),
                strict_reference_subset=dict(closure_translation_p95_mm_max=10.,closure_rotation_p95_deg_max=1.),analysis_groups=[],
                paths=dict(raw_camera_directory=str(raw.relative_to(p.PROJECT)),keyframes_directory=str((derived/'keyframes').relative_to(p.PROJECT)),
                           camera_poses_directory=str((derived/'camera_poses').relative_to(p.PROJECT)),station_poses_directory=str((derived/f'tracker_station_{station}').relative_to(p.PROJECT)),
                           handeye_directory=str((base/f'handeye_station_{station}').relative_to(p.PROJECT)),intrinsics_file=str(intr_file.relative_to(p.PROJECT))))
            if c['eyes'][eye].get('pose_estimation_override'):config['camera_pose_estimation_override']=c['eyes'][eye]['pose_estimation_override']
            cf=ego.eye_configuration_path(c,eye,station);references.append(cf);p.save(cf,config)
        for cf in references:
            config=p.load(cf);config['reference_configs']=[str(f.relative_to(p.PROJECT)) for f in references];p.save(cf,config)
        primary=next(f for f in references if c['reference_station'] in f.name);configs[eye]=primary
        base.mkdir(parents=True,exist_ok=True)
        p.save(base/'station_inventory.json',dict(unique_station_serials=c['stations'],tracker_serial=c['tracker_serial'],source='Actual per-record device_class=4; raw/standing matrices retained',expected_physical_stations_fixed=True))
    return configs


def load_tracker(c,run):
    return p.extract.load_tracker(c['_derived']/'raw'/run,tracker_serial=c['tracker_serial'],required_tracking_result=200)


def align_stereo(z,tr,bounds=(-30.,30.),coverage_basis='all_video_samples',angular_clip=1.2):
    """Same rotation-speed objective as the standard extractor, with a symmetric ±30s search.

    New USB-video recordings may start long before the software Tracker recorder.
    The legacy lower bound -5s cannot cover that case. No pose interpolation is used.
    """
    vt=z['t'];vw=p.extract.rotation_speed(vt,z['rvec'],np.isfinite(z['rvec']).all(axis=1))
    tw=p.extract.rotation_speed(tr['t'],tr['rotations'].as_rotvec(),tr['valid'])
    def objective(offset,scale=1.,section=None,clip_override=None):
        q=scale*vt+offset;idx=np.clip(np.searchsorted(tr['t'],q),1,len(tr['t'])-1)
        ok=np.isfinite(vw)&np.isfinite(tw[idx-1])&np.isfinite(tw[idx])&(q>=tr['t'][0])&(q<=tr['t'][-1])
        ok&=(tr['t'][idx]-tr['t'][idx-1])<.1
        if section is not None:ok&=section
        available=np.isfinite(vw) if coverage_basis=='finite_video_rotation_speed' else np.ones(len(vt),bool)
        required=available.sum()*.55 if section is None else (available&section).sum()*.4
        required=max(required,30)
        if ok.sum()<required:return -1.
        clip=angular_clip if clip_override is None else clip_override
        a=np.minimum(vw[ok]/scale,clip);b=np.minimum(np.interp(q[ok],tr['t'],np.nan_to_num(tw)),clip)
        if a.std()<1e-10 or b.std()<1e-10:return -1.
        return float(np.corrcoef(a,b)[0,1])
    grid=np.arange(bounds[0],bounds[1]+.0001,.05);scores=np.array([objective(o) for o in grid]);best=grid[np.argmax(scores)]
    fine=np.arange(best-.1,best+.1001,.002);offset=float(fine[np.argmax([objective(o) for o in fine])])
    if not bounds[0] + .1 < offset < bounds[1] - .1:
        raise rounds.RoundDataError('Best synchronization lies at search boundary; inspect recordings')
    affine=max((objective(o,s),o,s) for s in np.arange(.995,1.0051,.0005) for o in np.arange(offset-.2,offset+.2001,.01))
    half=[]
    for section in [vt<vt[-1]/2,vt>=vt[-1]/2]:
        g=np.arange(offset-.4,offset+.4001,.002);half.append(float(g[np.argmax([objective(o,section=section) for o in g])]))
    return dict(offset_seconds=offset,scale=1.,correlation=objective(offset),first_half_offset_seconds=half[0],second_half_offset_seconds=half[1],
        best_correlation_outside_1s=float(scores[np.abs(grid-offset)>1].max()),search_bounds_seconds=list(bounds),
        coverage_basis=coverage_basis,available_video_rotation_speed_samples=int(np.isfinite(vw).sum()),total_video_scan_samples=len(vt),
        angular_speed_clip_rad_s=angular_clip,legacy_1_2_rad_s_correlation=objective(offset,clip_override=1.2),
        affine_diagnostic=dict(correlation=affine[0],offset_seconds=float(affine[1]),scale=float(affine[2])),
        offset_grid=grid,correlation_grid=scores,video_w=vw,tracker_w=tw)


def align_scene_motion_states(c,run,z,tr,primary):
    """Explicit alternative gate using full-scene motion states, not a reduced Pearson threshold."""
    t,vt=tr['t'],z['t']
    def nearest(query):
        k=np.clip(np.searchsorted(t,query),1,len(t)-1)
        return np.where(abs(t[k-1]-query)<=abs(t[k]-query),k-1,k)
    a,b=nearest(t-.2),nearest(t+.2)
    linear=np.linalg.norm(tr['matrices'][b,:3,3]-tr['matrices'][a,:3,3],axis=1)/(t[b]-t[a])
    angular=primary['tracker_w'];valid=tr['valid'][a]&tr['valid'][b]&np.isfinite(angular)
    moving=(linear>.02)|(angular>.05)
    scene=median_filter(np.nan_to_num(z['scene_flow_px_s'],nan=1e6),size=3)>=4
    def score(offset,section=None):
        query=vt+offset;ix=np.clip(np.searchsorted(t,query),1,len(t)-1)
        ok=(query>=t[0])&(query<=t[-1])&valid[ix]&((t[ix]-t[ix-1])<.1)&np.isfinite(z['scene_flow_px_s'])
        if section is not None:ok&=section
        if ok.sum()<(.8*len(vt) if section is None else .6*section.sum()):return (-1.,0.,0.,int(ok.sum()))
        A,B=scene[ok],moving[ix[ok]];tp=(A&B).sum();fp=((~A)&B).sum();fn=(A&(~B)).sum();tn=((~A)&(~B)).sum()
        f1=2*tp/max(1,2*tp+fp+fn);f0=2*tn/max(1,2*tn+fp+fn)
        return (float((f1+f0)/2),float(f1),float(f0),int(ok.sum()))
    grid=np.arange(*c.get('synchronization_search_bounds_seconds',[-100,40]),.02)
    values=np.array([score(o)[0] for o in grid]);best=float(grid[np.argmax(values)])
    fine=np.arange(best-.05,best+.0501,.002);fs=np.array([score(o)[0] for o in fine]);winners=fine[np.isclose(fs,fs.max(),rtol=0,atol=1e-12)];offset=float(np.median(winners))
    metrics=score(offset);halves=[]
    for section in [vt<vt[-1]/2,vt>=vt[-1]/2]:
        g=np.arange(offset-.5,offset+.5001,.01);s=np.array([score(o,section)[0] for o in g]);ii=np.isclose(s,s.max(),rtol=0,atol=1e-12);chosen=float(np.median(g[ii]));halves.append(dict(offset_seconds=chosen,macro_f1=float(s.max())))
    accepted=metrics[0]>=.95 and metrics[1]>=.95 and metrics[2]>=.95 and all(h['macro_f1']>=.9 for h in halves) and abs(halves[0]['offset_seconds']-halves[1]['offset_seconds'])<=.15
    vw,tw=primary['video_w'],primary['tracker_w'];query=vt+offset;ix=np.clip(np.searchsorted(t,query),1,len(t)-1)
    ok=np.isfinite(vw)&np.isfinite(tw[ix-1])&np.isfinite(tw[ix])&(query>=t[0])&(query<=t[-1])&((t[ix]-t[ix-1])<.1)
    corr=float(np.corrcoef(np.minimum(vw[ok],1.2),np.minimum(np.interp(query[ok],t,np.nan_to_num(tw)),1.2))[0,1])
    diagnostic=dict(status='passed' if accepted else 'failed',method='scene_tracker_motion_state',offset_seconds=offset,scale=1.,macro_f1=metrics[0],motion_f1=metrics[1],static_f1=metrics[2],overlap_samples=metrics[3],half_diagnostics=halves,maximizer_interval_seconds=[float(winners.min()),float(winners.max())],original_angular_best_offset_seconds=primary['offset_seconds'],original_angular_best_pearson=primary['correlation'],angular_pearson_at_used_offset=corr,best_macro_f1_outside_1s=float(values[np.abs(grid-offset)>1].max()),criteria='Video motion=smoothed scene flow>=4originalpx/s. Tracker motion=centered.4s position speed>.02m/s OR rotation speed>.05rad/s. Original validity/status200, temporal gaps<.1s. Full overlap>=80%video. Macro and both class F1>=.95, each half macro>=.9, half offset difference<=.15s. No lower angular-Pearson threshold; this is a separate test. Not hardware synchronization accuracy.')
    out=c['_out']/'camera_only/synchronization_fallback';out.mkdir(parents=True,exist_ok=True);p.save(out/f'{run}.json',diagnostic)
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig=make_subplots(rows=2,cols=1,subplot_titles=['实际运动/静止状态对齐（1=运动，0=静止）','独立运动状态匹配分数与偏移'])
    fig.add_trace(go.Scatter(x=vt,y=scene.astype(int),name='蓝：视频整场景运动状态',line=dict(color='#1672af',shape='hv')),row=1,col=1)
    fig.add_trace(go.Scatter(x=t-offset,y=np.where(valid,moving.astype(float),np.nan),name='橙：Tracker状态，按所选偏移对齐',line=dict(color='#e87d20',shape='hv')),row=1,col=1)
    fig.add_trace(go.Scatter(x=grid,y=values,name='Macro-F1，独立于角速度Pearson',line=dict(color='#168c5b')),row=2,col=1)
    fig.add_vline(x=offset,line_dash='dash',row=2,col=1);fig.update_xaxes(title_text='本视频PTS / s',row=1,col=1);fig.update_xaxes(title_text='Tracker时间−视频时间 / s',row=2,col=1);fig.update_layout(height=800)
    intro=f'<p>本批{c["batch_label"]}第{run}轮：原角速度Pearson最大{primary["correlation"]:.6f}，低于0.9，原方法没有通过。独立整场景/Tracker运动状态宏F1={metrics[0]:.6f}、运动F1={metrics[1]:.6f}、静止F1={metrics[2]:.6f}，偏移{offset:.6f}s；两半诊断{halves}。这是独立替代验证，不把F1当Pearson，不修改PnP/Tracker有效性或删去异常关键点。</p><p>视频蓝线：场景光流3点中值后≥4原像素/s；Tracker橙线：状态200等有效样本，0.4s中心差分速度&gt;0.02m/s或角速度&gt;0.05rad/s为运动；失效断线。tp/fp/fn/tn按有效视频采样点计，运动F1=2tp/(2tp+fp+fn)，静止F1=2tn/(2tn+fp+fn)，宏F1取两者平均；完整覆盖≥80%，两类及宏F1≥0.95，两半宏F1≥0.9且偏移差≤0.15s才通过。时间比例1，不对位姿插值；网格步长不是同步精度。0.4s差分和10Hz视频限制时间分辨率，不能证明曝光硬同步。</p><p><a href="{run}.json">指标与阈值</a> · <a href="../static_segments.html">选帧与静止段</a></p>'
    ego.write_page(out/f'{run}.html',f'{run}轮独立运动状态同步核验',intro,[('上图两条状态应在大部分时刻重合，所有有效观测均保留；下图虚线是最终偏移，纵轴宏F1不是角速度Pearson。',fig)])
    if not accepted:
        raise rounds.RoundDataError(f'{run}: independent motion-state synchronization failed: {diagnostic}')
    result=dict(primary);result.update(offset_seconds=offset,correlation=corr,method='scene_tracker_motion_state_fallback',motion_state_verification=diagnostic,original_angular_best_offset_seconds=primary['offset_seconds'],original_angular_best_correlation=primary['correlation'])
    print('SYNC INDEPENDENT MOTION STATES',run,diagnostic,flush=True)
    return result


def pairing_items(c, reuse_synchronization=False):
    """Validate and record synchronization for every eligible round."""
    segments = [row for row in ego.read(c['_derived']/'static_segments.json')['runs'] if row['run'] in c['runs']]
    synchronization = []
    audit_path = c['_out'] / 'synchronization_audit.json'
    minimum = c['extraction']['minimum_sync_correlation']
    definition = ('tracker relative monotonic time = video PTS + offset; constant time scale 1. '
                  'The configured angular-Pearson threshold is applied to each recording.')
    frozen={}
    if reuse_synchronization:
        previous=p.load(audit_path)
        frozen={row['run']:row for row in previous['runs']}
        p.require(set(frozen)==set(c['runs']),'Recorded synchronization run list differs; cannot reuse')
    for index, run_record in enumerate(segments):
        run=run_record['run'];tr=load_tracker(c,run)
        emit('sync', index, len(segments), f'第 {run} 轮，求取时间偏移并配对停留位置')
        with np.load(c['_derived']/'scan'/run/'video_motion.npz') as z:
            z=dict(z)
        z['tag_flow']=p.extract.video_motion(z)
        sync = {}
        error = None
        try:
            if reuse_synchronization:
                sync={k:v for k,v in frozen[run].items() if k not in ('run', 'status')}
                sync.setdefault('method', 'angular_speed_pearson')
                sync.update(video_w=p.extract.rotation_speed(z['t'],z['rvec'],np.isfinite(z['rvec']).all(axis=1)),tracker_w=p.extract.rotation_speed(tr['t'],tr['rotations'].as_rotvec(),tr['valid']))
                sync['timing_reused_for_input_selection_only']=True
                sync['reuse_does_not_approve_standard_sync']=True
                p.require(sync['method']=='angular_speed_pearson' or c.get('strict_standard_sync_only'), 'Diagnostic timing can only be reused while strict final qualification remains enabled')
            else:
                sync=align_stereo(z,tr,c.get('synchronization_search_bounds_seconds',[-30,30]),c.get('sync_coverage_basis','all_video_samples'),c.get('sync_angular_speed_clip_rad_s',1.2))
                sync['method']='angular_speed_pearson'
                if sync['correlation'] < minimum and c['extraction'].get('allow_independent_motion_state_sync'):
                    sync=align_scene_motion_states(c,run,z,tr,sync)
            if sync['correlation'] < minimum and sync.get('motion_state_verification', {}).get('status') != 'passed':
                raise rounds.RoundDataError(f'同步相关系数 {sync["correlation"]:.6f} 低于门限 {minimum:.2f}')
        except rounds.RoundDataError as exc:
            error = exc
        simple={k:v for k,v in sync.items() if not isinstance(v,np.ndarray)}
        result = dict(simple, run=run, status='failed' if error else 'passed', minimum_correlation=minimum)
        if error:
            result['reason'] = str(error)
        synchronization.append(result)
        p.save(audit_path, dict(runs=synchronization, definition=definition))
        if error:
            rounds.reject(c, run, '时间同步', error, correlation=simple.get('correlation'),
                          minimum_correlation=minimum, offset_seconds=simple.get('offset_seconds'))
            continue
        print(f'SYNC {run}: offset {sync["offset_seconds"]:.4f}s; correlation {sync["correlation"]:.6f}',flush=True)
        yield run_record, tr, z, sync, simple
    emit('sync', len(segments), len(segments), '各轮时间同步检查完成')


def pair_and_prepare(c,configs,reuse_synchronization=False):
    for run_record, tr, z, sync, simple in pairing_items(c, reuse_synchronization):
        run = run_record['run']
        valid_pairs = {}
        for eye,cf in configs.items():
            cfg=p.read_configuration(cf);out=cfg['_paths']['keyframes_directory']/run;out.mkdir(parents=True,exist_ok=True)
            cp=cfg['_paths']['camera_poses_directory']/run;cp.mkdir(parents=True,exist_ok=True)
            source=c['_derived']/'camera_poses'/eye/run;original=p.load(source/'poses.json');by_segment={r['segment']:r for r in original['poses']}
            selected=[];boundaries=[];camposes=[];thumbs=[]
            for rec in run_record['records']:
                if rec['kind']=='post_return':continue
                row=copy.deepcopy(rec);k=row['keyframe'] or 0;boundary=None if k else 'start' if rec['kind']=='initial' else 'end'
                label=f'keyframe_{k:02d}' if k else boundary
                source_label=f'keyframe_{k:02d}' if k else f'{rec["kind"]}_{rec["segment"]:02d}'
                image_file=f'frames/{label}.png' if k else f'boundary_check/{label}.png';pose_file=f'poses/{label}.json' if k else f'boundary_check/{label}.json'
                target=rec['video_time_seconds']+sync['offset_seconds'];j=int(np.argmin(abs(tr['t']-target)))
                near=tr['valid'][j] and abs(tr['t'][j]-target)<=.025
                bounds = [rec['plateau_start_video_s'] + sync['offset_seconds'], rec['plateau_end_video_s'] + sync['offset_seconds']]
                half_window = c['extraction'].get('tracker_mean_half_window_seconds', .25)
                minimum = 3 if bounds[1] - bounds[0] < .65 else 1
                near = near and len(p.extract.pose_window_indices(tr, j, target, bounds, half_window)) >= minimum
                # Keep the video midpoint unchanged. Missing tracker observations do not move it to a different pose.
                row.update(run=run,keyframe=k,video_source=str(ego.recording(c,run)[0]),video_frame_index0=rec['frame_index'],
                           video_pts_seconds=rec['video_time_seconds'],video_fps=float(z['fps']),image_file=image_file,pose_file=pose_file,
                           image_sha256=p.sha(source/f'{source_label}_original.png'),tracker_time_target_relative_s=target,
                           time_alignment_offset_s=sync['offset_seconds'],selection_status='paired_midpoint' if near else 'missing_tracker_at_midpoint',
                           tracker_pairing_status='verified_distinct_run_and_rotation_speed_alignment',calibration_excluded=k in cfg['excluded_keyframe_numbers'])
                row['tracker_pose']=None
                if near:
                    avg=p.extract.average_pose(tr,j,target,bounds,half_window)
                    row['tracker_pose']=dict(tracker_serial=c['tracker_serial'],source_file=str(c['_derived']/'raw'/run/'tracker/poses.jsonl'),source_line_index0=j,
                        source_sample_index=tr['records'][j]['sample_index'],static_window_average=avg,
                        T_raw_tracker=p.extract.transform4(tr['records'][j]['device']['raw']['matrix']),T_standing_tracker=p.extract.transform4(tr['records'][j]['device']['standing']['matrix']))
                if row['calibration_excluded']:
                    row['excluded_middle_window']=row['tracker_pose'];row['tracker_pose']=None;row['selection_status']='excluded_by_user';row['exclusion_reason']=cfg['exclusion_reason']
                if boundary:row['boundary']=boundary
                image=out/image_file;image.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/f'{source_label}_original.png',image)
                p.save(out/pose_file,row)
                (selected if k else boundaries).append(row)
                cam=copy.deepcopy(by_segment[rec['segment']]);cam.update(keyframe=k,kind='keyframe' if k else 'boundary_check',source_image=str(image),tracker_pose=row['tracker_pose'],
                    rectified_image=f'{label}_rectified.jpg',overlay_image=f'{label}_overlay.jpg',calibration_excluded=row['calibration_excluded'])
                cam.pop('tracker_pairing_status',None)
                if row['calibration_excluded']:
                    cam['original_pnp_status']=cam['status'];cam['status']='excluded_by_user';cam['exclusion_reason']=cfg['exclusion_reason']
                    for field in ['T_camera_board','T_board_camera','camera_position_in_board_m','R_board_camera','quaternion_board_camera_xyzw','rvec_camera_board_rad','tvec_camera_board_m']:
                        cam.pop(field,None)
                for suffix in ['rectified','overlay']:shutil.copy2(source/f'{source_label}_{suffix}.jpg',cp/f'{label}_{suffix}.jpg')
                camposes.append(cam)
                if k:thumbs.append(cv2.resize(cv2.imread(str(image)),(480,270)))
            manifest=dict(run=run,selection='interior',physical_plateau_count=run_record['static_segment_count'],keyframe_count=len(selected),tracker_serial=c['tracker_serial'],
                          synchronization=simple,source_job=p.load(c['_derived']/'raw'/run/'job.json'),source_export=p.load(c['_derived']/'raw'/run/'export.json'),tracker_metadata=tr['metadata'],
                          keyframes=selected,boundary_check=boundaries,excluded_keyframe_numbers=cfg['excluded_keyframe_numbers'],post_return_records=[r for r in run_record['records'] if r['kind']=='post_return'])
            n=c['detected_keyframes']
            p.require(len(selected)==n and len(boundaries)==2 and [r['keyframe'] for r in selected]==list(range(1,n+1)),f'{run}: unexpected pose sequence')
            p.save(out/'manifest.json',manifest)
            thumbs.extend(np.zeros_like(thumbs[0]) for _ in range(-len(thumbs) % 4))
            contact=np.vstack([np.hstack(thumbs[i:i+4]) for i in range(0,len(thumbs),4)]);cv2.imwrite(str(out/'contact_sheet.jpg'),contact)
            p.extract.sync_plot(c['_derived']/'raw'/run,out,z,tr,sync,z['scene_flow_px_s'],[(int(np.searchsorted(z['t'],r['plateau_start_video_s'])),int(np.searchsorted(z['t'],r['plateau_end_video_s']))) for r in run_record['records']],selected)
            p.save(cp/'camera_poses.json',dict(run=run,eye=eye,poses=camposes,excluded_keyframe_numbers=cfg['excluded_keyframe_numbers'],source_pnp_file=str(source/'poses.json'),source_pnp_sha256=p.sha(source/'poses.json')))
            valid_pairs[eye] = sum(pose['kind'] == 'keyframe' and pose['status'] == 'ok'
                                   and pose['tracker_pose'] is not None for pose in camposes)
            shutil.copy2(source/'contact_sheet.jpg',cp/'contact_sheet_rectified.jpg')
            ego.pnp.plot_poses(cp,camposes,c['_board']['active_extent_mm'][0]/1000)
            resolved=dict(cfg['_camera_defaults'],camera_id=cfg['camera_id'],camera_serial=cfg['camera_serial'],board=c['_board'],
                          resolved_original_intrinsics=cfg['_intrinsics'],resolved_rectified_intrinsics=original['rectified_intrinsics'],stereo_eye=eye,
                          camera_identity_kind='logical_optical_eye_not_hardware_serial',source_sbs_resolution=c.get('source_video_size',[3840,1080]),excluded_keyframe_numbers=cfg['excluded_keyframe_numbers'])
            p.save(cfg['_paths']['camera_poses_directory']/'config.json',resolved)
        if c.get('skip_failed_rounds') and any(count < 4 for count in valid_pairs.values()):
            rounds.reject(c, run, '关键帧配对', rounds.RoundDataError(f'每目至少需要 4 对有效位姿，本轮 {valid_pairs}'),
                          valid_pairs_by_eye=valid_pairs)


def restrict_eye_configurations(c, configs):
    if c.get('skip_failed_rounds'):
        for cf in configs.values():
            for reference_file in p.load(cf)['reference_configs']:
                path = p.path(reference_file)
                cfg = p.load(path)
                cfg['runs'] = list(c['runs'])
                p.save(path, cfg)


def reviewed(c,configs):
    from ego_camera_pose_quality import apply_cross_run_quality
    total = 1 + len(configs) * (3 * len(c['stations']) + 2)
    emit('solve', 0, total, '按光学目检查跨轮位置重复性')
    quality=apply_cross_run_quality(c,configs)
    completed = 1
    status_file=c['_out']/'ego_reviewed_status.json'
    status=p.load(status_file) if status_file.exists() else dict(steps={})
    fingerprint=p.sha(c['_out']/'input_audit.json')+p.sha(c['_config_path'])
    if quality is not None:fingerprint+=p.sha(c['_out']/'camera_pose_quality.json')
    if status.get('input_fingerprint')!=fingerprint:status=dict(steps={},input_fingerprint=fingerprint)
    def stage(label,fn):
        nonlocal completed
        emit('solve', completed, total, label)
        if status['steps'].get(label)=='passed':
            completed += 1
            print('RESUME SKIP',label,flush=True)
            return
        status.update(status='running',current_stage=label);status['steps'][label]='running';p.save(status_file,status);print('START',label,flush=True)
        try:fn()
        except Exception as ex:
            status.update(status='failed',error=str(ex));status['steps'][label]='failed';p.save(status_file,status);raise
        status['steps'][label]='passed';p.save(status_file,status);print('DONE',label,flush=True)
        completed += 1
    for eye,cf in configs.items():
        cfg=p.read_configuration(cf)
        for ref in cfg['reference_configs']:
            rc=p.read_configuration(p.path(ref));name=f'{eye}/{rc["reference_station"]}'
            stage(name+'/station',lambda rc=rc:p.station_stage(rc))
            stage(name+'/calibrate',lambda rc=rc:p.calibrate_stage(rc))
            stage(name+'/report',lambda rc=rc:p.report_stage(rc))
        stage(eye+'/world',lambda cf=cf:subprocess.run([sys.executable,str(p.PROJECT/'scripts/calibrate_handeye_world.py'),'--config',str(cf)],cwd=p.PROJECT,check=True))
        stage(eye+'/reviewed_report',lambda cf=cf:subprocess.run([sys.executable,str(p.PROJECT/'scripts/unified_batch_report.py'),'--config',str(cf)],cwd=p.PROJECT,check=True))
    status['status']='passed';status.pop('error',None);p.save(status_file,status)
    emit('solve', completed, total, '各输入参考系已独立求解')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--stage',choices=['check','prepare','reviewed','all','calibrate','report'],default='reviewed')
    parser.add_argument('--eyes',help='Optional comma-separated optical eyes for prepared-data maintenance; combined report and verification still cover both eyes')
    parser.add_argument('--reuse-synchronization',action='store_true',help='Maintenance only: retain existing frame/window timing; never upgrades a previously failed standard synchronization status')
    args=parser.parse_args()
    cv2.setNumThreads(1);c=ego.load_config(args.config);audit=ego.audit(c)
    p.require(not audit['handeye_blocked'],'Per-run Tracker streams duplicated; no hand-eye results released')
    if args.stage=='check':return
    chosen=set(args.eyes.split(',')) if args.eyes else None
    if chosen is not None:p.require(chosen and chosen.issubset(c['eyes']),'Unknown optical eye selection')
    configs=normalize(c,audit,chosen)
    if args.stage in ['prepare','reviewed','all']:
        if not (c['_derived']/'static_segments.json').exists() or any(not (c['_derived']/'camera_poses'/eye/run/'poses.json').exists() for eye in c['eyes'] for run in c['runs']):
            ego.scan(c,audit)
            ego.camera(c)
        pair_and_prepare(c,configs,args.reuse_synchronization)
    if args.stage in ['reviewed','all','calibrate','report']:
        reviewed(c,configs)
        ego.camera_report(c)
        from report_ego_stereo_batch import main as combined_report
        combined_report(c)
        from verify_ego_stereo_batch import verify
        verify(c)


if __name__=='__main__':main()
