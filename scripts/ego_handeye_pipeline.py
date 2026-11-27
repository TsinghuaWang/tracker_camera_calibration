#!/usr/bin/env python3
"""Dedicated Ego stereo pipeline: independent detectors, fixed-window reuse, reviewed math."""
import argparse,copy,shutil,hashlib,inspect,os,re
from pathlib import Path
import cv2
import analyze_ego_stereo as e
import ego_round_selection as rounds
import handeye_pipeline as p
import run_ego_stereo_batch as adapter
from ego_aprilgrid_detector import build_detector
from portable_progress import emit
from portable_workers import parse_workers

def validate_frozen_profile(c):
    if c.get('frozen_optimized_profile'):
        from ego_frozen_optimized_profile import validate
        if c.get('frozen_reference_board'):
            from calibration_options import BOARD_MEASUREMENTS, sized_board
            reference = e.read(e.ROOT / c['frozen_reference_board'])
            measures = {key: c['_board'][key] for key in BOARD_MEASUREMENTS}
            p.require(c['_board'] == sized_board(reference, measures),
                      'Custom board changes more than measured AprilGrid dimensions.')
            validate(dict(c, board_config=c['frozen_reference_board'], _board=reference))
        else:
            validate(c)
        return
    if not c.get('frozen_detector_profile'):return
    frozen=e.read(e.ROOT/c['frozen_detector_profile'])
    assert c['_defaults']['pose_estimation']==frozen['pose_estimation'], 'Frozen Ego detector or PnP parameters changed'
    assert e.sha(e.ROOT/c['board_config'])==frozen['board_sha256'], 'Frozen board changed'
    detector=e.detector(c['_board'],c['_defaults']['pose_estimation']);params=detector.getDetectorParameters()
    actual={k:getattr(params,k) for k in dir(params) if not k.startswith('_') and isinstance(getattr(params,k),(int,float,bool,str))}
    assert actual==frozen['actual_opencv_detector_parameters'], 'OpenCV detector defaults differ from the frozen profile'
    assert hashlib.sha256(detector.getDictionary().bytesList.tobytes()).hexdigest()==frozen['dictionary_bytes_sha256']
    assert detector.getDictionary().maxCorrectionBits==frozen['dictionary_max_correction_bits']
    assert hashlib.sha256(inspect.getsource(e.detector).encode()).hexdigest()==frozen['detector_function_sha256']
    assert e.sha(e.pnp.__file__)==frozen['pose_solver_module_sha256'], 'Frozen PnP implementation changed'

def link_reused_camera_evidence(c):
    """Use original evidence for frozen-window reruns; do not invent local reports."""
    sources=[]
    if c.get('reuse_from_configuration'):
        base=e.load_config(e.ROOT/c['reuse_from_configuration']);sources.append(base['_out'])
        if base.get('handeye_revision',{}).get('base_analysis'):
            sources.append(e.ROOT/base['handeye_revision']['base_analysis'])
    targets={c['_out']/'index.html':['diagnostics/eye_mapping/eye_mapping_verification.json','diagnostics/eye_mapping/xml_eye_assignment_diagnostic.json','camera_only/static_segments.html'],c['_out']/'camera_only/index.html':['static_segments.html']}
    targets[c['_out']/'index.html'] += [f'camera_only/synchronization_fallback/{run}.html' for run in c['runs']]
    for file,links in targets.items():
        if not file.exists():continue
        text=file.read_text()
        for link in links:
            if (file.parent/link).exists():continue
            rel=link if file.parent==c['_out'] else 'camera_only/'+link
            original=next((source/rel for source in sources if (source/rel).exists()),None)
            if original:text=text.replace('href="'+link+'"','href="'+os.path.relpath(original,file.parent)+'"')
            else:text=re.sub(r'<a href="'+re.escape(link)+r'">([^<]+)</a>',r'\1（本批未保存独立核验文件）',text)
        file.write_text(text)

def prepare_reused(c,base_path):
    """Reuse exact source images/windows; share existing normalized raw files read-only."""
    base=e.load_config(base_path)
    assert c['_out']!=base['_out'] and c['_derived']!=base['_derived']
    strip_processing=lambda eyes:{eye:{k:v for k,v in info.items() if k!='pose_estimation_override'} for eye,info in eyes.items()}
    assert strip_processing(c['eyes'])==strip_processing(base['eyes']) and c['runs']==base['runs'] and c['_board']==base['_board']
    assert c['intrinsics_source']==base['intrinsics_source'] and c.get('source_recordings')==base.get('source_recordings')
    from prepare_ego_detection_camera_copy import prepare
    prepare(c['_config_path'],base_path,detector_factory=build_detector)
    for name in ['static_segments.json']:
        target=c['_derived']/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(base['_derived']/name,target)
    for name in ['synchronization_audit.json','normalization_manifest.json']:
        shutil.copy2(base['_out']/name,c['_out']/name)
    normalized=e.read(c['_out']/'normalization_manifest.json')
    from resolve_path import resolve_recorded_path
    for row in normalized['copies']:
        actual=resolve_recorded_path(row['source'],expected_sha256=row['sha256'],recorded_in=base['_out']/'normalization_manifest.json')
        if e.relative(actual)!=row['source']:
            row['recorded_source_path']=row['source'];row['source']=e.relative(actual)
    normalized.update(reused_read_only=True,source_manifest=e.relative(base['_out']/'normalization_manifest.json'),source_manifest_sha256=e.sha(base['_out']/'normalization_manifest.json'),note='Existing normalized raw source files are shared by reference, not copied again, interpolated or modified. Exact static windows and native capture indices inherited from source batch.')
    e.save(c['_out']/'normalization_manifest.json',normalized)
    configs={}
    for eye in c['eyes']:
        refs=[]
        for station in c['stations']:
            old_cf=e.ROOT/base['prepared_eye_configurations'][eye][station] if base.get('prepared_eye_configurations') else e.ROOT/f'configs/cameras/ego/pipeline_{base["config_key"]}_{eye}_{station}.json'
            cfg=e.read(old_cf)
            for key,value in cfg['paths'].items():
                if key in ['raw_camera_directory','intrinsics_file']:continue
                oldderived=str(base['_derived'].relative_to(e.ROOT));oldout=str(base['_out'].relative_to(e.ROOT))
                if value.startswith(oldderived+'/'):cfg['paths'][key]=str(c['_derived'].relative_to(e.ROOT))+value[len(oldderived):]
                elif value.startswith(oldout+'/'):cfg['paths'][key]=str(c['_out'].relative_to(e.ROOT))+value[len(oldout):]
            # Stage destinations are logical batch paths, never inherited accidental
            # prefixes from older layout generations.
            stage=c['_derived']/'groups'/eye
            cfg['paths'].update(keyframes_directory=e.relative(stage/'keyframes'),
                camera_poses_directory=e.relative(stage/'camera_poses'),
                station_poses_directory=e.relative(stage/f'tracker_station_{station}'),
                handeye_directory=e.relative(c['_out']/eye/f'handeye_station_{station}'))
            cfg.update(stereo_parent_config=e.relative(c['_config_path']),camera_pose_defaults_file=c['camera_pose_defaults'],group=c['batch_label']+' '+eye)
            if c['eyes'][eye].get('pose_estimation_override'):cfg['camera_pose_estimation_override']=c['eyes'][eye]['pose_estimation_override']
            cf=e.ROOT/f'configs/cameras/ego/pipeline_{c["config_key"]}_{eye}_{station}.json';refs.append(cf);e.save(cf,cfg)
        for cf in refs:
            cfg=e.read(cf);cfg['reference_configs']=[e.relative(x) for x in refs];e.save(cf,cfg)
        configs[eye]=next(x for x in refs if c['reference_station'] in x.name)
        source_primary=e.ROOT/base['prepared_eye_configurations'][eye][c['reference_station']] if base.get('prepared_eye_configurations') else e.ROOT/f'configs/cameras/ego/pipeline_{base["config_key"]}_{eye}_{c["reference_station"]}.json'
        cfg=p.read_configuration(configs[eye]);basecfg=p.read_configuration(source_primary)
        keydest=cfg['_paths']['keyframes_directory'];shutil.copytree(basecfg['_paths']['keyframes_directory'],keydest,dirs_exist_ok=True)
        for run in c['runs']:
            source=c['_derived']/'camera_poses'/eye/run;raw=e.read(source/'poses.json');bysegment={v['segment']:v for v in raw['poses']}
            old=e.read(basecfg['_paths']['camera_poses_directory']/run/'camera_poses.json');dest=cfg['_paths']['camera_poses_directory']/run;dest.mkdir(parents=True,exist_ok=True);poses=[]
            for prior in old['poses']:
                rec=copy.deepcopy(bysegment[prior['segment']]);k=prior['keyframe']
                for key in ['keyframe','kind','tracker_pose','calibration_excluded','rectified_image','overlay_image']:
                    if key in prior:rec[key]=copy.deepcopy(prior[key])
                rec['source_image']=str(keydest/run/('frames/'+f'keyframe_{k:02d}.png' if k else 'boundary_check/'+('start.png' if bysegment[prior['segment']]['kind']=='initial' else 'end.png')))
                rawlabel=Path(rec['original_image']).name.removesuffix('_original.png')
                for field,suffix in [('rectified_image','rectified'),('overlay_image','overlay')]:
                    dstname=Path(prior[field]).name;shutil.copy2(source/(rawlabel+'_'+suffix+'.jpg'),dest/dstname)
                if rec.get('calibration_excluded'):
                    rec.update(original_pnp_status=rec['status'],status='excluded_by_user',exclusion_reason=cfg['exclusion_reason'])
                    for key in ['T_camera_board','T_board_camera','camera_position_in_board_m','R_board_camera','quaternion_board_camera_xyzw','rvec_camera_board_rad','tvec_camera_board_m']:rec.pop(key,None)
                rec.pop('tracker_pairing_status',None);poses.append(rec)
            bundle=dict(old,poses=poses,source_pnp_file=str(source/'poses.json'),source_pnp_sha256=e.sha(source/'poses.json'))
            e.save(dest/'camera_poses.json',bundle);shutil.copy2(source/'contact_sheet.jpg',dest/'contact_sheet_rectified.jpg');e.pnp.plot_poses(dest,poses,c['_board']['active_extent_mm'][0]/1000)
        from ego_aprilgrid_detector import configuration_for_eye
        sourceconfig=e.read(basecfg['_paths']['camera_poses_directory']/'config.json');sourceconfig.update(configuration_for_eye(c,eye)['_defaults']);e.save(cfg['_paths']['camera_poses_directory']/'config.json',sourceconfig)
        (c['_out']/eye).mkdir(parents=True,exist_ok=True);shutil.copy2(base['_out']/eye/'station_inventory.json',c['_out']/eye/'station_inventory.json')
    e.save(c['_out']/'ego_preparation.json',dict(pipeline='scripts/ego_handeye_pipeline.py',configuration_sha256=e.sha(c['_config_path']),detector_options=c['_defaults']['pose_estimation'],reused_from=e.relative(base_path),original_configuration_sha256=e.sha(base_path),raw_reused_read_only=True,original_frames_timing_and_window_indices_preserved=True,child_configurations={eye:e.relative(cf) for eye,cf in configs.items()}))
    return configs

def main(config,stage,workers=None):
    cv2.setNumThreads(1);c=e.load_config(config, restore_selection=stage not in ['prepare','reviewed'])
    assert c['pipeline_type']=='ego_stereo' and c.get('ego_pipeline_version') in (1,2)
    validate_frozen_profile(c)
    c['_out'].mkdir(parents=True,exist_ok=True);ready=c['_out']/'ego_preparation.json'
    if stage in ['prepare','reviewed']:
        emit('audit', 0, len(c['runs']), '核对双目输入来源与冻结检测配置')
        audit=e.audit(c);assert not audit['handeye_blocked']
        audit['ego_detector_configuration_sha256']=e.sha(e.ROOT/c['camera_pose_defaults'])
        audit['ego_pipeline_sha256']=e.sha(__file__)
        audit['ego_camera_quality_sha256']=e.sha(e.ROOT/'scripts/ego_camera_pose_quality.py')
        audit['ego_multipass_detector_sha256']=e.sha(e.ROOT/'scripts/ego_aprilgrid_detector.py')
        e.save(c['_out']/'input_audit.json',audit)
        fingerprint=e.sha(c['_out']/'input_audit.json')
        if ready.exists() and e.read(ready).get('preparation_fingerprint')==fingerprint:
            configs={eye:e.ROOT/f for eye,f in e.read(ready)['child_configurations'].items()}
            rounds.restore(c)
            e.resolve_automatic_keyframes(c)
        elif c.get('reuse_from_configuration'):configs=prepare_reused(c,e.ROOT/c['reuse_from_configuration'])
        else:
            rounds.begin(c)
            if c.get('scene_only_cache'):
                from scan_stereo_scene_only import run as scene_scan
                scene_scan(c['_source'], c['_derived'], c['_out'], c['runs'], workers=workers,
                           board=c['_board'], extraction=c['extraction'])
            emit('stops', 0, 0, '从视频扫描数据计算粗位姿与静止段')
            e.scan(c,audit)
            e.qualify_static_rounds(c)
            configs=adapter.normalize(c,audit)
            c['runs'] = rounds.require_two(c)
            e.camera(c,workers=workers,detector_factory=build_detector)
            adapter.pair_and_prepare(c,configs)
            rounds.finish(c)
            adapter.restrict_eye_configurations(c, configs)
            if c.get('verify_eye_mapping_before_handeye'):
                import subprocess,sys
                emit('eyes', 0, 1, '比较双目候选映射')
                subprocess.run([sys.executable, str(e.ROOT/'scripts/verify_ego_stereo_eye_mapping.py'),
                                '--config', str(c['_config_path']), '--runs', ','.join(c['runs'])], cwd=e.ROOT, check=True)
                emit('eyes', 1, 1, '双目映射核验通过')
            preparation = dict(pipeline='scripts/ego_handeye_pipeline.py', configuration_sha256=e.sha(c['_config_path']),
                               child_configurations={eye:e.relative(cf) for eye,cf in configs.items()}, raw_reused_read_only=False)
            if c.get('skip_failed_rounds'):
                preparation['round_selection_sha256'] = e.sha(c['_out'] / 'round_selection.json')
            e.save(ready, preparation)
        record=e.read(ready);record['preparation_fingerprint']=fingerprint;e.save(ready,record)
        if stage=='prepare':
            from ego_camera_pose_quality import apply_cross_run_quality
            apply_cross_run_quality(c,configs)
            return
        adapter.reviewed(c,configs)
    if stage in ['report','verify']:
        e.resolve_automatic_keyframes(c)
    if stage in ['reviewed','report']:
        emit('report', 0, 1, '生成诊断图、轨迹和跨轮重复性报告')
        e.camera_report(c)
        from report_ego_stereo_batch import main as report
        report(c)
        link_reused_camera_evidence(c)
        if c.get('frozen_detector_profile') or c.get('frozen_optimized_profile') or c.get('selected_processing_profile'):
            from report_ego_detection_evidence import report as detection_evidence
            detection_evidence(c)
        emit('report', 1, 1, '分析报告已保存')
    if stage in ['reviewed','verify']:
        from verify_ego_stereo_batch import verify
        emit('verify', 0, 0, '复核源文件、双目位姿、站参考和手眼求解')
        verify(c)
if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--stage', choices=['prepare','reviewed','report','verify'], default='reviewed')
    ap.add_argument('--workers', type=parse_workers)
    args = ap.parse_args()
    main(args.config, args.stage, args.workers)
