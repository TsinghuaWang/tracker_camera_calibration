#!/usr/bin/env python3
"""Reconstruct Ego station inputs from original records and independently verify solves."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import handeye_pipeline as p
import analyze_ego_stereo as ego
from ego_round_selection import validate_selection
from verify_handeye_world import verify as verify_world
from verify_tracker_playback import verify as verify_playback
from portable_progress import emit


def valid(d):
    return d is not None and all(d.get(k,False) for k in ['connected','pose_valid','usable']) and d.get('tracking_result')==200 and np.isfinite(d['matrix']).all()


def transform(d):
    T=np.eye(4);m=np.array(d['matrix'],float);T[:3,3]=m[:3,3];T[:3,:3]=Rotation.from_matrix(m[:3,:3]).as_matrix();return T


def mean(T):
    M=np.eye(4);M[:3,:3]=Rotation.from_matrix(T[:,:3,:3]).mean().as_matrix();M[:3,3]=T[:,:3,3].mean(0);return M


def cv_solve(G,C):
    R,t=cv2.calibrateHandEye(list(G[:,:3,:3]),list(G[:,:3,3]),list(C[:,:3,:3]),list(C[:,:3,3]),method=cv2.CALIB_HAND_EYE_PARK)
    X=np.eye(4);X[:3,:3]=R;X[:3,3]=t.ravel();return X


def verify(c):
    audit=ego.read(c['_out']/'input_audit.json');copies=ego.read(c['_out']/'normalization_manifest.json')['copies']
    completed = 0
    steps = 2 + len(c['eyes']) * (len(c['runs']) * (1 + len(c['stations'])) + 1)
    emit('verify', completed, steps, '核对 XML 和规范输入的文件哈希')
    fs=cv2.FileStorage(str(p.PROJECT/c['intrinsics_source']),cv2.FILE_STORAGE_READ)
    for eye,v in c['eyes'].items():
        i=v['xml_camera_index'];intr=v['intrinsics']
        assert np.allclose(intr['camera_matrix'],fs.getNode(f'cam{i}_K').mat(),atol=1e-14)
        assert np.allclose(intr['dist_coeffs'],fs.getNode(f'cam{i}_D').mat().ravel(),atol=1e-14)
        assert intr['image_size']==[int(fs.getNode('image_width').real()),int(fs.getNode('image_height').real())]
    fs.release()
    for r in copies:
        assert p.sha(p.PROJECT/r['source'])==p.sha(p.PROJECT/r['target'])==r['sha256']
    requested = c['requested_runs'] if c.get('skip_failed_rounds') else c['runs']
    assert audit['independent_tracker_streams'] == len(requested) and not audit['handeye_blocked']
    assert [row['run'] for row in audit['runs']] == requested
    selection = c.get('_round_selection', {})
    if c.get('skip_failed_rounds'):
        assert validate_selection(selection, requested) == c['runs']
        synchronization = {row['run']: row for row in ego.read(c['_out'] / 'synchronization_audit.json')['runs']}
        assert all(synchronization[run]['status'] == 'passed' for run in c['runs'])
        if c.get('verify_eye_mapping_before_handeye'):
            mapping = ego.read(c['_out'] / 'diagnostics/eye_mapping/eye_mapping_verification.json')
            assert mapping['status'] == 'passed' and mapping['run_ids'] == c['runs']
    original={run:[json.loads(l) for l in (ego.recording(c,run)[1]/'poses.jsonl').open()] for run in c['runs']}
    completed += 1
    counts=dict(station_full_solves=0,station_held_out_predictions=0,station_window_means=0,full_trajectory_samples=0,
                pnp_residual_reconstructions=0,original_image_hashes=0,decoded_source_crop_checks=0)
    for eye in c['eyes']:
        cf=ego.eye_configuration_path(c,eye,c['reference_station']);cfg=p.read_configuration(cf)
        assert {run.name for run in cfg['_runs']} == set(c['runs'])
        for run in c['runs']:
            emit('verify', completed, steps, f'{eye} 第 {run} 轮，复核原图和 PnP')
            cp=p.load(cfg['_paths']['camera_poses_directory']/run/'camera_poses.json')['poses']
            for k in ego.excluded_keyframes(c,eye):
                excluded=next(x for x in cp if x['keyframe']==k)
                assert excluded['status']=='excluded_by_user' and 'T_camera_board' not in excluded and 'T_board_camera' not in excluded
            source=c['_derived']/'camera_poses'/eye/run;poses=p.load(source/'poses.json')['poses']
            K=np.array(c['eyes'][eye]['intrinsics']['camera_matrix']);D=np.array(c['eyes'][eye]['intrinsics']['dist_coeffs'])
            for pose in poses:
                assert p.sha(p.PROJECT/pose['original_image'])==pose['original_image_sha256'];counts['original_image_hashes']+=1
                if 'observations' not in pose:continue
                obs=pose['observations'];P=np.array(obs['object_points_m']);uv=np.array(obs['corners_original_px']);mask=np.array(obs['used_corner_mask'],bool)
                T=np.array(pose['T_camera_board']);rv=cv2.Rodrigues(T[:3,:3])[0]
                proj=cv2.fisheye.projectPoints(P.reshape(-1,1,3),rv,T[:3,3],K,D)[0].reshape(-1,2)
                rms=np.sqrt(np.mean(np.sum((proj[mask]-uv[mask])**2,axis=1)))
                assert np.isclose(rms,pose['reprojection_rms_px'],atol=1e-8)
                assert np.allclose(np.linalg.inv(T),pose['T_board_camera'],atol=1e-12);counts['pnp_residual_reconstructions']+=1
            candidates=[x for x in poses if x['kind']=='keyframe'];sample=candidates[len(candidates)//2]
            video=ego.recording(c,run)[0];cap=cv2.VideoCapture(str(video));cap.set(cv2.CAP_PROP_POS_FRAMES,sample['frame_index']);ok,frame=cap.read();cap.release();assert ok
            a,b=c['eyes'][eye]['video_x_range'];assert np.array_equal(frame[:,a:b],cv2.imread(str(p.PROJECT/sample['original_image'])));counts['decoded_source_crop_checks']+=1
            completed += 1
        for ref in cfg['reference_configs']:
            rc=p.read_configuration(p.path(ref));folder=rc['_paths']['handeye_directory'];station=rc['reference_station']
            assert {run.name for run in rc['_runs']} == set(c['runs'])
            for run in c['runs']:
                emit('verify', completed, steps, f'{eye} 第 {run} 轮，复核参考站 {station}')
                recs=original[run];dest=folder/run;ex=p.load(dest/'extrinsics.json');inp=p.load(dest/'input_poses.json')
                exclusions=set(ego.excluded_keyframes(c,eye))
                assert exclusions.isdisjoint(inp['keyframe_numbers']) and exclusions.issubset(ex['missing_keyframe_numbers'])
                keys=p.load(rc['_paths']['station_poses_directory']/run/'keyframes.json');cams=p.load(rc['_paths']['camera_poses_directory']/run/'camera_poses.json')['poses']
                H=np.array(inp['H_station_tracker_m']);C=np.array(inp['C_camera_board_m']);G=[]
                for i,k in enumerate(inp['keyframe_numbers']):
                    key=next(x for x in keys if x['keyframe']==k);lo,hi=key['source_sample_index_range']
                    selected=[r for r in recs if lo<=r['sample_index']<=hi and valid(r['devices'].get(c['tracker_serial'],{}).get('raw')) and valid(r['devices'].get(station,{}).get('raw'))]
                    assert [r['sample_index'] for r in selected]==inp['samples'][i]['actual_common_sample_indices']
                    Ts=np.array([np.linalg.inv(transform(r['devices'][station]['raw']))@transform(r['devices'][c['tracker_serial']]['raw']) for r in selected])
                    assert np.allclose(mean(Ts),H[i],atol=1e-12)
                    cam=next(x for x in cams if x['kind']=='keyframe' and x['keyframe']==k);assert np.allclose(cam['T_camera_board'],C[i],atol=1e-12)
                    counts['station_window_means']+=1
                X=np.array(ex['T_tracker_camera']);assert np.allclose(cv_solve(H,C),X,atol=1e-8)
                assert np.allclose(np.linalg.inv(X),ex['T_camera_tracker'],atol=1e-12)
                assert ex['primary_motion_pairs']==len(H)*(len(H)-1)//2;counts['station_full_solves']+=1
                Y=H@X@C;M=mean(Y);closed=ex['stationary_board_closure'];error=np.linalg.norm(Y[:,:3,3]-M[:3,3],axis=1)*1000
                assert np.allclose(Y,closed['T_station_board_each_keyframe'],atol=1e-12)
                assert np.allclose(error,closed['per_keyframe_translation_mm'],atol=1e-8)
                for row in ex['leave_one_keyframe_out']['per_keyframe']:
                    i=inp['keyframe_numbers'].index(row['held_out_keyframe']);keep=np.arange(len(H))!=i;Xi=cv_solve(H[keep],C[keep]);Yi=H[i]@Xi@C[i];train=mean(H[keep]@Xi@C[keep])
                    e=np.linalg.norm(Yi[:3,3]-train[:3,3])*1000;a=np.rad2deg((Rotation.from_matrix(train[:3,:3]).inv()*Rotation.from_matrix(Yi[:3,:3])).magnitude())
                    assert np.isclose(e,row['translation_mm'],atol=1e-6) and np.isclose(a,row['rotation_deg'],atol=1e-6);counts['station_held_out_predictions']+=1
                with np.load(rc['_paths']['station_poses_directory']/run/'trajectory.npz') as z:
                    v=np.array([valid(r['devices'].get(c['tracker_serial'],{}).get('raw')) and valid(r['devices'].get(station,{}).get('raw')) for r in recs]);assert np.array_equal(v,z['valid'])
                    ids=np.flatnonzero(v)[::11]
                    expected=np.array([np.linalg.inv(transform(recs[j]['devices'][station]['raw']))@transform(recs[j]['devices'][c['tracker_serial']]['raw']) for j in ids])
                    assert np.allclose(expected,z['T_station_tracker'][ids],atol=1e-12);counts['full_trajectory_samples']+=len(ids)
                completed += 1
        emit('verify', completed, steps, f'{eye} 复核 Standing、Raw 和轨迹回放')
        verify_world(cfg)
        verify_playback(cfg)
        completed += 1
    result=dict(status='passed',counts=counts,normalized_source_file_copies=len(copies),all_source_hashes_unchanged=True,
                actual_xml_intrinsics_and_dimensions_verified=True,eye_half_mapping={eye:v['video_half'] for eye,v in c['eyes'].items()},
                configured_exclusions_verified=c.get('excluded_keyframe_numbers',[]),configured_exclusions_by_eye_verified={eye:ego.excluded_keyframes(c,eye) for eye in c['eyes']},distinct_tracker_stream_count=audit['independent_tracker_streams'],
                station_trajectory_check='Every11th jointly valid source sample reconstructed independently; all masks exactly checked; all calibration windows reconstructed completely.',
                software_alignment_limitation='Motion correlation and static windows do not prove hardware camera/Tracker or stereo exposure synchronization.',verifier_sha256=p.sha(Path(__file__)))
    quality_file=c['_out']/'camera_pose_quality.json'
    emit('verify', completed, steps, '复核跨轮质量门限')
    if quality_file.exists():
        assessment=ego.read(quality_file);quality_checks=0
        total=c['_board']['rows']*c['_board']['columns']*4
        numerator=assessment['policy']['minimum_corner_fraction_numerator'];denominator=assessment['policy']['minimum_corner_fraction_denominator']
        minimum=(total*numerator+denominator-1)//denominator
        for eye,groups in assessment['eyes'].items():
            for group in groups:
                k=group['keyframe'];xyz=[];run_ids=[]
                if k in ego.excluded_keyframes(c,eye):continue
                for run in assessment['run_ids']:
                    raw=p.load(c['_derived']/'camera_poses'/eye/run/'poses.json')['poses']
                    cam=next(r for r in raw if r.get('kind')=='keyframe' and r['keyframe']==k)
                    mask=cam.get('observations',{}).get('used_corner_mask',[])
                    if cam['status']=='ok' and sum(mask)>=minimum:
                        xyz.append(np.array(cam['T_board_camera'])[:3,3]*1000);run_ids.append(run)
                assert run_ids==group['candidate_runs']
                if len(xyz)>=assessment['policy'].get('minimum_cross_run_valid_runs',2):
                    std=float(np.linalg.norm(np.std(xyz,axis=0,ddof=1)))
                    assert np.isclose(std,group['std_sample_3d_mm'],atol=1e-10)
                    assert group['accepted']==(std<=assessment['policy']['maximum_cross_run_position_std_3d_mm'])
                else:assert not group['accepted'] and group['std_sample_3d_mm'] is None
                quality_checks+=1
            for run in assessment['run_ids']:
                for ref in [*c['stations'],'standing','raw']:
                    folder=c['_out']/eye/(f'handeye_station_{ref}' if ref in c['stations'] else f'handeye_world/{ref}')/run
                    ex=p.load(folder/'extrinsics.json')
                    assert all(next(g for g in groups if g['keyframe']==k)['accepted'] for k in ex['used_keyframe_numbers'])
        result['camera_input_quality']=dict(status='applied_and_independently_verified',keyframe_groups=quality_checks,report_sha256=p.sha(quality_file))
    elif c['_defaults'].get('quality_acceptance'):
        result['camera_input_quality']=dict(status='not_applied_legacy_generation',note='Existing results have not been rerun with the newly configured corner/cross-run gates.')
    if len(c['runs'])==5:result['five_distinct_tracker_streams']=True
    if c.get('skip_failed_rounds'):
        result['round_selection'] = selection
    p.save(c['_out']/'independent_verification.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
    emit('verify', steps, steps, '独立复核通过')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True,type=Path);args=parser.parse_args();cv2.setNumThreads(1);verify(ego.load_config(args.config))
