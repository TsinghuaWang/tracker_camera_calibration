#!/usr/bin/env python3
"""Independent source-window reconstruction for any configured GoPro station."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import handeye_pipeline as p

def usable(value):
    if not value or not all(value.get(k) is True for k in ('connected','pose_valid','usable')) or value.get('tracking_result')!=200:return False
    A=np.asarray(value.get('matrix'),float)
    return A.shape in ((3,4),(4,4)) and np.isfinite(A).all()

def transform(value):
    A=np.asarray(value['matrix'],float);T=np.eye(4)
    T[:3,:3]=Rotation.from_matrix(A[:3,:3]).as_matrix();T[:3,3]=A[:3,3]
    return T

def mean(values):
    T=np.eye(4);T[:3,3]=values[:,:3,3].mean(0)
    T[:3,:3]=Rotation.from_matrix(values[:,:3,:3]).mean().as_matrix();return T

def solve(H,C):
    R,t=cv2.calibrateHandEye(list(H[:,:3,:3]),list(H[:,:3,3]),list(C[:,:3,:3]),list(C[:,:3,3]),method=cv2.CALIB_HAND_EYE_PARK)
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=t.ravel();return T

def verify(file):
    cfg=p.read_configuration(file);counts=dict(station_run_solves=0,window_means=0,held_out_predictions=0,trajectory_masks=0,source_samples=0)
    for ref in cfg['reference_configs']:
        rc=p.read_configuration(p.path(ref));station=rc['reference_station']
        for raw in rc['_runs']:
            records=[json.loads(line) for line in (raw/'tracker/poses.jsonl').open(encoding='utf-8')]
            inputs=p.load(rc['_paths']['handeye_directory']/raw.name/'input_poses.json')
            ex=p.load(rc['_paths']['handeye_directory']/raw.name/'extrinsics.json')
            keys=p.load(rc['_paths']['station_poses_directory']/raw.name/'keyframes.json')
            cameras=p.load(rc['_paths']['camera_poses_directory']/raw.name/'camera_poses.json')['poses']
            H=np.asarray(inputs['H_station_tracker_m']);C=np.asarray(inputs['C_camera_board_m'])
            v=np.asarray([usable(r['devices'].get(rc['tracker_serial'],{}).get('raw')) and usable(r['devices'].get(station,{}).get('raw')) for r in records])
            with np.load(rc['_paths']['station_poses_directory']/raw.name/'trajectory.npz') as z:
                assert np.array_equal(v,z['valid']);counts['trajectory_masks']+=1;counts['source_samples']+=len(v)
            for i,k in enumerate(inputs['keyframe_numbers']):
                key=next(x for x in keys if x['keyframe']==k);lo,hi=key['source_sample_index_range']
                selected=[r for r,valid in zip(records,v) if valid and lo<=r['sample_index']<=hi]
                assert [r['sample_index'] for r in selected]==inputs['samples'][i]['actual_common_sample_indices']
                values=np.asarray([np.linalg.inv(transform(r['devices'][station]['raw']))@transform(r['devices'][rc['tracker_serial']]['raw']) for r in selected])
                assert np.allclose(mean(values),H[i],atol=1e-12)
                camera=next(x for x in cameras if x['kind']=='keyframe' and x['keyframe']==k)
                assert np.allclose(camera['T_camera_board'],C[i],atol=1e-12);counts['window_means']+=1
            X=np.asarray(ex['T_tracker_camera']);assert np.allclose(solve(H,C),X,atol=1e-8)
            assert np.allclose(np.linalg.inv(X),ex['T_camera_tracker'],atol=1e-12)
            assert ex['primary_motion_pairs']==len(H)*(len(H)-1)//2;counts['station_run_solves']+=1
            assert np.allclose(H@X@C,ex['stationary_board_closure']['T_station_board_each_keyframe'],atol=1e-12)
            for row in ex['leave_one_keyframe_out'].get('per_keyframe',[]):
                i=inputs['keyframe_numbers'].index(row['held_out_keyframe']);keep=np.arange(len(H))!=i
                Xi=solve(H[keep],C[keep]);Y=H[i]@Xi@C[i];M=mean(H[keep]@Xi@C[keep])
                t=np.linalg.norm(Y[:3,3]-M[:3,3])*1000
                a=np.rad2deg((Rotation.from_matrix(M[:3,:3]).inv()*Rotation.from_matrix(Y[:3,:3])).magnitude())
                assert np.isclose(t,row['translation_mm'],atol=1e-6) and np.isclose(a,row['rotation_deg'],atol=1e-6)
                counts['held_out_predictions']+=1
    result=dict(status='passed',counts=counts,verifier_sha256=p.sha(Path(__file__)))
    if cfg.get('_round_selection'):
        result['round_selection'] = cfg['_round_selection']
    p.save(cfg['_paths']['handeye_directory'].parent/'station_inputs_independent_verification.json',result)
    print('STATION INDEPENDENT VERIFIED',json.dumps(result));return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True,type=Path);args=ap.parse_args();verify(args.config)
