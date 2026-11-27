#!/usr/bin/env python3
"""Independent native-record reconstruction and OpenCV held-out checks."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import handeye_pipeline as p


def verify(cfg):
    out=cfg['_paths']['handeye_directory'].parent/'handeye_world'
    summary=p.load(out/'results.json');checks=0;means=0;held_out=0;solves=0
    for file,digest in summary['source_sha256'].items():
        assert p.sha(p.path(file))==digest, file
    for s in summary['frames']:
        frame=s['reference_frame'];all_X=[]
        for raw in cfg['_runs']:
            dest=out/frame/raw.name;row=p.load(dest/'extrinsics.json');inp=p.load(dest/'input_poses.json')
            manifest=p.load(p.path(inp['manifest_source_file']))
            cameras=p.load(p.path(inp['camera_source_file']))['poses']
            records=[json.loads(line) for line in p.path(inp['tracker_source_file']).open()]
            G=np.array(inp['G_world_tracker_m']);C=np.array(inp['C_camera_board_m'])
            assert len(set(row['used_keyframe_numbers'])|set(row['missing_keyframe_numbers']))==cfg['expected_keyframes']
            assert row['primary_motion_pairs']==len(G)*(len(G)-1)//2
            for i,sample in enumerate(inp['samples']):
                m=next(x for x in manifest['keyframes'] if x['keyframe']==sample['keyframe'])
                window=m['tracker_pose']['static_window_average'];lo,hi=window['first_source_sample_index'],window['last_source_sample_index']
                selected=[r for r in records if lo<=r['sample_index']<=hi and p.station.usable(r['devices'].get(cfg['tracker_serial'],{}).get(frame),cfg.get('tracking_result_required'))]
                assert [r['sample_index'] for r in selected]==sample['sample_indices']
                matrices=np.array([r['devices'][cfg['tracker_serial']][frame]['matrix'] for r in selected])
                mean=np.eye(4);mean[:3,3]=matrices[:,:3,3].mean(0);mean[:3,:3]=Rotation.from_matrix(matrices[:,:3,:3]).mean().as_matrix()
                assert np.allclose(mean,G[i],atol=1e-12)
                cp=next(x for x in cameras if x['kind']=='keyframe' and x['keyframe']==sample['keyframe'])
                assert np.allclose(cp['T_camera_board'],C[i],atol=1e-12)
                means+=1;checks+=4
            if row['status']!='ok':
                assert row.get('reason');continue
            X=np.array(row['T_tracker_camera']);assert np.allclose(np.linalg.inv(X),row['T_camera_tracker'],atol=1e-12)

            def cv(gg,cc):
                r,t=cv2.calibrateHandEye(list(gg[:,:3,:3]),list(gg[:,:3,3]),list(cc[:,:3,:3]),list(cc[:,:3,3]),method=cv2.CALIB_HAND_EYE_PARK)
                ans=np.eye(4);ans[:3,:3]=r;ans[:3,3]=t.ravel();return ans

            assert np.allclose(X,cv(G,C),atol=1e-8);solves+=1;checks+=2;all_X.append(X)
            Y=G@X@C;mean=np.eye(4);mean[:3,3]=Y[:,:3,3].mean(0);mean[:3,:3]=Rotation.from_matrix(Y[:,:3,:3]).mean().as_matrix()
            cl=row['stationary_board_closure'];assert np.allclose(Y,cl['T_world_board_each_keyframe'],atol=1e-12)
            assert np.allclose(mean,cl['T_world_board_mean'],atol=1e-12)
            t=np.linalg.norm(Y[:,:3,3]-mean[:3,3],axis=1)*1000
            angles=(Rotation.from_matrix(mean[:3,:3]).inv()*Rotation.from_matrix(Y[:,:3,:3])).magnitude()*180/np.pi
            assert np.allclose(t,cl['per_keyframe_translation_mm'],atol=1e-8)
            assert np.allclose(angles,cl['per_keyframe_rotation_deg'],atol=1e-8)
            assert np.isclose(np.percentile(t,95),cl['translation_p95_mm']);checks+=5
            for item in row['leave_one_keyframe_out'].get('per_keyframe',[]):
                i=inp['keyframe_numbers'].index(item['held_out_keyframe']);keep=np.arange(len(G))!=i
                Xloo=cv(G[keep],C[keep]);Ys=G[keep]@Xloo@C[keep];yp=G[i]@Xloo@C[i]
                t=float(np.linalg.norm(yp[:3,3]-Ys[:,:3,3].mean(0))*1000)
                a=float((Rotation.from_matrix(Ys[:,:3,:3]).mean().inv()*Rotation.from_matrix(yp[:3,:3])).magnitude()*180/np.pi)
                assert np.isclose(t,item['translation_mm'],atol=1e-6)
                assert np.isclose(a,item['rotation_deg'],atol=1e-6);held_out+=1;checks+=2
        if all_X:
            Xs=np.array(all_X);rep=s['repeatability'];center=Xs[:,:3,3].mean(0)
            assert np.isclose(np.sqrt(np.mean(np.sum((Xs[:,:3,3]-center)**2,axis=1)))*1000,rep['position_rms_about_mean_mm'])
            rot=Rotation.from_matrix(Xs[:,:3,:3]);a=(rot.mean().inv()*rot).magnitude()*180/np.pi
            assert np.isclose(np.sqrt(np.mean(a*a)),rep['rotation_rms_about_mean_deg']);checks+=2
    result=dict(status='passed',native_input_means_reconstructed=means,opencv_full_solves=solves,
                opencv_leave_one_out_predictions=held_out,checks=checks,source_hashes_unchanged=True,
                verifier_sha256=p.sha(Path(__file__)))
    p.save(out/'independent_verification.json',result)
    print('WORLD INDEPENDENT VERIFIED',json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    verify(p.read_configuration(p.path(args.config)))
