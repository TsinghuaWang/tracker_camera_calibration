#!/usr/bin/env python3
"""Independent per-run AX=XB hand-eye calibration and cross-run repeatability."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def inverse(T):
    ans = np.eye(4)
    ans[:3,:3] = T[:3,:3].T
    ans[:3,3] = -T[:3,:3].T@T[:3,3]
    return ans


def proper_pose(T):
    T = np.array(T, dtype=float).copy()
    assert T.shape == (4,4) and np.isfinite(T).all() and np.allclose(T[3],[0,0,0,1])
    assert np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5)
    T[:3,:3] = Rotation.from_matrix(T[:3,:3]).as_matrix()
    return T


def motion_pairs(G,C,mode='all'):
    indices = [(i,j) for i in range(len(G)) for j in range(i+1,len(G)) if mode=='all' or j==i+1]
    A = np.array([inverse(G[j])@G[i] for i,j in indices])
    B = np.array([C[j]@inverse(C[i]) for i,j in indices])
    return A,B,indices


def solve(G,C,mode='all'):
    A,B,indices = motion_pairs(G,C,mode)
    alpha = Rotation.from_matrix(A[:,:3,:3]).as_rotvec()
    beta = Rotation.from_matrix(B[:,:3,:3]).as_rotvec()
    U,s,Vt = np.linalg.svd(alpha.T@beta)
    if s[0] < 1e-10 or s[-1]/s[0] < 1e-6:
        raise ValueError('Rotation motion is rank-deficient; cannot determine a unique rotation')
    R = U@np.diag([1,1,np.linalg.det(U@Vt)])@Vt
    M = (A[:,:3,:3]-np.eye(3)).reshape(-1,3)
    rhs = (np.einsum('ij,nj->ni',R,B[:,:3,3])-A[:,:3,3]).ravel()
    t,_,rank,st = np.linalg.lstsq(M,rhs,rcond=None)
    if rank < 3:
        raise ValueError('Translation motion system is rank-deficient')
    X = np.eye(4)
    X[:3,:3], X[:3,3] = R,t
    return X,dict(pair_count=len(indices),rotation_alignment_singular_values=s.tolist(),
                  rotation_alignment_condition=float(s[0]/s[-1]),
                  translation_system_singular_values=st.tolist(),translation_system_condition=float(st[0]/st[-1]),
                  translation_system_rank=int(rank))


def cv_solution(G,C,method):
    R,t = cv2.calibrateHandEye(list(G[:,:3,:3]),list(G[:,:3,3]),list(C[:,:3,:3]),list(C[:,:3,3]),method=method)
    X = np.eye(4)
    X[:3,:3],X[:3,3] = R,t.ravel()
    return X


def difference(X,Y):
    return dict(translation_mm=float(np.linalg.norm(X[:3,3]-Y[:3,3])*1000),
                rotation_deg=float((Rotation.from_matrix(X[:3,:3]).inv()*Rotation.from_matrix(Y[:3,:3])).magnitude()*180/np.pi))


def mean_pose(T):
    mean = np.eye(4)
    mean[:3,3] = T[:,:3,3].mean(axis=0)
    mean[:3,:3] = Rotation.from_matrix(T[:,:3,:3]).mean().as_matrix()
    return mean


def residual_summary(t,r):
    return dict(translation_rms_mm=float(np.sqrt(np.mean(np.asarray(t)**2))),
                translation_median_mm=float(np.median(t)),translation_p95_mm=float(np.percentile(t,95)),
                translation_max_mm=float(np.max(t)),rotation_rms_deg=float(np.sqrt(np.mean(np.asarray(r)**2))),
                rotation_median_deg=float(np.median(r)),rotation_p95_deg=float(np.percentile(r,95)),rotation_max_deg=float(np.max(r)))


def closure(G,C,X):
    Ys = G@X@C
    Ymean = mean_pose(Ys)
    diffs = [difference(Ymean,y) for y in Ys]
    t,r = [d['translation_mm'] for d in diffs],[d['rotation_deg'] for d in diffs]
    return dict(T_raw_board_mean=Ymean.tolist(),T_raw_board_each_keyframe=Ys.tolist(),
                per_keyframe_translation_mm=t,per_keyframe_rotation_deg=r,**residual_summary(t,r))


def pair_residuals(G,C,X):
    A,B,indices = motion_pairs(G,C)
    out = []
    for a,b,(i,j) in zip(A,B,indices):
        d = difference(a@X,X@b)
        E = inverse(a@X)@X@b
        assert np.isclose(np.linalg.norm(E[:3,3])*1000,d['translation_mm'])
        out.append(dict(keyframe_i=i+1,keyframe_j=j+1,A_ij=a.tolist(),B_ij=b.tolist(),
                        residual_transform=E.tolist(),**d))
    return dict(pairs=out,**residual_summary([x['translation_mm'] for x in out],[x['rotation_deg'] for x in out]))


def leave_one_out(G,C):
    out = []
    for k in range(len(G)):
        keep = np.arange(len(G)) != k
        X,_ = solve(G[keep],C[keep])
        Y = mean_pose(G[keep]@X@C[keep])
        out.append(dict(held_out_keyframe=k+1,**difference(Y,G[k]@X@C[k])))
    return dict(per_keyframe=out,**residual_summary([x['translation_mm'] for x in out],[x['rotation_deg'] for x in out]))


def stats(T,labels):
    positions = T[:,:3,3]*1000
    mean = mean_pose(T)
    rot = Rotation.from_matrix(T[:,:3,:3])
    angles = (Rotation.from_matrix(mean[:3,:3]).inv()*rot).magnitude()*180/np.pi
    offsets = positions-mean[:3,3]*1000
    n = len(T)
    d,a = np.zeros((n,n)),np.zeros((n,n))
    pairs=[]
    for i in range(n):
        for j in range(i+1,n):
            dist=difference(T[i],T[j]);d[i,j]=d[j,i]=dist['translation_mm'];a[i,j]=a[j,i]=dist['rotation_deg']
            pairs.append(dict(run_i=labels[i],run_j=labels[j],delta_fixed_axes_mm=(positions[j]-positions[i]).tolist(),**dist))
    return dict(run_count=n,runs=labels,T_mean=mean.tolist(),positions_mm=positions.tolist(),
                position_std_sample_mm=positions.std(axis=0,ddof=1).tolist(),
                position_range_mm=np.ptp(positions,axis=0).tolist(),position_covariance_sample_mm2=np.cov(positions.T,ddof=1).tolist(),
                position_rms_about_mean_mm=float(np.sqrt(np.mean(np.sum(offsets**2,axis=1)))),
                position_distance_to_mean_mm=np.linalg.norm(offsets,axis=1).tolist(),
                rotation_angles_to_mean_deg=angles.tolist(),rotation_rms_about_mean_deg=float(np.sqrt(np.mean(angles**2))),
                rotation_max_to_mean_deg=float(angles.max()),distance_matrix_mm=d.tolist(),rotation_matrix_deg=a.tolist(),
                max_translation_pair=max(pairs,key=lambda p:p['translation_mm']),max_rotation_pair=max(pairs,key=lambda p:p['rotation_deg']),pairs=pairs)


def synthetic_checks():
    rng=np.random.default_rng(20261110)
    X=np.eye(4);X[:3,:3]=Rotation.from_euler('xyz',[.9,-.4,1.2]).as_matrix();X[:3,3]=[.02,-.01,.035]
    Y=np.eye(4);Y[:3,:3]=Rotation.from_euler('xyz',[-.4,.1,.8]).as_matrix();Y[:3,3]=[.4,-.2,1.2]
    G=np.repeat(np.eye(4)[None],12,axis=0);G[:,:3,:3]=Rotation.from_rotvec(rng.normal(0,.6,(12,3))).as_matrix();G[:,:3,3]=rng.normal(0,.3,(12,3))
    C=np.array([inverse(X)@inverse(g)@Y for g in G])
    estimate,_=solve(G,C)
    delta=difference(X,estimate)
    assert delta['translation_mm']<1e-7 and delta['rotation_deg']<1e-7
    assert np.allclose(cv_solution(G,C,cv2.CALIB_HAND_EYE_PARK),estimate,atol=1e-9)
    Q=np.eye(4);Q[:3,:3]=Rotation.from_euler('xyz',[.4,.3,-.8]).as_matrix();Q[:3,3]=[4,-2,3]
    transformed,_=solve(Q@G,C)
    assert np.allclose(transformed,estimate,atol=1e-9)
    # A changed board pose is absorbed into C within its own independent run.
    Y2=Y.copy();Y2[:3,:3]=Rotation.from_euler('xyz',[.1,-.3,.4]).as_matrix();Y2[:3,3]+=[.6,.2,-.1]
    C2=np.array([inverse(X)@inverse(g)@Y2 for g in G])
    other,_=solve(G,C2)
    assert np.allclose(other,X,atol=1e-9)
    try:
        solve(np.repeat(np.eye(4)[None],12,axis=0),np.repeat(np.eye(4)[None],12,axis=0))
    except ValueError:
        degenerate_rejected=True
    else:
        raise AssertionError('Degenerate motion accepted')
    return dict(known_transform_recovery=delta,world_frame_invariance=difference(estimate,transformed),
                changed_board_pose_independent_run=difference(X,other),degenerate_motion_rejected=degenerate_rejected)


def passes(c,thresholds):
    return c['translation_p95_mm'] <= thresholds['closure_translation_p95_mm_max'] and c['rotation_p95_deg'] <= thresholds['closure_rotation_p95_deg_max']


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('手眼标定实验/handeye_config.json'))
    args=parser.parse_args();config=json.loads(args.config.read_text());source=Path(config['input_directory']);out=Path(config['output_directory']);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'config.json',config)
    results=[];flat=[];source_hashes={}
    for source_file in sorted((source/'C1').glob('*/camera_poses.json')):
        data=json.loads(source_file.read_text());run=source_file.parent.name
        rows=[x for x in data['poses'] if x['kind']=='keyframe'];assert len(rows)==config['per_run_keyframes']
        assert [x['keyframe'] for x in rows]==list(range(1,13)) and all(x['status']=='ok' for x in rows)
        G=np.array([proper_pose(x['tracker_pose']['static_window_average']['T_raw_tracker_mean']) for x in rows])
        C=np.array([proper_pose(x['T_camera_board']) for x in rows])
        nearest=np.array([proper_pose(x['tracker_pose']['T_raw_tracker']) for x in rows])
        X,conditioning=solve(G,C)
        park=cv_solution(G,C,cv2.CALIB_HAND_EYE_PARK)
        assert np.allclose(X,park,atol=1e-8),run
        tsai=cv_solution(G,C,cv2.CALIB_HAND_EYE_TSAI)
        adjacent,adjcond=solve(G,C,'adjacent');single,_=solve(nearest,C)
        c=closure(G,C,X);pr=pair_residuals(G,C,X);loo=leave_one_out(G,C)
        diagnostics=[]
        for x in data['poses']:
            if x['kind']=='boundary_check':
                gb=proper_pose(x['tracker_pose']['static_window_average']['T_raw_tracker_mean']);cb=proper_pose(x['T_camera_board'])
                diagnostics.append(dict(name=Path(x['source_image']).stem,
                    compared_to_12_frame_board_mean=difference(np.array(c['T_raw_board_mean']),gb@X@cb),
                    interpretation='Optional only: a mismatch may be caused by a board move outside the 12-keyframe interval.'))
        Tinv=inverse(X)
        result=dict(run=run,source_file=str(source_file.resolve()),method=config['method'],primary_motion_pairs=66,
                    tracker_pose_source=config['primary_tracker_pose'],transform_convention=config['unknown_extrinsic'],translation_unit='m',
                    T_tracker_camera=X.tolist(),T_camera_tracker=Tinv.tolist(),
                    camera_origin_in_tracker_mm=(X[:3,3]*1000).tolist(),
                    quaternion_tracker_camera_xyzw=Rotation.from_matrix(X[:3,:3]).as_quat().tolist(),
                    conditioning=conditioning,stationary_board_closure=c,AX_XB_residuals=pr,leave_one_keyframe_out=loo,
                    boundary_diagnostics_not_quality_criteria=diagnostics,
                    pass_reference_20mm_3deg=bool(passes(c,config['quality_annotation'])),
                    pass_strict_reference_10mm_1deg=bool(passes(c,config['strict_reference_subset'])),
                    sensitivity=dict(opencv_park=difference(X,park),opencv_tsai=dict(T_tracker_camera=tsai.tolist(),**difference(X,tsai)),
                        adjacent_11_pairs=dict(T_tracker_camera=adjacent.tolist(),conditioning=adjcond,**difference(X,adjacent)),
                        nearest_single_tracker_sample=dict(T_tracker_camera=single.tolist(),**difference(X,single))))
        dest=out/'C1'/run;dest.mkdir(parents=True,exist_ok=True);write_json(dest/'extrinsics.json',result)
        write_json(dest/'input_poses.json',dict(G_raw_tracker_m=G.tolist(),C_camera_board_m=C.tolist(),
                   keyframe_numbers=list(range(1,13)),source_pose_files=[x['pose_file'] for x in rows],
                   board_is_stationary_only_within_this_run=True))
        results.append(result)
        flat.append(dict(run=run,tx_mm=X[0,3]*1000,ty_mm=X[1,3]*1000,tz_mm=X[2,3]*1000,
             **dict(zip(['qx','qy','qz','qw'],result['quaternion_tracker_camera_xyzw'])),
             closure_translation_rms_mm=c['translation_rms_mm'],closure_translation_p95_mm=c['translation_p95_mm'],
             closure_rotation_rms_deg=c['rotation_rms_deg'],closure_rotation_p95_deg=c['rotation_p95_deg'],
             leave_one_out_translation_p95_mm=loo['translation_p95_mm'],leave_one_out_rotation_p95_deg=loo['rotation_p95_deg'],
             pass_reference_20mm_3deg=result['pass_reference_20mm_3deg'],pass_strict_reference_10mm_1deg=result['pass_strict_reference_10mm_1deg']))
        source_hashes[str(source_file)]=hashlib.sha256(source_file.read_bytes()).hexdigest()
        print(f'CALIBRATE {run}: t={np.round(X[:3,3]*1000,3).tolist()} mm; board P95={c["translation_p95_mm"]:.2f} mm, {c["rotation_p95_deg"]:.3f} deg',flush=True)
    assert len(results)==config['independent_run_count']
    T=np.array([r['T_tracker_camera'] for r in results]);labels=[r['run'] for r in results]
    all_stats=stats(T,labels);camera_stats=stats(np.array([inverse(t) for t in T]),labels)
    assert np.allclose(all_stats['rotation_matrix_deg'],camera_stats['rotation_matrix_deg'])
    subsets={}
    for name,field in [('reference_20mm_3deg','pass_reference_20mm_3deg'),('strict_reference_10mm_1deg','pass_strict_reference_10mm_1deg')]:
        indices=[i for i,r in enumerate(results) if r[field]]
        subsets[name]=stats(T[indices],[labels[i] for i in indices]) if len(indices)>1 else dict(run_count=len(indices))
    write_json(out/'extrinsics_all_19.json',dict(results=results))
    write_json(out/'repeatability.json',dict(tracker_fixed_all_19=all_stats,camera_fixed_all_19=camera_stats,annotated_subsets=subsets,
                 main_statistics_include_every_run=True,mean_is_for_repeatability_not_a_final_recommended_calibration=True))
    for path,rows in [(out/'extrinsics.csv',flat),(out/'pairwise_all_19.csv',all_stats['pairs'])]:
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            fields=list(rows[0]);w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    checks=synthetic_checks()
    checks.update(real_data_opencv_park_agreement_all_19=True,source_files_sha256=source_hashes,
                  all_transforms_proper_and_invertible=all(np.allclose(np.array(r['T_tracker_camera'])@np.array(r['T_camera_tracker']),np.eye(4),atol=1e-10) for r in results))
    assert checks['all_transforms_proper_and_invertible']
    write_json(out/'verification.json',checks)
    print(json.dumps(dict(all_19_max_translation_pair=all_stats['max_translation_pair'],all_19_max_rotation_pair=all_stats['max_rotation_pair'],
                         all_19_position_rms_mm=all_stats['position_rms_about_mean_mm'],
                         all_19_rotation_rms_deg=all_stats['rotation_rms_about_mean_deg'],
                         subset_counts={k:v['run_count'] for k,v in subsets.items()}),indent=2))


if __name__=='__main__':
    main()
