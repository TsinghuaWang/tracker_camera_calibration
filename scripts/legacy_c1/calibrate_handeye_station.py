#!/usr/bin/env python3
"""Independent copy of the hand-eye workflow using station-relative tracker poses."""
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import calibrate_handeye_19 as core


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def named_closure(G,C,X):
    result=core.closure(G,C,X)
    result['T_station_board_mean']=result.pop('T_raw_board_mean')
    result['T_station_board_each_keyframe']=result.pop('T_raw_board_each_keyframe')
    result['reference_frame']='reference station local coordinates'
    return result


def raw_joint_means(camera_rows,station_keys,npz,raw_file,serial):
    idx=npz['sample_index'];v=npz['valid'];t=npz['time_relative_s'];relative=npz['T_station_tracker']
    records=[json.loads(l) for l in raw_file.open()]
    assert len(records)==len(v) and [r['sample_index'] for r in records]==idx.tolist()
    raw=np.full((len(v),4,4),np.nan)
    for i in np.flatnonzero(v):
        T=np.eye(4);T[:3]=records[i]['devices'][serial]['raw']['matrix'];raw[i]=core.proper_pose(T)
    means=[];nearest=[];sources=[]
    for row,sk in zip(camera_rows,station_keys):
        lo,hi=sk['source_sample_index_range'];select=v&(idx>=lo)&(idx<=hi)
        assert select.sum()==sk['sample_count'] and select.any()
        H=core.mean_pose(relative[select]);assert np.allclose(H,sk['T_station_tracker'],atol=1e-10)
        means.append(core.mean_pose(raw[select]))
        options=np.flatnonzero(select);j=options[np.argmin(abs(t[options]-sk['time_s']))];nearest.append(relative[j])
        sources.append(dict(keyframe=row['keyframe'],common_sample_count=int(select.sum()),
            source_window_sample_range=[int(lo),int(hi)],actual_common_sample_indices=idx[select].tolist(),
            original_tracker_sample_count=row['tracker_pose']['static_window_average']['sample_count'],
            nearest_sample_index=int(idx[j]),nearest_sample_target_difference_ms=float((t[j]-sk['time_s'])*1000)))
    return np.array(means),np.array(nearest),sources


def main():
    config_file=Path('手眼标定实验/handeye_station_config.json');config=json.loads(config_file.read_text())
    camera=Path(config['camera_input_directory']);station=Path(config['station_tracker_input_directory']);baseline=Path(config['raw_baseline_directory']);out=Path(config['output_directory'])
    assert out.resolve()!=baseline.resolve();out.mkdir(parents=True,exist_ok=True)
    old_file=baseline/'extrinsics_all_19.json';old_hash=sha(old_file);old_results=json.loads(old_file.read_text())['results'];old={x['run']:x for x in old_results}
    core.write_json(out/'config.json',config)
    all_results=[];csv_rows=[];comparison=[];frozen_errors=[];source_hashes={}
    for source in sorted((camera/'C1').glob('*/camera_poses.json')):
        run=source.parent.name;rows_all=json.loads(source.read_text())['poses'];rows=[x for x in rows_all if x['kind']=='keyframe']
        sk_file=station/'C1'/run/'keyframes.json';keys=json.loads(sk_file.read_text());meta_file=station/'C1'/run/'metadata.json';meta=json.loads(meta_file.read_text())
        assert len(rows)==12 and [k['keyframe'] for k in keys]==list(range(1,13))
        assert all(k['status']=='ok' and k['reference_station']==config['reference_station'] for k in keys)
        assert all(r['status']=='ok' for r in rows)
        H=np.array([core.proper_pose(k['T_station_tracker']) for k in keys]);C=np.array([core.proper_pose(r['T_camera_board']) for r in rows])
        with np.load(station/'C1'/run/'trajectory.npz') as z:
            joint_raw,nearest,sample_info=raw_joint_means(rows,keys,z,Path(meta['source_file']),config['tracker_serial'])
        X,cond=core.solve(H,C);park=core.cv_solution(H,C,cv2.CALIB_HAND_EYE_PARK);assert np.allclose(X,park,atol=1e-8)
        closed=named_closure(H,C,X);pairs=core.pair_residuals(H,C,X);loo=core.leave_one_out(H,C)
        adj,adj_cond=core.solve(H,C,'adjacent');single,_=core.solve(nearest,C);tsai=core.cv_solution(H,C,cv2.CALIB_HAND_EYE_TSAI)
        raw_control,_=core.solve(joint_raw,C)
        S0=core.proper_pose(meta['station_diagnostics']['first_T_raw_station']);frozen=core.inverse(S0)@joint_raw
        frozen_X,_=core.solve(frozen,C);frozen_delta=core.difference(raw_control,frozen_X)
        assert np.allclose(raw_control,frozen_X,atol=1e-8);frozen_errors.append(frozen_delta)
        original=np.array(old[run]['T_tracker_camera']);change=core.difference(original,X)
        boundary_rows=json.loads((station/'C1'/run/'start_end.json').read_text());boundary=[]
        for b in boundary_rows:
            if b['status']!='ok':continue
            c=next(r for r in rows_all if r['kind']=='boundary_check' and Path(r['source_image']).stem==b['name'])
            Y=np.array(b['T_station_tracker'])@X@np.array(c['T_camera_board'])
            boundary.append(dict(name=b['name'],**core.difference(np.array(closed['T_station_board_mean']),Y),
                interpretation='Optional diagnostic only; stationarity outside the 12-frame interval is not assumed.'))
        result=dict(run=run,reference_station=config['reference_station'],method=config['method'],primary_motion_pairs=66,
            tracker_pose_source='station-relative common-valid static window means',transform_convention=config['unknown_extrinsic'],translation_unit='m',
            T_tracker_camera=X.tolist(),T_camera_tracker=core.inverse(X).tolist(),camera_origin_in_tracker_mm=(X[:3,3]*1000).tolist(),
            quaternion_tracker_camera_xyzw=Rotation.from_matrix(X[:3,:3]).as_quat().tolist(),
            conditioning=cond,stationary_board_closure=closed,AX_XB_residuals=pairs,leave_one_keyframe_out=loo,
            boundary_diagnostics_not_quality_criteria=boundary,
            pass_reference_20mm_3deg=bool(core.passes(closed,config['quality_annotation'])),
            pass_strict_reference_10mm_1deg=bool(core.passes(closed,config['strict_reference_subset'])),
            sensitivity=dict(opencv_park=core.difference(X,park),opencv_tsai=dict(T_tracker_camera=tsai.tolist(),**core.difference(X,tsai)),
                adjacent_11_pairs=dict(T_tracker_camera=adj.tolist(),conditioning=adj_cond,**core.difference(X,adj)),
                nearest_single_tracker_sample=dict(T_tracker_camera=single.tolist(),**core.difference(X,single))),
            comparison_to_original_raw=dict(**change,original_T_tracker_camera=original.tolist(),
                original_closure=old[run]['stationary_board_closure']),
            matched_sample_controls=dict(raw_same_common_samples_T_tracker_camera=raw_control.tolist(),
                original_raw_to_same_samples_change=core.difference(original,raw_control),
                station_vs_raw_same_samples_change=core.difference(raw_control,X),
                frozen_reference_T_tracker_camera=frozen_X.tolist(),frozen_vs_raw_same_samples=frozen_delta,
                interpretation='A constant reference change cancels; the primary result uses the time-varying station observations.'))
        dest=out/'C1'/run;dest.mkdir(parents=True,exist_ok=True)
        core.write_json(dest/'extrinsics.json',result)
        core.write_json(dest/'input_poses.json',dict(H_station_tracker_m=H.tolist(),C_camera_board_m=C.tolist(),
            G_raw_tracker_same_common_samples_m=joint_raw.tolist(),frozen_reference_tracker_m=frozen.tolist(),
            keyframe_numbers=list(range(1,13)),reference_station=config['reference_station'],samples=sample_info,
            source_camera_file=str(source.resolve()),source_station_keyframes_file=str(sk_file.resolve())))
        all_results.append(result)
        csv_rows.append(dict(run=run,tx_mm=X[0,3]*1000,ty_mm=X[1,3]*1000,tz_mm=X[2,3]*1000,
            **dict(zip(['qx','qy','qz','qw'],result['quaternion_tracker_camera_xyzw'])),
            closure_translation_rms_mm=closed['translation_rms_mm'],closure_translation_p95_mm=closed['translation_p95_mm'],
            closure_rotation_rms_deg=closed['rotation_rms_deg'],closure_rotation_p95_deg=closed['rotation_p95_deg'],
            leave_one_out_translation_p95_mm=loo['translation_p95_mm'],leave_one_out_rotation_p95_deg=loo['rotation_p95_deg'],
            pass_reference_20mm_3deg=result['pass_reference_20mm_3deg'],pass_strict_reference_10mm_1deg=result['pass_strict_reference_10mm_1deg']))
        comparison.append(dict(run=run,extrinsic_change_translation_mm=change['translation_mm'],extrinsic_change_rotation_deg=change['rotation_deg'],
            raw_closure_translation_p95_mm=old[run]['stationary_board_closure']['translation_p95_mm'],station_closure_translation_p95_mm=closed['translation_p95_mm'],
            raw_closure_rotation_p95_deg=old[run]['stationary_board_closure']['rotation_p95_deg'],station_closure_rotation_p95_deg=closed['rotation_p95_deg'],
            raw_to_same_sample_control_translation_mm=result['matched_sample_controls']['original_raw_to_same_samples_change']['translation_mm'],
            frozen_reference_check_translation_mm=frozen_delta['translation_mm'],frozen_reference_check_rotation_deg=frozen_delta['rotation_deg']))
        for f in [source,sk_file,meta_file,Path(meta['source_file'])]:source_hashes[str(f.resolve())]=sha(f)
        print(f'CALIBRATE-STATION {run}: t={np.round(X[:3,3]*1000,3).tolist()} mm; board P95={closed["translation_p95_mm"]:.3f} mm / {closed["rotation_p95_deg"]:.3f} deg',flush=True)
    assert len(all_results)==19
    labels=[r['run'] for r in all_results];Ts=np.array([r['T_tracker_camera'] for r in all_results]);oldTs=np.array([old[r]['T_tracker_camera'] for r in labels])
    all_stats=core.stats(Ts,labels);camera_stats=core.stats(np.array([core.inverse(t) for t in Ts]),labels)
    assert np.allclose(all_stats['rotation_matrix_deg'],camera_stats['rotation_matrix_deg'])
    subsets={}
    for name,key in [('reference_20mm_3deg','pass_reference_20mm_3deg'),('strict_reference_10mm_1deg','pass_strict_reference_10mm_1deg')]:
        ids=[i for i,r in enumerate(all_results) if r[key]]
        subsets[name]=core.stats(Ts[ids],[labels[i] for i in ids]) if len(ids)>1 else dict(run_count=len(ids))
    ranges={}
    for name,ids in [('all_19',list(range(19))),('runs_06_18',list(range(5,18)))]:
        ranges[name]=dict(raw=core.stats(oldTs[ids],[labels[i] for i in ids]),station=core.stats(Ts[ids],[labels[i] for i in ids]))
    core.write_json(out/'extrinsics_all_19.json',dict(results=all_results))
    core.write_json(out/'repeatability.json',dict(tracker_fixed_all_19=all_stats,camera_fixed_all_19=camera_stats,annotated_subsets=subsets,
        main_statistics_include_every_run=True,mean_is_for_repeatability_not_a_final_recommended_calibration=True))
    core.write_json(out/'comparison_to_raw.json',dict(per_run=comparison,repeatability_comparison=ranges,
        method_consistent=True,camera_poses_unchanged=True,all_19_results_retained=True))
    for filename,rows in [('extrinsics.csv',csv_rows),('comparison_to_raw.csv',comparison),('pairwise_all_19.csv',all_stats['pairs'])]:
        with (out/filename).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    check=core.synthetic_checks()
    check.update(station_reference_frozen_real_data_check_all_19=True,
        maximum_frozen_vs_raw_same_samples_translation_mm=max(d['translation_mm'] for d in frozen_errors),
        maximum_frozen_vs_raw_same_samples_rotation_deg=max(d['rotation_deg'] for d in frozen_errors),
        real_data_opencv_park_agreement_all_19=True,raw_baseline_unchanged=(sha(old_file)==old_hash),raw_baseline_sha256=old_hash,source_files_sha256=source_hashes)
    assert check['raw_baseline_unchanged']
    core.write_json(out/'verification.json',check)
    print(json.dumps({k:{method:{'position_rms_mm':v[method]['position_rms_about_mean_mm'],'rotation_rms_deg':v[method]['rotation_rms_about_mean_deg'],
        'max_pair_translation_mm':v[method]['max_translation_pair']['translation_mm'],'max_pair_rotation_deg':v[method]['max_rotation_pair']['rotation_deg']} for method in ['raw','station']} for k,v in ranges.items()},indent=2))


if __name__=='__main__':main()
