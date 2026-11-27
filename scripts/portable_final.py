"""Select verified mean hand-eye extrinsics using matched-run repeatability."""

import json
import math

import numpy as np


def select_reference(analysis, dataset):
    runs = dataset['runs']
    if len(runs) < 2:
        return dict(status='insufficient_rounds', run_ids=runs, required_rounds=2)

    stereo = dataset['type'] == 'ego_stereo'
    cameras = {'left_optical': analysis / 'left_optical', 'right_optical': analysis / 'right_optical'} if stereo else {
        'camera': analysis,
    }
    candidates, rejected, means = [], [], {}
    references = [(station, True) for station in dataset['stations']] + [('standing', False), ('raw', False)]
    for reference, is_station in references:
        by_camera = {}
        for camera, root in cameras.items():
            stats = (root / f'handeye_station_{reference}/repeatability_pipeline.json' if is_station
                     else root / 'handeye_world' / reference / 'repeatability.json')
            value = json.loads(stats.read_text(encoding='utf-8')) if stats.is_file() else None
            if is_station and value:
                value = value.get('tracker_fixed_all_runs')
            if not value or len(value.get('runs', [])) != len(runs) or set(value['runs']) != set(runs):
                break
            xyz = np.asarray(value.get('position_std_sample_mm'), dtype=float)
            mean = np.asarray(value.get('T_mean'), dtype=float)
            rotation = value.get('rotation_rms_about_mean_deg')
            if (xyz.shape != (3,) or not np.isfinite(xyz).all() or (xyz < 0).any()
                    or mean.shape != (4, 4) or not np.isfinite(mean).all()
                    or not isinstance(rotation, (int, float)) or not math.isfinite(rotation)):
                break
            try:
                inverse = np.linalg.inv(mean)
            except np.linalg.LinAlgError:
                break
            by_camera[camera] = dict(T_tracker_camera=mean.tolist(), T_camera_tracker=inverse.tolist(),
                                     position_std_sample_xyz_mm=xyz.tolist(), position_std_sample_3d_mm=float(np.linalg.norm(xyz)),
                                     rotation_rms_deg=rotation,
                                     source_statistics=stats.relative_to(analysis).as_posix())
        kind = 'station' if is_station else 'world'
        if len(by_camera) != len(cameras):
            rejected.append(dict(reference=reference, reference_kind=kind, reason='missing_or_incomplete_verified_rounds'))
            continue
        score = math.sqrt(sum(x['position_std_sample_3d_mm'] ** 2 for x in by_camera.values()) / len(by_camera))
        means[reference, kind] = by_camera
        candidates.append(dict(reference=reference, reference_kind=kind, position_std_score_mm=score,
                               per_camera_std_mm={name: info['position_std_sample_3d_mm'] for name, info in by_camera.items()}))
    candidates.sort(key=lambda row: (row['position_std_score_mm'], row['reference'], row['reference_kind']))
    result = dict(status='no_comparable_reference', run_ids=runs, candidate_ranking=candidates, rejected_references=rejected)
    if candidates:
        winner = candidates[0]
        result.update(status='selected', selected_reference=winner['reference'],
                      reference_kind=winner['reference_kind'], position_std_score_mm=winner['position_std_score_mm'],
                      cameras=means[winner['reference'], winner['reference_kind']], translation_unit='m',
                      convention='T_tracker_camera maps camera coordinates to Tracker coordinates.',
                      selection_metric='Cross-run sample translation standard deviation sqrt(sigma_x^2 + sigma_y^2 + sigma_z^2); stereo uses RMS of both optical eyes in the same input reference.',
                      averaging='Per-eye arithmetic translation mean and SO(3) rotation mean from verified per-round solutions.')
    return result
