#!/usr/bin/env python3
"""Compare supplied stereo geometry for both XML-to-video-half assignments; no Tracker fitting."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import analyze_ego_stereo as e
from portable_workers import open_video


ASSIGNMENTS = {'cam0_video_left': (0, 1), 'cam0_video_right': (1, 0)}
MINIMUM_PAIRED_FRAMES = 5


def compare_assignments(c, recordings, static_segments=None, *, infer=False, progress=None):
    from ego_aprilgrid_detector import build_detector,configuration_for_eye
    from ego_camera_pose_quality import solve_pose_with_quality

    keys=sorted(c['eyes'],key=lambda eye:c['eyes'][eye]['xml_camera_index'])
    configurations=[configuration_for_eye(c,eye) for eye in keys]
    detectors=[build_detector(value) for value in configurations]
    options = [dict(value['_defaults'], board=c['_board']) for value in configurations]
    intr = [c['eyes'][key] for key in keys]
    K=[np.array(v['intrinsics']['camera_matrix'],float) for v in intr];D=[np.array(v['intrinsics']['dist_coeffs'],float) for v in intr]
    S=np.array(c['T_right_optical_left_optical'])
    if c['eyes']['left_optical']['xml_camera_index']==1:S=np.linalg.inv(S)
    rows = []
    matched = []
    for run, video in recordings:
        cap = open_video(video)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                raise ValueError(f'{run}: Cannot read video for stereo eye mapping: {video}')
            length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
            if static_segments is not None:
                records = next(r['records'] for r in static_segments if r['run'] == run)
                poses = [r for r in records if r['kind'] == 'keyframe']
                positions = np.linspace(0, len(poses)-1, 5).round().astype(int)
                targets = [poses[i]['video_time_seconds'] for i in positions]
            else:
                start = length * .15 if infer else max(15, length * .15)
                targets = np.linspace(start, length * .88, 14)
            count = 0
            seen = set()
            for target in targets:
                cap.set(cv2.CAP_PROP_POS_MSEC, float(target) * 1000)
                ok, frame = cap.read()
                if not ok:
                    continue
                frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                if infer and frame_index in seen:
                    continue
                seen.add(frame_index)
                midpoint = frame.shape[1] // 2
                images = (frame[:, :midpoint], frame[:, midpoint:])
                cases = {}
                for mapping, halves in ASSIGNMENTS.items():
                    poses = [solve_pose_with_quality(images[halves[i]], detectors[i], options[i], K[i], D[i])[0]
                             for i in (0, 1)]
                    case = dict(statuses=[p['status'] for p in poses], tag_counts=[p.get('detected_tag_count', 0) for p in poses])
                    if all(p['status'] == 'ok' for p in poses):
                        C0, C1 = [np.array(p['T_camera_board']) for p in poses]
                        predicted = S @ C0
                        case.update(board_origin_prediction_difference_mm=float(np.linalg.norm(predicted[:3, 3] - C1[:3, 3]) * 1000),
                                    rotation_difference_deg=float(np.rad2deg(Rotation.from_matrix(predicted[:3, :3].T @ C1[:3, :3]).magnitude())))
                    cases[mapping] = case
                both = all('board_origin_prediction_difference_mm' in case for case in cases.values())
                row = dict(run=run, frame_index=frame_index, actual_video_pts_seconds=cap.get(cv2.CAP_PROP_POS_MSEC) * .001,
                           both_assignments_valid=both, assignments=cases)
                rows.append(row)
                if both:
                    count += 1
                    matched.append(row)
                if static_segments is None and count == (3 if infer else 2):
                    break
        finally:
            cap.release()
        if progress:
            progress(run, count)
        if infer and len(matched) >= MINIMUM_PAIRED_FRAMES and preferred_assignment(summarize(matched)):
            break
    if len(matched) < MINIMUM_PAIRED_FRAMES:
        raise ValueError(f'Too few same-frame accepted pairs to distinguish stereo eye mapping ({len(matched)}/{MINIMUM_PAIRED_FRAMES}).')
    return rows, summarize(matched)


def summarize(matched):
    return {name: dict(paired_frames=len(matched),
                       median_board_origin_difference_mm=float(np.median([r['assignments'][name]['board_origin_prediction_difference_mm'] for r in matched])),
                       median_rotation_difference_deg=float(np.median([r['assignments'][name]['rotation_difference_deg'] for r in matched])))
            for name in ASSIGNMENTS}


def preferred_assignment(summary):
    errors = {name: row['median_board_origin_difference_mm'] for name, row in summary.items()}
    best, other = sorted(errors, key=errors.get)
    return best if errors[best] < errors[other] / 2 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--runs', help='Comma-separated eligible rounds for the comparison.')
    args = ap.parse_args()
    cv2.setNumThreads(1)
    c = e.load_config(args.config, restore_selection=args.runs is None)
    run_ids = args.runs.split(',') if args.runs else c['runs']
    if len(set(run_ids)) != len(run_ids) or not set(run_ids).issubset(c['runs']):
        raise ValueError('Eye mapping run list does not match the batch.')
    segments = c['_derived'] / 'static_segments.json'
    selected = e.read(segments)['runs'] if segments.exists() else None
    recordings = [(run, e.recording(c, run)[0]) for run in run_ids]
    rows, summary = compare_assignments(c, recordings, selected,
                                        progress=lambda run, count: print('EYE MAPPING', run, 'fair pairs', count, flush=True))
    out=c['_out']/'diagnostics/eye_mapping';out.mkdir(parents=True,exist_ok=True)
    e.save(out/'xml_eye_assignment_diagnostic.json',dict(trials=rows,same_frame_both_assignments_valid_subset=summary,definition='Both hypotheses use the adopted per-eye detector and unchanged 96-corner/geometric gates on identical source frames; independent PnP plus supplied stereo geometry, no Tracker/handeye fit.'))
    print('EYE ASSIGNMENT SUMMARY',summary,flush=True)
    best = preferred_assignment(summary)
    if best is None:
        raise ValueError('Ambiguous mapping; inspect before calibration')
    expected='cam0_video_'+next(v['video_half'] for v in c['eyes'].values() if v['xml_camera_index']==0)
    assert expected==best,'Configured eye assignment disagrees with independent stereo check'
    result=dict(status='passed', selected_assignment=best, configured_assignment_matches=True, summary=summary,
                run_ids=run_ids, intrinsics_file=c['intrinsics_source'], intrinsics_sha256=e.sha(e.ROOT/c['intrinsics_source']),
                configuration_sha256=e.sha(c['_config_path']), code_sha256=e.sha(__file__),
                paired_frame_count=summary[best]['paired_frames'], no_tracker_or_handeye_used=True)
    if c.get('eye_mapping_source'):
        result['mapping_source'] = c['eye_mapping_source']
    e.save(out/'eye_mapping_verification.json',result);print(result,flush=True)


if __name__=='__main__':main()
