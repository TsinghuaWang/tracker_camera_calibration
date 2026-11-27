#!/usr/bin/env python3
"""Config-driven multi-camera static hand-eye workflow, referenced to a station per sample."""
import argparse
from collections import Counter
import copy
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
LEGACY = PROJECT / 'scripts/legacy_c1'
sys.path.insert(0, str(LEGACY))
os.environ.setdefault('MPLCONFIGDIR', str(PROJECT / '.cache/matplotlib'))
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import calibrate_handeye_19 as math
import calibrate_handeye_station as controls
import extract_static_keyframes as extract
import plot_tracker_station_trajectories as station
from portable_workers import open_video, parse_workers, run_rounds


def load(path):
    from portable_paths import rebase
    return rebase(json.loads(Path(path).read_text(encoding='utf-8')))


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def path(value):
    p = Path(value).expanduser()
    return p if p.is_absolute() else PROJECT / p


def analysis_batches():
    """Current catalog, with read-only fallback to the original rerun manifest."""
    current = PROJECT / 'configs/analysis_batches.json'
    archive = PROJECT / 'docs/archive/migrations/2026-11-17-unified-rerun/batches.json'
    file = current if current.is_file() else archive
    if not file.is_file():
        raise ValueError('No saved batch catalog. Supply a generated pipeline with --config.')
    return load(file)['batches']


def write_csv(file, rows):
    if not rows: return
    with file.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def require(condition, message):
    if not condition: raise ValueError(message)


def allow_missing(cfg):
    return cfg.get('invalid_keyframe_policy', 'stop') == 'solve_valid_and_record_missing'


def read_configuration(file, run_override=None, output_override=None, *, allow_unresolved_keyframes=False):
    cfg = load(file)
    require(cfg.get('schema_version') == 1, 'Unsupported pipeline config schema_version')
    for key in ['camera_id', 'camera_serial', 'tracker_serial', 'reference_station']:
        require(isinstance(cfg.get(key), str) and cfg[key] and not cfg[key].startswith('__'), f'Fill in {key} in the config')
    require(cfg['camera_id'] not in ('.', '..') and '/' not in cfg['camera_id'], 'camera_id must be one directory name')
    require(cfg.get('reference_mode') == 'per_sample_station', 'This workflow requires per_sample_station reference mode')
    require(cfg.get('tracking_result_required') in (None,200), 'tracking_result_required must be omitted or 200 (Running_OK)')
    cfg['_config_file'] = str(file.resolve())
    cfg['_subdir'] = cfg.get('camera_subdirectory', cfg['camera_id'])
    require(cfg['_subdir'] in ('', cfg['camera_id']), 'camera_subdirectory must be empty or match camera_id')
    cfg['_paths'] = {key: path(value) for key, value in cfg['paths'].items()}
    if output_override: cfg['_paths']['handeye_directory'] = path(output_override)
    cfg['_board'] = load(path(cfg['board_config_file']))
    cfg['_camera_defaults'] = load(path(cfg['camera_pose_defaults_file']))
    if cfg.get('pipeline_type')=='ego_stereo_eye' and cfg.get('camera_pose_estimation_override'):
        cfg['_camera_defaults']['pose_estimation']=copy.deepcopy(cfg['camera_pose_estimation_override'])
    intr_all = load(cfg['_paths']['intrinsics_file'])
    require(cfg['camera_serial'] in intr_all, f"Intrinsics do not contain serial {cfg['camera_serial']}")
    cfg['_intrinsics'] = intr_all[cfg['camera_serial']]
    intr = cfg['_intrinsics']; K = np.array(intr['camera_matrix']); D = np.array(intr['dist_coeffs'])
    require(intr['distortion_model'] == 'opencv_fisheye', 'Currently only OpenCV fisheye intrinsics are supported; do not substitute pinhole coefficients')
    require(K.shape == (3, 3) and D.size == 4 and np.isfinite(K).all() and np.isfinite(D).all(), 'Invalid intrinsics shape or numbers')
    require(K[0, 0] > 0 and K[1, 1] > 0 and np.allclose(K[2], [0, 0, 1]), 'Invalid intrinsic camera matrix')
    b = cfg['_board']
    require(b['dictionary'] == 'DICT_APRILTAG_36h11' and b['rows'] == b['columns'] == 6,
            'Motion synchronization currently supports the verified 6x6 AprilTag36h11 grid; other boards need an adapter')
    require(b['pitch_mm'] == b['marker_outer_black_edge_mm'] + b['gap_between_outer_black_edges_mm'], 'Inconsistent board pitch')
    raw = cfg['_paths']['raw_camera_directory']
    require(raw.is_dir(), f'Raw camera directory is not available: {raw}')
    runs = sorted([p for p in raw.iterdir() if p.is_dir() and (p / 'job.json').is_file()], key=lambda p: p.name)
    selection = run_override if run_override is not None else cfg.get('runs', 'all')
    if selection != 'all':
        wanted = selection.split(',') if isinstance(selection, str) else selection
        require(wanted and len(wanted) == len(set(wanted)), 'Run selection is empty or duplicated')
        missing = set(wanted) - {p.name for p in runs}
        require(not missing, f'Run directories not found: {sorted(missing)}')
        runs = [p for p in runs if p.name in wanted]
    require(bool(runs), f'No run directories containing job.json: {raw}')
    if cfg.get('round_selection_file') and not allow_unresolved_keyframes:
        from ego_round_selection import validate_selection

        roster = load(path(cfg['round_selection_file']))
        requested = cfg['runs']
        retained = validate_selection(roster, requested, minimum_runs=min(2, len(requested)))
        require(bool(set(retained) & {r.name for r in runs}), 'No selected GoPro rounds are available.')
        runs = [r for r in runs if r.name in retained]
        cfg['runs'] = [r.name for r in runs]
        cfg['robot_sources'] = {r: value for r, value in cfg.get('robot_sources', {}).items() if r in retained}
        cfg['_round_selection'] = roster
    cfg['_runs'] = runs
    if cfg['expected_keyframes'] is None and cfg.get('keyframe_count_file'):
        inventory = path(cfg['keyframe_count_file'])
        if inventory.is_file():
            record = load(inventory)
            if record.get('status') == 'passed':
                counts = record['detected_by_run']
                expected = record['keyframes_per_run']
                subset = cfg.get('_round_selection', {}).get('used_run_ids', [r.name for r in runs])
                if allow_unresolved_keyframes and cfg.get('round_selection_file'):
                    subset = record.get('used_run_ids', [])
                require(bool(subset) and all(counts.get(r) == expected for r in subset),
                        'GoPro keyframe count evidence does not match the configured rounds.')
                cfg['expected_keyframes'] = expected
        require(cfg['expected_keyframes'] is not None or allow_unresolved_keyframes,
                'GoPro keyframe count has not been determined; start the reviewed batch first.')
    if not (allow_unresolved_keyframes and cfg.get('keyframe_count_file') and cfg['expected_keyframes'] is None):
        require(type(cfg['expected_keyframes']) is int and cfg['expected_keyframes'] >= 4,
                'At least 4 keyframes are needed for the solve and leave-one-out diagnostics')
    # Outputs must not overlap each other or raw inputs.
    dirs = [cfg['_paths'][key].resolve() for key in ['keyframes_directory', 'camera_poses_directory', 'station_poses_directory', 'handeye_directory']]
    for i, a in enumerate(dirs):
        require(a != raw.resolve() and not a.is_relative_to(raw.resolve()) and not raw.resolve().is_relative_to(a), 'Output overlaps raw input')
        for other in dirs[:i]: require(a != other and not a.is_relative_to(other) and not other.is_relative_to(a), 'Stage output directories overlap')
    return cfg


def preflight(cfg):
    checks = []
    for run in cfg['_runs']:
        job = load(run / 'job.json')
        require(cfg['camera_serial'] in [x.get('serial') for x in job['cameras'].values()], f'{run.name}: camera serial mismatch')
        require(job['tracker']['serial'] == cfg['tracker_serial'], f'{run.name}: tracker serial mismatch')
        videos = list(run.glob('video/*/*.MP4'))
        require(len(videos) == 1, f'{run.name}: expected one exported MP4 for this camera; found {len(videos)}')
        require((run / 'tracker/metadata.json').is_file() and (run / 'tracker/poses.jsonl').is_file(), f'{run.name}: missing tracker files')
        require((run / 'export.json').is_file(), f'{run.name}: missing export.json')
        b = cfg['_board']; jb = job['board']
        require(jb['rows'] == b['rows'] and jb['columns'] == b['columns'] and np.isclose(jb['marker_mm'], b['marker_outer_black_edge_mm'])
                and np.isclose(jb['spacing_mm'], b['gap_between_outer_black_edges_mm']), f'{run.name}: board parameters differ from the config')
        cap = cv2.VideoCapture(str(videos[0]))
        size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        cap.release()
        require(size == cfg['_intrinsics']['image_size'], f'{run.name}: video resolution {size} does not match intrinsics')
        common = False
        with (run / 'tracker/poses.jsonl').open() as f:
            for line in f:
                devices = json.loads(line)['devices']
                g = devices.get(cfg['tracker_serial'], {}).get('raw')
                s = devices.get(cfg['reference_station'], {}).get('raw')
                if station.usable(g,cfg.get('tracking_result_required')) and station.usable(s,cfg.get('tracking_result_required')): common = True; break
        require(common, f"{run.name}: no common valid tracker and station {cfg['reference_station']} raw poses; no automatic fallback")
        checks.append(dict(run=run.name, camera_serial=cfg['camera_serial'], station_available=True, video_size=size))
    print(json.dumps(dict(status='ready', camera_id=cfg['camera_id'], reference_station=cfg['reference_station'],
                          run_count=len(checks), runs=[r['run'] for r in checks]), ensure_ascii=False), flush=True)
    return checks


def scan_gopro_runs(cfg, workers=None, *, report_progress=None):
    out = cfg['_paths']['keyframes_directory']
    cv2.setNumThreads(1)

    def scan(run, update):
        update(0, f'第 {run.name} 轮，扫描视频')
        print('SCAN', *extract.scan_video(run, out, intrinsics=cfg['_intrinsics'],
                                         marker_border_bits=cfg['_board']['marker_border_bits'],
                                         open_capture=open_video, scan_hz=cfg.get('extraction', {}).get('scan_hz', 10)), flush=True)
        update(.5, f'第 {run.name} 轮，检测场景运动')
        print('SCENE', *extract.scan_scene_motion(run, out, open_capture=open_video), flush=True)
        update(1, f'第 {run.name} 轮，视频扫描完成')

    run_rounds(cfg['_runs'], workers, 'gopro', scan, report_progress=report_progress)


def static_detection_options(cfg):
    from calibration_options import TIMING_DEFAULTS

    return {key: cfg['extraction'].get(key, TIMING_DEFAULTS[key])
            for key in ('static_flow_threshold_px_s', 'minimum_static_duration_seconds')}


def infer_gopro_keyframe_count(cfg):
    """Use the existing GoPro scan and synchronization gates to count the interior holds."""
    out = cfg['_paths']['keyframes_directory']
    detected, correlations = {}, {}
    minimum = cfg['extraction']['minimum_sync_correlation']
    for run in cfg['_runs']:
        _, _, sync, _, plateaus = extract.inspect(
            run, out, tracker_serial=cfg['tracker_serial'],
            required_tracking_result=cfg.get('tracking_result_required'), **static_detection_options(cfg))
        detected[run.name] = len(plateaus) - 2
        correlation = float(sync['correlation'])
        correlations[run.name] = correlation if np.isfinite(correlation) else None
        print(f'GOPRO HOLDS {run.name}: {detected[run.name]} interior; sync {correlation:.6f}', flush=True)
    if cfg.get('round_selection_file'):
        accepted = [r for r in detected if detected[r] >= 4 and correlations[r] is not None
                    and correlations[r] >= minimum]
        expected = cfg['expected_keyframes']
        if expected is None and accepted:
            count, frequency = Counter(detected[r] for r in accepted).most_common(1)[0]
            if 2 * frequency > len(accepted):
                expected = count
        retained = [r for r in accepted if detected[r] == expected]
        skipped = []
        for run in detected:
            if run in retained:
                continue
            reason = (f'时间同步未通过，相关值 {correlations[run]}，门限 {minimum}'
                      if correlations[run] is None or correlations[run] < minimum else
                      f'中途停留数 {detected[run]}，预期 {expected}' if expected is not None else
                      f'中途停留数 {detected[run]}，无法确定一致且至少四个的姿态序列')
            print(f'SKIP RUN {run} [静止段与同步] {reason}', flush=True)
            skipped.append(dict(run=run, stage='静止段与同步', reason=reason,
                                detected_keyframes=detected[run], correlation=correlations[run]))
        valid = len(retained) >= min(2, len(detected))
        save(path(cfg['round_selection_file']),
             dict(status='selected' if valid else 'insufficient_rounds', requested_run_ids=list(detected),
                  used_run_ids=retained, skipped_runs=skipped))
        save(path(cfg['keyframe_count_file']), dict(status='passed' if valid else 'failed',
             keyframes_per_run=expected, detected_by_run=detected, used_run_ids=retained,
             synchronization_correlation=correlations, minimum_sync_correlation=minimum))
        require(valid, f'GoPro has too few comparable rounds; check {cfg["round_selection_file"]}')
        return
    counts = set(detected.values())
    valid = len(counts) == 1 and min(counts) >= 4
    synchronized = all(value is not None and value >= minimum for value in correlations.values())
    save(path(cfg['keyframe_count_file']), dict(status='passed' if valid and synchronized else 'failed',
         keyframes_per_run=next(iter(counts)) if valid and synchronized else None,
         detected_by_run=detected, synchronization_correlation=correlations, minimum_sync_correlation=minimum))
    require(synchronized, f'GoPro video/Tracker sync below {minimum}: {correlations}')
    require(valid, f'GoPro rounds need the same number of interior holds, at least four: {detected}')


def extract_stage(cfg, *, scan=True, workers=None):
    out = cfg['_paths']['keyframes_directory']; out.mkdir(parents=True, exist_ok=True)
    if scan:
        scan_gopro_runs(cfg, workers)
    for run in cfg['_runs']:
        m = extract.extract_run(run, out, 'interior', camera_id=cfg['camera_id'], expected_keyframes=cfg['expected_keyframes'],
                                minimum_sync_correlation=cfg['extraction']['minimum_sync_correlation'], marker_border_bits=cfg['_board']['marker_border_bits'],
                                tracker_serial=cfg['tracker_serial'], camera_subdirectory=cfg['_subdir'], required_tracking_result=cfg.get('tracking_result_required'),
                                tracker_mean_half_window_seconds=cfg['extraction'].get('tracker_mean_half_window_seconds', .25),
                                **static_detection_options(cfg))
        require(len(m['keyframes']) == cfg['expected_keyframes'] and (allow_missing(cfg) or all(r['tracker_pose'] is not None for r in m['keyframes'])),
                f'{run.name}: not all extracted keyframes have valid tracker pairs')
        # The later camera stage checks image hashes; preserve them at extraction time.
        for row in m['keyframes'] + m['boundary_check']:
            row['image_sha256'] = sha(out / cfg['_subdir'] / run.name / row['image_file'])
            save(out / cfg['_subdir'] / run.name / row['pose_file'], row)
        save(out / cfg['_subdir'] / run.name / 'manifest.json', m)


def camera_stage(cfg):
    config = copy.deepcopy(cfg['_camera_defaults'])
    config.update(camera_id=cfg['camera_id'], camera_serial=cfg['camera_serial'], camera_subdirectory=cfg['_subdir'], board=cfg['_board'],
                  input_directory=str(cfg['_paths']['keyframes_directory']), output_directory=str(cfg['_paths']['camera_poses_directory']),
                  intrinsics_file=str(cfg['_paths']['intrinsics_file']))
    config['rectification']['output_size'] = cfg['_intrinsics']['image_size']
    file = cfg['_paths']['camera_poses_directory'] / '_inputs/camera_pose_config.json'; save(file, config)
    subprocess.run([sys.executable, str(LEGACY / 'estimate_camera_poses.py'), '--config', str(file),
                    '--runs', ','.join(p.name for p in cfg['_runs'])], cwd=PROJECT, check=True)
    for run in cfg['_runs']:
        poses = load(cfg['_paths']['camera_poses_directory'] / cfg['_subdir'] / run.name / 'camera_poses.json')['poses']
        primary = [p for p in poses if p['kind'] == 'keyframe']
        require(len(primary) == cfg['expected_keyframes'] and (allow_missing(cfg) or all(p['status'] == 'ok' for p in primary)), f'{run.name}: camera pose detection failed; inspect overlays before calibration')


def qualify_gopro_pairs(cfg):
    roster = cfg['_round_selection']
    retained = []
    diagnostics = []
    for run in cfg['_runs']:
        folder = cfg['_paths']['camera_poses_directory'] / cfg['_subdir'] / run.name
        poses = load(folder / 'camera_poses.json')['poses']
        paired = [r['keyframe'] for r in poses if r['kind'] == 'keyframe' and r['status'] == 'ok'
                  and r.get('tracker_pose') is not None]
        diagnostics.append(dict(run=run.name, paired_keyframes=paired))
        if len(paired) >= 4:
            retained.append(run.name)
            continue
        reason = f'相机 PnP 与 Tracker 中段配对有效关键帧 {len(paired)} 个，至少需要 4 个'
        print(f'SKIP RUN {run.name} [相机与 Tracker 配对] {reason}', flush=True)
        roster['skipped_runs'].append(dict(run=run.name, stage='相机与 Tracker 配对', reason=reason))
    enough = len(retained) >= min(2, len(roster['requested_run_ids']))
    roster.update(used_run_ids=retained, status='selected' if enough else 'insufficient_rounds')
    record = path(cfg['round_selection_file'])
    save(record.with_name('gopro_pairing_audit.json'), dict(round_selection=roster, runs=diagnostics))
    require(enough, f'GoPro has too few paired rounds; check {record.with_name("gopro_pairing_audit.json")}')
    save(record, roster)


def station_html(cfg, data, out):
    import plotly.graph_objects as go
    from plotly.colors import qualitative
    for open_only, name in [(False, 'tracker_trajectories_interactive.html'), (True, 'tracker_keyframes_open_interactive.html')]:
        fig = go.Figure()
        for i, d in enumerate(data):
            for tr in station.run_traces(d, qualitative.Dark24[i % len(qualitative.Dark24)], True, open_only): fig.add_trace(tr)
        fig.update_layout(title=f"{cfg['camera_id']} · {cfg['reference_station']} · " + ('关键位姿（不闭合）' if open_only else '完整 tracker 轨迹（含首尾）'),
                          scene=dict(aspectmode='data', xaxis_title='Station X (mm)', yaxis_title='Station Y (mm)', zaxis_title='Station Z (mm)'),
                          height=820, legend=dict(groupclick='togglegroup'))
        fig.write_html(out / name, include_plotlyjs=True, config=dict(scrollZoom=True, displaylogo=False))


def station_stage(cfg):
    out = cfg['_paths']['station_poses_directory']; out.mkdir(parents=True, exist_ok=True)
    station.KEYS = cfg['_paths']['keyframes_directory'] / cfg['_subdir']
    data = []; summaries = []
    for run in cfg['_runs']:
        d = station.convert_run(run, cfg['reference_station'], tracker_serial=cfg['tracker_serial'], expected_keyframes=cfg['expected_keyframes'], required_tracking_result=cfg.get('tracking_result_required'))
        if cfg.get('tracking_result_required') is not None:d['info']['tracking_result_required']=cfg['tracking_result_required']
        require(len(d['keys']) == cfg['expected_keyframes'] and (allow_missing(cfg) or all(k['status'] == 'ok' for k in d['keys'])), f'{run.name}: a keyframe has no common valid station/tracker samples')
        dest = out / cfg['_subdir'] / run.name; dest.mkdir(parents=True, exist_ok=True)
        station.plots(d, dest)
        np.savez_compressed(dest / 'trajectory.npz', T_station_tracker=d['T'], valid=d['valid'], time_relative_s=d['t'],
                            sample_index=d['idx'], capture_monotonic_ns=d['ns'])
        save(dest / 'keyframes.json', d['keys']); save(dest / 'start_end.json', d['boundaries']); save(dest / 'metadata.json', d['info'])
        with (dest / 'trajectory.csv').open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['sample_index', 'capture_monotonic_ns', 'capture_unix_ns', 'time_relative_s', 'tracker_valid', 'station_valid', 'relative_pose_valid',
                        'x_station_mm', 'y_station_mm', 'z_station_mm', 'qx', 'qy', 'qz', 'qw'] + [f'T_station_tracker_{i}{j}' for i in range(4) for j in range(4)])
            for i, row in enumerate(d['records']):
                w.writerow([row['sample_index'], row['capture_monotonic_ns'], row['capture_unix_ns'], d['t'][i], bool(d['tracker_valid'][i]),
                            bool(d['station_valid'][i]), bool(d['valid'][i]), *d['p'][i], *d['q'][i], *d['T'][i].ravel()])
        summaries.append(d['info']); del d['records']; data.append(d)
        print(f"STATION {cfg['camera_id']}/{run.name}: {d['valid'].sum()} common samples", flush=True)
    station_html(cfg, data, out)
    save(out / 'summary.json', summaries)
    save(out / 'config.json', dict(camera_id=cfg['camera_id'], reference_station=cfg['reference_station'], tracker_serial=cfg['tracker_serial'],
                                  reference_mode=cfg['reference_mode'], transform='H(t) = inverse(T_raw_station(t)) @ T_raw_tracker(t)',
                                  window_mean='Transform every common-valid sample, then average translation and SO(3) rotation', source_config=cfg['_config_file']))
    save(out / 'verification.json', dict(**station.verification(), run_count=len(data), all_keyframe_windows_valid=all(k['status']=='ok' for d in data for k in d['keys']),
        missing_keyframes={d['run']:[k['keyframe'] for k in d['keys'] if k['status']!='ok'] for d in data}))
    from add_tracker_keyframe_axes import apply_station_views
    apply_station_views(cfg,out)


def diagnostic(fn):
    try: return fn()
    except (ValueError, np.linalg.LinAlgError, cv2.error) as e: return dict(status='failed', reason=str(e))


def repeatability(T, labels):
    if len(T) > 1: return math.stats(T, labels)
    return dict(run_count=1, runs=labels, T_mean=T[0].tolist(), position_rms_about_mean_mm=0., rotation_rms_about_mean_deg=0.,
                note='Only one calibration: zero deviation from itself does not estimate repeatability', pairs=[])


def calibrate_stage(cfg):
    out = cfg['_paths']['handeye_directory']; out.mkdir(parents=True, exist_ok=True)
    cp = cfg['_paths']['camera_poses_directory']; sp = cfg['_paths']['station_poses_directory']; cid = cfg['camera_id']
    resolved_camera = load(cp / 'config.json')
    require(resolved_camera['camera_serial'] == cfg['camera_serial'] and resolved_camera.get('camera_id', 'C1') == cid, 'Camera pose output belongs to a different camera')
    resolved_intr = resolved_camera['resolved_original_intrinsics']
    require(np.allclose(resolved_intr['camera_matrix'], cfg['_intrinsics']['camera_matrix']) and
            np.allclose(resolved_intr['dist_coeffs'], cfg['_intrinsics']['dist_coeffs']) and resolved_intr['image_size'] == cfg['_intrinsics']['image_size'],
            'Current intrinsics differ from those used for camera poses; rerun the camera stage')
    require(resolved_camera['board'] == cfg['_board'], 'Board config differs from the one used to estimate camera poses')
    results = []; audit = []; sources = {}
    for run in cfg['_runs']:
        camera_file = cp / cfg['_subdir'] / run.name / 'camera_poses.json'; key_file = sp / cfg['_subdir'] / run.name / 'keyframes.json'; meta_file = sp / cfg['_subdir'] / run.name / 'metadata.json'
        camera = [p for p in load(camera_file)['poses'] if p['kind'] == 'keyframe']; keys = load(key_file); meta = load(meta_file)
        n = cfg['expected_keyframes']
        require([p['keyframe'] for p in camera] == [k['keyframe'] for k in keys] == list(range(1, n + 1)), f'{run.name}: frame numbers do not match')
        require(all(k['reference_station'] == cfg['reference_station'] for k in keys) and meta['tracker_serial'] == cfg['tracker_serial'], f'{run.name}: station or tracker identity mismatch')
        quality=[]
        for p,k in zip(camera,keys):
            reasons=[]
            if p['status']!='ok':reasons.append('camera_pose:'+p['status'])
            if k['status']!='ok':reasons.append('tracker_station_pose:'+k['status'])
            quality.append(dict(keyframe=p['keyframe'],used=not reasons,reasons=reasons))
        dest=out/cfg['_subdir']/run.name
        save(dest/'keyframe_quality.json',dict(requested_keyframes=n,frames=quality))
        require(allow_missing(cfg) or all(q['used'] for q in quality), f'{run.name}: failed input pose')
        selected=[i for i,q in enumerate(quality) if q['used']];used_numbers=[quality[i]['keyframe'] for i in selected]
        require(len(selected)>=4,f'{run.name}: fewer than four valid camera/tracker/station pairs')
        all_camera,all_keys=camera,keys;camera=[camera[i] for i in selected];keys=[keys[i] for i in selected]
        raw_source = run / 'tracker/poses.jsonl'
        require(sha(raw_source) == meta['source_sha256'], f'{run.name}: raw source changed since station conversion')
        H = np.array([math.proper_pose(k['T_station_tracker']) for k in keys]); C = np.array([math.proper_pose(p['T_camera_board']) for p in camera])
        with np.load(sp / cfg['_subdir'] / run.name / 'trajectory.npz') as z:
            G, nearest, samples = controls.raw_joint_means(camera, keys, z, raw_source, cfg['tracker_serial'])
        X, conditioning = math.solve(H, C)
        park = math.cv_solution(H, C, cv2.CALIB_HAND_EYE_PARK)
        require(np.allclose(X, park, atol=1e-8), f'{run.name}: independent OpenCV Park cross-check failed')
        raw_X, _ = math.solve(G, C)
        S0 = math.proper_pose(meta['station_diagnostics']['first_T_raw_station'])
        frozen_X, _ = math.solve(math.inverse(S0) @ G, C)
        require(np.allclose(raw_X, frozen_X, atol=1e-8), f'{run.name}: frozen-reference invariance failed')
        closure = controls.named_closure(H, C, X)
        closure['keyframe_numbers']=used_numbers
        residuals=math.pair_residuals(H,C,X)
        for pair in residuals['pairs']:
            pair['keyframe_i']=used_numbers[pair['keyframe_i']-1];pair['keyframe_j']=used_numbers[pair['keyframe_j']-1]
        loo=diagnostic(lambda:math.leave_one_out(H,C))
        for item in loo.get('per_keyframe',[]):item['held_out_keyframe']=used_numbers[item['held_out_keyframe']-1]
        row = dict(run=run.name, camera_id=cid, camera_serial=cfg['camera_serial'], tracker_serial=cfg['tracker_serial'], reference_station=cfg['reference_station'],
                   T_tracker_camera=X.tolist(), T_camera_tracker=math.inverse(X).tolist(), translation_unit='m',
                   camera_origin_in_tracker_mm=(X[:3, 3] * 1000).tolist(), quaternion_tracker_camera_xyzw=Rotation.from_matrix(X[:3, :3]).as_quat().tolist(),
                   requested_keyframe_count=n,used_keyframe_count=len(used_numbers),used_keyframe_numbers=used_numbers,
                   missing_keyframe_numbers=[q['keyframe'] for q in quality if not q['used']],keyframe_quality=quality,
                   primary_motion_pairs=len(used_numbers)*(len(used_numbers)-1)//2, conditioning=conditioning, stationary_board_closure=closure,
                   AX_XB_residuals=residuals, leave_one_keyframe_out=loo,
                   sensitivity=dict(adjacent_pairs=diagnostic(lambda: math.difference(X, math.solve(H, C, 'adjacent')[0])),
                                    nearest_single_tracker_sample=diagnostic(lambda: math.difference(X, math.solve(nearest, C)[0]))),
                   matched_sample_controls=dict(raw_same_common_samples_T_tracker_camera=raw_X.tolist(), frozen_reference_T_tracker_camera=frozen_X.tolist(),
                                                frozen_vs_raw_same_samples=math.difference(raw_X, frozen_X)),
                   pass_reference_20mm_3deg=bool(math.passes(closure, cfg['quality_annotation'])),
                   pass_strict_reference_10mm_1deg=bool(math.passes(closure, cfg['strict_reference_subset'])))
        dest = out / cfg['_subdir'] / run.name
        if cfg.get('tracking_result_required') is not None:row['tracking_result_required']=cfg['tracking_result_required']
        save(dest / 'extrinsics.json', row)
        save(dest / 'input_poses.json', dict(H_station_tracker_m=H.tolist(), C_camera_board_m=C.tolist(), G_raw_tracker_same_common_samples_m=G.tolist(),
                                            keyframe_numbers=used_numbers, requested_keyframe_numbers=list(range(1,n+1)), samples=samples, camera_source_file=str(camera_file), station_keyframes_file=str(key_file)))
        results.append(row); audit.append(dict(run=run.name, opencv_park=math.difference(X, park), frozen_reference=math.difference(raw_X, frozen_X)))
        for f in [camera_file, key_file, meta_file, raw_source, sp / cfg['_subdir'] / run.name / 'trajectory.npz']: sources[str(f)] = sha(f)
        print(f"CALIBRATE {cid}/{run.name}: used {len(used_numbers)}/{n}, missing {row['missing_keyframe_numbers']}; P95={closure['translation_p95_mm']:.3f} mm / {closure['rotation_p95_deg']:.3f} deg", flush=True)
    T = np.array([r['T_tracker_camera'] for r in results]); labels = [r['run'] for r in results]
    stats = dict(tracker_fixed_all_runs=repeatability(T, labels), camera_fixed_all_runs=repeatability(np.array([math.inverse(t) for t in T]), labels),
                 quality_flags_do_not_remove_runs=True, groups={})
    for group in cfg.get('analysis_groups', []):
        if set(group['runs']).issubset(labels):
            mask = [i for i, r in enumerate(labels) if r in group['runs']]
            stats['groups'][group['name']] = repeatability(T[mask], [labels[i] for i in mask])
    save(out / 'extrinsics_all_runs.json', dict(camera_id=cid, reference_station=cfg['reference_station'], results=results))
    save(out / 'repeatability_pipeline.json', stats)
    flat = []
    for r in results:
        c = r['stationary_board_closure']; t = r['camera_origin_in_tracker_mm']
        flat.append(dict(run=r['run'], camera_id=cid, tx_mm=t[0], ty_mm=t[1], tz_mm=t[2],
                         **dict(zip(['qx', 'qy', 'qz', 'qw'], r['quaternion_tracker_camera_xyzw'])),
                         used_keyframes=r['used_keyframe_count'],missing_keyframes=';'.join(map(str,r['missing_keyframe_numbers'])),
                         closure_translation_p95_mm=c['translation_p95_mm'], closure_rotation_p95_deg=c['rotation_p95_deg']))
    write_csv(out / 'extrinsics_pipeline.csv', flat)
    for f in [Path(cfg['_config_file']), path(cfg['board_config_file']), path(cfg['camera_pose_defaults_file']), cfg['_paths']['intrinsics_file']]: sources[str(f)] = sha(f)
    save(out / 'verification_pipeline.json', dict(synthetic=math.synthetic_checks(), real_data=audit, source_files_sha256=sources,
                                                run_count=len(results), requested_keyframe_count=len(results)*cfg['expected_keyframes'],
                                                used_keyframe_count=sum(r['used_keyframe_count'] for r in results),
                                                missing_keyframes={r['run']:r['missing_keyframe_numbers'] for r in results}))
    recorded = {k: v for k, v in cfg.items() if not k.startswith('_')}
    recorded['resolved_paths'] = {k: str(v) for k, v in cfg['_paths'].items()}
    recorded['resolved_run_ids'] = labels
    recorded['software'] = dict(python=sys.version, numpy=np.__version__, opencv=cv2.__version__)
    recorded['source_scripts_sha256'] = {str(p.relative_to(PROJECT)): sha(p) for p in [Path(__file__), LEGACY / 'calibrate_handeye_19.py', LEGACY / 'calibrate_handeye_station.py', LEGACY / 'plot_tracker_station_trajectories.py', LEGACY / 'extract_static_keyframes.py', LEGACY / 'estimate_camera_poses.py']}
    save(out / 'pipeline_config_resolved.json', recorded)


def interactive(rows, out, filename, title, inverse=False):
    import plotly.graph_objects as go
    from plotly.colors import qualitative
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode='markers+text', text=['固定坐标原点'], name='显示固定原点', visible='legendonly', marker=dict(size=5, color='#222')))
    for i, r in enumerate(rows):
        T = np.array(r['T_camera_tracker'] if inverse else r['T_tracker_camera']); p = T[:3, 3] * 1000; color = qualitative.Dark24[i % 24]
        fig.add_trace(go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode='markers+text', text=[r['run']], name=f"第 {r['run']} 轮", legendgroup=r['run'],
                                  marker=dict(size=5, color=color), hovertemplate=f"轮次 {r['run']}<br>X={p[0]:.4f} mm<br>Y={p[1]:.4f} mm<br>Z={p[2]:.4f} mm<extra></extra>"))
        xx=[]; yy=[]; zz=[]; tt=[]
        for k in range(3):
            e=p+T[:3,k]*.7;xx.extend([p[0],e[0],None]);yy.extend([p[1],e[1],None]);zz.extend([p[2],e[2],None]);tt.extend(['','XYZ'[k],None])
        fig.add_trace(go.Scatter3d(x=xx,y=yy,z=zz,text=tt,mode='lines+text',line=dict(color=color,width=3),legendgroup=r['run'],showlegend=False,hoverinfo='skip'))
    fig.update_layout(title=title,scene=dict(aspectmode='data',xaxis_title='X (mm)',yaxis_title='Y (mm)',zaxis_title='Z (mm)'),height=800,legend=dict(groupclick='togglegroup'))
    fig.write_html(out/filename,include_plotlyjs=True,config=dict(displaylogo=False,scrollZoom=True))


def report_stage(cfg):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    out=cfg['_paths']['handeye_directory']; rows=load(out/'extrinsics_all_runs.json')['results'];cid=cfg['camera_id']
    require(all(r['camera_id']==cid and r['reference_station']==cfg['reference_station'] for r in rows),'Result identity does not match this report config')
    rep=load(out/'repeatability_pipeline.json'); s=rep['tracker_fixed_all_runs']; labels=[r['run'] for r in rows]
    interactive(rows,out,'tracker_fixed_pipeline.html',f'{cid} · 固定 tracker：{len(rows)} 轮相机外参')
    interactive(rows,out,'camera_fixed_pipeline.html',f'{cid} · 固定 camera：{len(rows)} 轮 tracker 外参',inverse=True)
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True);x=np.arange(len(rows));T=np.array([r['T_tracker_camera'] for r in rows]);mean=np.array(s['T_mean'])
    for k,col in enumerate(['#b84c42','#39814e','#4476aa']):axes[0,0].plot(x,(T[:,k,3]-mean[k,3])*1000,'-o',ms=3,label='XYZ'[k],c=col)
    angles=(Rotation.from_matrix(mean[:3,:3]).inv()*Rotation.from_matrix(T[:,:3,:3])).magnitude()*180/np.pi
    axes[0,0].set(title='Translation relative to mean',ylabel='mm');axes[0,0].legend()
    axes[0,1].bar(x,angles,color='#267d9c');axes[0,1].set(title='Rotation angle to mean',ylabel='deg')
    for ax,key,title,unit in [(axes[1,0],'translation_p95_mm','Board closure translation P95','mm'),(axes[1,1],'rotation_p95_deg','Board closure rotation P95','deg')]:
        ax.bar(x,[r['stationary_board_closure'][key] for r in rows],color='#267d9c');ax.set(title=title,ylabel=unit)
    for ax in axes.ravel():ax.set_xticks(x,labels,rotation=45 if len(rows)>20 else 0);ax.set_xlabel('Calibration run');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle(f"{cid} | station {cfg['reference_station']} | all {len(rows)} runs retained")
    fig.savefig(out/'fluctuations_pipeline.png',dpi=180,bbox_inches='tight');fig.savefig(out/'fluctuations_pipeline.svg',bbox_inches='tight');plt.close(fig)
    for group in cfg.get('analysis_groups',[]):
        if group['name'] in rep['groups']:
            dest=out/group['name'];dest.mkdir(exist_ok=True)
            selected=[r for r in rows if r['run'] in group['runs']]
            interactive(selected,dest,'tracker_fixed_pipeline.html',f"{cid} · {group['name']} · 全部 {len(selected)} 轮")
            save(dest/'statistics_pipeline.json',rep['groups'][group['name']])
    table=['| 轮次 | 有效/原定帧数 | 未配对帧 | tX/mm | tY/mm | tZ/mm | 板闭合平移 P95/mm | 板闭合旋转 P95/° |','|---|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        t=r['camera_origin_in_tracker_mm'];c=r['stationary_board_closure']
        table.append(f"| {r['run']} | {r.get('used_keyframe_count',cfg['expected_keyframes'])}/{cfg['expected_keyframes']} | {r.get('missing_keyframe_numbers',[])} | {t[0]:.4f} | {t[1]:.4f} | {t[2]:.4f} | {c['translation_p95_mm']:.4f} | {c['rotation_p95_deg']:.4f} |")
    text=f"""# {cid} 基站参考手眼标定

相机序列号 `{cfg['camera_serial']}`；tracker `{cfg['tracker_serial']}`；基站 `{cfg['reference_station']}`。
共 {len(rows)} 轮，每轮 {cfg['expected_keyframes']} 个关键帧。全部轮次保留，质量标记不删除数据。
保留全部原定帧记录；用户授权时只使用有效相机/tracker/基站配对求解，实际帧数、缺失编号和原因见表及每轮keyframe_quality.json，不使用失效矩阵或插值补位。

逐样本 `H(t)=inverse(T_raw_station(t)) @ T_raw_tracker(t)`，同一原始窗口内先变换共同有效样本再求平均。
`A_ij=inverse(H_j) @ H_i`；`B_ij=C_j @ inverse(C_i)`；Park 求解 `A_ij @ X = X @ B_ij`。
输出 `X=T_tracker_camera`，即相机→tracker。矩阵平移 m，表格 mm，四元数 xyzw。
板只在每轮关键帧内静止，不要求不同轮次板位姿相同；S/E 不参加标定。

位置 RMS={s['position_rms_about_mean_mm']:.6f} mm；旋转 RMS={s['rotation_rms_about_mean_deg']:.6f}°。
位置 RMS 为各轮相机原点到均值的三维距离 RMS（分母 N）；旋转 RMS 为各轮到 Rotation.mean() 平均旋转的最短角 RMS。
闭合 P95 是每轮各关键帧 `H_i @ X @ C_i` 相对该轮平均板位姿的误差 95% 分位数。
这些指标描述重复性与内部一致性，绝对精度需外部真值。若只有一轮，零自偏离不能估计重复性。

{chr(10).join(table)}

[交互式空间图](tracker_fixed_pipeline.html) · [全部矩阵](extrinsics_all_runs.json) · [外参表格](extrinsics_pipeline.csv)

![波动与闭合](fluctuations_pipeline.png)

流程与数据要求见项目 `docs/Tracker-GoPro手眼标定pipeline.md`。
`pipeline_config_resolved.json` 记录实际路径、轮次、软件版本和代码哈希；`verification_pipeline.json` 记录源文件哈希、OpenCV Park 和冻结基站对照。
"""
    (out/'流程重算结果.md').write_text(text,encoding='utf-8')
    items=[('tracker_fixed_pipeline.html','固定 tracker：相机坐标系'),('camera_fixed_pipeline.html','固定 camera：tracker 坐标系'),('extrinsics_all_runs.json','完整外参矩阵'),('extrinsics_pipeline.csv','外参表格'),('流程重算结果.md','计算记录')]
    links=' · '.join(f'<a href="{html.escape(f)}">{html.escape(label)}</a>' for f,label in items)
    page=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{html.escape(cid)} 基站参考标定</title><style>body{{font:16px/1.7 system-ui;max-width:1200px;margin:40px auto;padding:0 20px;color:#234}}img{{width:100%}}a{{color:#16728d}}</style><h1>{html.escape(cid)} · 基站参考手眼标定</h1><p>{html.escape(cfg["reference_station"])} · 共 {len(rows)} 轮 · 位置 RMS {s["position_rms_about_mean_mm"]:.4f} mm · 旋转 RMS {s["rotation_rms_about_mean_deg"]:.4f}°</p><nav>{links}</nav><p>全部轮次保留。矩阵平移 m，图表 mm。指标描述重复性与内部一致性。</p><img src="fluctuations_pipeline.png" alt="波动与闭合残差"></html>'
    (out/'index_pipeline.html').write_text(page,encoding='utf-8')
    from explain_html_reports import annotate_file
    for report_file in out.rglob('*.html'):annotate_file(report_file)
    print(f'REPORT {out / "index_pipeline.html"}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--stage',choices=['check','extract','camera','station','calibrate','report','all','robot','reviewed','world'],default='check')
    parser.add_argument('--runs',help='all, or exact comma-separated directory names such as 01,02,03')
    parser.add_argument('--calibration-output',help='Override hand-eye output only, e.g. for independent verification')
    parser.add_argument('--workers', type=parse_workers, help='Parallel recording workers.')
    args=parser.parse_args()
    try:
        entry=load(path(str(args.config)))
        if entry.get('pipeline_type') in ('ego_stereo','ego_stereo_eye'):
            require(not args.runs and not args.calibration_output,'Select Ego stereo runs/output in its parent batch config')
            require(args.stage in ('check','reviewed','all'),'Ego stereo supports check/reviewed/all through this entry; use its adapter for prepared-stage maintenance')
            source=path(entry['stereo_parent_config']) if entry.get('pipeline_type')=='ego_stereo_eye' else path(str(args.config))
            parent=load(source)
            dedicated=parent.get('ego_pipeline_version') in (1,2) and args.stage in ('reviewed','all')
            executable='ego_handeye_pipeline.py' if dedicated else 'run_ego_stereo_batch.py'
            stage='reviewed' if dedicated else args.stage
            command = [sys.executable, str(PROJECT/'scripts'/executable), '--config', str(source), '--stage', stage]
            if dedicated and args.workers is not None:
                command.extend(['--workers', str(args.workers)])
            subprocess.run(command, cwd=PROJECT, check=True)
            return 0
        if args.stage == 'reviewed':
            require(not args.runs and not args.calibration_output,'For reviewed reports select runs and output paths in the batch configuration')
            command = [sys.executable, str(PROJECT/'scripts/run_unified_batch.py'), '--config', str(path(str(args.config)))]
            if args.workers is not None:
                command.extend(['--workers', str(args.workers)])
            subprocess.run(command, cwd=PROJECT, check=True)
            return 0
        if args.stage == 'world':
            require(not args.runs and not args.calibration_output,'For native world controls select runs and output paths in the batch configuration')
            subprocess.run([sys.executable,str(PROJECT/'scripts/calibrate_handeye_world.py'),'--config',str(path(str(args.config)))],cwd=PROJECT,check=True)
            return 0
        if args.stage == 'robot':
            import calibrate_robot_tracker
            calibrate_robot_tracker.run(path(str(args.config)))
            return 0
        cfg=read_configuration(path(str(args.config)),args.runs,args.calibration_output,
                               allow_unresolved_keyframes=args.stage=='check')
        # Report generation can run from existing results without rescanning raw videos.
        if args.stage!='report':preflight(cfg)
        actions=dict(extract=lambda config: extract_stage(config, workers=args.workers),
                     camera=camera_stage, station=station_stage, calibrate=calibrate_stage, report=report_stage)
        for name in (list(actions) if args.stage=='all' else [args.stage]):
            if name in actions:actions[name](cfg)
    except (ValueError,KeyError,FileNotFoundError,AssertionError,subprocess.CalledProcessError) as e:
        print(f'ERROR: {e}',file=sys.stderr);return 2
    return 0


if __name__=='__main__':sys.exit(main())
