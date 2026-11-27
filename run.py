#!/usr/bin/env python3
"""Portable, dataset-driven Tracker–GoPro / Tracker–Ego calibration launcher."""
import argparse
import copy
import hashlib
import html
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
from queue import Empty, Queue
import shutil
import subprocess
import sys
from threading import Thread
import time
from urllib.parse import quote
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(ROOT / '.cache/matplotlib')
os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONUTF8'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'scripts'))
from calibration_options import TIMING_DEFAULTS, sized_board, validated_options
REQUIRED = {'numpy': '1.26.4', 'scipy': '1.15.3', 'matplotlib': '3.10.9',
            'plotly': '7.1.0', 'opencv-contrib-python': '4.11.0.86'}
BOARD_CONFIG = 'configs/boards/aprilgrid_6x6_55mm.json'

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def save(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if not p.exists() or p.read_text(encoding='utf-8') != payload:
        tmp = p.with_suffix(p.suffix + '.tmp'); tmp.write_text(payload, encoding='utf-8'); tmp.replace(p)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def require(condition, message):
    if not condition: raise ValueError(message)

def calibration_board():
    file = ROOT / BOARD_CONFIG
    board = read(file)
    require(board['kind'] == 'aprilgrid' and board['dictionary'] == 'DICT_APRILTAG_36h11'
            and board['rows'] == board['columns'] == 6 and board['marker_border_bits'] == 2
            and board['tag_id_range_inclusive'] == [0, 35],
            f'Unsupported AprilGrid family, layout or border: {file}')
    size, gap = board['marker_outer_black_edge_mm'], board['gap_between_outer_black_edges_mm']
    pitch = board['pitch_mm']
    expected_extent = [size + (board[axis] - 1) * pitch for axis in ('columns', 'rows')]
    require(math.isclose(size, 55.) and math.isclose(gap, 16.5) and math.isclose(pitch, size + gap)
            and len(board['active_extent_mm']) == 2
            and all(math.isclose(a, b) for a, b in zip(board['active_extent_mm'], expected_extent)),
            f'Invalid calibration board geometry: {file}')
    return board

def verify_recorded_board(recorded, board, run, board_file=BOARD_CONFIG):
    require(recorded.get('kind', 'aprilgrid') == board['kind']
            and recorded['rows'] == board['rows'] and recorded['columns'] == board['columns']
            and math.isclose(recorded['marker_mm'], board['marker_outer_black_edge_mm'])
            and math.isclose(recorded['spacing_mm'], board['gap_between_outer_black_edges_mm']),
            f'{run}: recorded calibration board differs from {board_file}.')

def print_calibration_board(board, file):
    width, height = board['active_extent_mm']
    first_id, last_id = board['tag_id_range_inclusive']
    print(f'BOARD AprilGrid {board["dictionary"]} · {board["columns"]}×{board["rows"]}'
          f' · 标签 {board["marker_outer_black_edge_mm"]:g} mm · 间距 {board["gap_between_outer_black_edges_mm"]:g} mm'
          f' · 中心距 {board["pitch_mm"]:g} mm · 有效区 {width:g}×{height:g} mm'
          f' · ID {first_id}–{last_id} · borderBits={board["marker_border_bits"]}', flush=True)
    print(f'BOARD_CONFIG {file}', flush=True)

def batch_board(settings):
    return settings['board_geometry'] if 'board_geometry' in settings else calibration_board()

def batch_board_path(folder, settings):
    return folder / settings['board_file'] if settings.get('board_file') else ROOT / BOARD_CONFIG

def rel(p):
    return Path(p).resolve().relative_to(ROOT.resolve()).as_posix()

def safe_id(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', value),
            'ID/name must contain 1–80 ASCII letters, digits, underscores or hyphens.')
    return value

def member(folder, value):
    require(isinstance(value, str) and value, 'A relative input filename is required.')
    p = (folder / value).resolve()
    require(p.is_relative_to(folder.resolve()), f'Input escapes dataset folder: {value}')
    require(p.is_file(), f'Missing input file: {p}')
    return p

def intrinsics(value):
    import numpy as np
    require(value.get('distortion_model') == 'opencv_fisheye', 'Only OpenCV fisheye/equidistant (four coefficients) is supported.')
    K = np.asarray(value['camera_matrix'], float); D = np.asarray(value['dist_coeffs'], float)
    require(K.shape == (3, 3) and D.size == 4 and np.isfinite(K).all() and np.isfinite(D).all(), 'Invalid K/D.')
    require(K[0, 0] > 0 and K[1, 1] > 0 and np.allclose(K[2], [0, 0, 1]), 'Invalid intrinsic matrix.')
    size = value['image_size']
    require(len(size) == 2 and all(type(x) is int and x > 0 for x in size), 'Invalid image_size [width,height].')
    return dict(camera_matrix=K.tolist(), dist_coeffs=D.ravel().tolist(), image_size=size, distortion_model='opencv_fisheye')

def stereo_xml(path, settings):
    import numpy as np
    tree = ET.parse(path).getroot()
    text = lambda key: (tree.findtext(key) or '').strip().strip('"')
    require(text('distortion_model') in ('equidistant', 'opencv_fisheye'), 'XML must explicitly specify equidistant/opencv_fisheye distortion.')
    size = [int(text('image_width')), int(text('image_height'))]
    def matrix(key):
        node = tree.find(key); require(node is not None, f'XML missing {key}')
        rows, cols = int(node.findtext('rows')), int(node.findtext('cols'))
        return np.asarray([float(v) for v in node.findtext('data').split()]).reshape(rows, cols)
    i0 = settings['left_optical_xml_index']
    half0 = settings['xml_camera0_video_half']
    require(type(i0) is int and i0 in (0, 1) and half0 in ('left', 'right'), 'Explicit left optical XML index and cam0 video half required.')
    eyes = {}
    for eye, i in [('left_optical', i0), ('right_optical', 1 - i0)]:
        half = half0 if i == 0 else ('right' if half0 == 'left' else 'left')
        eyes[eye] = dict(xml_camera_index=i, video_half=half,
            video_x_range=[0, size[0]] if half == 'left' else [size[0], 2 * size[0]],
            identity_kind='logical optical eye, hardware identity supplied separately',
            intrinsics=intrinsics(dict(camera_matrix=matrix(f'cam{i}_K').tolist(), dist_coeffs=matrix(f'cam{i}_D').ravel().tolist(), image_size=size, distortion_model='opencv_fisheye')))
    T = np.eye(4); T[:3, :3] = matrix('R_1_0'); T[:3, 3] = matrix('T_1_0_mm').ravel() / 1000
    require(np.isfinite(T).all() and np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5) and np.linalg.det(T[:3, :3]) > 0,
            'Invalid XML stereo rigid transform.')
    if i0 == 1: T = np.linalg.inv(T)
    return eyes, T.tolist(), [2 * size[0], size[1]]

def ego_run_root(folder):
    nested = folder / 'runs'
    return nested if nested.is_dir() and not ego_run_names(folder, folder) else folder

def ego_run_names(folder, run_root):
    return sorted(p.name for p in run_root.iterdir() if p.is_dir() and (
        run_root != folder or re.fullmatch(r'[0-9]+', p.name)
        or (p / 'project.json').is_file() or (p / 'job.json').is_file()
    ))

def ego_tracker_directory(base):
    tracker = base / 'tracker'
    return tracker if tracker.exists() else base

def ego_run_inputs(folder, base, automatic=False):
    if automatic:
        job_path = (base / 'project.json').relative_to(folder).as_posix()
        return member(folder, job_path), base
    job_name = 'project.json' if not (base / 'job.json').exists() and (base / 'project.json').is_file() else 'job.json'
    job = member(folder, (base / job_name).relative_to(folder).as_posix())
    return job, ego_tracker_directory(base)

def ego_capture_ids(folder, run_root):
    captures = {}
    for run in ego_run_names(folder, run_root):
        safe_id(run)
        base = run_root / run
        tracker = base if run_root == folder else ego_tracker_directory(base)
        manifest_path = (tracker / 'manifest.json').relative_to(folder).as_posix()
        capture_id = read(member(folder, manifest_path)).get('capture_id')
        require(isinstance(capture_id, str) and capture_id.strip(), f'{run}: missing Tracker capture_id.')
        captures[run] = capture_id
    require(len(captures) == len(set(captures.values())), 'Ego rounds must have distinct Tracker capture IDs.')
    return captures

def infer_flat_ego_settings(folder):
    import numpy as np

    captures = ego_capture_ids(folder, folder)
    require(len(captures) >= 2, 'Ego needs at least two independent round folders.')
    tracker_serials, devices = set(), set()
    for run, capture_id in captures.items():
        project = read(member(folder, f'{run}/project.json'))
        require(project.get('id') == capture_id, f'{run}: project/capture identity mismatch.')
        config = project['config']
        trackers, stereo = config['tracker_serials'], config['stereo_ego_devices']
        require(len(trackers) == len(stereo) == 1,
                f'{run}: automatic Ego input requires one Tracker and one stereo device.')
        tracker_serials.add(trackers[0])
        device = stereo[0]
        devices.add((device['id'], device.get('serial') or None))
    require(len(tracker_serials) == len(devices) == 1, 'Tracker or stereo device changes between rounds.')
    tracker_serial, = tracker_serials
    ((device_uuid, hardware_serial),) = devices

    xml = member(folder, 'cam_para_cali.xml')
    tree = ET.parse(xml).getroot()
    halves = {'left_half': 'left', 'right_half': 'right', 'left': 'left', 'right': 'right'}
    cam0 = halves.get((tree.findtext('cam0_input') or '').strip().strip('"'))
    cam1 = halves.get((tree.findtext('cam1_input') or '').strip().strip('"'))
    labelled = tree.find('cam0_input') is not None or tree.find('cam1_input') is not None
    if labelled:
        require(cam0 and cam1 and cam0 != cam1,
                'Stereo XML cam0_input and cam1_input must identify opposite video halves when supplied.')
    stereo = dict(xml_file=xml.name, left_optical_xml_index=0)
    if labelled:
        stereo['xml_camera0_video_half'] = cam0
    _, transform, size = stereo_xml(xml, dict(stereo, xml_camera0_video_half=cam0 or 'left'))
    transform = np.asarray(transform)
    baseline = -transform[:3, :3].T @ transform[:3, 3]
    require(abs(baseline[0]) > np.linalg.norm(baseline[1:]), 'Stereo XML does not define an unambiguous horizontal baseline.')
    stereo['left_optical_xml_index'] = 0 if baseline[0] > 0 else 1
    height = size[1]
    require(height in (1080, 1200), f'No automatic Ego detector profile for image height {height}.')
    return dict(schema_version=1, type='ego_stereo', id='ego_auto', camera_id='ego',
                device_uuid=device_uuid, camera_hardware_serial=hardware_serial,
                tracker_serial=tracker_serial, runs=list(captures),
                keyframes_per_run=None, detector_profile=f'ego_optimized_{height}_v1',
                stereo=stereo, automatic_ego_parameters=True, settings_source='native Ego export',
                allow_scene_feature_return_validation=True)

def infer_unlabelled_video_halves(folder, profiles, settings, eyes, transform, details, progress):
    import cv2
    from verify_ego_stereo_eye_mapping import compare_assignments, preferred_assignment

    profile = profiles[settings['detector_profile']]
    for eye, value in eyes.items():
        value.update(profile['eyes'][eye])
    config = dict(eyes=eyes, T_right_optical_left_optical=transform,
                  _defaults=read(ROOT / profile['camera_pose_defaults']),
                  _board=batch_board(settings))
    recordings = [(row['run'], folder / row['video']) for row in details]

    def report(run, count):
        if progress:
            progress('check', 0, 0,
                     f'第 {run} 轮映射抽查，{count} 帧可用于比较两种映射', force=True)
    if progress:
        progress('check', 0, 0, 'XML 未标注视频半边，抽取视频帧比较双目几何', force=True)
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        _, summary = compare_assignments(config, recordings, infer=True, progress=report)
    finally:
        cv2.setNumThreads(threads)
    assignment = preferred_assignment(summary)
    require(assignment is not None, 'Video geometry does not distinguish the stereo eye mappings. Check the XML and source recordings.')
    half = assignment.removeprefix('cam0_video_')
    if progress:
        alternative = 'cam0_video_right' if half == 'left' else 'cam0_video_left'
        score = summary[assignment]['median_board_origin_difference_mm']
        other_score = summary[alternative]['median_board_origin_difference_mm']
        side = '左' if half == 'left' else '右'
        progress('check', len(details), len(details),
                 f'识别 cam0 对应视频{side}半边，板原点误差中位数 {score:.2f} mm，另一映射 {other_score:.2f} mm',
                 force=True)
    return half

def native_gopro_robot_sources(folder, session, runs):
    root = session / '机械臂'
    if not root.is_dir():
        return {}, None, '未提供本批各轮机械臂记录'
    sources, counts = {}, []
    for run in runs:
        run_dir = root / run
        candidates = sorted(p for p in [run_dir / 'run.jsonl', *run_dir.glob('*/run.jsonl')] if p.is_file())
        if len(candidates) != 1 or not candidates[0].with_name('trajectory_result.json').is_file():
            return {}, None, f'第 {run} 轮缺少唯一完整的机械臂记录'
        source = member(folder, candidates[0].relative_to(folder).as_posix())
        result = member(folder, source.with_name('trajectory_result.json').relative_to(folder).as_posix())
        result_data = read(result)
        steps = result_data.get('step_evidence', [])
        moves = [row['step'] for row in steps
                 if row['state'] == 'success' and row['payload']['kind'] == 'move']
        delays = {row['step'] for row in steps
                  if row['state'] == 'success' and row['payload']['kind'] == 'delay'}
        if (len(moves) < 6 or any(row['state'] != 'success' for row in steps)
                or {step + 1 for step in moves[:-1]} != delays or result_data.get('simulated_samples', 0)):
            return {}, None, f'第 {run} 轮机械臂记录没有完整的真实移动与停留序列'
        if result_data.get('source_sha256') and sha(source) != result_data['source_sha256']:
            return {}, None, f'第 {run} 轮机械臂日志与执行结果的 SHA256 不一致'
        sources[run] = source.relative_to(folder).as_posix()
        counts.append(len(moves) - 2)
    if len(set(counts)) != 1:
        return {}, None, '各轮机械臂中途停留数不一致'
    return sources, counts[0], None

def infer_native_gopro_settings(folder, run_root):
    require(not run_root.is_symlink() and run_root.resolve().is_relative_to(folder),
            f'GoPro run directory escapes dataset: {run_root}')
    session = run_root.parent
    run_dirs = [entry for entry in sorted(run_root.iterdir())
                if entry.is_dir() and (entry.name.isdigit() or (entry / 'job.json').is_file())]
    require(run_dirs, f'No GoPro round folders in {run_root}')
    runs = [safe_id(entry.name) for entry in run_dirs]
    identities = set()
    for entry in run_dirs:
        path = member(folder, (entry / 'job.json').relative_to(folder).as_posix())
        job = read(path)
        cameras = job['cameras']
        key = job['tracker'].get('camera_id')
        if key is None and len(cameras) == 1:
            key, = cameras
        require(key in cameras, f'{entry.name}: GoPro is not identified in the Tracker job.')
        identities.add((safe_id(cameras[key]['serial']), safe_id(job['tracker']['serial'])))
    require(len(identities) == 1, 'GoPro or Tracker serial changes between rounds.')
    (camera_serial, tracker_serial), = identities
    camera_root = session.parent if session != folder else folder
    paths = [p / 'gopro-intrinsics.json' for p in dict.fromkeys((camera_root, session))]
    matches = [p for p in paths if p.is_file()]
    require(len(matches) == 1, f'Expected one gopro-intrinsics.json beside {session.name} or inside it.')
    intrinsics_file = member(folder, matches[0].relative_to(folder).as_posix())
    require(camera_serial in read(intrinsics_file), f'{intrinsics_file}: no intrinsics for GoPro {camera_serial}.')
    robot_sources, keyframes, robot_reason = native_gopro_robot_sources(folder, session, runs)
    camera_id = camera_root.name
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', camera_id):
        camera_id = camera_serial
    return dict(schema_version=1, type='gopro', id='gopro_auto', camera_id=camera_id,
                camera_serial=camera_serial, tracker_serial=tracker_serial, runs=runs,
                run_directory=run_root.relative_to(folder).as_posix(),
                intrinsics_file=intrinsics_file.relative_to(folder).as_posix(),
                acquisition_date=session.name, keyframes_per_run=keyframes,
                robot_sources=robot_sources, robot_skip_reason=robot_reason,
                automatic_gopro_parameters=True, settings_source='native GoPro export')

def load_dataset_settings(folder):
    manifest = folder / 'dataset.json'
    if manifest.exists() or manifest.is_symlink():
        settings = read(member(folder, 'dataset.json'))
        require(not {'automatic_ego_parameters', 'automatic_gopro_parameters', 'source_fingerprint',
                     'board_geometry', 'board_file', 'calibration_options'} & settings.keys(),
                'Automatic parameters are derived from native exports.')
        return settings, ['dataset.json']

    gopro_roots = [p for pattern in ('tracker-camera', '*/tracker-camera', '*/*/tracker-camera')
                   for p in folder.glob(pattern) if p.is_dir()]
    if gopro_roots:
        require(len(gopro_roots) == 1,
                'Multiple GoPro sessions found. Set --dataset to one camera folder or one session with its gopro-intrinsics.json.')
        return infer_native_gopro_settings(folder, gopro_roots[0]), []

    if ego_run_names(folder, folder):
        return infer_flat_ego_settings(folder), []

    profiles = sorted((ROOT / 'configs/datasets').glob('*.json'))
    missing = 'No native GoPro or Ego export found. See docs/INPUT_FORMAT.md or provide dataset.json.'
    require(profiles, missing)
    captures = ego_capture_ids(folder, ego_run_root(folder))

    matches = []
    for path in profiles:
        profile = read(path)
        if captures == profile['capture_ids']:
            matches.append((path, profile))
    require(matches, missing)
    require(len(matches) == 1, 'More than one saved Ego batch matches these captures.')
    path, profile = matches[0]
    dataset = profile['dataset']
    xml = member(folder, dataset['stereo']['xml_file'])
    require(sha(xml) == profile['intrinsics_sha256'], 'Stereo XML differs from the registered Ego batch.')
    return dict(dataset, settings_source=rel(path)), []

def validate_dataset(folder, progress=None, *, board_config=None):
    folder = Path(folder).expanduser().resolve()
    if progress:
        progress('check', 0, 0, f'读取 {folder}')
    m, required = load_dataset_settings(folder)
    if board_config is not None or (folder / 'board.json').exists():
        requested = Path(board_config).expanduser() if board_config is not None else folder / 'board.json'
        if not requested.is_absolute() and not requested.resolve().is_relative_to(folder):
            requested = folder / requested
        file = member(folder, str(requested.resolve()))
        m['board_file'] = file.relative_to(folder).as_posix()
        m['board_geometry'] = sized_board(calibration_board(), read(file))
        required.append(m['board_file'])
    if (folder / 'calibration.json').exists():
        options_file = member(folder, 'calibration.json')
        options = validated_options(read(options_file))
        required.append('calibration.json')
        m['calibration_options'] = options
        expected = options.get('expected_keyframes')
        if expected is not None:
            if m['type'] == 'gopro' and m.get('robot_sources') and expected != m['keyframes_per_run']:
                m.update(robot_sources={}, robot_skip_reason='机械臂停留数与指定的中途姿态数不一致')
            m['keyframes_per_run'] = expected
    if progress:
        print_calibration_board(batch_board(m), batch_board_path(folder, m))
    return validate_dataset_settings(folder, m, required, progress)

def validate_dataset_settings(folder, m, required, progress=None):
    import cv2
    import numpy as np

    board = batch_board(m)
    board_file = batch_board_path(folder, m)
    require(m.get('schema_version') == 1, 'Unsupported dataset schema_version.')
    require(m.get('type') in ('gopro', 'ego_stereo'), 'type must be gopro or ego_stereo.')
    safe_id(m['id']); safe_id(m['camera_id'])
    is_ego = m['type'] == 'ego_stereo'
    automatic = is_ego and m.get('automatic_ego_parameters') is True
    native_gopro = not is_ego and m.get('automatic_gopro_parameters') is True
    infer_stations = automatic or native_gopro
    tracker_serial = m.get('tracker_serial')
    require(isinstance(tracker_serial, str) and tracker_serial.strip(), 'Missing tracker_serial.')
    stations = []
    if not infer_stations:
        reference = m.get('reference_station')
        require(isinstance(reference, str) and reference.strip(), 'Missing reference_station.')
        stations = m['stations']
        require(isinstance(stations, list) and stations and len(stations) == len(set(stations)) and reference in stations, 'Invalid station list/reference.')
        for station in stations:
            safe_id(station)
        require(type(m['keyframes_per_run']) is int and m['keyframes_per_run'] >= 4, 'At least four interior keyframes are required.')
        c = m['confirmations']
        for key in ('rig_rigid', 'board_fixed_within_run'):
            require(c.get(key) is True, f'Explicit true confirmation required: {key}')
        for key in ('board_fixed_across_runs', 'stations_fixed_across_runs'):
            require(type(c.get(key)) is bool, f'Explicit boolean confirmation required: {key}')
    run_root = ego_run_root(folder) if is_ego else folder / (m['run_directory'] if native_gopro else 'runs')
    runs = m.get('runs')
    if runs is None:
        runs = (ego_run_names(folder, run_root) if is_ego
                else sorted(p.name for p in run_root.iterdir() if p.is_dir()))
    require(isinstance(runs, list) and runs and len(runs) == len(set(runs)), 'Invalid/empty run list.')
    for run in runs: safe_id(run)
    m['runs'] = runs
    if progress:
        progress('check', 0, len(runs), f'已识别 {len(runs)} 轮，核对视频、设备与位姿流', force=True)
    details = []; stream_hashes = set()
    job_ids, capture_ids = set(), set()
    export_video_hashes = {}
    infer_halves = False
    if m['type'] == 'gopro':
        require(isinstance(m.get('camera_serial'), str) and m['camera_serial'], 'GoPro camera_serial required.')
        ip = member(folder, m.get('intrinsics_file', 'intrinsics.json')); required.append(ip.relative_to(folder).as_posix())
        iv = read(ip); iv = iv.get(m['camera_serial'], iv)
        dims = intrinsics(iv)['image_size']
    else:
        require(len(runs) >= 2, 'Ego fixed-board cross-run quality needs at least two independent runs.')
        if not automatic:
            for key in ('board_fixed_across_runs', 'stations_fixed_across_runs'):
                require(c[key] is True, f'Ego requires confirmed {key}.')
            require(m.get('detector_profile_hardware_confirmed') is True,
                    'Confirm detector profile suitability for the physical hardware; resolution alone is insufficient.')
        profiles = read(ROOT / 'configs/detector_profiles.json')
        require(m.get('detector_profile') in profiles, 'Choose one of the supplied explicit frozen detector profiles.')
        require(isinstance(m.get('device_uuid'), str) and m['device_uuid'], 'Ego device_uuid required (logical identity).')
        xp = member(folder, m['stereo']['xml_file']); required.append(xp.relative_to(folder).as_posix())
        stereo = m['stereo']
        infer_halves = automatic and 'xml_camera0_video_half' not in stereo
        settings = dict(stereo, xml_camera0_video_half='left') if infer_halves else stereo
        eyes, transform, dims = stereo_xml(xp, settings)
        expected_height = 1080 if m['detector_profile'] == 'ego_optimized_1080_v1' else 1200
        require(dims[1] == expected_height, 'XML dimensions differ from selected frozen hardware profile.')
        exclusions = m.get('excluded_keyframes_by_eye', {})
        require(set(exclusions).issubset(eyes), 'Unknown eye in exclusions.')
        for eye, ids in exclusions.items():
            require(isinstance(ids, list) and len(ids) == len(set(ids)) and all(type(k) is int and 1 <= k <= m['keyframes_per_run'] for k in ids), 'Invalid keyframe exclusion list.')
        require(not any(exclusions.values()) or bool(m.get('exclusion_reason')), 'Explicit exclusion reason required.')
    for run in runs:
        base = run_root / run
        require(not base.is_symlink(), f'Symlink input is not portable: {base}')
        tracker = base / 'tracker'
        if m['type'] == 'gopro':
            job = member(folder, (base / 'job.json').relative_to(folder).as_posix())
            export = member(folder, (base / 'export.json').relative_to(folder).as_posix())
            j = read(job)
            require(j['tracker']['serial'] == m['tracker_serial'], f'{run}: Tracker identity mismatch.')
            require(m['camera_serial'] in [v.get('serial') for v in j['cameras'].values()], f'{run}: camera identity mismatch.')
            verify_recorded_board(j['board'], board, run, board_file)
            videos = sorted(p for p in (base / 'video').glob('*/*') if p.is_file() and p.suffix.lower() == '.mp4')
            if native_gopro:
                exported = read(export)
                require(j['id'] and exported.get('job_id') == j['id'] and j['tracker']['capture_id']
                        and exported.get('capture_id') == j['tracker']['capture_id']
                        and exported.get('tracker_serial') == tracker_serial,
                        f'{run}: GoPro export/job/Tracker capture identities differ.')
                capture_id = j['tracker']['capture_id']
                require(j['id'] not in job_ids and capture_id not in capture_ids,
                        f'{run}: duplicate GoPro job or Tracker capture ID.')
                job_ids.add(j['id'])
                capture_ids.add(capture_id)
                recording, mode = j.get('recording', {}), iv.get('recording_mode', {})
                for key in mode.keys() & recording.keys() & {'lens', 'stabilization', 'resolution', 'fps'}:
                    require(mode[key] == recording[key], f'{run}: GoPro recording {key} does not match its intrinsics.')
        else:
            from ego_source_job import load_source_job

            job, tracker = ego_run_inputs(folder, base, automatic=automatic)
            recording_job = read(job)
            recorded_board = recording_job.get('board', recording_job.get('config', {}).get('board'))
            if recorded_board is not None:
                verify_recorded_board(recorded_board, board, run, board_file)
            videos = sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() == '.mp4')
            tracker_path = tracker.relative_to(folder)
            for name in ('timings.jsonl', 'archive.json'):
                member(folder, (tracker_path / name).as_posix())
            manifest = member(folder, (tracker_path / 'manifest.json').as_posix())
            try:
                source_job, _ = load_source_job(
                    job, manifest, m['tracker_serial'], m['device_uuid'],
                    allow_unbound_project=job.name == 'project.json',
                    use_xml_mapping=automatic,
                )
            except (ValueError, KeyError) as ex:
                raise ValueError(f'{run}: {ex}') from ex
            require(source_job['tracker_serial'] == m['tracker_serial'], f'{run}: Tracker identity mismatch.')
            recorded_order = source_job['eye_order']
            require(source_job['layout'] == 'side_by_side' and (
                automatic or recorded_order is None or recorded_order == m.get('recorded_job_eye_order', 'right_left')
            ), f'{run}: unexpected recorded stereo layout or eye order.')
        require(len(videos) == 1, f'{run}: expected exactly one source MP4, found {len(videos)}.')
        if native_gopro:
            video_key = videos[0].relative_to(base).as_posix()
            video_record = exported.get('files', {}).get(video_key)
            require(video_record and video_record.get('camera_serial') == m['camera_serial'],
                    f'{run}: GoPro export does not bind {video_key} to {m["camera_serial"]}.')
            if 'bytes' in video_record:
                require(videos[0].stat().st_size == video_record['bytes'], f'{run}: GoPro video size differs from export.json.')
            if 'sha256' in video_record:
                export_video_hashes[videos[0].relative_to(folder).as_posix()] = video_record['sha256']
        cap = cv2.VideoCapture(str(videos[0])); actual = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        fps = cap.get(cv2.CAP_PROP_FPS); frames = cap.get(cv2.CAP_PROP_FRAME_COUNT); ok, _ = cap.read(); cap.release()
        require(ok and actual == dims and fps > 0 and frames > 0, f'{run}: undecodable video or dimensions {actual} != {dims}.')
        tracker_path = tracker.relative_to(folder)
        member(folder, (tracker_path / 'metadata.json').as_posix())
        poses = member(folder, (tracker_path / 'poses.jsonl').as_posix())
        digest = sha(poses); require(digest not in stream_hashes, f'{run}: duplicate Tracker stream; independent capture required.'); stream_hashes.add(digest)
        count = 0; last = -1; last_index = -1; valid = {s: 0 for s in stations}
        with poses.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line); now = int(row['capture_monotonic_ns']); idx = int(row['sample_index'])
                require(now > last and idx > last_index, f'{run}: Tracker times/sample indices must increase.')
                last = now; last_index = idx; count += 1
                devices = row['devices']
                def usable(v):
                    if not v or not all(v.get(k) for k in ('connected', 'pose_valid', 'usable')) or v.get('tracking_result') != 200: return False
                    matrix = np.asarray(v.get('matrix'), float)
                    return matrix.shape in ((3, 4), (4, 4)) and np.isfinite(matrix).all()
                g = devices.get(tracker_serial, {}).get('raw')
                if usable(g):
                    candidates = (s for s, v in devices.items() if v.get('device_class') == 4) if infer_stations else stations
                    for s in candidates:
                        if usable(devices.get(s, {}).get('raw')):
                            valid[s] = valid.get(s, 0) + 1
        require(count > 1 and valid and all(n > 0 for n in valid.values()), f'{run}: no jointly valid status200 Tracker/Station samples: {valid}')
        # Preserve every original per-run file, not just the minimum required inputs.
        for p in sorted(base.rglob('*')):
            if infer_stations and (p.name == '.DS_Store' or p.name.startswith('._')):
                continue
            require(not p.is_symlink(), f'Symlink input is not portable: {p}')
            if p.is_file(): required.append(p.relative_to(folder).as_posix())
        details.append(dict(run=run, tracker_samples=count, valid_common_samples=valid,
                            tracker_poses=poses.relative_to(folder).as_posix(),
                            video=videos[0].relative_to(folder).as_posix(), video_size=actual))
        if progress:
            progress('check', len(details), len(runs),
                     f'{run} 轮通过，视频 {actual[0]}×{actual[1]}，Tracker {count} 个样本，'
                     f'{len(valid)} 个参考站有共同有效采样', force=True)
    robots = m.get('robot_sources', {})
    require(not robots or set(robots)==set(runs), 'Provide each run its own robot feedback, or omit robot_sources entirely.')
    robot_hashes=set()
    for value in robots.values():
        p = member(folder, value); required.append(p.relative_to(folder).as_posix())
        digest=sha(p);require(digest not in robot_hashes,'Each run must have its own independent robot recording.');robot_hashes.add(digest)
        result=member(folder,(Path(value).parent/'trajectory_result.json').as_posix())
        required.append(result.relative_to(folder).as_posix())
        evidence=read(result)['step_evidence']
        for step in evidence:
            require(step['state']=='success' or (m.get('robot_allow_disabled_skipped_steps') is True and step['state']=='skipped' and step.get('payload',{}).get('disabled') is True),
                    f'Robot step failed or skipped without explicit disabled-step policy: {step.get("step")}')
    files = sorted(set(required))
    if infer_stations:
        common = set.intersection(*(set(row['valid_common_samples']) for row in details))
        require(common, 'No jointly valid reference station is present in every round.')
        stations = sorted(common)
        for station in stations:
            safe_id(station)
        reference = max(stations, key=lambda station: min(
            row['valid_common_samples'][station] / row['tracker_samples'] for row in details
        ))
        for row in details:
            row['valid_common_samples'] = {s: row['valid_common_samples'][s] for s in stations}
        if infer_halves:
            half = infer_unlabelled_video_halves(folder, profiles, m, eyes, transform, details, progress)
            m['stereo'] = dict(stereo, xml_camera0_video_half=half, mapping_source='sampled_video_geometry')
        checksums = []
        if progress:
            progress('fingerprint', 0, len(files), '核对全部源文件，确定批次名称')
        for index, name in enumerate(files, 1):
            digest = sha(folder / name)
            require(name not in export_video_hashes or digest == export_video_hashes[name],
                    f'GoPro video SHA256 differs from export.json: {name}')
            checksums.append((name, digest))
            if progress:
                progress('fingerprint', index, len(files), name)
        fingerprint = input_fingerprint(checksums)
        prefix = 'ego' if is_ego else 'gopro'
        m.update(stations=stations, reference_station=reference, id=f'{prefix}_auto_{fingerprint[:16]}',
                 source_fingerprint=fingerprint)
    return folder, m, files, details

def input_fingerprint(files):
    return hashlib.sha256(json.dumps(list(files), separators=(',', ':')).encode()).hexdigest()

def copy_verified(source, target):
    digest = sha(source); target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists(): require(sha(target) == digest, f'Existing imported file differs; use a new --name: {target}')
    else:
        tmp = target.with_suffix(target.suffix + '.copying'); shutil.copy2(source, tmp)
        require(sha(tmp) == digest, f'Copy verification failed: {source}'); tmp.replace(target)
    return digest

def result_location_file(name):
    return ROOT / 'data' / name / 'result_location.json'

def result_directory(name):
    location = result_location_file(name)
    if not location.is_file():
        return ROOT / 'results' / name
    relative = Path(read(location)['result_directory'])
    require(len(relative.parts) == 2 and relative.parts[0] == 'results',
            'Invalid batch result directory.')
    directory = ROOT / relative
    require(not directory.is_symlink() and directory.is_dir() and directory.resolve().parent == (ROOT / 'results').resolve(),
            f'Batch result directory is missing or inaccessible: {directory}')
    require(read(directory / '.batch.json')['batch'] == name,
            f'Batch result directory belongs to another import: {directory}')
    return directory

def result_stem(folder):
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', folder.name).strip(' .') or 'dataset'
    if re.fullmatch(r'CON|PRN|AUX|NUL|(?:COM|LPT)[1-9¹²³]', stem.split('.')[0], re.IGNORECASE):
        stem = '_' + stem
    # Leave space for the collision suffix within a portable directory component.
    return stem.encode('utf-8')[:160].decode('utf-8', errors='ignore')

def reserve_result_directory(name, folder):
    from portable_lock import acquire

    location = result_location_file(name)
    if location.is_file():
        require(read(location)['source_folder_name'] == folder.name,
                'This batch name already points to a different data folder. Choose another --name.')
        return result_directory(name)

    results = ROOT / 'results'
    results.mkdir(parents=True, exist_ok=True)
    stem = result_stem(folder)
    tag = hashlib.sha256(name.encode()).hexdigest()[:8]
    with acquire(results / '.index.lock'):
        count = 0
        while True:
            suffix = '' if count == 0 else f'_{tag}' if count == 1 else f'_{tag}_{count}'
            directory = results / f'{stem}{suffix}_result'
            if not directory.exists() and not directory.is_symlink():
                directory.mkdir()
                save(directory / '.batch.json', dict(batch=name))
                break
            marker = directory / '.batch.json'
            if not directory.is_symlink() and marker.is_file() and read(marker).get('batch') == name:
                break
            count += 1
        save(location, dict(result_directory=rel(directory), source_folder_name=folder.name))
    return directory

def legacy_output(name):
    path = result_directory(name) / 'portable_run.json'
    return path.is_file() and read(path).get('output_layout') != 'analysis_final'

def default_run_name(name):
    if legacy_output(name):
        name = name[:71] + '_analysis'
    state_path = result_directory(name) / 'portable_run.json'
    if state_path.is_file():
        prior = read(state_path).get('input_code_fingerprint')
        if prior:
            current = engine_fingerprint(name)
            if prior != current:
                name = f'{name[:70]}_v{current[:8]}'
    return name

def dataset_run_name(folder, dataset, files):
    name = default_run_name(dataset['id'])
    location = result_location_file(name)
    if not location.is_file():
        return name
    record_file = ROOT / 'data' / name / 'import_manifest.json'
    matches_folder = read(location)['source_folder_name'] == folder.name
    if matches_folder and not record_file.is_file():
        return name
    checksums = None
    if matches_folder:
        previous = read(record_file)
        if previous['dataset'] == dataset and [row['source'] for row in previous['files']] == files:
            if dataset.get('source_fingerprint'):
                return name
            checksums = [(file, sha(folder / file)) for file in files]
            if checksums == [(row['source'], row['sha256']) for row in previous['files']]:
                return name
    content = dataset.get('source_fingerprint') or input_fingerprint(
        checksums if checksums is not None else ((file, sha(folder / file)) for file in files))
    tag = hashlib.sha256(f'{folder.name}\0{content}'.encode()).hexdigest()[:8]
    return default_run_name(f'{dataset["id"][:70]}_d{tag}')

def import_dataset(folder, name=None, progress=None, *, board_config=None):
    from portable_lock import acquire

    folder, m, files, details = validate_dataset(folder, progress, board_config=board_config)
    name = safe_id(name or dataset_run_name(folder, m, files))
    batch_data = ROOT / 'data' / name
    batch_data.mkdir(parents=True, exist_ok=True)
    dest = batch_data / 'source'
    with acquire(batch_data / '.import.lock'):
        require(not legacy_output(name), 'This batch uses the previous output layout; choose a new --name.')
        if not result_location_file(name).is_file():
            require(not (result_directory(name) / 'portable_run.json').is_file(),
                    'This batch has earlier results. Use the data path or choose a new --name.')
        base = reserve_result_directory(name, folder)
        with acquire(base / '.portable.lock'):
            if progress:
                progress.bind(base / 'analysis')
                stations = ', '.join(m['stations'])
                progress('import', 0, len(files), f'{base.name} · Tracker {m["tracker_serial"]} · 参考站 {stations}')
                save(base / 'analysis/input_check.json',
                     dict(status='passed', source_directory=str(folder), dataset=m, runs=details, input_files=len(files),
                          board_config=m.get('board_file', BOARD_CONFIG), calibration_board=batch_board(m)))
                if m.get('automatic_gopro_parameters'):
                    keyframes = m['keyframes_per_run']
                    if m.get('calibration_options', {}).get('expected_keyframes') is not None:
                        description = f'本批指定 {keyframes} 个中途停留，运行时与视频核对'
                    elif keyframes is not None:
                        description = f'各轮机械臂记录对应 {keyframes} 个中途停留，运行时与视频核对'
                    else:
                        description = f'机械臂对照跳过：{m["robot_skip_reason"]}，运行时从视频识别中途停留'
                    progress('import', 0, len(files), description, force=True)
            imported = []
            for index, source in enumerate(files, 1):
                target = dest / source
                digest = copy_verified(folder / source, target)
                imported.append(dict(source=source, target=rel(target), sha256=digest, bytes=(folder/source).stat().st_size))
                if progress:
                    progress('import', index, len(files), source)
            if m.get('source_fingerprint'):
                require(input_fingerprint((row['source'], row['sha256']) for row in imported) == m['source_fingerprint'],
                        'Input files changed during import. Retry with the complete export.')
            record = dict(schema_version=1, dataset=m, files=imported, runs=details)
            record_file = batch_data / 'import_manifest.json'
            if record_file.exists():
                require(read(record_file) == record, 'Dataset content changed; choose a new --name to preserve existing analysis.')
            save(record_file, record)
            generate_config(name, m, dest, details)
    return name

def generate_config(name, m, source, details):
    config_dir = ROOT / 'configs/generated' / name
    out = result_directory(name) / 'analysis'
    derived = out / 'derived'
    config_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    source_batch = m.get('acquisition_date', name)
    default_board = calibration_board()
    board = m.get('board_geometry', default_board)
    board_config = BOARD_CONFIG
    if board != default_board:
        custom_board = config_dir / 'board.json'
        save(custom_board, board)
        board_config = rel(custom_board)
    options = m.get('calibration_options', {})
    timing = TIMING_DEFAULTS | {key: options[key] for key in TIMING_DEFAULTS.keys() & options.keys()}
    if m['type'] == 'gopro':
        raw = ROOT / 'data' / name / 'raw'
        native = m.get('automatic_gopro_parameters', False)
        run_root = source / (m['run_directory'] if native else 'runs')
        for row in details:
            run = row['run']; base = run_root / run
            for p in sorted(base.rglob('*')):
                if p.is_file():
                    target = raw / run / p.relative_to(base)
                    if p.suffix.lower() == '.mp4': target = target.with_suffix('.MP4')
                    copy_verified(p, target)
        iv = read(source / m.get('intrinsics_file', 'intrinsics.json')); iv = iv.get(m['camera_serial'], iv)
        ip = config_dir / 'intrinsics.json'; save(ip, {m['camera_serial']: intrinsics(iv)})
        confirmations = m.get('confirmations', {})
        refs = [config_dir / f'pipeline_{station}.json' for station in m['stations']]
        for station, cf in zip(m['stations'], refs):
            cfg = dict(schema_version=1, camera_id=m['camera_id'], camera_serial=m['camera_serial'], tracker_serial=m['tracker_serial'],
                reference_station=station, reference_mode='per_sample_station', board_config_file=board_config,
                camera_pose_defaults_file='configs/camera_pose_defaults.json', expected_keyframes=m['keyframes_per_run'], runs=m['runs'],
                camera_subdirectory='', source_batch=source_batch, group=m.get('label', name), dataset_label=m['camera_id'],
                tracking_result_required=200, invalid_keyframe_policy='solve_valid_and_record_missing',
                board_fixed_across_runs=confirmations.get('board_fixed_across_runs', False),
                station_fixed_across_selected_runs=confirmations.get('stations_fixed_across_runs', False),
                station_relocation_note='No cross-round station confirmation in the native export.' if native else 'Dataset confirmations recorded in input manifest.',
                rig_fixed_source='Fixed camera/Tracker and board within each round required by native GoPro input.' if native else 'dataset.json confirmations',
                reference_configs=[rel(p) for p in refs], extraction=dict(timing, minimum_sync_correlation=0.9),
                quality_annotation=dict(closure_translation_p95_mm_max=20., closure_rotation_p95_deg_max=3.),
                strict_reference_subset=dict(closure_translation_p95_mm_max=10., closure_rotation_p95_deg_max=1.), analysis_groups=[],
                robot_sources={run:rel(source/value) for run,value in m.get('robot_sources',{}).items()}, robot_reuse_authorized=False,
                robot_allow_disabled_skipped_steps=m.get('robot_allow_disabled_skipped_steps',False),
                robot_skip_reason=m.get('robot_skip_reason'),
                paths=dict(raw_camera_directory=rel(raw), intrinsics_file=rel(ip), keyframes_directory=rel(derived/'keyframes'),
                    camera_poses_directory=rel(derived/'camera_poses'), station_poses_directory=rel(derived/f'tracker_station_{station}'),
                    handeye_directory=rel(out/f'handeye_station_{station}')))
            if native or m['keyframes_per_run'] is None:
                cfg['keyframe_count_file'] = rel(out / 'gopro_keyframe_count.json')
            if native:
                cfg['round_selection_file'] = rel(out / 'round_selection.json')
            save(cf, cfg)
        primary = refs[m['stations'].index(m['reference_station'])]
        save(out/'station_inventory.json',dict(unique_station_serials=m['stations'],tracker_serial=m['tracker_serial']))
    else:
        profiles = read(ROOT / 'configs/detector_profiles.json'); profile = copy.deepcopy(profiles[m['detector_profile']])
        eyes, T, dims = stereo_xml(source/m['stereo']['xml_file'],m['stereo'])
        for eye, value in eyes.items():
            value.update(profile['eyes'][eye]); ids = m.get('excluded_keyframes_by_eye',{}).get(eye, [])
            if ids: value.update(excluded_keyframe_numbers=ids, exclusion_reason=m['exclusion_reason'])
        records = {}
        run_root = ego_run_root(source)
        for row in details:
            run = row['run']
            job, tracker = ego_run_inputs(source, run_root / run,
                                          automatic=m.get('automatic_ego_parameters', False))
            records[run] = dict(video=rel(source/row['video']),
                                tracker_directory=rel(tracker), job_file=rel(job))
        cfg = dict(schema_version=1, pipeline_type='ego_stereo', ego_pipeline_version=2, camera_id=m['camera_id'], device_uuid=m['device_uuid'],
            camera_hardware_serial=m.get('camera_hardware_serial'), source_directory=rel(run_root), source_recordings=records,
            derived_directory=rel(derived), output_directory=rel(out), configuration_directory=rel(config_dir), portable_analysis=True,
            runs=m['runs'], requested_runs=m['runs'], skip_failed_rounds=True,
            intrinsics_source=rel(source/m['stereo']['xml_file']),
            board_config=board_config, camera_pose_defaults=profile['camera_pose_defaults'],
            tracker_serial=m['tracker_serial'], reference_station=m['reference_station'], stations=m['stations'], tracking_result_required=200,
            invalid_keyframe_policy='solve_valid_and_record_missing', expected_keyframes_approximate=m['keyframes_per_run'], detected_keyframes=m['keyframes_per_run'],
            user_confirmations=dict(rig_rigid=True, board_fixed_within_and_across_runs=True, stations_fixed_within_and_across_runs=True,
                                    interior_pauses_exclude_start_return=True, pause_seconds=m.get('pause_seconds',2)),
            extraction=dict(timing,
                            select='middle_of_interior_static_segments', minimum_sync_correlation=.9, allow_independent_motion_state_sync=False,
                            allow_scene_feature_return_validation=m.get('allow_scene_feature_return_validation',False)),
            eyes=eyes, T_right_optical_left_optical=T, source_video_size=dims, scene_only_cache=True,
            synchronization_search_bounds_seconds=m.get('synchronization_search_bounds_seconds',[-30.,30.]),
            sync_coverage_basis='finite_video_rotation_speed', sync_angular_speed_clip_rad_s=1.2,
            actual_eye_order='left_right' if eyes['left_optical']['video_half']=='left' else 'right_left',
            recorded_job_eye_order=m.get('recorded_job_eye_order','right_left'), source_batch=source_batch,
            batch_label=m.get('label',name), config_key=name, robot_data=None, source_stereo_synchronized=False,
            stereo_transform_convention='X_right_optical = T_right_optical_left_optical @ X_left_optical', excluded_keyframe_numbers=[],
            adopted_processing_version=profile['adopted_processing_version'], selected_processing_profile=profile['selected_processing_profile'],
            frozen_optimized_profile=profile['frozen_optimized_profile'], verify_eye_mapping_before_handeye=True,
            hardware_identity=dict(user_confirmed=True,source=m.get('settings_source','dataset.json')+' detector_profile_hardware_confirmed',physical_serial=m.get('camera_hardware_serial')),
            robot_sources={run:rel(source/value) for run,value in m.get('robot_sources',{}).items()},
            robot_allow_disabled_skipped_steps=m.get('robot_allow_disabled_skipped_steps',False))
        if board_config != BOARD_CONFIG:
            cfg['frozen_reference_board'] = BOARD_CONFIG
        if options.get('expected_keyframes') is not None:
            cfg['expected_keyframes_override'] = options['expected_keyframes']
        if m.get('automatic_ego_parameters'):
            assumptions = cfg.pop('user_confirmations')
            cfg.update(automatic_ego_parameters=True, detector_profile=m['detector_profile'],
                       acquisition_assumptions=assumptions,
                       hardware_identity=dict(user_confirmed=False, source='Native export and XML',
                                              physical_serial=m.get('camera_hardware_serial')))
            if m['stereo'].get('mapping_source') == 'sampled_video_geometry':
                cfg['eye_mapping_source'] = 'sampled_video_geometry'
        primary = config_dir/'pipeline.json'; save(primary,cfg)
    save(config_dir/'entry.json',dict(type=m['type'],primary_configuration=rel(primary),import_manifest=rel(ROOT/'data'/name/'import_manifest.json')))
    return primary

def verify_import(name, progress=None):
    record = read(ROOT/'data'/name/'import_manifest.json')
    files = record['files']
    if progress:
        progress('integrity', 0, len(files), '比对导入清单的 SHA256')
    for index, row in enumerate(files, 1):
        f = ROOT/row['target']; require(f.is_file() and sha(f)==row['sha256'],f'Imported input changed or missing: {f}')
        if progress:
            progress('integrity', index, len(files), row['source'])
    details=record['runs'];source=ROOT/'data'/name/'source'
    # Rebuild portable configurations and verify normalized raw bytes against imported originals.
    return generate_config(name,record['dataset'],source,details)

def engine_fingerprint(name):
    h=hashlib.sha256()
    candidates=[ROOT/'run.py',ROOT/'data'/name/'import_manifest.json']
    location = result_location_file(name)
    if location.is_file():
        candidates.append(location)
    candidates += list((ROOT/'scripts').rglob('*.py')) + list((ROOT/'configs/boards').glob('*.json'))
    candidates += list((ROOT/'assets').glob('*.js')) + [ROOT/'requirements.txt']
    candidates += list((ROOT/'configs/cameras').rglob('*.json')) + [ROOT/'configs/camera_pose_defaults.json',ROOT/'configs/detector_profiles.json']
    # Generated Ego children are runtime outputs; bind to the canonical parent/config generator.
    candidates += [ROOT/'configs/generated'/name/'entry.json']
    for f in sorted(candidates): h.update(rel(f).encode()); h.update(sha(f).encode())
    return h.hexdigest()

def subprocess_run(args, log, progress):
    from portable_progress import EVENT_PREFIX

    command=[sys.executable,'-B',*map(str,args)]
    env = dict(os.environ, TRACKER_CALIBRATION_PROGRESS='1')
    lines = Queue()

    def read_output(pipe):
        try:
            for line in pipe:
                lines.put(line)
        finally:
            lines.put(None)

    with log.open('a',encoding='utf-8') as stream:
        stream.write('\nCOMMAND '+json.dumps([str(a) for a in args],ensure_ascii=False)+'\n');stream.flush()
        with subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace') as proc:
            Thread(target=read_output, args=(proc.stdout,), daemon=True).start()
            try:
                while True:
                    try:
                        line = lines.get(timeout=5)
                    except Empty:
                        progress.heartbeat()
                        continue
                    if line is None:
                        break
                    if line.startswith(EVENT_PREFIX):
                        progress(*json.loads(line.removeprefix(EVENT_PREFIX)))
                    else:
                        print(line,end='',flush=True);stream.write(line);stream.flush()
                    progress.heartbeat()
                require(proc.wait() == 0, f'Pipeline failed; see {log}')
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                raise

def execute(name, verify_only=False, progress=None, workers=None):
    from portable_lock import acquire
    from portable_paths import register
    from portable_progress import Progress
    from portable_final import select_reference
    register()
    name = safe_id(name)
    base = result_directory(name)
    base.mkdir(parents=True, exist_ok=True)
    analysis = base / 'analysis'
    lock=acquire(base/'.portable.lock')
    try:
        require(not legacy_output(name), 'This batch uses the previous output layout; choose a new --name.')
        progress = progress or Progress(save)
        progress.bind(analysis)
        print(f'RESULT_DIR {base}', flush=True)
        state_file=base/'portable_run.json';state=read(state_file) if state_file.exists() else {}
        primary=verify_import(name, progress);entry=read(ROOT/'configs/generated'/name/'entry.json');fingerprint=engine_fingerprint(name)
        require(not state.get('input_code_fingerprint') or state['input_code_fingerprint']==fingerprint,
                'Inputs/code/profile changed since this run. Import the dataset under a new --name; completed steps will not be silently reused.')
        state.update(input_code_fingerprint=fingerprint,configuration=rel(primary),type=entry['type'],status='verifying' if verify_only else 'running',
                     output_layout='analysis_final', progress=rel(analysis/'progress.json'))
        save(state_file,state);log=analysis/'run.log'
        try:
            if entry['type']=='gopro':
                if not verify_only:
                    progress('gopro', 0, 0, '提帧、PnP、同步和各参考系求解')
                    args = [ROOT/'scripts/handeye_pipeline.py', '--config', primary, '--stage', 'reviewed']
                    if workers is not None:
                        args.extend(['--workers', workers])
                    subprocess_run(args, log, progress)
                scripts = ('verify_station_inputs.py', 'verify_handeye_world.py', 'verify_tracker_playback.py')
                for index, script in enumerate(scripts):
                    progress('verify', index, len(scripts), script, force=True)
                    subprocess_run([ROOT/'scripts'/script,'--config',primary],log,progress)
                report=analysis/'reviewed_analysis/index.html'
            else:
                progress('verify' if verify_only else 'audit', 0, 0, '启动 Ego 双目流程')
                args = [ROOT/'scripts/ego_handeye_pipeline.py', '--config', primary,
                        '--stage', 'verify' if verify_only else 'reviewed']
                if workers is not None and not verify_only:
                    args.extend(['--workers', workers])
                subprocess_run(args, log, progress)
                report=analysis/'index.html'
            require(report.is_file(),f'Pipeline did not produce the report entry: {report}')
            progress('export', 0, 1, '比较同一组有效轮次的外参平移标准差')
            dataset = read(ROOT / entry['import_manifest'])['dataset']
            coverage = {}
            if entry['type'] == 'ego_stereo' and read(primary).get('skip_failed_rounds'):
                from ego_round_selection import validate_selection
                verification = read(analysis / 'independent_verification.json')
                roster = read(analysis / 'round_selection.json')
                require(verification['status'] == 'passed' and verification['round_selection'] == roster,
                        'Ego round selection differs from the independently verified rounds.')
                used = validate_selection(roster, dataset['runs'])
                coverage = dict(requested_run_ids=dataset['runs'], used_run_ids=used, skipped_runs=roster['skipped_runs'])
                dataset = dict(dataset, runs=used)
            elif dataset.get('automatic_gopro_parameters'):
                from ego_round_selection import validate_selection
                roster = read(analysis / 'round_selection.json')
                verification = read(analysis / 'station_inputs_independent_verification.json')
                require(verification['status'] == 'passed' and verification.get('round_selection') == roster,
                        'GoPro round selection differs from the independently verified rounds.')
                used = validate_selection(roster, dataset['runs'], minimum_runs=min(2, len(dataset['runs'])))
                coverage = dict(requested_run_ids=dataset['runs'], used_run_ids=used, skipped_runs=roster['skipped_runs'])
                dataset = dict(dataset, runs=used)
            selection = select_reference(analysis, dataset)
            selection.update(coverage)
            save(analysis / 'reference_selection.json', selection)
            if selection['status'] == 'selected':
                final = base / 'final/handeye_extrinsics.json'
                save(final, dict(batch=name, tracker_serial=dataset['tracker_serial'], camera_id=dataset['camera_id'],
                                 analysis_directory='../analysis', **selection))
                state['final_extrinsics'] = rel(final)
                detail = f'参考系 {selection["selected_reference"]} · 样本标准差 {selection["position_std_score_mm"]:.4f} mm'
                print(f'FINAL {final}')
            else:
                state.pop('final_extrinsics', None)
                detail = '没有可比较的多轮外参，详情见 reference_selection.json'
            state.update(coverage, status='passed', report=rel(report))
            state.pop('error',None);save(state_file,state)
            write_index()
            progress('export', 1, 1, detail)
            progress.publish('passed')
            print('\nREPORT '+str(report))
        except KeyboardInterrupt:
            state.update(status='interrupted');save(state_file,state);raise
        except Exception as ex:
            state.update(status='failed',error=str(ex));save(state_file,state);raise
    finally: lock.close()

def write_index():
    from portable_lock import acquire

    results = ROOT / 'results'
    with acquire(results / '.index.lock'):
        entries = []
        for file in sorted(results.glob('*/portable_run.json')):
            state = read(file)
            links = []
            for key, label in [('report', '打开分析报告'), ('final_extrinsics', '最终外参')]:
                target = state.get(key)
                if target and (key == 'report' or state['status'] == 'passed'):
                    href = quote(Path(os.path.relpath(ROOT / target, results)).as_posix())
                    links.append(f'<a href="{href}">{label}</a>')
            details = ' · '.join([html.escape(file.parent.name), html.escape(state['status']), *links])
            entries.append(f'<li>{details}</li>')
        page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Tracker相机标定结果</title>'
                '<h1>Tracker–相机标定分析</h1><p>各数据组独立统计。状态 passed 表示分析和独立核验通过。'
                '各组报告记录轮次、参考坐标系、统计口径与单位。</p><ul>' + ''.join(entries) + '</ul></html>')
        pending = results / '.index.html.tmp'
        pending.write_text(page, encoding='utf-8')
        pending.replace(results / 'index.html')

def doctor():
    import cv2,numpy,scipy,matplotlib,plotly
    require(sys.version_info >= (3,10),'Python>=3.10 required.')
    require(cv2.__version__=='4.11.0' and hasattr(cv2,'aruco'),'Frozen Ego detectors require OpenCV contrib 4.11.0.')
    report=dict(python=sys.version.split()[0],opencv=cv2.__version__,numpy=numpy.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,plotly=plotly.__version__)
    for kind in ('1080','1200'):
        from ego_frozen_optimized_profile import validate
        from analyze_ego_stereo import load_config
        from tempfile import TemporaryDirectory
        profile=read(ROOT/'configs/detector_profiles.json')['ego_optimized_'+kind+'_v1']
        cfg=dict(source_directory='.',derived_directory='.',output_directory='.',board_config=BOARD_CONFIG,
                 camera_pose_defaults=profile['camera_pose_defaults'],eyes=profile['eyes'],frozen_optimized_profile=profile['frozen_optimized_profile'])
        with TemporaryDirectory() as temp:
            f=Path(temp)/'profile.json';save(f,cfg);validate(load_config(f))
    report['both_frozen_detector_profiles']='passed';print(json.dumps(report,indent=2));return report

def main(argv=None):
    from portable_workers import parse_workers

    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    sub.add_parser('doctor',help='Check environment and both frozen detector profiles.')
    t=sub.add_parser('template',help='Create a dataset description and empty run folder.');t.add_argument('--type',choices=['gopro','ego_stereo'],required=True);t.add_argument('--output',required=True,type=Path)
    board_template = sub.add_parser('board-template', help='Write a measured AprilGrid configuration template.')
    board_template.add_argument('--output', required=True, type=Path)
    for cmd in ('check','import','run'):
        p=sub.add_parser(cmd);p.add_argument('--dataset',type=Path,required=cmd!='run');p.add_argument('--name')
        p.add_argument('--board-config', type=Path, help='Custom AprilGrid JSON inside the dataset (default: board.json or built-in board).')
        if cmd == 'check':
            p.add_argument('--preview', action='store_true', help='Sample original video to report board-tag coverage.')
        if cmd == 'run':
            p.add_argument('--workers', type=parse_workers,
                           help='Parallel recording workers for video scans and Ego PnP (default: up to four).')
    p=sub.add_parser('verify');p.add_argument('--name',required=True)
    args=ap.parse_args(argv)
    from portable_progress import Progress
    progress = Progress(save) if args.command in ('import', 'run', 'verify') else None
    try:
        if args.command=='doctor':doctor()
        elif args.command=='board-template':
            dest = args.output.expanduser().resolve()
            require(not dest.exists(), f'Board template already exists: {dest}')
            board = calibration_board()
            save(dest, {key: value for key, value in board.items() if key not in ('pitch_mm', 'active_extent_mm')})
            print(f'BOARD_TEMPLATE {dest}')
        elif args.command=='template':
            dest=args.output.expanduser().resolve();require(not (dest/'dataset.json').exists(),'dataset.json already exists; template will not overwrite it.')
            template=read(ROOT/'examples'/args.type/'dataset.json');save(dest/'dataset.json',template);(dest/'runs/01').mkdir(parents=True,exist_ok=True)
            print('Created '+str(dest/'dataset.json')+'; fill device information and add original recordings. See docs/INPUT_FORMAT.md.')
        elif args.command=='check':
            folder,m,files,details=validate_dataset(args.dataset, board_config=args.board_config)
            summary = dict(status='input_structure_passed', type=m['type'], name=args.name or dataset_run_name(folder, m, files),
                           runs=details, input_files=len(files),
                           calibration_board=dict(batch_board(m), config_file=str(batch_board_path(folder, m))),
                           calibration_options=TIMING_DEFAULTS | m.get('calibration_options', {}))
            if m.get('automatic_ego_parameters'):
                summary.update(tracker_serial=m['tracker_serial'], device_uuid=m['device_uuid'],
                               stations=m['stations'], reference_station=m['reference_station'],
                               detector_profile=m['detector_profile'], stereo=m['stereo'],
                               keyframes_per_run=m['keyframes_per_run'] or 'detected during execution')
            if m.get('automatic_gopro_parameters'):
                summary.update(camera_id=m['camera_id'], camera_serial=m['camera_serial'],
                               tracker_serial=m['tracker_serial'], stations=m['stations'],
                               reference_station=m['reference_station'], intrinsics_file=m['intrinsics_file'],
                               keyframes_per_run=m['keyframes_per_run'] or 'detected during execution',
                               keyframe_count_source=('calibration.json' if m.get('calibration_options', {}).get('expected_keyframes')
                                                      else 'robot holds' if m['keyframes_per_run'] else 'video plateaus'),
                               robot_runs=sorted(m['robot_sources']), robot_skip_reason=m['robot_skip_reason'])
            if args.preview:
                from calibration_preview import preview
                summary['video_preview'] = preview(folder, details, m, batch_board(m), summary['calibration_options'])
            summary['note'] = 'PnP, synchronization, motion observability and quality gates are checked during execution.'
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        elif args.command=='import':
            board = {'board_config': args.board_config} if args.board_config is not None else {}
            name = import_dataset(args.dataset, args.name, progress, **board)
            print('Imported '+name)
            print(f'RESULT_DIR {result_directory(name)}')
        elif args.command=='run':
            dataset = args.dataset if args.dataset is not None or args.name else ROOT / 'testdata'
            require(dataset is not None or args.board_config is None, '--board-config requires importing a dataset.')
            board = {'board_config': args.board_config} if args.board_config is not None else {}
            name = import_dataset(dataset, args.name, progress, **board) if dataset is not None else args.name
            if dataset is None:
                record = ROOT / 'data' / safe_id(name) / 'import_manifest.json'
                if record.is_file():
                    saved = read(record)['dataset']
                    print_calibration_board(batch_board(saved), batch_board_path(record.parent / 'source', saved))
            execute(name, progress=progress, workers=args.workers)
        elif args.command=='verify':
            record = ROOT / 'data' / safe_id(args.name) / 'import_manifest.json'
            if record.is_file():
                saved = read(record)['dataset']
                print_calibration_board(batch_board(saved), batch_board_path(record.parent / 'source', saved))
            execute(args.name, True, progress)
        return 0
    except KeyboardInterrupt:
        if progress:
            progress.publish('interrupted')
        return 130
    except (ValueError, KeyError, OSError, AssertionError, ET.ParseError, ImportError, subprocess.SubprocessError) as ex:
        if progress:
            progress.detail = str(ex)
            progress.publish('failed')
        print('ERROR: '+str(ex),file=sys.stderr);return 2

if __name__=='__main__':sys.exit(main())
