#!/usr/bin/env python3
"""Audit and extract unrectified side-by-side Ego recordings without inventing Tracker pairing.

Camera-only stages remain usable when per-run Tracker input is duplicated or unconfirmed.
The metric fisheye PnP implementation is the project's existing reviewed implementation.
"""
import argparse
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import cv2
import numpy as np
from portable_progress import emit
import ego_round_selection as rounds
from portable_workers import open_video, run_rounds
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from legacy_c1 import estimate_camera_poses as pnp
from legacy_c1 import extract_static_keyframes as static


def read(p):
    from portable_paths import rebase
    return rebase(json.loads(Path(p).read_text()))


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def relative(p):
    return str(Path(p).resolve().relative_to(ROOT))


def excluded_keyframes(c, eye):
    """Global batch exclusions plus explicit eye-specific exclusions, without renumbering."""
    return sorted(set(c.get('excluded_keyframe_numbers', [])) |
                  set(c['eyes'][eye].get('excluded_keyframe_numbers', [])))


def eye_exclusion_reason(c, eye):
    reasons = []
    if c.get('excluded_keyframe_numbers'):
        reasons.append(c.get('exclusion_reason', 'Global user exclusion'))
    if c['eyes'][eye].get('excluded_keyframe_numbers'):
        reasons.append(c['eyes'][eye].get('exclusion_reason', 'Eye-specific user exclusion'))
    return '; '.join(reasons) or c.get('exclusion_reason', 'No exclusions')


def detector(board, opts):
    d = cv2.aruco.DetectorParameters()
    d.markerBorderBits = board['marker_border_bits']
    d.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    d.cornerRefinementWinSize = opts['corner_refinement_window_max_px']
    d.relativeCornerRefinmentWinSize = opts['corner_refinement_relative_cell_size']
    d.cornerRefinementMaxIterations = opts['corner_refinement_max_iterations']
    d.cornerRefinementMinAccuracy = opts['corner_refinement_accuracy_px']
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    # OpenCV 4.11 ships this family with maxCorrectionBits=0. Keep that historical
    # default unless a camera-specific experiment explicitly enables bounded decoding.
    if 'aprilgrid_max_correction_bits' in opts:
        bits = opts['aprilgrid_max_correction_bits']
        if not isinstance(bits, int) or isinstance(bits, bool) or not 0 <= bits <= 2:
            raise ValueError('Camera-specific AprilGrid correction must be an integer in [0,2]')
        dictionary.maxCorrectionBits = bits
        d.errorCorrectionRate = 1.0
    return cv2.aruco.ArucoDetector(dictionary, d)


def load_config(path, *, restore_selection=True):
    c = read(path)
    c['_config_path'] = Path(path).resolve()
    c['_source'] = ROOT / c['source_directory']
    c['_derived'] = ROOT / c['derived_directory']
    c['_out'] = ROOT / c['output_directory']
    c['_board'] = read(ROOT / c['board_config'])
    c['_defaults'] = read(ROOT / c['camera_pose_defaults'])
    c.setdefault('config_key',Path(path).stem.removeprefix('pipeline_'))
    c.setdefault('source_batch',c['config_key'][:10])
    if c.get('automatic_ego_parameters'):
        # The solver consumes the fixed-rig model through its existing configuration fields.
        c['user_confirmations'] = c['acquisition_assumptions']
    if restore_selection and (c['_out'] / 'ego_preparation.json').is_file():
        rounds.restore(c)
        resolve_automatic_keyframes(c)
    return c


def recording(c,run):
    entry=c.get('source_recordings',{}).get(run)
    if entry:return ROOT/entry['video'],ROOT/entry['tracker_directory']
    src=c['_source']/run
    videos=list(src.glob('*.mp4'))+list(src.glob('*.MP4'))
    if len(videos)!=1:raise ValueError(f'{src}: expected exactly one source video')
    return videos[0],src

def source_job_path(c,run,source_directory):
    """Original job may live beside a normalized Tracker directory after migration."""
    value=c.get('source_recordings',{}).get(run,{}).get('job_file')
    return ROOT/value if value else source_directory/'job.json'


def source_job_document(c,run,source_directory):
    """Adapt only export schema fields; original project/job bytes stay untouched."""
    from ego_source_job import load_source_job

    path = source_job_path(c, run, source_directory)
    allow_unbound = (path.name == 'project.json' and c.get('verify_eye_mapping_before_handeye')
                     and c.get('actual_eye_order') in ('left_right', 'right_left'))
    try:
        job, fields = load_source_job(path, source_directory / 'manifest.json',
                                      c['tracker_serial'], c['device_uuid'], allow_unbound,
                                      use_xml_mapping=c.get('automatic_ego_parameters', False))
    except (ValueError, KeyError) as ex:
        raise ValueError(f'{run}: {ex}') from ex
    if fields:
        job['project_export_adapter'] = dict(
            original_file=relative(path), original_sha256=sha(path), fields_adapted=fields,
            recorded_eye_order_available=job['eye_order'] is not None,
            note='Actual metric camera parameters come from the batch XML. The optical mapping is verified independently.',
        )
    return job


def configuration_directory(c):
    return ROOT/c.get('configuration_directory','configs/cameras/ego')


def eye_configuration_path(c,eye,reference):
    return configuration_directory(c)/f'pipeline_{c["config_key"]}_{eye}_{reference}.json'


def audit(c):
    out = c['_out']
    rows = []
    for run in c['runs']:
        emit('audit', len(rows), len(c['runs']), f'第 {run} 轮，核验设备、视频和文件 SHA256')
        video,src=recording(c,run)
        cap = cv2.VideoCapture(str(video))
        info = dict(width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    fps=cap.get(cv2.CAP_PROP_FPS), frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
        if [info['width'],info['height']] != c.get('source_video_size',[3840,1080]):
            raise ValueError(f'Unexpected SBS resolution: {info}')
        info['duration_seconds'] = info['frame_count'] / info['fps']
        files = []
        job_file=source_job_path(c,run,src)
        for p in sorted(set(src.iterdir())|{video,job_file}):
            if p.is_file():
                item=dict(path=relative(p), bytes=p.stat().st_size, sha256=sha(p))
                if p==job_file:item['role']='job.json'
                files.append(item)
        job = source_job_document(c,run,src)
        meta = read(src / 'metadata.json')
        rows.append(dict(run=run, video=relative(video),tracker_directory=relative(src),video_properties=info, files=files,
                         capture_id=meta.get('capture_id', job.get('capture_id')), job_id=job.get('id'),
                         tracker_serial=job.get('tracker_serial'), recorded_eye_order=job['eye_order']))
    emit('audit', len(rows), len(c['runs']), '已核对各轮来源，检查重复采集')
    duplicates = []
    for name in ['poses.jsonl', 'metadata.json', 'timings.jsonl', 'job.json', 'manifest.json']:
        groups = {}
        for r in rows:
            f = next(x for x in r['files'] if x.get('role',Path(x['path']).name) == name)
            groups.setdefault(f['sha256'], []).append(r['run'])
        duplicates.extend(dict(filename=name, sha256=h, runs=runs) for h, runs in groups.items() if len(runs) > 1)
    blocked = any(d['filename'] == 'poses.jsonl' for d in duplicates)
    result = dict(status='tracker_pairing_unconfirmed' if blocked else 'awaiting_sync_verification', runs=rows,
                  duplicate_files=duplicates, independent_tracker_streams=len({next(x['sha256'] for x in r['files'] if x['path'].endswith('/poses.jsonl')) for r in rows}),
                  handeye_blocked=blocked,
                  reason='Distinct videos have identical Tracker streams; no per-run Tracker correspondence is established.' if blocked else None,
                  configuration_sha256=sha(c['_config_path']), intrinsics_sha256=sha(ROOT / c['intrinsics_source']),
                  software=dict(opencv=cv2.__version__, numpy=np.__version__),
                  code_hashes={relative(p):sha(p) for p in [Path(__file__), Path(pnp.__file__), Path(static.__file__)]})
    current = out / 'input_audit.json'
    if current.exists():
        previous = current.read_bytes()
        archive = out / 'input_audits' / f'{hashlib.sha256(previous).hexdigest()}.json'
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_bytes(previous)
    save(current, result)
    print(json.dumps(dict(stage='audit', independent_tracker_streams=result['independent_tracker_streams'], handeye_blocked=blocked)), flush=True)
    return result


def coarse_pose(image, det, intr):
    """10 Hz diagnostic center-grid pose; metric PnP is solved separately at keyframes."""
    corners, ids, _ = det.detectMarkers(image)
    centers = np.full((36, 2), np.nan)
    rv = np.full(3, np.nan)
    rays, obj = [], []
    if ids is not None:
        K, D = np.array(intr['camera_matrix']), np.array(intr['dist_coeffs'])
        for cs, idx in zip(corners, ids.ravel()):
            if not 0 <= idx < 36:
                continue
            cs = cs.reshape(4, 2).astype(float)
            centers[idx] = cs.mean(axis=0)
            u = cv2.fisheye.undistortPoints(cs.reshape(4, 1, 2), K, D).reshape(4, 2)
            h = np.c_[u, np.ones(4)]
            q = np.cross(np.cross(h[0], h[2]), np.cross(h[1], h[3]))
            rays.append(q[:2] / q[2])
            obj.append([idx % 6, idx // 6, 0.])
        if len(obj) >= 6:
            good, r, t = cv2.solvePnP(np.array(obj), np.array(rays), np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
            if good and t[2, 0] > 0:
                pr = cv2.projectPoints(np.array(obj), r, t, np.eye(3), None)[0].reshape(-1, 2)
                rms = np.sqrt(np.mean(np.sum((pr - rays)**2, axis=1))) * K[0, 0]
                if rms < 3:
                    rv = r.ravel()
    return centers, rv


def scan(c, audit_result, select_stops=True):
    """Decode once per video, use left optical eye for scene flow and stop detection."""
    det = detector(c['_board'], c['_defaults']['pose_estimation'])
    # Legacy flow scans the right video half. New XML may label that cam1;
    # select the matching intrinsics by actual half, not by old optical label.
    eye = next(v for v in c['eyes'].values() if v['video_half']=='right')
    intr = eye['intrinsics']
    for row in audit_result['runs']:
        run, video = row['run'], ROOT / row['video']
        dest = c['_derived'] / 'scan' / run
        cache = dest / 'video_motion.npz'
        independent=c['_derived']/'scene_scan'/run/'scene_motion.npz'
        if c.get('scene_only_cache') and not independent.exists():
            raise ValueError(f'{run}: complete scene-only cache before metric scan; do not substitute a different image-aspect flow')
        if c.get('scene_only_cache') and independent.exists():
            # Stored original corners allow metric rotation diagnostics with the NEW K/D,
            # without using old intrinsics or decoding/scanning this video twice.
            srcmeta=read(independent.parent/'source.json')
            assert srcmeta['sha256']==next(x['sha256'] for x in row['files'] if x['path']==row['video'])
            with np.load(independent) as zz:z=dict(zz)
            K,D=np.array(intr['camera_matrix']),np.array(intr['dist_coeffs'])
            rv=np.full((len(z['t']),3),np.nan)
            for k,cs in enumerate(z['tag_corners_original_px']):
                ids=np.flatnonzero(np.isfinite(cs).all(axis=(1,2)))
                if len(ids)<6:continue
                rays=[]
                for tag in ids:
                    u=cv2.fisheye.undistortPoints(cs[tag].reshape(4,1,2),K,D).reshape(4,2);h=np.c_[u,np.ones(4)];q=np.cross(np.cross(h[0],h[2]),np.cross(h[1],h[3]));rays.append(q[:2]/q[2])
                obj=np.array([[tag%6,tag//6,0.] for tag in ids]);ok,r,tv=cv2.solvePnP(obj,np.array(rays),np.eye(3),None,flags=cv2.SOLVEPNP_ITERATIVE)
                if ok and tv[2,0]>0:
                    pr=cv2.projectPoints(obj,r,tv,np.eye(3),None)[0].reshape(-1,2)
                    if np.sqrt(np.mean(np.sum((pr-rays)**2,axis=1)))*K[0,0]<3:rv[k]=r.ravel()
            dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(cache,t=z['t'],frame_index=z['frame_index'],fps=z['fps'],scene_flow_px_s=z['scene_flow_px_s'],feature_count=z['feature_count'],centers=z['centers'],rvec=rv,all_frame_pts_seconds=z['all_frame_pts_seconds'])
            save(dest/'signature.json',dict(video_sha256=srcmeta['sha256'],intrinsics_sha256=sha(ROOT/c['intrinsics_source']),source_corners_sha256=sha(independent),code_sha256=sha(__file__)))
            print(f'SCAN {run}: reconstructed {np.isfinite(rv).all(axis=1).sum()} coarse rotations from stored corners/new K,D',flush=True)
            continue
        sig = dict(video_sha256=next(x['sha256'] for x in row['files'] if x['path'] == row['video']),
                   config_sha256=sha(c['_config_path']), code_sha256=sha(__file__))
        if cache.exists() and (dest / 'signature.json').exists() and read(dest / 'signature.json') == sig:
            print(f'SCAN {run}: cached', flush=True)
            continue
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round(fps / c['extraction']['scan_hz']))
        smalls, centers, rotations, times, indices = [], [], [], [], []
        i = 0;all_pts=[]
        while cap.grab():
            all_pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)*.001)
            if i % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    raise RuntimeError(f'{video} decode failed at frame {i}')
                gray = cv2.cvtColor(frame[:, 1920:3840], cv2.COLOR_BGR2GRAY)
                cs, rv = coarse_pose(gray, det, intr)
                smalls.append(cv2.resize(gray, (640, 360)))
                centers.append(cs)
                rotations.append(rv)
                times.append(cap.get(cv2.CAP_PROP_POS_MSEC) * .001)
                indices.append(i)
            i += 1
        cap.release()
        times = np.array(times)
        if not np.all(np.diff(times) > 0):
            raise ValueError(f'{run}: nonmonotonic video presentation timestamps')
        flow = np.full(len(times), np.nan)
        counts = np.zeros(len(times), int)
        for k in range(2, len(smalls) - 2):
            a, b = smalls[k - 2], smalls[k + 2]
            pts = cv2.goodFeaturesToTrack(a, maxCorners=400, qualityLevel=.015, minDistance=8, blockSize=7)
            if pts is None:
                continue
            nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(21, 21), maxLevel=3)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, winSize=(21, 21), maxLevel=3)
            good = ok.ravel().astype(bool) & ok2.ravel().astype(bool) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.)
            counts[k] = good.sum()
            if counts[k] >= 30:
                flow[k] = np.median(np.linalg.norm((nxt - pts).reshape(-1, 2)[good], axis=1)) * 3 / (times[k + 2] - times[k - 2])
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, t=times, frame_index=indices, fps=fps, scene_flow_px_s=flow,
                            feature_count=counts, centers=centers, rvec=rotations,all_frame_pts_seconds=np.array(all_pts))
        save(dest / 'signature.json', sig)
        print(json.dumps(dict(stage='scan', run=run, samples=len(times), valid_coarse_poses=int(np.isfinite(rotations).all(axis=1).sum()))), flush=True)
    if select_stops:detect_stops(c)


def write_page(p, title, introduction, figures):
    p.parent.mkdir(parents=True, exist_ok=True)
    blocks = [f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{html.escape(title)}</title>',
              '<style>body{font:16px/1.7 system-ui;margin:30px;color:#24384a}p{max-width:1200px}a{color:#126c9b}</style>',
              f'<h1>{html.escape(title)}</h1>', introduction]
    for i, (caption, fig) in enumerate(figures):
        blocks += [f'<p>{caption}</p>', fig.to_html(full_html=False, include_plotlyjs=True if i == 0 else False,
                                                  config=dict(displaylogo=False, scrollZoom=True))]
    p.write_text('\n'.join(blocks) + '</html>')


def scene_return_validation(c, run, z, segments):
    """Opt-in boundary-only image test when tags cannot verify the initial/return pose."""
    video,_=recording(c,run);cap=cv2.VideoCapture(str(video));images=[];indices=[]
    for a,b in segments:
        index=int(z['frame_index'][(a+b)//2]);cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,image=cap.read()
        if not ok:raise RuntimeError(f'{run}: boundary frame{index} failed')
        half=image[:,image.shape[1]//2:];images.append(cv2.resize(cv2.cvtColor(half,cv2.COLOR_BGR2GRAY),(640,400)));indices.append(index)
    cap.release();initial=images[0]
    points=cv2.goodFeaturesToTrack(initial,maxCorners=500,qualityLevel=.015,minDistance=8,blockSize=7)
    if points is None:raise ValueError(f'{run}: no image features for independent boundary verification')
    scale=next(iter(c['eyes'].values()))['intrinsics']['image_size'][0]/640
    diagnostics=[]
    for i,current in enumerate(images):
        nxt,ok,_=cv2.calcOpticalFlowPyrLK(initial,current,points,None,winSize=(31,31),maxLevel=4)
        row=dict(source_video_frame_index=indices[i],scene_feature_return_passed=False)
        if nxt is not None:
            back,ok2,_=cv2.calcOpticalFlowPyrLK(current,initial,nxt,None,winSize=(31,31),maxLevel=4)
            good=ok.ravel().astype(bool)&ok2.ravel().astype(bool)&(np.linalg.norm((back-points).reshape(-1,2),axis=1)<.75)
            a,b=points.reshape(-1,2)[good],nxt.reshape(-1,2)[good];row['scene_tracked_points']=len(a)
            if len(a)>=50:
                H,mask=cv2.findHomography(a,b,cv2.RANSAC,1.0)
                if H is not None:
                    H=H/H[2,2];inliers=mask.ravel().astype(bool);shift=np.linalg.norm(b-a,axis=1)*scale
                    angle=float(np.rad2deg(np.arctan2(H[1,0]-H[0,1],H[0,0]+H[1,1])));sv=np.linalg.svd(H[:2,:2],compute_uv=False)
                    row.update(scene_homography_inlier_fraction=float(inliers.mean()),scene_median_original_px_shift=float(np.median(shift)),scene_p95_original_px_shift=float(np.percentile(shift,95)),scene_inplane_angle_deg=angle,scene_affine_singular_values=sv.tolist())
                    row['scene_feature_return_passed']=bool(inliers.mean()>=.8 and np.median(shift)<10 and np.percentile(shift,95)<20 and abs(angle)<2 and np.all((sv>.98)&(sv<1.02)))
        diagnostics.append(row)
    dest=c['_out']/'camera_only/boundary_verification';dest.mkdir(parents=True,exist_ok=True)
    save(dest/f'{run}.json',dict(run=run,video=relative(video),video_sha256=sha(video),image_half='video_right',intrinsics_used=False,initial_frame_index=indices[0],diagnostics=diagnostics,
         criteria='Boundary-only, no pose fabrication:>=50 bidirectional LK tracks (back-error<.75 small px), homography1small-px RANSAC inlier fraction>=.8; median original displacement<10px/P95<20px; inplane angle<2deg; affine singular values in(.98,1.02). Choose first passed plateau after video half. No forced plateau count or relaxed PnP acceptance.'))
    cv2.imwrite(str(dest/f'{run}_start_return.jpg'),np.vstack([initial,images[-1]]))
    print('BOUNDARY IMAGE CHECK',run,[(i+1,round(r.get('scene_median_original_px_shift',1e6),3),r['scene_feature_return_passed']) for i,r in enumerate(diagnostics)],flush=True)
    return diagnostics


def detect_stops(c):
    all_rows, figures = [], []
    opts = c['extraction']
    for index, run in enumerate(c['runs']):
        emit('stops', index, len(c['runs']), f'第 {run} 轮，查找中途停留与返回姿态')
        try:
            with np.load(c['_derived'] / 'scan' / run / 'video_motion.npz') as z:
                t, raw, fps = z['t'], z['scene_flow_px_s'], float(z['fps'])
                flow = median_filter(np.nan_to_num(raw, nan=1e6), size=3)
                segments = static.segments(flow < opts['static_flow_threshold_px_s'], t, minimum=opts['minimum_static_duration_seconds'])
                if not segments:
                    raise rounds.RoundDataError(f'{run}: no reliable static segments in the video')
                # Stopping the recording may split the returned waiting pose into several pieces.
                # Locate the first late plateau whose image geometry matches the initial pose;
                # keep every later plateau as a boundary record, never as a calibration pose.
                ia, ib = segments[0]
                initial_centers = np.full((36, 2), np.nan)
                for tag in range(36):
                    cc = z['centers'][ia:ib+1, tag]
                    cc = cc[np.isfinite(cc).all(axis=1)]
                    if len(cc):
                        initial_centers[tag] = np.median(cc, axis=0)
                initial_rv = z['rvec'][ia:ib+1]
                initial_rv = initial_rv[np.isfinite(initial_rv).all(axis=1)]
                if not len(initial_rv) and not opts.get('allow_scene_feature_return_validation',False):
                    raise rounds.RoundDataError(f'{run}: no reliable initial image rotation for return detection')
                R0 = Rotation.from_rotvec(initial_rv).mean() if len(initial_rv) else None
                diagnostics = []
                for k,(a,b) in enumerate(segments):
                    q=(a+b)//2
                    delta=np.linalg.norm(z['centers'][q]-initial_centers,axis=1)
                    finite=np.isfinite(delta)
                    rv=z['rvec'][q]
                    angle=float(np.rad2deg((R0.inv()*Rotation.from_rotvec(rv)).magnitude())) if R0 is not None and np.isfinite(rv).all() else None
                    shift=float(np.median(delta[finite])) if finite.sum()>=6 else None
                    diagnostics.append(dict(common_tags=int(finite.sum()), median_initial_tag_shift_px=shift, rotation_to_initial_deg=angle))
                candidates=[k for k,d in enumerate(diagnostics) if k>0 and t[segments[k][0]]>t[-1]/2
                            and d['median_initial_tag_shift_px'] is not None and d['median_initial_tag_shift_px']<10
                            and d['rotation_to_initial_deg'] is not None and d['rotation_to_initial_deg']<2]
                boundary_method='tag_position_and_coarse_rotation'
                # A noisy/low-coverage first return plateau can fail the tag test
                # while a later stop-disturbance passes. A count mismatch triggers
                # the existing independent image check; the count never selects a
                # boundary or substitutes a missing observation.
                expected = (c.get('expected_keyframes_override') if c.get('automatic_ego_parameters')
                            else c.get('detected_keyframes'))
                count_mismatch = bool(candidates) and expected is not None and min(candidates) - 1 != expected
                if (not candidates or count_mismatch) and opts.get('allow_scene_feature_return_validation',False):
                    extra=scene_return_validation(c,run,z,segments)
                    for d,q in zip(diagnostics,extra):d.update(q)
                    scene_candidates=[k for k,d in enumerate(diagnostics) if k>0 and t[segments[k][0]]>t[-1]/2 and d['scene_feature_return_passed']]
                    if scene_candidates and (not candidates or min(scene_candidates)<min(candidates)):
                        candidates=scene_candidates
                        boundary_method='independent_scene_feature_return_validation'
                if not candidates:
                    raise rounds.RoundDataError(f'{run}: cannot identify return to initial pose; inspect before selection')
                return_segment=min(candidates)
                for d in diagnostics:d['boundary_verification_method']=boundary_method
                records = []
                for k, (a, b) in enumerate(segments):
                    mid = float((t[a] + t[b]) / 2)
                    frame = int(np.argmin(abs(z['all_frame_pts_seconds']-mid))) if 'all_frame_pts_seconds' in z else int(round(mid*fps))
                    pts=float(z['all_frame_pts_seconds'][frame]) if 'all_frame_pts_seconds' in z else frame/fps
                    records.append(dict(segment=k + 1, kind='initial' if k == 0 else 'return' if k == return_segment else 'post_return' if k>return_segment else 'keyframe',
                                        keyframe=k if 0<k<return_segment else None,
                                        plateau_start_video_s=float(t[a]), plateau_end_video_s=float(t[b]),
                                        plateau_midpoint_video_s=mid, frame_index=frame, video_time_seconds=pts,
                                        tracker_pairing_status='not_used_by_video_stop_detection', return_detection=diagnostics[k]))
                count=return_segment-1
                all_rows.append(dict(run=run, static_segment_count=len(records), interior_keyframe_count=count, records=records,
                                     boundary_verification_method=boundary_method,
                                     boundary_policy=('Initial segment excluded. Return is first late plateau with >=6 common tags, median initial tag shift<10px and coarse rotation difference<2deg. All later pieces excluded and preserved; inspect contact sheets.' if boundary_method=='tag_position_and_coarse_rotation' else 'Initial segment excluded. Return independently validated by whole-scene bidirectional feature tracking and near-identity homography; see camera_only/boundary_verification. No forced count or PnP quality relaxation. All post-return records preserved.')))
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=t, y=np.where(raw < 1e5, raw, np.nan), name='视频右半场景特征流 / 原始像素速度', line=dict(color='#377ca3')))
                fig.add_hline(y=opts['static_flow_threshold_px_s'], line_dash='dash', annotation_text='静止阈值')
                for r in records:
                    fig.add_vrect(x0=r['plateau_start_video_s'], x1=r['plateau_end_video_s'], fillcolor='#38a170', opacity=.12, line_width=0)
                    fig.add_vline(x=r['video_time_seconds'], line_color='#d77b22', line_width=1,
                                  annotation_text=str(r['keyframe']) if r['keyframe'] else r['kind'])
                fig.update_layout(title=f'{run}轮：{len(records)}个候选静止段，{count}个中途姿态',
                                  xaxis_title='本视频呈现时间 / s', yaxis_title='场景特征流 / px/s', yaxis_range=[0, 40], height=420)
                method_note=('与起始画面标签匹配（≥6共同标签、中位位移&lt;10px、粗角差&lt;2°）' if boundary_method=='tag_position_and_coarse_rotation' else '独立整场景图像特征核验（≥50双向轨迹、RANSAC内点≥80%、原像素位移中位数&lt;10/P95&lt;20、面内角&lt;2°、仿射奇异值0.98–1.02；详见boundary_verification目录），没有放宽正式PnP门限')
                figures.append((f'{run}轮。蓝线为视频右半按原比例缩到640宽图上的双向LK特征位移中位数，再乘原单目宽/640恢复像素尺度；时间差约0.4s。绿色为连续低速≥{opts["minimum_static_duration_seconds"]}s的候选段，橙线取该段中点最近视频帧。返回段位于视频后半段，采用{method_note}；返回后的静止片段全部排除并保留记录。', fig))
        except rounds.RoundDataError as error:
            rounds.reject(c, run, '静止段', error)
    save(c['_derived'] / 'static_segments.json', dict(runs=all_rows, extraction=opts))
    emit('stops', len(c['runs']), len(c['runs']), '中途停留逐轮检查完成')
    write_page(c['_out'] / 'camera_only/static_segments.html', f'Ego {len(c["runs"])}轮：视频静止段检测',
               f'<p>本页仅使用视频；Tracker配对与同步以标准关键帧manifest和批次总览为准。轮次为{c["runs"]}，图中数字是本轮中途关键姿态编号。各轮t=0分别为视频起点，不代表跨轮同步。缺失光流不判为静止，不强制凑姿态数量。排除编号{c.get("excluded_keyframe_numbers",[])}仍保留视频记录，不参与手眼。</p>', figures)
    print(json.dumps(dict(stage='stops', counts={r['run']:r['interior_keyframe_count'] for r in all_rows})), flush=True)


def resolve_automatic_keyframes(c):
    if not c.get('automatic_ego_parameters'):
        return
    segments = read(c['_derived'] / 'static_segments.json')['runs']
    counts = {row['run']: row['interior_keyframe_count'] for row in segments if row['run'] in c['runs']}
    if set(counts) != set(c['runs']) or len(set(counts.values())) != 1 or min(counts.values()) < 4:
        raise ValueError(f'All Ego rounds need the same sequence of at least four interior stops: {counts}')
    c['detected_keyframes'] = next(iter(counts.values()))


def qualify_static_rounds(c):
    if not c.get('skip_failed_rounds'):
        resolve_automatic_keyframes(c)
        return
    retained = rounds.require_two(c)
    segments = read(c['_derived'] / 'static_segments.json')['runs']
    counts = {row['run']: row['interior_keyframe_count'] for row in segments if row['run'] in retained}
    if set(counts) != set(retained):
        raise ValueError(f'Missing static segment records for {set(retained) - set(counts)}')
    for run, count in counts.items():
        if count < 4:
            rounds.reject(c, run, '静止段', rounds.RoundDataError(f'仅识别到 {count} 个中途停留，至少需要 4 个'),
                          detected_keyframes=count)
    retained = rounds.require_two(c)
    expected = c.get('detected_keyframes')
    if c.get('automatic_ego_parameters') and c.get('expected_keyframes_override') is None:
        expected, frequency = Counter(counts[run] for run in retained).most_common(1)[0]
        if 2 * frequency <= len(retained):
            raise ValueError(f'无法从各轮识别出一致的中途停留序列：{counts}')
    for run in retained:
        if counts[run] != expected:
            rounds.reject(c, run, '静止段', rounds.RoundDataError(f'识别到 {counts[run]} 个中途停留，本批应为 {expected} 个'),
                          detected_keyframes=counts[run], expected_keyframes=expected)
    rounds.require_two(c)
    c['detected_keyframes'] = expected


def camera_round(c, run_record, update, detector_override=None):
    from ego_aprilgrid_detector import build_detector, configuration_for_eye
    from ego_camera_pose_quality import solve_pose_with_quality

    run = run_record['run']
    video, _ = recording(c, run)
    cap = open_video(video)
    summaries = []
    try:
        for eye_index, (eye, opts) in enumerate(c['eyes'].items()):
            eye_name = '左目' if eye == 'left_optical' else '右目'
            update(eye_index / len(c['eyes']), f'第 {run} 轮 · {eye_name}，准备角点检测')
            eye_c=configuration_for_eye(c,eye)
            config=dict(eye_c['_defaults'],board=c['_board'])
            if opts.get('pose_estimation_override'):
                det = build_detector(eye_c)
            else:
                det = detector_override if detector_override is not None else detector(c['_board'], c['_defaults']['pose_estimation'])
            dest = c['_derived'] / 'camera_poses' / eye / run
            dest.mkdir(parents=True, exist_ok=True)
            K, D = np.array(opts['intrinsics']['camera_matrix'], float), np.array(opts['intrinsics']['dist_coeffs'], float)
            size = tuple(opts['intrinsics']['image_size'])
            Kn = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, size, np.eye(3), balance=1., new_size=size)
            mx, my = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Kn, size, cv2.CV_32FC1)
            poses, thumbs = [], []
            records = run_record['records']
            for frame_index, rec in enumerate(records):
                update((eye_index + frame_index / len(records)) / len(c['eyes']),
                       f'第 {run} 轮 · {eye_name}，角点与位姿 {frame_index + 1}/{len(records)}')
                label = f'keyframe_{rec["keyframe"]:02d}' if rec['keyframe'] else f'{rec["kind"]}_{rec["segment"]:02d}'
                cap.set(cv2.CAP_PROP_POS_FRAMES, rec['frame_index'])
                ok, frame = cap.read()
                if not ok:
                    raise rounds.RoundDataError(f'{run} frame {rec["frame_index"]} decode failed')
                a, b = opts['video_x_range']
                image = frame[:, a:b]
                result, obs = solve_pose_with_quality(image, det, config, K, D)
                if hasattr(det, 'last_diagnostics'):
                    result['detection_trace'] = det.last_diagnostics
                rect = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                cv2.imwrite(str(dest / f'{label}_original.png'), image)
                cv2.imwrite(str(dest / f'{label}_rectified.jpg'), rect, [cv2.IMWRITE_JPEG_QUALITY, 95])
                annotated = pnp.overlay(rect, obs, Kn, result)
                cv2.imwrite(str(dest / f'{label}_overlay.jpg'), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if obs is not None:
                    obj, pix, used, x = obs
                    un = cv2.fisheye.undistortPoints(pix.reshape(-1, 1, 2), K, D, P=Kn).reshape(-1, 2)
                    predicted = cv2.projectPoints(obj, x[:3], x[3:], Kn, None)[0].reshape(-1, 2)
                    result['rectified_reprojection_rms_px'] = float(np.sqrt(np.mean(np.sum((predicted[used]-un[used])**2, axis=1))))
                result.update(rec, eye=eye, run=run, source_video=relative(video),
                              original_image=relative(dest / f'{label}_original.png'),
                              original_image_sha256=sha(dest / f'{label}_original.png'))
                poses.append(result)
                thumb = cv2.resize(annotated, (480, 270))
                cv2.putText(thumb, f'{run}/{label} {rec["video_time_seconds"]:.3f}s', (8, 260), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 80, 0), 1, cv2.LINE_AA)
                thumbs.append(thumb)
            ncols = 4
            canvas = np.full((((len(thumbs)+ncols-1)//ncols)*270, ncols*480, 3), 245, np.uint8)
            for i, thumb in enumerate(thumbs):
                canvas[(i//ncols)*270:(i//ncols+1)*270, (i%ncols)*480:(i%ncols+1)*480] = thumb
            cv2.imwrite(str(dest / 'contact_sheet.jpg'), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
            pending = dest / 'poses.tmp.json'
            save(pending, dict(run=run, eye=eye, original_intrinsics=opts['intrinsics'],
                                         rectified_intrinsics=dict(camera_matrix=Kn.tolist(), dist_coeffs=[0]*5),
                                         poses=poses, board=c['_board'], code_sha256=sha(pnp.__file__),
                                         tracker_pairing_status='not_used_by_camera_only_pnp'))
            pending.replace(dest / 'poses.json')
            good = sum(pose['status'] == 'ok' for pose in poses)
            excluded = set(excluded_keyframes(c, eye))
            interior_good = sum(pose['kind'] == 'keyframe' and pose['status'] == 'ok'
                                and pose['keyframe'] not in excluded for pose in poses)
            summaries.append(dict(stage='camera', run=run, eye=eye, total=len(poses), good=good,
                                  usable_interior_poses=interior_good))
            update((eye_index + 1) / len(c['eyes']),
                   f'第 {run} 轮 · {eye_name}，完成角点与位姿，有效 {good}/{len(poses)} 帧')
    finally:
        cap.release()
    return summaries


def camera(c, detector_override=None, *, workers=1, detector_factory=None):
    segments = [row for row in read(c['_derived'] / 'static_segments.json')['runs'] if row['run'] in c['runs']]
    if detector_override is not None and (workers != 1 or detector_factory is not None):
        raise ValueError('A detector instance can only be used in the serial camera stage.')

    def process(run_record, update):
        private_detector = detector_factory(c) if detector_factory is not None else detector_override
        try:
            return camera_round(c, run_record, update, private_detector)
        except rounds.RoundDataError as error:
            if not c.get('skip_failed_rounds'):
                raise
            return error

    for segment, result in zip(segments, run_rounds(segments, workers, 'pnp', process)):
        if isinstance(result, rounds.RoundDataError):
            rounds.reject(c, segment['run'], '双目位姿', result)
        else:
            for summary in result:
                print(json.dumps(summary), flush=True)
            usable = {summary['eye']: summary['usable_interior_poses'] for summary in result}
            if c.get('skip_failed_rounds') and any(count < 4 for count in usable.values()):
                rounds.reject(c, segment['run'], '双目位姿',
                              rounds.RoundDataError(f'每目至少需要 4 个有效中途位姿，本轮 {usable}'),
                              usable_poses_by_eye=usable)
    c['runs'] = rounds.require_two(c)
    camera_report(c)


def axes(fig, T, length_m=.06, name='坐标轴', showlegend=False):
    p = T[:3, 3] * 1000
    for k, color in enumerate(['#d64b43', '#39a16c', '#3a71c1']):
        q = p + T[:3, k] * length_m * 1000
        fig.add_trace(go.Scatter3d(x=[p[0], q[0]], y=[p[1], q[1]], z=[p[2], q[2]],
                                   mode='lines', line=dict(color=color, width=3), name=f'{name} {"XYZ"[k]}',
                                   legendgroup=f'{name}_{k}', showlegend=showlegend,
                                   hovertemplate=f'{name} +{"XYZ"[k]}，轴长{length_m*1000:g}mm<extra></extra>'))


def camera_report(c):
    all_poses, figures, stereo, summaries = {}, [], [], []
    colors = ['#2675a9', '#ee8232', '#28a075', '#9561b3', '#c34455']
    for eye in c['eyes']:
        fig = go.Figure()
        axes(fig, np.eye(4), .12, '标定板原点', True)
        fig.add_trace(go.Scatter3d(x=[0,412.5,412.5,0,0], y=[0,0,412.5,412.5,0], z=[0]*5,
                                   mode='lines', line=dict(color='#555555'), name='标定板有效边界'))
        records_by_run = {}
        links = []
        for ri, run in enumerate(c['runs']):
            folder = c['_derived'] / 'camera_poses' / eye / run
            records = read(folder / 'poses.json')['poses']
            for p in records:
                if p['status'] != 'ok':
                    reasons=[]
                    ids=p.get('used_tag_ids',[])
                    rows={i//c['_board']['columns'] for i in ids}
                    cols={i%c['_board']['columns'] for i in ids}
                    if len(ids)<4: reasons.append(f'Only {len(ids)} used tags; require >=4')
                    if len(rows)<2: reasons.append(f'Used tags span {len(rows)} board row(s); require >=2')
                    if len(cols)<2: reasons.append(f'Used tags span {len(cols)} board column(s); require >=2')
                    if p.get('reprojection_rms_px',0)>2: reasons.append('Retained-corner reprojection RMS exceeds 2px')
                    if p.get('minimum_corner_depth_m',1)<=0: reasons.append('Nonpositive board corner depth')
                    p['failure_reasons']=reasons or [p['status']]
            saved=read(folder / 'poses.json')
            saved['poses']=records
            save(folder / 'poses.json',saved)
            analytical_records=[p for p in records if p.get('kind')!='keyframe' or p.get('keyframe') not in c.get('analysis_excluded_keyframe_numbers',[])]
            all_poses[(eye, run)] = analytical_records
            good = [p for p in analytical_records if p['kind'] == 'keyframe' and p['status'] == 'ok']
            records_by_run[run] = {p['keyframe']:p for p in good}
            xyz = np.array([p['camera_position_in_board_m'] for p in good]) * 1000
            fig.add_trace(go.Scatter3d(x=xyz[:,0], y=xyz[:,1], z=xyz[:,2], mode='markers+text',
                                      text=[str(p['keyframe']) for p in good], name=f'{run}轮 / {len(good)}个有效中途帧',
                                      marker=dict(size=4, color=colors[ri % len(colors)]), textposition='top center'))
            for p in good:
                axes(fig, np.array(p['T_board_camera']), .04, f'{run}轮关键帧{p["keyframe"]}')
            rms = [p['reprojection_rms_px'] for p in good]
            summaries.append(dict(eye=eye, run=run, intended_interior_count=sum(p['kind']=='keyframe' for p in records),
                                  valid_pnp_count=sum(p['kind']=='keyframe' and p['status']=='ok' for p in records), analysis_valid_pnp_count=len(good), analysis_excluded_keyframe_numbers=c.get('analysis_excluded_keyframe_numbers',[]),failed_keyframes=[p['keyframe'] for p in records if p['kind']=='keyframe' and p['status']!='ok'],
                                  median_reprojection_rms_px=float(np.median(rms)) if rms else None,
                                  max_reprojection_rms_px=float(max(rms)) if rms else None))
            link = os.path.relpath(folder / 'contact_sheet.jpg', c['_out'] / 'camera_only')
            links.append(f'<a href="{html.escape(link)}">{run}轮矫正/投影缩略图</a>')
        fig.update_layout(title=f'{eye}：相机原点与朝向，相对于固定标定板', height=780,
                          scene=dict(aspectmode='data', xaxis_title='板 X / mm', yaxis_title='板 Y / mm', zaxis_title='板 Z / mm'))
        figures.append((f'{eye}。颜色区分本批{len(c["runs"])}轮，数字为本轮中途关键帧编号；散点是T_board_camera的平移。细红/绿/蓝线为相机+X/+Y/+Z方向，长度40mm；板原点轴长120mm。数据来自每个停留段中点附近的一张视频帧，不是时间平均的相机位姿。未连接首尾，不做轮间刚体配准。<br>'+' · '.join(links), fig))
        std_rows = []
        keynums = sorted(set().union(*(set(d) for d in records_by_run.values())))
        for k in keynums:
            used = [(run, d[k]) for run,d in records_by_run.items() if k in d]
            pos = np.array([p['camera_position_in_board_m'] for _,p in used]) * 1000
            s = pos.std(axis=0, ddof=1) if len(pos)>1 else np.full(3,np.nan)
            cov = np.cov(pos.T, ddof=1) if len(pos)>1 else None
            std_rows.append(dict(keyframe=k, runs=[run for run,_ in used], n=len(pos), mean_position_mm=pos.mean(axis=0).tolist(),
                                 std_sample_xyz_mm=s.tolist() if len(pos)>1 else None,
                                 std_sample_3d_mm=float(np.linalg.norm(s)) if len(pos)>1 else None,
                                 covariance_sample_mm2=cov.tolist() if cov is not None else None))
        save(c['_out'] / f'camera_only/{eye}_position_statistics.json', dict(
            status='provisional_keyframe_correspondence_requires_contact_sheet_review',
            definition='Same numbered extracted interior video poses, no alignment; sample variance denominator n-1; sigma3D=sqrt(sigmaX^2+sigmaY^2+sigmaZ^2).',
            limitation='Board fixed across runs per user. Camera-pose noise and physical robot repeatability both contribute. Invalid PnP omitted with explicit run list; no interpolation.', rows=std_rows))
    S = np.array(c['T_right_optical_left_optical'])
    for run in c['runs']:
        left = {p['keyframe']:p for p in all_poses[('left_optical',run)] if p['kind']=='keyframe' and p['status']=='ok'}
        right = {p['keyframe']:p for p in all_poses[('right_optical',run)] if p['kind']=='keyframe' and p['status']=='ok'}
        for k in sorted(left.keys() & right.keys()):
            L, R = np.array(left[k]['T_camera_board']), np.array(right[k]['T_camera_board'])
            predicted = S @ L
            diff = pnp.inv(predicted) @ R
            stereo.append(dict(run=run, keyframe=k, T_right_left_from_independent_pnp=(R @ pnp.inv(L)).tolist(),
                               board_origin_prediction_distance_mm=float(np.linalg.norm(R[:3,3]-predicted[:3,3])*1000),
                               rotation_prediction_difference_deg=float(np.rad2deg(Rotation.from_matrix(diff[:3,:3]).magnitude()))))
    save(c['_out'] / 'camera_only/summary.json', dict(eyes_and_runs=summaries, stereo_checks=stereo,
         stereo_check_definition='For each same video frame, compare independent right-eye board pose C_right with supplied T_right_left @ C_left. Translation is Euclidean distance of predicted board origins in right optical coordinates; rotation is shortest SO(3) angle. These are consistency residuals, not intrinsic training RMS or hand-eye error.',
         handeye_computed=False, tracker_pairing_confirmed=False))
    f = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=['左右目板原点预测距离 / mm','左右目板姿态预测角差 / °'])
    for ri,run in enumerate(c['runs']):
        rr=[p for p in stereo if p['run']==run]
        for k,key in enumerate(['board_origin_prediction_distance_mm','rotation_prediction_difference_deg'],1):
            f.add_trace(go.Scatter(x=[p['keyframe'] for p in rr], y=[p[key] for p in rr], mode='markers+lines', name=f'{run}轮',
                                   legendgroup=run, showlegend=k==1, line=dict(color=colors[ri % len(colors)])), row=k,col=1)
    f.update_layout(height=650, title='提供的双目内外参与本次独立PnP的一致性')
    f.update_xaxes(title_text='中途关键帧编号（不是轮次）', row=2,col=1)
    figures.append(('对同一打包视频帧分别独立PnP得到C_L、C_R，使用提供的S=T_right_left预测C_R*=S C_L。上图为右目中板原点的||t(C_R)-t(C_R*)||，下图为R(C_R*)ᵀR(C_R)最短角。只使用两目均通过质量检查的帧；相同颜色表示同一轮。没有进行Tracker手眼求解。源记录没有证明双目曝光硬同步。', f))
    table='<table border="1" cellpadding="7" style="border-collapse:collapse"><tr><th>光学目</th><th>轮次</th><th>原始PnP通过/原定帧</th><th>纳入本页分析帧</th><th>失败编号</th><th>纳入帧RMS中位数 / px</th><th>纳入帧最大RMS / px</th></tr>'
    for r in summaries:
        table+=f'<tr><td>{r["eye"]}</td><td>{r["run"]}</td><td>{r["valid_pnp_count"]}/{r["intended_interior_count"]}</td><td>{r["analysis_valid_pnp_count"]}</td><td>{r["failed_keyframes"]}</td><td>{r["median_reprojection_rms_px"]:.4f}</td><td>{r["max_reprojection_rms_px"]:.4f}</td></tr>'
    table+=f'</table><p>本页位置分布、残差摘要和双目统计额外排除原编号{c.get("analysis_excluded_keyframe_numbers",[])}；原始PnP通过数如实列出，主动排除不是检测失败，原图和独立PnP记录保留。</p>'
    table+='<p>上述汇总只含本轮通过PnP检查的中途帧，按帧等权计算中位数/最大值，不是合并角点的总体RMS。失败帧原因保留在poses.json；低重投影RMS不能绕过至少两行、两列的空间覆盖要求。用户排除帧仍可保留独立PnP证据，但不进入正式手眼。</p>'
    intro=f'<p><strong>本页是独立视频/PnP分析，正式Tracker配对及手眼见批次总览。</strong></p><p>Ego · {c["source_batch"]} · {c.get("batch_label","")} · 轮次{c["runs"]}；每目尺寸{list(next(iter(c["eyes"].values()))["intrinsics"]["image_size"])}。使用本批XML的各目K与四项fisheye畸变。AprilGrid{c["_board"]["columns"]}×{c["_board"]["rows"]}、标签{c["_board"]["marker_outer_black_edge_mm"]:g}mm、间距{c["_board"]["gap_between_outer_black_edges_mm"]:g}mm。左右目视频半边对应为{[(e,v["video_half"]) for e,v in c["eyes"].items()]}，按本批XML映射。原鱼眼像素检测与亚像素角点，归一化光线IPPE/ITERATIVE初始化，Huber最小二乘优化原鱼眼像素。重投影RMS=√(Σ||预测−实测像素||²/M)，M为保留角点数，上限2px、离群角点阈值3px。显示矫正R=I、balance=1；光学轴X右/Y下/Z前不变。矩阵平移m、图表mm、角度°。跨轮标定板固定经用户确认；位置分布包含PnP及实际重复定位波动，不是绝对精度。失败保留、不补位。</p><p><a href="static_segments.html">停留段与选帧</a> · <a href="summary.json">重投影/双目一致性</a> · <a href="left_optical_position_statistics.json">左目位置方差</a> · <a href="right_optical_position_statistics.json">右目位置方差</a></p>'+table
    latest=c['_out']/'input_audit.json'
    if latest.exists() and not read(latest)['handeye_blocked']:
        intro=intro.replace('当前仅为视频/相机分析。五轮Tracker输入重复，实际对应关系待确认，尚未输出手眼外参。',
            '本页仅展示视频/PnP。Tracker已经更新为五份独立记录；正式手眼与轨迹请看批次总览。')
        intro+=f'<p><a href="../index.html">正式双目—Tracker完整分析</a>。按目手眼排除编号{ {eye:excluded_keyframes(c,eye) for eye in c["eyes"]} }：各目所有参考均应用该目排除；本页独立PnP观测仍保留这些帧，不能把用户排除误称为图像检测失败。</p>'
        summary=read(c['_out']/'camera_only/summary.json')
        summary.update(tracker_pairing_confirmed=(c['_out']/'synchronization_audit.json').exists(),
                       handeye_computed=(c['_out']/'mean_extrinsics_all_references.json').exists(),
                       handeye_report='../index.html',excluded_keyframe_numbers=c.get('excluded_keyframe_numbers',[]),
                       excluded_keyframe_numbers_by_eye={eye:excluded_keyframes(c,eye) for eye in c['eyes']},
                       camera_only_stage_tracker_note='Tracker is not used by independent PnP; current pairing is recorded in standard manifests and synchronization_audit.json')
        save(c['_out']/'camera_only/summary.json',summary)
    write_page(c['_out'] / 'camera_only/index.html', 'Ego双目：关键帧相机位姿与双目一致性', intro, figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--stage', choices=['audit', 'scan', 'camera', 'report', 'camera-only'], default='audit')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    c = load_config(args.config)
    if args.stage in ['audit', 'scan', 'camera-only']:
        a = audit(c)
    if args.stage in ['scan', 'camera-only']:
        scan(c, a)
    if args.stage in ['camera', 'camera-only']:
        camera(c)
    if args.stage=='report':
        camera_report(c)


if __name__ == '__main__':
    main()
