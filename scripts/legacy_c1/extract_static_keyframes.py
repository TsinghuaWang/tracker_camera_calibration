#!/usr/bin/env python3
"""Extract reproducible static camera/tracker pairs from the 19 robot runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.mplconfig'))
import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('手眼标定实验/2026-11-10 - 静态手眼标定-raw/C1')
OUT = Path('手眼标定实验/2026-11-10 - 静态手眼标定-keyframes')


def load_tracker(run, tracker_serial=None, required_tracking_result=None):
    metadata = json.loads((run/'tracker/metadata.json').read_text())
    serial = tracker_serial or metadata['serials'][0]
    records = []
    for line in (run/'tracker/poses.jsonl').open():
        row = json.loads(line)
        device = row['devices'].get(serial)
        if device is None:
            raise ValueError(f'{run}: missing tracker {serial}')
        records.append({k: v for k, v in row.items() if k != 'devices'} | {'device': device})
    ns = np.array([int(r['capture_monotonic_ns']) for r in records], dtype=np.int64)
    assert (np.diff(ns) > 0).all()
    t = (ns-ns[0])*1e-9
    matrices = np.array([r['device']['raw']['matrix'] for r in records])
    valid = np.array([r['device']['raw']['usable'] and r['device']['raw']['pose_valid'] and r['device']['raw']['connected'] for r in records])
    if required_tracking_result is not None:
        valid &= np.array([r['device']['raw'].get('tracking_result') == required_tracking_result for r in records])
    rotations = Rotation.from_matrix(matrices[:, :3, :3])
    v = np.array([np.linalg.norm(r['device']['raw']['velocity_m_s']) for r in records])
    w = np.array([np.linalg.norm(r['device']['raw']['angular_velocity_rad_s']) for r in records])
    return dict(metadata=metadata, serial=serial, records=records, t=t, matrices=matrices, valid=valid,
                rotations=rotations, reported_v=v, reported_w=w)


def save_scan(cache, **arrays):
    pending = cache.with_suffix('.npz.tmp')
    with pending.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(cache)


def scan_video(run, out, force=False, intrinsics=None, marker_border_bits=1, *,
               open_capture=cv2.VideoCapture, scan_hz=10):
    """Sample the AprilTag grid and retain actual presentation times for frame selection."""
    cache = out/'_cache'/f'{run.name}_video.npz'
    video = next(run.glob('video/*/*.MP4'))
    signature = json.dumps(dict(intrinsics=intrinsics, marker_border_bits=marker_border_bits, scan_hz=scan_hz), sort_keys=True)
    if cache.exists() and not force:
        with np.load(cache) as z:
            settings_match = ('all_frame_pts_seconds' in z and 'detector_signature' in z
                              and str(z['detector_signature']) == signature)
            if settings_match and int(z['source_size']) == video.stat().st_size and int(z['source_mtime_ns']) == video.stat().st_mtime_ns:
                return run.name, 'cached'
    intr = intrinsics if intrinsics is not None else json.loads((run/'job.json').read_text())['tracker']['intrinsics']['intrinsics']
    K, D = np.array(intr['camera_matrix']), np.array(intr['dist_coeffs'])
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.markerBorderBits = marker_border_bits
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), detector_params)
    cap = open_capture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise ValueError(f'Run {run.name}: missing video frame rate.')
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps/scan_hz))
    rows = []
    all_pts = []
    i = 0
    while cap.grab():
        all_pts.append(cap.get(cv2.CAP_PROP_POS_MSEC) * .001)
        if i % step:
            i += 1
            continue
        ok, image = cap.retrieve()
        if not ok:
            raise RuntimeError(f'Failed decode {video} frame {i}')
        pts = cap.get(cv2.CAP_PROP_POS_MSEC)*.001
        all_pts[-1] = pts
        # The printed tags fail decoding after downsampling; keep source pixels.
        scale = 1.0
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale)
        cs, ids, _ = detector.detectMarkers(gray)
        centers = np.full((36, 2), np.nan)
        rv, tv, rms = np.full(3, np.nan), np.full(3, np.nan), np.nan
        obj, rays = [], []
        if ids is not None:
            for c, tag in zip(cs, ids.ravel()):
                if not 0 <= tag < 36:
                    continue
                corners = c.reshape(4, 2).astype(float)/scale
                centers[tag] = corners.mean(axis=0)
                u = cv2.fisheye.undistortPoints(corners.reshape(4, 1, 2), K, D).reshape(4, 2)
                h = np.c_[u, np.ones(4)]
                q = np.cross(np.cross(h[0], h[2]), np.cross(h[1], h[3]))
                rays.append(q[:2]/q[2])
                # Observed printed layout: id%6 downward, id//6 rightward.
                obj.append([tag % 6, tag//6, 0.])
        if len(obj) >= 6:
            obj, rays = np.array(obj), np.array(rays)
            good, r, t = cv2.solvePnP(obj, rays, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
            if good and t[2, 0] > 0:
                pr = cv2.projectPoints(obj, r, t, np.eye(3), None)[0].reshape(-1, 2)
                rms = np.sqrt(np.mean(np.sum((pr-rays)**2, axis=1))) * K[0, 0]
                if rms < 3.0:
                    rv, tv = r.ravel(), t.ravel()
        rows.append((i, pts, rv, tv, rms, centers))
        i += 1
    cap.release()
    if not all_pts or not np.isfinite(all_pts).all() or not np.all(np.diff(all_pts) > 0):
        raise ValueError(f'Run {run.name}: missing or nonmonotonic video presentation times.')
    cache.parent.mkdir(parents=True, exist_ok=True)
    save_scan(cache, frame_index=[r[0] for r in rows], t=[r[1] for r in rows],
                        rvec=[r[2] for r in rows], tvec_grid=[r[3] for r in rows],
                        rms_px=[r[4] for r in rows], centers=[r[5] for r in rows], fps=fps, nframes=nframes,
                        source_size=video.stat().st_size, source_mtime_ns=video.stat().st_mtime_ns,
                        detector_signature=signature, all_frame_pts_seconds=all_pts)
    return run.name, f'{len(rows)} samples, {sum(np.isfinite(r[2]).all() for r in rows)} poses'


def rotation_speed(t, rvec, valid, half_window=.2):
    speed = np.full(len(t), np.nan)
    def nearest(query):
        k = np.clip(np.searchsorted(t, query), 1, len(t)-1)
        return np.where(abs(t[k-1]-query) <= abs(t[k]-query), k-1, k)
    left = nearest(t-half_window)
    right = nearest(t+half_window)
    mask = valid[left] & valid[right] & (t >= t[0]+half_window) & (t <= t[-1]-half_window)
    speed[mask] = (Rotation.from_rotvec(rvec[right[mask]]).inv()*Rotation.from_rotvec(rvec[left[mask]])).magnitude()/(t[right[mask]]-t[left[mask]])
    return speed


def video_motion(z):
    t, c = z['t'], z['centers']
    flow = np.full(len(t), np.nan)
    for i in range(2, len(t)-2):
        delta = np.linalg.norm(c[i+2]-c[i-2], axis=1)/(t[i+2]-t[i-2])
        good = np.isfinite(delta)
        if good.sum() >= 6:
            flow[i] = np.median(delta[good])
    return flow


def scan_scene_motion(run, out, force=False, *, open_capture=cv2.VideoCapture):
    """Independent background feature flow also works when tags cannot decode."""
    cache = out/'_cache'/f'{run.name}_scene.npz'
    video = next(run.glob('video/*/*.MP4'))
    if cache.exists() and not force:
        with np.load(cache) as saved:
            if 'source_size' in saved:
                unchanged = int(saved['source_size']) == video.stat().st_size and int(saved['source_mtime_ns']) == video.stat().st_mtime_ns
            else:
                unchanged = video.stat().st_mtime_ns <= cache.stat().st_mtime_ns
            if unchanged and (out/'_cache'/f'{run.name}_video.npz').stat().st_mtime_ns <= cache.stat().st_mtime_ns:
                return run.name, 'scene cached'
    with np.load(out/'_cache'/f'{run.name}_video.npz') as zz:
        indices = zz['frame_index']
        times = zz['t']
    cap = open_capture(str(video))
    pixel_scale = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / 640
    images, i, k = [], 0, 0
    while k < len(indices) and cap.grab():
        if i == indices[k]:
            ok, image = cap.retrieve()
            if not ok:
                raise RuntimeError(f'Failed scene decode: {run.name}, frame {i}')
            images.append(cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (640, 360)))
            k += 1
        i += 1
    cap.release()
    assert len(images) == len(indices)
    flow, counts = np.full(len(images), np.nan), np.zeros(len(images), dtype=int)
    for i in range(2, len(images)-2):
        a, b = images[i-2], images[i+2]
        pts = cv2.goodFeaturesToTrack(a, maxCorners=400, qualityLevel=.015, minDistance=8, blockSize=7)
        if pts is None:
            continue
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(21, 21), maxLevel=3)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, winSize=(21, 21), maxLevel=3)
        valid = ok.ravel().astype(bool) & ok2.ravel().astype(bool) & (np.linalg.norm((back-pts).reshape(-1, 2), axis=1) < 1.)
        counts[i] = valid.sum()
        if valid.sum() >= 30:
            delta = np.linalg.norm((nxt-pts).reshape(-1, 2)[valid], axis=1)*pixel_scale/(times[i+2]-times[i-2])
            flow[i] = np.median(delta)
    save_scan(cache, t=times, scene_flow_px_s=flow, feature_count=counts,
                        source_size=video.stat().st_size, source_mtime_ns=video.stat().st_mtime_ns)
    return run.name, f'scene flow: {np.isfinite(flow).sum()} samples'


def segments(mask, t, minimum=.65):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(i), int(j-1)) for i, j in zip(edges[::2], edges[1::2]) if t[j-1]-t[i] >= minimum]


def align(z, tr):
    vt = z['t']
    vw = rotation_speed(vt, z['rvec'], np.isfinite(z['rvec']).all(axis=1))
    tw = rotation_speed(tr['t'], tr['rotations'].as_rotvec(), tr['valid'])
    # Keep invalid gaps missing: never interpolate across tracker dropouts.
    def objective(offset, scale=1., section=None):
        query = scale*vt+offset
        idx = np.searchsorted(tr['t'], query)
        idx = np.clip(idx, 1, len(tr['t'])-1)
        ok = (query >= tr['t'][0]) & (query <= tr['t'][-1]) & np.isfinite(vw) & np.isfinite(tw[idx]) & np.isfinite(tw[idx-1])
        if section is not None:
            ok &= section
        required = len(vt)*.55 if section is None else np.count_nonzero(section)*.4
        if ok.sum() < required:
            return -1.
        v = vw[ok]/scale
        w = np.interp(query[ok], tr['t'], np.nan_to_num(tw))
        # Limit isolated tracking jumps from dominating the motion match.
        v, w = np.minimum(v, 1.2), np.minimum(w, 1.2)
        return float(np.corrcoef(v, w)[0, 1])
    grid = np.arange(-5, max(15, tr['t'][-1]-vt[-1]+8), .05)
    scores = np.array([objective(x) for x in grid])
    best = grid[np.argmax(scores)]
    fine = np.arange(best-.1, best+.1001, .002)
    fs = np.array([objective(x) for x in fine])
    offset = float(fine[np.argmax(fs)])
    # Affine fit reported diagnostically; use only if data support drift.
    affine = [(objective(o, s), o, s) for s in np.arange(.995, 1.0051, .0005)
              for o in np.arange(offset-.2, offset+.2001, .01)]
    score_a, offset_a, scale_a = max(affine)
    half_offsets = []
    half_grid = np.arange(offset-.4, offset+.4001, .002)
    for section in [vt < vt[-1]/2, vt >= vt[-1]/2]:
        hs = [objective(x, section=section) for x in half_grid]
        half_offsets.append(float(half_grid[np.argmax(hs)]))
    alternative = scores[np.abs(grid-offset) > 1.]
    return dict(offset_seconds=offset, scale=1., correlation=objective(offset),
                first_half_offset_seconds=half_offsets[0], second_half_offset_seconds=half_offsets[1],
                best_correlation_outside_1s=float(alternative.max()),
                affine_diagnostic=dict(offset_seconds=float(offset_a), scale=float(scale_a), correlation=float(score_a)),
                offset_grid=grid, correlation_grid=scores, video_w=vw, tracker_w=tw)


def inspect(run, out, tracker_serial=None, required_tracking_result=None, *,
            static_flow_threshold_px_s=4., minimum_static_duration_seconds=.65):
    with np.load(out/'_cache'/f'{run.name}_video.npz') as zz:
        z = dict(zz)
    tr = load_tracker(run, tracker_serial=tracker_serial, required_tracking_result=required_tracking_result)
    sync = align(z, tr)
    tag_flow = video_motion(z)
    with np.load(out/'_cache'/f'{run.name}_scene.npz') as scene:
        assert np.allclose(scene['t'], z['t'])
        flow = scene['scene_flow_px_s']
    z['tag_flow'] = tag_flow
    vals = np.nan_to_num(flow, nan=1e6)
    vals = median_filter(vals, size=3)
    static = vals < static_flow_threshold_px_s
    seg = segments(static, z['t'], minimum_static_duration_seconds)
    valid_flow = vals[vals < 1e6]
    print(json.dumps(dict(run=run.name, sync={k:v for k,v in sync.items() if not isinstance(v,np.ndarray)},
                          flow_percentiles=np.percentile(valid_flow, [5,25,50,75,90]).tolist() if len(valid_flow) else [],
                          stops=[dict(start=round(float(z['t'][i]),3), end=round(float(z['t'][j]),3),
                                      midpoint=round(float((z['t'][i]+z['t'][j])/2),3)) for i,j in seg]), ensure_ascii=False), flush=True)
    return z, tr, sync, flow, seg


def transform4(matrix):
    T = np.eye(4)
    T[:3] = matrix
    return T.tolist()


def choose_frame(z, tr, sync, interval, half_window=.25):
    start, end = (float(z['t'][x]) for x in interval)
    mid = (start+end)/2
    pts = z.get('all_frame_pts_seconds')
    if pts is None:
        pts = np.arange(int(z['nframes'])) / float(z['fps'])
    bounds = (start + sync['offset_seconds'], end + sync['offset_seconds'])
    minimum = 3 if end - start < .65 else 1
    for margin, strong in [(.2, True), (.2, False), (.05, True), (.05, False)]:
        margin = min(margin, (end - start) / 4)
        candidates = np.flatnonzero((pts >= start + margin) & (pts <= end - margin))
        if not len(candidates):
            candidates = np.flatnonzero((pts >= start) & (pts <= end))
        candidates = candidates[np.argsort(abs(pts[candidates] - mid))]
        for frame in candidates:
            query = pts[frame] + sync['offset_seconds']
            k = int(np.searchsorted(tr['t'], query))
            neighbors = [x for x in [k-1, k] if 0 <= x < len(tr['t'])]
            if not neighbors:
                continue
            j = min(neighbors, key=lambda x: abs(tr['t'][x]-query))
            if not tr['valid'][j] or abs(tr['t'][j]-query) > .025:
                continue
            if len(pose_window_indices(tr, j, query, bounds, half_window)) < minimum:
                continue
            nearby = abs(tr['t']-tr['t'][j]) <= .12
            if strong and (nearby.sum() < 8 or not tr['valid'][nearby].all()):
                continue
            status = 'paired' if strong else 'paired_near_tracker_dropout'
            if margin < .2:
                status += '_edge_of_conservative_plateau'
            return int(frame), j, dict(selection_status=status,
                                      plateau_start_video_s=start, plateau_end_video_s=end,
                                      plateau_midpoint_video_s=mid,
                                      conservative_plateau_margin_s=float(min(pts[frame]-start, end-pts[frame])),
                                      midpoint_shift_s=float(pts[frame]-mid))
    return int(np.argmin(abs(pts - mid))), None, dict(selection_status='missing_valid_tracker',
                                               plateau_start_video_s=start, plateau_end_video_s=end,
                                               plateau_midpoint_video_s=mid, midpoint_shift_s=0.)


def pose_window_indices(tr, j, query, bounds, half_window):
    times = tr['t']
    lower, upper = max(bounds[0], query - half_window), min(bounds[1], query + half_window)
    if not lower <= times[j] <= upper:
        return np.array([], dtype=int)
    left = right = j
    while left > 0 and times[left-1] >= lower and tr['valid'][left-1] and times[left]-times[left-1] < .05:
        left -= 1
    while right+1 < len(times) and times[right+1] <= upper and tr['valid'][right+1] and times[right+1]-times[right] < .05:
        right += 1
    return np.arange(left, right + 1)


def average_pose(tr, j, query, bounds, half_window=.25):
    indices = pose_window_indices(tr, j, query, bounds, half_window)
    assert len(indices)
    m = tr['matrices'][indices]
    pos = m[:, :3, 3]
    rots = Rotation.from_matrix(m[:, :3, :3])
    avg_R = rots.mean()
    mean = np.eye(4)
    mean[:3, :3] = avg_R.as_matrix()
    mean[:3, 3] = pos.mean(axis=0)
    return dict(T_raw_tracker_mean=mean.tolist(), sample_count=len(indices),
                first_source_sample_index=tr['records'][indices[0]]['sample_index'],
                last_source_sample_index=tr['records'][indices[-1]]['sample_index'],
                actual_window_tracker_s=[float(tr['t'][indices[0]]), float(tr['t'][indices[-1]])],
                position_std_population_mm=(pos.std(axis=0)*1000).tolist(),
                position_rms_about_mean_mm=float(np.sqrt(np.mean(np.sum((pos-pos.mean(axis=0))**2, axis=1)))*1000),
                rotation_rms_about_mean_deg=float(np.sqrt(np.mean(np.rad2deg((avg_R.inv()*rots).magnitude())**2))))


def sync_plot(run, outdir, z, tr, sync, flow, seg, selected, static_flow_threshold_px_s=4.):
    fig, ax = plt.subplots(3, 1, figsize=(13, 8.5), constrained_layout=True)
    ax[0].plot(z['t'], np.rad2deg(sync['video_w']), label='Video board rotation', lw=1.2)
    ax[0].plot(tr['t']-sync['offset_seconds'], np.rad2deg(sync['tracker_w']), label='Tracker rotation (aligned)', lw=.9, alpha=.7)
    ax[0].set(ylabel='Angular speed (deg/s)', ylim=(0, 90), xlim=(0, float(z['t'][-1])),
              title=f"Run {run.name}: tracker_t = video_t + {sync['offset_seconds']:.3f} s; correlation = {sync['correlation']:.4f}")
    ax[0].legend(loc='upper right')
    ax[1].plot(z['t'], flow, lw=1, label='Scene feature motion')
    ax[1].plot(z['t'], z['tag_flow'], lw=.7, alpha=.5, label='Multi-tag check (where available)')
    ax[1].axhline(static_flow_threshold_px_s, c='#777777', lw=.8, linestyle='--',
                  label=f'Static threshold: {static_flow_threshold_px_s:g} px/s')
    for a, b in seg:
        ax[1].axvspan(z['t'][a], z['t'][b], alpha=.12, color='#269462')
    for n, x in enumerate(selected, 1):
        t = x['video_pts_seconds']
        ax[1].axvline(t, color='#ce6a24', lw=.7)
        ax[1].text(t, 19, str(n), ha='center', fontsize=8)
    ax[1].set(ylabel='Board image motion (px/s)', ylim=(0, 24), xlim=(0, float(z['t'][-1])))
    ax[1].legend(loc='upper left', bbox_to_anchor=(0, 1.17), ncol=3, fontsize=8)
    ax[2].plot(tr['t']-sync['offset_seconds'], tr['valid'].astype(int), color='#4472a1', lw=.8)
    for x in selected:
        ax[2].axvline(x['video_pts_seconds'], color='#ce6a24', lw=.7)
    ax[2].set(ylabel='Tracker valid', yticks=[0, 1], ylim=(-.1, 1.2), xlabel='Video presentation time (s)', xlim=(0, float(z['t'][-1])))
    for a in ax:
        a.grid(alpha=.2)
    fig.savefig(outdir/'synchronization.png', dpi=150)
    plt.close(fig)


def extract_run(run, out, selection, camera_id='C1', expected_keyframes=12, minimum_sync_correlation=.9, marker_border_bits=1, tracker_serial=None, camera_subdirectory=None, required_tracking_result=None, *,
                static_flow_threshold_px_s=4., minimum_static_duration_seconds=.65, tracker_mean_half_window_seconds=.25):
    z, tr, sync, flow, seg = inspect(run, out, tracker_serial=tracker_serial, required_tracking_result=required_tracking_result,
                                   static_flow_threshold_px_s=static_flow_threshold_px_s,
                                   minimum_static_duration_seconds=minimum_static_duration_seconds)
    if len(seg) != expected_keyframes + 2:
        raise ValueError(f'Run {run.name}: expected {expected_keyframes + 2} physical plateaus ({expected_keyframes} interior + boundaries), detected {len(seg)}; inspect before selecting')
    if not np.isfinite(sync['correlation']) or sync['correlation'] < minimum_sync_correlation:
        raise ValueError(f'Run {run.name}: weak synchronization: {sync["correlation"]}')
    if selection == 'interior':
        use = list(enumerate(seg))[1:-1]
    elif selection == 'exclude-initial':
        use = list(enumerate(seg))[1:]
    elif selection == 'exclude-final':
        use = list(enumerate(seg))[:-1]
    else:
        use = list(enumerate(seg))
    dest = out/(camera_id if camera_subdirectory is None else camera_subdirectory)/run.name
    (dest/'frames').mkdir(parents=True, exist_ok=True)
    (dest/'poses').mkdir(exist_ok=True)
    (dest/'boundary_check').mkdir(exist_ok=True)
    video = next(run.glob('video/*/*.MP4'))
    cap = cv2.VideoCapture(str(video))
    params = cv2.aruco.DetectorParameters(); params.markerBorderBits = marker_border_bits
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
    selected, thumbs, boundary_rows = [], [], []
    work = [(number, plateau, interval, None) for number, (plateau, interval) in enumerate(use, 1)]
    if selection == 'interior':
        work += [(0, 0, seg[0], 'start'), (0, len(seg)-1, seg[-1], 'end')]
    for number, plateau, interval, boundary in work:
        frame, j, info = choose_frame(z, tr, sync, interval, tracker_mean_half_window_seconds)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES))-1 != frame:
            raise RuntimeError(f'Frame decode/seek mismatch: {video}, {frame}')
        pts = float(cap.get(cv2.CAP_PROP_POS_MSEC))*.001
        expected_pts = float(z['all_frame_pts_seconds'][frame]) if 'all_frame_pts_seconds' in z else frame/float(z['fps'])
        if not np.isfinite(pts) or abs(pts - expected_pts) >= .002:
            raise ValueError(f'Inconsistent video timestamp for {run.name} frame {frame}: {pts} vs {expected_pts}')
        query = pts+sync['offset_seconds']
        image_name = f'frames/keyframe_{number:02d}.png' if boundary is None else f'boundary_check/{boundary}.png'
        assert cv2.imwrite(str(dest/image_name), image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        row = dict(run=run.name, keyframe=number, physical_plateau_index1=plateau+1,
                   video_source=str(video.resolve()), video_frame_index0=frame, video_pts_seconds=pts,
                   video_fps=float(z['fps']), image_file=image_name,
                   tracker_time_target_relative_s=query,
                   time_alignment_offset_s=sync['offset_seconds'], **info)
        _, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        row['decoded_apriltag_ids'] = [] if ids is None else sorted(int(x) for x in ids.ravel())
        row['decoded_apriltag_count'] = len(row['decoded_apriltag_ids'])
        if j is not None:
            rec = tr['records'][j]
            pose = dict(tracker_serial=tr['serial'], source_file=str((run/'tracker/poses.jsonl').resolve()),
                        source_line_index0=j, source_sample_index=rec['sample_index'],
                        capture_monotonic_ns=rec['capture_monotonic_ns'], capture_unix_ns=rec['capture_unix_ns'],
                        timestamp_difference_from_target_ms=float((tr['t'][j]-query)*1000),
                        matrix_convention='row-major homogeneous 4x4, named frame <- tracker; translation meters',
                        T_raw_tracker=transform4(rec['device']['raw']['matrix']),
                        T_standing_tracker=transform4(rec['device']['standing']['matrix']),
                        source_record=rec, static_window_average=average_pose(tr, j, query,
                            [info['plateau_start_video_s']+sync['offset_seconds'], info['plateau_end_video_s']+sync['offset_seconds']],
                            tracker_mean_half_window_seconds))
            row.update(tracker_source_sample_index=rec['sample_index'], tracker_time_relative_s=float(tr['t'][j]),
                       tracker_timestamp_difference_ms=pose['timestamp_difference_from_target_ms'],
                       tracker_position_scatter_rms_mm=pose['static_window_average']['position_rms_about_mean_mm'],
                       tracker_rotation_scatter_rms_deg=pose['static_window_average']['rotation_rms_about_mean_deg'])
        else:
            pose = None
        row['tracker_pose'] = pose
        row['pose_file'] = f'poses/keyframe_{number:02d}.json' if boundary is None else f'boundary_check/{boundary}.json'
        (dest/row['pose_file']).write_text(json.dumps(row, indent=2, ensure_ascii=False)+'\n')
        if boundary is not None:
            row['boundary'] = boundary
            boundary_rows.append(row)
            continue
        selected.append(row)
        thumb = cv2.resize(image, (480, 270))
        label = np.full((34, 480, 3), 245, dtype=np.uint8)
        text = f'{number:02d} | {pts:.3f}s | frame {frame}' + (' | INVALID TRACKER' if pose is None else '')
        cv2.putText(label, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1, cv2.LINE_AA)
        thumbs.append(np.vstack([thumb, label]))
    cap.release()
    # Remove surplus files only from this script's earlier 13-frame trial output.
    for folder, suffix in [('frames', '.png'), ('poses', '.json')]:
        for old in (dest/folder).glob(f'keyframe_*{suffix}'):
            if int(old.stem.rsplit('_', 1)[1]) > len(selected):
                old.unlink()
    while len(thumbs) % 4:
        thumbs.append(np.full_like(thumbs[0], 245))
    contact = np.vstack([np.hstack(thumbs[i:i+4]) for i in range(0, len(thumbs), 4)])
    cv2.imwrite(str(dest/'contact_sheet.jpg'), contact, [cv2.IMWRITE_JPEG_QUALITY, 93])
    simple_sync = {k: v for k, v in sync.items() if not isinstance(v, np.ndarray)}
    manifest = dict(run=run.name, selection=selection, physical_plateau_count=len(seg),
                    keyframe_count=len(selected), tracker_serial=tr['serial'],
                    synchronization=simple_sync, source_job=json.loads((run/'job.json').read_text()),
                    source_export=json.loads((run/'export.json').read_text()),
                    tracker_metadata=tr['metadata'], keyframes=selected, boundary_check=boundary_rows)
    (dest/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
    sync_plot(run, dest, z, tr, sync, flow, seg, selected, static_flow_threshold_px_s)
    print(f'EXTRACT {run.name}: {len(selected)} frames, {sum(x["tracker_pose"] is not None for x in selected)} valid tracker pairs', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--runs', default='all')
    parser.add_argument('--camera', default='C1')
    parser.add_argument('--scan', action='store_true')
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--scan-scene', action='store_true')
    parser.add_argument('--force-scan', action='store_true')
    parser.add_argument('--extract', action='store_true')
    parser.add_argument('--selection', choices=['interior', 'exclude-initial', 'exclude-final', 'all'], default='interior')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    runs = [p for p in sorted(args.input.iterdir()) if p.is_dir() and (p/'job.json').exists()]
    if args.runs != 'all':
        runs = [p for p in runs if p.name in args.runs.split(',')]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.scan:
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(scan_video, r, args.output, args.force_scan) for r in runs]
            for f in as_completed(tasks):
                print('SCAN', *f.result(), flush=True)
    if args.scan_scene:
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(scan_scene_motion, r, args.output, args.force_scan) for r in runs]
            for f in as_completed(tasks):
                print('SCENE', *f.result(), flush=True)
    if args.inspect:
        for r in runs:
            inspect(r, args.output)
    if args.extract:
        for r in runs:
            extract_run(r, args.output, args.selection, camera_id=args.camera)


if __name__ == '__main__':
    main()
