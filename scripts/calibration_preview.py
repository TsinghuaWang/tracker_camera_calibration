"""Read-only board and Tracker stop hints before the full calibration."""

import json

import cv2
import numpy as np

from legacy_c1.extract_static_keyframes import segments
from portable_workers import open_video


def tracker_stop_hints(file, serial, minimum):
    timestamps, stable = [], []
    with file.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            timestamps.append(int(row['capture_monotonic_ns']))
            pose = row['devices'].get(serial, {}).get('raw') or {}
            valid = pose.get('tracking_result') == 200 and all(
                pose.get(key) for key in ('connected', 'usable', 'pose_valid'))
            linear = pose.get('velocity_m_s')
            angular = pose.get('angular_velocity_rad_s')
            stable.append(bool(valid and linear is not None and angular is not None
                               and np.linalg.norm(linear) <= .02 and np.linalg.norm(angular) <= .05))
    ns = np.asarray(timestamps, dtype=np.int64)
    times = (ns - ns[0]) * 1e-9
    holds = segments(np.asarray(stable), times, minimum=minimum)
    return [dict(start_s=round(float(times[a]), 3), duration_s=round(float(times[b] - times[a]), 3))
            for a, b in holds]


def preview(folder, details, dataset, board, timing):
    params = cv2.aruco.DetectorParameters()
    params.markerBorderBits = board['marker_border_bits']
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board['dictionary']))
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    low, high = board['tag_id_range_inclusive']
    by_run = []
    for row in details:
        capture = open_video(folder / row['video'])
        samples = []
        try:
            size = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            indices = np.unique((np.linspace(.15, .85, 5) * max(size - 1, 0)).astype(int))
            for frame_index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                ok, image = capture.read()
                if not ok:
                    continue
                halves = np.split(image, 2, axis=1) if dataset['type'] == 'ego_stereo' else [image]
                observed = []
                for half in halves:
                    _, ids, _ = detector.detectMarkers(cv2.cvtColor(half, cv2.COLOR_BGR2GRAY))
                    tags = set() if ids is None else {int(tag) for tag in ids.ravel() if low <= tag <= high}
                    observed.append(len(tags))
                samples.append(dict(pts_s=capture.get(cv2.CAP_PROP_POS_MSEC) / 1000, observed_tags_by_video_half=observed))
        finally:
            capture.release()
        holds = tracker_stop_hints(folder / row['tracker_poses'], dataset['tracker_serial'],
                                   timing['minimum_static_duration_seconds'])
        by_run.append(dict(run=row['run'], video_samples=samples, tracker_static_candidates=holds))
    return dict(status='sampled', runs=by_run,
                note='Sampled video tag visibility and Tracker-only stop hints. Full video/Tracker alignment and interior pose selection happen during run.')
