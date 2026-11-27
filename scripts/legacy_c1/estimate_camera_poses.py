#!/usr/bin/env python3
"""Rectify the extracted GoPro frames and estimate metric camera poses from AprilGrid."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent/'.mplconfig'))
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inv(T):
    ans = np.eye(4)
    ans[:3, :3] = T[:3, :3].T
    ans[:3, 3] = -T[:3, :3].T@T[:3, 3]
    return ans


def tag_points(tag, board):
    row, col = divmod(int(tag), board['columns'])
    return (np.c_[np.array(board['board_coordinates']['corner_order_xy_in_tag_size_units'], float), np.zeros(4)]
            * (board['marker_outer_black_edge_mm']/1000)
            + [col*board['pitch_mm']/1000, row*board['pitch_mm']/1000, 0])


def project(obj, x, K, D):
    return cv2.fisheye.projectPoints(np.ascontiguousarray(obj).reshape(-1, 1, 3),
                                     x[:3].reshape(3, 1), x[3:].reshape(3, 1), K, D)[0].reshape(-1, 2)


def solve_pose(image, detector, config, K, D):
    board, opts = config['board'], config['pose_estimation']
    cs, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return dict(status='failed_no_tags'), None
    tags = sorted([(int(i), c.reshape(4, 2).astype(float)) for c, i in zip(cs, ids.ravel()) if 0 <= i < board['rows']*board['columns']])
    found_ids = [i for i, _ in tags]
    result = dict(detected_tag_ids=found_ids, detected_tag_count=len(tags))
    if len(tags) < opts['minimum_tags']:
        return dict(result, status='failed_insufficient_tags'), None
    obj = np.concatenate([tag_points(i, board) for i, _ in tags])
    pixels = np.concatenate([c for _, c in tags])
    point_tags = np.repeat(found_ids, 4)
    normalized = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    _, mask = cv2.findHomography(obj[:, :2], normalized, cv2.RANSAC,
                                  opts['homography_ransac_threshold_px_equivalent']/float(np.mean([K[0,0], K[1,1]])))
    if mask is None:
        return dict(result, status='failed_homography'), None
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < 16:
        return dict(result, status='failed_insufficient_inliers'), None
    p3 = np.ascontiguousarray(obj[inliers])
    p2 = np.ascontiguousarray(normalized[inliers])
    candidates = []
    answer = cv2.solvePnPGeneric(p3, p2, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    if answer[0]:
        candidates.extend(np.r_[r.ravel(), t.ravel()] for r, t in zip(answer[1], answer[2]))
    ok, r, t = cv2.solvePnP(p3, p2, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if ok:
        candidates.append(np.r_[r.ravel(), t.ravel()])
    fits = []
    for initial in candidates:
        f = least_squares(lambda x: (project(obj[inliers], x, K, D)-pixels[inliers]).ravel(), initial,
                          loss='huber', f_scale=opts['huber_scale_px'], max_nfev=150,
                          ftol=1e-11, xtol=1e-11, gtol=1e-11)
        depths = (obj@cv2.Rodrigues(f.x[:3])[0].T+f.x[3:])[:, 2]
        if (depths > 0).all() and f.success:
            rms = float(np.sqrt(np.mean(np.sum((project(obj[inliers], f.x, K, D)-pixels[inliers])**2, axis=1))))
            fits.append((rms, f.x))
    if not fits:
        return dict(result, status='failed_positive_depth_pose'), None
    fits.sort(key=lambda pair: pair[0])
    x = fits[0][1]
    residuals = np.linalg.norm(project(obj, x, K, D)-pixels, axis=1)
    # Recover good points rejected by homography and discard isolated bad corners.
    used = residuals < opts['corner_outlier_threshold_px']
    for _ in range(2):
        if used.sum() < 16:
            return dict(result, status='failed_corner_consensus'), None
        f = least_squares(lambda xx: (project(obj[used], xx, K, D)-pixels[used]).ravel(), x,
                          loss='huber', f_scale=opts['huber_scale_px'], max_nfev=150,
                          ftol=1e-11, xtol=1e-11, gtol=1e-11)
        x = f.x
        residuals = np.linalg.norm(project(obj, x, K, D)-pixels, axis=1)
        used = residuals < opts['corner_outlier_threshold_px']
    used_ids = sorted(int(i) for i in np.unique(point_tags[used]))
    rows = {i//board['columns'] for i in used_ids}
    cols = {i%board['columns'] for i in used_ids}
    rms = float(np.sqrt(np.mean(residuals[used]**2)))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(x[:3])[0], x[3:]
    camera_T = inv(T)
    depths = (obj@T[:3, :3].T+T[:3, 3])[:, 2]
    valid = (len(used_ids) >= opts['minimum_tags'] and len(rows) >= opts['minimum_distinct_rows']
             and len(cols) >= opts['minimum_distinct_columns'] and (depths > 0).all()
             and rms <= opts['maximum_accepted_reprojection_rms_px'])
    alternatives = []
    for cost, alternative in fits[1:]:
        dR = Rotation.from_rotvec(x[:3]).inv()*Rotation.from_rotvec(alternative[:3])
        if dR.magnitude() > np.deg2rad(.1):
            alternatives.append(dict(rms_px=cost, rotation_separation_deg=float(dR.magnitude()*180/np.pi)))
    result.update(status='ok' if valid else 'failed_quality', T_camera_board=T.tolist(), T_board_camera=camera_T.tolist(),
                  camera_position_in_board_m=camera_T[:3, 3].tolist(), R_board_camera=camera_T[:3, :3].tolist(),
                  quaternion_board_camera_xyzw=Rotation.from_matrix(camera_T[:3, :3]).as_quat().tolist(),
                  rvec_camera_board_rad=x[:3].tolist(), tvec_camera_board_m=x[3:].tolist(),
                  used_tag_ids=used_ids, used_corner_count=int(used.sum()), detected_corner_count=len(obj),
                  rejected_corner_count=int((~used).sum()),
                  reprojection_rms_px=rms, reprojection_median_px=float(np.median(residuals[used])),
                  reprojection_p95_px=float(np.percentile(residuals[used], 95)),
                  reprojection_max_used_px=float(residuals[used].max()),
                  reprojection_rms_all_detected_px=float(np.sqrt(np.mean(residuals**2))),
                  minimum_corner_depth_m=float(depths.min()), alternative_pose_candidates=alternatives,
                  observations=dict(object_points_m=obj.tolist(), corners_original_px=pixels.tolist(),
                                    corner_tag_ids=point_tags.tolist(), used_corner_mask=used.tolist(),
                                    reprojection_residuals_original_px=residuals.tolist()))
    return result, (obj, pixels, used, x)


def overlay(rectified, observation, Knew, result):
    ans = rectified.copy()
    if observation is not None:
        obj, _, used, x = observation
        pr = cv2.projectPoints(obj, x[:3], x[3:], Knew, None)[0].reshape(-1, 2)
        for p, good in zip(pr, used):
            cv2.circle(ans, tuple(np.round(p).astype(int)), 3, (20, 190, 30) if good else (0, 0, 255), 1, cv2.LINE_AA)
        cv2.drawFrameAxes(ans, Knew, None, x[:3], x[3:], .08, 3)
    text = f"{result['status']} | tags={result.get('detected_tag_count', 0)} | RMS={result.get('reprojection_rms_px', float('nan')):.3f}px"
    cv2.rectangle(ans, (0, 0), (1050, 44), (250, 250, 250), -1)
    cv2.putText(ans, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (30, 30, 30), 2, cv2.LINE_AA)
    return ans


def plot_poses(dest, poses, extent):
    good = [p for p in poses if p['status'] == 'ok' and p['kind'] == 'keyframe']
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(projection='3d')
    board = np.array([[0,0,0], [extent,0,0], [extent,extent,0], [0,extent,0], [0,0,0]])
    ax.plot(*board.T, c='#555555', label='AprilGrid active area')
    points = [*board]
    for p in good:
        T = np.array(p['T_board_camera'])
        pos = T[:3, 3]
        points.append(pos)
        ax.scatter(*pos, color='#266da7', s=25)
        label_pos = pos.copy()
        if p['keyframe'] == 11:
            label_pos += [-.035,0,.025]
        elif p['keyframe'] == 12:
            label_pos += [.025,0,-.025]
        if p['keyframe'] in [11,12]:
            ax.plot(*np.array([pos,label_pos]).T,color='#777777',lw=.6)
        ax.text(*label_pos, str(p['keyframe']), fontsize=9)
        for k, color in enumerate(['#b64747', '#3e925c', '#456dba']):
            v = T[:3, k]*.04
            ax.quiver(*pos, *v, color=color, arrow_length_ratio=.2, linewidth=.8)
    p = np.array(points)
    middle = (p.max(axis=0)+p.min(axis=0))/2
    radius = max(float(np.ptp(p, axis=0).max())*.65, .1)
    ax.set_xlim(middle[0]-radius, middle[0]+radius)
    ax.set_ylim(middle[1]-radius, middle[1]+radius)
    ax.set_zlim(middle[2]-radius, middle[2]+radius)
    ax.set_box_aspect([1,1,1])
    ax.set(xlabel='Board X (m)', ylabel='Board Y (m)', zlabel='Board Z (m)',
           title=f'Run {dest.name}: {len(good)} camera poses in board coordinates')
    ax.view_init(elev=22, azim=-65)
    ax.legend(loc='upper left')
    fig.savefig(dest/'camera_poses_3d.png', dpi=170, bbox_inches='tight', pad_inches=.3)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('手眼标定实验/camera_pose_config.json'))
    parser.add_argument('--runs', default='all')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = json.loads(args.config.read_text())
    camera_id = config.get('camera_id', 'C1')
    camera_subdirectory = config.get('camera_subdirectory', camera_id)
    source, output = Path(config['input_directory']), Path(config['output_directory'])
    output.mkdir(parents=True, exist_ok=True)
    intr_file = Path(config['intrinsics_file'])
    intr = json.loads(intr_file.read_text())[config['camera_serial']]
    assert intr['distortion_model'] == 'opencv_fisheye'
    K, D = np.array(intr['camera_matrix'], float), np.array(intr['dist_coeffs'], float)
    size = tuple(intr['image_size'])
    assert size == tuple(config['rectification']['output_size'])
    I = np.eye(3)
    Knew = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, size, I,
              balance=config['rectification']['balance'], new_size=size, fov_scale=config['rectification']['fov_scale'])
    mapx, mapy = cv2.fisheye.initUndistortRectifyMap(K, D, I, Knew, size, cv2.CV_32FC1)
    valid = (mapx >= 0)&(mapx < size[0]-1)&(mapy >= 0)&(mapy < size[1]-1)
    cv2.imwrite(str(output/'rectification_valid_mask.png'), valid.astype(np.uint8)*255)
    config['resolved_original_intrinsics'] = intr
    config['resolved_rectified_intrinsics'] = dict(camera_matrix=Knew.tolist(), dist_coeffs=[0,0,0,0,0],
                                                  distortion_model='opencv_pinhole', image_size=list(size))
    config['provenance'] = dict(intrinsics_sha256=sha(intr_file), source_config_sha256=sha(args.config),
                                opencv_version=cv2.__version__)
    (output/'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False)+'\n')
    (output/'intrinsics_rectified.json').write_text(json.dumps(config['resolved_rectified_intrinsics'], indent=2)+'\n')
    params = cv2.aruco.DetectorParameters()
    params.markerBorderBits = config['board']['marker_border_bits']
    params.cornerRefinementMethod = getattr(cv2.aruco, config['pose_estimation']['corner_refinement'])
    params.cornerRefinementWinSize = config['pose_estimation']['corner_refinement_window_max_px']
    params.relativeCornerRefinmentWinSize = config['pose_estimation']['corner_refinement_relative_cell_size']
    params.cornerRefinementMaxIterations = config['pose_estimation']['corner_refinement_max_iterations']
    params.cornerRefinementMinAccuracy = config['pose_estimation']['corner_refinement_accuracy_px']
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
    summaries, csv_rows = [], []
    for mpath in sorted((source/camera_subdirectory).glob('*/manifest.json')):
        run = mpath.parent.name
        if args.runs != 'all' and run not in args.runs.split(','):
            continue
        original = json.loads(mpath.read_text())
        serials = [x['serial'] for x in original['source_job']['cameras'].values()]
        assert config['camera_serial'] in serials, (mpath, serials, config['camera_serial'])
        dest = output/camera_subdirectory/run
        for sub in ['rectified', 'overlays', 'camera_poses', 'boundary_check']:
            (dest/sub).mkdir(parents=True, exist_ok=True)
        work = [(x, 'keyframe') for x in original['keyframes']]
        if config['process_boundary_check_images']:
            work += [(x, 'boundary_check') for x in original['boundary_check']]
        poses, thumbs = [], []
        for row, kind in work:
            key = f'keyframe_{row["keyframe"]:02d}' if kind == 'keyframe' else Path(row['image_file']).stem
            ipath = mpath.parent/row['image_file']
            image = cv2.imread(str(ipath))
            assert image.shape[:2][::-1] == size
            assert sha(ipath) == row['image_sha256'], f'Source image changed: {ipath}'
            rectified = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            result, observation = solve_pose(image, detector, config, K, D)
            stem = 'rectified' if kind == 'keyframe' else 'boundary_check'
            rectpath = f'{stem}/{key}.png'
            overpath = f'overlays/{key}.jpg' if kind == 'keyframe' else f'boundary_check/{key}_overlay.jpg'
            posepath = f'camera_poses/{key}.json' if kind == 'keyframe' else f'boundary_check/{key}_pose.json'
            cv2.imwrite(str(dest/rectpath), rectified, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            annotated = overlay(rectified, observation, Knew, result)
            cv2.imwrite(str(dest/overpath), annotated, [cv2.IMWRITE_JPEG_QUALITY, 94])
            result.update(run=run, keyframe=row['keyframe'], kind=kind, source_image=str(ipath.resolve()),
                          source_image_sha256=sha(ipath), source_tracker_pair_json=str((mpath.parent/row['pose_file']).resolve()),
                          video_frame_index0=row['video_frame_index0'], video_pts_seconds=row['video_pts_seconds'],
                          tracker_pose=row['tracker_pose'], translation_unit='m', quaternion_order='xyzw',
                          transform_convention='p_camera = T_camera_board @ p_board; p_board = T_board_camera @ p_camera',
                          rectified_image=rectpath, overlay_image=overpath, pose_file=posepath)
            if observation is not None:
                obj, pixels, used, x = observation
                ur = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), K, D, P=Knew).reshape(-1, 2)
                rp = cv2.projectPoints(obj, x[:3], x[3:], Knew, None)[0].reshape(-1, 2)
                result['reprojection_rms_rectified_px'] = float(np.sqrt(np.mean(np.sum((ur[used]-rp[used])**2, axis=1))))
                assert np.allclose(np.array(result['T_camera_board'])@np.array(result['T_board_camera']), np.eye(4), atol=1e-10)
            (dest/posepath).write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
            poses.append(result)
            if kind == 'keyframe':
                thumb = cv2.resize(annotated, (480,270))
                label = np.full((30,480,3), 245, dtype=np.uint8)
                cv2.putText(label, f'{row["keyframe"]:02d} | {row["video_pts_seconds"]:.3f}s | RMS {result.get("reprojection_rms_px",float("nan")):.3f}px',
                            (8,21), cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1,cv2.LINE_AA)
                thumbs.append(np.vstack([thumb,label]))
            flat = dict(run=run, keyframe=row['keyframe'], kind=kind, status=result['status'],
                         tags=result.get('detected_tag_count',0), used_corners=result.get('used_corner_count',0),
                         reprojection_rms_original_px=result.get('reprojection_rms_px'),
                         reprojection_p95_original_px=result.get('reprojection_p95_px'),
                         video_pts_seconds=row['video_pts_seconds'],
                         pose_file=str((dest/posepath).relative_to(output)),
                         rectified_image=str((dest/rectpath).relative_to(output)))
            p = result.get('camera_position_in_board_m', [None]*3)
            q = result.get('quaternion_board_camera_xyzw', [None]*4)
            flat.update(dict(zip(['camera_board_x_m','camera_board_y_m','camera_board_z_m'],p)))
            flat.update(dict(zip(['qx','qy','qz','qw'],q)))
            csv_rows.append(flat)
        while len(thumbs) % 4: thumbs.append(np.full_like(thumbs[0], 245))
        cv2.imwrite(str(dest/'contact_sheet_rectified.jpg'), np.vstack([np.hstack(thumbs[i:i+4]) for i in range(0,len(thumbs),4)]), [cv2.IMWRITE_JPEG_QUALITY,94])
        (dest/'camera_poses.json').write_text(json.dumps(dict(run=run, poses=poses),indent=2,ensure_ascii=False)+'\n')
        plot_poses(dest, poses, config['board']['active_extent_mm'][0]/1000)
        primary = [p for p in poses if p['kind']=='keyframe']
        good = [p for p in primary if p['status']=='ok']
        s = dict(run=run, primary_count=len(primary), primary_success=len(good), boundary_success=sum(p['status']=='ok' for p in poses if p['kind']=='boundary_check'),
                 minimum_tags=min(p.get('detected_tag_count',0) for p in primary),
                 median_rms_px=float(np.median([p['reprojection_rms_px'] for p in good])) if good else None,
                 maximum_rms_px=max([p['reprojection_rms_px'] for p in good],default=None))
        summaries.append(s)
        print(json.dumps(s,ensure_ascii=False),flush=True)
    with (output/'camera_poses.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    (output/'summary.json').write_text(json.dumps(dict(runs=summaries),indent=2,ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
