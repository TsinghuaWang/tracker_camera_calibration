#!/usr/bin/env python3
"""Inspect static plateaus and actual frame PTS in SBS video, without assuming intrinsics."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import median_filter
import plotly.graph_objects as go
import analyze_ego_stereo as ego
from portable_workers import open_video, parse_workers, run_rounds


def scan_round(source, derived, board, options, code_hash, number, update, scan_hz):
    update(0, f'第 {number} 轮，检查视频与缓存')
    videos = [video for video in (source / number).iterdir() if video.is_file() and video.suffix.lower() == '.mp4']
    if len(videos) != 1:
        raise ValueError(f'{number}: expected exactly one SBS video')
    video = videos[0]
    dest = derived / 'scene_scan' / number
    dest.mkdir(parents=True, exist_ok=True)
    digest = ego.sha(video)
    cache, source_record = dest / 'scene_motion.npz', dest / 'source.json'
    signature = dict(sha256=digest, code_sha256=code_hash, scan_hz=scan_hz, board=board)
    prior = ego.read(source_record) if source_record.is_file() else {}
    if cache.is_file() and all(prior.get(k) == v for k, v in signature.items()):
        update(1, f'第 {number} 轮，复用视频扫描缓存')
        return cache

    detector = ego.detector(board, options)
    cap = open_video(video)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or fps <= 0 or width <= 0 or width % 2 or height <= 0:
            raise ValueError(f'{number}: invalid SBS video properties')
        step = max(1, round(fps / scan_hz))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        scale = (width // 2) / 640
        small_size = (640, round(height / scale))
        images, corners, indices, times, all_pts = [], [], [], [], []
        i = 0
        while cap.grab():
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) * .001
            if i % step == 0:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f'{number}: unable to read frame {i}')
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) * .001
                gray = cv2.cvtColor(image[:, width // 2:], cv2.COLOR_BGR2GRAY)
                images.append(cv2.resize(gray, small_size))
                cs, ids, _ = detector.detectMarkers(gray)
                row = np.full((36, 4, 2), np.nan)
                if ids is not None:
                    for corners_for_tag, tag in zip(cs, ids.ravel()):
                        if 0 <= tag < 36:
                            row[tag] = corners_for_tag.reshape(4, 2)
                corners.append(row)
                indices.append(i)
                times.append(pts)
            all_pts.append(pts)
            i += 1
            if i % max(60, frame_count // 30) == 0:
                count = f'{i}/{frame_count}' if frame_count else str(i)
                update(.7 * min(1, i / frame_count) if frame_count else 0, f'第 {number} 轮，读取视频帧 {count}')
    finally:
        cap.release()

    times, all_pts = np.array(times), np.array(all_pts)
    if not len(times) or not np.all(np.diff(times) > 0) or not np.all(np.diff(all_pts) > 0):
        raise ValueError(f'{number}: nonmonotonic or missing video timestamps')
    flow = np.full(len(times), np.nan)
    counts = np.zeros(len(times), int)
    update(.7, f'第 {number} 轮，开始计算场景光流')
    for k in range(2, len(images) - 2):
        if k % max(20, len(images) // 20) == 0:
            update(.7 + .3 * k / len(images), f'第 {number} 轮，计算场景光流 {k}/{len(images)}')
        a, b = images[k - 2], images[k + 2]
        pts = cv2.goodFeaturesToTrack(a, maxCorners=400, qualityLevel=.015, minDistance=8, blockSize=7)
        if pts is None:
            continue
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(21, 21), maxLevel=3)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, winSize=(21, 21), maxLevel=3)
        valid = ok.ravel().astype(bool) & ok2.ravel().astype(bool) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1)
        counts[k] = valid.sum()
        if counts[k] >= 30:
            flow[k] = np.median(np.linalg.norm((nxt - pts).reshape(-1, 2)[valid], axis=1)) * scale / (times[k + 2] - times[k - 2])

    pending = dest / 'scene_motion.tmp.npz'
    np.savez_compressed(pending, t=times, frame_index=indices, all_frame_pts_seconds=all_pts,
                        tag_corners_original_px=corners, centers=np.mean(corners, axis=2), scene_flow_px_s=flow,
                        feature_count=counts, fps=fps, source_width=width, source_height=height)
    pending.replace(cache)
    pending_record = dest / 'source.tmp.json'
    ego.save(pending_record, dict(signature, video=video.relative_to(ego.ROOT).as_posix(),
                                  eye='video_right_half_unresolved_optical_label', video_half='right',
                                  intrinsics_used=False, source_size=[width, height],
                                  small_image_size=list(small_size), pixel_scale=scale))
    pending_record.replace(source_record)
    update(1, f'第 {number} 轮，视频扫描完成')
    return cache


def run(source, derived, output, runs, workers=1, *, board=None, extraction=None):
    cv2.setNumThreads(1)
    board = board or ego.read(ego.ROOT / 'configs/boards/aprilgrid_6x6_55mm.json')
    extraction = extraction or {}
    scan_hz = extraction.get('scan_hz', 10)
    flow_threshold = extraction.get('static_flow_threshold_px_s', 4.)
    minimum = extraction.get('minimum_static_duration_seconds', .65)
    options = ego.read(ego.ROOT / 'configs/camera_pose_defaults.json')['pose_estimation']
    code_hash = ego.sha(Path(__file__))
    caches = run_rounds(runs, workers, 'video',
                        lambda number, update: scan_round(source, derived, board, options, code_hash, number, update, scan_hz))
    summaries, figures = [], []
    for number, cache in zip(runs, caches):
        dest = cache.parent
        with np.load(cache) as z:
            t=z['t'];v=median_filter(np.nan_to_num(z['scene_flow_px_s'],nan=1e6),size=3);segments=ego.static.segments(v<flow_threshold,t,minimum=minimum);all_pts=z['all_frame_pts_seconds']
            rows=[]
            for n,(a,b) in enumerate(segments,1):
                mid=float((t[a]+t[b])/2);f=int(np.argmin(abs(all_pts-mid)))
                rows.append(dict(candidate_segment=n,start_video_s=float(t[a]),end_video_s=float(t[b]),midpoint_video_s=mid,frame_index=f,frame_pts_seconds=float(all_pts[f]),
                                 duration_seconds=float(t[b]-t[a]),kind='unclassified_candidate'))
            summary=dict(run=number,candidate_static_segments=len(rows),records=rows,source_cache=str(cache.relative_to(ego.ROOT)),
                         intrinsics_used=False,boundary_and_keyframe_selection='Pending return-pose review and user acquisition confirmation; no forced count or automatic23exclusion.')
            summaries.append(summary);ego.save(dest/'static_candidates.json',summary)
            fig=go.Figure(go.Scatter(x=t,y=np.where(z['scene_flow_px_s']<1e5,z['scene_flow_px_s'],np.nan),name=f'{number}轮视频右半场景特征速度',mode='lines'))
            fig.add_hline(y=flow_threshold,line_dash='dash',annotation_text=f'{flow_threshold:g} px/s 阈值')
            for r in rows:fig.add_vrect(x0=r['start_video_s'],x1=r['end_video_s'],fillcolor='#38a170',opacity=.13,line_width=0,annotation_text=str(r['candidate_segment']))
            fig.update_layout(height=430,title=f'{number}轮：{len(rows)}个候选静止片段（尚非正式关键帧编号）',xaxis_title='该视频真实PTS / s',yaxis_title='原单目像素速度 / px/s',yaxis_range=[0,40])
            figures.append((f'{number}轮：绿块是低于 {flow_threshold:g} px/s、连续≥{minimum:g}s 的候选静止段。标号包含起始、返回及录制停止扰动。',fig))
        print('SCENE',number,'candidates',len(rows),'video_seconds',round(float(all_pts[-1]),3),flush=True)
    ego.save(derived/'scene_only_summary.json',dict(runs=summaries,intrinsics_used=False))
    intro=f'<p>本批独立视频轮次{runs}，每目尺寸以source.json所记实际分辨率为准。此页只做图像运动和时间轴，不使用内参、不输出米制相机位姿或手眼外参；米制分析另按本批配置和XML核验后运行。每个视频时间0是本视频起点，不是与Tracker硬件同步。蓝线：视频右半按比例缩到640宽，间隔约0.4s双向LK，回溯误差&lt;1缩小像素，至少30有效特征，取位移中位数/时间，再恢复原单目像素尺度；3点中值滤波用于分段。缺失光流不当作静止。候选中点按全视频真实逐帧PTS选最近帧，未用frame/平均FPS代替。所有原始文件保留。</p>'
    ego.write_page(output/'preliminary_scene_only.html',f'Ego {len(runs)}轮：无需内参的停留段初检',intro,figures)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--derived', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--runs', required=True)
    parser.add_argument('--workers', type=parse_workers)
    args = parser.parse_args()
    run(args.source.resolve(), args.derived.resolve(), args.output.resolve(), args.runs.split(','), args.workers)
