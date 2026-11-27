#!/usr/bin/env python3
"""Explicit post-fit quality gates; keep frozen Ego observations/solver unchanged."""
from fractions import Fraction
import math
import copy
import html

import numpy as np


def required_corner_count(board, policy):
    if board.get('kind') != 'aprilgrid':
        raise ValueError('Ego corner coverage requires an AprilGrid definition; do not guess checkerboard inner-corner counts')
    total = int(board['rows']) * int(board['columns']) * 4
    fraction = Fraction(int(policy['minimum_corner_fraction_numerator']), int(policy['minimum_corner_fraction_denominator']))
    if not 0 < fraction <= 1:
        raise ValueError('minimum retained corner fraction must be in (0,1]')
    return total, math.ceil(total * fraction)


def apply_corner_quality(result, config):
    """Mark failed candidates without deleting their observed corners or fitted pose."""
    policy = config.get('quality_acceptance')
    if not policy or not policy.get('enabled', True):
        return result
    total, minimum = required_corner_count(config['board'], policy)
    obs = result.get('observations')
    if obs:
        objects, mask = obs['object_points_m'], obs['used_corner_mask']
        if len(objects) != len(mask):
            raise ValueError('PnP observation/mask length mismatch')
        distinct_used = len({tuple(point) for point, used in zip(objects, mask) if used})
    else:
        distinct_used = 0
    detected = result.get('detected_corner_count', result.get('detected_tag_count', 0) * 4)
    prior = result.get('corner_quality', {}).get('geometric_pnp_status', result['status'])
    if result['status'] == 'failed_corner_coverage':
        result['status'] = prior
    reasons = []
    if detected < minimum:
        reasons.append('detected_corners_below_required_fraction')
    if distinct_used < minimum:
        reasons.append('distinct_retained_corners_below_required_fraction')
    result['corner_quality'] = dict(policy_id=policy['policy_id'], total_board_corners=total,
        minimum_required_corners=minimum, detected_corner_count=detected,
        distinct_retained_corner_count=distinct_used, geometric_pnp_status=prior,
        coverage_passed=not reasons, rejection_reasons=reasons,
        definition='Actual observed, geometrically retained distinct physical board corners; no projected or filled corners. Count gate is separate from metric position uncertainty.')
    if prior == 'ok' and reasons:
        result['status'] = 'failed_corner_coverage'
    return result


def solve_pose_with_quality(image, detector, config, K, D):
    """Single-image quality fallback, independent of all cross-run pose statistics."""
    from legacy_c1 import estimate_camera_poses as solver
    result, observation = solver.solve_pose(image, detector, config, K, D)
    apply_corner_quality(result, config)
    enabled=config['pose_estimation'].get('ego_single_frame_quality_fallback',False)
    if not enabled or result['status']=='ok' or not hasattr(detector,'fallback'):
        return result,observation
    alternate,alternate_obs=solver.solve_pose(image,detector.fallback,config,K,D)
    apply_corner_quality(alternate,config)
    if alternate['status']!='ok':return result,observation
    primary=copy.deepcopy(getattr(detector,'last_diagnostics',{}))
    obs=alternate['observations'];uv=np.array(obs['corners_original_px']);ids=np.array(obs['corner_tag_ids'])
    label=f'native_subpix_{detector.fallback.getDictionary().maxCorrectionBits}bit_quality_fallback'
    primary['single_image_quality_fallback']=dict(primary_status=result['status'],primary_retained_corners=result.get('used_corner_count',0),primary_rms_px=result.get('reprojection_rms_px'),selected=label,reason='Primary failed same-image PnP/96corner gate; alternate passed. No cross-run/Tracker/pose-prior data used.')
    primary['tags']=[dict(id=int(tag),status='observed',profiles=[label],corner_location_profiles=[label],final_original_px=uv[ids==tag].tolist(),raw_pixel_candidates=[uv[ids==tag].tolist()],merged_original_px=uv[ids==tag].tolist(),refined_on_original_gray=True) for tag in sorted(set(ids))]
    primary['unique_tag_count']=len(set(ids));primary['unique_observed_corners']=len(uv)
    detector.last_diagnostics=primary
    return alternate,alternate_obs


def assess_cross_run_positions(by_run, run_ids, keyframe_ids, policy, excluded_ids=()):
    """Pure assessment; PnP positions remain in the common fixed board coordinates."""
    threshold = float(policy['maximum_cross_run_position_std_3d_mm'])
    minimum_runs = int(policy.get('minimum_cross_run_valid_runs', 2))
    if threshold <= 0 or not math.isfinite(threshold) or minimum_runs < 2:
        raise ValueError('Position std requires a finite positive limit and >=2 valid runs')
    rows = []
    for key in keyframe_ids:
        candidates = []
        for run in run_ids:
            r = by_run[run].get(key)
            if r and r.get('status_before_cross_run_position_quality', r['status']) == 'ok':
                p = np.array(r['T_board_camera'], float)[:3, 3] * 1000
                if not np.isfinite(p).all():
                    raise ValueError('Nonfinite camera position in a successful PnP record')
                candidates.append((run, p))
        n = len(candidates)
        row = dict(keyframe=key, candidate_runs=[r for r, _ in candidates], n=n,
            positions_board_camera_mm=[p.tolist() for _, p in candidates],
            maximum_std_3d_mm=threshold, sample_variance_denominator=n-1 if n >= 2 else None,
            mean_position_mm=None, covariance_sample_mm2=None, std_sample_xyz_mm=None,
            std_sample_3d_mm=None, accepted=False)
        if key in excluded_ids:
            row['status'] = 'excluded_by_user'
        elif n < minimum_runs:
            row['status'] = 'insufficient_valid_runs'
        else:
            positions = np.array([p for _, p in candidates])
            covariance = np.cov(positions, rowvar=False, ddof=1)
            std3d = float(np.sqrt(np.trace(covariance)))
            row.update(mean_position_mm=positions.mean(0).tolist(), covariance_sample_mm2=covariance.tolist(),
                std_sample_xyz_mm=np.sqrt(np.diag(covariance)).tolist(), std_sample_3d_mm=std3d,
                accepted=std3d <= threshold, status='passed' if std3d <= threshold else 'failed_cross_run_position_std')
        rows.append(row)
    return rows


def formal_run_ids(c):
    if not c.get('strict_standard_sync_only'):
        return c['runs']
    import analyze_ego_stereo as e
    sync = e.read(c['_out']/'synchronization_audit.json')['runs']
    accepted = [r['run'] for r in sync if r.get('method', 'angular_speed_pearson') == 'angular_speed_pearson'
        and r['correlation'] >= c['extraction']['minimum_sync_correlation']]
    if not accepted:
        raise ValueError('No original-standard sync accepted runs for cross-run camera quality')
    return accepted


def apply_cross_run_quality(c, configs):
    """Filter paired camera inputs, preserving raw PnP/candidate matrices and IDs."""
    import analyze_ego_stereo as e
    import handeye_pipeline as p
    policy = c['_defaults'].get('quality_acceptance')
    if not policy or not policy.get('enabled', True):
        return None
    if policy.get('require_board_fixed_across_runs', True):
        confirmations = c.get('user_confirmations', {})
        if confirmations.get('board_fixed_within_and_across_runs') is not True:
            raise ValueError('Cross-run camera position std requires explicit board-fixed-across-runs confirmation; do not align moving boards or silently skip the 2mm gate')
    cohort = formal_run_ids(c)
    summary = dict(policy=copy.deepcopy(policy), run_ids=cohort,
        diagnostic_run_ids=[r for r in c['runs'] if r not in cohort],
        reference='Each optical camera origin in the same stationary AprilGrid board frame; T_board_camera translation.',
        definition='Apply corner coverage first, then compute same-keyframe cross-run sqrt(trace(sample covariance)), denominator n-1, in mm. Each optical eye independently; no Tracker positions, stereo differences, relative-motion constraints or inter-run alignment. Reject entire keyframe group across formal runs; diagnostic runs do not influence this gate.',
        missing_policy='Keep all IDs and candidate poses. Fewer than minimum valid runs is unassessable, never std=0. Do not impute, remove individual outliers or relax thresholds.',
        interpretation='Cross-run repeatability, containing PnP and physical positioning variation; not uncertainty of a single PnP, not absolute accuracy.',
        eyes={}, config_sha256=e.sha(c['_config_path']), code_sha256=e.sha(__file__))
    bundles = {}
    for eye, cf in configs.items():
        cfg = p.read_configuration(cf); by_run = {}; files = {}
        for run in c['runs']:
            file = cfg['_paths']['camera_poses_directory']/run/'camera_poses.json'
            bundle = e.read(file); files[run] = file; bundles[eye, run] = bundle
            for r in bundle['poses']:
                if 'status_before_cross_run_position_quality' in r:
                    r['status'] = r.pop('status_before_cross_run_position_quality')
                r.pop('cross_run_position_quality', None)
                if r.get('kind') == 'keyframe' and r['status'] != 'excluded_by_user':
                    apply_corner_quality(r, dict(board=c['_board'], quality_acceptance=policy))
            by_run[run] = {r['keyframe']: r for r in bundle['poses'] if r.get('kind') == 'keyframe'}
        groups = assess_cross_run_positions(by_run, cohort, range(1, c['detected_keyframes']+1), policy, e.excluded_keyframes(c, eye))
        summary['eyes'][eye] = groups
        for run in c['runs']:
            for g in groups:
                r = by_run[run].get(g['keyframe'])
                if not r: continue
                r['cross_run_position_quality'] = dict(policy_id=policy['policy_id'], formal_run=run in cohort,
                    status=g['status'] if run in cohort else 'diagnostic_not_in_formal_gate',
                    group_candidate_runs=g['candidate_runs'], group_std_3d_mm=g['std_sample_3d_mm'],
                    threshold_mm=g['maximum_std_3d_mm'], group_accepted=g['accepted'] if run in cohort else None)
                if run in cohort and r['status'] == 'ok' and not g['accepted']:
                    r['status_before_cross_run_position_quality'] = r['status']
                    r['status'] = 'failed_cross_run_position_std' if g['std_sample_3d_mm'] is not None else 'failed_cross_run_insufficient_samples'
            bundle = bundles[eye, run]
            bundle['camera_quality_policy'] = copy.deepcopy(policy)
            e.save(files[run], bundle)
    e.save(c['_out']/'camera_pose_quality.json', summary)
    total, minimum = required_corner_count(c['_board'], policy)
    body = '<p><a href="camera_pose_quality.json">完整样本、协方差与筛选原因</a>'
    if (c['_out']/'index.html').exists():body += ' · <a href="index.html">本批总览</a>'
    if (c['_out']/'corner_observations.html').exists():body += ' · <a href="corner_observations.html">实际角点图</a>'
    body += '</p>'
    body += '<p>本批'+html.escape(c['source_batch']+' '+c.get('batch_label',''))+'；正式轮次'+html.escape(str(cohort))+'；仅诊断轮次'+html.escape(str(summary['diagnostic_run_ids']))+'。左右光学目独立统计，同一原姿态编号匹配；用户已确认标定板跨轮固定。</p>'
    body += f'<p>先要求检测和最终PnP保留的不同物理角点均≥ceil({total}×2/3)={minimum}，然后对同号姿态计算相机原点p=translation(T_board_camera)的跨轮标准差。s_3D=√(s_x²+s_y²+s_z²)=√trace(C)，C=Σ(p_r−p_mean)(p_r−p_mean)ᵀ/(n−1)，n为通过角点/PnP门限的正式轮数，单位mm；至少{policy.get("minimum_cross_run_valid_runs",2)}轮。阈值≤{policy["maximum_cross_run_position_std_3d_mm"]}mm。没有除以3；不是位置均值的标准误，不是单帧PnP协方差、双目差或手眼RMS。</p>'
    body += '<p>超限时该同号姿态在本批所有正式轮中不参与手眼；样本不足不能判为0，作为不可评估保留原因。原编号、原图、候选PnP矩阵与掩码保留，不插值、不逐轮配准、不删除部分离群轮凑合格；原始相机检测统计与手眼最终配对数分开。完整Tracker轨迹不受此相机输入筛选影响。低重复性可能包含PnP及机械重复定位等因素，不代表绝对精度。</p>'
    body += '<table border="1" cellpadding="7"><tr><th>光学目</th><th>姿态编号</th><th>候选轮次</th><th>n</th><th>s_X/s_Y/s_Z / mm</th><th>s_3D / mm</th><th>状态/手眼使用</th></tr>'
    for eye, groups in summary['eyes'].items():
        for g in groups:
            xyz=' / '.join(f'{v:.4f}' for v in g['std_sample_xyz_mm']) if g['std_sample_xyz_mm'] is not None else '不可评估'
            value=f'{g["std_sample_3d_mm"]:.4f}' if g['std_sample_3d_mm'] is not None else '不可评估'
            body += '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [eye,g['keyframe'],g['candidate_runs'],g['n'],xyz,value,g['status']])+'</tr>'
    e.write_page(c['_out']/'camera_pose_quality.html', '相机角点覆盖与跨轮位置标准差筛选', body+'</table>', [])
    return summary
