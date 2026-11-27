#!/usr/bin/env python3
"""Append offline, time-driven Tracker pose/trajectory replay to trajectory views."""
import argparse
import base64
import gzip
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np
from scipy.spatial.transform import Rotation
import handeye_pipeline as p
import explain_html_reports as explanations
from add_tracker_keyframe_axes import PoseBank

ROOT=p.PROJECT
START='<!-- tracker-time-playback:v1:start -->'
END='<!-- tracker-time-playback:v1:end -->'
PAT=re.compile(re.escape(START)+r'.*?'+re.escape(END),re.S)
MEANING=('按所选轮次原始采集起点t=0回放，不表示多轮绝对同步或关键点对齐。浅灰为整段轨迹背景，'
         '实线为截至当前时间的累计原始轨迹；大点和粗红X/绿Y/蓝Z轴是当前有效源样本的Tracker位置/朝向，'
         '淡色轴为按所选时间间隔保留的历史姿态。全部位姿均取实际采样，不插值；无效采样或相邻间隔>0.1秒断线，'
         '失效时隐藏当前位姿。完整路径含起始/返回；编号点是原停留中段均值，按目标中点出现，仅作参考，'
         '不是该时刻的瞬时姿态。显示坐标系原点O及150mm正向轴；Tracker轴长可调，单位mm。'
         '滑块选择时间，当前点取不晚于该时间的最近源样本；源编号及实际时间在下方显示。'
         '较短轮次结束后停在末尾并标记，未生成额外测量；原页面基站位姿和静态分析保持原样。')

PLAYER='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tracker位姿与累计轨迹回放</title><style>
body{font:14px/1.6 system-ui;margin:12px;color:#243449;background:#fff}h2{font-size:18px;margin:0 0 8px}.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:10px;background:#f1f5fa;border:1px solid #d5dfea;border-radius:6px}button,select,input{font:inherit}button,select{padding:5px 8px}button{cursor:pointer}#time{min-width:180px;flex:1}#axis{width:65px}#meaning{margin:8px 0;font-size:12px;color:#4c5c70}#status{font-size:12px;min-height:36px;max-height:66px;overflow:auto;overflow-wrap:anywhere}#plot{width:100%;height:640px}
</style><h2 id="title">Tracker时间回放</h2><div class="controls"><label>轮次 <select id="run"></select></label><button id="play" disabled>播放</button><button id="restart">回到起点</button><label>倍速 <select id="speed"><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option><option>4</option><option>8</option><option>16</option></select>×</label><label>轴长 <input id="axis" type="number" min="10" max="200" step="10" value="80">mm</label><label>历史三轴 <select id="history"><option value="0">关闭</option><option value="0.5">每0.5秒</option><option value="1">每1秒</option><option value="2" selected>每2秒</option><option value="5">每5秒</option></select></label><label><input type="checkbox" id="background" checked>整段背景</label><label><input type="checkbox" id="keys" checked>中段均值点</label><button id="resetView">恢复视角</button><input id="time" aria-label="原始记录相对时间" type="range" min="0" max="1" value="0" step="0.001" disabled><span id="timeLabel">0 s</span></div><p id="meaning"></p><div id="status" role="status">等待数据</div><div id="plot"></div>
<script src="../plotly.min.js"></script><script src="tracker_pose_playback.js"></script><script src="views.js"></script><script>window.trackerReplayController=TrackerPlayback.install(TrackerPlaybackViews);</script></html>'''


def encoded(array,dtype):
    return base64.b64encode(np.asarray(array,dtype=dtype).tobytes()).decode('ascii')


def figure_specs(bank):
    specs=[]
    for file,scene_map in bank.tasks().items():
        raw=file.read_text();clean=PAT.sub('',raw)
        overlays={}
        for hit in re.finditer(r'<script type="application/json" id="tracker-poses-[^"]+">([\s\S]*?)</script>',clean):
            obj=json.loads(hit[1]);overlays[obj['figure']]=obj['groups']
        for ident,data,layout in explanations.plots(explanations.original(clean)):
            groups=[g for g in overlays.get(ident,[]) if g['role']=='观测Tracker']
            if not groups:continue
            scenes=[dict(frame=frame,label=('Raw' if frame=='raw' else 'Standing' if frame=='standing' else '基站 '+frame+' 本体')) for scene,frame in scene_map.items() if any(g['scene']==scene for g in groups)]
            runs=sorted({g['run'] for g in groups})
            title=layout.get('title',{});title=title.get('text','') if isinstance(title,dict) else str(title)
            specs.append(dict(file=file,figure=ident,title=title or file.name,scenes=scenes,runs=runs))
    return specs


def write_stream(bank,frame,run,bundle):
    if frame in bank.refs:
        file=bank.refs[frame]/bank.cfg['_subdir']/run/'trajectory.npz'
    else:
        file=bank.cfg['_paths']['station_poses_directory'].parent/'tracker_world'/run/'trajectory.npz'
    bank.sources[str(file.relative_to(ROOT))]=p.sha(file)
    with np.load(file) as z:
        if frame in bank.refs:T=z['T_station_tracker'];valid=z['valid']
        else:T=z['T_'+frame+'_tracker'];valid=z[frame+'_valid']
        time=z['time_relative_s'];idx=z['sample_index']
    p.require(len(T)==len(time)==len(valid)==len(idx) and np.all(np.diff(time)>0),'Malformed/unsorted native trajectory')
    p.require(idx.min()>=0 and idx.max()<2**32,'Sample index cannot be represented as uint32')
    points=np.zeros((len(T),3));points[valid]=T[valid,:3,3]*1000
    q=np.zeros((len(T),4));q[:,3]=1;q[valid]=Rotation.from_matrix(T[valid,:3,:3]).as_quat()
    manifest=bank.load(bank.cfg['_paths']['keyframes_directory']/bank.cfg['_subdir']/run/'manifest.json')
    times={r['keyframe'] if r['keyframe'] else Path(r['image_file']).stem:r['tracker_time_target_relative_s'] for r in manifest['keyframes']+manifest['boundary_check']}
    poses=bank.poses(frame,run)
    keys=[dict(key=k,time_s=float(times[k]),p_mm=(M[:3,3]*1000).tolist()) for k,M in poses.items() if k in times]
    payload=dict(schema_version=1,run=run,frame=frame,n=len(time),max_gap_s=.1,source_file=str(file.relative_to(ROOT)),source_sha256=p.sha(file),
                 time_f64=encoded(time,'<f8'),position_mm_f64=encoded(points,'<f8'),quaternion_xyzw_f64=encoded(q,'<f8'),valid_u8=encoded(valid,'u1'),sample_index_u32=encoded(idx,'<u4'),keyframes=keys)
    key=frame+'/'+run;name=re.sub(r'[^A-Za-z0-9_-]','_',frame)+'-'+run+'.js';target=bundle/'streams'/name;target.parent.mkdir(exist_ok=True)
    target.write_text('window.TrackerPlayback.register('+json.dumps(key)+','+json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')+');\n')
    return key,'streams/'+name,dict(frame=frame,run=run,source_npz=str(file.relative_to(ROOT)),source_sha256=p.sha(file),samples=len(time),valid_samples=int(valid.sum()),keyframes=len(keys),bundle_file=str(target.relative_to(ROOT)))


def apply_config(config):
    bank=PoseBank(config);specs=figure_specs(bank);base=bank.base;bundle=base/'assets/tracker_playback';bundle.mkdir(parents=True,exist_ok=True)
    # The launcher refreshes progress.json while this subprocess generates playback.
    progress_file = base / 'progress.json'
    protected = {
        str(f.relative_to(ROOT)): p.sha(f)
        for f in base.rglob('*.json')
        if f != progress_file and bundle not in f.parents
        and not f.name.startswith('trajectory_playback')
        and 'verification' not in f.name and 'config' not in f.name
        and f.name not in ('batch_status.json', 'portable_run.json', 'ego_reviewed_status.json')
    }
    catalog=dict(default_view='all_frames',views={},streams={},meaning=MEANING)
    needed=sorted({(s['frame'],r) for spec in specs for s in spec['scenes'] for r in spec['runs']})
    streams=[]
    for frame,run in needed:
        key,file,record=write_stream(bank,frame,run,bundle);catalog['streams'][key]=file;streams.append(record)
    pages=[]
    for spec in specs:
        key=hashlib.sha256((str(spec['file'].relative_to(ROOT))+spec['figure']).encode()).hexdigest()[:16]
        spec['view']=key;catalog['views'][key]={k:spec[k] for k in ['title','scenes','runs']}
    catalog['views']['all_frames']=dict(title=bank.cfg.get('dataset_label',bank.cfg['camera_id'])+' · 四坐标表达：Tracker时间回放',runs=[r.name for r in bank.cfg['_runs']],scenes=[dict(frame=f,label=f if f not in ['raw','standing'] else f.title()) for f in ['standing','raw',*bank.refs]])
    (bundle/'views.js').write_text('window.TrackerPlaybackViews='+json.dumps(catalog,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')+';\n')
    (bundle/'player.html').write_text(PLAYER)
    shutil.copy2(ROOT/'assets/tracker_pose_playback.js',bundle/'tracker_pose_playback.js')
    for file in dict.fromkeys(s['file'] for s in specs):
        raw=file.read_text();clean=PAT.sub('',raw);before=explanations.plots(explanations.original(clean))
        rel=str(file.relative_to(ROOT));backup=(ROOT/'.cache/tracker_playback_before'/rel).with_suffix('.html.gz')
        if backup.exists():
            prior=gzip.decompress(backup.read_bytes()).decode()
            # A fresh scientific report may legitimately reuse the same output path.
            # Keep the previous generation's backup; freeze this generation separately.
            if PAT.sub('',explanations.original(prior))!=PAT.sub('',explanations.original(clean)):
                digest=hashlib.sha256(clean.encode()).hexdigest()
                backup=(ROOT/'.cache/tracker_playback_versions'/digest/rel).with_suffix('.html.gz')
        if not backup.exists():backup.parent.mkdir(parents=True,exist_ok=True);backup.write_bytes(gzip.compress(raw.encode()))
        block=START
        for spec in [s for s in specs if s['file']==file]:
            src=os.path.relpath(bundle/'player.html',file.parent)+'?view='+spec['view']
            block+='<section class="tracker-time-playback"><h2>Tracker位姿＋累计轨迹时间回放</h2><p>下窗使用整段原始采样（含起始/返回），播放、暂停、拖动时间、调速、单轮/全部叠加；粗三轴是当前源样本，淡三轴保留历史姿态。无效处断线、不插值。上方原图和数值不变。<a target="_blank" href="'+html.escape(src)+'">单独打开回放</a></p><iframe title="Tracker时间回放" loading="lazy" src="'+html.escape(src)+'" style="width:100%;height:1010px;border:1px solid #ccd7e6"></iframe></section>'
        block+=END
        result=clean.replace('</body>',block+'</body>',1) if '</body>' in clean else clean+block
        assert explanations.plots(explanations.original(result))==before
        assert PAT.sub('',result)==clean
        file.write_text(result)
        pages.append(dict(path=rel,figures=sum(s['file']==file for s in specs),original_plot_payloads_unchanged=True,original_bytes_restorable=True,backup=str(backup.relative_to(ROOT))))
    hub=base/'tracker_playback.html';hub.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><h1>Tracker位姿与累计轨迹：四坐标系时间回放</h1><p><a href="reviewed_analysis/index.html">返回7项分析</a> · <a href="assets/tracker_playback/player.html?view=all_frames">单独打开播放器</a> · <a href="tracker_playback_说明.md">数据及使用说明</a></p><iframe title="四坐标系时间回放" src="assets/tracker_playback/player.html?view=all_frames" style="width:100%;height:1340px;border:0"></iframe></html>')
    index=base/'reviewed_analysis/index.html';text=PAT.sub('',index.read_text());note=START+'<aside><p><a href="../tracker_playback.html"><b>新增：Tracker位姿＋累计轨迹动态回放</b></a>。各轨迹页面下方均有回放窗，可播放/暂停、拖动时间、调速、显示历史三轴及本批多轮叠加；依旧为7项分析。</p></aside>'+END
    index.write_text(text.replace('</h1>','</h1>'+note,1))
    (base/'tracker_playback_说明.md').write_text('# Tracker位姿与累计轨迹时间回放\n\n'+MEANING+'\n\n数据来自已保存完整Tracker trajectory.npz，位置×1000转mm；旋转矩阵转xyzw双精度四元数打包，显示时恢复旋转三列，轴端为p+L·R[:,j]。时间/源编号、有效掩码全部保留，不降采样或补位。回放按约10次/秒刷新，倍速会跳过部分显示时刻，累计轨迹仍包含此前全部有效源采样。\n\n各原figure的多scene共用一套轮次及播放时间。原图仅展示关键帧中段均值的页面，新增窗口依然回放完整原生轨迹；中段点按原目标时刻出现，不作为瞬时姿态。颜色区分轮次，红绿蓝三轴区分Tracker +X/+Y/+Z；O处150mm轴为参考系正向。原基站姿态标记仍在上方原图，本窗不伪造基站运动。\n\n所有播放数据通过本地JS加载，支持file://直接打开，无需服务器。原HTML/Plotly载荷保留；JSON/NPZ及标定不重算。\n\n复现：`scripts/add_tracker_playback.py --config '+str(bank.file.relative_to(ROOT))+'`。\n')
    records=[explanations.annotate_file(p.path(r['path'])) for r in pages]+[explanations.annotate_file(hub),explanations.annotate_file(index),explanations.annotate_file(bundle/'player.html')]
    explanations.write_coverage(records,merge=True)
    for relative, expected in protected.items():
        file = ROOT / relative
        p.require(file.is_file() and p.sha(file) == expected,
                  f'Protected calibration file changed during playback generation: {file}')
    assert all(p.sha(ROOT/f)==h for f,h in bank.sources.items())
    result=dict(status='passed',config=str(bank.file.relative_to(ROOT)),pages=pages,streams=streams,original_scientific_json_unchanged=len(protected),protected_scientific_sha256=protected,source_sha256=bank.sources,
                source_code_sha256={str(f.relative_to(ROOT)):p.sha(f) for f in [Path(__file__),ROOT/'assets/tracker_pose_playback.js']},offline_file_protocol=True,interpolated_samples=0,original_plot_payloads_unchanged=True)
    p.save(base/'trajectory_playback_verification.json',result)
    print('TRACKER PLAYBACK',len(pages),'pages',len(specs),'figures',len(streams),'native streams',flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);args=parser.parse_args();apply_config(args.config)
