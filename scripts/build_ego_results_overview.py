#!/usr/bin/env python3
"""Build the Ego result navigation without changing scientific data or selected matrices."""
import html
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EGO = ROOT / 'results/ego'
STYLE = '''body{font:16px/1.75 system-ui,sans-serif;color:#263a4e;background:#f3f6fa;margin:0}main{max-width:1200px;margin:auto;padding:28px}h1{font-size:30px}h2{font-size:23px}section,.card{background:#fff;border:1px solid #d8e1ea;border-radius:12px;padding:22px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}.grid .card{margin:0}a{color:#115f9a}a.button{display:inline-block;background:#185b86;color:white;border-radius:6px;text-decoration:none;margin:5px 9px 5px 0;padding:7px 13px}.badge{display:inline-block;background:#e6f3ea;color:#28583b;border-radius:5px;font-size:14px;padding:3px 9px}.muted{color:#526579}table{border-collapse:collapse;width:100%}td,th{border:1px solid #d0dce6;text-align:left;padding:9px}th{background:#edf3f9}code{word-break:break-all}nav{padding:12px 16px;background:#edf5fc;border:1px solid #b7d0e4;border-radius:7px;margin:16px 0}nav a{margin-right:16px}'''


def page(path, title, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>' +
                    html.escape(title) + '</title><style>' + STYLE + '</style><main><h1>' + html.escape(title) + '</h1>' + body + '</main></html>')


def button(url, title):
    return '<a class="button" href="' + html.escape(url, quote=True) + '">' + html.escape(title) + '</a>'


def main():
    EGO.mkdir(parents=True, exist_ok=True)
    candidates = sorted(EGO.rglob('selected_extrinsics/tracker_ego_extrinsics.json'))
    if not candidates: return
    selected = max(candidates, key=lambda p: (json.loads(p.read_text()).get('selected_on', ''), str(p)))
    chosen = json.loads(selected.read_text())
    assert selected.relative_to(EGO).parts[0] == chosen['source_batch'], 'Selected exports must reside under their source date'
    selected_dir = str(selected.parent.relative_to(EGO))
    batches = []
    for config_path in sorted((ROOT/'configs/cameras/ego').glob('pipeline_*.json'), reverse=True):
        config = json.loads(config_path.read_text())
        if config.get('pipeline_type') != 'ego_stereo': continue
        folder=ROOT/config['output_directory']
        if not folder.is_relative_to(EGO) or not (folder/'index.html').exists(): continue
        date=config.get('source_batch',folder.name)
        relative_folder=str(folder.relative_to(EGO))
        label=date+(' · '+config.get('batch_label','') if config.get('batch_label') else '')
        overview_link=os.path.relpath(EGO/'index.html',folder)
        exclusions = {eye: sorted(set(config.get('excluded_keyframe_numbers', [])) |
                                 set(opts.get('excluded_keyframe_numbers', []))) for eye, opts in config['eyes'].items()}
        meta = dict(date=date, label=label, relative_directory=relative_folder, runs=config['runs'], size=config['eyes']['left_optical']['intrinsics']['image_size'],
                    exclusions=exclusions, primary_station=config['reference_station'],
                    hardware_identity=config.get('hardware_identity'),
                    mapping={eye: dict(xml_camera_index=v['xml_camera_index'], video_half=v['video_half']) for eye,v in config['eyes'].items()},
                    config=str(config_path.relative_to(ROOT)))
        batches.append(meta)
        diagnostic = folder/'diagnostics'
        revised_both_eyes = config.get('handeye_revision', {}).get('label') == 'both_eyes_exclude_keyframe11'
        diaglinks = []
        for rel, diaglabel, meaning in [
            ('stereo_epipolar_rectification/index.html', '双目极线横线图检查', '原图/单目去畸变/双目极线校正、实测角点纵向差、原尺寸图和板区域放大。像素一致性与手眼残差分别计算。'),
            ('keyframe11_exclusion/index.html', '双目排除11号：前后对照' if revised_both_eyes else '左目排除11号：前后对照', '同原始窗口、同轮次集合比较是否使用11号；四轮标准通过与五轮诊断分别统计，RMS不作为绝对精度。' if revised_both_eyes else '同五轮、同原始窗口，比较是否使用11号；位置/旋转RMS及闭合/留一，不作为绝对精度。'),
            ('eye_mapping/eye_mapping_verification.json', 'XML相机编号与视频半边核验', '用同帧双目板位姿与提供的双目变换比较映射假设，不用Tracker拟合残差选映射。'),
            ('eye_mapping/xml_eye_assignment_diagnostic.json', '两种映射假设的逐帧数据', '保存映射核验的诊断记录。'),
            ('eye_mapping/provided_calibration_files.json', '相机标定文件来源', '记录用户提供的XML文件与来源。')]:
            if (diagnostic/rel).exists(): diaglinks.append((rel,diaglabel,meaning))
        for eye,word in [('left_optical','左目'),('right_optical','右目')]:
            rel=f'five_run_handeye/{eye}/handeye_camera.html'
            if (diagnostic/rel).exists():diaglinks.append((rel,word+'五轮诊断（含未通过的10）','保留旧06–10五轮显示范围；默认手眼页面已改为06–09四轮标准通过口径。不能与四轮汇总混称。'))
        if diaglinks:
            body='<p><a href="../index.html">本批双目分析</a> · <a href="'+os.path.relpath(EGO/'index.html',diagnostic)+'">Ego全部结果</a></p><p>这些附件用于检查输入标定、图像几何或处理方案；正式左/右目逐轮手眼结果仍在原日期目录。每页保留各自数据集合、公式、单位和缺失策略。</p>'
            for rel,diaglabel,meaning in diaglinks: body+='<section><h2><a href="'+rel+'">'+diaglabel+'</a></h2><p>'+meaning+'</p></section>'
            page(diagnostic/'index.html', label+' · 诊断与对照检查', body)
        nav='<nav id="ego-result-navigation"><strong>Ego导航</strong>　<a href="'+overview_link+'">全部日期及已选外参</a><a href="left_optical/reviewed_analysis/index.html">本批左目7项</a><a href="right_optical/reviewed_analysis/index.html">本批右目7项</a><a href="README.md">文件说明</a>'
        if (folder/'selected_extrinsics/index.html').exists():nav+='<a href="selected_extrinsics/index.html">本批已选外参</a>'
        if diaglinks:nav+='<a href="diagnostics/index.html">诊断/对照附件</a>'
        if (folder/'detection_optimization_copy/comparison.html').exists():nav+='<a href="detection_optimization_copy/comparison.html">Ego固化版检测对照</a>'
        if (folder/'detection_optimization_copy/corner_observations.html').exists():nav+='<a href="detection_optimization_copy/corner_observations.html">真实角点与PnP筛选图</a>'
        if (folder/'corner_observations.html').exists():nav+='<a href="corner_observations.html">真实角点大圈图</a>'
        if (folder/'camera_pose_quality.html').exists():nav+='<a href="camera_pose_quality.html">角点及跨轮2mm门限</a>'
        if (folder/'refresh_comparison.html').exists():nav+='<a href="refresh_comparison.html">本次覆盖前后比较</a>'
        nav+='</nav>'
        text=(folder/'index.html').read_text()
        text=re.sub(r'<nav id="ego-result-navigation">[\s\S]*?</nav>', '', text)
        text=re.sub(r'<aside id="ego-batch-identity">[\s\S]*?</aside>', '', text)
        if config.get('batch_label'):
            nav+='<aside id="ego-batch-identity"><strong>'+html.escape(label)+'</strong>；本批轮次'+html.escape(str(config['runs']))+'，每目'+str(meta['size'][0])+'×'+str(meta['size'][1])+'；与同日期其他批次独立统计。<a href="../index.html">两批总览</a>。</aside>'
        text=re.sub(r'(</h1>)', lambda m:m[0]+nav, text, count=1)
        (folder/'index.html').write_text(text)
        readme=f'''# Ego双目 · {label} · 文件导航

打开[index.html](index.html)查看本批总览；打开[全部结果]({overview_link})切换批次或下载已选外参。

本批独立轮次：{config['runs']}；每轮{config['detected_keyframes']}个中途关键姿态（不含起始/返回）。每目{meta['size'][0]}×{meta['size'][1]}；Tracker为{config['tracker_serial']}。主输入参考{config['reference_station']}，另有各在线站及Standing/Raw独立结果。相机半边映射仅对本批有效：{meta['mapping']}。

手眼排除编号按目分别为{exclusions}。原编号保留，缺失/排除不补造数据；完整原Tracker轨迹仍保留。两目共用本批Tracker采集，不算成两倍轮数。后续默认不自动替换selected_extrinsics；本次2026-11-25覆盖已由用户明确授权同步更新，沿用原参考系和轮次。

| 想查看什么 | 入口 |
|---|---|
| 左目全部7项标准分析 | [left_optical/reviewed_analysis/index.html](left_optical/reviewed_analysis/index.html) |
| 右目全部7项标准分析 | [right_optical/reviewed_analysis/index.html](right_optical/reviewed_analysis/index.html) |
| 左目手眼、误差、空间图 | [左目handeye_camera](left_optical/reviewed_analysis/handeye_camera.html) |
| 右目手眼、误差、空间图 | [右目handeye_camera](right_optical/reviewed_analysis/handeye_camera.html) |
| 固定Tracker看左右目外参 | [tracker_camera_stereo.html](tracker_camera_stereo.html) |
| 全部参考的平均外参 | [mean_extrinsics_all_references.json](mean_extrinsics_all_references.json) |
| 相机原图/PnP与双目一致性 | [camera_only/index.html](camera_only/index.html) |
| 左目Tracker完整时间回放 | [left_optical/tracker_playback.html](left_optical/tracker_playback.html) |
| 右目Tracker完整时间回放 | [right_optical/tracker_playback.html](right_optical/tracker_playback.html) |

`left_optical/`与`right_optical/`各自包含`reviewed_analysis`标准报告、`handeye_station_*`逐站/逐轮结果、`handeye_world`原生Standing/Raw对照、`runs`逐轮图和配套资源。主程序依赖这些目录，保持原结构。

`mean_extrinsics/`按光学目与输入参考分开的均值文件；根目录`summary.json`/CSV为汇总。`input_audit*`、`normalization_manifest`、`synchronization_audit`、`*verification*`、`code_snapshot*`、`scripts_snapshot`是来源/同步/核验/代码记录，分析需要追溯时再打开；历史JSON中的来源路径和SHA按原记录保留，用scripts/resolve_path.py解析迁移路径。

矩阵平移m，图表mm，角度°，四元数xyzw；T_tracker_camera表示相机→Tracker。站本体输入H(t)=inv(T_raw_station(t))T_raw_tracker(t)，逐样本完整变换后对中段共同有效样本平均；Standing/Raw分别读自身原生位姿。跨轮位置RMS=sqrt(Σ||t_r−t_mean||²/R)，R为成功轮数；样本方差分母R−1；板闭合、留一与相机像素重投影是不同残差，不能视为真值精度。详细点/线/轴/颜色定义见各分析页面。
'''
        if config.get('hardware_identity'):readme+='\n硬件关系（用户确认）：本批与2026-11-25同一双目相机，与2026-11-24第一批01–05为不同相机；复用UUID不是物理序列号，不混用第一批内参或已选外参。\n'
        if (folder/'standard_mean_extrinsics.json').exists():readme+='\n当前按原C2同步门限判定：06–09通过，10未通过；[standard_handeye.html](standard_handeye.html)与[standard_mean_extrinsics.json](standard_mean_extrinsics.json)是4轮标准通过汇总。其他含10的5轮聚合仅供诊断，数据保留，不代表全部通过。\n'
        if diaglinks:readme+='\n[diagnostics/index.html](diagnostics/index.html)：极线图、排除前后对照和相机半边映射等附件统一入口。\n'
        if (folder/'detection_optimization_copy/comparison.html').exists():readme+='\n[AprilGrid检测优化副本](detection_optimization_copy/comparison.html)：同原图与原Tracker窗口，比较有限编码纠错带来的PnP/手眼变化；原分析和已选外参不覆盖。\n'
        if (folder/'detection_optimization_copy/corner_observations.html').exists():readme+='\n用户已固化第一次2位纠错优化版，不继续调参。[真实角点图](detection_optimization_copy/corner_observations.html)含可调空心圆、PnP保留/剔除及重投影；独立入口scripts/ego_handeye_pipeline.py，流程见docs/Ego独立手眼标定pipeline.md。\n'
        if config.get('frozen_detector_profile'):
            readme+='\n本批已覆盖为固化的原图单次2位纠错V1：[真实角点大圈图](corner_observations.html)、[角点检测统计](camera_detection_summary.json)、[覆盖前后对照](refresh_comparison.html)。保留原取帧/同步/均值窗口与原编号；不采用V2。旧代文件在log/2026-11-25-ego-before-frozen-refresh。\n'
        if (folder/'selected_extrinsics/index.html').exists():
            local_selection=json.loads((folder/'selected_extrinsics/tracker_ego_extrinsics.json').read_text())
            readme+='\n本批已选外参：[selected_extrinsics/index.html](selected_extrinsics/index.html)，'+str(local_selection['run_count'])+'轮平均，包含光学目'+str(list(local_selection['eyes']))+'；以该文件定义和来源为准。\n'
        (folder/'README.md').write_text(readme)

    # A date can contain independent camera acquisitions; keep sibling batches explicit.
    for date in sorted({b['date'] for b in batches}):
        siblings=[b for b in batches if b['date']==date]
        if not any('/' in b['relative_directory'] for b in siblings):continue
        directory=EGO/date
        datebody='<p><a href="../index.html">Ego全部日期</a></p><p>以下为同一天的独立批次，不混合轮次或平均外参。batch_01为原1080高相机；batch_02已更换相机，1200高，与11月25日同机。保留旧相机的分析和已选外参。</p>'
        datereadme='# '+date+' · Ego独立批次\n\n同一日期不同物理相机，分别统计，不合并外参。\n\n'
        for b in sorted(siblings,key=lambda b:b['relative_directory']):
            sub=Path(b['relative_directory']).name;local=EGO/b['relative_directory'];stats=local/'standard_mean_extrinsics.json'
            scope='06–09四轮标准同步通过，10仅诊断；两目排除11号。' if stats.exists() else '01–05五轮；两目排除23号。'
            datebody+='<section><h2>'+html.escape(sub)+'</h2><p>轮次'+html.escape(str(b['runs']))+'；每目'+str(b['size'][0])+'×'+str(b['size'][1])+'。'+scope+'</p>'+button(sub+'/index.html','本批总览')+button(sub+'/left_optical/reviewed_analysis/index.html','左目分析')+button(sub+'/right_optical/reviewed_analysis/index.html','右目分析')
            datereadme+='- ['+sub+']('+sub+'/index.html)：'+str(b['size'])+'，轮次'+str(b['runs'])+'；'+scope+'\n'
            if (local/'selected_extrinsics/index.html').exists():
                datebody+=button(sub+'/selected_extrinsics/index.html','本批已选外参')
                datereadme+='  已选外参：['+sub+'/selected_extrinsics]('+sub+'/selected_extrinsics/index.html)。\n'
            datebody+='</section>'
        datebody+='<p>矩阵平移m、图表mm、角度°，T_tracker_camera为光学目→Tracker。RMS描述同批独立轮次的重复性，不是绝对精度；具体样本、统计分母和排除原因见各批报告。</p>'
        page(directory/'index.html',date+' · Ego两批数据与结果',datebody)
        (directory/'README.md').write_text(datereadme+'\n只整理结果目录；原始/派生数据及历史JSON来源路径不改，旧路径通过scripts/resolve_path.py与迁移映射解析。\n')
    body='<p>按用途选择：已选外参用于读取已确认的安装变换；日期目录保存各批完整分析；诊断附件用于检查图像参数和筛选方案。不同相机批次分别保存，历史选择仍可下载。</p>'
    if (EGO/'parameter_optimization_archive/index.html').exists():
        body+='<section><h2>参数优化试验归档</h2><p>保留角点检测、细化窗口、PnP参数和受控手眼对照，供追溯当前固化方案。使用11月24日、25日已有数据，不是新采集批次。优化方案已用于正式重跑，正式分析和已选外参仍见对应采集日期目录。</p>'+button('parameter_optimization_archive/index.html','参数优化对照与核验归档')+'</section>'
    body+='<section><span class="badge">最近明确选用</span><h2>Tracker—Ego外参 · '+html.escape(chosen['source_batch']+' / '+chosen.get('source_group',''))+'</h2><p>来源：'+html.escape(chosen['reference_frame_of_input'])+'站参考，'+str(chosen['run_count'])+'轮平均；默认Ego坐标系＝左光学目。只适用于所记录相机及Tracker安装。新分析不会自动替换已选文件。</p>'
    body+=button(selected_dir+'/index.html','已选外参说明与下载')+button(selected_dir+'/tracker_ego_extrinsics.json','合并JSON')+button(selected_dir+'/README.md','坐标与文件定义')+'</section>'
    body+='<section><h2>各相机批次的已选结果</h2>'
    for candidate in candidates:
        record=json.loads(candidate.read_text());rel=str(candidate.parent.relative_to(EGO))
        body+='<p>'+html.escape(rel)+'：'+str(record['run_count'])+'轮，'+html.escape(record['reference_frame_of_input'])+'；光学目'+html.escape(str(list(record['eyes'])))+'。<a href="'+rel+'/index.html">说明与下载</a></p>'
    body+='</section><h2>按采集日期和批次查看分析</h2><div class="grid">'
    for b in batches:
        d=b['relative_directory'];label='；'.join(('左目' if eye=='left_optical' else '右目')+str(numbers) for eye,numbers in b['exclusions'].items())
        body+='<div class="card"><h2>'+html.escape(b['label'])+'</h2><p>'+str(len(b['runs']))+'轮 · 每目'+str(b['size'][0])+'×'+str(b['size'][1])+'<br>手眼排除编号：'+html.escape(label)+'<br>主输入参考：'+html.escape(b['primary_station'])+'</p>'
        if b.get('hardware_identity'):body+='<p>硬件：与11月25日同机，与11月24日第一批相机不同。</p>'
        if (EGO/d/'standard_mean_extrinsics.json').exists():body+='<p><strong>原标准：4轮通过，第10轮同步未通过。</strong></p>'+button(d+'/standard_handeye.html','标准通过外参与空间图')
        body+=button(d+'/index.html','本批总览')+button(d+'/left_optical/reviewed_analysis/index.html','左目分析')+button(d+'/right_optical/reviewed_analysis/index.html','右目分析')
        if (EGO/d/'diagnostics/index.html').exists():body+=button(d+'/diagnostics/index.html','诊断与对照')
        if (EGO/d/'corner_observations.html').exists():body+=button(d+'/corner_observations.html','真实角点与大圈图')
        if (EGO/d/'refresh_comparison.html').exists():body+=button(d+'/refresh_comparison.html','覆盖前后对照')
        if (EGO/d/'detection_optimization_copy/comparison.html').exists():body+=button(d+'/detection_optimization_copy/comparison.html','AprilGrid检测优化对照')
        body+='<p><a href="'+d+'/README.md">本批文件说明</a> · <a href="'+d+'/mean_extrinsics_all_references.json">各参考平均外参</a></p></div>'
    body+='</div><section><h2>如何区分这些结果</h2><p><strong>左右目：</strong>每个日期的left_optical和right_optical分别是一只光学相机；各自7项分析包含同批Tracker轨迹、波动、手眼外参和相机相对板位置。不能把两目外参直接平均为一个相机原点。</p><p><strong>相机编号映射：</strong>11月24日1080高批次的cam0在视频右半；11月25日1200高新XML的cam0在视频左半。每批按独立核验的映射处理，不混用内参或视频半边。基站序列号也按本批实际记录。</p><p><strong>数值含义：</strong>T_tracker_camera为相机→Tracker，平移m、图表mm、角度°；RMS描述重复性，不是真值精度。帧号是本轮姿态编号，轮次是独立采集。筛除记录保留且不重新编号，详细公式、统计样本及缺失策略见对应页面。</p></section>'
    paused=ROOT/'log/2026-11-25-ego-results-layout/paused_batch_02/README.md'
    resumed=any(b['relative_directory']=='2026-11-24/batch_02' for b in batches)
    if paused.exists():body+='<section><h2>历史记录</h2><p>'+('11月24日第二批06–10已按用户恢复的数据重新分析；旧暂停期预检查仍保留归档，与恢复后的结果分开。' if resumed else '11月24日第二批06–10的旧预检查归档保留；是否完成恢复后的分析请以本页批次列表为准。')+'</p><p><a href="'+os.path.relpath(paused,EGO)+'">旧暂停期说明</a> · <a href="../../docs/archive/migrations/2026-11-25-ego-results-layout/README.md">目录整理和迁移核验</a> · <a href="../../log/2026-11-25-ego-before-left-exclude-keyframe11/README.md">11月25日左目排除11号前的版本</a></p></section>'
    page(EGO/'index.html','Tracker—Ego 双目分析结果',body)
    (EGO/'README.md').write_text('''# Tracker—Ego结果导航

优先打开[index.html](index.html)。本目录按“已选外参”和“采集日期/批次”区分用途，导航刷新不改动标定数值。

```text
results/ego/
├── index.html / README.md / catalog.json    全部结果导航和机器可读目录
├── 2026-11-24/                             同日两批、不同相机，目录根只放两批导航
│   ├── index.html / README.md              两批统一导航
│   ├── batch_01/                          第一批01–05，原1080高相机，含独立selected_extrinsics
│   └── batch_02/                          第二批06–10，新1200高相机，含独立selected_extrinsics
└── 2026-11-25/                             1200高批次；左目排除11号、右目不变，23号按质量纳入
    ├── left_optical/ / right_optical/      每目标准7项和各参考逐轮手眼
    ├── diagnostics/                       极线横线图、11号排除对照、XML映射核验
    ├── camera_only/                       独立相机PnP/原图与双目一致性
    └── mean_extrinsics/                    按目和参考分开的平均外参
```

- [第一批原相机已选外参](2026-11-24/batch_01/selected_extrinsics/index.html)：720站五轮均值，按用户授权同步重算；旧版在log归档。
- [2026-11-24完整分析](2026-11-24/index.html) · [文件说明](2026-11-24/README.md)。
- [2026-11-25完整分析](2026-11-25/index.html) · [文件说明](2026-11-25/README.md) · [诊断附件](2026-11-25/diagnostics/index.html)。

11月24日第二批06–10的旧暂停期预检查归档在log/2026-11-25-ego-results-layout/paused_batch_02。用户恢复后的结果独立保存在2026-11-24/batch_02（入口存在时见总导航），与第一批为不同物理相机，与11月25日为同一相机。

矩阵T_tracker_camera为对应光学目→Tracker，平移m，图表mm，四元数xyzw；默认单个Ego取左光学目。日期之间的内参分辨率、半边映射、基站和排除编号不同，不能混合统计。跨轮重复性、窗口内抖动和拟合残差分别解释，均不等于绝对精度。

详细迁移清单、逐文件SHA和链接核验：[目录整理记录](../../docs/archive/migrations/2026-11-25-ego-results-layout/README.md)。历史JSON及其路径/SHA不批量修改，读取迁移来源用scripts/resolve_path.py；没有建立兼容软链接。导航可用scripts/build_ego_results_overview.py重新生成。
''')
    with (EGO/'README.md').open('a') as f:
        f.write('\n最近明确选用：['+selected_dir+']('+selected_dir+'/index.html)，'+str(chosen['run_count'])+'轮，光学目'+str(list(chosen['eyes']))+'；各批已选结果均保留，详见总导航。\n')
    (EGO/'catalog.json').write_text(json.dumps(dict(selected_extrinsics=str(selected.relative_to(EGO)),
        all_selected_extrinsics=[str(p.relative_to(EGO)) for p in candidates],
        selected_source_batch=chosen['source_batch'], selected_source_group=chosen.get('source_group'), batches=batches,
        paused_batch_archive='log/2026-11-25-ego-results-layout/paused_batch_02',
        migration='docs/archive/migrations/2026-11-25-ego-results-layout'), ensure_ascii=False, indent=2)+'\n')
    print('Ego result navigation updated:', EGO/'index.html')


if __name__=='__main__': main()
