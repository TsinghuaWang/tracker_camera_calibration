#!/usr/bin/env python3
"""Navigation for an explicitly named Ego results root, preserving existing batches."""
import argparse
import html
import json
import os
from pathlib import Path
import shutil
import analyze_ego_stereo as e


def build(root,name):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    backup=e.ROOT/'log'/f'{name}-before-new-batch-navigation'
    for item in ['index.html','README.md','catalog.json']:
        source=root/item;target=backup/item
        if source.exists() and not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    batches=[];selections=[]
    for date in sorted(root.glob('20??-??-??'),reverse=True):
        if not date.is_dir():continue
        candidates=[date] if (date/'left_optical').is_dir() else [p for p in date.iterdir() if p.is_dir() and (p/'left_optical').is_dir()]
        for folder in sorted(candidates):
            if not (folder/'index.html').exists():continue
            audit=e.read(folder/'input_audit.json') if (folder/'input_audit.json').exists() else {}
            run_ids=[r['run'] for r in audit.get('runs',[])]
            props=audit.get('runs',[{}])[0].get('video_properties',{})
            batch=dict(date=date.name,group=folder.name if folder!=date else '',path=os.path.relpath(folder,root),runs=run_ids,
                per_eye_size=[props.get('width',0)//2,props.get('height',0)] if props else None)
            batches.append(batch)
            selected=folder/'selected_extrinsics/tracker_ego_extrinsics.json'
            if selected.exists():
                s=e.read(selected)
                selections.append(dict(batch=batch,link=os.path.relpath(selected.parent,root),reference=s.get('reference_frame_of_input'),runs=s.get('selected_runs'),default_frame=s.get('default_ego_frame')))
    body='<p>按实际采集日期、独立批次和光学目查看。不同硬件/采集组分别统计，两目不当成双倍录制轮数。所有手眼T_tracker_camera表示光学目→Tracker，矩阵平移m，图表mm/°；RMS为重复性，不是绝对精度。</p>'
    body+='<h2>采集批次</h2><table border="1" cellpadding="8"><tr><th>实际采集日期/组</th><th>独立轮次</th><th>每目分辨率</th><th>结果入口</th></tr>'
    for b in batches:
        rel=b['path'];links='<a href="'+rel+'/index.html">完整分析</a> · <a href="'+rel+'/left_optical/reviewed_analysis/index.html">左目7项</a> · <a href="'+rel+'/right_optical/reviewed_analysis/index.html">右目7项</a>'
        body+='<tr><td>'+html.escape(b['date']+('/'+b['group'] if b['group'] else ''))+'</td><td>'+html.escape(str(b['runs']))+'</td><td>'+html.escape(str(b['per_eye_size']))+'</td><td>'+links+'</td></tr>'
    body+='</table><h2>原已选交付外参</h2><p>仅列用户已有选取，不因为新增分析或RMS大小自动替换；只适用于所记相机/Tracker安装。新批次各参考的均值在该批完整分析中。</p><ul>'
    for s in selections:body+='<li><a href="'+s['link']+'/index.html">'+html.escape(s['batch']['date']+'/'+s['batch']['group'])+'</a>：参考'+html.escape(str(s['reference']))+'，轮次'+html.escape(str(s['runs']))+'</li>'
    body+='</ul>'
    if (root/'parameter_optimization_archive/index.html').exists():body+='<h2>参数优化试验归档</h2><p><a href="parameter_optimization_archive/index.html">参数比较与核验记录</a>：用于追溯固化方案，不是新增采集批次。</p>'
    body+='<p><a href="'+os.path.relpath(e.ROOT/'docs/Ego独立手眼标定pipeline.md',root)+'">当前Tracker–Ego标准流程</a> · <a href="catalog.json">批次导航数据</a></p>'
    e.write_page(root/'index.html',name+' · Tracker双目手眼标定结果',body,[])
    e.save(root/'catalog.json',dict(camera_directory_name=name,batches=batches,selections=selections,scope='Navigation only; no transformations or result values rewritten. Dates name actual acquisition batches.'))
    (root/'README.md').write_text('# '+name+' 结果导航\n\n打开[index.html](index.html)按真实采集日期/批次查看，历史结果保留。新增分析不会自动替换已有selected_extrinsics。\n\n'+''.join('- ['+b['date']+('/'+b['group'] if b['group'] else '')+']('+b['path']+'/index.html)，轮次'+str(b['runs'])+'。\n' for b in batches))
    print('RESULT CATALOG',root/'index.html',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True,type=Path);parser.add_argument('--name',required=True);args=parser.parse_args();build(args.root.resolve(),args.name)
