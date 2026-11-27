#!/usr/bin/env python3
"""Render actual observed corners, PnP masks and fisheye reprojections for Ego."""
import argparse,copy,html,json,os
from pathlib import Path
import cv2,numpy as np
import analyze_ego_stereo as e
from ego_aprilgrid_detector import build_detector

def render(config):
    c=e.load_config(config);out=c['_out'];cv2.setNumThreads(1);frames=[];det=build_detector(c)
    accepted=e.read(out/'standard_mean_extrinsics.json')['accepted_runs'] if c.get('strict_standard_sync_only') and (out/'standard_mean_extrinsics.json').exists() else c['runs']
    quality_file=out/'camera_pose_quality.json'
    assessment=e.read(quality_file) if quality_file.exists() else None
    for eye,opts in c['eyes'].items():
        from ego_aprilgrid_detector import configuration_for_eye
        det=build_detector(configuration_for_eye(c,eye))
        K=np.array(opts['intrinsics']['camera_matrix'],float);D=np.array(opts['intrinsics']['dist_coeffs'],float)
        for run in c['runs']:
            source=c['_derived']/'camera_poses'/eye/run/'poses.json';records=e.read(source)['poses']
            for r in records:
                k=r.get('keyframe')
                if not k:continue
                obs=r.get('observations');P=None;predicted=None;mask=None
                if obs:
                    uv=np.array(obs['corners_original_px']);mask=np.array(obs['used_corner_mask'],bool);ids=np.array(obs['corner_tag_ids'],int);P=np.array(obs['object_points_m']);T=np.array(r['T_camera_board']);predicted=e.pnp.project(P,np.r_[r['rvec_camera_board_rad'],r['tvec_camera_board_m']],K,D)
                    assert len(uv)==r['detected_corner_count'] and int(mask.sum())==r['used_corner_count']
                    assert np.isclose(np.sqrt(np.mean(np.sum((predicted[mask]-uv[mask])**2,axis=1))),r['reprojection_rms_px'])
                    origin='Saved original-pixel observations and exact saved PnP mask; no corner generation.'
                else:
                    image=cv2.imread(str(e.ROOT/r['original_image']),0);cs,ids,_=det.detectMarkers(image);pairs=[] if ids is None else [(int(i),q.reshape(4,2)) for i,q in zip(ids.ravel(),cs) if 0<=i<36];pairs.sort();uv=np.concatenate([q for i,q in pairs]) if pairs else np.empty((0,2));ids=np.repeat([i for i,q in pairs],4)
                    origin='Detection-only rerun on identical source image; no reliable PnP/mask available, orange points never labeled PnP inliers.'
                bbox=[0,0,*opts['intrinsics']['image_size']]
                if len(uv):
                    lo=np.maximum(np.floor(uv.min(0)-25),0).astype(int);hi=np.minimum(np.ceil(uv.max(0)+25),opts['intrinsics']['image_size']).astype(int);bbox=[*lo.tolist(),*(hi-lo).tolist()]
                record=dict(eye=eye,run=run,keyframe=k,status=r['status'],standard_sync_run=run in accepted,pnp_frame_accepted=r['status']=='ok',candidate_retained_corner_count=int(mask.sum()) if mask is not None else None,excluded_from_handeye=k in e.excluded_keyframes(c,eye),image=os.path.relpath(e.ROOT/r['original_image'],out),original_image_sha256=r['original_image_sha256'],source_pose_file=e.relative(source),source_pose_sha256=e.sha(source),observed_original_px=uv.tolist(),tag_ids=ids.tolist(),pnp_used_mask=mask.tolist() if mask is not None else None,predicted_original_px=predicted.tolist() if predicted is not None else None,detected_corner_count=len(uv),pnp_used_corner_count=int(mask.sum()) if mask is not None and r['status']=='ok' else 0,pnp_rejected_corner_count=int((~mask).sum()) if mask is not None else None,reprojection_rms_px=r.get('reprojection_rms_px'),crop_xywh=bbox,origin=origin)
                if assessment:
                    group=next((g for g in assessment['eyes'].get(eye,[]) if g['keyframe']==k),None)
                    record['cross_run_position_quality']=dict(group=group,formal_run=run in assessment['run_ids'])
                frames.append(record)
    e.save(out/'corner_observations.json',dict(definition='Measured source-pixel corners, exact PnP inlier mask and original fisheye reprojection; per frame. Colors green=fit retained, red=fit rejected, orange=unfitted detector observations, blue=predicted pixels, yellow=residual vectors. User exclusions independent of PnP masks.',frames=frames))
    samples=out/'assets/corner_observations';samples.mkdir(parents=True,exist_ok=True);samplelinks=[]
    for record in frames:
        if record['eye']!='left_optical' or record['run']!=c['runs'][0] or record['keyframe'] not in [3,19,23]:continue
        image=cv2.imread(str((out/record['image']).resolve()));x,y,w,h=record['crop_xywh'];z=3;crop=cv2.resize(image[y:y+h,x:x+w],None,fx=z,fy=z,interpolation=cv2.INTER_NEAREST)
        for i,point in enumerate(record['observed_original_px']):
            q=tuple(np.round((np.array(point)-[x,y]+.5)*z-.5).astype(int));used=record['pnp_used_mask'][i] if record['pnp_used_mask'] is not None else None
            if used is True and not record['pnp_frame_accepted']:used=None
            if used is False:cv2.drawMarker(crop,q,(0,0,255),cv2.MARKER_TILTED_CROSS,7,1,cv2.LINE_AA)
            else:
                color=(0,190,30) if used else (0,155,255);cv2.circle(crop,q,14,color,2,cv2.LINE_AA)
                if used:cv2.circle(crop,q,2,color,-1,cv2.LINE_AA)
        title=np.full((44,crop.shape[1],3),250,np.uint8);cv2.putText(title,f"{record['run']}/{record['keyframe']:02d} observed={record['detected_corner_count']} used={record['pnp_used_corner_count']}",(8,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(20,20,20),1,cv2.LINE_AA)
        samplefile=samples/f"left_{record['run']}_{record['keyframe']:02d}_observed.png";cv2.imwrite(str(samplefile),np.vstack([title,crop]));samplelinks.append('<a href="'+os.path.relpath(samplefile,out)+'">'+record['run']+'/'+str(record['keyframe'])+'实测角点PNG</a>')
    template='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ego真实角点与PnP筛选</title><style>body{font:16px/1.75 system-ui;margin:24px;color:#234}header{max-width:1250px}.controls{position:sticky;top:0;background:#fff;padding:10px;border:1px solid #bbc;z-index:3}label{margin-right:15px;display:inline-block}select,button{font:inherit;padding:4px;margin:4px}.viewer{overflow:auto;max-height:78vh;background:#ddd;border:1px solid #aaa;margin:12px 0}canvas{display:block}#status{font-weight:bold;padding:8px;background:#eef5ff}table{border-collapse:collapse}td,th{padding:6px;border:1px solid #ccd}</style><header><h1>真实角点检测、PnP保留/剔除与重投影</h1><p><a href="index.html">本版本完整分析</a> · __COMPARE_LINK__ · <a href="corner_observations.json">完整角点像素与筛选数据</a></p><p>__SAMPLES__</p><p>__GROUP__；两目独立观察，原始鱼眼像素坐标，未经由另一目或Tracker补点。每个标签最多4个观测角点，整板36标签理论最多144个；实际出画/遮挡/未可靠解码时不补足数量。编号是本轮关键姿态，不是轮次。本批各目主动排除编号：__EXCLUSIONS__，即使该图PnP通过也不参与手眼。</p><p><b style="color:#009b3a">绿色空心圆＋中心点</b>＝实测角点且被本帧PnP保留；<b style="color:#e52121">红色×</b>＝实测但被PnP剔除；<b style="color:#ce8300">橙色空心圆</b>＝仅有检测或未通过整帧质量门限的候选拟合，不能当作有效PnP内点。<b style="color:#1673ff">蓝色＋</b>＝由已保存拟合与原K/D计算的重投影点（默认关闭；失败帧如有候选拟合，其投影也不表示质量通过）；黄色线＝实测点到真实投影点的残差，长度单位原像素。绿色只表示PnP筛选，不保证该帧参与手眼，不是绝对精度。</p><p>相机模型为原始鱼眼project(K,D,T_camera_board,P_board)。单帧RMS=sqrt(Σ保留角点||u_obs−u_pred||²/M)，M是本帧最终保留角点数，单位px。圆圈仅为显示标识：圆心是实测角点，半径不代表检测区域或误差大小。放大仅影响显示，不新增观测；标签ID单独开关，标签框图与本页逐角点图用途不同。</p></header><div class="controls"><label>光学目<select id="eye"></select></label><label>轮次<select id="run"></select></label><label>原姿态编号<select id="key"></select></label><button id="prev">上一姿态</button><button id="next">下一姿态</button><label>显示放大<select id="zoom"><option>1</option><option>2</option><option selected>3</option><option>4</option><option>6</option></select></label><label><input type="checkbox" id="crop" checked>局部放大</label><br><label><input type="checkbox" id="used" checked>保留/未拟合实测点</label><label><input type="checkbox" id="rejected" checked>剔除点</label><label><input type="checkbox" id="predicted">真实重投影点</label><label><input type="checkbox" id="residual">残差连线</label><label><input type="checkbox" id="ids">标签ID</label><label><input type="checkbox" id="rings" checked>空心大圈</label><label>圆圈半径/显示px<input type="range" id="radius" min="4" max="30" value="14"><span id="radiusvalue">14</span></label></div><div id="status"></div><div class="viewer"><canvas id="canvas"></canvas></div><script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent);const $=id=>document.getElementById(id);let active=null,image=new Image(),generation=0;
function options(id,vals){$(id).innerHTML='';vals.forEach(v=>{const o=document.createElement('option');o.value=v;o.textContent=v;$(id).appendChild(o)})}
options('eye',[...new Set(data.map(r=>r.eye))]);options('run',[...new Set(data.map(r=>r.run))]);options('key',[...new Set(data.map(r=>r.keyframe))]);
function select(){active=data.find(r=>r.eye===$('eye').value&&r.run===$('run').value&&r.keyframe===+$('key').value);if(!active)return;const token=++generation;image=new Image();image.onload=()=>{if(token===generation)draw()};image.src=active.image;const f=v=>v==null?'无可靠拟合':v.toFixed(3);$('status').textContent=`${active.eye} 第${active.run}轮 原${active.keyframe}号｜状态${active.status}｜实测${active.detected_corner_count}点，PnP保留${active.pnp_used_corner_count}点，剔除${active.pnp_rejected_corner_count??'无有效筛选'}点｜${active.pnp_frame_accepted?"通过帧RMS":"候选拟合RMS"} ${f(active.reprojection_rms_px)}px${!active.pnp_frame_accepted&&active.candidate_retained_corner_count!=null?"｜候选内部保留"+active.candidate_retained_corner_count+"点，但整帧未通过":""}${active.excluded_from_handeye?'｜用户排除，不参与手眼':''}${active.standard_sync_run?'':'｜本轮同步未通过，仅诊断，不进入标准外参均值'}`}
function draw(){if(!active||!image.complete||!image.naturalWidth)return;let [x,y,w,h]=$('crop').checked?active.crop_xywh:[0,0,image.naturalWidth,image.naturalHeight];const z=+$('zoom').value,can=$('canvas');can.width=w*z;can.height=h*z;const ctx=can.getContext('2d');ctx.imageSmoothingEnabled=false;ctx.drawImage(image,x,y,w,h,0,0,w*z,h*z);const xy=p=>[(p[0]-x+.5)*z,(p[1]-y+.5)*z];const cross=(p,color)=>{const [a,b]=xy(p);ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(a-3,b);ctx.lineTo(a+3,b);ctx.moveTo(a,b-3);ctx.lineTo(a,b+3);ctx.stroke()};active.observed_original_px.forEach((p,i)=>{const fitted=active.pnp_used_mask?active.pnp_used_mask[i]:null,used=fitted===true&&!active.pnp_frame_accepted?null:fitted,[a,b]=xy(p);if($('residual').checked&&active.predicted_original_px){const [c,d]=xy(active.predicted_original_px[i]);ctx.strokeStyle='#f7c500';ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(c,d);ctx.stroke()}if(used===false&&$('rejected').checked){ctx.strokeStyle='#ff2020';ctx.lineWidth=1.7;ctx.beginPath();ctx.moveTo(a-3,b-3);ctx.lineTo(a+3,b+3);ctx.moveTo(a-3,b+3);ctx.lineTo(a+3,b-3);ctx.stroke()}else if(used!==false&&$('used').checked){const radius=$('rings').checked?+$('radius').value:2.8;ctx.beginPath();ctx.arc(a,b,radius,0,2*Math.PI);ctx.strokeStyle=used===true?'#00bc4c':'#ff9600';ctx.lineWidth=1.6;ctx.stroke();if(used===true){ctx.beginPath();ctx.arc(a,b,1.2,0,2*Math.PI);ctx.fillStyle='#00bc4c';ctx.fill()}}if($('predicted').checked&&active.predicted_original_px)cross(active.predicted_original_px[i],'#1682ff');if($('ids').checked&&i%4===0){ctx.font='bold 13px sans-serif';ctx.fillStyle='#101010';ctx.fillRect(a+5,b-17,30,17);ctx.fillStyle='white';ctx.fillText(String(active.tag_ids[i]),a+6,b-4)}})}
['eye','run','key'].forEach(k=>$(k).addEventListener('change',select));['zoom','crop','used','rejected','predicted','residual','ids','rings'].forEach(k=>$(k).addEventListener('change',draw));$('radius').addEventListener('input',()=>{$('radiusvalue').textContent=$('radius').value;draw()});['prev','next'].forEach((k,i)=>$(k).onclick=()=>{$('key').selectedIndex=Math.max(0,Math.min($('key').options.length-1,$('key').selectedIndex+(i?1:-1)));select()});select();
</script></html>'''
    compare='<a href="comparison.html">参数对照/标签识别图</a>' if (out/'comparison.html').exists() else ('<a href="parameter_comparison.html">参数优化对照</a>' if (out/'parameter_comparison.html').exists() else ('<a href="camera_only/index.html">相机PnP检查</a>' if (out/'camera_only/index.html').exists() else '<a href="index.html">本批分析</a>'))
    text=template.replace('__COMPARE_LINK__',compare).replace('__SAMPLES__',' · '.join(samplelinks)).replace('__EXCLUSIONS__',html.escape(str({eye:e.excluded_keyframes(c,eye) for eye in c['eyes']}))).replace('__GROUP__',html.escape(c['source_batch']+' / '+c.get('batch_label',''))).replace('__DATA__',json.dumps(frames,ensure_ascii=False).replace('</','<\/'))
    (out/'corner_observations.html').write_text(text)
    page=out/'comparison.html'
    if page.exists():
        s=page.read_text();banner='<aside id="true-corner-view" style="padding:16px;background:#e8f6ff;border:1px solid #9ac"><strong>本页原有图片主要是标签识别框与ID。</strong><a href="corner_observations.html">点此查看真正的实测角点、PnP保留/剔除、重投影与逐帧数量</a>，可独立开关图层、放大及选择轮次。</aside>'
        import re
        s=re.sub(r'<aside id="true-corner-view"[\s\S]*?</aside>','',s);s=s.replace('</h1>','</h1>'+banner,1);page.write_text(s)
    print('TRUE CORNER VIEW',out/'corner_observations.html','frames',len(frames))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',required=True,type=Path);a=ap.parse_args();render(a.config)
