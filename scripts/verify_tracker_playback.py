#!/usr/bin/env python3
"""Independently check replay samples, rotations, original HTML and offline links."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote,urlsplit

import numpy as np
from scipy.spatial.transform import Rotation
import handeye_pipeline as p
import explain_html_reports as explanations


def verify(cfg):
    base=cfg['_paths']['handeye_directory'].parent
    report=p.load(base/'trajectory_playback_verification.json')
    bundle=base/'assets/tracker_playback'
    views=json.loads((bundle/'views.js').read_text().split('=',1)[1].rsplit(';',1)[0])
    samples=0;valid_count=0;max_rotation_error=0.;html_count=0;links=0
    for record in report['streams']:
        text=p.path(record['bundle_file']).read_text()
        decoder=json.JSONDecoder();rest=text[len('window.TrackerPlayback.register('):]
        key,end=decoder.raw_decode(rest);payload,end2=decoder.raw_decode(rest[end+1:]);assert rest[end+1:][end2:].strip()==');'
        assert key==record['frame']+'/'+record['run'] and payload['source_sha256']==record['source_sha256']
        assert p.sha(p.path(record['source_npz']))==record['source_sha256']
        def array(name,dtype):return np.frombuffer(base64.b64decode(payload[name]),dtype=dtype)
        t=array('time_f64','<f8');idx=array('sample_index_u32','<u4');valid=array('valid_u8','u1').astype(bool)
        points=array('position_mm_f64','<f8').reshape(-1,3);quat=array('quaternion_xyzw_f64','<f8').reshape(-1,4)
        with np.load(p.path(record['source_npz'])) as z:
            if record['frame'] in ['raw','standing']:T=z['T_'+record['frame']+'_tracker'];v=z[record['frame']+'_valid']
            else:T=z['T_station_tracker'];v=z['valid']
            assert np.array_equal(t,z['time_relative_s']) and np.array_equal(idx,z['sample_index'])
            assert np.array_equal(valid,v) and len(t)==payload['n']==record['samples']
            assert np.array_equal(points[valid],T[valid,:3,3]*1000)
            restored=Rotation.from_quat(quat[valid]).as_matrix();error=float(np.max(abs(restored-T[valid,:3,:3])))
            assert error<1e-12;max_rotation_error=max(max_rotation_error,error)
            assert np.allclose(np.linalg.norm(quat[valid],axis=1),1,atol=1e-14)
        assert payload['max_gap_s']==.1;samples+=len(t);valid_count+=int(valid.sum())
    for page in report['pages']:
        file=p.path(page['path']);current=file.read_text()
        backup=gzip.decompress(p.path(page['backup']).read_bytes()).decode()
        def strip(s):
            clean=re.sub(r'<!-- tracker-time-playback:v1:start -->.*?<!-- tracker-time-playback:v1:end -->','',explanations.original(s),flags=re.S)
            # Later report qualification adds this marked prose-only banner; Plotly payloads
            # and all source samples are still compared independently below/above.
            return re.sub(r'<aside id="original-standard-sync-status"[^>]*>.*?</aside>','',clean,flags=re.S)
        assert strip(current)==strip(backup),str(file)
        assert explanations.plots(strip(current))==explanations.plots(strip(backup))
        iframes=re.findall(r'<iframe\b[^>]*src="([^"]+)"',current)
        assert len(iframes)==page['figures']
        for src in iframes:
            assert (file.parent/unquote(urlsplit(src).path)).resolve()==(bundle/'player.html').resolve()
            view=urlsplit(src).query.split('view=',1)[1];assert view in views['views']
        html_count+=1
    for f,h in report['protected_scientific_sha256'].items():assert p.sha(p.path(f))==h,f
    for f,h in report['source_sha256'].items():assert p.sha(p.path(f))==h,f
    for f,h in report['source_code_sha256'].items():
        # Each generated report freezes its actual playback JS beside the data.
        # Later improvements to the shared source must not invalidate old bundles.
        code=bundle/'tracker_pose_playback.js' if f=='assets/tracker_pose_playback.js' else p.path(f)
        assert p.sha(code)==h,f
    broken=[]
    files=list(base.rglob('*.html'))+[p.path(r['path']) for r in report['pages'] if not p.path(r['path']).is_relative_to(base)]
    for file in files:
        text=file.read_text();clean=re.sub(r'<script\b[^>]*>.*?</script>','',text,flags=re.S)
        for href in re.findall(r'(?:href|src)=["\']([^"\']+)',clean)+re.findall(r'<script\b[^>]*src=["\']([^"\']+)',text):
            u=urlsplit(href)
            if u.scheme or u.netloc or not u.path:continue
            links+=1
            if not (file.parent/unquote(u.path)).exists():broken.append([str(file),href])
    assert not broken,broken
    for key,file in views['streams'].items():assert (bundle/file).exists(),key
    result=dict(status='passed',source_samples=samples,valid_source_samples=valid_count,source_streams=len(report['streams']),
                exact_original_time_position_validity_and_indices=True,max_quaternion_reconstruction_error=max_rotation_error,
                original_trajectory_html_restored_and_compared=html_count,protected_scientific_json_unchanged=len(report['protected_scientific_sha256']),
                local_links_checked=links,broken_links=broken,verifier_sha256=p.sha(Path(__file__)))
    p.save(base/'trajectory_playback_independent_verification.json',result)
    print('REPLAY INDEPENDENT VERIFIED',json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);args=parser.parse_args();verify(p.read_configuration(p.path(args.config)))
