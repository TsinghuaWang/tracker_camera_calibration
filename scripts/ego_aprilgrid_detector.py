#!/usr/bin/env python3
"""Ego-only multipass AprilGrid observations; never synthesize missing corners."""
from collections import defaultdict
import copy
import cv2
import numpy as np

DEFAULT_PASSES=[
 dict(name='native',scale=1.,parameters={}),
 dict(name='sample8_margin30',scale=1.,parameters=dict(perspectiveRemovePixelPerCell=8,perspectiveRemoveIgnoredMarginPerCell=.3)),
 dict(name='dense3_sample8',scale=1.,parameters=dict(adaptiveThreshWinSizeMax=63,adaptiveThreshWinSizeStep=4,adaptiveThreshConstant=3.,perspectiveRemovePixelPerCell=8,perspectiveRemoveIgnoredMarginPerCell=.3)),
 dict(name='scale2_sample8',scale=2.,parameters=dict(perspectiveRemovePixelPerCell=8,perspectiveRemoveIgnoredMarginPerCell=.3)),
 dict(name='april_quad',scale=1.,parameters=dict(cornerRefinementMethod=cv2.aruco.CORNER_REFINE_APRILTAG,perspectiveRemovePixelPerCell=8,perspectiveRemoveIgnoredMarginPerCell=.3)),
]
ALLOWED={'perspectiveRemovePixelPerCell','perspectiveRemoveIgnoredMarginPerCell','adaptiveThreshWinSizeMax','adaptiveThreshWinSizeStep','adaptiveThreshConstant','cornerRefinementMethod','aprilTagQuadSigma','aprilTagMaxLineFitMse'}
class EgoAprilGridDetector:
    def __init__(self,board,opts,builder):
        self.board=board;self.opts=opts;self.passes=copy.deepcopy(opts.get('ego_detection_passes',DEFAULT_PASSES));self.detectors=[]
        for item in self.passes:
            if not 1<=item['scale']<=2:raise ValueError('Ego detector scales must lie in[1,2]')
            if set(item['parameters'])-ALLOWED:raise ValueError('Unsupported Ego detection parameter')
            det=builder();p=det.getDetectorParameters()
            for key,value in item['parameters'].items():setattr(p,key,value)
            det.setDetectorParameters(p);self.detectors.append(det)
        self.last_diagnostics={}
    def getDictionary(self):return self.detectors[0].getDictionary()
    def getDetectorParameters(self):return self.detectors[0].getDetectorParameters()
    def detectMarkers(self,gray):
        if gray.ndim!=2:raise ValueError('Expected original grayscale image')
        observations=defaultdict(list);passcounts={};rejected=[]
        for spec,det in zip(self.passes,self.detectors):
            scale=spec['scale'];im=gray if scale==1 else cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            corners,ids,bad=det.detectMarkers(im);passcounts[spec['name']]=0
            for q in bad:
                q=np.asarray(q,float);rejected.append(((q+.5)/scale-.5).astype(np.float32))
            if ids is None:continue
            for q,idx in zip(corners,ids.ravel()):
                idx=int(idx)
                if not 0<=idx<self.board['rows']*self.board['columns']:continue
                # cv::resize maps pixel centers: native=(resized+0.5)/scale-0.5.
                xy=(q.reshape(4,2).astype(float)+.5)/scale-.5
                observations[idx].append(dict(profile=spec['name'],corners=xy));passcounts[spec['name']]+=1
        final=[];tags=[];trace=[]
        for idx,items in sorted(observations.items()):
            clusters=[]
            for item in items:
                q=item['corners'];side=float(np.linalg.norm(q-np.roll(q,1,axis=0),axis=1).mean());threshold=max(2.,side*.12)
                group=next((g for g in clusters if np.linalg.norm(q-np.median([v['corners'] for v in g],axis=0),axis=1).mean()<threshold),None)
                if group is None:clusters.append([item])
                else:group.append(item)
            clusters.sort(key=lambda g:(len({v['profile'] for v in g}),any(v['profile']=='native' for v in g)),reverse=True)
            if len(clusters)>1 and len(clusters[0])==len(clusters[1]) and len(clusters[0])>=2:
                trace.append(dict(id=idx,status='rejected_ambiguous_spatial_clusters'));continue
            chosen=clusters[0]
            prefix=self.opts.get('ego_corner_position_preference_prefix')
            location_items=[v for v in chosen if v['profile'].startswith(prefix)] if prefix else chosen
            if not location_items:location_items=chosen
            q=np.median([v['corners'] for v in location_items],axis=0).astype(np.float32);before=q.copy();refined=False
            if self.opts.get('ego_corner_merge','median_subpix')=='median_subpix':
                module=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1).mean()/(6+2*self.board['marker_border_bits'])
                w=max(1,min(3,int(module*.7)))
                if (q[:,0]>w+1).all() and (q[:,1]>w+1).all() and (q[:,0]<gray.shape[1]-w-2).all() and (q[:,1]<gray.shape[0]-w-2).all():
                    refined_q=cv2.cornerSubPix(gray,q.copy().reshape(4,1,2),(w,w),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,100,.005)).reshape(4,2)
                    if np.linalg.norm(refined_q-q,axis=1).max()<=1.5:q=refined_q;refined=True
            final.append(q.reshape(1,4,2));tags.append(idx)
            trace.append(dict(id=idx,status='observed',profiles=[v['profile'] for v in chosen],corner_location_profiles=[v['profile'] for v in location_items],raw_pixel_candidates=[v['corners'].tolist() for v in chosen],merged_original_px=before.tolist(),final_original_px=q.tolist(),refined_on_original_gray=refined))
        self.last_diagnostics=dict(pass_counts=passcounts,unique_tag_count=len(tags),maximum_unique_tags=36,unique_observed_corners=len(tags)*4,merge=self.opts.get('ego_corner_merge','median_subpix'),tags=trace,source_domain='Original image; resized candidates mapped using pixel centers; one observation per ID/corner; no projected corner filling.')
        return final,np.array(tags,np.int32).reshape(-1,1) if tags else None,rejected

class EgoCountFallbackDetector:
    """Fixed per-image observation-count rule; no cross-run pose/variance input."""
    def __init__(self,primary,fallback,minimum_tags):
        self.primary=primary;self.fallback=fallback;self.minimum_tags=minimum_tags;self.last_diagnostics={}
        self.fallback_label=f'native_subpix_{fallback.getDictionary().maxCorrectionBits}bit'
    def getDictionary(self):return self.primary.getDictionary()
    def getDetectorParameters(self):return self.primary.getDetectorParameters()
    def detectMarkers(self,gray):
        cs,ids,bad=self.primary.detectMarkers(gray);n=0 if ids is None else len(ids)
        self.last_diagnostics=copy.deepcopy(self.primary.last_diagnostics)
        self.last_diagnostics['count_fallback']=dict(primary_tags=n,minimum_tags=self.minimum_tags,selected='april',rule='Use actual native SUBPIX observations only when primary decoded tags<24 and native decodes more; no pose/cross-run data used.')
        if n>=self.minimum_tags:return cs,ids,bad
        fs,fi,fb=self.fallback.detectMarkers(gray);total=self.primary.board['rows']*self.primary.board['columns'];nf=0 if fi is None else sum(0<=int(i)<total for i in fi.ravel())
        self.last_diagnostics['count_fallback']['native_tags']=nf
        if nf<=n:return cs,ids,bad
        pairs=sorted((int(i),q) for i,q in zip(fi.ravel(),fs) if 0<=int(i)<total)
        self.last_diagnostics['count_fallback']['selected']=self.fallback_label
        self.last_diagnostics['tags']=[dict(id=i,status='observed',profiles=[self.fallback_label],corner_location_profiles=[self.fallback_label],final_original_px=q.reshape(4,2).tolist(),raw_pixel_candidates=[q.reshape(4,2).tolist()],merged_original_px=q.reshape(4,2).tolist(),refined_on_original_gray=True) for i,q in pairs]
        self.last_diagnostics['unique_tag_count']=len(pairs);self.last_diagnostics['unique_observed_corners']=len(pairs)*4
        return [q for _,q in pairs],np.array([i for i,_ in pairs],np.int32).reshape(-1,1),fb

def configuration_for_eye(c,eye):
    """An optical eye may have its own fixed processing parameters, never intrinsics."""
    override=c['eyes'][eye].get('pose_estimation_override')
    if override is None:return c
    result=copy.deepcopy(c);result['_defaults']['pose_estimation']=copy.deepcopy(override)
    return result

def build_detector(c):
    import analyze_ego_stereo as e
    opts=c['_defaults']['pose_estimation']
    if opts.get('ego_detection_mode')!='multipass':return e.detector(c['_board'],opts)
    def builder():
        det=e.detector(c['_board'],opts)
        extra=opts.get('ego_experimental_decoder_bits')
        if extra is not None:
            if c['_board']['dictionary']!='DICT_APRILTAG_36h11' or type(extra) is not int or extra not in (3,4,5):
                raise ValueError('Explicit experimental extended decoder only supports36h11 and3/4/5bits')
            dictionary=det.getDictionary();dictionary.maxCorrectionBits=extra;det.setDictionary(dictionary)
        return det
    primary=EgoAprilGridDetector(c['_board'],opts,builder)
    if opts.get('ego_native_fallback_below_tags'):
        fallback=e.detector(c['_board'],opts)
        fallback_bits=opts.get('ego_native_fallback_decoder_bits',2)
        if type(fallback_bits) is not int or fallback_bits not in (2,3,4,5):raise ValueError('Invalid bounded native fallback decoder')
        dictionary=fallback.getDictionary();dictionary.maxCorrectionBits=fallback_bits;fallback.setDictionary(dictionary)
        return EgoCountFallbackDetector(primary,fallback,int(opts['ego_native_fallback_below_tags']))
    return primary
