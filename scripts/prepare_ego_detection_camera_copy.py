#!/usr/bin/env python3
"""Re-estimate camera poses on exact original Ego images in a separate experiment."""
import argparse,copy,os,shutil
from pathlib import Path
import cv2,numpy as np
import analyze_ego_stereo as e
from resolve_path import resolve_recorded_path

def prepare(config,base_config,detector_factory=None):
    c=e.load_config(config);base=e.load_config(base_config);cv2.setNumThreads(1)
    assert c['_derived']!=base['_derived'] and c['_out']!=base['_out']
    strip_processing=lambda eyes:{eye:{k:v for k,v in info.items() if k!='pose_estimation_override'} for eye,info in eyes.items()}
    assert strip_processing(c['eyes'])==strip_processing(base['eyes']) and c['intrinsics_source']==base['intrinsics_source']
    det=detector_factory(c) if detector_factory else e.detector(c['_board'],c['_defaults']['pose_estimation']);cfg=dict(c['_defaults'],board=c['_board'])
    for eye,opts in c['eyes'].items():
        from ego_aprilgrid_detector import configuration_for_eye
        eye_c=configuration_for_eye(c,eye);cfg=dict(eye_c['_defaults'],board=c['_board'])
        det=detector_factory(eye_c) if detector_factory else e.detector(c['_board'],eye_c['_defaults']['pose_estimation'])
        K=np.array(opts['intrinsics']['camera_matrix'],float);D=np.array(opts['intrinsics']['dist_coeffs'],float);size=tuple(opts['intrinsics']['image_size'])
        Kn=cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K,D,size,np.eye(3),balance=1.,new_size=size)
        for run in c['runs']:
            old=base['_derived']/'camera_poses'/eye/run;dest=c['_derived']/'camera_poses'/eye/run;dest.mkdir(parents=True,exist_ok=True)
            original=e.read(old/'poses.json');poses=[];thumbs=[]
            for rec in original['poses']:
                name=Path(rec['original_image']).name.removesuffix('_original.png')
                source=resolve_recorded_path(rec['original_image'],expected_sha256=rec['original_image_sha256'],recorded_in=old/'poses.json')
                image=cv2.imread(str(source));cv2.setRNGSeed(0)
                from ego_camera_pose_quality import solve_pose_with_quality
                result,obs=solve_pose_with_quality(image,det,cfg,K,D)
                if hasattr(det,'last_diagnostics'):result['detection_trace']=copy.deepcopy(det.last_diagnostics)
                # Copy only source/selection fields; never retain an old failed pose's scientific result.
                for key in ['kind','keyframe','segment','plateau_start_video_s','plateau_end_video_s','plateau_midpoint_video_s','frame_index','video_time_seconds','tracker_pairing_status','return_detection','eye','run','source_video']:
                    if key in rec:result[key]=copy.deepcopy(rec[key])
                imagefile=dest/(name+'_original.png');shutil.copy2(source,imagefile)
                assert e.sha(imagefile)==rec['original_image_sha256']
                rectfile=dest/(name+'_rectified.jpg');shutil.copy2(old/rectfile.name,rectfile);rect=cv2.imread(str(rectfile))
                overlay=e.pnp.overlay(rect,obs,Kn,result);cv2.imwrite(str(dest/(name+'_overlay.jpg')),overlay,[cv2.IMWRITE_JPEG_QUALITY,95])
                if obs is not None:
                    obj,pix,used,x=obs;un=cv2.fisheye.undistortPoints(pix.reshape(-1,1,2),K,D,P=Kn).reshape(-1,2);pr=cv2.projectPoints(obj,x[:3],x[3:],Kn,None)[0].reshape(-1,2)
                    result['rectified_reprojection_rms_px']=float(np.sqrt(np.mean(np.sum((pr[used]-un[used])**2,axis=1))))
                    raw=image.copy();cs=np.array(pix).reshape(-1,4,2);ids=np.array(result['detected_tag_ids']);usedmask=np.array(used).reshape(-1,4)
                    for idx,points,mask in zip(ids,cs,usedmask):
                        cv2.polylines(raw,[np.round(points).astype(np.int32)],True,(0,220,0),1,cv2.LINE_AA);cv2.putText(raw,str(idx),tuple(np.round(points.mean(0)).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,255),1,cv2.LINE_AA)
                    cv2.imwrite(str(dest/(name+'_original_detections.jpg')),raw,[cv2.IMWRITE_JPEG_QUALITY,96])
                result.update(original_image=e.relative(imagefile),original_image_sha256=e.sha(imagefile),detector_configuration=dict(max_correction_bits=det.getDictionary().maxCorrectionBits,error_correction_rate=det.getDetectorParameters().errorCorrectionRate),original_image_source=rec['original_image'])
                poses.append(result);thumb=cv2.resize(overlay,(480,300));cv2.putText(thumb,f'{run}/{name}',(8,285),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,80,0),1,cv2.LINE_AA);thumbs.append(thumb)
            canvas=np.full((((len(thumbs)+3)//4)*300,1920,3),245,np.uint8)
            for i,thumb in enumerate(thumbs):canvas[(i//4)*300:(i//4+1)*300,(i%4)*480:(i%4+1)*480]=thumb
            cv2.imwrite(str(dest/'contact_sheet.jpg'),canvas,[cv2.IMWRITE_JPEG_QUALITY,93])
            bundle=dict(run=run,eye=eye,original_intrinsics=opts['intrinsics'],rectified_intrinsics=original['rectified_intrinsics'],poses=poses,board=c['_board'],code_sha256=e.sha(e.pnp.__file__),detector_code_sha256=e.sha(e.__file__),detector_configuration=c['_defaults']['pose_estimation'],original_camera_poses_source=e.relative(old/'poses.json'),original_camera_poses_sha256=e.sha(old/'poses.json'),tracker_pairing_status='unchanged_original_windows_reused_downstream')
            e.save(dest/'poses.json',bundle);print('CAMERA COPY',eye,run,'valid',sum(r['status']=='ok' and bool(r.get('keyframe')) for r in poses),flush=True)
    e.camera_report(c)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',required=True,type=Path);ap.add_argument('--base-config',required=True,type=Path);a=ap.parse_args();prepare(a.config,a.base_config)
