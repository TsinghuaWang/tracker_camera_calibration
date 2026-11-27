#!/usr/bin/env python3
"""Fresh extraction/PnP/per-station calibration and common seven-section report."""
import argparse,subprocess,sys
import portable_lock
import cv2
import handeye_pipeline as p
from portable_progress import emit
from portable_workers import parse_workers
cv2.setNumThreads(1)
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--config',required=True)
 parser.add_argument('--workers',type=parse_workers,help='Parallel GoPro video scan workers (default: up to four).')
 args=parser.parse_args()
 file=p.path(args.config);cfg=p.read_configuration(file,allow_unresolved_keyframes=True);base=cfg['_paths']['handeye_directory'].parent;base.mkdir(parents=True,exist_ok=True);lockfile=portable_lock.acquire(base/'.batch.lock');statusfile=base/'batch_status.json';status=p.load(statusfile) if statusfile.exists() else dict(config=str(file),steps={},status='running')
 completed=0;total=7+3*len(cfg['reference_configs'])+bool(cfg.get('keyframe_count_file'))+bool(cfg.get('round_selection_file'))
 def stage(label,fn):
  nonlocal completed
  emit('gopro',completed,total,label)
  if status['steps'].get(label)=='passed':
   completed+=1;print('RESUME SKIP',label,flush=True);return
  print('START',label,flush=True);status['status']='running';status['steps'][label]='running';p.save(statusfile,status)
  try:fn()
  except Exception as e:status['status']='failed';status['steps'][label]='failed';status['error']=str(e);p.save(statusfile,status);raise
  status['steps'][label]='passed';p.save(statusfile,status);print('DONE',label,flush=True)
  completed+=1
 stage('preflight',lambda:p.preflight(cfg))
 def scan_progress(_, finished_rounds, rounds, detail):
  emit('gopro',completed+finished_rounds/rounds,total,detail)
 stage('扫描GoPro视频',lambda:p.scan_gopro_runs(cfg,args.workers,report_progress=scan_progress))
 if cfg.get('keyframe_count_file'):
  if cfg['expected_keyframes'] is None:status['steps'].pop('识别GoPro中途静止段',None)
  stage('识别GoPro中途静止段',lambda:p.infer_gopro_keyframe_count(cfg))
  cfg=p.read_configuration(file)
 stage('extract',lambda:p.extract_stage(cfg,scan=False));stage('camera',lambda:p.camera_stage(cfg))
 if cfg.get('round_selection_file'):
  stage('筛选GoPro有效配对',lambda:p.qualify_gopro_pairs(cfg))
  cfg=p.read_configuration(file)
 for ref_file in cfg['reference_configs']:
  rc=p.read_configuration(p.path(ref_file));s=rc['reference_station'];stage(s+'_station',lambda:p.station_stage(rc));stage(s+'_calibrate',lambda:p.calibrate_stage(rc));stage(s+'_report',lambda:p.report_stage(rc))
 stage('native_world_handeye',lambda:subprocess.run([sys.executable,str(p.PROJECT/'scripts/calibrate_handeye_world.py'),'--config',str(file)],cwd=p.PROJECT,check=True))
 stage('seven_section_report_world_v1',lambda:subprocess.run([sys.executable,str(p.PROJECT/'scripts/unified_batch_report.py'),'--config',str(file)],cwd=p.PROJECT,check=True))
 stage('tracker_trajectory_playback',lambda:subprocess.run([sys.executable,str(p.PROJECT/'scripts/add_tracker_playback.py'),'--config',str(file)],cwd=p.PROJECT,check=True))
 status['status']='passed';p.save(statusfile,status)
 emit('gopro',completed,total,'GoPro 分析与报告完成')
if __name__=='__main__':main()
