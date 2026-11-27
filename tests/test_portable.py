"""Contract tests: raw immutability, input rejection, frozen profiles and relocation."""
import copy
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('portable_runner',PROJECT/'run.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)

def save(file,value):
    file.parent.mkdir(parents=True,exist_ok=True);file.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def write_stereo_fixture(path, width=1920):
    def matrix(name, values):
        rows, cols = values.shape
        data = ' '.join(map(str, values.ravel()))
        return f'<{name}><rows>{rows}</rows><cols>{cols}</cols><data>{data}</data></{name}>'

    nodes = [f'<opencv_storage><distortion_model>equidistant</distortion_model>'
             f'<image_width>{width}</image_width><image_height>1200</image_height>']
    for index in range(2):
        nodes += [matrix(f'cam{index}_K', np.array([[700., 0, width / 2], [0, 700, 600], [0, 0, 1]])),
                  matrix(f'cam{index}_D', np.zeros((4, 1)))]
    nodes += [matrix('R_1_0', np.eye(3)), matrix('T_1_0_mm', np.array([[-55.], [0.], [0.]])),
              '<cam0_input>left_half</cam0_input><cam1_input>right_half</cam1_input></opencv_storage>']
    path.write_text(''.join(nodes))

class PortableContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name);self.dataset=self.base/'dataset'
        m=runner.read(PROJECT/'examples/gopro/dataset.json')
        m.update(id='test',camera_id='C',camera_serial='camera',tracker_serial='tracker',reference_station='station',stations=['station'],runs=['01'])
        m['confirmations']={k:True for k in m['confirmations']};self.m=m
        save(self.dataset/'dataset.json',m)
        save(self.dataset/'intrinsics.json',dict(camera_matrix=[[40,0,32],[0,40,24],[0,0,1]],dist_coeffs=[0,0,0,0],image_size=[64,48],distortion_model='opencv_fisheye'))
        raw=self.dataset/'runs/01'
        save(raw/'job.json',dict(cameras={'C':{'serial':'camera'}},tracker={'serial':'tracker'},board=dict(rows=6,columns=6,marker_mm=55,spacing_mm=16.5)))
        save(raw/'export.json',{'fixture':True});save(raw/'tracker/metadata.json',{'fixture':True})
        T=np.eye(4).tolist();pose=dict(matrix=T,connected=True,pose_valid=True,usable=True,tracking_result=200,velocity_m_s=[0,0,0],angular_velocity_rad_s=[0,0,0])
        self.rows=[dict(sample_index=i,capture_monotonic_ns=i+10,devices={s:{'raw':copy.deepcopy(pose),'standing':copy.deepcopy(pose)} for s in ['tracker','station']}) for i in range(3)]
        self.write_rows()
        video=raw/'video/C/video.MP4';video.parent.mkdir(parents=True)
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,48))
        self.assertTrue(writer.isOpened())
        for _ in range(4):writer.write(np.full((48,64,3),128,np.uint8))
        writer.release()
    def write_rows(self):
        (self.dataset/'runs/01/tracker/poses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
    def test_valid_standard_folder(self):
        _,m,files,rows=runner.validate_dataset(self.dataset)
        self.assertEqual(m['runs'],['01']);self.assertEqual(rows[0]['valid_common_samples'],{'station':3});self.assertGreaterEqual(len(files),7)
    def test_batch_dimensions_and_short_hold_settings_reach_generated_config(self):
        import handeye_pipeline as pipe

        root = (self.base / 'project').resolve()
        shutil.copytree(PROJECT / 'configs', root / 'configs', ignore=shutil.ignore_patterns('generated'))
        custom = self.dataset / 'board.json'
        timing = {'scan_hz': 15, 'minimum_static_duration_seconds': .4,
                  'tracker_mean_half_window_seconds': .15, 'expected_keyframes': 8}
        save(self.dataset / 'calibration.json', timing)
        save(custom, {'marker_outer_black_edge_mm': 60, 'gap_between_outer_black_edges_mm': 20})
        job_file = self.dataset / 'runs/01/job.json'
        job = runner.read(job_file)
        with patch.object(runner, 'ROOT', root), patch.object(pipe, 'PROJECT', root):
            with self.assertRaisesRegex(ValueError, 'recorded calibration board'):
                runner.validate_dataset(self.dataset)
            job['board'].update(marker_mm=60, spacing_mm=20)
            save(job_file, job)
            name = runner.import_dataset(self.dataset)
            config = pipe.read_configuration(runner.verify_import(name))
            self.assertEqual(config['expected_keyframes'], 8)
            self.assertEqual(config['_board']['active_extent_mm'], [460, 460])
            self.assertEqual(config['extraction']['minimum_static_duration_seconds'], .4)
            self.assertEqual(config['extraction']['tracker_mean_half_window_seconds'], .15)
            self.assertEqual(config['extraction']['scan_hz'], 15)
        save(custom, dict(runner.read(custom), rows=5))
        with self.assertRaisesRegex(ValueError, 'retain the default layout'):
            runner.validate_dataset(self.dataset)

    def test_gopro_frame_choice_uses_real_pts_and_short_window(self):
        from legacy_c1.extract_static_keyframes import choose_frame, pose_window_indices

        z = {'t': [.10, .50], 'all_frame_pts_seconds': np.array([0., .10, .21, .30, .46, .50]), 'fps': 40.}
        tr = {'t': np.arange(0, 1, .02), 'valid': np.ones(50, dtype=bool)}
        frame, sample, detail = choose_frame(z, tr, {'offset_seconds': .2}, (0, 1), .1)
        self.assertEqual(frame, 3)
        self.assertAlmostEqual(float(tr['t'][sample]), .5)
        self.assertAlmostEqual(detail['midpoint_shift_s'], 0.)
        window = pose_window_indices(tr, sample, .5, (.47, .53), .1)
        np.testing.assert_allclose(tr['t'][window], [.48, .50, .52])
        tr['valid'][:] = False
        tr['valid'][sample] = True
        self.assertIsNone(choose_frame(z, tr, {'offset_seconds': .2}, (0, 1), .1)[1])

    def test_native_gopro_filters_bad_counts_sync_and_pnp_pairs(self):
        import handeye_pipeline as pipe

        paths = [self.base / str(n).zfill(2) for n in range(1, 6)]
        roster_file = self.base / 'round_selection.json'
        cfg = {'_runs': paths, '_paths': {'keyframes_directory': self.base,
                                         'camera_poses_directory': self.base / 'poses'},
               '_subdir': '', 'keyframe_count_file': str(self.base / 'gopro_keyframe_count.json'),
               'round_selection_file': str(roster_file), 'expected_keyframes': None,
               'tracker_serial': 'tracker', 'extraction': {'minimum_sync_correlation': .9}}

        def measure(recording, *args, **kwargs):
            count, correlation = {'04': (8, .97), '05': (9, .82)}.get(recording.name, (9, .96))
            return None, None, {'correlation': correlation}, None, [None] * (count + 2)

        with patch.object(pipe.extract, 'inspect', side_effect=measure):
            pipe.infer_gopro_keyframe_count(cfg)
        roster = runner.read(roster_file)
        self.assertEqual(roster['used_run_ids'], ['01', '02', '03'])
        self.assertEqual([row['run'] for row in roster['skipped_runs']], ['04', '05'])
        cfg['_round_selection'] = roster
        cfg['_runs'] = paths[:3]
        for path in cfg['_runs']:
            count = 3 if path.name == '03' else 4
            poses = [dict(keyframe=k, kind='keyframe', status='ok', tracker_pose={}) for k in range(1, count + 1)]
            save(self.base / 'poses' / path.name / 'camera_poses.json', {'poses': poses})
        pipe.qualify_gopro_pairs(cfg)
        roster = runner.read(roster_file)
        self.assertEqual(roster['used_run_ids'], ['01', '02'])
        self.assertEqual(roster['skipped_runs'][-1]['run'], '03')

    def test_non200_common_input_rejected(self):
        for r in self.rows:r['devices']['station']['raw']['tracking_result']=101
        self.write_rows()
        with self.assertRaisesRegex(ValueError,'jointly valid'):runner.validate_dataset(self.dataset)
    def test_wrong_camera_rejected(self):
        self.m['camera_serial']='wrong';save(self.dataset/'dataset.json',self.m)
        with self.assertRaisesRegex(ValueError,'camera identity mismatch'):runner.validate_dataset(self.dataset)
    def test_nonmonotonic_time_rejected(self):
        self.rows[1]['capture_monotonic_ns']=self.rows[0]['capture_monotonic_ns'];self.write_rows()
        with self.assertRaisesRegex(ValueError,'must increase'):runner.validate_dataset(self.dataset)
    def test_duplicate_capture_rejected(self):
        shutil.copytree(self.dataset/'runs/01',self.dataset/'runs/02');self.m['runs']=['01','02'];save(self.dataset/'dataset.json',self.m)
        with self.assertRaisesRegex(ValueError,'duplicate Tracker stream'):runner.validate_dataset(self.dataset)
    def test_path_escape_rejected(self):
        with self.assertRaisesRegex(ValueError,'escapes'):runner.member(self.dataset,'../outside.json')
    def test_missing_confirmation_rejected(self):
        self.m['confirmations']['rig_rigid']=False;save(self.dataset/'dataset.json',self.m)
        with self.assertRaisesRegex(ValueError,'rig_rigid'):runner.validate_dataset(self.dataset)
    def test_import_hashes_and_source_unchanged(self):
        before={p.relative_to(self.dataset):runner.sha(p) for p in self.dataset.rglob('*') if p.is_file()}
        dest=self.base/'project';shutil.copytree(PROJECT/'configs',dest/'configs')
        with patch.object(runner,'ROOT',dest):
            name=runner.import_dataset(self.dataset);runner.verify_import(name)
            record=runner.read(dest/'data/test/import_manifest.json')
            self.assertTrue(all(runner.sha(dest/r['target'])==r['sha256'] for r in record['files']))
            self.assertEqual(runner.import_dataset(self.dataset),name)
            poses=dest/'data/test/source/runs/01/tracker/poses.jsonl';poses.write_text('changed')
            with self.assertRaisesRegex(ValueError,'changed or missing'):runner.verify_import(name)
        after={p.relative_to(self.dataset):runner.sha(p) for p in self.dataset.rglob('*') if p.is_file()}
        self.assertEqual(before,after)

    def test_dataset_folders_keep_separate_results_when_names_collide(self):
        other = self.base / '另一组 #2'
        same_name = self.base / 'another_location' / self.dataset.name
        shutil.copytree(self.dataset, other)
        shutil.copytree(self.dataset, same_name)
        save(same_name / 'runs/01/export.json', {'fixture': 'new capture'})
        dest = (self.base / 'project').resolve()
        shutil.copytree(PROJECT / 'configs', dest / 'configs', ignore=shutil.ignore_patterns('generated'))

        with patch.object(runner, 'ROOT', dest):
            first = runner.import_dataset(self.dataset)
            second = runner.import_dataset(other)
            third = runner.import_dataset(same_name)
            self.assertEqual(len({first, second, third}), 3)
            first_dir = dest / 'results/dataset_result'
            second_dir = dest / 'results/另一组 #2_result'
            third_dir = runner.result_directory(third)
            self.assertRegex(third_dir.name, r'^dataset_[0-9a-f]{8}_result$')
            for source, name, output in zip((self.dataset, other, same_name),
                                            (first, second, third), (first_dir, second_dir, third_dir)):
                self.assertEqual(runner.import_dataset(source), name)
                self.assertEqual(runner.result_directory(name), output)
                config = runner.read(runner.verify_import(name))
                self.assertEqual(dest / config['paths']['handeye_directory'],
                                 output / 'analysis/handeye_station_station')
    def test_relocated_absolute_keys_and_values_rebased_in_memory(self):
        import portable_paths
        root=self.base/'relocated';root.mkdir();save(root/'.portable_roots.json',['/former/project'])
        value={'/former/project/data/source.json':['/former/project/results/run.json',12.25]}
        with patch.object(portable_paths,'ROOT',root):result=portable_paths.rebase(value)
        self.assertEqual(result,{str(root/'data/source.json'):[str(root/'results/run.json'),12.25]})
        self.assertEqual(value['/former/project/data/source.json'][1],12.25)
    def test_xml_transform_and_both_assignments(self):
        # Explicit calibration fixture, not physical evidence.
        xp=self.base/'stereo.xml';write_stereo_fixture(xp)
        eyes,T,size=runner.stereo_xml(xp,dict(left_optical_xml_index=0,xml_camera0_video_half='right'))
        self.assertEqual(eyes['left_optical']['video_half'],'right');self.assertAlmostEqual(T[0][3],-.055);self.assertEqual(size,[3840,1200])
        _,opposite,_=runner.stereo_xml(xp,dict(left_optical_xml_index=1,xml_camera0_video_half='left'))
        self.assertAlmostEqual(opposite[0][3],.055)
    def test_import_native_ego_and_standard_job_together(self):
        from analyze_ego_stereo import source_job_document
        import analyze_ego_stereo as ego

        dataset = self.base / 'ego'
        manifest = runner.read(PROJECT / 'examples/ego_stereo/dataset.json')
        manifest.update(id='ego_fixture', device_uuid='device', tracker_serial='tracker',
                        reference_station='station', stations=['station'],
                        detector_profile_hardware_confirmed=True)
        manifest['confirmations'] = dict.fromkeys(manifest['confirmations'], True)
        save(dataset / 'dataset.json', manifest)
        write_stereo_fixture(dataset / 'cam_para_cali.xml', width=32)

        flat = dataset / 'runs/01'
        project = dict(id='capture01', config=dict(tracker_serials=['tracker'],
                                                    stereo_ego_devices=[dict(id='device')]))
        save(flat / 'project.json', project)
        standard = dataset / 'runs/02'
        save(standard / 'job.json', dict(tracker_serial='tracker', capture_id='capture02',
                                         layout='side_by_side', eye_order='right_left'))
        for number, base, tracker in [(1, flat, flat), (2, standard, standard / 'tracker')]:
            save(tracker / 'manifest.json', dict(capture_id=f'capture{number:02d}'))
            save(tracker / 'metadata.json', {})
            save(tracker / 'archive.json', {})
            (tracker / 'timings.jsonl').write_text('{}\n')
            poses = [dict(row, capture_monotonic_ns=row['capture_monotonic_ns'] + number) for row in self.rows]
            poses = copy.deepcopy(poses)
            for row in poses:
                row['devices']['station']['device_class'] = 4
            (tracker / 'poses.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in poses))
            writer = cv2.VideoWriter(str(base / 'video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 1200))
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((1200, 64, 3), np.uint8))
            writer.release()

        dest = (self.base / 'portable').resolve()
        shutil.copytree(PROJECT / 'configs', dest / 'configs', ignore=shutil.ignore_patterns('generated'))
        with patch.object(runner, 'ROOT', dest), patch.object(ego, 'ROOT', dest):
            name = runner.import_dataset(dataset)
            config = runner.read(runner.verify_import(name))
            flat_record = config['source_recordings']['01']
            self.assertTrue(flat_record['tracker_directory'].endswith('/runs/01'))
            self.assertTrue(flat_record['job_file'].endswith('/runs/01/project.json'))
            self.assertEqual((dest / flat_record['job_file']).read_bytes(), (flat / 'project.json').read_bytes())
            adapted = source_job_document(config, '01', dest / flat_record['tracker_directory'])
            self.assertIsNone(adapted['eye_order'])
            self.assertEqual(adapted['capture_id'], 'capture01')
            self.assertEqual(config['actual_eye_order'], 'left_right')
            nested_record = config['source_recordings']['02']
            self.assertTrue(nested_record['tracker_directory'].endswith('/runs/02/tracker'))
            self.assertEqual(source_job_document(config, '02', dest / nested_record['tracker_directory'])['eye_order'],
                             'right_left')
        save(flat / 'manifest.json', dict(capture_id='wrong'))
        with self.assertRaisesRegex(ValueError, 'project/capture identity mismatch'):
            runner.validate_dataset(dataset)
        save(flat / 'manifest.json', dict(capture_id='capture01'))
        project['config']['stereo_ego_devices'][0]['intrinsics_binding'] = dict(layout='top_bottom')
        save(flat / 'project.json', project)
        with self.assertRaisesRegex(ValueError, 'stereo layout is unsupported'):
            runner.validate_dataset(dataset)
        project['config']['stereo_ego_devices'][0].pop('intrinsics_binding')
        save(flat / 'project.json', project)

        flat.rename(dataset / '01')
        standard.rename(dataset / '02')
        (dataset / 'runs').rmdir()
        _, _, _, rows = runner.validate_dataset(dataset)
        self.assertEqual([row['video'] for row in rows], ['01/video.mp4', '02/video.mp4'])
        (dataset / 'dataset.json').unlink()
        (dataset / 'notes').mkdir()
        (dataset / 'runs').mkdir()
        second = dataset / '02'
        for file in (second / 'tracker').iterdir():
            file.rename(second / file.name)
        (second / 'tracker').rmdir()
        (second / 'job.json').unlink()
        save(second / 'project.json', dict(project, id='capture02'))
        xml = dataset / 'cam_para_cali.xml'
        with patch.object(runner, 'ROOT', dest):
            _, settings, _, rows = runner.validate_dataset(dataset)
            self.assertTrue(settings['automatic_ego_parameters'])
            self.assertEqual(settings['tracker_serial'], 'tracker')
            self.assertEqual(settings['device_uuid'], 'device')
            self.assertEqual(settings['reference_station'], 'station')
            self.assertEqual(settings['detector_profile'], 'ego_optimized_1200_v1')
            self.assertIsNone(settings['keyframes_per_run'])
            name = runner.import_dataset(dataset)
            config = runner.read(runner.verify_import(name))
            self.assertEqual(name, settings['id'])
            self.assertEqual(config['runs'], ['01', '02'])
            self.assertEqual(config['source_directory'], f'data/{name}/source')
            output = runner.result_directory(name)
            self.assertEqual(dest / config['output_directory'], output / 'analysis')
            self.assertRegex(output.name, r'^ego_[0-9a-f]{8}_result$')
            self.assertEqual(config['source_recordings']['01']['video'], f'data/{name}/source/01/video.mp4')
            self.assertTrue(config['source_recordings']['02']['tracker_directory'].endswith('/02'))
            self.assertIn('acquisition_assumptions', config)
            self.assertNotIn('user_confirmations', config)
            self.assertFalse(config['hardware_identity']['user_confirmed'])
            self.assertFalse((dataset / 'dataset.json').exists())

            xml.write_text(xml.read_text() + '\n')
            _, replaced, _, _ = runner.validate_dataset(dataset)
            self.assertNotEqual(name, replaced['id'])
            unlabelled = (xml.read_text().replace('<cam0_input>left_half</cam0_input>', '')
                          .replace('<cam1_input>right_half</cam1_input>', ''))
            xml.write_text(unlabelled)
            first_job = dataset / '01/project.json'
            old_job = runner.read(first_job)
            old_job['config']['stereo_ego_devices'][0]['intrinsics_binding'] = dict(layout='top_bottom')
            save(first_job, old_job)
            from verify_ego_stereo_eye_mapping import ASSIGNMENTS
            summary = {assignment: dict(median_board_origin_difference_mm=5.) for assignment in ASSIGNMENTS}
            with patch('verify_ego_stereo_eye_mapping.compare_assignments', return_value=([], summary)) as probe:
                with self.assertRaisesRegex(ValueError, 'does not distinguish'):
                    runner.validate_dataset(dataset)
                summary['cam0_video_right']['median_board_origin_difference_mm'] = 1.
                inferred_name = runner.import_dataset(dataset)
                self.assertTrue(probe.call_args.kwargs['infer'])
            inferred = runner.read(runner.verify_import(inferred_name))
            self.assertEqual(inferred['actual_eye_order'], 'right_left')
            self.assertEqual(inferred['eye_mapping_source'], 'sampled_video_geometry')
            self.assertEqual(inferred['eyes']['left_optical']['video_half'], 'right')
            self.assertEqual(xml.read_text(), unlabelled)
            with patch.object(ego, 'ROOT', dest):
                imported_round = dest / inferred['source_recordings']['01']['tracker_directory']
                self.assertIsNone(source_job_document(inferred, '01', imported_round)['eye_order'])
            self.assertEqual(runner.read(first_job), old_job)
            save(dataset / '01/manifest.json', dict(capture_id='other-batch'))
            with self.assertRaisesRegex(ValueError, 'project/capture identity mismatch'):
                runner.validate_dataset(dataset)

    def test_automatic_keyframes_require_matching_rounds(self):
        from analyze_ego_stereo import resolve_automatic_keyframes
        config = dict(automatic_ego_parameters=True, runs=['01', '02'], _derived=self.base)
        counts = [dict(run='01', interior_keyframe_count=5), dict(run='02', interior_keyframe_count=5)]
        save(self.base / 'static_segments.json', dict(runs=counts))
        resolve_automatic_keyframes(config)
        self.assertEqual(config['detected_keyframes'], 5)
        counts[1]['interior_keyframe_count'] = 6
        save(self.base / 'static_segments.json', dict(runs=counts))
        with self.assertRaisesRegex(ValueError, 'same sequence'):
            resolve_automatic_keyframes(config)
        from analyze_ego_stereo import qualify_static_rounds
        import ego_round_selection as rounds

        config.update(skip_failed_rounds=True, runs=['01', '02', '03'], _out=self.base)
        counts.append(dict(run='03', interior_keyframe_count=5))
        save(self.base / 'static_segments.json', dict(runs=counts))
        rounds.begin(config)
        qualify_static_rounds(config)
        self.assertEqual(config['detected_keyframes'], 5)
        self.assertEqual(rounds.retained(config), ['01', '03'])

    def test_failed_ego_sync_round_is_logged_and_later_round_is_processed(self):
        import ego_round_selection as rounds
        import run_ego_stereo_batch as adapter

        run_ids = ['06', '07', '08']
        cfg = dict(skip_failed_rounds=True, requested_runs=run_ids, runs=run_ids,
                   _derived=self.base, _out=self.base, extraction={'minimum_sync_correlation': .9})
        save(self.base / 'static_segments.json', dict(runs=[dict(run=run) for run in run_ids]))
        for run in run_ids:
            cache = self.base / 'scan' / run / 'video_motion.npz'
            cache.parent.mkdir(parents=True)
            np.savez(cache, t=[0, 1])
        rounds.begin(cfg)
        alignments = [dict(correlation=score, offset_seconds=-8.4) for score in (.99, .868569, .98)]
        with (
            patch.object(adapter, 'load_tracker'),
            patch.object(adapter.p.extract, 'video_motion'),
            patch.object(adapter, 'align_stereo', side_effect=alignments),
            patch('builtins.print') as output,
        ):
            paired = [row[0]['run'] for row in adapter.pairing_items(cfg)]
        rounds.finish(cfg)
        self.assertEqual(paired, ['06', '08'])
        self.assertEqual(cfg['runs'], paired)
        self.assertTrue(any('SKIP RUN 07' in call.args[0] for call in output.call_args_list))
        sync = runner.read(self.base / 'synchronization_audit.json')['runs']
        self.assertEqual([row['status'] for row in sync], ['passed', 'failed', 'passed'])
        selection = runner.read(self.base / 'round_selection.json')
        self.assertEqual(rounds.validate_selection(selection, run_ids), paired)
        self.assertEqual(selection['skipped_runs'][0]['correlation'], .868569)
        save(self.base / 'ego_preparation.json',
             dict(round_selection_sha256=runner.sha(self.base / 'round_selection.json')))
        restored = dict(cfg, runs=run_ids)
        rounds.restore(restored)
        self.assertEqual(restored['runs'], paired)
        save(self.base / 'round_selection.json', dict(selection, skipped_runs=[]))
        with self.assertRaisesRegex(ValueError, 'changed since'):
            rounds.restore(restored)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            rounds.validate_selection(dict(selection, used_run_ids=run_ids), run_ids)

    def test_ego_round_selection_requires_two_eligible_rounds(self):
        import ego_round_selection as rounds

        cfg = dict(skip_failed_rounds=True, runs=['01', '02'], _out=self.base)
        rounds.begin(cfg)
        rounds.reject(cfg, '02', '静止段', rounds.RoundDataError('too few'))
        with self.assertRaisesRegex(ValueError, '至少需要两轮'):
            rounds.finish(cfg)
        selection = runner.read(self.base / 'round_selection.json')
        self.assertEqual(selection['status'], 'insufficient_rounds')
        self.assertEqual(selection['used_run_ids'], ['01'])

    def test_ego_final_export_uses_independently_verified_subset(self):
        import portable_paths

        dest = self.base.resolve() / 'output'
        analysis = dest / 'results/new/analysis'
        dataset = dict(type='ego_stereo', tracker_serial='tracker', camera_id='ego',
                       runs=['06', '07', '08'], stations=[])
        primary = dest / 'configs/generated/new/pipeline.json'
        save(primary, dict(skip_failed_rounds=True))
        save(primary.with_name('entry.json'), dict(type='ego_stereo', import_manifest='data/new/import_manifest.json'))
        save(dest / 'data/new/import_manifest.json', dict(dataset=dataset))
        roster = dict(status='selected', requested_run_ids=dataset['runs'], used_run_ids=['06', '08'],
                      skipped_runs=[dict(run='07', stage='时间同步', reason='low correlation')])
        save(analysis / 'round_selection.json', roster)
        verification = analysis / 'independent_verification.json'
        save(verification, dict(status='passed', round_selection=dict(roster, used_run_ids=dataset['runs'])))
        (analysis / 'index.html').write_text('report')
        for eye in ('left_optical', 'right_optical'):
            save(analysis / eye / 'handeye_world/raw/repeatability.json',
                 dict(runs=['06', '08'], T_mean=np.eye(4).tolist(),
                      position_std_sample_mm=[1, 0, 0], rotation_rms_about_mean_deg=.2))
        final = analysis.parent / 'final/handeye_extrinsics.json'
        with (
            patch.object(runner, 'ROOT', dest),
            patch.object(portable_paths, 'ROOT', dest),
            patch.object(runner, 'verify_import', return_value=primary),
            patch.object(runner, 'engine_fingerprint', return_value='fingerprint'),
            patch.object(runner, 'subprocess_run'),
        ):
            with self.assertRaisesRegex(ValueError, 'differs from the independently verified'):
                runner.execute('new')
            self.assertFalse(final.exists())
            save(verification, dict(status='passed', round_selection=roster))
            runner.execute('new')
        result = runner.read(final)
        self.assertEqual(result['run_ids'], ['06', '08'])
        self.assertEqual(result['requested_run_ids'], ['06', '07', '08'])
        self.assertEqual(result['skipped_runs'][0]['run'], '07')

    def test_run_defaults_to_testdata(self):
        with patch.object(runner, 'import_dataset', return_value='auto') as load, patch.object(runner, 'execute') as execute:
            self.assertEqual(runner.main(['run']), 0)
            progress = load.call_args.args[2]
            load.assert_called_once_with(PROJECT / 'testdata', None, progress)
            execute.assert_called_once_with('auto', progress=progress, workers=None)

    def test_run_passes_worker_override(self):
        with patch.object(runner, 'execute') as execute:
            self.assertEqual(runner.main(['run', '--name', 'saved', '--workers', '2']), 0)
        self.assertEqual(execute.call_args.args, ('saved',))
        self.assertEqual(execute.call_args.kwargs['workers'], 2)

    def test_parallel_progress_is_aggregated_and_results_stay_ordered(self):
        from threading import Barrier
        import portable_workers as workers

        barrier = Barrier(2)

        def process(round_id, update):
            update(.25, round_id)
            barrier.wait(timeout=5)
            update(.75, round_id)
            return round_id.upper()

        with patch.object(workers, 'worker_count', return_value=2), patch.object(workers, 'emit') as emit:
            self.assertEqual(workers.run_rounds(['a', 'b'], 2, 'video', process), ['A', 'B'])
        values = [call.args[1] for call in emit.call_args_list]
        self.assertEqual(values, sorted(values))
        self.assertEqual(values[-1], 2)

    def test_default_batch_name_preserves_outputs_from_previous_code(self):
        path = self.base / 'results/test/portable_run.json'
        save(path, dict(output_layout='analysis_final', input_code_fingerprint='prior'))
        with patch.object(runner, 'ROOT', self.base), patch.object(runner, 'engine_fingerprint', return_value='12345678abcd'):
            self.assertEqual(runner.default_run_name('test'), 'test_v12345678')
        self.assertEqual(runner.read(path)['input_code_fingerprint'], 'prior')

    def test_progress_reports_measured_estimate_and_heartbeat(self):
        from portable_progress import Progress

        now = 0
        lines = []
        progress = Progress(save, output=lambda line, **_: lines.append(line), clock=lambda: now)
        progress.bind(self.base)
        progress('video', 0, 10, '读视频')
        now = 60
        progress('video', 1, 10, '第一轮完成')
        state = runner.read(self.base / 'progress.json')
        self.assertEqual(state['stage_eta_seconds'], 540)
        self.assertIn('00:09:00', lines[-1])
        now = 71
        progress.heartbeat()
        self.assertIn('00:01:11', lines[-1])
        progress.publish('interrupted')
        self.assertEqual(runner.read(self.base / 'progress.json')['status'], 'interrupted')

    def test_playback_tolerates_live_progress_and_protects_extrinsics(self):
        from types import SimpleNamespace
        import add_tracker_playback as playback
        from portable_progress import Progress

        root = self.base.resolve()
        analysis = root / 'results/batch/analysis'
        script = root / 'scripts/add_tracker_playback.py'
        script.parent.mkdir(parents=True)
        script.write_text('playback')
        js = root / 'assets/tracker_pose_playback.js'
        js.parent.mkdir()
        js.write_text('player')
        index = analysis / 'reviewed_analysis/index.html'
        index.parent.mkdir(parents=True)
        index.write_text('<h1>Report</h1>')
        config = root / 'configs/pipeline.json'
        save(config, {})
        extrinsics = analysis / 'handeye_world/raw/mean_extrinsics.json'
        save(extrinsics, {'translation_mm': 1.})
        progress = Progress(runner.save, output=lambda *args, **kwargs: None)
        progress.bind(analysis)
        progress('gopro', 11, 13, 'report generation')
        original_progress = (analysis / 'progress.json').read_bytes()
        bank = SimpleNamespace(base=analysis, cfg={'camera_id': 'C1', '_runs': []},
                               file=config, refs={}, sources={})

        with (
            patch.object(playback, 'ROOT', root),
            patch.object(playback, '__file__', str(script)),
            patch.object(playback, 'PoseBank', return_value=bank),
            patch.object(playback, 'figure_specs', return_value=[]),
            patch.object(playback.explanations, 'annotate_file'),
            patch.object(playback.explanations, 'write_coverage') as coverage,
        ):
            coverage.side_effect = lambda *args, **kwargs: progress('gopro', 12, 13, 'report ready', force=True)
            result = playback.apply_config(config)
            self.assertEqual(result['status'], 'passed')
            self.assertNotEqual((analysis / 'progress.json').read_bytes(), original_progress)
            self.assertEqual(result['protected_scientific_sha256'], {
                str(extrinsics.relative_to(root)): runner.sha(extrinsics),
            })

            coverage.side_effect = lambda *args, **kwargs: save(extrinsics, {'translation_mm': 2.})
            with self.assertRaisesRegex(ValueError, 'Protected calibration file changed.*mean_extrinsics.json'):
                playback.apply_config(config)

    def test_common_stereo_reference_ranks_matched_rounds(self):
        from portable_final import select_reference

        analysis = self.base / 'analysis'
        dataset = dict(type='ego_stereo', runs=['01', '02'], stations=['station'])
        mean = np.eye(4)
        mean[0, 3] = .01
        for eye, station_std, standing_std in [('left_optical', [3, 4, 0], [2, 0, 0]),
                                                ('right_optical', [2, 0, 0], [4, 0, 0])]:
            root = analysis / eye
            rep = dict(runs=['01', '02'], T_mean=mean.tolist(), rotation_rms_about_mean_deg=.2)
            save(root / 'handeye_station_station/repeatability_pipeline.json',
                 dict(tracker_fixed_all_runs=dict(rep, position_std_sample_mm=station_std)))
            save(root / 'handeye_world/standing/repeatability.json', dict(rep, position_std_sample_mm=standing_std))
            save(root / 'handeye_world/raw/repeatability.json',
                 dict(rep, runs=['01', '03'], position_std_sample_mm=[0, 0, 0]))
        selected = select_reference(analysis, dataset)
        self.assertEqual(selected['selected_reference'], 'standing')
        self.assertAlmostEqual(selected['position_std_score_mm'], np.sqrt(10))
        self.assertEqual([row['reference'] for row in selected['rejected_references']], ['raw'])
        for camera in selected['cameras'].values():
            np.testing.assert_allclose(np.array(camera['T_tracker_camera']) @ camera['T_camera_tracker'], np.eye(4))
        self.assertEqual(select_reference(analysis, dict(dataset, runs=['01']))['status'], 'insufficient_rounds')

    def test_execute_exports_separately_after_verification(self):
        import portable_paths

        dest = (self.base / 'output').resolve()
        base = dest / 'results/标定 #1_result'
        analysis = base / 'analysis'
        dataset = dict(type='gopro', tracker_serial='tracker', camera_id='camera',
                       runs=['01', '02'], stations=['station'])
        with patch.object(runner, 'ROOT', dest), patch.object(portable_paths, 'ROOT', dest):
            save(dest / 'data/new/result_location.json',
                 dict(result_directory='results/标定 #1_result', source_folder_name='标定 #1'))
            save(base / '.batch.json', dict(batch='new'))
            save(dest / 'data/new/import_manifest.json', dict(dataset=dataset))
            save(dest / 'configs/generated/new/entry.json',
                 dict(type='gopro', import_manifest='data/new/import_manifest.json'))
            save(analysis / 'handeye_world/raw/repeatability.json',
                 dict(runs=dataset['runs'], T_mean=np.eye(4).tolist(),
                      position_std_sample_mm=[1, 0, 0], rotation_rms_about_mean_deg=.2))
            report = analysis / 'reviewed_analysis/index.html'
            report.parent.mkdir(parents=True)
            report.write_text('report')
            final = base / 'final/handeye_extrinsics.json'

            def child(*_):
                self.assertFalse(final.exists())

            primary = dest / 'configs/generated/new/pipeline.json'
            with patch.object(runner, 'verify_import', return_value=primary), \
                 patch.object(runner, 'engine_fingerprint', return_value='fingerprint'), \
                 patch.object(runner, 'subprocess_run', side_effect=ValueError('verification failed')):
                with self.assertRaisesRegex(ValueError, 'verification failed'):
                    runner.execute('new', verify_only=True)
            self.assertFalse(final.exists())
            self.assertEqual(runner.read(base / 'portable_run.json')['status'], 'failed')
            with patch.object(runner, 'verify_import', return_value=primary), \
                 patch.object(runner, 'engine_fingerprint', return_value='fingerprint'), \
                 patch.object(runner, 'subprocess_run', side_effect=child) as subprocess_run:
                runner.execute('new', workers=3)
            self.assertEqual(subprocess_run.call_count, 4)
            steps = [call.args[0] for call in subprocess_run.call_args_list]
            self.assertEqual(steps[0][-2:], ['--workers', 3])
            self.assertTrue(all('--workers' not in args for args in steps[1:]))
            self.assertEqual(runner.read(final)['selected_reference'], 'raw')
            self.assertEqual(runner.read(analysis / 'progress.json')['status'], 'passed')
            self.assertTrue((analysis / 'reference_selection.json').is_file())
            self.assertFalse((dest / 'results/new').exists())
            self.assertIn('%E6%A0%87%E5%AE%9A%20%231_result/final/handeye_extrinsics.json',
                          (dest / 'results/index.html').read_text(encoding='utf-8'))

    def test_frozen_profiles_and_numerical_controls(self):
        report=runner.doctor();self.assertEqual(report['both_frozen_detector_profiles'],'passed')
        from legacy_c1.calibrate_handeye_19 import synthetic_checks
        self.assertTrue(synthetic_checks())
    def test_ego_sample_std_rejects_group_and_insufficient_samples(self):
        from ego_camera_pose_quality import assess_cross_run_positions
        policy=dict(maximum_cross_run_position_std_3d_mm=2.,minimum_cross_run_valid_runs=2)
        def pose(x):
            T=np.eye(4);T[0,3]=x
            return dict(status='ok',T_board_camera=T.tolist())
        by={'01':{1:pose(0),2:pose(0)},'02':{1:pose(.004)}}
        rows=assess_cross_run_positions(by,['01','02'],[1,2],policy)
        self.assertFalse(rows[0]['accepted']);self.assertAlmostEqual(rows[0]['std_sample_3d_mm'],np.sqrt(8))
        self.assertEqual(rows[0]['sample_variance_denominator'],1)
        self.assertEqual(rows[1]['status'],'insufficient_valid_runs');self.assertIsNone(rows[1]['std_sample_3d_mm'])
    def test_frozen_profile_parameter_drift_rejected(self):
        from ego_frozen_optimized_profile import validate
        from analyze_ego_stereo import load_config
        profile=runner.read(PROJECT/'configs/detector_profiles.json')['ego_optimized_1200_v1']
        cfg=dict(source_directory='.',derived_directory='.',output_directory='.',board_config='configs/boards/aprilgrid_6x6_55mm.json',
                 camera_pose_defaults=profile['camera_pose_defaults'],eyes=profile['eyes'],frozen_optimized_profile=profile['frozen_optimized_profile'])
        file=self.base/'profile.json';save(file,cfg);c=load_config(file)
        c['_defaults']['pose_estimation']['corner_refinement_window_max_px']+=1
        with self.assertRaises((ValueError,AssertionError)):validate(c)

if __name__=='__main__':unittest.main()
