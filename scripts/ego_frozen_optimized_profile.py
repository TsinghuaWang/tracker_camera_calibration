#!/usr/bin/env python3
"""Freeze the adopted per-optical-eye algorithms, actual OpenCV settings and gates."""
import argparse
import hashlib
import inspect
import cv2
import analyze_ego_stereo as e
from ego_aprilgrid_detector import build_detector, configuration_for_eye


def detector_state(detector):
    if hasattr(detector, 'primary'):
        return dict(kind='count_fallback', minimum_tags=detector.minimum_tags,
                    primary=detector_state(detector.primary), fallback=detector_state(detector.fallback))
    if hasattr(detector, 'detectors'):
        return dict(kind='multipass', passes=detector.passes,
                    detectors=[detector_state(item) for item in detector.detectors])
    params = detector.getDetectorParameters()
    return dict(kind='opencv', parameters={key: getattr(params, key) for key in dir(params)
        if not key.startswith('_') and isinstance(getattr(params, key), (int, float, bool, str))},
        dictionary_sha256=hashlib.sha256(detector.getDictionary().bytesList.tobytes()).hexdigest(),
        dictionary_max_correction_bits=detector.getDictionary().maxCorrectionBits)


def snapshot(c):
    eyes = {}
    for eye in c['eyes']:
        eye_c = configuration_for_eye(c, eye)
        eyes[eye] = dict(pose_estimation=eye_c['_defaults']['pose_estimation'],
                         actual_detector=detector_state(build_detector(eye_c)))
    files = ['scripts/ego_aprilgrid_detector.py', 'scripts/ego_camera_pose_quality.py',
             e.relative(e.pnp.__file__), 'scripts/ego_frozen_optimized_profile.py']
    return dict(opencv_version=cv2.__version__, board_sha256=e.sha(e.ROOT/c['board_config']),
                quality_acceptance=c['_defaults']['quality_acceptance'], eyes=eyes,
                detector_builder_sha256=hashlib.sha256(inspect.getsource(e.detector).encode()).hexdigest(),
                algorithm_files_sha256={name: e.sha(e.ROOT/name) for name in files})


def freeze(c, destination):
    value = dict(schema_version=2, profile_id=c['adopted_processing_version'], status='frozen_user_adopted',
                 adopted_on='2026-11-26', scope='Per physical camera and optical eye. Actual XML/K/D and capture identity remain batch-specific. Same new-camera eye profile shared by batch02 and2026-11-25.',
                 expected=snapshot(c))
    e.save(destination, value)
    return value


def validate(c):
    value = e.read(e.ROOT/c['frozen_optimized_profile'])
    assert value['schema_version'] == 2 and value['status'] == 'frozen_user_adopted'
    assert snapshot(c) == value['expected'], 'Adopted Ego algorithm/settings/gates differ from frozen optimized profile'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output')
    args = parser.parse_args()
    config = e.load_config(args.config)
    if args.output:
        freeze(config, e.ROOT/args.output)
    else:
        validate(config)
        print('Frozen optimized eye parameters, actual detectors, algorithm hashes and gates verified')
