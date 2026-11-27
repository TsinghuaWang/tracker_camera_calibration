"""Read the two Ego recorder metadata formats without editing source files."""

import json


def load_source_job(path, manifest_path, tracker_serial, device_uuid, allow_unbound_project=False, *, use_xml_mapping=False):
    job = json.loads(path.read_text(encoding='utf-8'))
    if 'tracker_serial' in job and 'layout' in job:
        if job.get('eye_order') not in ('left_right', 'right_left'):
            raise ValueError('source job has no valid recorded eye order')
        return job, None

    config = job.get('config', {})
    if tracker_serial not in config.get('tracker_serials', []):
        raise ValueError('configured Tracker absent from source project')
    devices = [device for device in config.get('stereo_ego_devices', [])
               if device.get('id') == device_uuid]
    if len(devices) != 1:
        raise ValueError('source project has no unique configured stereo device')

    device = devices[0]
    binding = device.get('intrinsics_binding')
    side_by_side = isinstance(binding, dict) and binding.get('layout') == 'side_by_side'
    recorded_order = binding.get('eye_order') if side_by_side else None
    valid_order = recorded_order in ('left_right', 'right_left')
    if not use_xml_mapping and not (allow_unbound_project and 'intrinsics_binding' not in device):
        if not side_by_side:
            raise ValueError('source project stereo layout is unsupported')
        if not valid_order:
            raise ValueError('source project has no valid recorded eye order')
    if not valid_order:
        recorded_order = None

    capture_id = json.loads(manifest_path.read_text(encoding='utf-8'))['capture_id']
    if not capture_id or capture_id != job.get('id'):
        raise ValueError('project/capture identity mismatch')
    fields = dict(tracker_serial=tracker_serial, capture_id=capture_id,
                  layout='side_by_side', eye_order=recorded_order)
    return dict(job, **fields), list(fields)
