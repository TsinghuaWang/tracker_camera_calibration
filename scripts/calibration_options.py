"""Validate optional settings for one imported dataset."""

import math


BOARD_MEASUREMENTS = ('marker_outer_black_edge_mm', 'gap_between_outer_black_edges_mm')
DERIVED_GEOMETRY = ('pitch_mm', 'active_extent_mm')
TIMING_DEFAULTS = dict(scan_hz=10., static_flow_threshold_px_s=4.,
                       minimum_static_duration_seconds=.65, tracker_mean_half_window_seconds=.25)


def sized_board(default, overrides):
    """Allow measured dimensions to change while keeping the qualified printed layout."""
    if not isinstance(overrides, dict):
        raise ValueError('Board config must be a JSON object.')
    for key, value in overrides.items():
        if key not in (*BOARD_MEASUREMENTS, *DERIVED_GEOMETRY) and (
                key not in default or value != default[key]):
            raise ValueError(f'Custom AprilGrid must retain the default layout and dictionary ({key}).')
    if not all(key in overrides for key in BOARD_MEASUREMENTS):
        raise ValueError('Board config needs the measured marker edge and gap in mm.')
    edge, gap = (overrides[k] for k in BOARD_MEASUREMENTS)
    if not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (edge, gap)):
        raise ValueError('AprilGrid marker edge and gap must be positive finite values in mm.')
    pitch = edge + gap
    extent = [edge + (default[axis] - 1) * pitch for axis in ('columns', 'rows')]
    if not all(math.isfinite(value) for value in [pitch, *extent]):
        raise ValueError('AprilGrid derived dimensions must be finite.')
    return dict(default, marker_outer_black_edge_mm=edge, gap_between_outer_black_edges_mm=gap,
                pitch_mm=pitch, active_extent_mm=extent)


def validated_options(options):
    if not isinstance(options, dict):
        raise ValueError('calibration.json must be a JSON object.')
    unknown = options.keys() - TIMING_DEFAULTS.keys() - {'expected_keyframes'}
    if unknown:
        raise ValueError(f'Unknown calibration settings: {sorted(unknown)}')
    ranges = dict(scan_hz=(5, 30), static_flow_threshold_px_s=(.1, 25),
                  minimum_static_duration_seconds=(.25, 10), tracker_mean_half_window_seconds=(.05, 2))
    for key in options.keys() & TIMING_DEFAULTS.keys():
        value = options[key]
        lower, upper = ranges[key]
        if type(value) not in (int, float) or not lower <= value <= upper:
            raise ValueError(f'{key} must be between {lower} and {upper}.')
    expected = options.get('expected_keyframes')
    if expected is not None and (type(expected) is not int or expected < 4):
        raise ValueError('expected_keyframes must be null or an integer of at least four.')
    timing = TIMING_DEFAULTS | {key: options[key] for key in options if key in TIMING_DEFAULTS}
    if timing['scan_hz'] * timing['minimum_static_duration_seconds'] < 3:
        raise ValueError('Static duration must span at least three video scan intervals.')
    return options
