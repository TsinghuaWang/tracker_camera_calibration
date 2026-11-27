"""Bound independent calibration work and aggregate progress by recording."""

from argparse import ArgumentTypeError
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
import os
from threading import Event, Lock

from portable_progress import emit


def parse_workers(value):
    try:
        count = int(value)
    except ValueError as exc:
        raise ArgumentTypeError('Worker count must be a positive integer.') from exc
    if count < 1:
        raise ArgumentTypeError('Worker count must be a positive integer.')
    return count


def worker_count(requested, rounds):
    if requested is not None and requested < 1:
        raise ValueError('Worker count must be a positive integer.')
    cores = os.cpu_count() or 1
    if hasattr(os, 'sched_getaffinity'):
        try:
            cores = len(os.sched_getaffinity(0)) or cores
        except OSError:
            pass
    limit = requested if requested is not None else 4
    return max(1, min(limit, cores, rounds))


def open_video(path):
    """Limit FFmpeg decoder threads for each independently processed recording."""
    import cv2

    if hasattr(cv2, 'CAP_PROP_N_THREADS'):
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if capture.isOpened():
            return capture
        capture.release()
    return cv2.VideoCapture(str(path))


def run_rounds(rounds, requested, stage, work, *, report_progress=None):
    """Call work(round, update) with private per-round progress and ordered results."""
    limit = worker_count(requested, len(rounds))
    if not rounds:
        return []
    report = report_progress or emit
    report(stage, 0, len(rounds), f'使用 {limit} 个工作线程处理 {len(rounds)} 轮')
    fractions = [0.] * len(rounds)
    progress_lock = Lock()
    cancelled = Event()

    def run_round(index):
        def update(fraction, detail):
            if cancelled.is_set():
                raise CancelledError()
            with progress_lock:
                fractions[index] = max(fractions[index], min(1., fraction))
                report(stage, sum(fractions), len(rounds), f'{detail} · 工作线程 {limit}')

        result = work(rounds[index], update)
        if fractions[index] < 1:
            update(1., '一轮处理完成')
        return result

    if limit == 1:
        return [run_round(index) for index in range(len(rounds))]

    results = [None] * len(rounds)
    with ThreadPoolExecutor(max_workers=limit) as pool:
        futures = {}
        try:
            for index in range(len(rounds)):
                futures[pool.submit(run_round, index)] = index
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        except BaseException:
            cancelled.set()
            for future in futures:
                future.cancel()
            raise
    return results
