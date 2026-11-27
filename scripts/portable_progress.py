"""Terminal and JSON progress for the portable launcher."""

import json
import os
import time


EVENT_PREFIX = 'CALIBRATION_PROGRESS '
PHASES = {
    'check': (0, 6, '检查数据'),
    'fingerprint': (6, 10, '计算源文件指纹'),
    'import': (10, 16, '复制并核对输入'),
    'integrity': (16, 21, '复核已导入文件'),
    'audit': (21, 25, '核对各轮采集来源'),
    'video': (25, 53, '扫描原始双目视频'),
    'stops': (53, 57, '识别中途静止段'),
    'normalize': (57, 63, '准备内部输入'),
    'pnp': (63, 77, '双目角点检测与 PnP'),
    'sync': (77, 82, '同步视频与 Tracker'),
    'eyes': (82, 86, '核验左右目映射'),
    'solve': (86, 94, '跨轮质量检查与手眼求解'),
    'gopro': (21, 94, 'GoPro 提帧、同步与手眼求解'),
    'report': (94, 97, '生成分析报告'),
    'verify': (97, 99, '独立复核'),
    'export': (99, 100, '选择参考系并导出外参'),
}


def emit(stage, completed, total, detail):
    if os.environ.get('TRACKER_CALIBRATION_PROGRESS') == '1':
        print(EVENT_PREFIX + json.dumps([stage, completed, total, detail], ensure_ascii=False), flush=True)


def duration(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


class Progress:
    def __init__(self, save, output=print, clock=time.monotonic):
        self.save = save
        self.output = output
        self.clock = clock
        self.started = self.stage_started = clock()
        self.last_output = float('-inf')
        self.stage = None
        self.completed = self.total = self.percent = 0
        self.detail = ''
        self.directory = None

    def bind(self, directory):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def __call__(self, stage, completed, total, detail, *, force=False):
        now = self.clock()
        changed = stage != self.stage
        if changed:
            self.stage_started = now
        self.stage, self.completed, self.total, self.detail = stage, completed, total, detail
        start, end, _ = PHASES[stage]
        fraction = min(1, completed / total) if total else 0
        self.percent = max(self.percent, start + fraction * (end - start))
        if changed or force or (total and completed >= total) or now - self.last_output >= 2:
            self.publish()

    def heartbeat(self):
        if self.stage and self.clock() - self.last_output >= 10:
            self.publish()

    def publish(self, status='running'):
        now = self.clock()
        elapsed = now - self.started
        remaining = None
        if status == 'running' and self.total and self.completed > 0:
            remaining = max(0, (now - self.stage_started) * (self.total / self.completed - 1))
        if status == 'passed':
            self.percent = 100
        label = PHASES[self.stage][2] if self.stage else '启动'
        filled = int(self.percent / 5)
        eta = duration(remaining) if remaining is not None else ('估算中' if status == 'running' else '—')
        units = f'{self.completed:.1f}'.removesuffix('.0')
        progress = f' · 本阶段 {units}/{self.total:g}' if self.total else ''
        statuses = {'passed': '完成', 'failed': '失败', 'interrupted': '已中断', 'running': label}
        line = (f'[{"#" * filled}{"-" * (20 - filled)}] {self.percent:5.1f}% '
                f'{statuses[status]}{progress} | 已耗时 {duration(elapsed)} | 本阶段预计剩余 {eta} | {self.detail}')
        self.output(line, flush=True)
        self.last_output = now
        if self.directory is not None:
            self.save(self.directory / 'progress.json',
                      dict(status=status, stage=self.stage, label=label, detail=self.detail,
                           progress_percent=round(self.percent, 1), completed=self.completed, total=self.total,
                           elapsed_seconds=round(elapsed, 1),
                           stage_eta_seconds=round(remaining, 1) if remaining is not None else None))
            with (self.directory / 'run.log').open('a', encoding='utf-8') as stream:
                stream.write(line + '\n')
