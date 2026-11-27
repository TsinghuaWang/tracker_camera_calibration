"""Track round-local data failures without changing the imported recordings."""

import hashlib
import json


class RoundDataError(ValueError):
    """A known measurement failure that applies to one recording."""


def begin(config):
    if config.get('skip_failed_rounds'):
        config['_round_selection'] = dict(requested_run_ids=list(config['runs']), used_run_ids=[],
                                          skipped_runs=[], status='checking')
        persist(config)


def persist(config):
    path = config['_out'] / 'round_selection.json'
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(config['_round_selection'], indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                       encoding='utf-8')
    pending.replace(path)


def reject(config, run, stage, error, **diagnostics):
    if not config.get('skip_failed_rounds'):
        raise error
    config['_round_selection']['skipped_runs'].append(dict(run=run, stage=stage, reason=str(error), **diagnostics))
    persist(config)
    print(f'SKIP RUN {run} [{stage}] {error}', flush=True)


def retained(config):
    if not config.get('skip_failed_rounds'):
        return list(config['runs'])
    skipped = {row['run'] for row in config['_round_selection']['skipped_runs']}
    return [run for run in config['_round_selection']['requested_run_ids'] if run not in skipped]


def require_two(config):
    runs = retained(config)
    if config.get('skip_failed_rounds') and len(runs) < 2:
        config['_round_selection'].update(used_run_ids=runs, status='insufficient_rounds')
        persist(config)
        raise ValueError(f'Ego 标定至少需要两轮通过数据检查，当前只有 {len(runs)} 轮：{runs}')
    return runs


def finish(config):
    runs = require_two(config)
    if config.get('skip_failed_rounds'):
        config['_round_selection'].update(used_run_ids=runs, status='selected')
        persist(config)
        print(f'轮次筛选完成 · 参加计算 {runs} · 跳过 '
              f'{[row["run"] for row in config["_round_selection"]["skipped_runs"]]}', flush=True)
    config['runs'] = runs


def validate_selection(selection, requested, minimum_runs=2):
    used = selection['used_run_ids']
    skipped = [row['run'] for row in selection['skipped_runs']]
    if (selection['status'] != 'selected' or selection['requested_run_ids'] != requested
            or len(used) < minimum_runs or len(set(used)) != len(used) or len(set(skipped)) != len(skipped)
            or not set(skipped).issubset(requested)
            or used != [run for run in requested if run not in set(skipped)]):
        raise ValueError('Round selection does not match the original batch.')
    return used


def restore(config):
    if config.get('skip_failed_rounds'):
        source = (config['_out'] / 'round_selection.json').read_bytes()
        preparation = json.loads((config['_out'] / 'ego_preparation.json').read_text(encoding='utf-8'))
        if preparation['round_selection_sha256'] != hashlib.sha256(source).hexdigest():
            raise ValueError('Ego round selection changed since paired inputs were prepared.')
        selection = json.loads(source)
        config['runs'] = validate_selection(selection, config['requested_runs'])
        config['_round_selection'] = selection
