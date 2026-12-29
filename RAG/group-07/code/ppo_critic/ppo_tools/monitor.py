import csv
import json
import math
import statistics
from pathlib import Path
from .common import require, write_json


def response_stats(texts):
    good = [t.strip() == '[Good]' for t in texts]
    bad = [t.strip().startswith('[Bad]') and bool(t.strip()[5:].strip())
           and '[Good]' not in t and t.count('[Bad]') == 1 for t in texts]
    bad_texts = [t.strip() for t, valid in zip(texts, bad) if valid]
    n = max(len(texts), 1)
    return {'good_fraction': sum(good) / n, 'bad_fraction': sum(bad) / n,
            'invalid_format_fraction': sum(not (g or b) for g, b in zip(good, bad)) / n,
            'duplicate_bad_fraction': (len(bad_texts) - len(set(bad_texts))) / max(len(bad_texts), 1)}


def check_metrics(metrics, max_abs_kl):
    for key in ('reward_mean', 'objective/kl', 'ppo/loss/total', 'ppo/loss/policy', 'ppo/loss/value'):
        require(key in metrics and isinstance(metrics[key], (float, int)) and math.isfinite(metrics[key]),
                f'Nonfinite or missing critical training metric: {key}')
    require(abs(metrics['objective/kl']) <= max_abs_kl,
            f'KL guard exceeded: {metrics["objective/kl"]}. Review rollout and scorer before another run.')


def summarize(run_dir):
    run_dir = Path(run_dir)
    records = []
    incomplete_tail = False
    lines = (run_dir / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()
    for index, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            require(index == len(lines) - 1, 'Corrupt metric record in middle of log.')
            incomplete_tail = True
    require(bool(records), 'No completed PPO update metrics yet.')
    columns = sorted(set().union(*(r.keys() for r in records)))
    with (run_dir / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(records)
    finite_kl = [abs(r['objective/kl']) for r in records
                 if isinstance(r.get('objective/kl'), (int, float)) and math.isfinite(r['objective/kl'])]
    summary = {'recorded_updates': len(records), 'incomplete_tail_ignored': incomplete_tail,
               'recorded_rollout_batches': len(records),
               'optimizer_updates_this_run': records[-1].get('optimizer_updates_this_run'),
               'last_reward_mean': records[-1]['reward_mean'],
               'max_abs_kl': max(finite_kl, default=None),
               'invalid_kl_records': len(records) - len(finite_kl),
               'max_gpu_peak_allocated_gib': max(r.get('gpu_peak_allocated_gib', 0) for r in records),
               'mean_invalid_format_fraction': statistics.mean(r['invalid_format_fraction'] for r in records),
               'note': 'Training diagnostics only. Reward/Good rate are not answer Accuracy or false-stop rate.'}
    write_json(run_dir / 'summary.json', summary)
    return summary
