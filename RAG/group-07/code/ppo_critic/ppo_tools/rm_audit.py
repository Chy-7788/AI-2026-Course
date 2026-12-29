"""Validate the reward-model files, configuration, and data produced by Hua Haobin.

Usage: python -m ppo_tools.rm_audit --source PATH --database PATH --output PATH
Exit 2 indicates a file or configuration validation error.
"""
import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

from .common import ROOT, read_json, write_json, sha256, require
from .contracts import tensor_shapes
from .database import jsonl
from .data import split_sets


def overlap(ids, splits):
    ids = set(ids)
    return {**{name: len(ids & values) for name, values in splits.items()},
            'unregistered': len(ids - set().union(*splits.values()))}


def audit(source, database):
    source, database = Path(source), Path(database)
    splits = split_sets(read_json(ROOT / 'data/database_audit/frozen_splits.json'))
    rollouts = list(jsonl(source / 'data/rollout_1000.jsonl'))
    pairs = list(jsonl(source / 'data/preference_pairs_full.jsonl'))
    rm_rows = list(jsonl(source / 'data/rm_data_prompt.jsonl'))
    rollout_by_id = {r['id']: r for r in rollouts}
    pair_ids = {r['sample_id'] for r in pairs}
    evidence = {}
    for name in ('train_api', 'val_api', 'test_eval_api'):
        for row in jsonl(database / f'processed_data/{name}.jsonl'):
            if row['sample_id'] in pair_ids:
                evidence[row['sample_id']] = row
    expected_rm, matched_answers = [], 0
    for pair in pairs:
        sid = pair['sample_id']
        raw, rollout = evidence[sid], rollout_by_id[sid]
        require(pair['question'] == raw['question'] == rollout['question'], 'Question mismatch.')
        docs = '\n\n'.join(f"Document {i} (Title: {doc['title']}):\n{doc['text']}"
                           for i, doc in enumerate(raw['ctxs'][:10], 1))
        expected_rm.append((docs + '\n\nQuestion: ' + pair['question'], pair['chosen'], pair['rejected']))
        answers = []
        for event in rollout['events']:
            if event['stage'] == 'initial_answer':
                answers.append(event.get('text') or event.get('response', {}).get('text', ''))
            elif event['stage'] == 'revision':
                answers.append(event.get('response', {}).get('text', ''))
        if all(answers[pair[f'{kind}_round']] == pair[kind] for kind in ('chosen', 'rejected')):
            matched_answers += 1
    actual_rm = [(r['prompt'], r['chosen'], r['rejected']) for r in rm_rows]
    exact_rm_match = Counter(expected_rm) == Counter(actual_rm)
    source_text = (source / 'scripts/reward_calculator.py').read_text(encoding='utf-8')
    reward_fn = next(n for n in ast.parse(source_text).body
                     if isinstance(n, ast.FunctionDef) and n.name == 'reward_for_trajectory')
    reset_lines = [n.lineno for n in reward_fn.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'enabled' for t in n.targets)
                   and isinstance(n.value, ast.DictComp)]
    final_pattern = re.compile(r'^\s*Final\s+Answer\s*:\s*(.+)$', re.I | re.M)
    dropped_evidence = 0
    for pair in pairs:
        for field in ('chosen', 'rejected'):
            matches = list(final_pattern.finditer(pair[field]))
            if matches:
                match = matches[-1]
                before, after = pair[field][:match.start()], pair[field][match.end():]
                if not re.search(r'Document\s+\d+', before) and re.search(r'Document\s+\d+', after):
                    dropped_evidence += 1
    shapes = {f: tensor_shapes(source / 'model' / f)
              for f in ('adapter_model.safetensors', 'value_head.safetensors')}
    config = read_json(source / 'model/adapter_config.json')
    findings = []
    if pair_ids & splits['test']:
        findings.append({'severity': 'blocker', 'code': 'rm_pairs_use_frozen_test',
                         'count': len(pair_ids & splits['test'])})
    if matched_answers:
        findings.append({'severity': 'blocker', 'code': 'answer_preferences_not_critique_preferences',
                         'count': matched_answers})
    if not exact_rm_match:
        findings.append({'severity': 'blocker', 'code': 'rm_prompt_or_preference_mapping_mismatch'})
    findings.append({'severity': 'blocker', 'code': 'shared_sft_backbone_identity_not_provided',
                     'configured_base': config['base_model_name_or_path']})
    if reset_lines:
        findings.append({'severity': 'error', 'code': 'reward_enabled_argument_overwritten', 'lines': reset_lines})
    if dropped_evidence:
        findings.append({'severity': 'error', 'code': 'explanation_citations_after_final_answer_are_dropped',
                         'answer_texts_affected': dropped_evidence})
    return {
        'source': str(source.resolve()), 'status': 'blocked', 'gpu_tested': False,
        'counts': {'rollout_rows': len(rollouts), 'rollout_unique_ids': len(rollout_by_id),
                   'preference_pairs': len(pairs), 'preference_unique_ids': len(pair_ids), 'rm_rows': len(rm_rows)},
        'split_overlap': {'rollout': overlap(rollout_by_id, splits), 'preferences': overlap(pair_ids, splits)},
        'test_ids_used_for_rm_pairs': sorted(pair_ids & splits['test']),
        'pair_texts_match_rollout_answer_rounds': matched_answers,
        'rm_rows_exactly_match_pairs_and_original_documents': exact_rm_match,
        'chosen_critique_prefix_rows': sum(r['chosen'].strip().startswith(('[Good]', '[Bad]')) for r in rm_rows),
        'weight_tensor_counts': {f: len(s) for f, s in shapes.items()},
        'value_head_shapes': shapes['value_head.safetensors'],
        'reported_training_metrics_not_independently_reproduced': read_json(source / 'results/all_results.json'),
        'findings': findings,
        'source_sha256': {str(f.relative_to(source)): sha256(f) for f in sorted(source.rglob('*')) if f.is_file()},
        'note': 'Raw delivery untouched; no weights enabled in PPO; no training or paid inference performed.'
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--database', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    require(not Path(args.output).exists(), 'Use a new report path to preserve audit history.')
    report = audit(args.source, args.database)
    write_json(args.output, report)
    print(json.dumps({k: report[k] for k in ('status', 'counts', 'split_overlap', 'findings')}, indent=2))
    return 2 if report['status'] == 'blocked' else 0


if __name__ == '__main__':
    raise SystemExit(main())
