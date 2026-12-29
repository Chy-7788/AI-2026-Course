"""Audit the frozen data package and match SFT inputs to original retrieval/Qwen logs."""
import json
import re
from pathlib import Path
from .common import read_json, write_json, sha256, require
from .data import split_sets


def jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def critic_user_text(example, candidate):
    evidence = '\n\n'.join(f"Document {d['rank']} (Title: {d['title']}):\n{d['text']}" for d in example['ctxs'])
    attributes = re.findall(r'\([^)]*\)', example['question'])
    reminder = ('\n\nFirst identify contradictions with the question, then check whether each cited document '
                'is about the exact entity requested. Question attributes: ' + repr(attributes) +
                '. A correct final answer or matching document keywords cannot justify an invalid identity link. '
                'Begin with [Bad] when any such link is unsupported.')
    return (f"{evidence}\n\nQuestion: {example['question']}\n\nCandidate rationale:\n{candidate['rationale']}"
            f"\n\nCandidate final answer: {candidate['answer']}" + reminder)


def audit_database(database, sft_source, output):
    database, sft_source, output = Path(database), Path(sft_source), Path(output)
    require(not output.exists(), 'Audit output exists; use a new directory.')
    index_file = database / 'processed_data/api_split_indices.json'
    indices = read_json(index_file)
    mapping = [('train', 'train_api', 'train', 'qwen_initial_train_6500.jsonl'),
               ('validation', 'val_api', 'val', 'qwen_initial_val_500.jsonl'),
               ('test', 'test_eval_api', 'test_eval', 'qwen_initial_test_eval_3000.jsonl')]
    splits = {}
    for name, key, _, _ in mapping:
        values = indices['indices'][key]
        require(all(type(i) is int and 0 <= i < indices['total_raw_train'] for i in values), 'Invalid original sample index.')
        require(len(values) == indices['counts'][key], 'Index count disagrees with metadata.')
        splits[name] = [f'train_{i}' for i in values]
    sets = split_sets(splits)
    require(len(sets['test']) == 3000, 'Expected the frozen 3000-question test_eval split.')
    report = {'schema_version': 1, 'seed': indices['seed'], 'splits': {}, 'sha256': {'api_split_indices.json': sha256(index_file)},
              'note': 'Registered train IDs and generated initial-answer IDs are separate counts. No test examples exported to PPO.'}
    for name, key, source_split, log_name in mapping:
        file = database / f'processed_data/{key}.jsonl'
        examples = {}
        for row in jsonl(file):
            sample_id = row['sample_id']
            require(sample_id not in examples and sample_id in sets[name], 'Duplicate or unregistered raw sample.')
            require(row['split'] == source_split, 'Raw sample split mismatch.')
            require(len(row['ctxs']) == 10 and [d['rank'] for d in row['ctxs']] == list(range(1, 11)),
                    f'Top-10 evidence rank mismatch: {sample_id}')
            require([str(d['doc_id']) for d in row['ctxs']] == list(map(str, row['doc_ids'])), 'Evidence ID order mismatch.')
            examples[sample_id] = row
        require(set(examples) == sets[name], 'Processed JSONL IDs do not match the frozen index manifest.')
        log_file = database / 'logs' / log_name
        candidates = {}
        for log in jsonl(log_file):
            sample_id = log['id']
            require(sample_id not in candidates and sample_id in examples, 'Duplicate/unregistered Qwen log ID.')
            example = examples[sample_id]
            require(log['split'] == source_split and log['question'] == example['question'], 'Qwen question/split mismatch.')
            require(list(map(str, log['doc_ids'])) == list(map(str, example['doc_ids'])), 'Qwen document order mismatch.')
            require(log['ground_truth']['answers'] == example['answers']
                    and log['ground_truth']['gold_rationale'] == example['rationale'], 'Qwen reference mismatch.')
            expected_mapping = {f'Document {d["rank"]}': str(d['doc_id']) for d in example['ctxs']}
            require({k: str(v) for k, v in log['doc_rank_mapping'].items()} == expected_mapping, 'Qwen rank mapping mismatch.')
            initial = log['initial_response']
            candidates[sample_id] = {'answer': initial['pred_answer'], 'rationale': initial['initial_reasoning'],
                                     'raw': initial['raw_output']}
        if name != 'train':
            require(set(candidates) == sets[name], 'Validation/test initial answers incomplete.')
        matched = 0
        if name != 'test':
            supervision_file = sft_source / f'supervision_full/{source_split}.jsonl'
            for row in jsonl(supervision_file):
                sample_id = row['id']
                require(sample_id in examples and sample_id in candidates, 'SFT question not in original data/logs.')
                example = examples[sample_id]
                require(row['candidate'] == candidates[sample_id], f'SFT candidate mismatch: {sample_id}')
                require(row['ground_truth']['answers'] == example['answers']
                        and row['ground_truth']['gold_rationale'] == example['rationale'], 'SFT reference mismatch.')
                require(row['messages'][1]['content'] == critic_user_text(example, row['candidate']),
                        f'SFT prompt/evidence mismatch: {sample_id}')
                matched += 1
        report['splits'][name] = {'registered_questions': len(sets[name]), 'processed_questions': len(examples),
                                  'qwen_initial_answers': len(candidates), 'sft_supervision_inputs_matched': matched}
        report['sha256'][str(file.relative_to(database))] = sha256(file)
        report['sha256'][str(log_file.relative_to(database))] = sha256(log_file)
    output.mkdir(parents=True)
    write_json(output / 'frozen_splits.json', splits)
    write_json(output / 'database_audit.json', report)
    return report
