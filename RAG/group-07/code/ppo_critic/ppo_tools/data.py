"""Export validated SFT prompts from the source data."""
from pathlib import Path
from .common import read_json, write_json, sha256, object_hash, require
import json


def split_sets(splits):
    result = {}
    for name in ('train', 'validation', 'test'):
        values = splits.get(name)
        require(isinstance(values, list) and all(isinstance(x, str) for x in values), f'Invalid {name} IDs.')
        require(len(values) == len(set(values)), f'Duplicate {name} IDs.')
        result[name] = set(values)
    require(not (result['train'] & result['validation'] or result['train'] & result['test']
                 or result['validation'] & result['test']), 'Question IDs overlap between splits.')
    return result


def convert_row(row):
    messages = row.get('messages', [])
    require([m.get('role') for m in messages] == ['system', 'user', 'assistant'],
            f"Unexpected message roles in {row.get('id')}")
    require(all(isinstance(m.get('content'), str) and m['content'].strip() for m in messages), 'Empty message.')
    # A whitelist: no ground_truth, candidate, assessment, label or assistant target is copied.
    return {'id': row['id'] + ':initial', 'question_id': row['id'], 'split': row['split'],
            'system': messages[0]['content'], 'instruction': messages[1]['content'],
            'input': '', 'output': ''}


def validate_rows(rows, split_ids, split):
    require(bool(rows), f'No {split} prompts.')
    seen = set()
    allowed = {'id', 'question_id', 'split', 'system', 'instruction', 'input', 'output'}
    for row in rows:
        require(set(row) == allowed, 'Unexpected fields in policy data (possible gold leakage).')
        require(isinstance(row['id'], str) and row['id'] not in seen, 'Duplicate/invalid sample ID.')
        seen.add(row['id'])
        require(row['question_id'] in split_ids[split] and row['split'] == split, 'Question in wrong split.')
        require(row['input'] == '' and row['output'] == '', 'PPO prompt-only input/output fields must be empty.')
        require(all(isinstance(row[k], str) and row[k].strip() for k in ('system', 'instruction')), 'Empty prompt.')


def prepare(source, output, splits_path=None):
    source, output = Path(source), Path(output)
    require(not output.exists() or not any(output.iterdir()), 'Output exists; use a new data directory.')
    completion = read_json(source / 'adapter_full/training_complete.json')
    require(completion['status'] == 'completed', 'SFT completion manifest is not complete.')
    accepted = {k: set(completion['used_source_ids'][k]) for k in ('train', 'val')}
    rows = {}
    provenance = {}
    for old, new in [('train', 'train'), ('val', 'validation')]:
        path = source / f'supervision_full/{old}.jsonl'
        provenance[path.name] = sha256(path)
        require(provenance[path.name] == completion[f'{old}_sha256'], 'Source supervision hash mismatch.')
        selected = []
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                item = json.loads(line)
                if item['id'] in accepted[old]:
                    require(item['split'] == old, 'Source split mismatch.')
                    row = convert_row(item)
                    row['split'] = new
                    selected.append(row)
        require(len(selected) == len(accepted[old]) and {r['question_id'] for r in selected} == accepted[old],
                'Approved IDs missing or duplicated in supervision.')
        rows[new] = selected
    observed_test = read_json(source / 'results_full/evaluation.json')['ids']
    if splits_path:
        splits = read_json(splits_path)
        verification = 'complete_manifest'
    else:
        splits = {'train': sorted(accepted['train']), 'validation': sorted(accepted['val']), 'test': observed_test}
        verification = 'upstream_approved_ids_and_observed_test_only'
    sets = split_sets(splits)
    require(set(observed_test) <= sets['test'], 'Observed test IDs missing from frozen test set.')
    for name in rows:
        validate_rows(rows[name], sets, name)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in rows.items():
        write_json(output / f'{name}.json', records)
    write_json(output / 'splits.json', splits)
    info = {f'critic_{name}': {'file_name': f'{name}.json', 'formatting': 'alpaca',
                             'columns': {'system': 'system', 'prompt': 'instruction',
                                         'query': 'input', 'response': 'output'}} for name in rows}
    write_json(output / 'dataset_info.json', info)
    manifest = {'schema_version': 1, 'prompt_format': 'hewenjie-system-user-v1',
                'split_verification': verification, 'source_files': provenance,
                'source_completion_sha256': sha256(source / 'adapter_full/training_complete.json'),
                'sft_adapter_sha256': sha256(source / 'adapter_full/adapter_model.safetensors'),
                'counts': {k: len(v) for k, v in rows.items()},
                'system_prompt_sha256': sorted({object_hash(r['system']) for r in rows['train']}),
                'files': {p: sha256(output / p) for p in ('train.json', 'validation.json', 'splits.json', 'dataset_info.json')}}
    write_json(output / 'manifest.json', manifest)
    return manifest


def verify_prepared(directory, formal=False):
    directory = Path(directory)
    manifest = read_json(directory / 'manifest.json')
    for file in ('train.json', 'validation.json', 'splits.json', 'dataset_info.json'):
        require(sha256(directory / file) == manifest['files'][file], f'Prepared data changed: {file}')
    if formal:
        require(manifest['split_verification'] == 'complete_manifest',
                'Formal training requires the complete frozen train/validation/test ID manifest; re-run prepare --splits.')
    sets = split_sets(read_json(directory / 'splits.json'))
    if manifest.get('protocol_file'):
        from .protocol import verify_protocol
        verify_protocol(directory, manifest, read_json(directory / 'splits.json'))
    elif formal:
        require(len(sets['test']) == 3000, 'This project freezes 3000 held-out test questions; the full ID list is required.')
    for name in ('train', 'validation'):
        validate_rows(read_json(directory / f'{name}.json'), sets, name)
    return manifest
