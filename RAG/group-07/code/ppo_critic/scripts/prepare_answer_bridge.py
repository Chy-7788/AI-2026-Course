"""Prepare reward-model artifacts and fixed training states for the answer bridge."""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppo_tools.common import read_json, write_json, sha256, require
from ppo_tools.data import verify_prepared
from ppo_tools.database import jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--sft-source', required=True)
    parser.add_argument('--database', required=True)
    args = parser.parse_args()
    source, sft, database = map(Path, (args.source, args.sft_source, args.database))
    data_dir = ROOT / 'data/ppo_prepared_full'
    data = verify_prepared(data_dir, formal=True)
    report = read_json(ROOT / 'artifacts/rm-handoff-audit-2026-10-26.json')
    require(all(sha256(source / f) == h for f, h in report['source_sha256'].items()), 'Delivery differs from audit.')
    adapter_dir, output = ROOT / 'models/answer_rm_hua_v1', ROOT / 'data/answer_bridge'
    require(not adapter_dir.exists() and not output.exists(), 'Bridge preparation output already exists.')
    rows = read_json(data_dir / 'train.json')
    source_rows = {r['id']: r for r in jsonl(sft / 'supervision_full/train.jsonl')}
    raw_rows = {r['sample_id']: r for r in jsonl(database / 'processed_data/train_api.jsonl')}
    train_ids = set(read_json(data_dir / 'splits.json')['train'])
    states = []
    for row in rows:
        sid = row['question_id']
        require(sid in train_ids, 'Non-train state rejected.')
        original, raw = source_rows[sid], raw_rows[sid]
        require(row['instruction'] == original['messages'][1]['content'], 'Original critic prompt changed.')
        docs = '\n\n'.join(f"Document {d['rank']} (Title: {d['title']}):\n{d['text']}" for d in raw['ctxs'])
        states.append({'question_id': sid, 'split': 'train', 'system': row['system'], 'instruction': row['instruction'],
                       'answer_prompt': docs + '\n\nQuestion: ' + raw['question'],
                       'previous_answer': original['candidate']['raw'], 'gold_answers': raw['answers'],
                       'candidate_answer': original['candidate']['answer'],
                       'candidate_rationale': original['candidate']['rationale'],
                       'gold_rationale': raw['rationale']})
    adapter_dir.mkdir(parents=True)
    model_hashes = {}
    for file in ('adapter_config.json', 'adapter_model.safetensors', 'value_head.safetensors'):
        shutil.copyfile(source / 'model' / file, adapter_dir / file)
        model_hashes[file] = sha256(adapter_dir / file)
        expected = report['source_sha256'].get('model\\' + file, report['source_sha256'].get('model/' + file))
        require(model_hashes[file] == expected, 'Copied RM hash mismatch.')
    write_json(adapter_dir / 'delivery_manifest.json', {
        'status': 'engineering_only_test_contaminated', 'model_sha256': model_hashes,
        'source_audit_sha256': sha256(ROOT / 'artifacts/rm-handoff-audit-2026-10-26.json'),
        'rm_scoring_target': 'answer', 'frozen_test_pair_ids': report['test_ids_used_for_rm_pairs'],
        'training_scope': 'smoke_only_no_final_comparison'})
    write_json(output / 'states.json', states)
    write_json(output / 'manifest.json', {'count': len(states), 'split': 'train',
        'states_sha256': sha256(output / 'states.json'), 'sft_adapter_sha256': data['sft_adapter_sha256'],
        'prepared_manifest_sha256': sha256(data_dir / 'manifest.json'),
        'note': 'Gold stays inside reward environment; not registered as policy training input.'})
    print(json.dumps({'states': len(states), 'adapter': str(adapter_dir), 'status': 'prepared_not_gpu_tested'}))


if __name__ == '__main__':
    main()
