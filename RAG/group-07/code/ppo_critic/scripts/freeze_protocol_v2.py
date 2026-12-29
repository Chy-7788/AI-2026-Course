"""Generate a fixed holdout manifest from the source data."""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppo_tools.common import read_json, write_json, sha256, require
from ppo_tools.data import verify_prepared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--database', required=True)
    parser.add_argument('--rm-source', required=True)
    parser.add_argument('--sft-source', required=True)
    args = parser.parse_args()
    database, rm, sft = map(Path, (args.database, args.rm_source, args.sft_source))
    source = ROOT / 'data/ppo_prepared_full'
    manifest = verify_prepared(source, formal=True)
    original = read_json(source/'splits.json')
    audit = read_json(ROOT/'artifacts/rm-handoff-audit-2026-10-26.json')
    rollout_path = rm/'data/rollout_1000.jsonl'
    require(sha256(rollout_path) == audit['source_sha256']['data\\rollout_1000.jsonl'], 'RM rollout changed.')
    rollout_ids = {json.loads(line)['id'] for line in rollout_path.open(encoding='utf-8')}
    require(len(rollout_ids) == 1000 and rollout_ids <= set(original['test']), 'Unexpected RM rollout IDs.')
    options = read_json(ROOT/'artifacts/evaluation-split-options-2026-10-26.json')
    used, hashes = set(), {'rm_rollout': sha256(rollout_path)}
    for name in options['known_sft_sources']:
        file = Path(name) if Path(name).is_absolute() else sft / name
        require(file.is_file(), f'Missing known SFT source: {file}')
        used.update(set(re.findall(r'train_\d+', file.read_text(encoding='utf-8'))) & set(original['test']))
        hashes[str(file)] = sha256(file)
    excluded = rollout_ids | used
    final = set(original['test']) - excluded
    require(final == set(options['candidate_test_ids']) and len(final) == 1999, 'Audited candidate changed; re-audit before freezing.')
    normalize = lambda q: ' '.join(q.casefold().split())
    seen, final_questions = set(), {}
    for name in ['train_api','val_api','test_eval_api']:
        file = database/'processed_data'/f'{name}.jsonl'
        hashes[name] = sha256(file)
        for line in file.open(encoding='utf-8'):
            row = json.loads(line)
            if name != 'test_eval_api':
                seen.add(normalize(row['question']))
            elif row['sample_id'] in final:
                final_questions[row['sample_id']] = normalize(row['question'])
            else:
                seen.add(normalize(row['question']))
    require(set(final_questions) == final and not(set(final_questions.values()) & seen), 'Question text overlaps known use.')
    destination = ROOT/'data/ppo_protocol_v2'
    require(not destination.exists(), 'Protocol directory exists; never overwrite a frozen protocol.')
    destination.mkdir()
    for name in ['train.json','validation.json','dataset_info.json']:
        shutil.copyfile(source/name,destination/name)
    splits = {**original, 'test': sorted(final)}
    write_json(destination/'splits.json',splits)
    p = {'protocol_id':'liuran-holdout-v2','status':'frozen_for_project','date':'2026-10-28',
         'original_local_test_ids':original['test'],'excluded_ids':sorted(excluded),
         'rm_rollout_ids':sorted(rollout_ids),'rm_pair_ids':audit['test_ids_used_for_rm_pairs'],
         'known_sft_eval_demo_ids':sorted(used),
         'sft_train_ids':[r['question_id'] for r in read_json(source/'train.json')],
         'sft_validation_ids':[r['question_id'] for r in read_json(source/'validation.json')],
         'split_counts':{k:len(v) for k,v in splits.items()},'question_text_overlap_count':0,
         'source_sha256':hashes,'original_prepared_manifest_sha256':sha256(source/'manifest.json'),
         'rm_delivery_manifest_sha256':sha256(ROOT/'models/answer_rm_hua_v1/delivery_manifest.json'),
         'scope':'Replacement local labeled holdout, not official blind test. Exclusions are quarantined, not added to PPO train.',
         'limitation':'Audited supplied SFT/RM/project usage only. Other group members must use this same holdout and disclose additional training/tuning use before final comparison.'}
    write_json(destination/'protocol.json',p)
    manifest.update(protocol_file='protocol.json',protocol_sha256=sha256(destination/'protocol.json'),
                    files={name:sha256(destination/name) for name in manifest['files']})
    write_json(destination/'manifest.json',manifest)
    states = read_json(ROOT/'data/answer_bridge/manifest.json')
    states.update(prepared_manifest_sha256=sha256(destination/'manifest.json'))
    write_json(destination/'bridge_states_manifest.json',states)
    verify_prepared(destination,formal=True)
    print(json.dumps({'protocol_sha256':manifest['protocol_sha256'],'ppo_inputs':manifest['counts'],
                      'split_pools':p['split_counts'],'excluded':len(excluded)}))


if __name__ == '__main__':
    main()
