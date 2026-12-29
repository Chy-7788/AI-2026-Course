"""Prepare and launch one full frozen PPO pass; hidden API key handled by existing launcher."""
import copy
import json
import shutil
import sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import read_json,write_json,sha256,require,object_hash
from ppo_tools.data import verify_prepared
from ppo_tools.full_data import pad_rows


def prepare():
    source=ROOT/'data/ppo_protocol_v2';target=ROOT/'data/ppo_full_pass_v1'
    configs=ROOT/'configs/full_ppo_v1';experiment=configs/'experiment.yaml'
    if target.exists() or configs.exists():
        require(target.is_dir() and experiment.is_file(),'Incomplete preparation; inspect rather than overwrite.')
        return experiment
    manifest=verify_prepared(source,formal=True)
    rows=read_json(source/'train.json')
    require(len(rows)==5453 and len({r['question_id'] for r in rows})==5453,'Expected all 5453 unique approved training questions.')
    padded=pad_rows(rows)
    target.mkdir();configs.mkdir()
    for name in ['validation.json','splits.json','dataset_info.json','protocol.json']:
        shutil.copy2(source/name,target/name)
    write_json(target/'train.json',padded)
    manifest=copy.deepcopy(manifest)
    manifest['counts']['train']=len(padded)
    manifest['files']['train.json']=sha256(target/'train.json')
    manifest['full_pass']={'source_manifest_sha256':sha256(source/'manifest.json'),'unique_questions':5453,
        'padding_duplicates':3,'padding_question_ids':[r['question_id'] for r in padded[5453:]],
        'note':'Original 5453 rows retained in full. Three explicit duplicates prevent dropped final batch.'}
    write_json(target/'manifest.json',manifest)
    states=read_json(source/'bridge_states_manifest.json')
    states['prepared_manifest_sha256']=sha256(target/'manifest.json')
    write_json(target/'bridge_states_manifest.json',states)
    reward=yaml.safe_load((ROOT/'configs/pilot_v2/reward_no_evidence.yaml').read_text())
    reward.update(coverage_mode='full_train_one_pass_padded_v1',max_optimizer_updates=1364,max_qwen_calls=5584,
        qwen_max_tokens=2048,qwen_timeout_seconds=300,transport_retry_limit=2,max_retry_attempts_total=128,
        states_manifest='data/ppo_full_pass_v1/bridge_states_manifest.json')
    reward['reward_id']='hua-fullpass-no-evidence-'+object_hash({k:reward[k] for k in
        ['weights','enabled','rm_weight','qwen_model','qwen_max_tokens','protocol_sha256']})[:12]
    (configs/'reward.yaml').write_text(yaml.safe_dump(reward,sort_keys=False),encoding='utf-8')
    spec=yaml.safe_load((ROOT/'configs/pilot_v2/full_seed42.yaml').read_text())
    spec.update(data_dir='data/ppo_full_pass_v1',reward_config='configs/full_ppo_v1/reward.yaml',
        profiles={'train':{'max_steps':1364}},checkpoint_interval=25)
    spec.pop('continuation_manifest',None)
    experiment.write_text(yaml.safe_dump(spec,sort_keys=False),encoding='utf-8')
    write_json(configs/'plan.json',{'unique_training_questions':5453,'updated_samples':5456,'padding_duplicates':3,
        'optimizer_updates':1364,'max_qwen_attempts':5584,'max_extra_retry_attempts':128,
        'initialization':'fresh PPO adapter on original merged SFT','evidence_support_enabled':False,
        'validation_test_unchanged':True,'qwen_max_tokens':2048,
        'limitation':'Checkpoint weights are saved every 25 steps; exact optimizer/RNG resume remains unsupported. '
                     'This changes the Qwen output cap from 512 to 2048; use a matched cap for subsequent SFT/PPO evaluation.'})
    return experiment


def main():
    experiment=prepare()
    print('FULL PPO: 5453 unique questions + 3 explicit padding duplicates; 1364 updates; fresh SFT start.',flush=True)
    print('Qwen output cap: 2048. At most 5584 attempts including up to 128 transient-error retries.',flush=True)
    from start_pilot import main as launch
    sys.argv=[sys.argv[0],'--experiment',str(experiment),
              '--run-name','5090-full5453-no-evidence-seed42-001']
    launch()


if __name__=='__main__':main()
