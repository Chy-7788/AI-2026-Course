"""Full frozen training-pool coverage with explicit batch padding and bounded retries."""
from collections import Counter
from pathlib import Path
from .common import ROOT,read_json,require,sha256


def pad_rows(rows,batch=4):
    result=list(rows)
    for i in range((-len(rows)) % batch):
        row=dict(rows[i]);row['id']+=f':full-pass-padding-{i+1}';result.append(row)
    return result


def validate_full_pass(spec,manifest,training):
    if spec.get('coverage_mode') == 'full_train_continuation_v1':
        from .full_resume import validate_remaining
        return validate_remaining(spec, manifest, training)
    source=ROOT/'data/ppo_protocol_v2'
    provenance=manifest.get('full_pass',{})
    original=read_json(source/'manifest.json')
    require(provenance.get('source_manifest_sha256')==sha256(source/'manifest.json'),'Full-pass source manifest changed.')
    require(original['counts']['train']==5453,'Expected the frozen 5453-example training pool.')
    source_rows=read_json(source/'train.json')
    require(len(source_rows)==5453 and len({r['question_id'] for r in source_rows})==5453,'Original training IDs changed.')
    require(sha256(source/'train.json')==original['files']['train.json'],'Original training file changed.')
    expected=pad_rows(source_rows)
    actual=read_json(Path(training['dataset_dir'])/'train.json')
    require(actual==expected and manifest['counts']['train']==5456,'Full pass must contain all 5453 rows plus exactly 3 padding duplicates.')
    require(training.get('max_samples') is None,'Do not cap the full training pool.')
    require(training['per_device_train_batch_size']==1 and training['gradient_accumulation_steps']==4
            and training['ppo_buffer_size']==1,'Full-pass batch size must remain four.')
    require(training['max_steps']==spec['max_optimizer_updates']==1364,'Full-pass update count must be 1364.')
    require(spec.get('transport_retry_limit')==2 and spec.get('max_retry_attempts_total')==128,'Full-pass retry budget changed.')
    from .answer_bridge import requests_per_action
    call_budget = 5456 * requests_per_action(spec) + 128
    require(spec['max_qwen_calls']==call_budget,'Full-pass Qwen budget must match the versioned credit mode plus 128 retries.')
    require(spec.get('qwen_max_tokens')==2048,'Use the recorded full-pass output budget.')
    return call_budget


def verify_completed_coverage(plan,directory):
    if plan['reward'].get('coverage_mode') == 'full_train_continuation_v1':
        from .full_resume import verify_coverage
        return verify_coverage(plan, directory)
    if plan['reward'].get('coverage_mode')!='full_train_one_pass_padded_v1':return
    import json
    directory=Path(directory)
    expected=Counter(r['question_id'] for r in read_json(Path(plan['training']['dataset_dir'])/'train.json'))
    actual=Counter(json.loads(s)['question_id'] for s in (directory/'answer_bridge.jsonl').read_text().splitlines())
    metrics=[json.loads(s) for s in (directory/'metrics.jsonl').read_text().splitlines()]
    require(actual==expected and len(metrics)==1364,'Run ended without a complete frozen training pass.')
    from .common import write_json
    write_json(directory/'full_pass_coverage.json',{'unique_questions':len(actual),'updated_samples':sum(actual.values()),
        'rollout_batches':len(metrics), 'optimizer_updates':metrics[-1].get('optimizer_updates_this_run'),
        'padding_duplicates':3,'all_training_questions_covered':True})
