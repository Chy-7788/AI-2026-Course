"""Initialize continuation from saved model weights with fresh optimizer and RNG state."""
import json
from pathlib import Path
from .common import read_json, write_json, require, resolve, sha256


def select_remaining(source, completed_updates):
    source = Path(source)
    plan = read_json(source / 'run.json')
    cfg = plan['training']
    metrics = [json.loads(s) for s in (source / 'metrics.jsonl').read_text().splitlines()]
    require([r['step'] for r in metrics] == list(range(1, completed_updates + 1)),
            'Source updates differ from the selected checkpoint.')
    batch = cfg['per_device_train_batch_size'] * cfg['gradient_accumulation_steps'] * cfg['ppo_buffer_size']
    records = [json.loads(s) for s in (source / 'answer_bridge.jsonl').read_text().splitlines()]
    updated = records[:completed_updates * batch]
    require(len(updated) == completed_updates * batch, 'Missing reward records for completed updates.')
    used = {r['question_id'] for r in updated}
    pool = read_json(Path(cfg['dataset_dir']) / 'train.json')[:cfg['max_samples']]
    require(len(used) == len(updated) and used <= {r['question_id'] for r in pool},
            'Source does not contain a unique pass through its frozen pool.')
    return [r for r in pool if r['question_id'] not in used], sorted(used)


def validate_continuation(plan, reward, identity):
    c, cfg = plan['continuation'], plan['training']
    require(c['kind'] == 'weights_only_fresh_optimizer_sampler', 'Unsupported continuation mode.')
    source = resolve(c['source_run'])
    require(read_json(source / 'status.json')['status'] in ('failed', 'interrupted'), 'Source is not stopped.')
    for path, digest in c['files'].items():
        require(sha256(resolve(path)) == digest, f'Continuation source changed: {path}')
    old = read_json(source / 'run.json')
    require(identity == old['policy_identity'], 'Continuation must preserve the original SFT reference backbone.')
    checkpoint = resolve(c['checkpoint'])
    require(checkpoint == source / 'checkpoint' / f"checkpoint-{c['completed_updates']}", 'Wrong checkpoint step.')
    adapter = read_json(checkpoint / 'adapter_config.json')
    require(resolve(adapter['base_model_name_or_path']) == resolve(cfg['model_name_or_path']), 'Adapter/base mismatch.')
    require(cfg['create_new_adapter'] is False and resolve(cfg['adapter_name_or_path']) == checkpoint,
            'Continuation must load the saved trainable adapter.')
    require(cfg['max_steps'] == old['training']['max_steps'] - c['completed_updates'], 'Wrong remaining update budget.')
    # Only dataset/output paths, adapter loading and the remaining budget may change.
    changed = {'dataset_dir', 'max_samples', 'max_steps', 'output_dir', 'logging_dir', 'create_new_adapter',
               'adapter_name_or_path', 'save_steps', 'reward_model', 'reward_model_type'}
    for key, value in old['training'].items():
        if key not in changed:
            require(cfg.get(key) == value, f'Continuation training setting changed: {key}')
    allowed = {'states_manifest', 'max_optimizer_updates', 'max_qwen_calls', 'qwen_timeout_seconds'}
    require({k:v for k,v in reward.items() if k not in allowed} ==
            {k:v for k,v in old['reward'].items() if k not in allowed}, 'Continuation reward definition changed.')
    remaining, used = select_remaining(source, c['completed_updates'])
    require(used == c['excluded_updated_question_ids'], 'Updated sample exclusion mismatch.')
    require(read_json(Path(cfg['dataset_dir']) / 'train.json') == remaining, 'Continuation pool changed.')
    require(cfg['max_samples'] == len(remaining), 'Continuation sample limit mismatch.')


def verify_loaded_weights(model, continuation, directory):
    """Compare actual tensors before trainer initialization, not just config paths."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    checkpoint = resolve(continuation['checkpoint'])
    expected = load_file(str(checkpoint / 'adapter_model.safetensors'))
    actual = get_peft_model_state_dict(model.pretrained_model)
    require(set(actual) == set(expected), 'Loaded LoRA keys differ from checkpoint.')
    for key, value in expected.items():
        require(torch.equal(actual[key].detach().cpu().float(), value.float()), f'LoRA reload mismatch: {key}')
    heads = load_file(str(checkpoint / 'value_head.safetensors'))
    actual_head = model.v_head.state_dict()
    require(set(heads) == {'v_head.' + k for k in actual_head}, 'Value-head key mismatch.')
    for key, value in actual_head.items():
        require(torch.equal(value.detach().cpu().float(), heads['v_head.' + key].float()), 'Value-head reload mismatch.')
    require(any(p.requires_grad for n,p in model.named_parameters() if 'lora_' in n), 'Loaded LoRA is frozen.')
    require(all(p.requires_grad for p in model.v_head.parameters()), 'Loaded value head is frozen.')
    write_json(Path(directory) / 'continuation_loading.json', {
        'status': 'passed', 'lora_tensors': len(expected), 'value_head_tensors': len(heads),
        'checkpoint': str(checkpoint), 'completed_updates': continuation['completed_updates'],
        'optimizer_rng_sampler_restored': False, 'reference': 'original_merged_sft_with_adapter_disabled'})
