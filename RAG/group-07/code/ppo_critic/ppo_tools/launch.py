import copy
import math
import os
import subprocess
import sys
from pathlib import Path
import yaml
from .common import ROOT, read_json, write_json, resolve, require, sha256
from .contracts import fingerprint_model, check_reward
from .data import verify_prepared

BASE_OVERRIDES = {'cutoff_len', 'max_new_tokens', 'lora_rank', 'lora_alpha', 'lora_target',
                     'per_device_train_batch_size', 'gradient_accumulation_steps', 'ppo_buffer_size',
                     'ppo_epochs', 'ppo_target', 'learning_rate'}
SAMPLING_OVERRIDES = {'temperature', 'top_p', 'top_k', 'do_sample', 'num_beams', 'repetition_penalty'}
ALLOWED_OVERRIDES = BASE_OVERRIDES | SAMPLING_OVERRIDES


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def build_plan(experiment, profile, run_dir, reward_config=None, seed=None, overrides=None):
    spec = copy.deepcopy(load_yaml(resolve(experiment)))
    changes = {**spec['training'], **(overrides or {})}
    require(set(changes) <= ALLOWED_OVERRIDES, 'Unsupported training override.')
    require(profile in ('smoke', 'train'), 'Unknown profile.')
    for key in BASE_OVERRIDES - {'lora_target'}:
        require(type(changes[key]) in (int, float) and math.isfinite(changes[key]) and changes[key] > 0, f'{key} must be positive.')
    for key in ('ppo_epochs', 'per_device_train_batch_size', 'gradient_accumulation_steps', 'ppo_buffer_size'):
        require(type(changes[key]) is int, f'{key} must be an integer.')
    for key in SAMPLING_OVERRIDES & changes.keys():
        value = changes[key]
        if key == 'do_sample':
            require(type(value) is bool, 'do_sample must be boolean.')
        elif key in ('top_k', 'num_beams'):
            require(type(value) is int and value >= (0 if key == 'top_k' else 1), f'Invalid {key}.')
        else:
            require(type(value) in (int, float) and math.isfinite(value) and value > 0
                    and (key != 'top_p' or value <= 1), f'Invalid {key}.')
    require(changes['cutoff_len'] > changes['max_new_tokens'], 'Generation budget exceeds context budget.')
    config = load_yaml(ROOT / 'configs/ppo_smoke.yaml')
    require(config.get('quantization_method') == 'bnb' and config.get('quantization_bit') == 4,
            'This profile requires quantization_method=bnb and quantization_bit=4.')
    config.update(changes)
    config.pop('max_samples', None)
    config.update(spec['profiles'][profile])
    config.update(model_name_or_path=str(resolve(spec['policy_base'])),
                  dataset_dir=str(resolve(spec['data_dir'])), dataset='critic_train',
                  template='critic_native', output_dir=str(resolve(run_dir) / 'checkpoint'),
                  logging_dir=str(resolve(run_dir) / 'tensorboard'), seed=seed if seed is not None else spec['seed'])
    config['save_steps'] = 2 if profile == 'smoke' else spec.get('checkpoint_interval', min(50, config['max_steps']))
    require(type(config['save_steps']) is int and config['save_steps'] > 0, 'Invalid checkpoint interval.')
    config['overwrite_cache'] = True
    # A fresh adapter on a merged SFT backbone makes the disabled-adapter reference the SFT critic.
    config['create_new_adapter'] = True
    from .training_controls import check_sampling
    check_sampling(config, spec.get('sampling_contract'))
    continuation = None
    if spec.get('continuation_manifest'):
        continuation = read_json(resolve(spec['continuation_manifest']))
        config.update(adapter_name_or_path=str(resolve(continuation['checkpoint'])), create_new_adapter=False)
    return {'experiment': str(resolve(experiment)), 'profile': profile, 'run_dir': str(resolve(run_dir)),
            'continuation': continuation,
            'sampling_contract': spec.get('sampling_contract'),
            'runtime_profile': spec.get('runtime_profile', 'legacy'),
            'reward_config': str(resolve(reward_config or spec['reward_config'])),
            'training': config, 'monitor': spec['monitor']}


def validate_plan(plan):
    cfg = plan['training']
    data = verify_prepared(cfg['dataset_dir'], formal=plan['profile'] == 'train')
    identity = fingerprint_model(cfg['model_name_or_path'])
    origin = read_json(Path(cfg['model_name_or_path']) / 'sft_origin.json')
    require(origin.get('sft_adapter_sha256') == data['sft_adapter_sha256'], 'Policy backbone has wrong/missing SFT origin.')
    spec = load_yaml(plan['reward_config'])
    if plan.get('continuation'):
        from .continuation import validate_continuation
        validate_continuation(plan, spec, identity)
    if spec['backend'] == 'answer_bridge':
        from .answer_bridge import validate_bridge
        metadata = validate_bridge(spec, data, plan['profile'], cfg)
        cfg.update(reward_model='http://127.0.0.1/unused-inprocess-bridge', reward_model_type='api')
        plan.update(reward=spec, reward_metadata=metadata, policy_identity=identity,
                    data_manifest=data, probes={'pairs': []})
        return plan
    hidden = read_json(Path(cfg['model_name_or_path']) / 'config.json')['hidden_size']
    metadata = check_reward(spec, ROOT, identity, data, hidden)
    probes = read_json(resolve(spec['probes']))
    require(probes.get('reward_id') == spec['reward_id'], 'Probe reward_id mismatch.')
    validation = {r['question_id']: r for r in read_json(Path(cfg['dataset_dir']) / 'validation.json')}
    pairs = probes.get('pairs', [])
    require(len(pairs) >= 2, 'Provide at least two real held-out reward preference probes.')
    for pair in pairs:
        require(pair.get('question_id') in validation, 'Reward probes must use validation questions, not train/test.')
        row = validation[pair['question_id']]
        require(pair.get('system') == row['system'] and pair.get('instruction') == row['instruction'], 'Probe prompt mismatch.')
        require(all(isinstance(pair.get(k), str) and pair[k].strip() for k in ('chosen', 'rejected')),
                'Empty reward probe critique.')
        require(pair['chosen'] != pair['rejected'], 'Probe critiques must differ.')
    batch = cfg['per_device_train_batch_size'] * cfg['gradient_accumulation_steps'] * cfg['ppo_buffer_size']
    require(min(data['counts']['train'], cfg.get('max_samples', data['counts']['train'])) >= batch, 'Too few PPO samples.')
    if spec['backend'] == 'shared_lora':
        cfg.update(reward_model=str(resolve(spec['path'])), reward_model_type='lora')
    else:
        cfg.update(reward_model=spec['url'], reward_model_type='api')
    plan.update(reward=spec, reward_metadata=metadata, policy_identity=identity,
                data_manifest=data, probes=probes, probes_sha256=sha256(resolve(spec['probes'])))
    return plan


def launch(plan):
    plan = validate_plan(plan)
    if plan['reward']['backend'] == 'answer_bridge':
        require(bool(os.environ.get(plan['reward']['qwen_token_env'])),
                'Set SILICONFLOW_API_KEY in this terminal before starting PPO; no models were loaded.')
    directory = Path(plan['run_dir'])
    require(not directory.exists(), 'Run directory already exists; choose a new name (exact PPO resume unsupported).')
    directory.mkdir(parents=True)
    write_json(directory / 'run.json', plan)
    (directory / 'train.yaml').write_text(yaml.safe_dump(plan['training'], sort_keys=False), encoding='utf-8')
    write_json(directory / 'status.json', {'status': 'starting', 'training_completed': False})
    env = os.environ.copy()
    env.setdefault('CUDA_VISIBLE_DEVICES', '0')
    env.setdefault('TOKENIZERS_PARALLELISM', 'false')
    command = [sys.executable, '-u', '-m', 'ppo_tools.worker', '--run-dir', str(directory)]
    with (directory / 'console.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            write_json(directory / 'status.json', {'status': 'interrupted', 'training_completed': False})
            raise
    if code:
        status = read_json(directory / 'status.json')
        if status['status'] not in ('failed', 'interrupted'):
            write_json(directory / 'status.json', {'status': 'failed', 'exit_code': code, 'training_completed': False})
    return code
