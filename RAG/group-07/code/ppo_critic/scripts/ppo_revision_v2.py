"""Versioned sampler / sample-reuse / RM-credit profiles. Never edits model weights."""
import argparse
import json
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppo_tools.common import require, read_json, sha256
from ppo_tools.launch import build_plan

VARIANTS = ('sampler', 'reuse', 'credit')


def prepare(variant):
    require(variant in VARIANTS, 'Unknown variant.')
    original_path = ROOT/'configs/fast_full_ppo_v1/experiment.yaml'
    original = yaml.safe_load(original_path.read_text(encoding='utf-8'))
    spec = json.loads(json.dumps(original))
    spec['sampling_contract'] = 'raw_policy_v1'
    spec['training'].update(temperature=1.0, top_p=1.0, top_k=0, do_sample=True,
                            num_beams=1, repetition_penalty=1.0,
                            ppo_epochs=1 if variant == 'sampler' else 2)
    folder = ROOT/'configs/ppo_revision_v2'
    folder.mkdir(parents=True, exist_ok=True)
    if variant == 'credit':
        reward = yaml.safe_load((ROOT/original['reward_config']).read_text(encoding='utf-8'))
        reward.update(rm_credit_mode='neutral_control_v1',
                      reward_id=reward['reward_id']+'-neutral-control-v1', max_qwen_calls=11040)
        spec['reward_config'] = 'configs/ppo_revision_v2/reward_credit.yaml'
        immutable_yaml(ROOT/spec['reward_config'], reward)
    path = folder/(variant+'.yaml')
    immutable_yaml(path, spec)
    return path


def immutable_yaml(path, value):
    if path.exists():
        require(yaml.safe_load(path.read_text(encoding='utf-8')) == value,
                f'Existing versioned config differs: {path}; refusing overwrite.')
    else:
        path.write_text(yaml.safe_dump(value, sort_keys=False), encoding='utf-8')


def fingerprints(variant):
    config = prepare(variant)
    spec = yaml.safe_load(config.read_text(encoding='utf-8'))
    names = ['ppo_tools/answer_bridge.py', 'ppo_tools/worker.py', 'ppo_tools/launch.py',
             'ppo_tools/training_controls.py', 'ppo_tools/full_data.py', 'scripts/probe_fast_ppo.py',
             'scripts/ppo_revision_v2.py', 'configs/ppo_smoke.yaml', 'data/ppo_full_pass_v1/manifest.json',
             str(config.relative_to(ROOT)), spec['reward_config']]
    return {name: sha256(ROOT/name) for name in names}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'probe', 'start'))
    parser.add_argument('--variant', choices=VARIANTS, default='credit')
    parser.add_argument('--run-name')
    args = parser.parse_args()
    experiment = prepare(args.variant)
    report_path = ROOT/f'artifacts/ppo_revision_v2-{args.variant}-probe/report.json'
    if args.action == 'prepare':
        plan = build_plan(str(experiment), 'train', 'runs/not-started')
        reward = yaml.safe_load(Path(plan['reward_config']).read_text(encoding='utf-8'))
        print(json.dumps({'experiment': str(experiment), 'training': plan['training'],
              'sampling_contract': plan['sampling_contract'], 'max_qwen_attempts': reward['max_qwen_calls'],
              'rm_credit_mode': reward.get('rm_credit_mode', 'answer_delta_v1'),
              'planned_rollout_batches': plan['training']['max_steps'],
              'planned_optimizer_updates': plan['training']['max_steps'] * plan['training']['ppo_epochs'],
              'models_loaded': False, 'training_started': False}, indent=2))
        return
    import start_fast_full_ppo as fast
    fast.require_idle_gpu()
    if args.action == 'probe':
        # Reuse audited synthetic stress probe with this exact new policy profile.
        fast.prepare = lambda: experiment
        fast.fingerprints = lambda: fingerprints(args.variant)
        fast.REPORT = report_path
        import probe_fast_ppo
        probe_fast_ppo.main()
        return
    report = read_json(report_path)
    require(report['status'] == 'passed' and report['fingerprints'] == fingerprints(args.variant),
            'Run the matching probe with current files first.')
    require(args.run_name is not None, 'Provide a new --run-name; existing runs are never resumed.')
    from start_pilot import main as start
    sys.argv = [sys.argv[0], '--experiment', str(experiment), '--run-name', args.run_name]
    start()


if __name__ == '__main__':
    main()
