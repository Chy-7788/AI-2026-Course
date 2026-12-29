"""python -m ppo_tools.cli --help"""
import argparse
import json
import shutil
import sys
from pathlib import Path
import yaml
from .common import ROOT, read_json, write_json, resolve, require, sha256
from .data import prepare, verify_prepared
from .contracts import fingerprint_model
from .launch import build_plan, validate_plan, launch, load_yaml
from .monitor import summarize
from .database import audit_database


def import_sft(source, destination):
    source, destination = Path(source) / 'adapter_full', resolve(destination)
    require(not destination.exists(), 'Destination exists; original imported SFT is immutable.')
    required = ['adapter_config.json', 'adapter_model.safetensors', 'training_complete.json', 'data_stats.json',
                'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']
    require(all((source / f).is_file() for f in required), 'SFT delivery files missing.')
    destination.mkdir(parents=True)
    for file in required:
        shutil.copyfile(source / file, destination / file)
        require(sha256(source / file) == sha256(destination / file), 'SFT copy integrity failure.')
    report = {'files': {f: sha256(destination / f) for f in required}, 'source': str(source),
              'note': 'Adapter only; not a full backbone or reward model.'}
    write_json(destination / 'import_manifest.json', report)
    return {'destination': str(destination), 'files_copied': len(required)}


def matrix(experiment, matrix_config, output):
    spec = load_yaml(resolve(experiment))
    matrix_spec = load_yaml(resolve(matrix_config))
    output = resolve(output)
    require(not output.exists(), 'Matrix directory exists; choose a new directory.')
    output.mkdir(parents=True)
    entries = []
    baseline = None
    full_entries = [v for v in matrix_spec['experiments'] if v['name'] == 'full']
    require(len(full_entries) == 1, 'Matrix needs exactly one full reward baseline.')
    baseline_path = resolve(full_entries[0]['reward_config'])
    if baseline_path.is_file():
        baseline = load_yaml(baseline_path)
    for experiment_spec in matrix_spec['experiments']:
        name = experiment_spec['name']
        require(name and all(c.isalnum() or c in '_-' for c in name), 'Invalid experiment name.')
        for seed in matrix_spec['seeds']:
            require(type(seed) is int, 'Seed must be an integer.')
            config = {**spec, 'training': {**spec['training'], **experiment_spec['overrides']},
                      'reward_config': experiment_spec['reward_config'], 'seed': seed}
            path = output / f'{name}-seed{seed}.yaml'
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            run = f'runs/{output.name}-{name}-seed{seed}'
            plan = build_plan(str(path), 'train', run)
            state, reason = 'ready_for_runtime_checks', None
            try:
                if name.startswith('no_'):
                    other = load_yaml(resolve(experiment_spec['reward_config']))
                    require(baseline is not None and other['reward_id'] != baseline['reward_id'],
                            'Reward ablation cannot reuse the full scorer identity.')
                    baseline_meta = read_json(resolve(baseline['manifest']))
                    other_meta = read_json(resolve(other['manifest']))
                    require(other_meta['reward_definition'] != baseline_meta['reward_definition'],
                            'Reward ablation must change the actual reward definition.')
                    if other['backend'] == baseline['backend'] == 'shared_lora':
                        require(other_meta['artifact_sha256'] != baseline_meta['artifact_sha256'],
                                'Reward ablation cannot merely rename the same model files.')
                validate_plan(plan)
            except (OSError, ValueError, KeyError) as exc:
                state, reason = 'blocked', str(exc)
            # Commands are data only; the matrix command never starts training.
            command = [sys.executable, '-m', 'ppo_tools.cli', 'run', '--experiment', str(path),
                       '--profile', 'train', '--run-dir', run]
            entries.append({'name': name, 'seed': seed, 'status': state, 'reason': reason,
                            'config': str(path), 'argv': command})
    write_json(output / 'matrix.json', entries)
    return {'runs': len(entries), 'ready': sum(x['status'] == 'ready_for_runtime_checks' for x in entries),
            'blocked': sum(x['status'] == 'blocked' for x in entries), 'manifest': str(output / 'matrix.json')}


def main():
    parser = argparse.ArgumentParser(description='Prepare data, check RM handoff, launch monitored single-GPU PPO.')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('audit-database', help='Verify full frozen indices and align SFT prompts with raw documents/Qwen logs.')
    p.add_argument('--database', required=True)
    p.add_argument('--sft-source', required=True)
    p.add_argument('--output', default='data/database_audit')
    p = sub.add_parser('prepare', help='Export the approved SFT prompts without labels/gold fields.')
    p.add_argument('--source', required=True)
    p.add_argument('--output', default='data/ppo_prepared')
    p.add_argument('--splits', help='Complete frozen JSON with train/validation/test question IDs.')
    p = sub.add_parser('import-sft')
    p.add_argument('--source', required=True)
    p.add_argument('--output', default='models/sft_critic')
    p = sub.add_parser('fingerprint', help='Hash complete backbone/tokenizer files; may take minutes.')
    p.add_argument('model')
    p.add_argument('--output', required=True)
    for name in ('plan', 'check', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--experiment', default='configs/experiment.yaml')
        p.add_argument('--profile', choices=['smoke', 'train'], default='smoke')
        p.add_argument('--run-dir', required=True)
        p.add_argument('--reward-config')
        p.add_argument('--seed', type=int)
        p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    p = sub.add_parser('draft-probes', help='Create empty preference probes from validation data; teammate fills judgments.')
    p.add_argument('--data-dir', default='data/ppo_prepared_full')
    p.add_argument('--reward-id', required=True)
    p.add_argument('--output', default='data/reward_probes.example.json')
    p = sub.add_parser('matrix', help='Generate tuning/ablation run plans without training.')
    p.add_argument('--experiment', default='configs/experiment.yaml')
    p.add_argument('--matrix', default='configs/ablations.yaml')
    p.add_argument('--output', required=True)
    p = sub.add_parser('summarize')
    p.add_argument('run_dir')
    args = parser.parse_args()
    try:
        if args.command == 'audit-database':
            result = audit_database(args.database, args.sft_source, resolve(args.output))
        elif args.command == 'prepare':
            result = prepare(args.source, resolve(args.output), args.splits)
        elif args.command == 'import-sft':
            result = import_sft(args.source, args.output)
        elif args.command == 'fingerprint':
            result = fingerprint_model(resolve(args.model))
            write_json(resolve(args.output), result)
        elif args.command in ('plan', 'check', 'run'):
            overrides = {}
            for value in args.set:
                key, raw = value.split('=', 1)
                overrides[key] = yaml.safe_load(raw)
            result = build_plan(args.experiment, args.profile, args.run_dir, args.reward_config, args.seed, overrides)
            if args.command == 'run':
                return launch(result)
            if args.command == 'check':
                result = validate_plan(result)
                result = {'status': 'ready_for_runtime_checks', 'reward_id': result['reward']['reward_id']}
        elif args.command == 'draft-probes':
            directory = resolve(args.data_dir)
            verify_prepared(directory)
            rows = read_json(directory / 'validation.json')[:4]
            result = {'reward_id': args.reward_id, 'pairs': [{'question_id': r['question_id'], 'system': r['system'],
                       'instruction': r['instruction'], 'chosen': '', 'rejected': ''} for r in rows]}
            target = resolve(args.output)
            require(not target.exists(), 'Probe file exists; will not overwrite reviewer judgments.')
            write_json(target, result)
            result = {'file': str(target), 'pairs': len(rows), 'status': 'pending_real_preference_judgments'}
        elif args.command == 'matrix':
            result = matrix(args.experiment, args.matrix, args.output)
        else:
            result = summarize(resolve(args.run_dir))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f'NOT READY: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
