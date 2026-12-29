"""GPU-RM full pass, gated by the local combined-memory runtime check."""
import sys
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppo_tools.common import read_json, write_json, require, sha256, object_hash
from start_full_ppo import prepare as prepare_full

RUN_NAME = '5090-full5453-fast-nf4-seed42-001'
REPORT = ROOT/'artifacts/fast_ppo_probe/report.json'


def fingerprints():
    return {name: sha256(ROOT/name) for name in [
        'ppo_tools/answer_bridge.py', 'ppo_tools/worker.py', 'scripts/probe_fast_ppo.py',
        'configs/fast_full_ppo_v1/reward.yaml', 'configs/fast_full_ppo_v1/experiment.yaml',
        'data/ppo_full_pass_v1/manifest.json']}


def require_idle_gpu():
    import subprocess
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=used_gpu_memory',
                             '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True)
    require(all(line.strip().isdigit() and int(line.strip()) < 1024 for line in result.stdout.splitlines()),
            'GPU has an existing compute process. Inspect it first; no process has been stopped.')


def prepare():
    original = prepare_full()
    directory = ROOT/'configs/fast_full_ppo_v1'
    directory.mkdir(exist_ok=True)
    reward = yaml.safe_load((original.parent/'reward.yaml').read_text())
    reward.update(rm_device='cuda_nf4', qwen_concurrency=4,
                  reward_id='hua-fullpass-no-evidence-gpu-nf4-v1')
    reward['reward_id'] += '-'+object_hash(reward)[:12]
    spec = yaml.safe_load(original.read_text())
    spec['reward_config'] = 'configs/fast_full_ppo_v1/reward.yaml'
    for name, value in [('reward.yaml', reward), ('experiment.yaml', spec)]:
        path = directory/name
        text = yaml.safe_dump(value, sort_keys=False)
        if path.exists():
            require(path.read_text() == text, 'Existing fast config differs; refusing to overwrite.')
        else:
            path.write_text(text, encoding='utf-8')
    return directory/'experiment.yaml'


def main():
    experiment = prepare()
    report = read_json(REPORT)
    require(report['status'] == 'passed' and report['fingerprints'] == fingerprints(),
            'Run scripts/probe_fast_ppo.py successfully with this code/config first.')
    require_idle_gpu()
    print('Full 5453-question PPO pass. GPU NF4 RM; up to 4 concurrent Qwen requests; no Good RM forward.', flush=True)
    print('NF4 changes RM numerics; this is a separately versioned reward profile.', flush=True)
    from start_pilot import main as launch
    sys.argv = [sys.argv[0], '--experiment', str(experiment), '--run-name', RUN_NAME]
    launch()


if __name__ == '__main__': main()
