"""Start one bounded pilot in the background; API key stays in process memory."""
import argparse
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    from ppo_tools.launch import build_plan, validate_plan
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',default='5090-pilot-v2-full-seed42-001')
    parser.add_argument('--experiment',default='configs/pilot_v2/full_seed42.yaml')
    args=parser.parse_args()
    if not args.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-_' for c in args.run_name):
        raise SystemExit('Use a lowercase run name containing only letters, digits, dash or underscore.')
    experiment=args.experiment
    run=ROOT/'runs'/args.run_name
    if run.exists(): raise SystemExit('Run directory exists. Use a new --run-name; exact PPO resume is unsupported.')
    key=os.environ.get('SILICONFLOW_API_KEY')
    if not key:
        if not sys.stdin.isatty(): raise SystemExit('Set SILICONFLOW_API_KEY in the calling terminal.')
        key=getpass.getpass('SiliconFlow API Key (hidden; not saved): ').strip()
    if not key: raise SystemExit('Empty API key.')
    print('Checking frozen data and model fingerprints; this can take a minute...',flush=True)
    plan=validate_plan(build_plan(experiment,'train',str(run)))
    jobs=ROOT/'artifacts/jobs'
    jobs.mkdir(parents=True,exist_ok=True)
    # Exclusive creation prevents double-starts while the child validates weights.
    marker=jobs/(args.run_name+'.json')
    with marker.open('x',encoding='utf-8') as f:
        json.dump({'status':'launching','run_dir':str(run)},f)
    log=jobs/(args.run_name+'.log')
    env=os.environ.copy()
    env.update(SILICONFLOW_API_KEY=key,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',TOKENIZERS_PARALLELISM='false')
    try:
        with log.open('x',encoding='utf-8') as stream:
            child=subprocess.Popen([sys.executable,'-u','-m','ppo_tools.cli','run','--experiment',experiment,
                   '--profile','train','--run-dir',str(run)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                   stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        result={'status':'started','pid':child.pid,'run_dir':str(run),'log':str(log),
                'started_utc':datetime.now(timezone.utc).isoformat(),
                'max_updates':plan['training']['max_steps'],'max_qwen_calls':plan['reward']['max_qwen_calls'],
                'max_rollout_batches':plan['training']['max_steps'],
                'planned_optimizer_updates':plan['training']['max_steps'] * plan['training']['ppo_epochs'] * plan['training']['ppo_buffer_size'],
                'step_unit':'rollout_batch; actual optimizer updates are recorded in metrics.jsonl',
                'previous_updates':(plan.get('continuation') or {}).get('completed_updates',0)}
        marker.write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2))
    except Exception:
        marker.write_text(json.dumps({'status':'launch_failed','run_dir':str(run)}),encoding='utf-8')
        raise


if __name__=='__main__': main()
