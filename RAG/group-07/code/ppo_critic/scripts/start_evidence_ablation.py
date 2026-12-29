"""Hidden-key launcher for two bounded sequential PPO runs. No automatic retry."""
import argparse
import getpass
import json
import os
import subprocess
import sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import write_json,require
from ppo_tools.evidence_ablation import pair_plans

JOB=ROOT/'artifacts/jobs/evidence-ablation-v1'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');args=parser.parse_args()
    if args.worker:
        spec,_=pair_plans()
        require(bool(os.environ.get('SILICONFLOW_API_KEY')),'API key missing.')
        for i,r in enumerate(spec['runs']):
            write_json(JOB/'status.json',{'status':'running','current_variant':r['name'],'completed_runs':i,'total_runs':2})
            print('STARTING VARIANT: '+r['name'],flush=True)
            result=subprocess.run([sys.executable,'-u','-m','ppo_tools.cli','run','--experiment',r['experiment'],
                '--profile','train','--run-dir',r['run_dir']],cwd=ROOT)
            if result.returncode:
                write_json(JOB/'status.json',{'status':'failed','failed_variant':r['name'],
                    'completed_runs':i,'exit_code':result.returncode,'note':'Remaining variants were not started.'})
                return result.returncode
        write_json(JOB/'status.json',{'status':'completed','completed_runs':2,'total_runs':2,
            'next':'Run the fixed development comparison; no new evaluation API requests started automatically.'})
        return 0
    require(not JOB.exists(),'Ablation job already exists; inspect status before any retry.')
    print('Checking the matched configs, frozen data, SFT base and RM fingerprints...',flush=True)
    spec,_=pair_plans(validate_weights=True)
    require(sys.stdin.isatty(),'Run the launcher in an interactive terminal.')
    key=getpass.getpass('SiliconFlow API Key (hidden; not saved): ').strip();require(bool(key),'Empty API key.')
    JOB.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'SILICONFLOW_API_KEY':key,'OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','TOKENIZERS_PARALLELISM':'false'}
    log=JOB/'console.log'
    with log.open('x',encoding='utf-8') as f:
        child=subprocess.Popen([sys.executable,'-u','scripts/start_evidence_ablation.py','--worker'],cwd=ROOT,
            env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    report={'status':'started','pid':child.pid,'started_utc':datetime.now(timezone.utc).isoformat(),
        'variants':[r['name'] for r in spec['runs']],'updates_per_variant':20,
        'maximum_qwen_attempts_total':160,'log':str(log),'status_file':str(JOB/'status.json')}
    write_json(JOB/'job.json',report);print(json.dumps(report,indent=2));return 0


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        if '--worker' in sys.argv and JOB.exists():
            write_json(JOB/'status.json',{'status':'failed','error_type':type(exc).__name__,'error':str(exc)})
        raise
