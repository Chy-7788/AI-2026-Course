"""Two matched online PPO arms from checkpoint 150; only initial value head differs.

Build the uploadable run_value_head_ablation25.py with build_head_ablation25.py.
No existing source module/checkpoint is modified. The bridge patch is process-local.
"""
import argparse
import copy
import getpass
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import read_json,write_json,require,sha256,object_hash

SOURCE=ROOT/'runs/5090-full5453-fast-nf4-seed42-001'
WARMUP=ROOT/'artifacts/value-head150-warmup-v1'
JOB=ROOT/'artifacts/value-head150-online25-v1'
DATA=ROOT/'data/value_head150_online25_v1'
VARIANTS=('control','warmed')
BRIDGE_PAYLOAD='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'
BRIDGE_DIGEST='4c7711cd482d190c00b102b4c75e4f8cf21e20dfe0b4886b3d2879e04ce3be02'


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def select_questions(pool,excluded):
    unique={}
    for row in pool:
        if row['question_id'] not in excluded:unique.setdefault(row['question_id'],row)
    require(len(unique)>=100,'Insufficient fresh training questions.')
    ids=random.Random(20261031).sample(sorted(unique),100)
    return [unique[q] for q in ids]


def check_idle():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=used_gpu_memory','--format=csv,noheader,nounits'],
                          check=True,capture_output=True,text=True)
    require(all(s.strip().isdigit() and int(s.strip())<1024 for s in result.stdout.splitlines()),'GPU busy; no process stopped.')


def load_bridge():
    import base64,zlib,types
    blob=base64.b64decode(BRIDGE_PAYLOAD)
    require(hashlib.sha256(blob).hexdigest()==BRIDGE_DIGEST,'Embedded bridge corrupted.')
    module=types.ModuleType('ppo_tools.head_ablation_runtime')
    module.__package__='ppo_tools'
    sys.modules[module.__name__]=module
    exec(compile(zlib.decompress(blob).decode(),'head_ablation_runtime','exec'),module.__dict__)
    return module


def prepare():
    from ppo_tools.data import verify_prepared
    from ppo_tools.contracts import fingerprint_model
    old=read_json(SOURCE/'run.json')
    require(read_json(SOURCE/'status.json')['status']=='failed','Original run must be stopped.')
    require(not old.get('continuation') and old['training']['max_steps']==1364,'Unexpected parent run.')
    require(read_json(WARMUP/'report.json')['decision']['passes_predeclared_probe_gate'] is True,'Warmup gate did not pass.')
    warm_manifest=read_json(WARMUP/'manifest.json')
    for path,digest in warm_manifest['source_sha256'].items():
        require(sha256(Path(path))==digest,'Warmup source changed: '+path)
    require(fingerprint_model(old['training']['model_name_or_path'])==old['policy_identity'],'Policy base changed.')
    checkpoint=SOURCE/'checkpoint/checkpoint-150'
    import torch
    from safetensors.torch import load_file
    original=load_file(str(checkpoint/'value_head.safetensors'))
    warmed=load_file(str(WARMUP/'candidate_value_head.safetensors'))
    require(set(original)==set(warmed)=={'v_head.summary.weight','v_head.summary.bias'},'Wrong candidate head keys.')
    require(all(original[k].shape==warmed[k].shape and torch.isfinite(warmed[k]).all() for k in original),'Invalid candidate head.')
    require(any(not torch.equal(original[k],warmed[k]) for k in original),'Candidate head unchanged.')
    source_data=Path(old['training']['dataset_dir'])
    manifest=verify_prepared(source_data,formal=True)
    history=rows(SOURCE/'answer_bridge.jsonl')
    metrics=rows(SOURCE/'metrics.jsonl')
    require([r['step'] for r in metrics]==list(range(1,len(metrics)+1)) and len(metrics)>=150,'Invalid source update history.')
    require(len(history)>=len(metrics)*4,'Missing source rewards.')
    # Exclude even the later unsaved updates and logged partial batches.
    excluded={r['question_id'] for r in history}
    selected=select_questions(read_json(source_data/'train.json'),excluded)
    splits=read_json(source_data/'splits.json')
    ids={r['question_id'] for r in selected}
    require(ids<=set(splits['train']) and not ids.intersection(splits['validation']+splits['test']),'Split leakage.')
    require(not DATA.exists(),'Paired data already prepared; inspect existing experiment.')
    DATA.mkdir()
    for name in ['validation.json','splits.json','dataset_info.json','protocol.json']:
        shutil.copy2(source_data/name,DATA/name)
    write_json(DATA/'train.json',selected)
    manifest=copy.deepcopy(manifest);manifest['counts']['train']=100
    manifest['files']['train.json']=sha256(DATA/'train.json')
    manifest['head_ablation']={'source':str(SOURCE),'excluded_logged_question_count':len(excluded),
                               'selection_seed':20261031,'selected_questions':100}
    write_json(DATA/'manifest.json',manifest)
    states=read_json(source_data/'bridge_states_manifest.json')
    states['prepared_manifest_sha256']=sha256(DATA/'manifest.json')
    write_json(DATA/'bridge_states_manifest.json',states)
    reward=copy.deepcopy(old['reward'])
    reward.update(coverage_mode='value_head_ablation25_v1',max_optimizer_updates=25,max_qwen_calls=132,
                  max_retry_attempts_total=32,transport_retry_limit=2,length_retry_max_tokens=4096,
                  states_manifest=str(DATA/'bridge_states_manifest.json'),
                  reward_id=old['reward']['reward_id']+'-paired-length4096-v1')
    require(reward['rm_device']=='cuda_nf4' and reward['qwen_max_tokens']==2048,'Unexpected fast reward profile.')
    files=[SOURCE/n for n in ['run.json','status.json','metrics.jsonl','answer_bridge.jsonl']]
    files += [checkpoint/n for n in ['adapter_config.json','adapter_model.safetensors','value_head.safetensors']]
    files += [WARMUP/n for n in ['report.json','manifest.json','candidate_value_head.safetensors']]
    files += [Path(__file__).resolve()]
    for variant in VARIANTS:
        init=JOB/('init_'+variant);init.mkdir()
        for name in ['adapter_config.json','adapter_model.safetensors']:
            shutil.copy2(checkpoint/name,init/name)
        shutil.copy2(checkpoint/'value_head.safetensors' if variant=='control' else WARMUP/'candidate_value_head.safetensors',init/'value_head.safetensors')
        files += list(init.iterdir())
        directory=ROOT/('runs/value-head150-online25-'+variant+'-v1')
        require(not directory.exists(),'Output run already exists.')
        directory.mkdir()
        plan=copy.deepcopy(old)
        plan.update(run_dir=str(directory),profile='train',reward=copy.deepcopy(reward),
                    experiment=str(JOB/'manifest.json'),reward_config='embedded_in_run_json',
                    continuation={'kind':'paired_head_initialization_fresh_optimizer','checkpoint':str(init),
                                  'source_run':str(SOURCE),'completed_updates':150,'optimizer_rng_sampler_restored':False})
        cfg=plan['training']
        cfg.update(dataset_dir=str(DATA),max_samples=100,max_steps=25,save_steps=5,
                   output_dir=str(directory/'checkpoint'),logging_dir=str(directory/'tensorboard'),
                   adapter_name_or_path=str(init),create_new_adapter=False)
        require(cfg['seed']==old['training']['seed'] and cfg['learning_rate']==5e-6,'Unexpected training baseline.')
        plan['data_manifest']=manifest
        write_json(directory/'run.json',plan)
        write_json(directory/'status.json',{'status':'prepared','training_completed':False})
        files.append(directory/'run.json')
    files += list(DATA.iterdir())
    provenance={str(p):sha256(p) for p in files if p.is_file()}
    report={'purpose':'paired_online_PPO_value_head_initialization_ablation','variants':list(VARIANTS),
        'source_checkpoint':str(checkpoint),'unique_new_training_questions':100,'optimizer_updates_each':25,
        'max_api_attempts_each':132,'max_api_attempts_total':264,'source_sha256':provenance,
        'question_ids':[r['question_id'] for r in selected],
        'only_between_arm_change':'initial value_head.safetensors; identical LoRA, data and hyperparameters',
        'both_arm_changes_vs_parent':'fresh optimizer/sampler, checkpoint every 5 steps, common 4096 truncation retry',
        'reference':'original merged SFT with PPO adapter disabled, same in both arms',
        'qwen_cache':'exact-message shared cache for identical requests; cache-hit timings are not latency comparisons',
        'no_accuracy_claim':'Online diagnostics only; no QA evaluation is run by this script.'}
    write_json(JOB/'manifest.json',report)
    validate_pair()
    return report


def validate_pair():
    from ppo_tools.data import verify_prepared
    manifest=read_json(JOB/'manifest.json')
    for path,digest in manifest['source_sha256'].items():
        require(sha256(Path(path))==digest,'Paired experiment source changed: '+path)
    plans=[read_json(ROOT/('runs/value-head150-online25-'+v+'-v1/run.json')) for v in VARIANTS]
    ignored={'output_dir','logging_dir','adapter_name_or_path'}
    require({k:v for k,v in plans[0]['training'].items() if k not in ignored}==
            {k:v for k,v in plans[1]['training'].items() if k not in ignored},'Training arms differ beyond initialization/output.')
    require(plans[0]['reward']==plans[1]['reward'],'Reward arms differ.')
    require(sha256(JOB/'init_control/adapter_model.safetensors')==sha256(JOB/'init_warmed/adapter_model.safetensors'),
            'Initial policy LoRA must be identical.')
    bridge=load_bridge()
    for plan in plans:
        data=verify_prepared(plan['training']['dataset_dir'],formal=True)
        bridge.validate_bridge(plan['reward'],data,'train',plan['training'])
    return plans


class CachedRevision:
    def __init__(self,client,directory):
        self.client=client;self.directory=directory
        self.cache=JOB/'qwen_cache';self.cache.mkdir(exist_ok=True)
        self.lock=threading.Lock()
    @property
    def calls(self):return self.client.calls
    def __call__(self,messages):
        spec=self.client.spec
        key=object_hash({'messages':messages,'model':spec['qwen_model'],'url':spec['qwen_url'],
            'temperature':0,'initial_cap':2048,'retry_cap':4096})
        path=self.cache/(key+'.json')
        if path.exists():
            value=read_json(path);require(value['request_sha256']==key,'Cache identity mismatch.')
            answer=value['answer'];hit=True
        else:
            answer=self.client(messages);hit=False
            require(isinstance(answer,str) and answer.strip(),'Empty Qwen answer.')
            temp=self.cache/(key+f'.{os.getpid()}.{threading.get_ident()}.tmp')
            write_json(temp,{'request_sha256':key,'answer':answer});temp.replace(path)
        with self.lock,(self.directory/'qwen_cache_usage.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'request_sha256':key,'cache_hit':hit})+'\n')
        return answer


def train_arm(variant):
    plans=validate_pair();plan=plans[VARIANTS.index(variant)]
    directory=Path(plan['run_dir'])
    require(read_json(directory/'status.json')['status']=='prepared','This arm has already started; inspect before retrying.')
    bridge=load_bridge()
    class CachedBridge(bridge.AnswerBridge):
        def __init__(self,spec,tokenizer,directory):
            super().__init__(spec,tokenizer,directory)
            self.revise=CachedRevision(self.revise,directory)
    # Hooks are local to this child process. Existing project files remain untouched.
    import ppo_tools.answer_bridge as original_bridge
    original_bridge.AnswerBridge=CachedBridge
    from ppo_tools import worker
    sys.argv=[sys.argv[0],'--run-dir',str(directory)]
    try:
        worker.main()
        reward_rows=rows(directory/'answer_bridge.jsonl');metrics=rows(directory/'metrics.jsonl')
        expected=read_json(JOB/'manifest.json')['question_ids']
        require(len(reward_rows)==100 and {r['question_id'] for r in reward_rows}==set(expected), 'Incomplete arm sample coverage.')
        require([r['step'] for r in metrics]==list(range(1,26)),'Incomplete arm updates.')
        require((directory/'checkpoint/value_head.safetensors').is_file(),'Final checkpoint missing.')
        write_json(directory/'paired_coverage.json',{'updates':25,'unique_questions':100,'complete':True})
    except Exception as exc:
        write_json(directory/'status.json',{'status':'failed','training_completed':False,
                                           'error_type':type(exc).__name__,'error':str(exc)})
        raise


def summarize():
    import statistics
    report={'purpose':'paired_online_training_diagnostics_not_QA_evaluation','arms':{}}
    sequences=[]
    for variant in VARIANTS:
        directory=ROOT/('runs/value-head150-online25-'+variant+'-v1')
        require(read_json(directory/'paired_coverage.json')['complete'],'Missing completion audit.')
        metrics=rows(directory/'metrics.jsonl');rewards=rows(directory/'answer_bridge.jsonl')
        sequences.append([r['question_id'] for r in rewards])
        stats={}
        for key in ['ppo/val/error','ppo/returns/var','ppo/val/var_explained','ppo/loss/value','objective/kl',
                    'reward_mean','invalid_format_fraction','end_to_end_update_seconds']:
            values=[r[key] for r in metrics if isinstance(r.get(key),(int,float))]
            if values:stats[key]={'mean':statistics.mean(values),'min':min(values),'max':max(values)}
        stats.update(updates=len(metrics),revisions=sum(r.get('qwen_called',False) for r in rewards),
                     stops=sum(r.get('stop_action',False) for r in rewards),
                     api_attempts=sum(r['event']=='request_started' for r in rows(directory/'qwen_requests.jsonl')) if (directory/'qwen_requests.jsonl').exists() else 0,
                     checkpoint=str(directory/'checkpoint'))
        report['arms'][variant]=stats
    require(sequences[0]==sequences[1],'Question order must match across the paired experiments.')
    report['question_order_identical']=True
    report['note']='After updates, critiques and returns may differ between arms. These MSEs are not errors on one identical fixed target set; final QA must be evaluated separately.'
    write_json(JOB/'report.json',report)
    write_json(JOB/'status.json',{'status':'completed','report':str(JOB/'report.json')})
    print(json.dumps(report,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--coordinator',action='store_true')
    parser.add_argument('--arm',choices=VARIANTS);args=parser.parse_args()
    if args.arm:train_arm(args.arm);return
    if args.coordinator:
        for variant in VARIANTS:
            check_idle()
            write_json(JOB/'status.json',{'status':'training','arm':variant,'max_steps':25})
            print('Starting arm:',variant,flush=True)
            with (JOB/(variant+'.log')).open('x',encoding='utf-8') as log:
                subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--arm',variant],cwd=ROOT,
                               stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('Completed arm:',variant,flush=True)
        summarize();return
    require(not JOB.exists(),'Paired experiment already exists. Do not launch twice.')
    check_idle();JOB.mkdir(parents=True,exist_ok=False)
    write_json(JOB/'status.json',{'status':'preparing'})
    print('Preparing matched data, checkpoint copies and source fingerprints...',flush=True)
    manifest=prepare()
    key=os.environ.get('SILICONFLOW_API_KEY')
    if not key:
        require(sys.stdin.isatty(),'Use an interactive terminal for hidden key entry.')
        key=getpass.getpass('SiliconFlow API Key (hidden; not saved): ').strip()
    require(bool(key),'Empty API key.')
    env=os.environ.copy();env.update(SILICONFLOW_API_KEY=key,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',TOKENIZERS_PARALLELISM='false')
    with (JOB/'console.log').open('x',encoding='utf-8') as log:
        process=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--coordinator'],cwd=ROOT,env=env,
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    info={'status':'started','pid':process.pid,'steps_each':25,'questions_each':100,'max_api_attempts_total':264,
          'log':str(JOB/'console.log'),'original_checkpoint_unchanged':True}
    write_json(JOB/'job.json',info);print(json.dumps(info,indent=2))


if __name__=='__main__':
    owns_job=('--coordinator' in sys.argv or '--arm' in sys.argv or not JOB.exists())
    try:main()
    except Exception as exc:
        if owns_job and JOB.exists():write_json(JOB/'status.json',{'status':'failed','error_type':type(exc).__name__,'error':str(exc)})
        raise
