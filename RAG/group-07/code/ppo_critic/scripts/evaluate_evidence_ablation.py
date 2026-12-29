"""User-operated paired 15-step ablation evaluation. Does not train or change weights."""
import argparse
import contextlib
import copy
import gc
import getpass
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import read_json,write_json,sha256,require
import ppo_tools.validation_compare as vc

OUT=ROOT/'runs/evidence-ablation15-validation64-v1'
JOB=ROOT/'artifacts/jobs/evidence-ablation15-validation64-v1'
CONTROL=ROOT/'runs/5090-evidence-ablation-v1-control-seed42-001'
NO_EVIDENCE=ROOT/'runs/5090-evidence-ablation-v1-no_evidence-seed42-15steps-001'
VARIANTS=('sft','control15','no_evidence15')
CHECKPOINTS={'control15':CONTROL/'checkpoint/checkpoint-15','no_evidence15':NO_EVIDENCE/'checkpoint'}


def paired_difference(rows):
    index={(r['variant'],r['question_id']):r for r in rows}
    require(len(index)==len(rows),'Duplicate answer rows.')
    ids=sorted(sid for v,sid in index if v=='control15' and ('no_evidence15',sid) in index)
    require(bool(ids),'No paired outcomes yet.')
    diff=[int(index[('no_evidence15',s)]['final_em'])-int(index[('control15',s)]['final_em']) for s in ids]
    rng=random.Random(20261029)
    boot=sorted(sum(rng.choice(diff) for _ in diff)/len(diff) for _ in range(5000))
    return {'paired_questions':len(ids),'em_delta_no_evidence_minus_control':sum(diff)/len(diff),
        'paired_wins':diff.count(1),'paired_losses':diff.count(-1),
        'paired_bootstrap_95_percent':[boot[125],boot[4874]],
        'note':'Exploratory development-set interval, not a final-test guarantee.'}


def configure_helpers():
    # Existing scorers are reused within this process. Their original default
    # directory arguments are explicitly overridden so old outputs stay untouched.
    original_critic,original_answers=vc.analyze_critics,vc.analyze_answers
    vc.EVAL_DIR=OUT;vc.VARIANTS=VARIANTS;vc.CHECKPOINTS=CHECKPOINTS
    vc.analyze_critics=lambda directory=OUT:original_critic(directory)
    def answers(directory=OUT):
        report=original_answers(directory)
        if report['complete']:
            report['primary_ablation_comparison']=paired_difference(vc.jsonlines(directory/'answers.jsonl'))
        write_json(directory/'answer_report.json',report)
        return report
    vc.analyze_answers=answers


def verify_sources():
    prompts,_=vc.verify_data()
    left,right=read_json(CONTROL/'run.json'),read_json(NO_EVIDENCE/'run.json')
    require(read_json(NO_EVIDENCE/'status.json')['training_completed'] is True,'No-evidence training is not complete.')
    for directory in [CONTROL,NO_EVIDENCE]:
        steps=[r['step'] for r in vc.jsonlines(directory/'metrics.jsonl')]
        require(steps==list(range(1,16)),'Expected exactly 15 completed updates for each source.')
    ignored={'max_steps','output_dir','logging_dir'}
    require({k:v for k,v in left['training'].items() if k not in ignored}==
            {k:v for k,v in right['training'].items() if k not in ignored},'Training settings are not matched.')
    require(left['training']['lr_scheduler_type']=='constant','Different step budgets require a constant LR schedule.')
    require(left['training']['create_new_adapter'] and right['training']['create_new_adapter'] and
            not left.get('continuation') and not right.get('continuation'),'Sources must be fresh uninterrupted adapters.')
    ids=[]
    for directory in [CONTROL,NO_EVIDENCE]:
        ids.append([r['question_id'] for r in vc.jsonlines(directory/'answer_bridge.jsonl')[:60]])
    require(len(ids[0])==len(ids[1])==60 and ids[0]==ids[1],'The 60 updated training inputs do not match in order.')
    reward=copy.deepcopy(left['reward']);reward['enabled']['evidence_support']=False
    ignored_reward={'reward_id','max_optimizer_updates','max_qwen_calls'}
    require({k:v for k,v in reward.items() if k not in ignored_reward}==
            {k:v for k,v in right['reward'].items() if k not in ignored_reward},'Other reward settings differ.')
    require(left['reward']['enabled']['evidence_support'] is True and
            right['reward']['enabled']['evidence_support'] is False,'Wrong evidence ablation labels.')
    require(left['policy_identity']==right['policy_identity'],'Different SFT backbones.')
    from ppo_tools.contracts import fingerprint_model
    require(fingerprint_model(left['training']['model_name_or_path'])==left['policy_identity'],'SFT base files changed.')
    import torch
    from safetensors.torch import load_file
    hashes={}
    for variant,path in CHECKPOINTS.items():
        hashes[variant]={name:sha256(path/name) for name in ['adapter_config.json','adapter_model.safetensors','value_head.safetensors']}
        config=read_json(path/'adapter_config.json')
        require(Path(config['base_model_name_or_path']).resolve()==Path(left['training']['model_name_or_path']).resolve(),'Adapter base mismatch.')
        for name in ['adapter_model.safetensors','value_head.safetensors']:
            tensors=load_file(str(path/name))
            require(bool(tensors) and all(torch.isfinite(t).all().item() for t in tensors.values()),'Nonfinite checkpoint tensors.')
    identity={'source_runs':{str(p.relative_to(ROOT)):sha256(p/'run.json') for p in [CONTROL,NO_EVIDENCE]},
        'data_manifest_sha256':sha256(vc.DATA_DIR/'manifest.json'),'policy_identity':left['policy_identity'],
        'checkpoint_hashes':hashes,'variants':list(VARIANTS),'matched_training_questions':60,
        'generation':{'do_sample':False,'max_new_tokens':256,'batch_size':1,'precision':'NF4 base / FP32 LoRA'},
        'purpose':'single-revision development evaluation; primary comparison no_evidence15 vs control15'}
    return prompts,left,identity


def generate_critics(prompts,source,identity):
    import torch
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_model,load_tokenizer
    from llamafactory.data import get_template_and_fix_tokenizer
    from ppo_tools.worker import register_native_template
    require(not OUT.exists(),'Evaluation directory exists; inspect it before rerunning.')
    OUT.mkdir();write_json(OUT/'manifest.json',identity)
    register_native_template()
    cfg=copy.deepcopy(source['training'])
    cfg.update(adapter_name_or_path=str(CHECKPOINTS['control15']),create_new_adapter=False,
               output_dir=str(OUT/'unused'),logging_dir=str(OUT/'unused_logs'),report_to=[])
    ma,da,_,fa,_=get_train_args(cfg)
    tokenizer=load_tokenizer(ma)['tokenizer'];get_template_and_fix_tokenizer(tokenizer,da)
    model=load_model(tokenizer,ma,fa,is_trainable=True,add_valuehead=False)
    require(model.is_loaded_in_4bit,'NF4 was not loaded.')
    for name,p in model.named_parameters():
        if 'lora_' in name:p.data=p.data.float()
    tokens=[]
    for r in prompts:
        ids=tokenizer.apply_chat_template([{'role':'system','content':r['system']},
            {'role':'user','content':r['instruction']}],tokenize=True,add_generation_prompt=True)
        require(len(ids)+256<=4096,'Input exceeds context budget; no truncation allowed.')
        tokens.append(ids)
    eos=list(set([tokenizer.eos_token_id]+tokenizer.additional_special_tokens_ids))
    count=0
    for variant in VARIANTS:
        if variant!='sft':
            expected=load_file(str(CHECKPOINTS[variant]/'adapter_model.safetensors'))
            set_peft_model_state_dict(model,expected,adapter_name='default')
            actual=get_peft_model_state_dict(model,adapter_name='default')
            require(set(actual)==set(expected) and all(torch.equal(t.float(),actual[k].detach().cpu().float())
                for k,t in expected.items()),'LoRA tensor reload mismatch.')
            write_json(OUT/(variant+'_loading.json'),{'exact_tensor_match':True,'tensors':len(expected)})
        model.set_adapter('default');model.eval()
        context=model.disable_adapter() if variant=='sft' else contextlib.nullcontext()
        with context,torch.inference_mode():
            for row,ids in zip(prompts,tokens):
                q=torch.tensor([ids],device='cuda');torch.cuda.synchronize();t=time.monotonic()
                output=model.generate(input_ids=q,attention_mask=torch.ones_like(q),do_sample=False,
                    temperature=None,top_p=None,top_k=None,max_new_tokens=256,use_cache=True,
                    eos_token_id=eos,pad_token_id=tokenizer.pad_token_id)
                torch.cuda.synchronize();response=output[0,len(ids):].tolist()
                vc.append(OUT/'critiques.jsonl',{'variant':variant,'question_id':row['question_id'],
                    'critique':tokenizer.decode(response,skip_special_tokens=True).strip(),
                    'response_tokens':len(response),'generation_seconds':time.monotonic()-t,
                    'hit_token_limit':len(response)>=256 and response[-1] not in eos})
                count+=1;write_json(JOB/'status.json',{'status':'generating_critics','completed':count,'total':192})
                print(f'Critic comparison: {count}/192 ({variant})',flush=True)
    del model
    gc.collect();torch.cuda.empty_cache()
    report=vc.analyze_critics()
    require(report['complete'],'Incomplete critic generation.')
    print(json.dumps(report,indent=2),flush=True)


def answer_stage():
    # Cache keys include exact messages/model/settings. Sharing previous matching
    # requests reduces cost, but these timings are not independent system latency.
    old=ROOT/'runs/validation-compare64-v1'
    cached=[]
    expected={'qwen_model':'Qwen/Qwen2.5-7B-Instruct','qwen_url':'https://api.siliconflow.cn/v1/chat/completions',
        'qwen_token_env':'SILICONFLOW_API_KEY','qwen_max_tokens':512,'qwen_timeout_seconds':300,'max_qwen_calls':192}
    if (old/'answer_manifest.json').exists() and read_json(old/'answer_manifest.json')['spec']==expected:
        destination=OUT/'qwen_cache';destination.mkdir(exist_ok=True)
        for p in (old/'qwen_cache').glob('*.json'):
            entry=read_json(p)
            require(entry['request_sha256']==p.stem and isinstance(entry['answer'],str) and entry['answer'].strip(),'Invalid old response cache.')
            if not (destination/p.name).exists():
                shutil.copy2(p,destination/p.name);cached.append({'file':p.name,'sha256':sha256(p)})
    write_json(OUT/'cache_reuse.json',{'source':str(old),'copied':cached})
    print(f'Qwen stage; imported {len(cached)} exact-request cache files.',flush=True)
    import compare_validation_answers
    write_json(JOB/'status.json',{'status':'answer_comparison','max_new_api_attempts':192})
    compare_validation_answers.main()
    report=read_json(OUT/'answer_report.json')
    require(report['complete'],'Incomplete answer comparison.')
    write_json(JOB/'status.json',{'status':'completed','report':str(OUT/'answer_report.json')})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');parser.add_argument('--report',action='store_true')
    args=parser.parse_args();configure_helpers()
    if args.report:
        print((OUT/'answer_report.json').read_text());return
    if args.worker:
        prompts,source,identity=verify_sources()
        require(identity==read_json(JOB/'source_manifest.json'),'Sources changed after launch.')
        generate_critics(prompts,source,identity)
        answer_stage();return
    require(not JOB.exists() and not OUT.exists(),'Evaluation already exists; do not launch twice.')
    print('Checking both 15-step checkpoints, matched inputs and model fingerprints...',flush=True)
    _,_,identity=verify_sources()
    require(sys.stdin.isatty(),'Use an interactive terminal for hidden key entry.')
    key=getpass.getpass('SiliconFlow API Key (hidden; not saved): ').strip();require(bool(key),'Empty API key.')
    JOB.mkdir(parents=True,exist_ok=False);write_json(JOB/'source_manifest.json',identity)
    env={**os.environ,'SILICONFLOW_API_KEY':key,'OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','TOKENIZERS_PARALLELISM':'false'}
    log=JOB/'console.log'
    with log.open('x') as f:
        child=subprocess.Popen([sys.executable,'-u',__file__,'--worker'],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    result={'status':'started','pid':child.pid,'variants':list(VARIANTS),'questions':64,
        'max_new_qwen_attempts':192,'run_dir':str(OUT),'log':str(log)}
    write_json(JOB/'job.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        if '--worker' in sys.argv and JOB.exists():
            write_json(JOB/'status.json',{'status':'failed','error_type':type(exc).__name__,'error':str(exc)})
        raise
