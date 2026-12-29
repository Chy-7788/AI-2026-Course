"""Offline regression of recorded terminal rewards using fixed critic features.

Historical text is re-encoded. Every response decision uses the recorded terminal
reward as the regression target, with gamma=1. The objective is an off-policy
terminal-reward proxy; historical PPO return, KL and GAE terms are separate.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import read_json,write_json,require,sha256
RUN=ROOT/'runs/5090-full5453-fast-nf4-seed42-001'
OUT=ROOT/'artifacts/value-head150-warmup-v1'
SEED=20261030


def jsonlines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def split_ids(ids):
    require(len(ids)==len(set(ids)) and len(ids)>=160,'Need at least 160 unique training questions.')
    chosen=random.Random(SEED).sample(sorted(ids),160)
    return {'fit':chosen[:96],'dev':chosen[96:128],'heldout':chosen[128:]}


def decision(original,constant,candidate,selected_epoch):
    reference=min(original,constant)
    return {'relative_improvement_required':0.10,
            'passes_predeclared_probe_gate':bool(selected_epoch>0 and reference>0 and candidate<=0.9*reference),
            'meaning':'Only eligibility for a subsequent short online PPO comparison; not proof of higher QA Accuracy.'}


def check_idle():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=used_gpu_memory','--format=csv,noheader,nounits'],
                          check=True,capture_output=True,text=True)
    require(all(s.strip().isdigit() and int(s.strip())<1024 for s in result.stdout.splitlines()),
            'GPU is busy. No existing process was stopped.')


def prepare():
    plan=read_json(RUN/'run.json')
    metrics=jsonlines(RUN/'metrics.jsonl')[:150]
    require([r['step'] for r in metrics]==list(range(1,151)),'Missing completed updates.')
    rewards=jsonlines(RUN/'answer_bridge.jsonl')[:600]
    rollouts=jsonlines(RUN/'rollouts.jsonl')[:600]
    require(len(rewards)==len(rollouts)==600,'Missing training trajectories.')
    require(all(r['step']==i//4+1 and r['critique']==rewards[i]['critique']
                and abs(r['reward']-rewards[i]['total'])<1e-5 for i,r in enumerate(rollouts)),
            'Reward/update alignment failed.')
    require(all(math.isfinite(r['total']) for r in rewards),'Nonfinite rewards.')
    index={r['question_id']:(r,rollouts[i]) for i,r in enumerate(rewards)}
    require(len(index)==600,'This experiment expects the observed 600 unique questions.')
    split=split_ids(list(index))
    pools=read_json(Path(plan['training']['dataset_dir'])/'splits.json')
    chosen=set(sum(split.values(),[]))
    require(chosen<=set(pools['train']) and not chosen.intersection(pools['validation']+pools['test']),
            'Non-training question in warmup experiment.')
    states={r['question_id']:r for r in read_json(ROOT/plan['reward']['states'])}
    require(chosen<=set(states) and all(states[q]['split']=='train' for q in chosen),'Missing train states.')
    checkpoint=RUN/'checkpoint/checkpoint-150'
    source_files=[RUN/n for n in ['run.json','metrics.jsonl','answer_bridge.jsonl','rollouts.jsonl']]
    source_files += [checkpoint/n for n in ['adapter_model.safetensors','adapter_config.json','value_head.safetensors']]
    source_files += [ROOT/plan['reward']['states'],Path(plan['training']['dataset_dir'])/'splits.json',Path(__file__)]
    provenance={str(p):sha256(p) for p in source_files}
    return plan,index,states,split,provenance


def extract_features(plan,index,states,split):
    import torch
    from safetensors.torch import load_file,save_file
    from peft import get_peft_model_state_dict
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_model,load_tokenizer
    from llamafactory.data import get_template_and_fix_tokenizer
    from ppo_tools.worker import register_native_template
    checkpoint=RUN/'checkpoint/checkpoint-150'
    register_native_template()
    cfg=copy.deepcopy(plan['training'])
    cfg.update(adapter_name_or_path=str(checkpoint),create_new_adapter=False,report_to=[],plot_loss=False)
    ma,da,_,fa,_=get_train_args(cfg)
    tokenizer=load_tokenizer(ma)['tokenizer'];get_template_and_fix_tokenizer(tokenizer,da)
    model=load_model(tokenizer,ma,fa,is_trainable=True,add_valuehead=True)
    require(getattr(model.pretrained_model,'is_loaded_in_4bit',False),'Expected NF4 policy.')
    expected=load_file(str(checkpoint/'adapter_model.safetensors'))
    actual=get_peft_model_state_dict(model.pretrained_model)
    require(set(actual)==set(expected) and all(torch.equal(actual[k].detach().cpu().float(),v.float()) for k,v in expected.items()),'LoRA reload mismatch.')
    head=load_file(str(checkpoint/'value_head.safetensors'))
    require(all(torch.equal(v.detach().cpu().float(),head['v_head.'+k].float()) for k,v in model.v_head.state_dict().items()),'Value-head reload mismatch.')
    model.requires_grad_(False);model.eval()
    require(not any(p.requires_grad for p in model.parameters()),'Policy must be fully frozen.')
    backbone=model.pretrained_model.get_base_model().model
    features={};metadata=[];start=time.monotonic()
    ordered=sum(split.values(),[])
    for i,sid in enumerate(ordered):
        state=states[sid];record,rollout=index[sid]
        prompt=tokenizer.apply_chat_template([{'role':'system','content':state['system']},
            {'role':'user','content':state['instruction']}],tokenize=True,add_generation_prompt=True)
        require(hashlib.sha256(json.dumps(prompt).encode()).hexdigest()==rollout['query_tokens_sha256'],
                'Native query does not match logged training query.')
        # Original response token IDs were not logged. This is explicitly a text replay.
        response=tokenizer.encode(record['critique'],add_special_tokens=False)+[tokenizer.eos_token_id]
        require(len(prompt)+len(response)<=cfg['cutoff_len'],'No context truncation allowed.')
        inputs=torch.tensor([prompt+response],dtype=torch.long,device='cuda')
        with torch.inference_mode():
            hidden=backbone(input_ids=inputs,attention_mask=torch.ones_like(inputs),return_dict=True,use_cache=False).last_hidden_state
            # V(s_t) is at the prefix immediately BEFORE response token t.
            feature=hidden[0,len(prompt)-1:len(prompt)+len(response)-1].detach().cpu().contiguous()
        require(len(feature)==len(response) and torch.isfinite(feature).all().item(),'Invalid feature alignment.')
        features[sid]=feature
        metadata.append({'question_id':sid,'response_tokens':len(response),'terminal_reward':record['total'],
                         'response_reencoded':True,'eos_appended':True})
        del inputs,hidden
        if (i+1)%8==0:
            write_json(OUT/'status.json',{'status':'extracting_frozen_features','completed':i+1,'total':160})
            print(f'Frozen feature extraction: {i+1}/160; elapsed {time.monotonic()-start:.0f}s',flush=True)
    del model,backbone,actual,expected
    gc.collect();torch.cuda.empty_cache()
    save_file(features,str(OUT/'frozen_features.safetensors'))
    write_json(OUT/'feature_metadata.json',metadata)
    return features,head


def fit_heads(features,head,index,split):
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(8)
    # Clone outside inference_mode so autograd may save inputs for head gradients.
    features={k:v.float().clone() for k,v in features.items()}
    targets={k:float(index[k][0]['total']) for k in features}
    # One question has equal weight regardless of critique length.
    constant=statistics.mean(targets[q] for q in split['fit'])
    def make_head():
        layer=torch.nn.Linear(head['v_head.summary.weight'].shape[1],1)
        layer.load_state_dict({'weight':head['v_head.summary.weight'].float(),'bias':head['v_head.summary.bias'].float()})
        return layer
    def evaluate(layer,ids):
        with torch.no_grad():
            errors=[float((layer(features[q]).squeeze(-1)-targets[q]).square().mean()) for q in ids]
        return statistics.mean(errors),errors
    original=make_head()
    initial_dev=evaluate(original,split['dev'])[0]
    best={'lr':None,'epoch':0,'dev_mse':initial_dev,'state':copy.deepcopy(original.state_dict())}
    history=[]
    for lr in [1e-4,5e-4]:
        model=make_head()
        optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.0)
        rng=random.Random(SEED)
        for epoch in range(1,21):
            order=list(split['fit']);rng.shuffle(order)
            for start in range(0,len(order),8):
                optimizer.zero_grad(set_to_none=True)
                loss=torch.stack([(model(features[q]).squeeze(-1)-targets[q]).square().mean()
                                  for q in order[start:start+8]]).mean()
                require(torch.isfinite(loss).item(),'Nonfinite head regression loss.')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            fit_mse=evaluate(model,split['fit'])[0];dev_mse=evaluate(model,split['dev'])[0]
            history.append({'lr':lr,'epoch':epoch,'fit_mse':fit_mse,'dev_mse':dev_mse})
            if dev_mse<best['dev_mse']:
                best={'lr':lr,'epoch':epoch,'dev_mse':dev_mse,'state':copy.deepcopy(model.state_dict())}
            write_json(OUT/'status.json',{'status':'fitting_value_head','lr':lr,'epoch':epoch,'epochs_per_lr':20})
            print(f'Head lr={lr:g} epoch={epoch}/20 fit MSE={fit_mse:.4f} dev MSE={dev_mse:.4f}',flush=True)
    selected=make_head();selected.load_state_dict(best.pop('state'))
    # Select settings on the development split, then evaluate on held-out data.
    result={}
    for name,ids in split.items():
        original_mse,old_errors=evaluate(original,ids)
        candidate_mse,new_errors=evaluate(selected,ids)
        constant_mse=statistics.mean((constant-targets[q])**2 for q in ids)
        result[name]={'n':len(ids),'original_mse':original_mse,'constant_mse':constant_mse,'candidate_mse':candidate_mse}
        if name=='heldout':
            write_json(OUT/'heldout_per_question.json',[{'question_id':q,'original_mse':a,'candidate_mse':b}
                       for q,a,b in zip(ids,old_errors,new_errors)])
    save_file({'v_head.summary.'+k:v.detach().contiguous() for k,v in selected.state_dict().items()},
              str(OUT/'candidate_value_head.safetensors'))
    write_json(OUT/'fitting_history.json',history)
    h=result['heldout']
    return {'selected_on_dev':best,'constant_prediction_fit_only':constant,'metrics':result,
            'decision':decision(h['original_mse'],h['constant_mse'],h['candidate_mse'],best['epoch']),
            'candidate_is_not_installed':True,'policy_optimizer_steps':0,'qwen_calls':0}


def worker():
    import torch
    require(torch.__version__.split('+')[0]=='2.8.0','Use the pinned environment.')
    plan,index,states,split,provenance=prepare()
    manifest=read_json(OUT/'manifest.json')
    require(manifest['source_sha256']==provenance and manifest['split_question_ids']==split,'Sources changed after launch.')
    features,head=extract_features(plan,index,states,split)
    report=fit_heads(features,head,index,split)
    require(all(sha256(Path(p))==digest for p,digest in provenance.items()),'Source files changed during inspection.')
    report.update(status='completed',purpose=manifest['purpose'],target_definition=manifest['target_definition'],
                  original_checkpoint_unchanged=True,
                  limitation='Historical off-policy rewards and re-encoded text. No original GAE/KL returns recovered. A lower proxy MSE does not establish better online value estimates or QA Accuracy.')
    write_json(OUT/'report.json',report);write_json(OUT/'status.json',{'status':'completed','report':str(OUT/'report.json')})
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');args=parser.parse_args()
    if args.worker:
        try:worker()
        except Exception as exc:
            write_json(OUT/'status.json',{'status':'failed','error_type':type(exc).__name__,'error':str(exc)});raise
        return
    require(not OUT.exists(),'Experiment directory exists. Inspect it instead of launching twice.')
    check_idle()
    plan,index,states,split,provenance=prepare()
    OUT.mkdir(parents=True,exist_ok=False)
    write_json(OUT/'manifest.json',{'purpose':'offline_value_head_terminal_return_regression_probe',
        'seed':SEED,'source_sha256':provenance,'split_question_ids':split,'source_training_questions':600,
        'sample_selection':'160 sampled from sorted 600 training IDs without reading rewards or labels',
        'target_definition':{'terminal_reward':'historical recorded total reward','gamma':1.0,'KL_shaping':False,
                             'GAE':False,'per_token_target':'same recorded terminal reward at each response-prefix state',
                             'loss_weighting':'equal question weight, mean over its response tokens'},
        'lr_candidates':[1e-4,5e-4],'epochs_per_candidate':20,'head_weight_decay':0.0,
        'fit_questions':96,'dev_questions':32,'heldout_questions':32,
        'selection':'lowest dev MSE, including unchanged original head as epoch 0',
        'gate':'heldout MSE at least 10% below BOTH original head and fit-mean constant; heuristic probe gate, not a significance test'})
    write_json(OUT/'status.json',{'status':'starting'})
    env=os.environ.copy();env.pop('SILICONFLOW_API_KEY',None)
    env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    with (OUT/'console.log').open('x',encoding='utf-8') as log:
        process=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker'],cwd=ROOT,env=env,
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    info={'status':'started','pid':process.pid,'log':str(OUT/'console.log'),'api_calls':0,'questions':160,
          'note':'Offline proxy regression only. Checkpoint-150 is not replaced.'}
    write_json(OUT/'job.json',info);print(json.dumps(info,indent=2))


if __name__=='__main__':main()
