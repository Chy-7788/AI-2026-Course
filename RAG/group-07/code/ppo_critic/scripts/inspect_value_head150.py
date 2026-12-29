"""Inspect saved value-head updates and raw PPO diagnostics; never trains or calls an API."""
import argparse
import copy
import importlib.metadata
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import read_json,write_json,require,sha256

RUN=ROOT/'runs/5090-full5453-fast-nf4-seed42-001'
OUTPUT=ROOT/'artifacts/value-head150-inspection.json'


def summary(values):
    values=[v for v in values if type(v) in (int,float) and math.isfinite(v)]
    return {'n':len(values),'mean':statistics.mean(values),'median':statistics.median(values),
            'min':min(values),'max':max(values)} if values else {'n':0}


def inspect_metrics(metrics):
    require([r['step'] for r in metrics]==list(range(1,151)), 'Expected first 150 consecutive successful updates.')
    keys=['ppo/val/error','ppo/returns/var','ppo/returns/mean','ppo/val/vpred',
          'ppo/val/mean','ppo/val/var','ppo/val/var_explained','ppo/loss/value','ppo/learning_rate']
    bands=[]
    for a,b in [(0,50),(50,100),(100,150)]:
        bands.append({'steps':[a+1,b],**{k:summary([r.get(k) for r in metrics[a:b]]) for k in keys}})
    checks=[];zero_variance=[];missing=[]
    for r in metrics:
        mse,var,ev=[r.get(k) for k in ['ppo/val/error','ppo/returns/var','ppo/val/var_explained']]
        if not all(type(v) in (int,float) and math.isfinite(v) for v in [mse,var,ev]):
            missing.append(r['step']);continue
        if var<=0:zero_variance.append(r['step']);continue
        expected=1-mse/var
        checks.append({'step':r['step'],'logged':ev,'recomputed':expected,
                       'matches':math.isclose(ev,expected,rel_tol=1e-4,abs_tol=1e-4)})
    return {'bands':bands,'formula_checked_steps':len(checks),
            'formula_mismatches':[r for r in checks if not r['matches']],
            'missing_or_nonfinite_steps':missing,'nonpositive_return_variance_steps':zero_variance,
            'note':'Each per-step statistic is aggregated by TRL. These summaries cannot reconstruct token-level predictions or prove warmup will improve QA.'}


def saved_heads(plan):
    import torch
    from safetensors.torch import load_file
    checkpoints=sorted((RUN/'checkpoint').glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    checkpoints=[p for p in checkpoints if int(p.name.split('-')[-1])<=150]
    require(checkpoints and checkpoints[-1].name=='checkpoint-150','Missing checkpoint 150.')
    output=[];previous=None;previous_step=None
    for checkpoint in checkpoints:
        path=checkpoint/'value_head.safetensors'
        tensors=load_file(str(path),device='cpu')
        require(set(tensors)=={'v_head.summary.weight','v_head.summary.bias'},'Unexpected value-head structure.')
        item={'step':int(checkpoint.name.split('-')[-1]),'sha256':sha256(path),'parameters':{}}
        for name,tensor in tensors.items():
            value=tensor.double()
            require(torch.isfinite(value).all().item(),'Nonfinite saved value-head parameters.')
            record={'shape':list(tensor.shape),'dtype':str(tensor.dtype),'l2_norm':value.norm().item(),
                    'mean':value.mean().item(),'max_abs':value.abs().max().item()}
            if previous is not None:
                require(previous[name].shape==tensor.shape,'Value-head shape changed.')
                delta=value-previous[name].double()
                norm=previous[name].double().norm().item()
                record.update(changed_elements=int((delta!=0).sum().item()),delta_l2=delta.norm().item(),
                              delta_max_abs=delta.abs().max().item(),
                              relative_delta_l2=delta.norm().item()/norm if norm else None)
            item['parameters'][name]=record
        item['compared_with_step']=previous_step
        item['optimizer_state_file_present']=(checkpoint/'optimizer.pt').exists()
        output.append(item);previous=tensors;previous_step=item['step']
    base=Path(plan['training']['model_name_or_path'])
    return {'checkpoints':output,'base_value_head_files':[n for n in ['value_head.safetensors','value_head.bin'] if (base/n).exists()],
            'initial_head_snapshot_available':False,
            'note':'Checkpoint deltas show saved parameter changes. Without the original step-0 snapshot, exact initial values are not reconstructed.'}


def runtime_optimizer_check(plan):
    """Reconstruct the real pinned loader/optimizer at step 150; no forward/backward/step."""
    result=subprocess.run(['nvidia-smi','--query-compute-apps=used_gpu_memory','--format=csv,noheader,nounits'],
                          check=True,capture_output=True,text=True)
    require(all(s.strip().isdigit() and int(s.strip())<1024 for s in result.stdout.splitlines()),
            'GPU is busy; inspection has not stopped any process.')
    import torch
    import llamafactory
    require(Path(llamafactory.__file__).resolve().is_relative_to(ROOT/'vendor/LLaMA-Factory'),'Unexpected LLaMA-Factory import.')
    versions={name:importlib.metadata.version(name) for name in ['torch','transformers','trl','peft','bitsandbytes']}
    require(versions['trl']=='0.9.6' and versions['transformers']=='4.50.3' and versions['peft']=='0.15.1','Unexpected training stack.')
    from ppo_tools.worker import register_native_template
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_model,load_tokenizer
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.train.ppo.trainer import CustomPPOTrainer
    from safetensors.torch import load_file
    checkpoint=RUN/'checkpoint/checkpoint-150'
    register_native_template()
    cfg=copy.deepcopy(plan['training'])
    cfg.update(adapter_name_or_path=str(checkpoint),create_new_adapter=False,report_to=[],plot_loss=False)
    ma,da,ta,fa,_=get_train_args(cfg)
    tokenizer=load_tokenizer(ma)['tokenizer'];get_template_and_fix_tokenizer(tokenizer,da)
    model=load_model(tokenizer,ma,fa,is_trainable=True,add_valuehead=True)
    require(getattr(model.pretrained_model,'is_loaded_in_4bit',False),'Policy was not loaded in 4-bit.')
    # Only the optimizer factory is invoked, not Trainer initialization, data loading, or the reward bridge.
    factory=object.__new__(CustomPPOTrainer)
    optimizer=CustomPPOTrainer.create_optimizer(factory,model,ta,fa)
    groups={id(p):(i,g) for i,g in enumerate(optimizer.param_groups) for p in g['params']}
    expected=load_file(str(checkpoint/'value_head.safetensors'),device='cpu')
    heads=[];lora_lrs=set()
    for name,param in model.named_parameters():
        if 'lora_' in name and id(param) in groups:lora_lrs.add(float(groups[id(param)][1]['lr']))
        if name.startswith('v_head.'):
            location=groups.get(id(param))
            heads.append({'name':name,'requires_grad':param.requires_grad,'in_optimizer':location is not None,
                          'lr':float(location[1]['lr']) if location else None,
                          'weight_decay':float(location[1].get('weight_decay',0)) if location else None,
                          'dtype':str(param.dtype),'device':str(param.device),
                          'exact_checkpoint_match':name in expected and torch.equal(param.detach().cpu().float(),expected[name].float())})
    require(len(heads)==2 and all(h['exact_checkpoint_match'] for h in heads),'Value-head reload mismatch.')
    return {'versions':versions,'heads':heads,'lora_learning_rates':sorted(lora_lrs),
            'all_head_parameters_trainable_and_in_optimizer':all(h['requires_grad'] and h['in_optimizer'] for h in heads),
            'forward_calls':0,'backward_calls':0,'optimizer_steps':0,'api_calls':0,
            'note':'Reconstructed optimizer membership, not recovery of historical optimizer moments. No weights saved.'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--runtime',action='store_true');args=parser.parse_args()
    plan=read_json(RUN/'run.json')
    metrics=[json.loads(s) for s in (RUN/'metrics.jsonl').read_text().splitlines() if s.strip()][:150]
    report={'status':'running','purpose':'value_head_diagnosis_only','run_json_sha256':sha256(RUN/'run.json'),
            'metrics':inspect_metrics(metrics),'saved_heads':saved_heads(plan),
            'configured_policy_lr':plan['training']['learning_rate'],'runtime_requested':args.runtime}
    write_json(OUTPUT,report)
    if args.runtime:
        print('Loading only critic checkpoint 150 to inspect optimizer membership; no training or API calls.',flush=True)
        try:report['runtime']=runtime_optimizer_check(plan)
        except Exception as exc:
            report.update(status='runtime_check_failed',error_type=type(exc).__name__,error=str(exc))
            write_json(OUTPUT,report);raise
    report['status']='inspection_completed'
    write_json(OUTPUT,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('Report saved:',OUTPUT)


if __name__=='__main__':main()
