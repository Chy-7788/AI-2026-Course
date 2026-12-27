"""A bounded two-TRAIN spatial-conditioning SFT experiment.

Inspection is CPU only. Extraction, zero-update preflight, training and final
sampling are separate explicit invocations. No failed student is a parent.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from course.bcanvas_motion_v1.common import ROOT, binding, read_bound, require, save_new
from course.clfa_direction_sft_v1 import branch_probe001 as branch
from course.clfa_direction_sft_v1 import same_state_condition_probe003 as previous
from . import prepare

NS = ROOT / 'outputs/course/clfa_direction_sft_v1'
SCHEMA = 'LPspatial_condition006_SFT_plan_v1'
TERMINAL = 'LPspatial_condition006_SFT_terminal_v1'
CHECKPOINT = 'LPspatial_condition006_SFT_checkpoint_v1'
INPUT = dict(path=str(NS/'LP66_same_state_probe003_plan002/plan.json'),
    sha256='8d3b1dfcba06e024fa914d0b0fd5d0d07dcb736a13542f2ea11414e9fb062a63')
RECIPE = dict(seed=20261030, microsteps=512, accumulation=2, updates=256,
    spatial_learning_rate=1e-4, LoRA_learning_rate=1e-5, weight_decay=0.,
    betas=[.9,.999], eps=1e-8, gradient_clip_norm=1., precision='FP32',
    loss='epsilon_MSE + 0.1*same_state_raw_G0_prediction_MSE',
    checkpoint_updates=[128,256], failed_parent=False, frozen_motion_extractor=True,
    auxiliary_pair_loss=False, decoded_loss=False, automatic_extension=False)


def derive(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8],'big') & 0x7fffffffffffffff


def checked_motion(manifest_ref, terminal_ref):
    prepare.validate_manifest(manifest_ref,terminal_ref)
    manifest = read_bound(branch.checked(manifest_ref))
    terminal = read_bound(branch.checked(terminal_ref))
    require(manifest['schema']=='LPspatial_condition006_actual_manifest_v1'
        and terminal['schema']==prepare.TERMINAL and terminal['completed'] is True
        and terminal['frozen_unchanged'] is True and terminal['M_forwards']==3
        and terminal['stitching_forwards']==2 and terminal['training_updates']==0,
        'Genuine completed frozen three-M/two-stitch extraction required')
    require([r['candidate_id'] for r in manifest['records']]==list(branch.FIXED_IDS),
        'Exactly two original TRAIN conditions in frozen order required')
    # The extraction manifest uses project-relative bindings for portability.
    manifest_binding = prepare.binding(manifest_ref['path'])
    require(terminal.get('manifest')==manifest_binding, 'Final extraction terminal must seal this manifest')
    require(prepare.read(manifest['extraction_terminal'])['completed'] is True,
        'Extraction stage must have genuinely completed before manifest creation')
    for row in manifest['records']:
        prepare.checked(row['condition'])
    return manifest


def expected_plan(manifest_ref, terminal_ref):
    import torch
    original = read_bound(INPUT)
    manifest = checked_motion(manifest_ref, terminal_ref)
    require(original['source_order']==list(branch.FIXED_IDS), 'Original two-TRAIN order changed')
    code_names = ['course/clfa_direction_sft_v1/lp_spatial_condition006/'+p
        for p in ('__init__.py','prepare.py','adapter.py','runtime.py','experiment.py')]
    code_names += ['course/clfa_direction_sft_v1/runtime.py','course/diffusion_sft_v1/lora.py',
        'course/ab_condition_v1/train_preflight.py','course/diffusion_sft_v1/resource.py',
        'third_party/Face-Anonymization/ldm/models/diffusion/ddim.py']
    schedule=[]
    for micro in range(1,513):
        t_seed=derive('LPspatial006',RECIPE['seed'],micro,'t')
        t=int(torch.randint(0,1000,(1,),generator=torch.Generator().manual_seed(t_seed)))
        schedule.append(dict(microstep=micro,origin=(micro-1)%2,timestep=t,
            noise_seed=derive('LPspatial006',RECIPE['seed'],micro,'noise')))
    return dict(schema=SCHEMA,frozen=True,recipe=RECIPE,input_plan=INPUT,
        motion_manifest=manifest_ref,motion_terminal=terminal_ref,
        training_plan=original['training_plan'],records=original['records'],
        prepared_cache_manifest=original['prepared_cache_manifest'],prepared_cache=original['prepared_cache'],
        motion_records=manifest['records'],schedule=schedule,
        code={name:binding(ROOT/name) for name in code_names},
        budgets=dict(preflight_UNet=3,preflight_backwards=1,preflight_updates=0,
            training_UNet=1025,training_backwards=512,training_updates=256,
            evaluation_UNet=92,evaluation_new_images=2,new_E=0,new_VAE=0),
        new_E_representation=True,original_E63_unchanged_claimed=False,
        use_Xprime_only_as_supervision=True,A_RGB_to_G=False,LP_RGB_at_inference=False,
        test_or_val_used=False,two_TRAIN_learnability_only=True,quality_improvement_claimed=False)


def validate_plan(reference):
    plan=read_bound(branch.checked(reference))
    require(plan==expected_plan(plan['motion_manifest'],plan['motion_terminal']),
        'Frozen source, motion, data, schedule or recipe changed')
    return plan


def load_motion_maps(plan):
    import torch
    from course.clfa_direction_sft_v1.runtime import tensor_sha
    entries=[]
    for row in plan['motion_records']:
        maps={size:torch.from_numpy(value).detach() for size,value in prepare.load_condition(row).items()}
        entries.append(dict(candidate_id=row['candidate_id'],maps=maps,
            map_tensor_hashes={str(s):tensor_sha(v) for s,v in maps.items()}))
    require(any(not torch.equal(entries[0]['maps'][s],entries[1]['maps'][s]) for s in (64,32,16,8)),
        'The two action conditions must actually differ')
    return entries


def load_inputs(plan):
    # Only training/preflight opens the cached Xprime targets. Sampling uses
    # load_motion_maps() and the original native B cache, never this function.
    old=read_bound(plan['input_plan'])
    entries=previous.checked_cache(old)
    for entry,motion in zip(entries,load_motion_maps(plan)):
        require(entry['candidate_id']==motion['candidate_id'],'Motion/teacher order changed')
        entry.update(motion)
    return entries


def hashes(named):
    from course.clfa_direction_sft_v1.runtime import tensor_sha
    return {n:tensor_sha(p) for n,p in named.items()}


def clear(named):
    for p in named.values(): p.grad=None


def frozen(runtime,named):
    from .adapter import assert_trainable_scope
    runtime.check_frozen()
    assert_trainable_scope(runtime.model.model.diffusion_model,named)
    require({id(p) for p in runtime.model.parameters() if p.requires_grad}=={id(p) for p in named.values()}
        and all(not m.training for m in runtime.model.modules()),'Frozen eval G outside exact whitelist required')


def gradients(named):
    require(all(p.grad is not None and bool(p.grad.isfinite().all()) for p in named.values()),
        'Missing or nonfinite joint gradient')
    per={n:float(p.grad.detach().double().norm()) for n,p in named.items()}
    return dict(per_tensor=per,spatial_norm=math.sqrt(sum(v*v for n,v in per.items() if n.startswith('spatial.'))),
        LoRA_norm=math.sqrt(sum(v*v for n,v in per.items() if n.startswith('lora_native.'))))


def state_for(runtime,entry,timestep,seed):
    torch=runtime.torch;device=runtime.empty.device
    noise=torch.randn((1,4,64,64),generator=torch.Generator().manual_seed(seed)).to(device)
    t=torch.tensor([timestep],device=device,dtype=torch.long)
    with torch.no_grad():state=runtime.model.q_sample(entry['teacher_latent'].to(device),t,noise=noise).detach()
    return state,t,noise


def checkpoint(runtime,named,path,plan_ref,updates,microsteps):
    require(not path.exists(),'Never overwrite checkpoints')
    runtime.torch.save(dict(schema=CHECKPOINT,plan=plan_ref,updates=updates,microsteps=microsteps,
        trainable_state={n:p.detach().cpu().clone() for n,p in named.items()},
        clean_G0=True,failed_parent=False,quality_improvement_claimed=False),path)
    reference=binding(path)
    save_new(str(path)+'.json',dict(checkpoint=reference,plan=plan_ref,updates=updates,
        microsteps=microsteps,trainable_hashes=hashes(named)))
    return reference


def load_checkpoint(runtime,named,reference,plan_ref,updates):
    branch.checked(reference);value=runtime.torch.load(reference['path'],map_location='cpu',weights_only=True)
    require(value['schema']==CHECKPOINT and value['plan']==plan_ref and value['updates']==updates
        and value['microsteps']==updates*2 and value['clean_G0'] is True and value['failed_parent'] is False
        and set(value['trainable_state'])==set(named),'Only this experiment complete checkpoint may load')
    with runtime.torch.no_grad():
        for name,p in named.items():
            v=value['trainable_state'][name]
            require(v.shape==p.shape and v.dtype==p.dtype and bool(v.isfinite().all()),'Finite exact checkpoint tensor required')
            p.copy_(v.to(p.device));p.grad=None
    from course.clfa_direction_sft_v1.runtime import tensor_sha
    require(hashes(named)=={n:tensor_sha(v) for n,v in value['trainable_state'].items()},'Exact new-process checkpoint load failed')


def validate_preflight(reference,plan_ref):
    value=read_bound(branch.checked(reference))
    require(value['schema']==TERMINAL and value['mode']=='preflight' and value['completed'] is True
        and value['plan']==plan_ref and value['updates']==value['microsteps']==0
        and value['actual_UNet']==3 and value['backwards']==1 and value['zero_three_predictions_exact'] is True
        and value['all_four_terminal_heads_nonzero'] is True and value['trainables_unchanged'] is True
        and value['frozen_exact'] is True and value['all_gradients_None'] is True,
        'Genuine successful separate zero-update preflight required')
    return value


def execute(plan_ref,output,mode,*,preflight_ref=None,checkpoint_ref=None,training_terminal_ref=None):
    plan=validate_plan(plan_ref)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True','Original root GPU0 resource environment required')
    preflight=validate_preflight(preflight_ref,plan_ref) if mode=='train' else None
    if mode=='evaluate':
        trained=read_bound(branch.checked(training_terminal_ref))
        require(trained['schema']==TERMINAL and trained['mode']=='train' and trained['completed'] is True
            and trained['plan']==plan_ref and trained['updates']==256 and trained['microsteps']==512
            and trained['final_checkpoint']==checkpoint_ref and trained['frozen_exact'] is True,
            'Only genuine completed new training permits final sampling')
    out=Path(output).resolve();require(out.parent==NS.resolve(),'Direct new experiment namespace required');out.mkdir(exist_ok=False)
    report=dict(schema=TERMINAL,mode=mode,plan=plan_ref,completed=False,pid=os.getpid(),
        updates=0,microsteps=0,backwards=0,actual_UNet=0,new_images=0,optimizer_created=False,
        E_extractions=0,VAE_encodes=0,A_RGB_to_G=False,Xprime_to_inference=False,
        quality_improvement_claimed=False,test_or_val_used=False,started_utc=datetime.now(timezone.utc).isoformat())
    save_new(out/'execution_plan.json',dict(report));runtime=None;named={};started=time.monotonic()
    try:
        from .runtime import Runtime
        from course.clfa_direction_sft_v1 import training as helpers
        from course.clfa_direction_sft_v1.runtime import tensor_sha
        entries=load_motion_maps(plan) if mode=='evaluate' else load_inputs(plan)
        old=read_bound(plan['training_plan'])
        runtime=Runtime(out/'runtime',old['assets']);torch=runtime.torch
        named=runtime.install_trainables(seed=RECIPE['seed']);initial=hashes(named)
        for entry in entries:
            entry['maps']={s:v.to(runtime.empty.device).detach() for s,v in entry['maps'].items()}
        before=helpers.fingerprint(runtime,named);report['frozen_before']=before
        frozen(runtime,named)
        if mode=='preflight':
            state,t,noise=state_for(runtime,entries[0],700,derive('LPspatial006','preflight'))
            with runtime.guard.work('spatial006_zero_preflight'):
                with torch.no_grad():raw=runtime.predict(entries[0],entries[0]['maps'],state,t,weights_on=False).detach()
                correct=runtime.predict(entries[0],entries[0]['maps'],state,t,weights_on=True)
                with torch.no_grad():wrong=runtime.predict(entries[0],entries[1]['maps'],state,t,weights_on=True).detach()
                require(torch.equal(raw,correct) and torch.equal(raw,wrong),'Clean zero adapter+LoRA must exactly restore G0 for both maps')
                loss=(correct-noise).square().mean()+.1*(correct-raw).square().mean()
                loss.backward();report['backwards']=1;g=gradients(named)
                terminals={n:v for n,v in g['per_tensor'].items() if n.startswith('spatial.heads.')}
                require(len(terminals)==8 and all(v>0 and math.isfinite(v) for v in terminals.values()),'Every four-site terminal head needs nonzero finite weight/bias gradients')
                evidence=dict(state=state.cpu(),t=t.cpu(),noise=noise.cpu(),raw=raw.cpu(),correct=correct.detach().cpu(),wrong=wrong.cpu(),
                    gradients={n:p.grad.detach().cpu().clone() for n,p in named.items()})
                clear(named)
            torch.save(evidence,out/'preflight_evidence.pt')
            report.update(evidence=binding(out/'preflight_evidence.pt'),initial_checkpoint=checkpoint(runtime,named,out/'initial.pt',plan_ref,0,0),
                zero_three_predictions_exact=True,all_four_terminal_heads_nonzero=True,gradients=g,
                trainables_unchanged=hashes(named)==initial)
            require(report['trainables_unchanged'] and runtime.unet_calls==3,'Zero-update preflight must preserve all trainables')
        elif mode=='train':
            load_checkpoint(runtime,named,preflight['initial_checkpoint'],plan_ref,0)
            branch.checked(preflight['evidence']);evidence=torch.load(preflight['evidence']['path'],map_location='cpu',weights_only=True)
            with runtime.guard.work('spatial006_new_process_initial_reload'),torch.no_grad():
                replay=runtime.predict(entries[0],entries[0]['maps'],evidence['state'].to(runtime.empty.device),evidence['t'].to(runtime.empty.device),weights_on=True)
                require(torch.equal(replay.cpu(),evidence['correct']),'New-process initial checkpoint must replay exactly')
            report['initial_clearload_replay_exact']=True
            optimizer=torch.optim.AdamW([
                dict(params=[p for n,p in named.items() if n.startswith('spatial.')],lr=1e-4),
                dict(params=[p for n,p in named.items() if n.startswith('lora_native.')],lr=1e-5)],
                betas=(.9,.999),eps=1e-8,weight_decay=0.)
            report.update(optimizer_created=True,checkpoints=[],clipped_updates=0,maximum_preclip_norm=0.)
            optimizer.zero_grad(set_to_none=True)
            for item in plan['schedule']:
                entry=entries[item['origin']]
                with runtime.guard.work('spatial006_micro_'+str(item['microstep'])):
                    state,t,noise=state_for(runtime,entry,item['timestep'],item['noise_seed'])
                    with torch.no_grad():raw=runtime.predict(entry,entry['maps'],state,t,weights_on=False).detach()
                    predicted=runtime.predict(entry,entry['maps'],state,t,weights_on=True)
                    epsilon=(predicted-noise).square().mean();anchor=(predicted-raw).square().mean();loss=epsilon+.1*anchor
                    require(bool(loss.isfinite()) and loss.requires_grad,'Finite connected standard SFT loss required')
                    (loss/2).backward();report['backwards']+=1;report['microsteps']+=1
                    row=dict(microstep=item['microstep'],candidate_id=entry['candidate_id'],timestep=int(t[0]),
                        loss=float(loss.detach()),epsilon_MSE=float(epsilon.detach()),anchor_MSE=float(anchor.detach()),
                        state_sha256=tensor_sha(state),noise_sha256=tensor_sha(noise),maps=entry['map_tensor_hashes'])
                    if report['microsteps']%2==0:
                        g=gradients(named);norm=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.))
                        require(math.isfinite(norm),'Finite clipping norm required')
                        optimizer.step();optimizer.zero_grad(set_to_none=True);report['updates']+=1
                        report['clipped_updates']+=int(norm>1);report['maximum_preclip_norm']=max(report['maximum_preclip_norm'],norm)
                        row.update(update=report['updates'],preclip_norm=norm,gradients=g)
                with (out/'training.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
                if report['microsteps']%2==0 and report['updates'] in (128,256):
                    ref=checkpoint(runtime,named,out/('final.pt' if report['updates']==256 else 'step128.pt'),plan_ref,report['updates'],report['microsteps'])
                    report['checkpoints'].append(ref)
                    if report['updates']==256:report['final_checkpoint']=ref
                print(json.dumps(dict(microstep=report['microsteps'],updates=report['updates'],loss=row['loss'])),flush=True)
            require(report['updates']==256 and report['microsteps']==512 and runtime.unet_calls==1025,'Exact finite training budget required')
            report['changed_spatial_tensors']=sum(initial[n]!=tensor_sha(p) for n,p in named.items() if n.startswith('spatial.'))
            report['changed_LoRA_tensors']=sum(initial[n]!=tensor_sha(p) for n,p in named.items() if n.startswith('lora_native.'))
            require(report['changed_spatial_tensors']>0 and report['changed_LoRA_tensors']>0,'Both G groups must actually update')
        elif mode=='evaluate':
            load_checkpoint(runtime,named,checkpoint_ref,plan_ref,256);report.update(checkpoint=checkpoint_ref,records=[])
            for entry,row in zip(entries,plan['records']):
                slot=dict(candidate_id=entry['candidate_id'],status='attempted');report['records'].append(slot)
                directory=out/entry['candidate_id'];directory.mkdir()
                try:
                    prepared=branch.load_B(runtime,row)
                    result=runtime.sample(prepared,entry['maps'],seed=0,weights_on=True)
                    require(all(result['audit'][key]==row['expected_pair_trace'][key] for key in branch.PAIR_FIELDS),
                        'Native B/initial/all46noise/time must match original G0 exactly')
                    from torchvision.utils import save_image
                    save_image((result['output_tensor'][0]+1)/2,directory/'C.png')
                    save_new(directory/'audit.json',result['audit'])
                    slot.update(status='generated',output=binding(directory/'C.png'),audit=binding(directory/'audit.json'),reuse_G0=row['reuse_G0'])
                    report['new_images']+=1
                except BaseException as error:
                    slot.update(status='failed',error=type(error).__name__+': '+str(error));raise
            require(runtime.unet_calls==92 and report['new_images']==2,'Exactly two genuine samples required')
        else:raise ValueError('Unknown explicit mode')
        frozen(runtime,named);after=helpers.fingerprint(runtime,named)
        require(after==before,'Frozen G0 fingerprint changed')
        report.update(frozen_after=after,frozen_exact=True,all_gradients_None=all(p.grad is None for p in runtime.model.parameters()),completed=True)
    except BaseException as error:
        report.update(completed=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
    finally:
        if runtime is not None:
            report['actual_UNet']=runtime.unet_calls
            try:
                clear(named);frozen(runtime,named)
                report['cleanup_frozen']=True;runtime.close()
            except BaseException as error:
                report.update(completed=False,cleanup_error=type(error).__name__+': '+str(error))
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        save_new(out/'terminal_report.json',report)
    return report,binding(out/'terminal_report.json')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--freeze-plan',type=Path);parser.add_argument('--motion-manifest',type=Path);parser.add_argument('--motion-terminal',type=Path)
    parser.add_argument('--plan',type=Path);parser.add_argument('--plan-sha');parser.add_argument('--out',type=Path)
    parser.add_argument('--execute',choices=['preflight','train','evaluate']);parser.add_argument('--preflight',type=Path)
    parser.add_argument('--checkpoint',type=Path);parser.add_argument('--training-terminal',type=Path)
    args=parser.parse_args()
    if not args.execute:os.environ['CUDA_VISIBLE_DEVICES']=''
    if args.freeze_plan:
        require(not args.execute and args.motion_manifest and args.motion_terminal,'Actual motion outputs required before plan freezing')
        plan=expected_plan(binding(args.motion_manifest),binding(args.motion_terminal))
        out=args.freeze_plan.resolve();require(out.parent==NS.resolve(),'New direct plan namespace');out.mkdir(exist_ok=False)
        save_new(out/'plan.json',plan);print(json.dumps(binding(out/'plan.json')));return 0
    require(args.plan and args.plan_sha,'Explicit frozen plan and SHA required')
    reference=dict(path=str(args.plan.absolute()),sha256=args.plan_sha)
    if not args.execute:
        plan=validate_plan(reference);load_inputs(plan)
        print(json.dumps(dict(inspected=True,models_loaded=False,updates=0,recipe=plan['recipe'],budget=plan['budgets'])));return 0
    require(args.out,'Exclusive new output directory required')
    result,terminal=execute(reference,args.out,args.execute,
        preflight_ref=binding(args.preflight) if args.preflight else None,
        checkpoint_ref=binding(args.checkpoint) if args.checkpoint else None,
        training_terminal_ref=binding(args.training_terminal) if args.training_terminal else None)
    print(json.dumps(dict(completed=result['completed'],terminal=terminal,actual_UNet=result['actual_UNet'],updates=result['updates'])));return 0 if result['completed'] else 1


if __name__=='__main__':raise SystemExit(main())
