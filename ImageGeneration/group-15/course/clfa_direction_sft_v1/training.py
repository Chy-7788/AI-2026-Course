"""Finite native-context, empty-text LP SFT. CPU inspection is the default.

One clean G0, frozen course E, joint dual-site E + native attention LoRA.
Root alone executes a new native-protocol preflight or the frozen1024/256 run.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import traceback
from course.bcanvas_motion_v1.common import ROOT, BASE_SHA, binding, read_bound, require, save_new, sha
from course.clfa_direction_v1.pilot import inspect_assets
from .runtime import Runtime, tensor_sha
from . import native_reproduction

NAMESPACE = ROOT/'outputs/course/clfa_direction_sft_v1'
PLAN_SCHEMA = 'clfa_direction_joint_SFT_plan_v1'
CHECKPOINT_SCHEMA = 'clfa_direction_joint_SFT_checkpoint_v1'
TERMINAL_SCHEMA = 'clfa_direction_joint_SFT_terminal_v1'
PREFLIGHT_SCHEMA = 'clfa_direction_joint_SFT_preflight_v1'
MANIFEST_SCHEMA = 'clfa_direction_sft_teachers_v1'
RECIPE = dict(seed=20261030, precision='FP32', microbatch=1, accumulation_steps=4,
    microsteps=1024, optimizer_updates=256, E_learning_rate=5e-4, LoRA_learning_rate=1e-5,
    optimizer='AdamW', betas=[.9,.999], eps=1e-8, weight_decay=0., gradient_clip_norm=1.,
    loss='full_latent_epsilon_MSE + 0.1*same_state_raw_G0_prediction_MSE', epsilon_weight=1., G0_anchor_weight=.1,
    timestep_distribution='fresh independent Uniform integer[0,999] each microstep',
    noise_distribution='fresh independent N(0,I) each microstep; private CPU generators',
    checkpoints_at_updates=[64,128,256], trainable_tensors=266, trainable_parameters=990720,
    train_E_extractor=False, text='', parent_checkpoint=None, clean_original_G0=True,
    decoded_attribute_loss=False, identity_loss=False, SNR_weighting=False, automatic_extension=False)
SAMPLING = dict(source='B', masks=[1,2,3,4,5,6,7,10,11,12], excluded_masks=[3], dilation_kernel=7,
    text='', CFG=0., eta=1., seed=0, requested_steps=45, actual_steps=46,
    initialization='q_sample(VAE(full B),t999)', context='native B mask plus VAE(masked B)',
    course='A only frozen E63; FaRL off; no A RGB in G or sampler',
    native_reference='same settings plus comprehensive full-A FaRL sim1/dissim0/optim0.8',
    E_on_both_CFG_rows=True, hard_projection=False, final_pasteback=False)


def scope(path):
    p=Path(path).resolve()
    require(p.parent==NAMESPACE.resolve(), 'Exclusive direct child of new SFT namespace required')
    return p


def code_bindings():
    names=['course/clfa_direction_sft_v1/runtime.py','course/clfa_direction_sft_v1/training.py',
        'course/clfa_direction_sft_v1/native_reproduction.py',
        'course/clfa_direction_v1/pilot.py','tools/native_repo_baseline_v1_clfa.py',
        'course/bcanvas_motion_v1/e_dualsite_joint_branch.py','course/bcanvas_motion_v1/e_dualsite_branch.py',
        'course/bcanvas_motion_v1/e_sideprobe_branch.py','course/diffusion_sft_v1/lora.py',
        'course/ab_condition_v1/train_preflight.py','course/official_ab_audit_v1/memory.py',
        'course/diffusion_sft_v1/resource.py','course/models/geometry_affine_dp2_v1.py',
        'course/naturalness_deterministic_policy_v1/policy.py']
    return {name:binding(ROOT/name) for name in names}


def checked_ref(ref):
    require(isinstance(ref,dict) and set(('path','sha256'))<=set(ref)
        and sha(ref['path'])==ref['sha256'], 'Bound artifact bytes changed')
    return ref


def manifest_records(reference):
    manifest=read_bound(reference)
    require(manifest.get('schema') in (MANIFEST_SCHEMA,'bcanvas_motion_supervised_teachers_v1')
        and manifest.get('frozen') is True and manifest.get('formal_training_manifest') is True
        and manifest.get('base_checkpoint_sha256')==BASE_SHA, 'Frozen actual LP teacher manifest required')
    require(manifest.get('teacher_generation_protocol',{}).get('teacher_kind')=='LP_aligned_B_official_pasteback_v1',
        'Keep the selected official LP teacher direction')
    records=manifest['records'];require(len(records)>=2, 'At least two actual distinct TRAIN teachers required')
    ids=set();groups=set();pixels=set();targets=set();result=[]
    for record in records:
        sid=record['sample_id'];group=record['group_id'];source=record['Arow']['source']
        require(record.get('split')=='train' and sid not in ids and group not in groups
            and source['image_sha256'] not in pixels, 'Unique existing TRAIN sources/groups only')
        teacher=checked_ref(record['teacher']);B=checked_ref(record['Brow']['image'])
        require(teacher['sha256'] not in targets and teacher['sha256'] not in (source['image_sha256'],B['sha256']), 'Actual noncopy distinct LP targets required')
        receipt=read_bound(record['candidate_receipt'])
        require(receipt.get('status')=='generated' and receipt.get('candidate_id')==record['candidate_id']
            and receipt.get('sample_id')==sid and receipt.get('output')==teacher
            and receipt.get('actual_training_updates')==0 and receipt.get('optimizer_created') is False,
            'Actual zero-update LP teacher receipt required')
        checked_ref(dict(path=source['image_path'],sha256=source['image_sha256']))
        for name in ('root_review','independent_review'): checked_ref(record[name])
        motion=None;features=None
        if receipt.get('prepared'):
            prepared=read_bound(receipt['prepared']); features=prepared['A_features']; a=read_bound(features)
            require(a.get('A_input')==dict(path=source['image_path'],sha256=source['image_sha256'])
                and a.get('A_RGB_to_G') is False and a.get('A_VAE_encode_count')==0, 'Actual existing E provenance differs')
            motion=checked_ref(a['motion_only'])
        else:
            require('face_box_xyxy_norm' in source and 'source_roi' in source, 'New frozen E requires own-A crop and ROI')
        result.append(dict(**record, existing_motion_only=motion, existing_A_features=features))
        ids.add(sid);groups.add(group);pixels.add(source['image_sha256']);targets.add(teacher['sha256'])
    return manifest,result


def derive(*parts):
    return int.from_bytes(hashlib.sha256(('|'.join(map(str,parts))).encode()).digest()[:8],'big')&0x7fffffffffffffff


def schedule_for(records):
    rng=random.Random(RECIPE['seed']);rows=[];cycle=0
    while len(rows)<1024:
        cycle+=1;order=list(range(len(records)));rng.shuffle(order)
        for i in order:
            if len(rows)==1024: break
            n=len(rows)+1
            rows.append(dict(microstep=n,cycle=cycle,cache_index=i,candidate_id=records[i]['candidate_id'],
                timestep_seed=derive('clfa_native_SFT',RECIPE['seed'],n,'t'),
                noise_seed=derive('clfa_native_SFT',RECIPE['seed'],n,'noise')))
    require(len({r['noise_seed'] for r in rows})==1024 and len({r['timestep_seed'] for r in rows})==1024, 'Unique private training states required')
    require(all(sum(x['cache_index']==i for x in rows)<=math.ceil(1024/len(records)) for i in range(len(records))), 'Bounded per-teacher exposure required')
    return rows


def expected_plan(manifest_ref,normalization_plan_ref):
    manifest,records=manifest_records(manifest_ref)
    previous=read_bound(normalization_plan_ref);normal=previous['normalization']
    require(normal['count']==26 and len(normal['mean_fp32'])==63 and len(normal['group_rms_fp32'])==3
        and all(x>0 for x in normal['group_rms_fp32']) and normal['validation_or_test_used'] is False,
        'Freeze the original actual TRAIN26 E normalization; never fit validation')
    checked_ref(previous['head_cache']);old_manifest_ref=previous['teacher_manifest'];old=read_bound(old_manifest_ref)
    require(len(old['records'])==26 and normal['count']==len(normal['source_refs'])==26, 'Original26 normalization membership required')
    original_native=binding(ROOT/'outputs/course/clfa_direction_v1/editB_refA_LP003_run001/images/B.png')
    require(original_native['sha256']=='2752104e511c28a7c938ec0f46e781fcf2ad0f16d3724ab6ce213bd5e8b8c59c','Actual user-reviewed native before required')
    return dict(schema=PLAN_SCHEMA,frozen=True,teacher_manifest=manifest_ref,records=records,original_native_before=original_native,
        native_reproduction_policy=native_reproduction.policy(),
        normalization_reference=normalization_plan_ref,normalization=normal,
        legacy_teacher_cache=previous['head_cache'],legacy_teacher_manifest=old_manifest_ref,
        assets=inspect_assets(),code=code_bindings(),recipe=RECIPE,sampling=SAMPLING,schedule=schedule_for(records),
        teacher_count=len(records),max_exposures_per_teacher=math.ceil(1024/len(records)),
        training_authorized_by_manifest=manifest['schema']==MANIFEST_SCHEMA,
        old26_manifest_is_preflight_only=manifest['schema']!=MANIFEST_SCHEMA,
        training_UNet_forwards=2048,final_replay_UNet_forwards=2,preflight_UNet_forwards=55,
        preflight_probe_UNet_forwards=9,preflight_native_replay_UNet_forwards=46,preflight_backward_calls=2,
        new_B_context_required=True,old_B_concat_reused=False,old_failed_final_loaded=False,
        actual_training_updates=0,no_automatic_extension=True,quality_improvement_claimed=False)


def validate_plan(reference):
    plan=read_bound(reference)
    require(plan.get('schema')==PLAN_SCHEMA and plan==expected_plan(plan['teacher_manifest'],plan['normalization_reference']),
        'Exact frozen new native SFT plan changed')
    return plan


def install_trainables(runtime,normalization):
    from course.bcanvas_motion_v1.e_dualsite_joint_branch import install
    from course.ab_condition_v1.train_preflight import install_unet_nonreentrant_checkpointing
    unet=runtime.model.model.diffusion_model
    runtime.training_checkpointing=install_unet_nonreentrant_checkpointing(unet)
    runtime.e_branch,named=install(unet,normalization,seed=RECIPE['seed'])
    runtime.model.eval();assert_frozen(runtime,named)
    return named


def assert_frozen(runtime,named):
    runtime.check_frozen()
    require(len(named)==266 and len({id(p) for p in named.values()})==266
        and sum(p.numel() for p in named.values())==990720
        and {id(p) for p in runtime.model.parameters() if p.requires_grad}=={id(p) for p in named.values()},
        'Only the exact266 joint tensors may train')
    require(all(not m.training for m in runtime.model.modules()), 'Retain eval behavior during SFT')


def fingerprint(runtime,named):
    allowed={id(p) for p in named.values()};digest=hashlib.sha256()
    modules=[('G0',runtime.model)]+[('parser_'+k,v) for k,v in sorted(runtime.parsers.items())]
    if runtime.attributes is not None: modules.append(('E',runtime.attributes))
    for prefix,module in modules:
        for name,value in list(module.named_parameters())+list(module.named_buffers()):
            if id(value) not in allowed:
                digest.update((prefix+'.'+name+'|'+tensor_sha(value)).encode())
    return digest.hexdigest()


def cache_teachers(runtime,plan,out,*,preflight=False):
    torch=runtime.torch;out=Path(out)
    legacy=torch.load(plan['legacy_teacher_cache']['path'],map_location='cpu',weights_only=True)
    old_records={r['candidate_id']:r for r in read_bound(plan['legacy_teacher_manifest'])['records']}
    old_cache={r['candidate_id']:r for r in legacy['cached']}
    records=plan['records']
    if preflight:
        selected=[r for cid in ('LP32_003','LP32_021') for r in records if r['candidate_id']==cid]
        records=selected if len(selected)==2 else records[:2]
    entries=[];receipts=[]
    for record in records:
        cid=record['candidate_id'];B=runtime.prepare_B(record['Brow'])
        if record['existing_motion_only'] is not None:
            motion_ref=record['existing_motion_only'];E=runtime.prepare_E(motion_ref);E_receipt=record['existing_A_features']
        else:
            actual=runtime.extract_E(record['Arow']);E=actual['E63'];motion_ref=actual['motion_only'];E_receipt=actual['receipt']
        reused=cid in old_records and old_records[cid]['teacher']==record['teacher']
        encoding_seed=None
        if reused:
            original=old_cache[cid];require(original['sample_id']==record['sample_id'], 'Legacy target order mismatch')
            target=original['teacher_latent'].detach().cpu().clone()
            require(tensor_sha(E)==tensor_sha(original['E63']), 'Reused actual E differs from frozen current artifact')
        else:
            with runtime.guard.work('encode_actual_LP_teacher'),torch.no_grad():
                encoding_seed=derive('LP_target_VAE',record['sample_id'])%(2**32)
                runtime.seed(encoding_seed)
                target=runtime.model.get_first_stage_encoding(runtime.model.encode_first_stage(runtime.rgb(record['teacher']))).detach().cpu()
        require(target.shape==(1,4,64,64) and bool(target.isfinite().all()), 'Actual finite LP target latent required')
        entry=dict(candidate_id=cid,sample_id=record['sample_id'],teacher_latent=target,E63=E.detach().cpu(),
            B_concat=B['B_concat'].detach().cpu(),B_context_receipt=B['receipt'],motion_only=motion_ref)
        entries.append(entry)
        receipts.append(dict(candidate_id=cid,sample_id=record['sample_id'],teacher=record['teacher'],
            teacher_latent_sha256=tensor_sha(target),E63_sha256=tensor_sha(E),motion_only=motion_ref,A_features=E_receipt,
            B_context=B['receipt'],B_concat_sha256=tensor_sha(B['B_concat']),
            old_teacher_latent_reused=reused,old_B_concat_reused=False,A_RGB_to_G=False,A_VAE_encodes=0))
        receipts[-1]['new_teacher_VAE_encoding_seed']=encoding_seed
    if runtime.attributes is not None: runtime.attributes.cpu()
    torch.save(dict(cached=entries,receipts=receipts,trial_plan=plan),out/'prepared_teacher_cache.pt')
    save_new(out/'prepared_cache_manifest.json',dict(schema='clfa_direction_actual_prepared_teachers_v1',records=receipts,
        cache=binding(out/'prepared_teacher_cache.pt'),A_RGB_to_G=False,actual_training_updates=0,E_offloaded_after_preparation=runtime.attributes is not None))
    return entries,binding(out/'prepared_cache_manifest.json')


def predict(runtime,cached,state,timestep,*,weights_on=True,E_override=None):
    from course.diffusion_sft_v1.lora import enabled
    E=(cached['E63'] if E_override is None else E_override).to(state.device).detach();trace=[]
    if runtime.torch.is_grad_enabled(): require(weights_on, 'Controls must be no_grad; trainable state stays on through backward')
    with enabled(runtime.model,weights_on),runtime.e_branch.bind(E,enabled=weights_on,trace=trace):
        value=runtime.model.apply_model(state,timestep,runtime.condition(cached,state.device))
    require(len(trace)==(2 if weights_on else 0), 'Actual dual-site E route differs')
    for row in trace: require(row['actual_captured_E_row_sha256']==[tensor_sha(E)], 'Actual training E differs')
    runtime.last_prediction_audit=dict(weights_on=weights_on,E_sha256=tensor_sha(E),E_site_traces=trace,
        B_concat_sha256=tensor_sha(cached['B_concat']),empty_text_sha256=tensor_sha(runtime.empty),UNet_rows=1)
    return value


def objective_inputs(runtime,cached,item):
    torch=runtime.torch;device=runtime.empty.device
    tg=torch.Generator(device='cpu').manual_seed(item['timestep_seed'])
    ng=torch.Generator(device='cpu').manual_seed(item['noise_seed'])
    t=torch.randint(0,1000,(1,),generator=tg,dtype=torch.long).to(device)
    noise=torch.randn((1,4,64,64),generator=ng,dtype=torch.float32).to(device)
    with torch.no_grad(): state=runtime.model.q_sample(cached['teacher_latent'].to(device),t,noise=noise).detach()
    return state,t,noise


def objective(runtime,cached,item):
    torch=runtime.torch;state,t,noise=objective_inputs(runtime,cached,item)
    with torch.no_grad(): reference=predict(runtime,cached,state,t,weights_on=False).detach()
    prediction=predict(runtime,cached,state,t,weights_on=True)
    epsilon=(prediction.float()-noise.float()).square().mean()
    anchor=(prediction.float()-reference.float()).square().mean()
    loss=epsilon+.1*anchor
    require(loss.requires_grad and bool(loss.isfinite()), 'Finite connected standard epsilon objective required')
    return loss,dict(timestep=int(t.item()),noise_sha256=tensor_sha(noise),state_sha256=tensor_sha(state),
        epsilon_MSE=float(epsilon.detach()),G0_anchor_MSE=float(anchor.detach()),loss=float(loss.detach()),
        actual_UNet=runtime.last_prediction_audit)


def gradients(runtime,named):
    require(all(p.grad is not None and bool(p.grad.isfinite().all()) for p in named.values()), 'Missing/nonfinite joint gradient')
    values={n:float(p.grad.detach().double().norm()) for n,p in named.items()}
    return dict(E_norm=math.sqrt(sum(v*v for n,v in values.items() if n.startswith(('e_side.','e_last.')))),
        LoRA_norm=math.sqrt(sum(v*v for n,v in values.items() if n.startswith('lora_native.'))),
        nonzero_tensors=sum(v>0 for v in values.values()),per_tensor=values)


def cpu_tree(value):
    if hasattr(value,'detach'): return value.detach().cpu()
    if isinstance(value,dict): return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return type(value)(cpu_tree(v) for v in value)
    return value


def save_checkpoint(runtime,named,path,plan_ref,*,updates,microsteps,optimizer=None,replay=None,preflight=False):
    require(not Path(path).exists(), 'New checkpoint only')
    state=dict(schema=CHECKPOINT_SCHEMA,trial_plan=plan_ref,code=code_bindings(),recipe=RECIPE,base_checkpoint_sha256=BASE_SHA,
        producer_pid=os.getpid(),actual_updates=updates,microsteps=microsteps,accumulation_pending=0,
        trainable_state={n:p.detach().cpu().clone() for n,p in named.items()},
        optimizer=cpu_tree(optimizer.state_dict()) if optimizer is not None else None,
        preflight_only=preflight,final_checkpoint_eligible=updates==256 and microsteps==1024 and not preflight,
        replay=cpu_tree(replay),quality_improvement_claimed=False)
    runtime.torch.save(state,path)
    ref=binding(path);save_new(str(path)+'.json',dict(checkpoint=ref,actual_updates=updates,microsteps=microsteps,
        trainable_hashes={n:tensor_sha(p) for n,p in named.items()},final_checkpoint_eligible=state['final_checkpoint_eligible']))
    return ref


def reload_checkpoint(runtime,named,checkpoint_ref,plan_ref):
    checked_ref(checkpoint_ref);state=runtime.torch.load(checkpoint_ref['path'],map_location='cpu',weights_only=True)
    require(state['schema']==CHECKPOINT_SCHEMA and state['trial_plan']==plan_ref and state['code']==code_bindings()
        and state['recipe']==RECIPE and state['base_checkpoint_sha256']==BASE_SHA
        and set(state['trainable_state'])==set(named), 'Exact new joint checkpoint required')
    with runtime.torch.no_grad():
        for n,p in named.items():
            value=state['trainable_state'][n]
            require(value.shape==p.shape and value.dtype==p.dtype and bool(value.isfinite().all()), 'Invalid new trainable')
            p.copy_(value.to(p.device));p.grad=None
    require(all(tensor_sha(named[n])==tensor_sha(v) for n,v in state['trainable_state'].items()), 'Exact trainable reload failed')
    return state


def validate_completed_training(terminal_ref,checkpoint_ref,plan_ref):
    term=read_bound(terminal_ref);checked_ref(checkpoint_ref)
    require(term.get('schema')==TERMINAL_SCHEMA and term.get('mode')=='train' and term.get('completed') is True
        and term.get('trial_plan')==plan_ref and term.get('final_checkpoint')==checkpoint_ref and term.get('code')==code_bindings()
        and term.get('actual_updates')==256 and term.get('microsteps')==1024 and term.get('accumulation_pending')==0
        and term.get('frozen_base_E_parser_exact') is True and term.get('changed_E_tensors',0)>0
        and term.get('changed_LoRA_tensors',0)>0 and not any(k in term for k in ('error','cleanup_error')),
        'Genuine complete finite new-protocol training required')
    return term


def replay(runtime,cached):
    item=dict(timestep_seed=derive('native_final','t'),noise_seed=derive('native_final','noise'))
    with runtime.guard.work('final_two_prediction_replay'),runtime.torch.no_grad():
        state,t,noise=objective_inputs(runtime,cached,item)
        trained=predict(runtime,cached,state,t,weights_on=True).cpu()
        raw=predict(runtime,cached,state,t,weights_on=False).cpu()
    return dict(candidate_id=cached['candidate_id'],state=state.cpu(),timestep=t.cpu(),noise=noise.cpu(),
        prediction=trained,reference=raw,E63_sha256=tensor_sha(cached['E63']),B_concat_sha256=tensor_sha(cached['B_concat']))


def preflight(runtime,cache,named,raw,plan_ref,out,before,calls_before):
    torch=runtime.torch;cached=cache[0];item=dict(timestep_seed=derive('new_native_preflight','t'),noise_seed=derive('new_native_preflight','n'))
    state,t,noise=objective_inputs(runtime,cached,item)
    hashes={n:tensor_sha(p) for n,p in named.items()}
    with runtime.guard.work('new_native_zero_update_preflight'):
        with torch.no_grad():
            zero=predict(runtime,cached,state,t,weights_on=True)
            off=predict(runtime,cached,state,t,weights_on=False)
        require(torch.equal(raw,zero) and torch.equal(raw,off), 'Zero joint and full-off must equal raw native-context G0')
        loss,audit=objective(runtime,cached,item);loss.backward();first=gradients(runtime,named)
        require(first['E_norm']>0 and first['LoRA_norm']>0, 'Both groups must receive actual nonzero initial gradients')
        first_tensors={n:p.grad.detach().cpu().clone() for n,p in named.items()}
        for p in named.values(): p.grad=None
        snapshot={n:p.detach().clone() for n,p in named.items()}
        try:
            generator=torch.Generator(device='cpu').manual_seed(20261031)
            with torch.no_grad():
                for n,p in named.items():
                    if n in ('e_side.lowrank_B.weight','e_last.lowrank_B.weight') or (n.startswith('lora_native.') and n.endswith('.B')):
                        p.copy_((torch.randn(p.shape,generator=generator)*1e-3).to(p.device))
            loss,_=objective(runtime,cached,item);loss.backward();fixture=gradients(runtime,named)
            require(fixture['E_norm']>0 and fixture['LoRA_norm']>0, 'Finite nonzero fixture gradients required')
            fixture_tensors={n:p.grad.detach().cpu().clone() for n,p in named.items()}
        finally:
            with torch.no_grad():
                for n,p in named.items(): p.copy_(snapshot[n]);p.grad=None
        ref=save_checkpoint(runtime,named,Path(out)/'zero_update_preflight.pt',plan_ref,updates=0,microsteps=0,preflight=True)
        with torch.no_grad():
            for p in named.values(): p.zero_()
        require(any(tensor_sha(named[n])!=v for n,v in hashes.items()), 'Actual clear required')
        reload_checkpoint(runtime,named,ref,plan_ref)
        with torch.no_grad():
            restored=predict(runtime,cached,state,t,weights_on=True)
            restored_off=predict(runtime,cached,state,t,weights_on=False)
        require(torch.equal(raw,restored) and torch.equal(raw,restored_off)
            and hashes=={n:tensor_sha(p) for n,p in named.items()}, 'Save/clear/reload must restore exact zero G0')
    assert_frozen(runtime,named);require(fingerprint(runtime,named)==before,'Actual frozen G0/E/parser changed')
    calls=runtime.unet_calls-calls_before;require(calls==9,'Exactly9 preflight UNet calls including raw preinstall required')
    torch.save(dict(raw=raw.cpu(),zero=zero.cpu(),off=off.cpu(),restored=restored.cpu(),state=state.cpu(),timestep=t.cpu(),
        noise=noise.cpu(),first_gradients=first_tensors,fixture_gradients=fixture_tensors,
        initial_trainable_hashes=hashes,restored_trainable_hashes={n:tensor_sha(p) for n,p in named.items()}),Path(out)/'actual_preflight_tensors.pt')
    # Root-authorized original-before replay is a separate46-step budget after
    # both backwards, fixture restoration and save/clear/reload are complete.
    record=next(r for r in read_bound(plan_ref)['records'] if r['candidate_id']=='LP32_003')
    require(cached['candidate_id']=='LP32_003','Native before replay needs the fixed LP003 preflight case')
    B=runtime.prepare_B(record['Brow'])
    Aref=dict(path=record['Arow']['source']['image_path'],sha256=record['Arow']['source']['image_sha256'])
    generated=runtime.sample(B,cached['E63'],seed=0,weights_on=False,farl_target=Aref)
    from torchvision.utils import save_image
    output=Path(out)/'native_G0_exact_replay.png'
    save_image((generated['output_tensor'][0]+1)/2,str(output))
    audit_path=Path(out)/'native_G0_exact_replay_audit.json'
    save_new(audit_path,generated['audit'])
    policy=read_bound(plan_ref)['native_reproduction_policy']
    comparison=native_reproduction.compare(binding(output),binding(audit_path),read_bound(B['receipt'])['mask'],policy)
    comparison_path=Path(out)/'native_G0_numerical_comparison.json'
    save_new(comparison_path,comparison)
    require(comparison['numerically_equivalent_to_original'],
        'New native protocol RGB difference exceeds max1/mean0.001 in8bit units')
    require(runtime.unet_calls-calls_before==55,'Exactly9 probes plus46 original-before replay UNet calls required')
    assert_frozen(runtime,named);require(fingerprint(runtime,named)==before,'Frozen G0/E/parser changed after native replay')
    replay_ref=dict(output=binding(output),audit=binding(Path(out)/'native_G0_exact_replay_audit.json'),
        completed=True,UNet_forwards=46,FaRL_gradient_calls=46,numerically_equivalent_to_original=True,
        numerical_comparison=binding(comparison_path),trace_exact_to_failed001=True)
    save_new(Path(out)/'native003_G0_reproduction.json',dict(schema=native_reproduction.SCHEMA,
        **replay_ref,source_B=record['Brow']['image'],target_A=Aref,motion_only=cached['motion_only'],
        E63_sha256=tensor_sha(cached['E63']),trial_plan=plan_ref,
        original_output=read_bound(plan_ref)['original_native_before'],
        same_original_file_bytes=comparison['difference']['same_file_bytes'],
        original_pixels_equal=comparison['difference']['pixels_equal'],
        original_native_noise_logs_available=False,
        E_enabled=False,LoRA_enabled=False,actual_training_updates=0))
    report=dict(schema=PREFLIGHT_SCHEMA,status='passed',trial_plan=plan_ref,code=code_bindings(),actual_updates=0,
        optimizer_created=False,UNet_forwards=55,probe_UNet_forwards=9,native_replay_UNet_forwards=46,
        native_before_replay=replay_ref,native003_G0_reproduction=binding(Path(out)/'native003_G0_reproduction.json'),
        backward_calls=2,zero_equals_raw_G0=True,saved_cleared_reloaded_exact=True,
        frozen_base_E_parser_exact=True,first_gradients=first,fixture_gradients=fixture,
        actual_tensor_evidence=binding(Path(out)/'actual_preflight_tensors.pt'),quality_improvement_claimed=False)
    save_new(Path(out)/'preflight_report.json',report)
    return binding(Path(out)/'preflight_report.json')


def validate_preflight(reference):
    p=read_bound(reference);term_ref=binding(Path(reference['path']).parent/'terminal_report.json');term=read_bound(term_ref)
    require(p.get('schema')==PREFLIGHT_SCHEMA and p.get('status')=='passed' and p.get('code')==code_bindings()
        and p.get('actual_updates')==0 and p.get('UNet_forwards')==55 and p.get('probe_UNet_forwards')==9
        and p.get('native_replay_UNet_forwards')==46 and p.get('native_before_replay',{}).get('numerically_equivalent_to_original') is True
        and p.get('backward_calls')==2
        and p.get('zero_equals_raw_G0') is True and p.get('saved_cleared_reloaded_exact') is True
        and p.get('frozen_base_E_parser_exact') is True and term.get('completed') is True
        and term.get('mode')=='preflight' and term.get('preflight_report')==reference
        and term.get('trial_plan')==p.get('trial_plan') and term.get('actual_updates')==term.get('microsteps')==0
        and p.get('optimizer_created') is False and term.get('frozen_base_E_parser_exact') is True
        and term.get('code')==code_bindings() and not any(k in term for k in ('error','cleanup_error')),
        'Genuine new native-protocol preflight must have exited successfully')
    reproduction=read_bound(p['native003_G0_reproduction'])
    require(reproduction.get('schema')==native_reproduction.SCHEMA
        and reproduction['completed'] is True and reproduction['numerically_equivalent_to_original'] is True
        and reproduction['trace_exact_to_failed001'] is True and reproduction['E_enabled'] is False
        and reproduction['LoRA_enabled'] is False and reproduction['actual_training_updates']==0
        and reproduction['UNet_forwards']==reproduction['FaRL_gradient_calls']==46,
        'Actual original-native before reproduction required')
    checked_ref(reproduction['output']);checked_ref(reproduction['audit'])
    plan=validate_plan(p['trial_plan']); comparison=read_bound(reproduction['numerical_comparison'])
    actual=native_reproduction.compare(reproduction['output'],reproduction['audit'],comparison['mask'],plan['native_reproduction_policy'])
    require(comparison==actual and actual['numerically_equivalent_to_original'] is True
        and reproduction['same_original_file_bytes']==actual['difference']['same_file_bytes']
        and reproduction['original_pixels_equal']==actual['difference']['pixels_equal']
        and reproduction['original_native_noise_logs_available'] is False
        and reproduction['original_output']==plan['original_native_before']
        and reproduction['trial_plan']==p['trial_plan']
        and p['native_before_replay']=={key:reproduction[key] for key in p['native_before_replay']},
        'Actual numeric native reproduction evidence differs')
    record=next(r for r in plan['records'] if r['candidate_id']=='LP32_003')
    require(reproduction['source_B']==record['Brow']['image']
        and reproduction['target_A']==dict(path=record['Arow']['source']['image_path'],sha256=record['Arow']['source']['image_sha256']),
        'Native reproduction source A/B bytes differ')
    return term_ref


def run(args,plan_ref,plan):
    require(args.execute and args.mode in ('preflight','train'), 'Root explicit execution mode required')
    validate_plan(plan_ref);pre_ref=None
    if args.mode=='train':
        require(plan['training_authorized_by_manifest'],'Old26 manifest is only for integration/preflight')
        require(args.preflight and args.preflight_sha256,'Actual new protocol preflight required')
        pre_ref=validate_preflight(dict(path=str(Path(args.preflight).resolve()),sha256=args.preflight_sha256))
    out=scope(args.out);out.mkdir(parents=True,exist_ok=False)
    save_new(out/'execution_plan.json',dict(trial_plan=plan_ref,**plan))
    term=dict(schema=TERMINAL_SCHEMA,mode=args.mode,trial_plan=plan_ref,code=code_bindings(),recipe=RECIPE,
        producer_pid=os.getpid(),completed=False,actual_updates=0,microsteps=0,accumulation_pending=0,
        started_utc=datetime.now(timezone.utc).isoformat(),preflight_terminal=pre_ref,quality_improvement_claimed=False)
    runtime=None;named={};optimizer=None;started=time.monotonic()
    try:
        runtime=Runtime(out/'runtime',plan['assets'])
        cache,cache_ref=cache_teachers(runtime,plan,out,preflight=args.mode=='preflight')
        term['prepared_cache_manifest']=cache_ref
        calls_before=runtime.unet_calls;raw=None
        if args.mode=='preflight':
            item=dict(timestep_seed=derive('new_native_preflight','t'),noise_seed=derive('new_native_preflight','n'))
            with runtime.guard.work('actual_raw_preinstall_prediction'),runtime.torch.no_grad():
                state,t,_=objective_inputs(runtime,cache[0],item)
                raw=runtime.model.apply_model(state,t,runtime.condition(cache[0])).detach()
        named=install_trainables(runtime,plan['normalization']);before=fingerprint(runtime,named)
        initial={n:tensor_sha(p) for n,p in named.items()}
        save_new(out/'training_scope.json',dict(named_trainables=list(named),initial_hashes=initial,
            frozen_fingerprint=before,actual_joint_installation=runtime.e_branch.joint_installation,
            trainable_tensors=266,trainable_parameters=990720,old_failed_checkpoint_loaded=False))
        if args.mode=='preflight':
            term['preflight_report']=preflight(runtime,cache,named,raw,plan_ref,out,before,calls_before)
            term['native003_G0_reproduction']=read_bound(term['preflight_report'])['native003_G0_reproduction']
            term.update(completed=True,frozen_base_E_parser_exact=True)
        else:
            torch=runtime.torch
            E=[p for n,p in named.items() if n.startswith(('e_side.','e_last.'))]
            L=[p for n,p in named.items() if n.startswith('lora_native.')]
            optimizer=torch.optim.AdamW([dict(params=E,lr=5e-4,group_name='E'),dict(params=L,lr=1e-5,group_name='LoRA')],
                betas=(.9,.999),eps=1e-8,weight_decay=0.)
            optimizer.zero_grad(set_to_none=True)
            for item in plan['schedule']:
                cached=cache[item['cache_index']]
                with runtime.guard.work('SFT_micro_%04d'%item['microstep']):
                    loss,audit=objective(runtime,cached,item);(loss/4).backward()
                    term['microsteps']+=1;term['accumulation_pending']=term['microsteps']%4
                    assert_frozen(runtime,named);grad=None
                    if term['accumulation_pending']==0:
                        grad=gradients(runtime,named)
                        grad['preclip_total_norm']=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.,error_if_nonfinite=True))
                        optimizer.step();term['actual_updates']+=1
                        require(all(bool(p.isfinite().all()) for p in named.values()),'Nonfinite optimizer output')
                        optimizer.zero_grad(set_to_none=True)
                    row=dict(**item,actual_updates=term['actual_updates'],accumulation_pending=term['accumulation_pending'],objective=audit,gradients=grad)
                    with (out/'training_log.jsonl').open('a',encoding='utf8') as stream: stream.write(json.dumps(row,allow_nan=False)+'\n')
                print(json.dumps(dict(microstep=term['microsteps'],updates=term['actual_updates'],candidate_id=cached['candidate_id'],loss=audit['loss'])),flush=True)
                if term['accumulation_pending']==0 and term['actual_updates'] in (64,128):
                    save_checkpoint(runtime,named,out/('step_%03d.pt'%term['actual_updates']),plan_ref,
                        updates=term['actual_updates'],microsteps=term['microsteps'],optimizer=optimizer)
            require((term['actual_updates'],term['microsteps'],term['accumulation_pending'])==(256,1024,0),'Exact bounded1024/256 required')
            replay_entry=next((c for c in cache if c['candidate_id']=='LP32_003'),cache[0])
            final_replay=replay(runtime,replay_entry)
            term['final_checkpoint']=save_checkpoint(runtime,named,out/'final.pt',plan_ref,updates=256,microsteps=1024,
                optimizer=optimizer,replay=final_replay)
            term['changed_E_tensors']=sum(tensor_sha(p)!=initial[n] for n,p in named.items() if n.startswith(('e_side.','e_last.')))
            term['changed_LoRA_tensors']=sum(tensor_sha(p)!=initial[n] for n,p in named.items() if n.startswith('lora_native.'))
            require(term['changed_E_tensors']>0 and term['changed_LoRA_tensors']>0,'Both groups must actually update')
            assert_frozen(runtime,named);require(fingerprint(runtime,named)==before,'Actual frozen G0/E/parser bytes changed')
            require(runtime.unet_calls-calls_before==2050,'Exact2048 training plus2 replay UNet forwards required')
            term.update(completed=True,frozen_base_E_parser_exact=True,actual_training_UNet_forwards=runtime.unet_calls-calls_before-2,
                actual_total_UNet_forwards=runtime.unet_calls-calls_before,
                actual_final_replay_UNet_forwards=2)
    except BaseException as error:
        term.update(completed=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        if runtime is not None and named and term['actual_updates']>0:
            try:
                runtime.torch.save(dict(schema='clfa_direction_failed_partial_v1',trial_plan=plan_ref,terminal=term,
                    trainable_state={n:p.detach().cpu() for n,p in named.items()},pending_gradients={n:p.grad.detach().cpu() for n,p in named.items() if p.grad is not None},
                    optimizer=cpu_tree(optimizer.state_dict()) if optimizer is not None else None),out/'FAILED_partial.pt')
                term['retained_failure_checkpoint']=binding(out/'FAILED_partial.pt')
            except BaseException as partial_error: term['failure_retention_error']=str(partial_error)
    finally:
        if runtime is not None:
            try: runtime.close()
            except BaseException as error: term.update(completed=False,cleanup_error=str(error))
        term.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        save_new(out/'terminal_report.json',term)
    print(json.dumps(dict(completed=term['completed'],actual_updates=term['actual_updates'],terminal=binding(out/'terminal_report.json'))))
    return 0 if term['completed'] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('teacher-manifest','normalization-plan','trial-plan','preflight'):
        parser.add_argument('--'+name);parser.add_argument('--'+name+'-sha256')
    parser.add_argument('--freeze-plan-out');parser.add_argument('--out')
    parser.add_argument('--mode',choices=('inspect','preflight','train'),default='inspect')
    parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if not args.execute: os.environ['CUDA_VISIBLE_DEVICES']=''
    def ref(name):
        attr=name.replace('-','_');path=getattr(args,attr);digest=getattr(args,attr+'_sha256')
        require(path and digest,'Exact input reference required: '+name)
        return dict(path=str(Path(path).resolve()),sha256=digest)
    plan=expected_plan(ref('teacher-manifest'),ref('normalization-plan'));plan_ref=None
    if args.trial_plan:
        plan_ref=ref('trial-plan');require(read_bound(plan_ref)==plan,'Exact frozen plan changed')
    if not args.execute:
        result=dict(schema='clfa_direction_SFT_CPU_inspection_v1',valid=True,models_loaded=False,GPU_used=False,
            actual_updates=0,teacher_count=plan['teacher_count'],recipe=RECIPE,sampling=SAMPLING,
            training_authorized_by_manifest=plan['training_authorized_by_manifest'],preflight_UNet_forwards=55,
            preflight_probe_UNet_forwards=9,preflight_native_replay_UNet_forwards=46,preflight_backward_calls=2)
        if args.freeze_plan_out:
            out=scope(args.freeze_plan_out);out.mkdir(parents=True,exist_ok=False);save_new(out/'plan.json',plan)
            result['trial_plan']=binding(out/'plan.json');save_new(out/'CPU_inspection.json',result)
        print(json.dumps(result));return 0
    require(args.out and plan_ref and not args.freeze_plan_out,'Root execution needs frozen plan and exclusive output')
    return run(args,plan_ref,plan)


if __name__=='__main__': raise SystemExit(main())
