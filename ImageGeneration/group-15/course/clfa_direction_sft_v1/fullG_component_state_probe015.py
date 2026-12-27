"""Prepare 36 fixed-state component predictions of the completed010 final.

Default is metadata/file-byte inspection only. Root must separately freeze a
reviewed plan and explicitly authorize its source before any GPU execution.
No sampler, training, new noise, E extraction, VAE forward, or RGB generation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
NS = ROOT/'outputs/course/clfa_direction_sft_v1'
LEGACY = '/home/jihb/'+''.join(map(chr,(20154,24037,26234,33021,22823,20316,19994)))+'/'
SCHEMA = 'fullG_component_state_probe015_plan_v1'
TERMINAL = 'fullG_component_state_probe015_terminal_v1'
IDS = ('LP32_003','LP32_005')
TIMESTEPS = (400,950)
ORIGINS = ('qX003','qX005','qB')
SITES = ((64,2,320),(32,5,640),(16,8,1280),(8,11,1280))
ARMS = (('raw',False,False,None),('LoRAonly',True,False,None),
        ('spatial003',False,True,'LP32_003'),('spatial005',False,True,'LP32_005'),
        ('full003',True,True,'LP32_003'),('full005',True,True,'LP32_005'))
PINS = {
    'joint_plan':('LP66_joint_motion_capacity010_plan001/plan.json',
        '1e125b476ca2c6db9ab6eabc291a0438c2b749058932424bebebd4b4c76b0992'),
    'training_terminal':('LP66_joint_motion_capacity010_train001/terminal_report.json',
        'e78a724584fdc6e024e787644a6c5653704f201fb6c7ecb01f95c18291a9b6cb'),
    'fixed_plan':('LP66_spatial006_state_diagnostic007_plan002/plan.json',
        'da183e9a0e5133dfc4d8e0c16657c6400da6896c229e36eb4bf9b18feccfd70f'),
    'fixed_terminal':('LP66_spatial006_state_diagnostic007_run001/terminal_report.json',
        'f7f56ceb9199aa1d59b561dd83ee336a1288edc69bd7a173b5dc8193f44e31cf')}
FINAL_SHA = '9a7a5192421b9d758a36ebf3aff2d649b876987b20e6ba99564affa5e69f333f'
FIXED_SHA = '18384f114cb97ecee574e513a729db85bd122891ed3106f06b6f250f85104e6a'
BASE_SHA = '864170414b2263b3c463e66b262476a2ac195fe248a39cf895f1034a3f07ec52'
NATIVE_CODE = 'third_party/Face-Anonymization/ldm/modules/diffusionmodules/openaimodel.py'
NATIVE_SHA = 'c9fdf124dbbb32076846c0f47efd3fa1b9f0aa3db0d7c2514490758122e1ba59'
STATE_SHA = {
    '400':{'qX003':'6f87cf48abf9dfa81ab6e4875283f5f2d48a92bfba74f6b771eccda2cbcb0a15',
           'qX005':'4345480e2d9f3a8aee8ada37d35e328ca31b1cd4d6ffabba7e02d80f297034b6',
           'qB':'aedf09c74f1b87ed2b33d71417c53a1623760ed9ed9e4d4379d7eee0b3993a7f'},
    '950':{'qX003':'a6799b003aa87c856c488b6a0c2d759a0eb4843aa06429445b4c8acddcf2824f',
           'qX005':'119452576af34e9d9f24bbb606e92e05a75a252c21df69522f0d70be96aaf33d',
           'qB':'65fcd9a018d29054958cdb676f0c5add8de1f972aa09105ab6daff6a4cf3c0fb'}}
NOISE_SHA = {'400':'24e6041ae371de10f0f736e4080e59c110d1018bd898ae1b1e69840a8239612f',
             '950':'1cd3493fb5973cbf9dc108f9861462420c874ffc5a7d1f3f0c86938f4160381b'}
BUDGET = dict(UNet=36,states=6,arms_per_state=6,LoRA_on_UNet=18,LoRA_off_UNet=18,
    spatial_on_UNet=24,spatial_off_UNet=12,small_spatial_adapter_forwards=96,
    backwards=0,optimizer_objects=0,updates=0,images=0,sampling_steps=0,
    E_extractions=0,VAE_encodes=0,VAE_decodes=0,new_noise_draws=0)


def need(value,message):
    if not value: raise ValueError(message)


def local(value):
    name=str(value).replace('\\','/')
    if name.startswith(LEGACY): name=name[len(LEGACY):]
    p=Path(name);p=(p if p.is_absolute() else ROOT/p).resolve()
    need(p.is_relative_to(ROOT.resolve()),'Path must stay within project')
    return p


def binding(value):
    p=local(value);digest=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
    return dict(path=p.relative_to(ROOT.resolve()).as_posix(),sha256=digest.hexdigest())


def checked(ref):
    need(binding(ref['path'])['sha256']==ref['sha256'],'SHA mismatch: '+str(ref['path']))
    return local(ref['path'])


def read(ref): return json.loads(checked(ref).read_text(encoding='utf8'))


def same_ref(a,b):
    return a['sha256']==b['sha256'] and local(a['path'])==local(b['path'])


def save_new(path,value):
    with Path(path).open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def expected_plan(*,frozen=False):
    refs={name:dict(path=str(NS/namepath),sha256=digest) for name,(namepath,digest) in PINS.items()}
    joint=read(refs['joint_plan']);trained=read(refs['training_terminal'])
    fixed_plan=read(refs['fixed_plan']);fixed_terminal=read(refs['fixed_terminal'])
    need(joint['schema']=='joint_motion_capacity010_plan_v1' and joint['frozen'] is True
         and trained['schema']=='joint_motion_capacity010_terminal_v1'
         and trained['mode']=='train' and trained['completed'] is True
         and same_ref(trained['plan'],refs['joint_plan'])
         and trained['updates']==trained['microsteps']==trained['backwards']==512
         and trained['actual_UNet']==1026 and trained['final_checkpoint']['sha256']==FINAL_SHA
         and all(trained.get(k) is True for k in ('frozen_exact','cleanup_frozen','all_gradients_None'))
         and not any(k in trained for k in ('error','cleanup_error','artifact_error')),
         'Only genuine completed010 final permitted')
    need(fixed_plan['schema']=='spatial006_state_diagnostic007_plan_v1'
         and fixed_terminal['schema']=='spatial006_state_diagnostic007_terminal_v1'
         and fixed_terminal['completed'] is True and fixed_terminal['actual_UNet']==18
         and fixed_terminal['updates']==fixed_terminal['backwards']==0
         and fixed_terminal['frozen_exact'] is True and fixed_terminal['all_gradients_None'] is True
         and fixed_terminal['trainables_flags_callables_restored'] is True
         and same_ref(fixed_terminal['plan'],refs['fixed_plan'])
         and fixed_terminal['actual_tensors']['sha256']==FIXED_SHA,
         'Only completed007 saved states permitted')
    need(same_ref(joint['source_plan'],fixed_plan['experiment_plan'])
         and joint['shared_B_conditioning']==fixed_plan['native_B_conditioning']
         and trained['frozen_before']==fixed_terminal['frozen_before']==BASE_SHA,
         'Same original base/B/source required')
    source=read(joint['source_plan']);records=joint['records'];motion=source['motion_records']
    need([r['candidate_id'] for r in records]==[r['candidate_id'] for r in motion]==list(IDS)
         and all(r['split']=='train' for r in records)
         and records[0]['prepared_B_conditioning']==records[1]['prepared_B_conditioning']
         and records[0]['expected_pair_trace']==records[1]['expected_pair_trace'],
         'Exactly same-B two TRAIN records required')
    need(fixed_plan['timesteps']==list(TIMESTEPS) and fixed_plan['origins']==list(ORIGINS),
         'Only six existing states')
    code=dict(joint['code']);code[NATIVE_CODE]=dict(path=NATIVE_CODE,sha256=NATIVE_SHA)
    code['course/clfa_direction_sft_v1/branch_probe001.py']=binding('course/clfa_direction_sft_v1/branch_probe001.py')
    code['course/clfa_direction_sft_v1/training.py']=binding('course/clfa_direction_sft_v1/training.py')
    code['course/clfa_direction_sft_v1/fullG_component_state_probe015.py']=binding(__file__)
    for ref in code.values():checked(ref)
    for ref in (trained['final_checkpoint'],fixed_terminal['actual_tensors'],joint['shared_B_conditioning']):checked(ref)
    for row in motion:checked(row['condition'])
    # Keep original remote references for010's strict terminal/sidecar loader.
    terminal_ref=dict(path=str(Path(trained['final_checkpoint']['path']).with_name('terminal_report.json')),
                      sha256=PINS['training_terminal'][1])
    return dict(schema=SCHEMA,frozen=frozen,source=binding(__file__),code=code,
        training_plan=trained['plan'],training_terminal=terminal_ref,checkpoint=trained['final_checkpoint'],
        source_plan=joint['source_plan'],assets_plan=source['training_plan'],B_record=records[0],
        fixed_plan=fixed_terminal['plan'],fixed_terminal=refs['fixed_terminal'],
        fixed_tensors=fixed_terminal['actual_tensors'],conditions=motion,
        target_latent_sha256=fixed_plan['target_latent_sha256'],state_sha256=STATE_SHA,noise_sha256=NOISE_SHA,
        frozen_base_fingerprint=BASE_SHA,expected_loaded_trainable_hashes=trained['final_trainable_hashes'],
        candidate_ids=list(IDS),timesteps=list(TIMESTEPS),origins=list(ORIGINS),
        arms=[dict(name=n,lora_on=l,spatial_on=s,candidate_id=cid) for n,l,s,cid in ARMS],budget=BUDGET,
        setup='Existing Runtime/private adapter initialization occurs before strict final load; no experimental noise draw',
        existing_007_states_reused_without_q_sample=True,independent_LoRA_and_spatial_switches=True,
        no_teacher_archive_or_RGB_file_read=True,teacher_latents_are_saved_diagnostic_references_only=True,
        cached_B_archive_includes_historical_RGB_tensor=True,only_B_concat_is_used_as_model_context=True,
        frozen_E=True,test_or_val_used=False,automatic_execution=False,quality_improvement_claimed=False,
        measurement='FP32 saved ideal epsilon operation order; CPU FP64 summary reductions',
        native_and_residual_RMS='block[-1] and scale head read-only hooks; no extra adapter/model forward',
        limits=[
            'Six known fixed states/two TRAIN actions/one B/current010 final only; not a sampled image result.',
            'Nonzero conditional differences are not proof of useful semantic motion.',
            'LoRA on/off intervention can change local conditional responses; ablated arms were not separately trained.',
            'Ablation changes do not uniquely establish historical optimizer interference or a unique training root cause.',
            'No naturalness, generalization, privacy, or automatic next-training conclusion follows.'])


def scope_state(runtime,named):
    return dict(flags=tuple(m.enabled for m in runtime.spatial_route.native_lora.values()),
        forwards={s:('forward' in b.__dict__,b.__dict__.get('forward')) for s,b in runtime.spatial_route.sites.items()},
        parameters={n:(p._version,p.requires_grad,p.grad is None) for n,p in named.items()},
        bound=runtime.spatial_route._bound,sampling=runtime.sampling)


def predict_components(runtime,named,prepared,maps,state,timestep,*,lora_on,spatial_on,slot,outputs):
    from course.diffusion_sft_v1.lora import enabled
    from course.clfa_direction_sft_v1.runtime import tensor_sha
    torch=runtime.torch;runtime._installed();runtime.check_frozen()
    need(not torch.is_grad_enabled() and type(lora_on) is type(spatial_on) is bool,
         'Component controls require explicit booleans and no_grad')
    need(state.shape==(1,4,64,64) and state.dtype==torch.float32 and state.device==runtime.empty.device
         and not state.requires_grad and bool(state.isfinite().all())
         and timestep.shape==(1,) and timestep.dtype==torch.long and timestep.device==state.device,
         'Explicit saved detached state/timestep required')
    hashes,selected=runtime._maps(maps,weights_on=spatial_on,batch=1)
    traces=[];inputs=[];projections=[];rms={};handles=[];hook_baselines={}
    head_hits={str(s):0 for s,_,_ in SITES}
    before=scope_state(runtime,named);calls=runtime.unet_calls
    slot.update(status='attempted',lora_on=lora_on,spatial_on=spatial_on,
        audit=dict(native_input_traces=inputs,spatial_site_traces=traces,projection_traces=projections,
                   site_RMS=rms,spatial_head_forward_hits=head_hits,map_row_sha256=hashes,actual_UNet=0))

    def hook(module,kind,function):
        key=(id(module),kind)
        if key not in hook_baselines:
            attr='_forward_pre_hooks' if kind=='pre' else '_forward_hooks'
            hook_baselines[key]=(module,attr,tuple(getattr(module,attr)))
        handles.append(module.register_forward_pre_hook(function) if kind=='pre' else module.register_forward_hook(function))

    def native_observer(scale,channels):
        def observe(module,args,value):
            need(str(scale) not in rms and value.shape==(1,channels,scale,scale),
                 'Exactly one native last-child output per site')
            result=float(value.detach().double().square().mean().sqrt().cpu())
            need(math.isfinite(result),'Nonfinite native RMS')
            rms[str(scale)]=dict(native_RMS=result,native_dtype=str(value.dtype),native_hits=1,
                native_shape=list(value.shape),residual_hits=0,residual_RMS=None,R_to_native_RMS_ratio=None)
        return observe

    def residual_observer(scale,channels):
        def observe(module,args,value):
            head_hits[str(scale)]+=1
            row=rms[str(scale)]
            need(head_hits[str(scale)]==1 and row['residual_hits']==0 and value.shape==(1,channels,scale,scale)
                 and value.dtype==torch.float32,'Exactly one FP32 spatial head per enabled site')
            native_dtype=getattr(torch,row['native_dtype'].removeprefix('torch.'))
            result=float(value.detach().to(dtype=native_dtype).double().square().mean().sqrt().cpu())
            need(math.isfinite(result),'Nonfinite native-cast residual RMS')
            row.update(residual_hits=1,residual_RMS=result,
                R_to_native_RMS_ratio=result/row['native_RMS'] if row['native_RMS'] else None)
        return observe

    try:
        handles.append(runtime._native_input_hook(prepared,batch=1,weights_on=lora_on,records=inputs,
            expected_state=state,expected_timestep=timestep))
        for name,module in runtime.spatial_route.native_lora.items():
            def observe_projection(item,args,name=name):
                need(item.enabled is lora_on,'Actual LoRA projection flag differs')
                projections.append(dict(name=name,enabled=item.enabled))
            hook(module,'pre',observe_projection)
        for scale,index,channels in SITES:
            block=runtime.spatial_route.sites[scale]
            need(type(block).__name__=='TimestepEmbedSequential' and len(block)>0,
                 'Pinned native sequential topology required for last-child observation')
            hook(block[-1],'post',native_observer(scale,channels))
            hook(runtime.spatial_route.adapter.heads[str(scale)],'post',residual_observer(scale,channels))
        with enabled(runtime.model,lora_on), runtime.spatial_route.bind(selected,enabled=spatial_on,trace=traces):
            value=runtime.model.apply_model(state,timestep,runtime.condition(prepared,state.device))
        # Retain an actually returned tensor even if a later trace/closure gate fails.
        outputs[slot['arm']]=value.detach().cpu().clone()
        need(runtime.unet_calls-calls==len(inputs)==1 and value.shape==state.shape
             and not value.requires_grad and bool(value.isfinite().all()),'Exactly one finite epsilon prediction')
        need(len(projections)==128 and {r['name'] for r in projections}==set(runtime.spatial_route.native_lora)
             and all(r['enabled'] is lora_on for r in projections),'All128 actual projections required once')
        expected=list(SITES) if spatial_on else []
        need(len(traces)==len(expected),'Actual spatial invocation budget')
        for row,(scale,index,channels) in zip(traces,expected):
            need(row['site']==f'input_blocks.{index}' and row['scale']==scale
                 and row['map_shape']==[1,42,scale,scale] and row['native_shape']==[1,channels,scale,scale]
                 and row['explicit_checkpoint_map'] is True
                 and row['actual_captured_map_sha256']==hashes[scale]
                 and row['actual_captured_map_row_sha256']==[hashes[scale]]
                 and row['actual_map_rows_identical'] is True and row['native_projection_count']==128
                 and row['native_lora_enabled_all'] is lora_on,'Actual independent spatial/LoRA route changed')
        need(set(rms)=={str(s) for s,_,_ in SITES},'All four native RMS observations required')
        for row in rms.values():
            need(row['residual_hits']==int(spatial_on),'Actual spatial head hit count')
            if not spatial_on:row.update(residual_RMS=0.,R_to_native_RMS_ratio=0. if row['native_RMS'] else None)
        slot['audit'].update(state_sha256=tensor_sha(state),B_concat_sha256=tensor_sha(prepared['B_concat']),
            empty_text_sha256=tensor_sha(runtime.empty),timestep=[int(x) for x in timestep.cpu()],
            actual_UNet=runtime.unet_calls-calls,spatial_adapter_forwards=sum(head_hits.values()),status='completed')
        slot.update(status='completed',prediction_sha256=tensor_sha(value))
        return outputs[slot['arm']]
    except BaseException as error:
        slot.update(status='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        slot['audit']['status']='failed'
        raise
    finally:
        for handle in reversed(handles):handle.remove()
        need(all(tuple(getattr(m,a))==previous for m,a,previous in hook_baselines.values()),
             'Per-arm observation hooks did not restore')
        slot['audit']['actual_UNet']=runtime.unet_calls-calls
        slot['audit']['spatial_adapter_forwards']=sum(head_hits.values())
        need(scope_state(runtime,named)==before,'Per-arm flags/callables/parameter versions did not restore')
        runtime.check_frozen()


def vector_stats(predicted,target):
    p=predicted.double();z=target.double();pp=float(p.square().sum());zz=float(z.square().sum())
    dot=float((p*z).sum());error=float((p-z).square().sum())
    return dict(RMS=math.sqrt(float(p.square().mean())),target_RMS=math.sqrt(float(z.square().mean())),
        norm_ratio=math.sqrt(pp/zz) if zz else None,cosine=dot/math.sqrt(pp*zz) if pp and zz else None,
        signed_target_projection=dot/zz if zz else None,normalized_MSE=error/zz if zz else None)


def measure_state(predictions,targets,latents,a,s,old_raw):
    e0,eL,eS3,eS5,eF3,eF5=[predictions[n] for n,_,_,_ in ARMS]
    dS=eS3-eS5;dF=eF3-eF5;dI=dF-dS;target=latents[IDS[0]]-latents[IDS[1]]
    L=eL-e0;S3=eS3-e0;S5=eS5-e0;I3=eF3-eL-eS3+e0;I5=eF5-eL-eS5+e0
    rms=lambda x:math.sqrt(float(x.double().square().mean()))
    report=dict(teacher_epsilon_MSE={arm:{cid:float((v.double()-target_eps.double()).square().mean())
        for cid,target_eps in targets.items()} for arm,v in predictions.items()},
        spatial_delta=vector_stats(-(s/a)*dS,target),full_delta=vector_stats(-(s/a)*dF,target),
        interaction_delta=vector_stats(-(s/a)*dI,target),full_vs_spatial_epsilon_delta=vector_stats(dF,dS),
        common_LoRA_RMS=rms(L),spatial_RMS={'003':rms(S3),'005':rms(S5)},
        interaction_RMS={'003':rms(I3),'005':rms(I5)},
        reconstruction_max_abs={'003':float((eF3-e0-L-S3-I3).abs().max()),
                                '005':float((eF5-e0-L-S5-I5).abs().max())},
        interaction_delta_reconstruction_max_abs=float((dI-(I3-I5)).abs().max()),
        old007_raw_replay=dict(exact=bool(e0.equal(old_raw)),max_abs=float((e0-old_raw).abs().max())),
        scope='Fixed-state component intervention; no semantic, image, or unique historical training-cause claim')
    return report


def execute(plan_ref,output,root_authorized_source_sha):
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
         and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
         and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True',
         'Only root GPU0/original ResourceGuard environment may execute')
    plan=read(plan_ref);need(plan==expected_plan(frozen=True),'Frozen015 input/source/budget changed')
    need(root_authorized_source_sha==binding(__file__)['sha256'],'Root must authorize this exact source')
    out=local(output);need(out.parent==NS.resolve() and not out.exists(),'Exclusive direct output required');out.mkdir()
    slots=[dict(timestep=t,origin=o,arm=n,lora_on=l,spatial_on=s,candidate_id=cid,status='unattempted')
        for t in TIMESTEPS for o in ORIGINS for n,l,s,cid in ARMS]
    report=dict(schema=TERMINAL,plan=plan_ref,completed=False,pid=os.getpid(),records=slots,
        started_utc=datetime.now(timezone.utc).isoformat(),actual_UNet=0,backwards=0,updates=0,
        optimizer_created=False,E_extractions=0,VAE_encodes=0,VAE_decodes=0,images=0,sampling_steps=0,
        new_noise_draws=0,test_or_val_used=False,automatic_followup=False,state_summaries=[],source=plan['source'])
    save_new(out/'execution_plan.json',dict(report))
    started=time.monotonic();runtime=None;named={};snapshot=None;before=None;torch=None;forbidden_hooks=[]
    files={ref['path']:ref['sha256'] for ref in (plan['checkpoint'],plan['training_terminal'],
        plan['fixed_tensors'],plan['fixed_plan'],plan['fixed_terminal'],plan['B_record']['prepared_B_conditioning'],
        *[row['condition'] for row in plan['conditions']])}
    payload=dict(schema='fullG_component_state_probe015_actual_tensors_v1',plan=plan_ref,timesteps={})
    rng_cpu=None;rng_cuda=None
    try:
        import torch as torch_module
        torch=torch_module
        from course.clfa_direction_sft_v1 import joint_motion_capacity010 as joint
        from course.clfa_direction_sft_v1 import branch_probe001 as branch
        from course.clfa_direction_sft_v1 import training as helpers
        from course.clfa_direction_sft_v1.lp_spatial_condition006 import experiment
        from course.clfa_direction_sft_v1.lp_spatial_condition006.runtime import Runtime
        from course.clfa_direction_sft_v1.runtime import tensor_sha
        trained=joint.validate_training(plan['training_terminal'],plan['checkpoint'],plan['training_plan'])
        fixed=torch.load(checked(plan['fixed_tensors']),map_location='cpu',weights_only=True)
        need(fixed['schema']=='spatial006_state_diagnostic007_actual_tensors_v1'
             and same_ref(fixed['plan'],plan['fixed_plan']) and set(fixed['timesteps'])=={'400','950'}
             and set(fixed['target_latents'])==set(IDS),'Exact saved007 payload required')
        latents=fixed['target_latents']
        need({cid:tensor_sha(z) for cid,z in latents.items()}==plan['target_latent_sha256'],
             'Saved007 teacher reference hash changed')
        runtime=Runtime(out/'runtime',read(plan['assets_plan'])['assets'])
        named=runtime.install_trainables(seed=20261030)
        joint.load_checkpoint(runtime,named,plan['checkpoint'],plan['training_plan'],trained)
        need(experiment.hashes(named)==plan['expected_loaded_trainable_hashes'],'Actual strict010 final load')
        snapshot=runtime._sample_snapshot()
        with runtime.guard.work('component015_frozen_before',gpu_compute=False):before=helpers.fingerprint(runtime,named)
        need(before==plan['frozen_base_fingerprint'],'Same original frozen base required')
        prepared=branch.load_B(runtime,plan['B_record'])
        need(tensor_sha(prepared['B_concat'])==fixed['B_concat_sha256']
             and torch.equal(prepared['B_latent'],fixed['B_latent'])
             and tensor_sha(runtime.empty)==plan['B_record']['expected_pair_trace']['empty_text_sha256'],
             'Exactly same B/empty context as stored states')
        source=read(plan['source_plan']);entries=experiment.load_motion_maps(source)
        map_hashes={e['candidate_id']:e['map_tensor_hashes'] for e in entries}
        need(map_hashes==fixed['map_hashes'],'Actual motion maps must equal original007 maps')
        maps={e['candidate_id']:{s:v.to(runtime.empty.device).detach() for s,v in e['maps'].items()} for e in entries}
        report.update(frozen_before=before,checkpoint_load_exact=True,loaded_trainable_hashes=experiment.hashes(named),
            B_concat_sha256=tensor_sha(prepared['B_concat']),empty_text_sha256=tensor_sha(runtime.empty),
            actual_map_hashes=map_hashes,full_G_loaded=True,E_loaded=False,setup_initialization_disclosed=True)

        def forbid_vae(kind):
            def forbid(module,args):
                report[kind]+=1;raise ValueError('VAE forwarding forbidden in015')
            return forbid
        forbidden_hooks.append(runtime.model.first_stage_model.encoder.register_forward_pre_hook(forbid_vae('VAE_encodes')))
        forbidden_hooks.append(runtime.model.first_stage_model.decoder.register_forward_pre_hook(forbid_vae('VAE_decodes')))
        rng_cpu=torch.get_rng_state().clone();rng_cuda=torch.cuda.get_rng_state(0).clone()
        payload.update(target_latents=latents,map_hashes=map_hashes,B_concat_sha256=fixed['B_concat_sha256'])
        with torch.no_grad():
            for timestep in TIMESTEPS:
                key=str(timestep);group=fixed['timesteps'][key];a=group['a'];s=group['s']
                need(tensor_sha(group['noise'])==plan['noise_sha256'][key]
                     and torch.equal(a,runtime.model.sqrt_alphas_cumprod[timestep].detach().cpu())
                     and torch.equal(s,runtime.model.sqrt_one_minus_alphas_cumprod[timestep].detach().cpu())
                     and torch.equal(group['alpha_bar'],runtime.model.alphas_cumprod[timestep].detach().cpu()),
                     'Stored noise and actual alpha buffers must be exact')
                need(set(group['origins'])==set(ORIGINS),'Exactly three stored origins')
                new_group=dict(noise=group['noise'],a=a,s=s,alpha_bar=group['alpha_bar'],origins={})
                payload['timesteps'][key]=new_group
                t=torch.tensor([timestep],device=runtime.empty.device,dtype=torch.long)
                for origin in ORIGINS:
                    saved=group['origins'][origin];state_cpu=saved['state'];targets=saved['teacher_epsilon_targets']
                    need(tensor_sha(state_cpu)==plan['state_sha256'][key][origin]
                         and state_cpu.shape==(1,4,64,64) and state_cpu.dtype==torch.float32
                         and not state_cpu.requires_grad and bool(state_cpu.isfinite().all())
                         and all(torch.equal(targets[cid],(state_cpu-a*latents[cid])/s) for cid in IDS),
                         'Saved state and both teacher-specific targets required; qB noise is not target')
                    actual=dict(state=state_cpu,teacher_epsilon_targets=targets,predictions={})
                    new_group['origins'][origin]=actual;state=state_cpu.to(runtime.empty.device)
                    for arm,lora_on,spatial_on,cid in ARMS:
                        slot=next(r for r in slots if (r['timestep'],r['origin'],r['arm'])==(timestep,origin,arm))
                        slot.update(state_sha256=tensor_sha(state_cpu),noise_sha256=tensor_sha(group['noise']))
                        with runtime.guard.work(f'component015_{timestep}_{origin}_{arm}'):
                            actual['predictions'][arm]=predict_components(runtime,named,prepared,
                                maps[cid] if spatial_on else None,state,t,lora_on=lora_on,spatial_on=spatial_on,
                                slot=slot,outputs=actual['predictions'])
                    report['state_summaries'].append(dict(timestep=timestep,origin=origin,
                        **measure_state(actual['predictions'],targets,latents,a,s,saved['predictions']['raw_G0'])))
        need(runtime.unet_calls==36 and all(r['status']=='completed' for r in slots)
             and sum(r['audit']['spatial_adapter_forwards'] for r in slots)==96
             and report['VAE_encodes']==report['VAE_decodes']==0,'Exact finite36UNet/96spatial/0VAE budget')
        need(torch.equal(rng_cpu,torch.get_rng_state()) and torch.equal(rng_cuda,torch.cuda.get_rng_state(0)),
             'Fixed-state component forwarding consumed RNG')
        report.update(completed=True,RNG_unchanged=True,small_spatial_adapter_forwards=96)
    except BaseException as error:
        report.update(completed=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        for slot in slots:
            if slot['status']=='attempted':slot.update(status='failed',error=report['error'])
    finally:
        for handle in reversed(forbidden_hooks):handle.remove()
        report['VAE_forbidden_hooks_removed']=True
        if runtime is not None:
            report['actual_UNet']=runtime.unet_calls
            report['small_spatial_adapter_forwards']=sum(r.get('audit',{}).get('spatial_adapter_forwards',0) for r in slots)
            report['spatial_site_entries']=sum(len(r.get('audit',{}).get('spatial_site_traces',[])) for r in slots)
            try:
                need(snapshot is not None,'Strictly loaded checkpoint snapshot required for closure')
                runtime._assert_sample_restored(snapshot)
                with runtime.guard.work('component015_frozen_after',gpu_compute=False):after=helpers.fingerprint(runtime,named)
                need(before==after==plan['frozen_base_fingerprint'],'Frozen base changed')
                need(experiment.hashes(named)==plan['expected_loaded_trainable_hashes']
                     and all(p.grad is None for p in runtime.model.parameters()),'Final266/gradNone changed')
                need(all(binding(p)['sha256']==digest for p,digest in files.items()),'Input file bytes changed')
                if rng_cpu is not None:
                    need(torch.equal(rng_cpu,torch.get_rng_state()) and torch.equal(rng_cuda,torch.cuda.get_rng_state(0)),
                         'Post-load RNG changed')
                report.update(frozen_after=after,frozen_exact=True,common_checkpoint_unchanged=True,
                    trainables_flags_callables_restored=True,all_gradients_None=True,files_unchanged=True,
                    RNG_unchanged=rng_cpu is not None)
            except BaseException as error:
                report.update(completed=False,cleanup_error=type(error).__name__+': '+str(error),
                    cleanup_traceback=traceback.format_exc())
            try:runtime.close();report['runtime_closed']=True
            except BaseException as error:report.update(completed=False,runtime_close_error=type(error).__name__+': '+str(error))
        if torch is not None:
            try:
                archive=out/'actual_tensors.pt';torch.save(payload,archive)
                report.update(actual_tensors=binding(archive),partial_tensors_retained=not report['completed'])
            except BaseException as error:report.update(completed=False,artifact_error=type(error).__name__+': '+str(error))
        report.update(completed_predictions=sum(r['status']=='completed' for r in slots),
            failed_predictions=sum(r['status']=='failed' for r in slots),
            unattempted_predictions=sum(r['status']=='unattempted' for r in slots),
            finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        save_new(out/'terminal_report.json',report)
    return report,binding(out/'terminal_report.json')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--freeze-plan',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--plan-sha')
    parser.add_argument('--root-authorized-source-sha');parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    need(not(args.execute and args.freeze_plan),'Preparation and execution are separate')
    if args.execute:
        need(args.plan and args.plan_sha and args.out and args.root_authorized_source_sha,
             'Explicit reviewed frozen plan, source authorization and output required')
        report,ref=execute(dict(path=str(args.plan),sha256=args.plan_sha),args.out,args.root_authorized_source_sha)
        print(json.dumps(dict(completed=report['completed'],terminal=ref,actual_UNet=report['actual_UNet'])))
        return 0 if report['completed'] else 1
    preview=expected_plan(frozen=False)
    need('torch' not in sys.modules,'Default must not import tensor libraries or models')
    result=dict(prepared_only=True,source=preview['source'],budget=BUDGET,plan_preview=preview,
        torch_imported=False,models_loaded=False,UNet_forwards=0,small_adapter_forwards=0,
        GPU_used=False,formal_plan_frozen=False,automatic_execution=False)
    if args.freeze_plan:
        out=local(args.freeze_plan);need(out.parent==NS.resolve() and not out.exists(),'Exclusive direct plan output')
        out.mkdir();save_new(out/'plan.json',expected_plan(frozen=True))
        result=dict(prepared_only=True,plan=binding(out/'plan.json'),source=preview['source'],budget=BUDGET,
            torch_imported=False,models_loaded=False,GPU_used=False,formal_plan_frozen=True,automatic_execution=False)
    print(json.dumps(result,ensure_ascii=True,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
