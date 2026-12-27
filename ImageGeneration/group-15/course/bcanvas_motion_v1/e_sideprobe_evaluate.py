"""Fixed four TRAIN examples, two seeds, exactly ten unique generated C.

CPU inspection/freezing is the default. Only root may instantiate the GPU
runtime. G0 is genuinely sampled once per seed and reused across four E cases.
This is a capability diagnostic on training sources, never generalization.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from .common import ROOT,NAMESPACE,binding,read_bound,require,save_new,sha
from .e_sideprobe_runtime import Runtime,PROMPT

SCHEMA='bcanvas_E_sideprobe_paired_train4_evaluation_v1'
PROTOCOL_SCHEMA='bcanvas_E_sideprobe_train4_two_seed_evaluation_protocol_v1'
SOURCE_IDS=['LP32_013','LP32_005','LP32_003','LP32_021']
SEEDS=[20261030,20261031]
ROOT_TEACHER_REVIEW=dict(path=str(NAMESPACE/'E_sideprobe_teacher_root_review001/review.json'),
    sha256='e8c20bccfe5501fb1cebc58478ba4dfedaef60f2c984ab05ecf564641f740ea5')


def trainer_module():
    from . import e_sideprobe_train_v2
    return e_sideprobe_train_v2


def evaluation_code():
    return {**trainer_module().code_bindings(),
        **{name:binding(ROOT/name) for name in
           ('course/bcanvas_motion_v1/e_sideprobe_evaluate.py',
            'course/bcanvas_motion_v1/e_sideprobe_score.py',
            'tools/publish_E_sideprobe_native.py')}}


def expected_protocol(trial_ref):
    trainer=trainer_module();plan,_,sources=trainer.validate_trial_plan(trial_ref)
    require([r['candidate_id'] for r in sources]==SOURCE_IDS and all(r['b_id']=='B01' for r in sources)
        and plan['root_four_teacher_review']==ROOT_TEACHER_REVIEW,'Only the reviewed same-B TRAIN4 are allowed')
    require(trainer.SAMPLING_PROTOCOL['seeds']==SEEDS and trainer.SAMPLING_PROTOCOL['maximum_unique_C']==10
        and trainer.SAMPLING_PROTOCOL['shared_G0_per_seed']==1,'Fixed10 unique-C sampling scope required')
    from .common import image_check
    for row in sources:
        image_check(row['A']);image_check(row['teacher'])
    return dict(schema=PROTOCOL_SCHEMA,frozen=True,trial_plan=trial_ref,
        selected_sources=sources,sampling_protocol=trainer.SAMPLING_PROTOCOL,evaluation_code=evaluation_code(),
        fixed_distinct_training_sources=4,seeds=SEEDS,unique_G0_per_seed=1,unique_Gtheta_per_seed=4,
        unique_generated_C_budget=10,sampling_batch2_UNet_call_budget=460,
        reload_control_calls_counted_separately=True,source_seed_pair_denominator=8,
        native_A_Xprime_sharedG0_Gtheta_panels=8,shared_G0_roles_visible=True,
        hidden_role_blindness_claimed=False,all_AI_native_reviews_frozen_before_numeric_scoring=True,
        no_replacements_or_extra_seeds=True,failures_retained=True,
        exposure='Four actual training examples under fixed inference noise, not a validation/generalization experiment',
        quality_improvement_claimed=False,automatic_training=False)


def validate_protocol(reference):
    protocol=read_bound(reference)
    require(protocol.get('schema')==PROTOCOL_SCHEMA and protocol==expected_protocol(protocol['trial_plan']),
        'Exact independently frozen continuous-E evaluation protocol/code/source bytes required')
    plan,manifest,sources=trainer_module().validate_trial_plan(protocol['trial_plan'])
    return protocol,plan,manifest,sources


def validate_final(checkpoint_ref,terminal_ref,protocol):
    trainer=trainer_module();terminal=read_bound(terminal_ref)
    require(sha(checkpoint_ref['path'])==checkpoint_ref['sha256']
        and Path(checkpoint_ref['path']).parent==Path(terminal_ref['path']).parent
        and Path(checkpoint_ref['path']).name=='final.pt','Exact completed run final checkpoint required')
    require(terminal.get('schema')==trainer.TERMINAL_SCHEMA and terminal.get('completed') is True
        and terminal.get('mode')=='train' and terminal.get('trial_plan')==protocol['trial_plan']
        and terminal.get('code')==trainer.code_bindings() and terminal.get('recipe')==trainer.RECIPE
        and terminal.get('student_training_protocol')==trainer.STUDENT_PROTOCOL
        and terminal.get('sampling_protocol')==trainer.SAMPLING_PROTOCOL
        and terminal.get('final_checkpoint')==checkpoint_ref and terminal.get('actual_updates')==20
        and terminal.get('microsteps')==80 and terminal.get('accumulation_pending_microbatches')==0
        and terminal.get('changed_trainable_tensors')==8
        and terminal.get('frozen_G0_E_text_parser_bytes_exact') is True
        and not any(k in terminal for k in ('error','cleanup_error')),
        'Only genuine completed current20-update continuous-E training unlocks evaluation')
    return terminal


def shared_text_view(trace):
    keys=('ordinal','timestep','actual_context_shape','CFG_batch_order',
          'unconditional_embedding_sha256','positive_embedding_sha256',
          'actual_B_concat_matches_both_halves','actual_context_matches_cached')
    return [{k:r[k] for k in keys} for r in trace]


def matching_pair(base,student):
    if base.get('status')!='generated' or student.get('status')!='generated':return False
    return (base['seed']==student['seed']
        and base['initial_latent_sha256']==student['initial_latent_sha256']
        and base['step_noise_sha256']==student['step_noise_sha256']
        and shared_text_view(read_bound(base['actual_UNet_text']))
            ==shared_text_view(read_bound(student['actual_UNet_text'])))


def sample_one(runtime,prepared,source,seed,role,out,named,versions):
    """One unique inference. Failed outputs remain recorded, never substituted."""
    import numpy as np
    from PIL import Image
    from .runtime import tensor_sha
    trainer=trainer_module();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    branch_on=role=='Gtheta'
    E=prepared['E63'].to(runtime.empty.device).detach()
    raw_sha=tensor_sha(E);row_sha=tensor_sha(E.repeat(2,1))
    normalized=runtime.torch.cat(runtime.e_branch.normalized(E),dim=1)
    require(E.shape==normalized.shape==(1,63),'Exact single source E63 required')
    receipt=dict(schema='bcanvas_E_sideprobe_unique_C_receipt_v1',directory=str(out),
        candidate_id=source['candidate_id'] if branch_on else 'shared_G0',
        sample_id=source['sample_id'] if branch_on else None,b_id='B01',seed=seed,model_role=role,
        status='failed',branch_enabled=branch_on,LoRA_enabled=False,motion_time_adapter_enabled=False,
        source_E_used_by_G=branch_on,prepared_E_is_only_unused_bookkeeping_for_G0=not branch_on,
        E63_sha256=raw_sha,E_CFG_rows_sha256=row_sha,normalized_E63_sha256=tensor_sha(normalized),
        positive_prompt=PROMPT,unconditional_text='',actual_CFG=4.,external_guidance='off',
        loaded_checkpoint_training_updates=20,evaluation_optimizer_updates=0,
        prepared=binding(prepared['directory']/'prepared.json'),A_RGB_in_G=False,teacher_inference_used=False)
    runtime.trace=[];runtime.text_trace=[];runtime.E_trace=[];runtime.E_condition_audit=None
    try:
        with runtime.guard.work('E_sideprobe_'+str(seed)+'_'+receipt['candidate_id']+'_'+role),runtime.torch.no_grad():
            latent,initial_sha,trace=runtime.sample(prepared,seed,'off',branch_on=branch_on)
            image=(runtime.model.decode_first_stage(latent).clamp(-1,1)[0]+1)/2
            pixels=(image.permute(1,2,0).cpu().numpy()*255+.5).clip(0,255).astype(np.uint8)
            Image.fromarray(pixels).save(out/'C.png');receipt['output']=binding(out/'C.png')
            trainer.assert_frozen(runtime,named)
            require(all(p._version==v and p.grad is None for p,v in versions),
                'Evaluation changed the trained sidebranch')
        require(len(trace)==len(runtime.text_trace)==46
            and len(runtime.E_trace)==(46 if branch_on else 0),'Exact46 text and E observations required')
        save_new(out/'guidance.json',trace)
        save_new(out/'actual_UNet_text.json',runtime.text_trace)
        save_new(out/'actual_middle_E.json',runtime.E_trace)
        require(isinstance(runtime.E_condition_audit,dict),'Actual E token snapshot missing')
        save_new(out/'actual_E_token_snapshot.json',runtime.E_condition_audit)
        receipt.update(status='generated',actual_steps=46,
            guidance_trace=binding(out/'guidance.json'),actual_UNet_text=binding(out/'actual_UNet_text.json'),
            actual_middle_E=binding(out/'actual_middle_E.json'),
            actual_E_token_snapshot=binding(out/'actual_E_token_snapshot.json'),initial_latent_sha256=initial_sha,
            latent_sha256=tensor_sha(latent),pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
            step_noise_sha256=[r['step_noise_sha256'] for r in trace])
    except BaseException as error:
        receipt.update(status='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        for name,value in [('guidance',runtime.trace),('UNet_text',runtime.text_trace),('middle_E',runtime.E_trace)]:
            if value:save_new(out/('partial_'+name+'.json'),value)
        if isinstance(runtime.E_condition_audit,dict):
            path=out/'partial_E_token_snapshot.json';save_new(path,runtime.E_condition_audit)
            receipt['partial_actual_E_token_snapshot']=binding(path)
        save_new(out/'receipt.json',receipt)
        if isinstance(error,(KeyboardInterrupt,SystemExit)) or 'out of memory' in str(error).lower():raise
        return receipt
    save_new(out/'receipt.json',receipt)
    return receipt


def audit_E_snapshot(snapshot,receipt,source,normalization):
    import torch
    from .runtime import tensor_sha
    require(snapshot.get('schema')=='bcanvas_E_sideprobe_actual_E_token_snapshot_v1'
        and snapshot.get('actual_computation_before_sampling') is True
        and snapshot.get('raw_E_sha256')==receipt['E_CFG_rows_sha256']
        and snapshot.get('raw_E_row_sha256')==[source['tensor_sha256']['E63']]*2
        and snapshot.get('normalized_E_row_sha256')==[receipt['normalized_E63_sha256']]*2
        and snapshot.get('token_shape')==[2,6,1024]
        and snapshot.get('K_shape')==snapshot.get('V_shape')==[2,6,1280]
        and snapshot.get('mean_sha256')==tensor_sha(torch.tensor(normalization['mean_fp32'],dtype=torch.float32))
        and snapshot.get('group_rms_sha256')==tensor_sha(torch.tensor(normalization['group_rms_fp32'],dtype=torch.float32))
        and snapshot.get('branch_enabled_for_sampling')==receipt['branch_enabled']
        and snapshot.get('snapshot_is_not_a_claim_of_every_step_query_or_attention_equality') is True,
        'Actual E normalization/token snapshot differs from the source/TRAIN-only buffers')
    require(all(isinstance(snapshot.get(k),str) and len(snapshot[k])==64 for k in
        ('normalized_E_sha256','tokens_sha256','K_sha256','V_sha256')),'Actual token/K/V hashes missing')


def audit_arm(receipt,source,seed,role,texts,normalization):
    require(receipt['schema']=='bcanvas_E_sideprobe_unique_C_receipt_v1'
        and receipt['seed']==seed and receipt['model_role']==role and receipt['b_id']=='B01'
        and receipt['branch_enabled']==(role=='Gtheta') and receipt['source_E_used_by_G']==(role=='Gtheta')
        and receipt['LoRA_enabled'] is False and receipt['motion_time_adapter_enabled'] is False
        and receipt['positive_prompt']==PROMPT and receipt['unconditional_text']=='' and receipt['actual_CFG']==4.
        and receipt['external_guidance']=='off' and receipt['loaded_checkpoint_training_updates']==20
        and receipt['evaluation_optimizer_updates']==0,'Actual continuous-E arm scope differs')
    require(receipt['E63_sha256']==source['tensor_sha256']['E63'],'Actual source E byte binding differs')
    if role=='Gtheta':
        require(receipt['candidate_id']==source['candidate_id'] and receipt['sample_id']==source['sample_id'],
            'Student source membership differs')
    else:
        require(receipt['candidate_id']=='shared_G0' and receipt['sample_id'] is None
            and receipt['prepared_E_is_only_unused_bookkeeping_for_G0'] is True,'G0 is one genuine shared baseline')
    prepared=read_bound(receipt['prepared'])
    require(prepared['B_canvas']==source['B_canvas'] and prepared['positive_prompt']==PROMPT
        and prepared['E63_sha256']==source['tensor_sha256']['E63'] and prepared['A_RGB_in_prepared'] is False,
        'Prepared original B/E/text differs')
    if receipt.get('status')!='generated':return
    audit_E_snapshot(read_bound(receipt['actual_E_token_snapshot']),receipt,source,normalization)
    require(sha(receipt['output']['path'])==receipt['output']['sha256']
        and receipt['actual_steps']==len(receipt['step_noise_sha256'])==46,'Actual unique generated image/steps differ')
    trace=read_bound(receipt['actual_UNet_text']);guidance=read_bound(receipt['guidance_trace'])
    Etrace=read_bound(receipt['actual_middle_E'])
    require(len(trace)==len(guidance)==46 and len(Etrace)==(46 if role=='Gtheta' else 0)
        and [r['ordinal'] for r in trace]==[r['ordinal'] for r in guidance]==list(range(46))
        and trace[0]['timestep']==guidance[0]['timestep']==991,'Actual46 steps and branch-call ledger required')
    for record,step in zip(trace,guidance):
        require(record['timestep']==step['timestep'] and record['actual_context_shape']==[2,77,1024]
            and record['CFG_batch_order']==['unconditional_empty','positive_generic']
            and record['unconditional_embedding_sha256']==texts['']['embedding_sha256']
            and record['positive_embedding_sha256']==texts[PROMPT]['embedding_sha256']
            and record['actual_B_concat_matches_both_halves'] is True
            and record['actual_context_matches_cached'] is True
            and record['continuous_E_enabled']==(role=='Gtheta')
            and record['E63_sha256']==source['tensor_sha256']['E63']
            and record['E_CFG_rows_sha256']==receipt['E_CFG_rows_sha256'],
            'Actual UNet original text/B/timestep/E row ledger differs')
    require(receipt['step_noise_sha256']==[r['step_noise_sha256'] for r in guidance],'Actual46 noises differ')
    for record in Etrace:
        require(record['query_shape']==[2,64,1280] and record['E_shape']==[2,63]
            and record['text_shape']==[2,77,1024] and record['explicit_checkpoint_E'] is True
            and record['actual_captured_E_sha256']==receipt['E_CFG_rows_sha256']
            and record['actual_captured_E_row_sha256']==[source['tensor_sha256']['E63']]*2
            and record['actual_E_rows_identical'] is True,
            'Both actual middle-attention E rows must equal the exact source E')


def audit_terminal(terminal_ref,protocol_ref):
    protocol,plan,manifest,sources=validate_protocol(protocol_ref);terminal=read_bound(terminal_ref)
    require(terminal.get('schema')==SCHEMA and terminal.get('protocol')==protocol_ref
        and terminal.get('protocol_values')==protocol and terminal.get('trial_plan')==protocol['trial_plan']
        and terminal.get('evaluation_code')==evaluation_code()
        and terminal.get('evaluation_optimizer_updates')==0 and terminal.get('loaded_checkpoint_training_updates')==20
        and terminal.get('final_frozen_checks_passed') is True
        and not any(k in terminal for k in ('error','cleanup_error')),'Actual current final evaluation with frozen checks required')
    counts=terminal['actual_UNet_call_counts']
    require(counts['fresh_reload_control']==4 and counts['other']==0
        and 0<=counts['sampling_batch2']<=460,'Actual reload/control and finite sampling calls must be counted separately')
    validate_final(terminal['checkpoint'],terminal['training_terminal'],protocol)
    fresh=read_bound(terminal['fresh_reload_report'])
    require(fresh.get('schema')=='bcanvas_E_sideprobe_fresh_reload_v1' and fresh.get('status')=='passed'
        and fresh.get('trial_plan')==protocol['trial_plan'] and fresh.get('checkpoint')==terminal['checkpoint']
        and fresh.get('training_terminal')==terminal['training_terminal'] and fresh.get('actual_training_updates')==20
        and fresh.get('evaluation_optimizer_updates')==0
        and all(fresh.get(k) is True for k in ('all_trainables_exact','Gtheta_prediction_exact',
            'same_generic_G0_prediction_exact','both_uc_c_replayed')),'Actual fresh-process uc/c Gtheta/G0 replay required')
    textcache=read_bound(terminal['runtime_text_cache']);texts={r['prompt']:r for r in textcache['conditions']}
    require(set(texts)=={'',PROMPT} and len(textcache['conditions'])==2,'Only actual fixed generic/empty embeddings allowed')
    require([r['seed'] for r in terminal['seeds']]==SEEDS,'Keep both fixed seeds')
    comparisons=[];unique=[]
    for seedrecord in terminal['seeds']:
        seed=seedrecord['seed'];base=seedrecord['G0']
        require([r['candidate_id'] for r in seedrecord['Gtheta']]==SOURCE_IDS,'Fixed four E source slots required')
        if base.get('status') not in ('unattempted','attempted'):
            require(read_bound(binding(Path(base['directory'])/'receipt.json'))==base,'Actual G0 receipt differs')
            audit_arm(base,sources[0],seed,'G0',texts,plan['normalization'])
        unique.append(base)
        for row,student in zip(sources,seedrecord['Gtheta']):
            if student.get('status') not in ('unattempted','attempted'):
                require(read_bound(binding(Path(student['directory'])/'receipt.json'))==student,'Actual student receipt differs')
                audit_arm(student,row,seed,'Gtheta',texts,plan['normalization'])
            valid=matching_pair(base,student)
            comparisons.append(dict(candidate_id=row['candidate_id'],sample_id=row['sample_id'],seed=seed,
                paired=valid,G0=base,Gtheta=student))
            unique.append(student)
    require(len(unique)==10,'Exactly10 unique inference slots; never duplicate G0 across sources')
    generated=[r for r in unique if r.get('status')=='generated']
    require(counts['sampling_batch2']>=46*len(generated)
        and (not terminal.get('completed') or counts['sampling_batch2']==460),'Actual sampling call ledger differs')
    require(len({r['output']['path'] for r in generated})==len(generated),'Each actual inference has one unique output path')
    return dict(schema='bcanvas_E_sideprobe_actual_train4_two_seed_audit_v1',
        terminal=terminal_ref,protocol=protocol_ref,all10_attempts_present=all(r.get('status') in ('generated','failed') for r in unique),
        fixed_distinct_sources=4,source_seed_pair_denominator=8,unique_generated_C_budget=10,
        unique_generated_C=len(generated),unique_failed_C=sum(r.get('status')=='failed' for r in unique),
        valid_source_seed_pairs=sum(r['paired'] for r in comparisons),comparisons=comparisons,
        shared_G0_per_seed=1,roles_visible=True,blindness_claimed=False,extra_inference=False,
        actual_UNet_call_counts=counts,generalization_claimed=False,GPU_used=False,quality_improvement_claimed=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','trial-plan','checkpoint','training-terminal'):
        p.add_argument('--'+name);p.add_argument('--'+name+'-sha256')
    p.add_argument('--freeze-protocol-out');p.add_argument('--out');p.add_argument('--execute',action='store_true')
    p.add_argument('--attributes-python',default=str(ROOT/'.envs/attributes/bin/python'))
    args=p.parse_args()
    def ref(name):
        path=getattr(args,name.replace('-','_'));digest=getattr(args,name.replace('-','_')+'_sha256')
        require(path and digest,'Explicit actual path/SHA required for '+name)
        return dict(path=str(Path(path).resolve()),sha256=digest)
    if not args.execute:os.environ['CUDA_VISIBLE_DEVICES']=''
    if args.freeze_protocol_out:
        protocol=expected_protocol(ref('trial-plan'))
        out=Path(args.freeze_protocol_out).resolve();require(out.parent==NAMESPACE.resolve(),'Exclusive protocol namespace required')
        out.mkdir(exist_ok=False);save_new(out/'plan.json',protocol);validate_protocol(binding(out/'plan.json'))
        print(json.dumps(dict(protocol=binding(out/'plan.json'),GPU_used=False,sampling_executed=False),ensure_ascii=False));return
    protocol_ref=ref('protocol');protocol,plan,manifest,sources=validate_protocol(protocol_ref)
    if not args.execute:
        print(json.dumps(dict(valid=True,unique_C_budget=10,distinct_training_sources=4,source_seed_pairs=8,
            models_loaded=False,GPU_used=False,sampling_executed=False,generalization_claimed=False),ensure_ascii=False));return
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True','Root GPU0 original environment required')
    cp_ref=ref('checkpoint');training_ref=ref('training-terminal');validate_final(cp_ref,training_ref,protocol)
    out=Path(args.out).resolve();require(out.parent==NAMESPACE.resolve(),'Exclusive evaluation namespace required');out.mkdir(exist_ok=False)
    seeds=[dict(seed=seed,G0=dict(model_role='G0',seed=seed,candidate_id='shared_G0',status='unattempted'),
        Gtheta=[dict(model_role='Gtheta',seed=seed,candidate_id=r['candidate_id'],status='unattempted') for r in sources]) for seed in SEEDS]
    report=dict(schema=SCHEMA,completed=False,protocol=protocol_ref,protocol_values=protocol,trial_plan=protocol['trial_plan'],
        checkpoint=cp_ref,training_terminal=training_ref,evaluation_code=evaluation_code(),seeds=seeds,
        evaluation_optimizer_updates=0,loaded_checkpoint_training_updates=20,final_frozen_checks_passed=False,
        started_utc=datetime.now(timezone.utc).isoformat(),roles_visible=True,blind_review_claimed=False,
        actual_UNet_call_counts=dict(fresh_reload_control=0,sampling_batch2=0,other=0),
        generalization_claimed=False,quality_improvement_claimed=False)
    save_new(out/'execution_plan.json',report);trainer=trainer_module();runtime=None;counter_handle=None;started=time.monotonic()
    try:
        (out/'runtime').mkdir();runtime=Runtime(out/'runtime',Path(args.attributes_python))
        named=trainer.install_branch(runtime,plan['normalization'])
        phase={'value':'other'}
        def count_UNet(module,args,kwargs):
            label=phase['value'];report['actual_UNet_call_counts'][label]+=1
            expected=1 if label=='fresh_reload_control' else 2
            require(label!='other' and args[0].shape==(expected,9,64,64),'Unexpected actual evaluation UNet call scope/batch')
        counter_handle=runtime.model.model.diffusion_model.register_forward_pre_hook(count_UNet,with_kwargs=True)
        with runtime.guard.work('load_actual_E_sideprobe_final',gpu_compute=False):
            state=trainer.reload_trainables(runtime,named,cp_ref,protocol['trial_plan'])
        (out/'replay_cache').mkdir();cache=trainer.cache_teachers(runtime,plan,out/'replay_cache')
        phase['value']='fresh_reload_control'
        trainer.verify_fresh_reload(runtime,named,cache[0],state,cp_ref,training_ref,out)
        require(report['actual_UNet_call_counts']['fresh_reload_control']==4,'Exactly four actual uc/c Gtheta/G0 fresh controls required')
        phase['value']='sampling_batch2'
        report['fresh_reload_report']=binding(out/'fresh_reload_report.json')
        report['runtime_text_cache']=binding(out/'runtime/fixed_native_text_cache.json')
        versions=[(p,p._version) for p in named.values()];before=trainer.frozen_fingerprint(runtime,named)
        from .caption_native_probe import load_frozen_B
        with runtime.guard.work('reuse_original_E_sideprobe_B01'),runtime.torch.no_grad():
            B=load_frozen_B(runtime,sources[0]['B_canvas'])
        eval_id=hashlib.sha256((protocol_ref['sha256']+cp_ref['sha256']).encode()).hexdigest()
        claim_dir=NAMESPACE/'E_sideprobe_evaluation_claims'/eval_id;claim_dir.mkdir(parents=True,exist_ok=True)
        for seedrecord in report['seeds']:
            seed=seedrecord['seed'];directory=out/('seed_'+str(seed));directory.mkdir()
            for index,role in [(-1,'G0')]+[(i,'Gtheta') for i in range(4)]:
                ci=0 if index<0 else index;row=sources[ci]
                target=seedrecord['G0'] if index<0 else seedrecord['Gtheta'][index]
                label='shared_G0' if index<0 else row['candidate_id']
                save_new(claim_dir/(str(seed)+'_'+label+'.json'),dict(protocol=protocol_ref,checkpoint=cp_ref,evaluation=str(out)))
                target['status']='attempted';armdir=directory/'G0' if index<0 else directory/'Gtheta'/label
                prep=directory/('prepared_'+label);prep.mkdir()
                prepared=dict(**B,E63=cache[ci]['E63'].to(runtime.empty.device),positive_prompt=PROMPT,directory=prep)
                save_new(prep/'prepared.json',dict(candidate_id=label,B_canvas=row['B_canvas'],positive_prompt=PROMPT,
                    E63_sha256=row['tensor_sha256']['E63'],source_E_used_by_G=role=='Gtheta',
                    A_RGB_in_prepared=False,teacher_image_in_G=False,evaluation_optimizer_updates=0))
                try:
                    actual=sample_one(runtime,prepared,row,seed,role,armdir,named,versions)
                except BaseException:
                    if (armdir/'receipt.json').is_file():
                        target.clear();target.update(read_bound(binding(armdir/'receipt.json')))
                    raise
                require(read_bound(binding(armdir/'receipt.json'))==actual,'Actual arm receipt changed')
                target.clear();target.update(actual)
                print(dict(seed=seed,unique_role=role,candidate_id=label,status=actual['status']),flush=True)
        require(trainer.frozen_fingerprint(runtime,named)==before,'Evaluation changed frozen network bytes')
        require(all(p._version==v and p.grad is None for p,v in versions),'Evaluation changed sidebranch values')
        report['final_frozen_checks_passed']=True
        unique=[r for sr in report['seeds'] for r in [sr['G0'],*sr['Gtheta']]]
        report['completed']=all(r['status']=='generated' for r in unique) and all(
            matching_pair(sr['G0'],r) for sr in report['seeds'] for r in sr['Gtheta'])
    except BaseException as error:
        report.update(completed=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        for sr in report['seeds']:
            for record in [sr['G0'],*sr['Gtheta']]:
                if record['status']=='attempted':record.update(status='failed',error=report['error'])
    finally:
        if counter_handle is not None:counter_handle.remove()
        if runtime is not None:
            try:runtime.close()
            except BaseException as error:report.update(completed=False,cleanup_error=str(error))
        unique=[r for sr in report['seeds'] for r in [sr['G0'],*sr['Gtheta']]]
        report.update(unique_C_generated=sum(r['status']=='generated' for r in unique),
            unique_C_failed=sum(r['status']=='failed' for r in unique),
            unique_C_unattempted=sum(r['status']=='unattempted' for r in unique),
            finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        save_new(out/'terminal_report.json',report)
    print(json.dumps({k:report[k] for k in ('completed','unique_C_generated','unique_C_failed','unique_C_unattempted')},ensure_ascii=False))
    raise SystemExit(0 if report['completed'] else 1)


if __name__=='__main__':main()
