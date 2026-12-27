"""Finite E-only preparation for four fixed validation A images on B01.

Default inspection is CPU metadata only and does not import Torch. Actual E
extraction is a separate root invocation after the genuine010 action gate.
The old VAL000/002 B00 assignment is explicitly rebound to B01 in this NEW
protocol. Historical metadata is preserved. There is no Xprime/teacher, SD2,
VAE, LP RGB generator, optimizer, student evaluation, queue or auto-follow-up.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

from .lp_spatial_condition006 import prepare as geometry

ROOT=geometry.ROOT
NS=geometry.NS
IDS=('LPXVAL_000','LPXVAL_001','LPXVAL_002','LPXVAL_003')
SAMPLES=('val_02214','val_15507','val_13884','val_19054')
SCHEMA='val4_B01_spatial011_plan_v1'
TERMINAL='val4_B01_spatial011_terminal_v1'
MANIFEST='val4_B01_spatial011_actual_manifest_v1'
READINESS=dict(path='outputs/course/clfa_direction_sft_v1/LP66_spatial_val4_metadata_readiness008_PREPARED_ONLY001/manifest.json',
    sha256='fa7a2fb16a2191e172e024d09bb9259c9c0017f0f70e962d52ccb0a064a74df9')
B_TEMPLATE_SHA='7ff8092fbb0a9e1aa5d2ed5892d6666a10aaaa1b12b731850aa041620baa9a0d'
GEOMETRY_SHA='7bb93ca4c73ba38946641e5c6b31df7534f83736a8c801ab4fcd84f4bc3d0b1a'
BUDGET=dict(A_M_forwards=4,B_M_forwards=0,M_forwards=4,stitching_forwards=4,actual_conditions=4,
    SD2_UNet=0,VAE=0,appearance=0,warp=0,LP_RGB_generator=0,optimizer=0,
    training_updates=0,sampling=0,new_teacher_images=0,test64_payloads=0)


def expected_plan():
    import numpy as np
    ready=geometry.read(READINESS)
    geometry.need(ready['schema']=='LP66_spatial_val4_metadata_readiness_PREPARED_ONLY_v1'
        and ready['completed'] is True and ready['all_checks_passed'] is True,
        'Exact completed four-VAL metadata readiness required')
    rows=ready['records']
    geometry.need(tuple(r['candidate_id'] for r in rows)==IDS
        and tuple(r['sample_id'] for r in rows)==SAMPLES,'Preserve exactly the four fixed VAL A images')
    B=ready['B_records']['B01'];template=B['frozen_M_template']
    template_ref=geometry.checked(template['file'])
    geometry.need(template_ref['sha256']==B_TEMPLATE_SHA,'Only originalB01 frozen template may be reused')
    reference_plan=geometry.read(template['extraction_plan'])
    reference_terminal=geometry.read(template['extraction_terminal'])
    geometry.need(reference_terminal['completed'] is True and reference_terminal['frozen_unchanged'] is True
        and reference_terminal['B_template']['file']==template_ref,
        'Template must come from genuinely completed frozen006 extraction')
    geometry.need(geometry.binding(geometry.__file__)['sha256']==GEOMETRY_SHA,
        'Preserve frozen006 geometry code')
    # Existing array cache only, not neural checkpoint deserialization.
    with np.load(geometry.path_for(template_ref['path']),allow_pickle=False) as payload:
        template_arrays={k:payload[k].copy() for k in payload.files}
    geometry.need(geometry.array_receipts(template_arrays)==template['arrays'],
        'Exact actual B01 template arrays must match readiness')
    native={k:v for k,v in B['native_B_context'].items() if k!='tensor_payloads_loaded'}
    for key in ('receipt','condition','mask','B_input'):
        native[key]=geometry.checked(native[key])
    geometry.need(geometry.checked(geometry.read(native['receipt'])['condition'])==native['condition'],
        'Reuse one already-prepared native B01 condition, not new VAE/parser encoding')
    B_crop=dict(B['B_crop'],affine_origin=B['B_crop']['coordinate_evidence']['official_affine_origin'])
    B_crop=geometry.inspect_crop(B_crop)
    geometry.need(B_crop['input']==native['B_input']
        and B_crop['crop256']==reference_plan['shared_B_crop']['crop256']
        and B_crop['M_o2c']==reference_plan['shared_B_crop']['M_o2c'],
        'Template, current B01 crop/affine and native context must describe the same B')
    code={name:geometry.checked(ref) for name,ref in reference_plan['code'].items()}
    code['course/clfa_direction_sft_v1/val4_B01_spatial011.py']=geometry.binding(__file__)
    weights={name:geometry.checked(ref) for name,ref in reference_plan['motion_weights'].items()}
    cases=[]
    for row in rows:
        geometry.need(row['split']=='val' and row['teacher'] is None
            and row['teacher_fit_metrics']=='NA' and all(row['metadata_disjointness'].values()),
            'Only the fixed held-out A metadata without training teachers is allowed')
        crop=dict(row['A_crop'],affine_origin=row['A_crop']['coordinate_evidence']['official_affine_origin'])
        crop=geometry.inspect_crop(crop)
        geometry.need(crop['input']==row['A'],'Own A crop must match that exact validation source')
        cases.append(dict(candidate_id=row['candidate_id'],sample_id=row['sample_id'],split='val',
            group_id=row['group_id'],A=geometry.checked(row['A']),A_crop=crop,
            A_original_sha256=row['A_original_sha256'],b_id='B01',B=native['B_input'],
            prior_b_id=row['b_id'],prior_B=geometry.checked(row['B']),
            B_rebound_from_prior_protocol=row['b_id']!='B01',teacher=None,teacher_fit_metrics='NA',
            historical_validation_exposure=True,pristine_or_blind=False,
            metadata_disjointness=row['metadata_disjointness']))
    return dict(schema=SCHEMA,frozen=True,source=geometry.binding(__file__),code=code,
        readiness=geometry.checked(READINESS),reference_E_plan=geometry.checked(template['extraction_plan']),
        reference_E_terminal=geometry.checked(template['extraction_terminal']),
        B_template=template_ref,B_template_arrays=template['arrays'],shared_B_crop=B_crop,native_B=native,
        cases=cases,motion_weights=weights,M_config=reference_plan['M_config'],
        stitching_config=reference_plan['stitching_config'],LP_commit=reference_plan['LP_commit'],
        coordinates=reference_plan['coordinates'],expression_mask=reference_plan['expression_mask'],
        formal_A_export=reference_plan['formal_A_export'],discarded_A_fields=reference_plan['discarded_A_fields'],
        budget=BUDGET,new_protocol='four fixed held-out A images; all now use B01',
        prior_VAL000_VAL002_B00_rebound_to_B01=True,old_validation_metadata_preserved=True,
        independent_disjointness_evidence=ready['independent_disjointness'],
        true_person_identity_disjointness_proved=False,historical_validation_exposure=True,
        teacher=None,teacher_fit_metrics='NA',no_LP_RGB_rendering=True,no_Xprime_to_condition=True,
        identity_independence_proved=False,test64_payloads_read=False,student_evaluation_implemented=False,
        execution_requires_genuine_root_observed_010_action_pass=True,automatic_followup=False,
        quality_improvement_claimed=False)


def validate_plan(reference):
    plan=geometry.read(reference)
    geometry.need(plan==expected_plan(),'Frozen validation E source/input/template/geometry contract changed')
    return plan


def validate_manifest(manifest_ref,terminal_ref):
    manifest=geometry.read(manifest_ref);terminal=geometry.read(terminal_ref)
    geometry.need(manifest['schema']==MANIFEST and terminal['schema']==TERMINAL
        and terminal['completed'] is True and terminal['frozen_unchanged'] is True
        and terminal['M_forwards']==terminal['stitching_forwards']==4 and terminal['B_M_forwards']==0
        and terminal['diagnostic_hooks_removed'] is True and terminal['manifest']==geometry.checked(manifest_ref),
        'Genuine completed four-VAL extraction and final closure required')
    plan=validate_plan(manifest['plan'])
    geometry.need(terminal['plan']==manifest['plan'] and tuple(r['candidate_id'] for r in manifest['records'])==IDS,
        'Actual VAL condition identities and plan must match')
    for case,row in zip(plan['cases'],manifest['records']):
        geometry.need(row['candidate_id']==case['candidate_id'] and row['sample_id']==case['sample_id']
            and row['split']=='val' and row['b_id']=='B01' and row['teacher'] is None
            and row['teacher_fit_metrics']=='NA','Only the exact four VAL/B01 no-teacher records may load')
        geometry.load_condition(row)
    return manifest


def execute(plan_ref,output,*,root_observed_010_action_pass):
    geometry.need(root_observed_010_action_pass is True,
        'Root must genuinely observe and pass the010 motion images before manual E extraction')
    plan=validate_plan(plan_ref)
    geometry.need(os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True',
        'Root-only original GPU0/ResourceGuard environment required')
    out=geometry.path_for(output);geometry.need(out.parent==NS.resolve(),'Exclusive direct output namespace required')
    out.mkdir(exist_ok=False)
    report=dict(schema=TERMINAL,plan=plan_ref,completed=False,producer_pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat(),M_forwards=0,B_M_forwards=0,stitching_forwards=0,
        neural_models_loaded=[],SD2_UNet=0,VAE=0,appearance=0,warp=0,LP_RGB_generator=0,
        training_updates=0,optimizer_created=False,sampling=0,Xprime_decodes=0,
        root_observed_010_action_pass=True,root_attestation_not_automatic_quality_evaluation=True,
        automatic_followup=False,validation_used=True,test64_payloads_read=False,
        teacher=None,teacher_fit_metrics='NA',records=[dict(candidate_id=cid,status='unattempted') for cid in IDS])
    geometry.save_new(out/'execution_plan.json',report)
    started=time.monotonic();modules={};before=None;handles=[]
    try:
        import numpy as np
        import torch
        from PIL import Image
        from course.diffusion_sft_v1.resource import ResourceGuard
        sys.path.insert(0,str(geometry.path_for('third_party/LivePortrait')))
        from src.modules.motion_extractor import MotionExtractor
        from src.modules.stitching_retargeting_network import StitchingRetargetingNetwork
        from src.utils.camera import headpose_pred_to_degree,get_rotation_matrix
        guard=ResourceGuard(out/'resources')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
        with guard.work('load_only_frozen_M_and_stitching',gpu_compute=False),torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261029)
            M=MotionExtractor(**plan['M_config']);S=StitchingRetargetingNetwork(**plan['stitching_config'])
            M.load_state_dict(torch.load(geometry.path_for(plan['motion_weights']['motion_extractor.pth']['path']),
                map_location='cpu',weights_only=True),strict=True)
            state=torch.load(geometry.path_for(plan['motion_weights']['stitching_retargeting_module.pth']['path']),
                map_location='cpu',weights_only=True)['retarget_shoulder']
            S.load_state_dict({(n[7:] if n.startswith('module.') else n):v for n,v in state.items()},strict=True)
            del state
            modules={'M':M.eval().requires_grad_(False).cuda(),'stitching':S.eval().requires_grad_(False).cuda()}
            before=geometry.frozen_sha(modules)
        report.update(neural_models_loaded=['M','stitching_only'],frozen_before=before)
        for label,module in modules.items():
            def count(mod,args,*,label=label):
                report['M_forwards' if label=='M' else 'stitching_forwards']+=1
            handles.append(module.register_forward_pre_hook(count))
        with np.load(geometry.path_for(plan['B_template']['path']),allow_pickle=False) as cached:
            B_arrays={k:cached[k].copy() for k in cached.files}
        geometry.need(geometry.array_receipts(B_arrays)==plan['B_template_arrays'],'Pinned B template arrays changed')
        B={k[2:]:torch.from_numpy(v).cuda() for k,v in B_arrays.items() if k!='B_kp_source'}
        kp_source=torch.from_numpy(B_arrays['B_kp_source']).cuda()
        mask=torch.as_tensor(geometry.expression_mask(),device='cuda:0')
        for case,row in zip(plan['cases'],report['records']):
            row['status']='attempted';arrays=dict(B_arrays);receipt_path=out/(case['candidate_id']+'_receipt.json')
            try:
                with guard.work('validation_motion_'+case['candidate_id']),torch.inference_mode():
                    with Image.open(geometry.path_for(case['A_crop']['crop256']['path'])) as image:
                        pixels=np.asarray(image).copy()
                    x=torch.from_numpy(pixels[None].astype(np.float32)/255.).permute(0,3,1,2).cuda()
                    raw=M(x)
                    geometry.need(set(raw)=={'pitch','yaw','roll','t','exp','scale','kp'},'Exact original M fields required')
                    A={k:headpose_pred_to_degree(raw[k])[:,None] for k in ('pitch','yaw','roll')}
                    A['rotation']=get_rotation_matrix(A['pitch'],A['yaw'],A['roll'])
                    A['selected_expression45']=raw['exp'].reshape(1,21,3)[:,mask].clone()
                    A['translation_xy']=raw['t'][:,:2].clone()
                    geometry.need(all(bool(v.isfinite().all()) and v.dtype==torch.float32 for v in A.values()),
                        'Only finite FP32 selected nonidentity fields may export')
                    used=B['expression'].clone();used[:,mask]=A['selected_expression45']
                    translation=torch.cat((A['translation_xy'],torch.zeros((1,1),device='cuda:0')),dim=1)
                    pre=B['scale'][...,None]*(B['canonical_kp']@A['rotation']+used)+translation[:,None,:]
                    delta=S(torch.cat((kp_source.reshape(1,-1),pre.reshape(1,-1)),dim=1))
                    geometry.need(delta.shape==(1,65),'Exact original stitching63+xy output required')
                    post=pre.clone();post+=delta[:,:63].reshape(1,21,3);post[:,:,:2]+=delta[:,63:].reshape(1,1,2)
                    arrays.update({'A_'+k:v.cpu().numpy().copy() for k,v in A.items()})
                    arrays.update(used_expression=used.cpu().numpy().copy(),A_translation_z_zero=translation.cpu().numpy().copy(),
                        pre_stitch_D=pre.cpu().numpy().copy(),stitching_delta=delta.cpu().numpy().copy(),post_stitch_D=post.cpu().numpy().copy())
                arrays['expression_coordinate_mask']=geometry.expression_mask().astype(np.int8)
                arrays['B_M_c2o']=np.asarray(plan['shared_B_crop']['M_c2o'],dtype=np.float64)
                arrays['B_M_o2c']=np.asarray(plan['shared_B_crop']['M_o2c'],dtype=np.float64)
                crop_maps=geometry.crop_heatmaps(arrays['post_stitch_D'])
                B_maps=geometry.inverse_affine_heatmaps(crop_maps,arrays['B_M_o2c'])
                arrays.update(geometry.area_pyramid(B_maps))
                row['intermediate512_hashes']=dict(LPcrop512=geometry.array_sha(crop_maps),B512=geometry.array_sha(B_maps))
                row['formal_condition']=geometry.save_arrays(out/(case['candidate_id']+'_condition.npz'),arrays)
                row.update(status='completed',actual_condition_shape=[1,42,64,64],A_kp_scale_appearance_exported=False,
                    Xprime_to_condition=False,teacher=None,teacher_fit_metrics='NA',input_binding=case)
            except BaseException as error:
                row.update(status='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
                try:row['available_partial_tensors']=geometry.save_arrays(out/(case['candidate_id']+'_partial.npz'),arrays,allow_nonfinite=True)
                except BaseException as partial_error:row['partial_save_error']=type(partial_error).__name__+': '+str(partial_error)
                raise
            finally:
                geometry.save_new(receipt_path,dict(plan=plan_ref,**row));row['receipt']=geometry.binding(receipt_path)
        geometry.need(report['M_forwards']==report['stitching_forwards']==4 and report['B_M_forwards']==0
            and all(r['status']=='completed' for r in report['records']),'Exact4A-M/4stitch/0B-M condition budget required')
        after=geometry.frozen_sha(modules)
        geometry.need(before==after and all(not m.training and all(not p.requires_grad and p.grad is None for p in m.parameters())
            for m in modules.values()),'E M/stitching must remain exactly frozen')
        report.update(completed=True,frozen_after=after,frozen_unchanged=True)
        extraction_path=out/'extraction_terminal.json'
        geometry.save_new(extraction_path,dict(report,phase='frozen_val4_M_stitching_extraction_complete'))
        records=[]
        for case,row in zip(plan['cases'],report['records']):
            maps={str(s):dict(key='condition_B'+str(s),**row['formal_condition']['arrays']['condition_B'+str(s)]) for s in (64,32,16,8)}
            records.append(dict(candidate_id=case['candidate_id'],sample_id=case['sample_id'],split='val',b_id='B01',
                prior_b_id=case['prior_b_id'],B_rebound_from_prior_protocol=case['B_rebound_from_prior_protocol'],
                condition=row['formal_condition']['file'],maps=maps,receipt=row['receipt'],teacher=None,teacher_fit_metrics='NA',
                Xprime_to_condition=False,A_kp_scale_appearance_exported=False))
        manifest_path=out/'manifest.json'
        geometry.save_new(manifest_path,dict(schema=MANIFEST,plan=plan_ref,source=plan['source'],records=records,
            B_template=plan['B_template'],native_B=plan['native_B'],extraction_terminal=geometry.binding(extraction_path),
            final_execution_terminal_path=(out/'terminal_report.json').relative_to(ROOT).as_posix(),
            coordinate_semantics=plan['coordinates'],new_B01_only_protocol=True,historical_validation_exposure=True,
            true_person_identity_disjointness_proved=False,teacher=None,teacher_fit_metrics='NA',
            no_Xprime_to_condition=True,no_LP_RGB_rendering=True,automatic_followup=False))
        report.update(extraction_terminal=geometry.binding(extraction_path),manifest=geometry.binding(manifest_path))
    except BaseException as error:
        report.update(completed=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
    finally:
        for handle in handles:handle.remove()
        if modules and before is not None and 'frozen_after' not in report:
            try:report.update(frozen_after=geometry.frozen_sha(modules),frozen_unchanged=geometry.frozen_sha(modules)==before)
            except BaseException as error:report['frozen_check_error']=type(error).__name__+': '+str(error)
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
            completed_cases=sum(r['status']=='completed' for r in report['records']),
            failed_cases=sum(r['status']=='failed' for r in report['records']),
            unattempted_cases=sum(r['status']=='unattempted' for r in report['records']),diagnostic_hooks_removed=True)
        geometry.save_new(out/'terminal_report.json',report)
    return report,geometry.binding(out/'terminal_report.json')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--freeze-plan',type=Path);parser.add_argument('--plan',type=Path);parser.add_argument('--plan-sha')
    parser.add_argument('--execute',action='store_true');parser.add_argument('--out',type=Path)
    parser.add_argument('--root-observed-010-action-pass',action='store_true')
    args=parser.parse_args()
    geometry.need(not(args.execute and args.freeze_plan),'Choose one explicit mode')
    geometry.need(bool(args.plan)==bool(args.plan_sha),'Plan path and actual frozen SHA must be supplied together')
    if not args.execute:os.environ['CUDA_VISIBLE_DEVICES']=''
    if args.execute:
        geometry.need(args.plan and args.plan.is_absolute() and args.plan_sha and args.out and args.out.is_absolute(),
            'Explicit frozen absolute plan/output and SHA required')
        report,terminal=execute(dict(path=str(args.plan),sha256=args.plan_sha),args.out,
            root_observed_010_action_pass=args.root_observed_010_action_pass)
        print(json.dumps(dict(completed=report['completed'],terminal=terminal,M_forwards=report['M_forwards'],
            stitching_forwards=report['stitching_forwards'])));return 0 if report['completed'] else 1
    plan=validate_plan(dict(path=str(args.plan),sha256=args.plan_sha)) if args.plan and args.plan_sha else expected_plan()
    summary=dict(prepared_only=True,source=plan['source'],cases=list(IDS),budget=BUDGET,models_loaded=False,
        GPU_used=False,torch_imported='torch' in sys.modules,neural_weights_loaded=False,new_E_forwards=0,
        new_condition_caches_created=False,automatic_followup=False,waiting_started=False)
    if args.freeze_plan:
        out=geometry.path_for(args.freeze_plan);geometry.need(out.parent==NS.resolve(),'Exclusive direct plan namespace required')
        out.mkdir(exist_ok=False);geometry.save_new(out/'plan.json',plan);reference=geometry.binding(out/'plan.json')
        argv=[str(ROOT/'.envs/face_diffusion/bin/python'),'-m','course.clfa_direction_sft_v1.val4_B01_spatial011',
            '--plan',str(geometry.path_for(reference['path'])),'--plan-sha',reference['sha256'],
            '--out',str(NS/'LP66_val4_B01_spatial011_extract001'),'--execute']
        pack=out/'root_commands_PREPARED_ONLY.json'
        geometry.save_new(pack,dict(prepared_only=True,automatic_execution=False,source=plan['source'],plan=reference,budget=BUDGET,
            extraction_argv_without_required_pass_attestation=argv,
            missing_required_manual_argument='--root-observed-010-action-pass',
            append_only_after_root_genuinely_observes_010_motion_pass=True,
            required_environment=dict(CUDA_VISIBLE_DEVICES='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'),root_resource_recheck_required=True,
            no_overlap_with010_or_any_model=True,student_evaluation_implemented=False))
        summary.update(plan=reference,command_pack=geometry.binding(pack))
    print(json.dumps(summary,ensure_ascii=False));return 0


if __name__=='__main__':raise SystemExit(main())
