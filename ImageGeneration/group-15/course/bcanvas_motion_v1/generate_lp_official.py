"""Finite frozen LP crop inferences; full official pasteback is final Xprime.

Default inspect is CPU-only. Only root explicitly executes this new teacher
producer after other GPU work exits. Outputs remain unaccepted Xprime candidates.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib,json,os
from pathlib import Path
import shutil,subprocess,sys,time,traceback
from .common import ROOT,NAMESPACE,binding,read_bound,require,save_new,sha

KIND='LP_aligned_B_official_pasteback_v1'
COMMIT='9b294b3d0536135442ea73cb01e6cb3ca7029dd3'
TEACHER_PROTOCOL=dict(schema='bcanvas_LP_official_teacher_generation_v1',teacher_kind=KIND,
    LP_commit=COMMIT,LP_frozen=True,course_E_used_by_teacher=False,
    motion_extractor='LivePortrait M',identity_canvas='B official crop canonical keypoints, scale, appearance',
    motion='selected A crop expression and absolute crop rotation/xy translation; official stitching',
    final_stage='full_official_pasteback',hard_B_mask_projection=False,
    denoising_steps=None,student_condition_binding='actual frozen course E(A) and B canvas prepared separately')


def validate(reference):
    import numpy as np
    from PIL import Image
    plan=read_bound(reference)
    require(plan.get('schema')=='bcanvas_LP_official_teacher_plan_v1'
        and plan.get('frozen') is True and plan.get('teacher_kind')==KIND
        and type(plan.get('case_count')) is int and 0<plan['case_count']<=32
        and plan.get('case_count')==len(plan['cases'])
        and plan.get('current_student_B_mask_unchanged') is True
        and plan.get('GPU_used') is False and plan.get('CUDA_initialized') is False,
        'Bind the actual finite official crop and real student condition plan')
    require(len({c['candidate_id'] for c in plan['cases']})==len(plan['cases']),
        'Candidate identifiers must be unique')
    condition_terminal=read_bound(plan['actual_condition_terminal'])
    require(condition_terminal.get('schema')=='bcanvas_actual_courseE_Bcontext_preparation_v1'
        and condition_terminal.get('completed') is True and condition_terminal.get('C_sampled') is False
        and condition_terminal.get('actual_training_updates')==0,'Actual course condition preparation required')
    condition_rows={(c['sample_id'],c['b_id']):c for c in condition_terminal['cases']}
    refs=[plan['CPU_crop_code'],plan['crop_weights_spec'],plan['official_pasteback_mask'],plan['actual_condition_terminal'],
          *plan['crop_weights'],*plan['LP_weights']]
    for case in plan['cases']:
        condition=condition_rows[(case['sample_id'],case['b_id'])]
        require(condition.get('status')=='condition_prepared'
            and all(case[k]==condition[k] for k in ('A_features','B_canvas')),
            'Teacher student conditions must bind the actual prepared source/B pair')
        refs += [case['A_features'],case['B_canvas'],case['B_mask']]
        for name,expected in [('A_crop',dict(path=case['Arow']['source']['image_path'],sha256=case['Arow']['source']['image_sha256'])),
                              ('B_crop',case['Brow']['image'])]:
            row=case[name]
            require(row['input']==expected and row['cached_before_new_LP_GPU_inference'] is True,
                'Actual crop input differs or mapping was not frozen first')
            refs += [row[key] for key in ('input','original','crop512','crop256','mapping')]
            with np.load(row['mapping']['path'],allow_pickle=False) as mapping:
                require(np.array_equal(mapping['M_c2o'],np.asarray(row['M_c2o']))
                    and np.array_equal(mapping['M_o2c'],np.asarray(row['M_o2c']))
                    and np.allclose(mapping['M_o2c']@mapping['M_c2o'],np.eye(3),atol=1e-4),
                    'Real official affine matrix bytes/values differ')
        Bmeta=read_bound(case['B_canvas']);Ameta=read_bound(case['A_features'])
        require(Bmeta['B_input']==case['Brow']['image'] and Bmeta['mask']==case['B_mask']
            and Bmeta['A_crop_or_alignment_reused_for_B'] is False
            and Ameta['A_input']==dict(path=case['Arow']['source']['image_path'],sha256=case['Arow']['source']['image_sha256']),
            'Course E and B canvas input provenance differs')
    for ref in refs:require(sha(ref['path'])==ref['sha256'],'Prepared input/weights/code bytes changed')
    for c in plan['cases']:
        for row in (c['A_crop'],c['B_crop']):
            for key,size in [('crop256',(256,256)),('crop512',(512,512)),('original',(512,512))]:
                with Image.open(row[key]['path']) as image:require(image.mode=='RGB' and image.size==size,'Actual crop RGB/size differs')
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'third_party/LivePortrait',text=True).strip()==COMMIT,
        'Official LP source commit differs')
    return plan


def frozen_digest(modules):
    digest=hashlib.sha256()
    for name,module in sorted(modules.items()):
        for key,value in sorted(module.state_dict().items()):
            digest.update((name+'/'+key+str(tuple(value.shape))+str(value.dtype)).encode())
            digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def execute(planref,plan,out):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True',
        'Root GPU0/resource/determinism environment required')
    out=Path(out).resolve();require(out.parent==NAMESPACE.resolve(),'Use a new direct child of B-canvas namespace')
    out.mkdir(exist_ok=False)
    code=binding(__file__);shutil.copy2(__file__,out/'producer_code.py')
    execution=dict(schema='bcanvas_LP_official_actual_execution_v1',plan=planref,
        teacher_kind=KIND,teacher_generation_protocol=TEACHER_PROTOCOL,producer_code=code,LP_commit=COMMIT,
        actual_training_updates=0,optimizer_created=False,automatic_training=False,
        candidates=[{k:case[k] for k in ('candidate_id','sample_id','b_id','seed')}|dict(status='unattempted') for case in plan['cases']],
        completed=False,GPU_used=True,old_teacher_labels_used=False,started_utc=datetime.now(timezone.utc).isoformat())
    save_new(out/'execution_plan.json',execution)
    report={**execution};started=time.monotonic();modules=None
    try:
        import cv2,numpy as np,torch
        from PIL import Image
        from course.diffusion_sft_v1.resource import ResourceGuard
        sys.path.insert(0,str(ROOT/'.envs/motion_teacher_deps'));sys.path.insert(0,str(ROOT/'third_party/LivePortrait'))
        from src.config.inference_config import InferenceConfig
        from src.live_portrait_wrapper import LivePortraitWrapper
        from src.utils.camera import get_rotation_matrix
        from src.utils.crop import prepare_paste_back,paste_back,_transform_img
        guard=ResourceGuard(out/'resources')
        cfg=InferenceConfig(flag_use_half_precision=False,flag_relative_motion=False,
            flag_normalize_lip=False,flag_eye_retargeting=False,flag_lip_retargeting=False,
            flag_stitching=True,flag_do_crop=False,flag_pasteback=False,flag_do_torch_compile=False,animation_region='all')
        weight_root=ROOT/'weights/motion_teacher/liveportrait'
        for key,name in [('F','appearance_feature_extractor'),('M','motion_extractor'),('G','spade_generator'),('W','warping_module')]:
            setattr(cfg,'checkpoint_'+key,str(weight_root/'base_models'/(name+'.pth')))
        cfg.checkpoint_S=str(weight_root/'retargeting_models/stitching_retargeting_module.pth')
        with guard.work('load_frozen_LP_for_real_B_crop',gpu_compute=False):
            torch.manual_seed(20261029)
            wrapper=LivePortraitWrapper(cfg)
            modules={name:getattr(wrapper,name) for name in ('appearance_feature_extractor','motion_extractor','spade_generator','warping_module')}
            modules.update({'retargeting_'+name:module for name,module in wrapper.stitching_retargeting_module.items()})
            for module in modules.values():module.eval().requires_grad_(False)
            before=frozen_digest(modules)
        report['frozen_before']=before
        appearances={};motion_by_A={}
        for index,case in enumerate(plan['cases']):
            folder=out/case['candidate_id'];folder.mkdir()
            report['candidates'][index]['status']='attempted'
            row={k:case[k] for k in ('candidate_id','sample_id','b_id','seed')}
            row.update(schema='bcanvas_LP_official_candidate_v1',teacher_kind=KIND,status='failed',
                producer_plan=binding(out/'execution_plan.json'),input_crop_plan=planref,
                teacher_generation_protocol=TEACHER_PROTOCOL,
                actual_training_updates=0,optimizer_created=False,accepted_Xprime=False,all_old_reviews_ignored=True)
            try:
                with guard.work('aligned_LP_'+case['candidate_id']),torch.inference_mode():
                    if case['sample_id'] not in motion_by_A:
                        motion_by_A[case['sample_id']]=wrapper.get_kp_info(wrapper.prepare_source(np.asarray(Image.open(case['A_crop']['crop256']['path']).convert('RGB'))))
                    if case['b_id'] not in appearances:
                        source=wrapper.prepare_source(np.asarray(Image.open(case['B_crop']['crop256']['path']).convert('RGB')))
                        info=wrapper.get_kp_info(source)
                        appearances[case['b_id']]=(info,wrapper.extract_feature_3d(source),wrapper.transform_keypoint(info))
                    s,feature,kp_s=appearances[case['b_id']];a=motion_by_A[case['sample_id']]
                    delta=s['exp'].clone();idx=[1,2,6,11,12,13,14,15,16,17,18,19,20]
                    delta[:,idx,:]=a['exp'][:,idx,:];delta[:,3:5,1]=a['exp'][:,3:5,1]
                    delta[:,5,2]=a['exp'][:,5,2];delta[:,8,2]=a['exp'][:,8,2];delta[:,9,1:]=a['exp'][:,9,1:]
                    rotation=get_rotation_matrix(a['pitch'],a['yaw'],a['roll']);translation=a['t'].clone();translation[...,2]=0
                    driven=s['scale'][...,None]*(s['kp']@rotation+delta)+translation[:,None,:]
                    driven=wrapper.stitching(kp_s,driven)
                    decoded=wrapper.warp_decode(feature,kp_s,driven)['out']
                    require(bool(torch.isfinite(decoded).all()),'Nonfinite LP decoder output')
                    crop=wrapper.parse_output(decoded)[0]
                    require(crop.shape==(512,512,3) and crop.dtype==np.uint8,'Native LP crop RGB512 required')
                    np.savez(folder/'motion_diagnostic.npz',A_rotation=rotation.cpu().numpy(),A_expression=a['exp'].cpu().numpy(),
                        T_expression=s['exp'].cpu().numpy(),used_expression=delta.cpu().numpy(),A_translation=translation.cpu().numpy(),T_scale=s['scale'].cpu().numpy())
                # Real B inverse affine and compositing are CPU-only official operations.
                B=np.asarray(Image.open(case['Brow']['image']['path']).convert('RGB')).copy()
                M=np.asarray(case['B_crop']['M_c2o'])
                mask_crop=cv2.imread(plan['official_pasteback_mask']['path'],cv2.IMREAD_COLOR)
                require(np.array_equal(mask_crop,cfg.mask_crop),'Official pasteback mask differs')
                mask_ori=prepare_paste_back(mask_crop,M,(512,512))
                inverse=_transform_img(crop,M,dsize=(512,512))
                pasted=paste_back(crop,M,B,mask_ori)
                Bmask=np.asarray(Image.open(case['B_mask']['path']).convert('L'))
                require(set(np.unique(Bmask)).issubset({0,255}),'Current exact binary B mask required')
                final=pasted
                require(final.shape==B.shape and final.dtype==np.uint8,'Official final RGB512 required')
                difference=np.abs(final.astype(np.int16)-B.astype(np.int16))
                outside=difference[Bmask==0]
                require(outside.size>0,'Mask diagnostics need actual outside pixels')
                images={'LP_native_crop.png':crop,'LP_inversewarp.png':inverse,'LP_official_pasteback.png':pasted,
                    'B_original.png':B,'B_mask.png':Bmask,'pasteback_alpha.png':(mask_ori*255).clip(0,255).astype(np.uint8),'Xprime.png':final}
                for name,pixels in images.items():Image.fromarray(pixels).save(folder/name)
                shutil.copy2(case['Arow']['source']['image_path'],folder/'A_original.png')
                Ameta=read_bound(case['A_features']);Bmeta=read_bound(case['B_canvas'])
                save_new(folder/'prepared.json',dict(schema='bcanvas_LP_aligned_student_condition_binding_v1',
                    A_features=case['A_features'],B_canvas=case['B_canvas'],A_motion_E63_sha256=Ameta['E63_sha256'],
                    B_condition_sha256=Bmeta['B_concat_sha256'],B_latent_sha256=Bmeta['B_latent_sha256'],
                    A_RGB_in_prepared=False,actual_updates=0,
                    binding_role='Student conditions only; LP motion extractor is separate from course E'))
                row.update(status='generated',output=binding(folder/'Xprime.png'),prepared=binding(folder/'prepared.json'),
                    Arow=case['Arow'],Brow=case['Brow'],B_original=case['Brow']['image'],B_mask=case['B_mask'],
                    actual_B_crop_mapping=case['B_crop']['mapping'],B_M_c2o=case['B_crop']['M_c2o'],
                    LP_native_crop=binding(folder/'LP_native_crop.png'),inverse_warp=binding(folder/'LP_inversewarp.png'),
                    official_pasteback=binding(folder/'LP_official_pasteback.png'),pasteback_alpha=binding(folder/'pasteback_alpha.png'),
                    final_stage='full_official_pasteback',hard_B_mask_projection=False,
                    outside_mask_equal_B=bool(np.array_equal(final[Bmask==0],B[Bmask==0])),
                    outside_mask_max_abs_difference=int(outside.max()),
                    outside_mask_mean_abs_difference=float(outside.mean()),
                    outside_mask_fraction_pixels_changed=float(np.any(outside>0,axis=1).mean()),
                    current_student_B_mask_unchanged=True,
                    no_estimated_posthoc_alignment=True,no_A_pixel_paste=True,teacher_motion_extractor='frozen LivePortrait M, not course E',
                    LP_weights=plan['LP_weights'],LP_commit=COMMIT)
            except Exception as error:
                row.update(error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
                if 'out of memory' in str(error).lower():
                    save_new(folder/'receipt.json',row)
                    report['candidates'][index]={**row,'candidate_receipt':binding(folder/'receipt.json')}
                    raise
            save_new(folder/'receipt.json',row)
            report['candidates'][index]={**row,'candidate_receipt':binding(folder/'receipt.json')}
        with guard.work('check_LP_frozen_bytes_after_finite_candidates',gpu_compute=False):
            after=frozen_digest(modules)
        require(after==before,'Frozen LP weights changed')
        report.update(schedule_closed=True,completed=all(row['status']=='generated' for row in report['candidates']),
                      frozen_after=after,frozen_weights_unchanged=True)
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        for row in report['candidates']:
            if row['status']=='attempted':row.update(status='failed',error=report['error'])
    finally:
        report.update(generated=sum(r['status']=='generated' for r in report['candidates']),
            failed=sum(r['status']=='failed' for r in report['candidates']),
            unattempted=sum(r['status']=='unattempted' for r in report['candidates']),
            elapsed_seconds=time.monotonic()-started,finished_utc=datetime.now(timezone.utc).isoformat())
        report['schedule_closed']=all(row['status'] in ('generated','failed') for row in report['candidates'])
        save_new(out/'terminal_report.json',report)
    print(json.dumps({k:report[k] for k in ('completed','generated','failed','unattempted','actual_training_updates')},ensure_ascii=False))
    return 0 if report['completed'] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True);parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--out');parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:os.environ['CUDA_VISIBLE_DEVICES']=''
    ref=dict(path=str(Path(args.plan).resolve()),sha256=args.plan_sha256);plan=validate(ref)
    if not args.execute:
        print(json.dumps(dict(valid=True,plan=ref,teacher_kind=KIND,case_count=len(plan['cases']),producer_code=binding(__file__),
            actual_training_updates=0,GPU_used=False,LP_models_loaded=False,LP_inference_executed=False),ensure_ascii=False));return
    require(args.out,'Exclusive new output directory required')
    raise SystemExit(execute(ref,plan,args.out))


if __name__=='__main__':main()
