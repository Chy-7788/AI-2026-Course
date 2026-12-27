"""Finite paired crop/closure controls; distinct from frozen centered producer.

The two arms each retain the original eight-pair denominator. No student updates.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path('/home/jihb/人工智能大作业')
CODE_COMMIT = '9b294b3d0536135442ea73cb01e6cb3ca7029dd3'
def protocol(arm):
    assert arm in ('crop_only', 'crop_closure')
    return dict(schema='motion_teacher_cpu_crop_absolute_v1', arm=arm,
        teacher_engine='LivePortrait', frozen=True, relative_motion=False,
        animation_region='all', precision='FP32', torch_compile=False,
        preprocessing='official CPU Cropper det_thresh0.5; 512 square scale2.3 vx0 vy-0.125; flag_do_rot=False retains original roll; RGB256 INTER_AREA',
        source_appearance='internal synthetic T only', canonical_keypoints='T', scale='T',
        expression='A only at original official absolute-mode selected components; remaining T',
        pose='absolute A rotation and xy translation; tz=0', stitching=True,
        eye_retargeting='only if both A203 eye opening ratios <=0.18' if arm=='crop_closure' else False,
        lip_retargeting='only if A203 lip opening ratio <=0.05' if arm=='crop_closure' else False,
        closure_target='actual A203 ratio; eye target first eye as official helper; T keypoints as retarget base',
        closure_thresholds_are_engineering_heuristics=True, lip_normalization=False,
        closure_is_not_guaranteed=True, in_plane_rotation_removed=False,
        output='native RGB512 decoder crop; no source pixel paste or posthoc repair',
        B_required=False, closeness_to_internal_identity_required=False,
        student_G0_unchanged=True, actual_training_updates=0)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def binding(path):
    return dict(path=str(Path(path).absolute()), sha256=sha(path))

def save(path,obj):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    temporary.replace(path)

def inspect(plan):
    data=json.loads(Path(plan).read_text(encoding='utf8'))
    assert data['schema']=='motion_teacher_pilot_inputs_v1'
    assert len(data['pairs'])==8 and len({p['candidate_id'] for p in data['pairs']})==8
    for p in data['pairs']:
        assert p['split']=='train'
        for k in ('source_image','internal_identity','existing_prepared'):
            b=p[k]
            assert sha(b['path'])==b['sha256'], (p['candidate_id'],k)
    repo=ROOT/'third_party/LivePortrait'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    assert commit==CODE_COMMIT,commit
    return data

def frozen_digest(modules):
    digest=hashlib.sha256()
    for name,module in sorted(modules.items()):
        for key,value in sorted(module.state_dict().items()):
            digest.update((name+'/'+key+str(tuple(value.shape))+str(value.dtype)).encode())
            digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()

def execute(plan,out,arm):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Root must explicitly select GPU0 under the existing resource policy'
    PROTOCOL=protocol(arm)
    data=inspect(plan)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    ledger=[dict(candidate_id=p['candidate_id'],sample_id=p['sample_id'],
        source_image=p['source_image'],internal_identity=p['internal_identity'],status='unattempted')
        for p in data['pairs']]
    execution=dict(schema='motion_teacher_execution_v1',completed=False,
        started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        input_plan=binding(plan),producer_code=binding(__file__),
        code_commit=CODE_COMMIT,protocol=PROTOCOL,
        actual_training_updates=0,optimizer_created=False,candidates=ledger)
    save(out/'execution_plan.json',dict(input_plan=binding(plan),producer_code=binding(__file__),protocol=PROTOCOL))
    save(out/'terminal_report.json',execution)
    try:
        import numpy as np
        import cv2
        import torch
        from PIL import Image
        from tools.fetch_motion_teacher_weights_v1 import FILES
        from course.diffusion_sft_v1.resource import ResourceGuard
        repo=ROOT/'third_party/LivePortrait'
        sys.path.insert(0,str(ROOT/'.envs/motion_teacher_deps'))
        sys.path.insert(0,str(repo))
        from src.config.inference_config import InferenceConfig
        from src.config.crop_config import CropConfig
        from src.utils.cropper import Cropper
        from src.utils.retargeting_utils import calc_eye_close_ratio,calc_lip_close_ratio
        from src.live_portrait_wrapper import LivePortraitWrapper
        from src.utils.camera import get_rotation_matrix
        weight_root=ROOT/'weights/motion_teacher/liveportrait'
        weights=[]
        for relative,size,expected in FILES:
            path=weight_root/relative
            assert path.stat().st_size==size and sha(path)==expected, str(path)
            weights.append(binding(path))
        cfg=InferenceConfig(flag_use_half_precision=False,flag_relative_motion=False,
            flag_normalize_lip=False,flag_eye_retargeting=False,flag_lip_retargeting=False,
            flag_stitching=True,flag_do_crop=False,flag_pasteback=False,
            flag_do_torch_compile=False,animation_region='all')
        for key,name in [('F','appearance_feature_extractor'),('M','motion_extractor'),
                         ('G','spade_generator'),('W','warping_module')]:
            setattr(cfg,'checkpoint_'+key,str(weight_root/'base_models'/(name+'.pth')))
        cfg.checkpoint_S=str(weight_root/'retargeting_models/stitching_retargeting_module.pth')
        crop_cfg=CropConfig(insightface_root=str(ROOT/'weights/motion_teacher/insightface'),
            landmark_ckpt_path=str(weight_root/'landmark.onnx'),flag_do_rot=False,det_thresh=.5)
        crop_model_dir=ROOT/'weights/motion_teacher/insightface/models/buffalo_l'
        assert {p.name for p in crop_model_dir.glob('*.onnx')}=={'det_10g.onnx','2d106det.onnx'},'No unbound extra Cropper networks may load'
        crop_weights=[binding(crop_model_dir/name)
                      for name in ('det_10g.onnx','2d106det.onnx')]
        crop_weights.append(binding(weight_root/'landmark.onnx'))
        crop_spec_path=ROOT/'weights/motion_teacher/crop_weights_verified.json'
        crop_spec=json.loads(crop_spec_path.read_text())
        assert {Path(b['path']).name:b['sha256'] for b in crop_weights}==crop_spec['sha256_by_name']
        # Verify the exact three crop weight files before constructing sessions.
        cropper=Cropper(crop_cfg=crop_cfg,flag_force_cpu=True)
        crop_providers={name:model.session.get_providers()
                        for name,model in cropper.face_analysis_wrapper.models.items()}
        crop_providers['landmark203']=cropper.human_landmark_runner.session.get_providers()
        assert all(v==['CPUExecutionProvider'] for v in crop_providers.values()),crop_providers
        execution['crop_weights']=crop_weights
        execution['crop_weights_verification']=binding(crop_spec_path)
        execution['crop_session_providers']=crop_providers
        execution['crop_config']=dict(dsize=512,scale=2.3,vx_ratio=0.,vy_ratio=-.125,flag_do_rot=False,det_thresh=.5,CPU_only=True)
        guard=ResourceGuard(out/'resources')
        with guard.work('load_frozen_motion_teacher',gpu_compute=False):
            torch.manual_seed(20261029)
            wrapper=LivePortraitWrapper(cfg)
            modules={n:getattr(wrapper,n) for n in ['appearance_feature_extractor','motion_extractor','spade_generator','warping_module']}
            modules.update({'retargeting_'+n:m for n,m in wrapper.stitching_retargeting_module.items()})
            for m in modules.values(): m.eval().requires_grad_(False)
            assert not any(p.requires_grad for m in modules.values() for p in m.parameters())
            initial=frozen_digest(modules)
        def encode(path):
            rgb=np.asarray(Image.open(path).convert('RGB'))
            # The upstream Cropper otherwise silently chooses one face.  Keep a
            # multiple-face input as a real failure, with no favorable selection.
            detected=cropper.face_analysis_wrapper.get(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),
                flag_do_landmark_2d_106=False,direction=crop_cfg.direction,max_face_num=0)
            assert len(detected)==1,'Exactly one input face required, got '+str(len(detected))
            crop=cropper.crop_source_image(rgb,crop_cfg)
            assert crop is not None,'No face found by official CPU Cropper'
            assert crop['lmk_crop'].shape==(203,2),crop['lmk_crop'].shape
            assert np.isfinite(crop['lmk_crop']).all(),'Nonfinite original-image203 landmarks'
            assert crop['img_crop'].shape==(512,512,3) and crop['img_crop_256x256'].shape==(256,256,3)
            assert all(crop[k].shape==(3,3) and np.isfinite(crop[k]).all() for k in ('M_o2c','M_c2o'))
            return wrapper.prepare_source(crop['img_crop_256x256']),crop
        appearances={}
        motions={}
        execution.update(teacher_weights=weights,frozen_state_before=initial,parameter_count=sum(p.numel() for m in modules.values() for p in m.parameters()))
        for p,row in zip(data['pairs'],ledger):
            row['status']='running'
            save(out/'terminal_report.json',execution)
            folder=out/p['candidate_id']
            folder.mkdir()
            try:
                with guard.work('teacher_'+p['candidate_id']),torch.inference_mode():
                    identity=p['internal_identity']['identity_id']
                    if identity not in appearances:
                        prepared,t_crop=encode(p['internal_identity']['path'])
                        info=wrapper.get_kp_info(prepared)
                        appearances[identity]=(info,wrapper.extract_feature_3d(prepared),wrapper.transform_keypoint(info),t_crop)
                    if p['sample_id'] not in motions:
                        prepared,a_crop=encode(p['source_image']['path'])
                        motions[p['sample_id']]=(wrapper.get_kp_info(prepared),a_crop)
                    s,feature,kp_s,t_crop=appearances[identity]
                    a,a_crop=motions[p['sample_id']]
                    delta=s['exp'].clone()
                    idx=[1,2,6,11,12,13,14,15,16,17,18,19,20]
                    delta[:,idx,:]=a['exp'][:,idx,:]
                    delta[:,3:5,1]=a['exp'][:,3:5,1]
                    delta[:,5,2]=a['exp'][:,5,2]
                    delta[:,8,2]=a['exp'][:,8,2]
                    delta[:,9,1:]=a['exp'][:,9,1:]
                    rotation=get_rotation_matrix(a['pitch'],a['yaw'],a['roll'])
                    translation=a['t'].clone()
                    translation[...,2]=0
                    kp_new=s['scale'][...,None]*(s['kp']@rotation+delta)+translation[:,None,:]
                    kp_absolute=kp_new.clone()
                    a_eye=calc_eye_close_ratio(a_crop['lmk_crop'][None])
                    a_lip=calc_lip_close_ratio(a_crop['lmk_crop'][None])
                    t_eye=calc_eye_close_ratio(t_crop['lmk_crop'][None])
                    t_lip=calc_lip_close_ratio(t_crop['lmk_crop'][None])
                    assert a_eye.shape==t_eye.shape==(1,2) and a_lip.shape==t_lip.shape==(1,1)
                    assert all(np.isfinite(v).all() and (v>=0).all() for v in (a_eye,a_lip,t_eye,t_lip))
                    eye_applied=arm=='crop_closure' and bool((a_eye<=.18).all())
                    lip_applied=arm=='crop_closure' and bool(a_lip[0,0]<=.05)
                    eye_delta=torch.zeros_like(kp_new)
                    lip_delta=torch.zeros_like(kp_new)
                    combined_eye=combined_lip=None
                    if eye_applied:
                        combined_eye=wrapper.calc_combined_eye_ratio(a_eye,t_crop['lmk_crop'])
                        eye_delta=wrapper.retarget_eye(kp_s,combined_eye)
                        kp_new=kp_new+eye_delta
                    if lip_applied:
                        combined_lip=wrapper.calc_combined_lip_ratio(a_lip,t_crop['lmk_crop'])
                        lip_delta=wrapper.retarget_lip(kp_s,combined_lip)
                        kp_new=kp_new+lip_delta
                    assert eye_delta.shape==lip_delta.shape==kp_new.shape
                    kp_before_stitch=kp_new.clone()
                    kp_new=wrapper.stitching(kp_s,kp_new)
                    decoded=wrapper.warp_decode(feature,kp_s,kp_new)
                    rgb=wrapper.parse_output(decoded['out'])[0]
                    assert rgb.shape==(512,512,3) and rgb.dtype==np.uint8,rgb.shape
                    Image.fromarray(rgb).save(folder/'C.png')
                    Image.fromarray(a_crop['img_crop']).save(folder/'A_crop.png')
                    Image.fromarray(t_crop['img_crop']).save(folder/'T_crop.png')
                    np.savez(folder/'crop_diagnostic.npz',
                        A_landmarks203=a_crop['lmk_crop'],T_landmarks203=t_crop['lmk_crop'],
                        A_M_o2c=a_crop['M_o2c'],T_M_o2c=t_crop['M_o2c'],
                        A_M_c2o=a_crop['M_c2o'],T_M_c2o=t_crop['M_c2o'],
                        A_eye_opening_ratio=a_eye,A_lip_opening_ratio=a_lip,
                        T_eye_opening_ratio=t_eye,T_lip_opening_ratio=t_lip)
                    closure=dict(eye_applied=eye_applied,lip_applied=lip_applied,
                        A_eye_opening_ratio=a_eye.tolist(),A_lip_opening_ratio=a_lip.tolist(),
                        T_eye_opening_ratio=t_eye.tolist(),T_lip_opening_ratio=t_lip.tolist(),
                        combined_eye_ratio=combined_eye.cpu().tolist() if combined_eye is not None else None,
                        combined_lip_ratio=combined_lip.cpu().tolist() if combined_lip is not None else None,
                        landmarks203_coordinates='original A/T input image pixel coordinates; ratios invariant under similarity transforms',
                        operation_order='absolute target + optional eye delta + optional lip delta -> one stitching call')
                    shutil.copy2(p['source_image']['path'],folder/'A.png')
                    Image.open(p['internal_identity']['path']).convert('RGB').save(folder/'T.png')
                    np.savez(folder/'motion_diagnostic.npz',
                        A_rotation=rotation.cpu().numpy(),A_expression=a['exp'].cpu().numpy(),
                        T_expression=s['exp'].cpu().numpy(),used_expression=delta.cpu().numpy(),
                        A_translation=translation.cpu().numpy(),T_scale=s['scale'].cpu().numpy(),
                        kp_absolute_before_retarget=kp_absolute.cpu().numpy(),
                        eye_delta=eye_delta.cpu().numpy(),lip_delta=lip_delta.cpu().numpy(),
                        kp_before_stitch=kp_before_stitch.cpu().numpy(),kp_after_stitch=kp_new.cpu().numpy())
                receipt=dict(schema='motion_teacher_candidate_receipt_v1',
                    candidate_id=p['candidate_id'],sample_id=p['sample_id'],
                    teacher_kind='frozen_motion_transfer',teacher_engine='LivePortrait',
                    producer_plan=binding(out/'execution_plan.json'),
                    source_motion_image=p['source_image'],internal_identity=p['internal_identity'],
                    output=binding(folder/'C.png'),raw_output=binding(folder/'C.png'),
                    resolution=[512,512],actual_training_updates=0,optimizer_created=False,
                    protocol=PROTOCOL,teacher_weights=weights,crop_weights=crop_weights,
                    crop_diagnostic=binding(folder/'crop_diagnostic.npz'),
                    A_crop=binding(folder/'A_crop.png'),T_crop=binding(folder/'T_crop.png'),closure=closure,
                    saved_utc=dt.datetime.now(dt.timezone.utc).isoformat())
                save(folder/'receipt.json',receipt)
                row.update(status='generated',output=binding(folder/'C.png'),receipt=binding(folder/'receipt.json'))
            except Exception as exc:
                row.update(status='failed',error=type(exc).__name__+': '+str(exc))
                (folder/'failure.txt').write_text(traceback.format_exc())
            save(out/'terminal_report.json',execution)
            print(json.dumps(row),flush=True)
        with guard.work('verify_frozen_teacher',gpu_compute=False):
            final=frozen_digest(modules)
        assert initial==final,'Frozen teacher changed'
        assert all(binding(b['path'])==b for b in crop_weights),'Crop weight files changed during execution'
        execution.update(completed=True,frozen_state_after=final,frozen_weights_unchanged=True)
    except BaseException as exc:
        for row in ledger:
            if row['status']=='running':
                row.update(status='failed',error='Interrupted during attempt: '+type(exc).__name__+': '+str(exc))
        execution.update(error=type(exc).__name__+': '+str(exc))
        (out/'fatal_error.txt').write_text(traceback.format_exc())
        raise
    finally:
        execution.update(finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            generated=sum(r['status']=='generated' for r in ledger),
            failed=sum(r['status']=='failed' for r in ledger),
            unattempted=sum(r['status']=='unattempted' for r in ledger))
        save(out/'terminal_report.json',execution)
        print(json.dumps({k:v for k,v in execution.items() if k!='candidates'}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--plan',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--arm',choices=('crop_only','crop_closure'),required=True)
    args=ap.parse_args()
    if args.execute: execute(args.plan,args.out,args.arm)
    else:
        p=inspect(args.plan)
        print(json.dumps(dict(inputs_valid=True,candidate_count=len(p['pairs']),GPU_used=False,inference_executed=False,protocol=protocol(args.arm))))
