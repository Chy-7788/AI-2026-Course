"""Finite, frozen LivePortrait absolute-motion teacher pilot; no student updates."""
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
PROTOCOL = dict(schema='motion_teacher_absolute_centered_v1',
    teacher_engine='LivePortrait', frozen=True, relative_motion=False,
    animation_region='all', precision='FP32', torch_compile=False,
    preprocessing='existing source_512 and official centered synthetic portrait, RGB resize256 INTER_AREA, no face-alignment model',
    source_appearance='internal synthetic T only', canonical_keypoints='T', scale='T',
    expression='A only at original official absolute-mode selected components; remaining T',
    pose='absolute A rotation and xy translation; tz=0', stitching=True,
    eye_retargeting=False, lip_retargeting=False, lip_normalization=False,
    output='native RGB512 from learned decoder; no A pixel paste or posthoc repair',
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

def execute(plan,out):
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
            # Explicit course adaptation, not the upstream Cropper pipeline.
            rgb=cv2.resize(rgb,(256,256),interpolation=cv2.INTER_AREA)
            return wrapper.prepare_source(rgb)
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
                        prepared=encode(p['internal_identity']['path'])
                        info=wrapper.get_kp_info(prepared)
                        appearances[identity]=(info,wrapper.extract_feature_3d(prepared),wrapper.transform_keypoint(info))
                    if p['sample_id'] not in motions:
                        motions[p['sample_id']]=wrapper.get_kp_info(encode(p['source_image']['path']))
                    s,feature,kp_s=appearances[identity]
                    a=motions[p['sample_id']]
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
                    kp_new=wrapper.stitching(kp_s,kp_new)
                    decoded=wrapper.warp_decode(feature,kp_s,kp_new)
                    rgb=wrapper.parse_output(decoded['out'])[0]
                    assert rgb.shape==(512,512,3) and rgb.dtype==np.uint8,rgb.shape
                    Image.fromarray(rgb).save(folder/'C.png')
                    shutil.copy2(p['source_image']['path'],folder/'A.png')
                    Image.open(p['internal_identity']['path']).convert('RGB').save(folder/'T.png')
                    np.savez(folder/'motion_diagnostic.npz',
                        A_rotation=rotation.cpu().numpy(),A_expression=a['exp'].cpu().numpy(),
                        T_expression=s['exp'].cpu().numpy(),used_expression=delta.cpu().numpy(),
                        A_translation=translation.cpu().numpy(),T_scale=s['scale'].cpu().numpy())
                receipt=dict(schema='motion_teacher_candidate_receipt_v1',
                    candidate_id=p['candidate_id'],sample_id=p['sample_id'],
                    teacher_kind='frozen_motion_transfer',teacher_engine='LivePortrait',
                    producer_plan=binding(out/'execution_plan.json'),
                    source_motion_image=p['source_image'],internal_identity=p['internal_identity'],
                    output=binding(folder/'C.png'),raw_output=binding(folder/'C.png'),
                    resolution=[512,512],actual_training_updates=0,optimizer_created=False,
                    protocol=PROTOCOL,teacher_weights=weights,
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
    args=ap.parse_args()
    if args.execute: execute(args.plan,args.out)
    else:
        p=inspect(args.plan)
        print(json.dumps(dict(inputs_valid=True,candidate_count=len(p['pairs']),GPU_used=False,inference_executed=False,protocol=PROTOCOL)))
