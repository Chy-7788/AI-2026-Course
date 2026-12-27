"""Fresh official-native CPU crops, with explicit producer provenance and no historical recovery gate.

Does not alter frozen formal071 sources, model weights or inference settings.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from .formal071 import data as d, stages as s

POLICY=dict(det_thresh=.5,flag_do_rot=False,flag_force_cpu=True,direction='large-small',
            max_face_num=0,selection='official crop_source_image first face',zero_face_fallback=False)


@s._stage_scope()
def crop(manifest_ref,output,start,count,*,_run=None):
    d.need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Fresh portable crop is CPU-only')
    manifest=d.load_manifest(manifest_ref);rows=d.select_rows(manifest,start,count)
    producer=d.bind(__file__)
    out=d.open_stage(output,'crop',manifest_ref,manifest,rows,False,
        configuration=dict(producer_source=producer,policy=POLICY,historical_recovery_used=False))
    _run.update(out=out,rows=rows)
    from . import val20_generalization106_prepare as guards
    records=[];report={};network=models=None;old_threads=old_cv=None
    try:
        network=guards._install_network_guards(report)
        import cv2
        import numpy as np
        import torch
        from PIL import Image
        d.need(not torch.cuda.is_initialized(),'No CUDA initialization for portable crop')
        old_threads,old_cv=torch.get_num_threads(),cv2.getNumThreads()
        torch.set_num_threads(2);cv2.setNumThreads(2)
        models=guards._install_model_guards(torch,report)
        sys.path.insert(0,str(d.ROOT/'.envs/motion_teacher_deps'))
        sys.path.insert(0,str(d.ROOT/'third_party/LivePortrait'))
        from src.config.crop_config import CropConfig
        from src.utils.cropper import Cropper
        guards._check_crop_model_directory()
        cfg=CropConfig(insightface_root=str(d.ROOT/'weights/motion_teacher/insightface'),
            landmark_ckpt_path=str(d.ROOT/'weights/motion_teacher/liveportrait/landmark.onnx'),
            flag_do_rot=False,det_thresh=.5,direction='large-small',max_face_num=0)
        cropper=Cropper(crop_cfg=cfg,flag_force_cpu=True)
        providers={k:v.session.get_providers() for k,v in cropper.face_analysis_wrapper.models.items()}
        providers['landmark203']=cropper.human_landmark_runner.session.get_providers()
        d.need(all(v==['CPUExecutionProvider'] for v in providers.values()),'Official CPU ONNX providers')
        for row in rows:
            folder=d.item_folder(out,row)
            try:
                with Image.open(d.checked(row['input'])) as image:
                    d.need(image.mode=='RGB' and image.size==(1024,1024),'Own official RGB1024 input')
                    rgb=np.asarray(image).copy()
                faces=cropper.face_analysis_wrapper.get(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),
                    flag_do_landmark_2d_106=False,direction=cfg.direction,max_face_num=0)
                d.need(len(faces)>0,'No detected face; retain failed record, no fallback')
                value=cropper.crop_source_image(rgb,cfg)
                d.need(value is not None and value['img_crop'].shape==(512,512,3)
                    and value['img_crop_256x256'].shape==(256,256,3),'Official native own crop')
                with (folder/'crop256.png').open('xb') as stream:
                    Image.fromarray(value['img_crop_256x256']).save(stream,format='PNG')
                with (folder/'mapping.npz').open('xb') as stream:
                    np.savez(stream,M_o2c=value['M_o2c'],M_c2o=value['M_c2o'],lmk_crop=value['lmk_crop'])
                ref=d.write_record(folder,row,'completed',
                    dict(crop256=d.bind(folder/'crop256.png'),mapping=d.bind(folder/'mapping.npz')),
                    face_count=len(faces),rotation_removal=False,providers=providers,
                    producer_source=producer,policy=POLICY,historical_recovery_used=False)
            except Exception as error:
                ref=d.write_record(folder,row,'failed',producer_source=producer,policy=POLICY,**s._error(error))
            records.append(d.read(ref))
        d.need(not torch.cuda.is_initialized() and report['network_attempts']==report['torch_module_init_attempts']
            ==report['torch_checkpoint_load_attempts']==0,'No CUDA, Torch models/checkpoints or network')
        for ref in (producer,manifest_ref,*manifest['model']['crop_weights'],*[r['input'] for r in rows]):
            d.checked(ref)
    finally:
        if models is not None:guards._restore_model_guards(torch,models,report)
        if network is not None:guards._restore_network_guards(network,report)
        if old_threads is not None:torch.set_num_threads(old_threads);cv2.setNumThreads(old_cv)
    _run['model_closure_status']='passed'
    return d.summary(out,records,kind='crop',producer_source=producer,policy=POLICY,
        CPU_protocol=report,historical_recovery_used=False,new_E_forwards=0,generator_forwards=0)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--execute',action='store_true')
    for key in ('manifest','manifest-sha','out'):parser.add_argument('--'+key)
    parser.add_argument('--start',type=int);parser.add_argument('--count',type=int)
    args=parser.parse_args()
    if not args.execute:
        d.need(not any(v for k,v in vars(args).items() if k!='execute'),'Explicit --execute required')
        print(json.dumps(dict(prepared_only=True,models_started=0,files_read=0)));return 0
    d.need(args.manifest and args.manifest_sha and args.out and args.start is not None and args.count is not None,'Explicit own manifest/SHA/output/range')
    ref=d.bind(args.manifest);d.need(ref['sha256']==args.manifest_sha,'Exact frozen manifest SHA')
    summary=d.read(crop(ref,args.out,args.start,args.count))
    print(json.dumps(dict(completed=summary['completed'],failed=summary['failed'],attempted=summary['attempted'])))
    return 0 if summary['failed']==0 and summary['completed']==args.count else 1


if __name__=='__main__':raise SystemExit(main())
