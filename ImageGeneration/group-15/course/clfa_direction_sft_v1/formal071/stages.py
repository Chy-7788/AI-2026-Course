"""Explicit independent crop / frozen LP-E / original071 native sampling.

Imports here do not instantiate models. Model imports remain inside stages.
No teacher rendering, optimizer, metric service, fallback image or upload.
"""
from __future__ import annotations
import gc
from functools import wraps
import os
from pathlib import Path
import sys
import traceback
from . import data as d


def numeric_flags(torch):
    return dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark,deterministic=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,num_threads=torch.get_num_threads())


def set_numeric_protocol(torch):
    before=numeric_flags(torch)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False; torch.use_deterministic_algorithms(True,warn_only=False)
    effective=numeric_flags(torch)
    expected=dict(matmul_tf32=False,cudnn_tf32=False,cudnn_benchmark=False,deterministic=True,deterministic_warn_only=False)
    d.need(all(effective[k]==v for k,v in expected.items()),
        'Exact original006 deterministic FP32/TF32-off protocol')
    return dict(before=before,effective=effective)


def restore_numeric_protocol(torch,report):
    report['after_work']=numeric_flags(torch)
    report['caller_state_unchanged_during_work']=report['after_work']==report['effective']
    report['unchanged_during_work']=all(report['after_work'][k]==report['effective'][k]
        for k in ('matmul_tf32','cudnn_tf32','cudnn_benchmark','deterministic','deterministic_warn_only'))
    previous=report['before']
    torch.backends.cuda.matmul.allow_tf32=previous['matmul_tf32']; torch.backends.cudnn.allow_tf32=previous['cudnn_tf32']
    torch.backends.cudnn.benchmark=previous['cudnn_benchmark']
    torch.backends.cudnn.deterministic=previous['cudnn_deterministic']; torch.set_num_threads(previous['num_threads'])
    torch.use_deterministic_algorithms(previous['deterministic'],warn_only=previous['deterministic_warn_only'])
    report['restored']=numeric_flags(torch)==previous


def _stage_scope(*,numeric=False):
    """Preserve caller globals and record failures; never retries or suppresses."""
    def decorate(worker):
        @wraps(worker)
        def call(*args,**kwargs):
            old_path=list(sys.path); old_cwd=os.getcwd()
            keys=(*d.ENV,'CLIP_DOWNLOAD_ROOT','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')
            old_env={key:os.environ.get(key) for key in keys}
            state=dict(model_closure_status='not_completed'); protocol=None; caught=None; restoration_errors=[]
            try:
                if numeric:
                    import torch
                    protocol=set_numeric_protocol(torch)
                result=worker(*args,**kwargs,_run=state)
                state['work_returned']=True
                return result
            except BaseException as error:
                caught=error; state['work_returned']=False; state.update(_error(error))
                raise
            finally:
                try:
                    if protocol is not None: restore_numeric_protocol(torch,protocol)
                except BaseException as error: restoration_errors.append('numeric: '+repr(error))
                try:
                    sys.path[:]=old_path; os.chdir(old_cwd)
                    for key,value in old_env.items():
                        if value is None: os.environ.pop(key,None)
                        else: os.environ[key]=value
                except BaseException as error: restoration_errors.append('process_globals: '+repr(error))
                restored=(sys.path==old_path and os.getcwd()==old_cwd and {key:os.environ.get(key) for key in keys}==old_env
                    and not restoration_errors and (protocol is None or protocol.get('restored') and protocol.get('unchanged_during_work')))
                if 'out' in state:
                    rows=state.pop('rows'); out=state.pop('out'); statuses=[]
                    for row in rows:
                        try:
                            record=d.prior(out,row)
                            statuses.append(dict(id=row['id'],status='unattempted' if record is None else record['status']))
                        except BaseException as error: statuses.append(dict(id=row['id'],status='incomplete_or_invalid',error=repr(error)))
                    closure=dict(schema='formal071_actual_stage_closure_v1',created_utc=d.now(),
                        operationally_closed=bool(state.get('work_returned') and restored and state['model_closure_status'] in ('passed','not_loaded')),
                        numeric_protocol=protocol,process_globals_restored=restored,restoration_errors=restoration_errors,
                        rows=statuses,selected=len(rows),completed=sum(r['status']=='completed' for r in statuses),
                        failed=sum(r['status']=='failed' for r in statuses),unattempted=sum(r['status']=='unattempted' for r in statuses),
                        incomplete=sum(r['status']=='incomplete_or_invalid' for r in statuses),training_updates=0,
                        automatic_retry=False,automatic_followup=False,**state)
                    try: d.save_new(_fresh_runtime(out,'closure').with_suffix('.json'),closure)
                    except BaseException:
                        if caught is None: raise
                if caught is None and not restored:
                    raise RuntimeError('Formal stage global/numeric restoration failed; preserved closure')
        return call
    return decorate


def _roots(roots):
    return {str(d.project(p)):d.bind(d.project(p)/'stage.json') for p in roots}


def _upstream(roots,kind,manifest_ref,row):
    matches=[]
    for root in roots:
        contract=d.read(d.bind(d.project(root)/'stage.json'))
        if row['id'] in contract['ids']: matches.append(root)
    d.need(len(matches)==1,'Exactly one explicit own upstream stage for '+row['id'])
    return d.upstream_record(matches[0],kind,manifest_ref,row),d.bind(d.project(matches[0])/'items'/row['id']/'record.json')


def _error(error): return dict(error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())


def _fresh_runtime(out,label):
    return next(out/(label+'_'+str(i).zfill(4)) for i in range(1,10000)
        if not (out/(label+'_'+str(i).zfill(4))).exists() and not (out/(label+'_'+str(i).zfill(4)+'.json')).exists())


@_stage_scope()
def crop(manifest_ref,output,start,count,*,resume=False,_run=None):
    d.need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU crop process must explicitly hide GPUs')
    m=d.load_manifest(manifest_ref); rows=d.select_rows(m,start,count)
    out=d.open_stage(output,'crop',manifest_ref,m,rows,resume)
    _run.update(out=out,rows=rows)
    existing=[d.prior(out,row) for row in rows]
    if all(record is not None for record in existing):
        _run['model_closure_status']='not_loaded'
        return d.summary(out,existing,kind='crop',contract=d.bind(out/'stage.json'),new_models_loaded=0)
    from .. import val20_generalization106_prepare as original
    records=[]; report={}; previous_network=previous_models=old_threads=old_cv=None
    try:
        previous_network=original._install_network_guards(report)
        import cv2
        import numpy as np
        import torch
        from PIL import Image
        d.need(not torch.cuda.is_initialized(),'CPU crop must not initialize CUDA')
        old_threads,old_cv=torch.get_num_threads(),cv2.getNumThreads()
        torch.set_num_threads(2); cv2.setNumThreads(2)
        previous_models=original._install_model_guards(torch,report)
        sys.path.insert(0,str(d.ROOT/'.envs/motion_teacher_deps'))
        sys.path.insert(0,str(d.ROOT/'third_party/LivePortrait'))
        from src.config.crop_config import CropConfig
        from src.utils.cropper import Cropper
        original._check_crop_model_directory()
        cfg=CropConfig(insightface_root=str(d.ROOT/'weights/motion_teacher/insightface'),
            landmark_ckpt_path=str(d.ROOT/'weights/motion_teacher/liveportrait/landmark.onnx'),
            flag_do_rot=False,det_thresh=.5)
        cropper=Cropper(crop_cfg=cfg,flag_force_cpu=True)
        providers={k:v.session.get_providers() for k,v in cropper.face_analysis_wrapper.models.items()}
        providers['landmark203']=cropper.human_landmark_runner.session.get_providers()
        d.need(all(v==['CPUExecutionProvider'] for v in providers.values()),'Official CPU ONNX crop only')
        for row in rows:
            previous=d.prior(out,row)
            if previous is not None: records.append(previous); continue
            folder=d.item_folder(out,row)
            try:
                with Image.open(d.checked(row['input'])) as image:
                    d.need(image.mode=='RGB' and image.size==(1024,1024),'Own original RGB1024 input')
                    rgb=np.asarray(image).copy()
                faces=cropper.face_analysis_wrapper.get(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),
                    flag_do_landmark_2d_106=False,direction=cfg.direction,max_face_num=0)
                d.need(len(faces)==1,'Exactly one original test face; keep other cases failed, never replace')
                value=cropper.crop_source_image(rgb,cfg)
                d.need(value is not None and value['img_crop'].shape==(512,512,3)
                    and value['img_crop_256x256'].shape==(256,256,3),'Official own512/256 crop')
                with (folder/'crop256.png').open('xb') as stream: Image.fromarray(value['img_crop_256x256']).save(stream,format='PNG')
                with (folder/'mapping.npz').open('xb') as stream:
                    np.savez(stream,M_o2c=value['M_o2c'],M_c2o=value['M_c2o'],lmk_crop=value['lmk_crop'])
                ref=d.write_record(folder,row,'completed',dict(crop256=d.bind(folder/'crop256.png'),mapping=d.bind(folder/'mapping.npz')),
                    face_count=1,rotation_removal=False,recipe='official_CPU_flag_do_rot_false_det_thresh_.5',providers=providers)
            except Exception as error: ref=d.write_record(folder,row,'failed',**_error(error))
            records.append(d.read(ref))
        d.need(not torch.cuda.is_initialized() and report['network_attempts']==report['torch_module_init_attempts']
            ==report['torch_checkpoint_load_attempts']==0,'No crop CUDA/Torch model/checkpoint/network execution')
    finally:
        if previous_models is not None: original._restore_model_guards(torch,previous_models,report)
        if previous_network is not None: original._restore_network_guards(previous_network,report)
        if old_threads is not None: torch.set_num_threads(old_threads); cv2.setNumThreads(old_cv)
    _run['model_closure_status']='passed'
    return d.summary(out,records,kind='crop',contract=d.bind(out/'stage.json'),CPU_protocol=report)


def _save_points(path,values):
    import numpy as np
    with path.open('xb') as stream: np.savez_compressed(stream,**values)
    return d.bind(path)


def read_test_condition(record,row,model):
    """Explicit test semantics, original031 computation; never relabel as val."""
    import numpy as np
    from ..motion_delta_film031 import prepare as motion
    d.need(record['status']=='completed' and record['split']==row['split']=='test'
        and record['id']==row['id'] and record['input']==row['input']
        and record['representation']==motion.REPRESENTATION and record['normalization']==model['normalization']
        and record['B_template']==model['B_template'],'Exact own test row/normalization/B template')
    cr=d.read(record['crop_record'])
    d.need(cr['id']==row['id'] and cr['input']==row['input'] and cr['split']=='test' and cr['status']=='completed','Own completed original test crop')
    for ref in cr['artifacts'].values(): d.checked(ref)
    with np.load(d.checked(record['artifacts']['points']),allow_pickle=False) as stored:
        d.need(set(stored.files)=={'B_kp_source','post_stitch_D','raw_delta','delta_standardized'},'Exactly four test point arrays')
        arrays={k:stored[k].copy() for k in stored.files}
    with np.load(d.checked(model['B_template']),allow_pickle=False) as stored: B=stored['B_kp_source'].copy()
    d.need(all(arrays[k].dtype==np.float32 and arrays[k].shape==(1,21,3) and bool(np.isfinite(arrays[k]).all())
        for k in ('B_kp_source','post_stitch_D')) and np.array_equal(arrays['B_kp_source'],B),'Finite own points and exact original B')
    raw=np.ascontiguousarray((arrays['post_stitch_D']-B).reshape(1,63))
    nr=dict(path=model['normalization']['path'],sha256=model['normalization']['sha256'])
    expected=motion.normalize_delta(raw,motion.load_normalization(nr))
    d.need(all(arrays[k].shape==(1,63) and arrays[k].dtype==np.float32 and bool(np.isfinite(arrays[k]).all())
        for k in ('raw_delta','delta_standardized')) and np.array_equal(raw,arrays['raw_delta'])
        and np.array_equal(expected,arrays['delta_standardized']),'Exact raw/source/drive and unchanged TRAIN66 standardization; no clipping')
    return expected


@_stage_scope(numeric=True)
def extract(manifest_ref,output,roots,start,count,*,resume=False,_run=None):
    d.need({k:os.environ.get(k) for k in d.ENV}==d.ENV,'Original explicit GPU0/three-env contract')
    m=d.load_manifest(manifest_ref); rows=d.select_rows(m,start,count)
    out=d.open_stage(output,'E',manifest_ref,m,rows,resume,_roots(roots))
    _run.update(out=out,rows=rows)
    existing=[d.prior(out,row) for row in rows]
    for row,record in zip(rows,existing):
        if record is not None and record['status']=='completed': read_test_condition(record,row,m['model'])
    if all(record is not None for record in existing):
        _run['model_closure_status']='not_loaded'
        return d.summary(out,existing,kind='E',contract=d.bind(out/'stage.json'),new_models_loaded=0,actual_forwards=dict(M=0,stitching=0))
    import numpy as np
    import torch
    from PIL import Image
    from course.diffusion_sft_v1.resource import ResourceGuard
    from ..lp_spatial_condition006 import prepare as geometry
    from ..motion_delta_film031 import prepare as motion
    sys.path.insert(0,str(d.ROOT/'third_party/LivePortrait'))
    from src.modules.motion_extractor import MotionExtractor
    from src.modules.stitching_retargeting_network import StitchingRetargetingNetwork
    from src.utils.camera import headpose_pred_to_degree,get_rotation_matrix
    guard=ResourceGuard(_fresh_runtime(out,'resources')); modules={}; records=[]; counts=dict(M=0,stitching=0)
    _run['actual_forwards']=counts
    before=None
    try:
        with guard.work('formal071_load_frozen_M_S',gpu_compute=False),torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261029)
            M=MotionExtractor(**m['model']['E_config']['M'])
            S=StitchingRetargetingNetwork(**m['model']['E_config']['S'])
            M.load_state_dict(torch.load(d.checked(m['model']['E_weights']['motion_extractor.pth']),map_location='cpu',weights_only=True),strict=True)
            state=torch.load(d.checked(m['model']['E_weights']['stitching_retargeting_module.pth']),map_location='cpu',weights_only=True)['retarget_shoulder']
            S.load_state_dict({(k[7:] if k.startswith('module.') else k):v for k,v in state.items()},strict=True); del state
            modules=dict(M=M.eval().requires_grad_(False).cuda(),S=S.eval().requires_grad_(False).cuda())
            before=geometry.frozen_sha(modules)
        with np.load(d.checked(m['model']['B_template']),allow_pickle=False) as stored: B_arrays={k:stored[k].copy() for k in stored.files}
        B={k[2:]:torch.from_numpy(v).cuda() for k,v in B_arrays.items() if k!='B_kp_source'}
        kp_source=torch.from_numpy(B_arrays['B_kp_source']).cuda()
        mask=torch.as_tensor(geometry.expression_mask(),device='cuda:0')
        normalization=motion.load_normalization({k:m['model']['normalization'][k] for k in ('path','sha256')})
        for row in rows:
            previous=d.prior(out,row)
            if previous is not None: records.append(previous); continue
            folder=d.item_folder(out,row)
            try:
                cr,crref=_upstream(roots,'crop',manifest_ref,row)
                with Image.open(d.checked(cr['artifacts']['crop256'])) as image:
                    d.need(image.mode=='RGB' and image.size==(256,256),'Own bound RGB256 crop')
                    pixels=np.asarray(image).copy()
                with guard.work('formal071_E_'+row['id']),torch.inference_mode():
                    x=torch.from_numpy(pixels[None].astype(np.float32)/255.).permute(0,3,1,2).cuda()
                    counts['M']+=1; raw=M(x)
                    d.need(set(raw)=={'pitch','yaw','roll','t','exp','scale','kp'},'Original frozen M fields')
                    pose={k:headpose_pred_to_degree(raw[k])[:,None] for k in ('pitch','yaw','roll')}
                    rotation=get_rotation_matrix(pose['pitch'],pose['yaw'],pose['roll'])
                    used=B['expression'].clone(); used[:,mask]=raw['exp'].reshape(1,21,3)[:,mask]
                    xy=raw['t'][:,:2]
                    translation=torch.cat((xy,torch.zeros((1,1),device='cuda:0')),dim=1)
                    pre=B['scale'][...,None]*(B['canonical_kp']@rotation+used)+translation[:,None,:]
                    counts['stitching']+=1; delta=S(torch.cat((kp_source.reshape(1,-1),pre.reshape(1,-1)),dim=1))
                    d.need(delta.shape==(1,65) and bool(delta.isfinite().all()),'Original finite stitching63+xy')
                    post=pre.clone(); post+=delta[:,:63].reshape(1,21,3); post[:,:,:2]+=delta[:,63:].reshape(1,1,2)
                    source=B_arrays['B_kp_source'].copy(); drive=post.cpu().numpy().copy()
                raw_delta=np.ascontiguousarray((drive-source).reshape(1,63))
                values=dict(B_kp_source=source,post_stitch_D=drive,raw_delta=raw_delta,
                    delta_standardized=motion.normalize_delta(raw_delta,normalization))
                pref=_save_points(folder/'points.npz',values)
                value=dict(id=row['id'],input=row['input'],split='test',status='completed',artifacts=dict(points=pref),
                    crop_record=crref,representation=motion.REPRESENTATION,normalization=m['model']['normalization'],B_template=m['model']['B_template'])
                read_test_condition(value,row,m['model'])
                ref=d.write_record(folder,row,'completed',value['artifacts'],crop_record=crref,
                    representation=motion.REPRESENTATION,normalization=m['model']['normalization'],B_template=m['model']['B_template'])
            except Exception as error:
                ref=d.write_record(folder,row,'failed',**_error(error)); records.append(d.read(ref))
                if isinstance(error,RuntimeError): raise
                continue
            records.append(d.read(ref))
        d.need(before==geometry.frozen_sha(modules) and all(not mod.training and all(not p.requires_grad and p.grad is None for p in mod.parameters()) for mod in modules.values()),'Frozen E weights/eval/grad unchanged')
        _run['model_closure_status']='passed'
        return d.summary(out,records,kind='E',contract=d.bind(out/'stage.json'),actual_forwards=counts,E_frozen=True,B_M_forwards=0,teachers=0)
    except BaseException as error:
        _run['primary_runtime_error']=_error(error)
        raise
    finally:
        try: modules.clear(); gc.collect(); torch.cuda.empty_cache()
        except BaseException as error:
            _run['runtime_close_error']=_error(error)
            if 'primary_runtime_error' not in _run: raise


def check_native_audit(audit,arm,condition_sha):
    d.need(audit['schema']=='motion_delta_film031_actual_sampling_v1' and audit['status']=='completed'
        and audit['seed']==0 and audit['CFG']==0. and audit['eta']==1. and audit['weights_on'] is (arm=='071')
        and audit['UNet_calls']==len(audit['timesteps'])==len(audit['step_noise_sha256'])==46
        and audit['actual_training_updates']==0 and audit['FaRL_on'] is False
        and audit['A_RGB_reads']==audit['A_VAE_encodes']==0 and audit['LP_RGB_to_G'] is False
        and audit['Xprime_RGB_to_sampler'] is False and audit['hard_sampler_projection'] is False
        and audit['final_B_pasteback'] is False and audit['FaRL_gradient_norms']==[]
        and audit['zero_correction_calls']==46 and audit['actual_condition_sha256']==condition_sha
        and audit['delta_applied_to_uc_and_c'] is (arm=='071')
        and (audit['actual_CFG_condition_sha256'] is None) is (arm=='G0')
        and audit['actual_film_site_count']==(184 if arm=='071' else 0)
        and audit['trainables_and_callables_restored'] is True,'Actual original native sampling audit, explicit G0/071 arm')


@_stage_scope(numeric=True)
def sample(manifest_ref,output,roots,start,count,*,resume=False,arm='071',_run=None):
    d.need(arm in ('G0','071'),'Only explicit same-native G0 or071 arm')
    d.need({k:os.environ.get(k) for k in d.ENV}==d.ENV,'Original explicit GPU0/three-env contract')
    m=d.load_manifest(manifest_ref); rows=d.select_rows(m,start,count)
    out=d.open_stage(output,'sample_'+arm,manifest_ref,m,rows,resume,_roots(roots),dict(arm=arm,adapter_enabled=arm=='071'))
    _run.update(out=out,rows=rows,arm=arm)
    existing=[d.prior(out,row) for row in rows]
    for row,record in zip(rows,existing):
        if record is not None:
            d.need(record['arm']==arm,'Resume sample record belongs to same explicit arm')
            if record['status']=='completed':
                from ..bounded_film155_probe import condition_sha
                condition=read_test_condition(d.read(record['E_record']),row,m['model'])
                check_native_audit(d.read(record['artifacts']['audit']),arm,condition_sha(condition))
                d.need(record['actual_UNet']==46 and record['actual_VAE_decodes']==1,'Original measured complete arm counters')
    if all(record is not None for record in existing):
        _run['model_closure_status']='not_loaded'
        return d.summary(out,existing,kind='sample_'+arm,arm=arm,contract=d.bind(out/'stage.json'),new_models_loaded=0,new_images=0,actual_UNet=0,actual_VAE_decodes=0)
    native=out/'native'
    if not native.exists(): native.mkdir()
    import torch
    from torchvision.utils import save_image
    from .. import bounded_film155_probe as parent
    from .. import train66_region_sft025 as cached
    from .. import training as helpers
    from ..lp_spatial_condition006 import prepare as geometry
    from ..motion_delta_film031.runtime import Runtime
    from ..runtime import tensor_sha
    records=[]; runtime=None; named={}; before=None; actual_images=0; handles=[]
    counts=dict(VAE_decodes=0,VAE_encodes=0)
    _run['actual_VAE_counts']=counts
    original,training,trained,sidecar=parent.training_metadata()
    d.need(d.bind(geometry.path_for(parent.FINAL071['path']))==m['model']['checkpoint'],'Only frozen original071 checkpoint')
    view=dict(checkpoint=parent.FINAL071,checkpoint_sidecar=sidecar,expected_loaded_trainable_hashes=trained['final_trainable_hashes'])
    try:
        runtime=Runtime(_fresh_runtime(out,'runtime'),geometry.read(training['assets_plan'])['assets'],load_farl=False)
        named=runtime.install_trainables(seed=20261030)
        d.need(original.hashes(named)==training['expected_initial_trainable_hashes'],'Original clean264 install')
        with runtime.guard.work('formal071_frozen_before',gpu_compute=False): before=helpers.fingerprint(runtime,named)
        d.need(before==training['frozen_base_fingerprint'],'Same original frozen G0')
        parent.strict_load071(runtime,named,view,trained)
        prepared=cached.load_prepared_B(runtime,training['B_records']['B01'])
        def count_decode(module,args): counts['VAE_decodes']+=1
        def forbid_encode(module,args):
            counts['VAE_encodes']+=1
            raise ValueError('Native formal samples forbid new VAE encoding')
        handles=[runtime.model.first_stage_model.decoder.register_forward_pre_hook(count_decode),
            runtime.model.first_stage_model.encoder.register_forward_pre_hook(forbid_encode)]
        flags=original.runtime_flags(torch)
        with torch.random.fork_rng(devices=[0]):
            for row in rows:
                previous=d.prior(out,row)
                if previous is not None: records.append(previous); continue
                folder=d.item_folder(out,row)
                try:
                    er,erref=_upstream(roots,'E',manifest_ref,row)
                    condition=read_test_condition(er,row,m['model'])
                except Exception as error:
                    records.append(d.read(d.write_record(folder,row,'failed',stage='condition_input',arm=arm,**_error(error)))); continue
                try:
                    calls,decodes=runtime.unet_calls,counts['VAE_decodes']
                    tensor=torch.from_numpy(condition.copy()).to(runtime.empty.device).detach()
                    result=runtime.sample(prepared,tensor,seed=0,weights_on=arm=='071')
                    check_native_audit(result['audit'],arm,tensor_sha(tensor))
                    d.need(runtime.unet_calls-calls==46 and counts['VAE_decodes']-decodes==1
                        and counts['VAE_encodes']==0,'Actual hook/counter46 native UNet and1 VAE decode, no encode')
                    image_path=d.project(native/(row['id']+'.png')); d.need(not image_path.exists(),'Never overwrite prior native output')
                    with image_path.open('xb') as stream: save_image((result['output_tensor'][0]+1.)/2.,stream,format='PNG')
                    audit=d.save_new(folder/'audit.json',result['audit'])
                    ref=d.write_record(folder,row,'completed',dict(image=d.bind(image_path),audit=audit),
                        E_record=erref,checkpoint=m['model']['checkpoint'],arm=arm,adapter_enabled=arm=='071',
                        actual_UNet=runtime.unet_calls-calls,actual_VAE_decodes=counts['VAE_decodes']-decodes)
                    actual_images+=1; records.append(d.read(ref))
                except Exception as error:
                    artifacts={}
                    if runtime.sample_audit is not None: artifacts['partial_audit']=d.save_new(folder/'failed_audit.json',runtime.sample_audit)
                    records.append(d.read(d.write_record(folder,row,'failed',artifacts,stage='native_sampling',arm=arm,
                        actual_UNet=runtime.unet_calls-calls,actual_VAE_decodes=counts['VAE_decodes']-decodes,**_error(error))))
                    raise  # no automatic OOM/model retry or continuation after runtime errors
        d.need(original.hashes(named)==trained['final_trainable_hashes'] and original.runtime_flags(torch)==flags
            and all(p.grad is None for p in runtime.model.parameters()),'071/flags/all gradients unchanged')
        runtime.check_frozen()
        with runtime.guard.work('formal071_frozen_after',gpu_compute=False): after=helpers.fingerprint(runtime,named)
        d.need(before==after==training['frozen_base_fingerprint'],'Frozen original G0 unchanged')
        d.need(runtime.unet_calls==46*actual_images and counts['VAE_decodes']==actual_images and counts['VAE_encodes']==0,
            'Only measured current-run46-step native samples and decoder hooks')
        actual_UNet=runtime.unet_calls
    except BaseException as error:
        _run['primary_runtime_error']=_error(error)
        raise
    finally:
        try:
            for handle in handles: handle.remove()
            if runtime is not None:
                _run['actual_UNet']=runtime.unet_calls
                runtime.close()
        except BaseException as error:
            _run['runtime_close_error']=_error(error)
            if 'primary_runtime_error' not in _run: raise
    _run['model_closure_status']='passed'
    return d.summary(out,records,kind='sample_'+arm,arm=arm,adapter_enabled=arm=='071',contract=d.bind(out/'stage.json'),new_images=actual_images,
        actual_UNet=actual_UNet,actual_VAE_decodes=counts['VAE_decodes'],actual_VAE_encodes=counts['VAE_encodes'],new_E=0,teachers=0,model_closed=True)
