"""CPU-only TRAIN4/two-seed measurement, after two actual native AI reviews.

Exactly one shared G0 is measured per seed. Eight repeated source-seed pairs
come from four training sources; summaries are descriptive, not generalization.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from .common import ROOT,NAMESPACE,binding,read_bound,require,save_new,sha
from .e_sideprobe_evaluate import SOURCE_IDS,SEEDS,validate_protocol,audit_terminal,evaluation_code

SCHEMA='bcanvas_E_sideprobe_train4_two_seed_CPU_measurement_v1'
REVIEW_SCHEMA='bcanvas_E_sideprobe_actual_native_AI_review_v1'
FACENET_FP='c98242fad0c73376044afda5301180ffe2b00be85c418e4e904eea44d5716cff'
METRICS=dict(expression_cosine=1,expression_mse=-1,head_degrees=-1,mouth_mse=-1,
    eye_33_133_mse=-1,eye_362_263_mse=-1,FaceNet_C_A=-1,ArcFace_C_A=-1)
ATTRIBUTE_METRICS={k:v for k,v in METRICS.items() if not k.endswith('_C_A')}
ATTR_KEYS=tuple(ATTRIBUTE_METRICS)
MEASUREMENT=dict(fixed_distinct_training_sources=4,fixed_source_seed_pairs=8,fixed_arm_rows=16,
    unique_generated_C_budget=10,unique_metric_images_maximum=18,shared_G0_per_seed=1,
    conditioning='same original B01, generic positive/empty uc, CFG4, eta1, initial and all46 noises; only continuous E residual differs',
    E='same frozen course E; overlaps student condition; motion proxy, not independent ground truth',
    crop='fresh fullframe256 official MP ROI; width/height x1.5 unrotated PIL EXTENT BILINEAR512 zero outside; fresh crop256 detection',
    E_primary='own crop expression51, DECA rotation and three geometry ratios; original attribute_metrics math',
    head='crop-sensitive DECA angular error proxy, not pose ground truth',
    FaceNet='own crop512; original bilinear160 RGB[-1,1], normalized512; exactly one fullframe and crop MP face',
    ArcFace='own original RGB512 fresh MP5; original uint8 ONNX warpAffine112; CPUExecutionProvider',
    no_A_crop_reused_for_C=True,detection_failure='NA, never zero/fallback/replacement',
    comparison='Gtheta minus shared G0 per source-seed; invalid control pair means all paired metrics NA',
    summaries='per seed and all8 repeated pairs; means/medians and directions only; no CI/significance/composite',
    dependence='four distinct TRAIN sources; two seeds per source; four pairs share each seed G0',
    teacher_fit='separate C/Xprime attribute metrics only; fitting imperfect Xprime is not better A fidelity',
    native_review='two independent explicit AI reviews of actual originals before any numeric scoring; roles visible',
    hidden_role_blindness_claimed=False,identity_models_are_proxies=True,privacy_certified=False,
    generalization_claimed=False,no_replacements=True,test_pixels_read=False)


def pins():
    names=('course/motion_teacher_v1/score_teacher_cpu.py','course/ab_condition_v1/candidate_score.py',
        'course/diffusion_sft_v1/score_images.py','course/diffusion_sft_v1/score_roi.py',
        'course/models/geometry_affine_dp2_v1.py','course/models/nonidentity_deca.py',
        'course/models/attribute_cosine_dp2_v1.py','course/models/frozen_expression_torch_v1.py',
        'course/models/frozen_lite_torch_v2.py','course/models/native_relearn_utils_v1.py',
        'course/evaluation/identity_arcface.py','course/identity_geometry_probe_v1/mp_worker.py',
        'course/identity_geometry_probe_v1/arcface_bridge.py','weights/mediapipe/face_landmarker_float16_v1.task',
        'weights/mediapipe/frozen_torch_graph_v1/graph.json','weights/mediapipe/frozen_torch_graph_v1/constants.npz',
        'weights/deca/deca_model.tar','weights/deca/deca_model.tar.source.json',
        'weights/arcface/w600k_mbf.onnx','weights/face_diffusion/facenet.pth',
        'third_party/Face-Anonymization/assets/face_recognition_models/facenet.py',
        'tools/check_E_sideprobe_environment_cpu.py',
        'outputs/course/bcanvas_motion_v1/richer_region_attributes_env_repair001/attributes_python_clean.sh')
    return {**evaluation_code(),**{n:binding(ROOT/n) for n in names}}


def E_provenance(sources):
    refs=[binding(Path(s['A_features']['path']).parent.parent/'model_audit.json') for s in sources]
    require(all(r==refs[0] for r in refs),'All TRAIN4 must use the same original E provenance')
    original=read_bound(refs[0]);value=original['E_fingerprint']
    require(isinstance(value,str) and len(value)==64,'Actual original E fingerprint required')
    return refs[0],value


def validate_environment(reference):
    check=read_bound(reference)
    require(check.get('schema')=='bcanvas_E_sideprobe_three_process_environment_CPU_check_v1'
        and check.get('completed') is True and check.get('code')==binding(ROOT/'tools/check_E_sideprobe_environment_cpu.py')
        and check.get('wrapper')==binding(ROOT/'outputs/course/bcanvas_motion_v1/richer_region_attributes_env_repair001/attributes_python_clean.sh')
        and all(check.get(k) is False for k in ('models_loaded','GPU_used','images_read','metrics_computed','CUDA_initialized','unique_score_claim_consumed')),
        'Actual current three-process no-model environment check required')
    require(len(check['executions'])==3 and all(r['returncode']==0 for r in check['executions']),'All three process checks must pass')
    for execution in check['executions']:
        for value in execution['resolution'].values():
            if isinstance(value,dict) and set(value)=={'path','sha256'}:
                require(binding(value['path'])==value,'Measured dependency file changed')
    return check


def frozen_plan(reference):
    plan=read_bound(reference);protocol,_,_,sources=validate_protocol(plan['protocol'])
    provenance,fingerprint=E_provenance(sources)
    require(plan.get('schema')==SCHEMA and plan.get('frozen') is True and plan.get('measurement')==MEASUREMENT
        and plan.get('metrics')==METRICS and plan.get('attribute_metrics')==ATTRIBUTE_METRICS
        and plan.get('pins')==pins() and plan.get('original_E_provenance')==provenance
        and plan.get('E_fingerprint')==fingerprint,'Frozen current measurement/math/code/E provenance differs')
    validate_environment(plan['environment_check'])
    return plan,protocol,sources


def actual_images(measurement_ref,terminal_ref):
    plan,protocol,sources=frozen_plan(measurement_ref)
    audit=audit_terminal(terminal_ref,plan['protocol'])
    require(audit['all10_attempts_present'],'Keep all10 unique attempts, including failures')
    terminal=read_bound(terminal_ref)
    require(datetime.fromisoformat(plan['created_utc'])<datetime.fromisoformat(terminal['started_utc']),
        'Actual measurement choices must predate sampling')
    images=[]
    for source in sources:
        for role,field in [('A','A'),('Xprime','teacher')]:
            images.append(dict(image_id=role+'_'+source['candidate_id'],role=role,
                candidate_id=source['candidate_id'],**source[field]))
    for sr in terminal['seeds']:
        for receipt in [sr['G0'],*sr['Gtheta']]:
            if receipt.get('output'):
                image_id=receipt['model_role']+'_'+str(sr['seed'])
                if receipt['model_role']=='Gtheta':image_id+='_'+receipt['candidate_id']
                images.append(dict(image_id=image_id,role=receipt['model_role'],seed=sr['seed'],
                    candidate_id=receipt['candidate_id'],**receipt['output']))
    require(len(images)<=18 and len({r['image_id'] for r in images})==len(images),'At most18 unique metric inputs')
    for item in images:require(sha(item['path'])==item['sha256'],'Actual unique image changed')
    return plan,protocol,sources,terminal,audit,images


def validate_reviews(review_refs,terminal_ref,measurement_ref,images,audit):
    require(len(review_refs)==2 and len({r['path'] for r in review_refs})==2,'Exactly two actual independent review files required')
    expected=[dict(candidate_id=c['candidate_id'],seed=c['seed'],paired=c['paired']) for c in audit['comparisons']]
    reviews=[read_bound(r) for r in review_refs]
    for review in reviews:
        require(review.get('schema')==REVIEW_SCHEMA and review.get('frozen') is True
            and review.get('reviewer_kind')=='AI' and review.get('actual_native_originals_viewed')==images
            and review.get('evaluation_terminal')==terminal_ref and review.get('measurement_plan')==measurement_ref
            and review.get('numerical_scores_read') is False and review.get('roles_visible') is True
            and review.get('hidden_role_blindness_claimed') is False,'Actual role-visible AI original-image review required')
        cases=review.get('cases',[])
        require(len(cases)==8 and [{k:c[k] for k in ('candidate_id','seed','paired')} for c in cases]==expected,
            'Every fixed source-seed comparison/failure must have a native review')
        for case in cases:
            require(case.get('verdict') in ('Gtheta','tie','G0','uncertain','failed')
                and isinstance(case.get('reason'),str) and bool(case['reason'].strip()),'Actual native verdict and reason required')
    require(len({r.get('reviewer_name') for r in reviews})==2 and all(r.get('reviewer_name') for r in reviews),
        'Two distinct actual AI reviewer names required')
    return reviews


def summaries(records,field='metrics',metrics=METRICS,seed=None):
    selected=SEEDS if seed is None else [seed];by={(r['candidate_id'],r['seed'],r['model_role']):r for r in records}
    result={};denominator=4*len(selected)
    for metric,direction in metrics.items():
        pairs=[]
        for s in selected:
            for cid in SOURCE_IDS:
                a=by[(cid,s,'G0')][field][metric];b=by[(cid,s,'Gtheta')][field][metric]
                if all(type(v) in (int,float) and math.isfinite(v) for v in (a,b)):pairs.append((a,b,b-a))
        deltas=[p[2] for p in pairs]
        result[metric]=dict(fixed_pair_denominator=denominator,fixed_distinct_training_sources=4,
            valid_pairs=len(pairs),NA_pairs=denominator-len(pairs),
            G0_mean_on_matched_valid=statistics.mean(p[0] for p in pairs) if pairs else None,
            Gtheta_mean_on_matched_valid=statistics.mean(p[1] for p in pairs) if pairs else None,
            Gtheta_minus_G0_mean=statistics.mean(deltas) if pairs else None,
            Gtheta_minus_G0_median=statistics.median(deltas) if pairs else None,
            improved=sum(direction*d>0 for d in deltas),regressed=sum(direction*d<0 for d in deltas),
            exact_ties=sum(d==0 for d in deltas),preferred_direction='higher' if direction>0 else 'lower',
            shared_G0_dependence_disclosed=True,independent_eight_sources_claimed=False)
    return result


def invalidate_global_results(report):
    report['global_metric_invalidation']=bool(report['global_errors'])
    if report['global_errors']:
        for row in report['records']:
            row['metrics']={k:None for k in METRICS}
            row['teacher_fit']={k:None for k in ATTRIBUTE_METRICS}
            row['errors'].append('Global measurement failure: all paired numeric results invalidated')


def arcface(request_ref,out,attributes_python):
    import numpy as np
    import torch
    from PIL import Image
    from course.evaluation.identity_arcface import ArcFaceEvaluator
    from course.identity_geometry_probe_v1.arcface_bridge import MPWorkerClient
    request=read_bound(request_ref)
    _,_,_,_,audit,images=actual_images(request['measurement_plan'],request['evaluation_terminal'])
    validate_reviews(request['native_reviews'],request['evaluation_terminal'],request['measurement_plan'],images,audit)
    require(request.get('schema')==SCHEMA and request['images']==images,'Actual fixed unique-image ArcFace request required')
    out=Path(out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    require(not torch.cuda.is_initialized(),'CPU ArcFace initialized CUDA')
    model=ArcFaceEvaluator();require(model.session.get_providers()==['CPUExecutionProvider'],'CPU ArcFace required')
    records=[]
    with MPWorkerClient(attributes_python=attributes_python) as detector:
        for item in images:
            row=dict(input=item,status='measurement_failed',embedding=None)
            try:
                require(sha(item['path'])==item['sha256'],'Actual image changed')
                with Image.open(item['path']) as image:
                    require(image.mode=='RGB' and image.size==(512,512),'RGB512 required');rgb=np.asarray(image).copy()
                tensor=torch.from_numpy(rgb).permute(2,0,1)[None].float()/255.
                detection=detector.detect(tensor);row['current_image_detection']=detection
                require(detection['status']=='ok','Own current-image MP5 unavailable')
                vector=model(rgb,detection['five_points_xy_pixels'])
                require(vector.shape==(512,) and bool(np.isfinite(vector).all()),'Invalid ArcFace vector')
                row.update(status='measured',embedding=vector.tolist())
            except Exception as error:row['error']=type(error).__name__+': '+str(error)
            records.append(row)
        handshake=detector.handshake
    require(not torch.cuda.is_initialized(),'CPU ArcFace initialized CUDA')
    save_new(out/'embeddings.json',dict(completed=True,request=request_ref,records=records,
        detector_handshake=handshake,providers=model.session.get_providers(),GPU_used=False,CUDA_initialized=False))


def score(measurement_ref,terminal_ref,review_refs,out,attributes_python):
    import numpy as np
    import torch
    from PIL import Image
    from course.models.geometry_affine_dp2_v1 import FullGeometryAttributesV1
    from course.models.native_relearn_utils_v1 import fp
    from course.diffusion_sft_v1.score_images import FrozenIdentityCPUCompatible
    from course.ab_condition_v1.candidate_score import attribute_metrics
    from course.motion_teacher_v1.score_teacher_cpu import measure_current_attributes,cosine
    plan,protocol,sources,terminal,audit,images=actual_images(measurement_ref,terminal_ref)
    validate_reviews(review_refs,terminal_ref,measurement_ref,images,audit)
    wrapper=ROOT/'outputs/course/bcanvas_motion_v1/richer_region_attributes_env_repair001/attributes_python_clean.sh'
    require(Path(attributes_python).resolve()==wrapper.resolve(),'Use the actual isolated attributes wrapper; inherited PYTHONPATH is incompatible')
    out=Path(out);require(out.parent==NAMESPACE,'Exclusive score namespace required');out.mkdir(exist_ok=False)
    claims=NAMESPACE/'E_sideprobe_unique_CPU_score_claims';claims.mkdir(exist_ok=True)
    save_new(claims/(terminal_ref['sha256']+'.json'),dict(measurement_plan=measurement_ref,
        evaluation_terminal=terminal_ref,native_reviews=review_refs,exclusive_output=str(out)))
    started=time.monotonic();torch.set_num_threads(2);require(not torch.cuda.is_initialized(),'CPU scorer initialized CUDA')
    report=dict(schema=SCHEMA,completed=False,measurement_plan=measurement_ref,evaluation_terminal=terminal_ref,
        native_reviews=review_refs,measurement=MEASUREMENT,audit=audit,unique_metric_inputs=images,
        records=[],measurements={},global_errors=[],GPU_used=False,generator_loaded=False,
        evaluation_optimizer_updates=0,privacy_certified=False,generalization_claimed=False)
    for pair in audit['comparisons']:
        for role in ('G0','Gtheta'):
            receipt=pair[role]
            report['records'].append(dict(candidate_id=pair['candidate_id'],sample_id=pair['sample_id'],seed=pair['seed'],
                model_role=role,generation_status=receipt['status'],paired=pair['paired'],
                metrics={k:None for k in METRICS},teacher_fit={k:None for k in ATTRIBUTE_METRICS},errors=[]))
    try:
        E=FullGeometryAttributesV1().cpu().eval().requires_grad_(False)
        face=FrozenIdentityCPUCompatible('cpu').eval().requires_grad_(False)
        before=dict(E=fp(E),FaceNet=fp(face));report['frozen_before']=before
        require(before==dict(E=plan['E_fingerprint'],FaceNet=FACENET_FP),'Original frozen E/FaceNet weights differ')
        for item in images:
            dest=out/'attributes'/item['image_id']
            row=dict(input=item,fullframe=None,own_crop=None,FaceNet=None,FaceNet_status='measurement_failed',errors=[])
            report['measurements'][item['image_id']]=row
            try:
                full=measure_current_attributes(item,dest/'fullframe',E,attributes_python);row['fullframe']=full
                require(full.get('detected_face_count')==1 and isinstance(full.get('roi'),dict),'Fresh fullframe ROI unavailable')
                roi=full['roi'];w,h=1.5*roi['width'],1.5*roi['height']
                extent=[512*(roi['x_center']-w/2),512*(roi['y_center']-h/2),512*(roi['x_center']+w/2),512*(roi['y_center']+h/2)]
                with Image.open(item['path']) as image:cropped=image.transform((512,512),Image.Transform.EXTENT,extent,resample=Image.Resampling.BILINEAR)
                path=dest/'own_face_crop512.png';cropped.save(path)
                measured=measure_current_attributes(dict(image_id=item['image_id']+'_crop',**binding(path)),dest/'own_crop',E,attributes_python)
                row.update(own_crop=measured,crop_extent_xyxy_pixels=extent,own_crop_image=binding(path))
                require(measured.get('detected_face_count')==1,'Own-crop face detection unavailable')
                tensor=torch.from_numpy(np.asarray(cropped).copy()).permute(2,0,1)[None].float()/255.
                with torch.no_grad():vector=face(tensor)[0]
                require(tuple(vector.shape)==(512,) and bool(torch.isfinite(vector).all()),'Invalid FaceNet vector')
                row.update(FaceNet=vector.tolist(),FaceNet_status='measured')
            except Exception as error:row['errors'].append(type(error).__name__+': '+str(error))
        report['frozen_after']=dict(E=fp(E),FaceNet=fp(face))
        require(before==report['frozen_after'] and all(not p.requires_grad and p.grad is None for m in (E,face) for p in m.parameters()),'Frozen evaluators changed')
        del E,face
    except Exception as error:report['global_errors'].append('E/FaceNet: '+type(error).__name__+': '+str(error))
    request=out/'arcface_request.json';save_new(request,dict(schema=SCHEMA,measurement_plan=measurement_ref,
        evaluation_terminal=terminal_ref,native_reviews=review_refs,images=images))
    command=[str(ROOT/'.envs/course/bin/python'),'-B','-m','course.bcanvas_motion_v1.e_sideprobe_score',
        '--mode','arcface','--request',str(request),'--request-sha256',sha(request),'--out',str(out/'arcface'),
        '--attributes-python',str(attributes_python),'--execute']
    arc={}
    try:
        process=subprocess.run(command,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',
            PYTHONPATH=str(ROOT/'.envs/face_diffusion/lib/python3.10/site-packages')),
            capture_output=True,text=True,timeout=max(60,60*len(images)))
        save_new(out/'arcface_process.json',dict(command=command,returncode=process.returncode,stdout=process.stdout[-4000:],stderr=process.stderr[-8000:]))
        require(process.returncode==0,'ArcFace subprocess failed')
        ref=binding(out/'arcface/embeddings.json');report['ArcFace_embeddings']=ref
        arc={r['input']['image_id']:r for r in read_bound(ref)['records']}
    except Exception as error:report['global_errors'].append('ArcFace: '+type(error).__name__+': '+str(error))
    for row in report['records']:
        if not row['paired']:row['errors'].append('Retained invalid control pair; all paired metrics remain NA');continue
        cid=row['candidate_id'];aid='A_'+cid;tid='Xprime_'+cid
        key=row['model_role']+'_'+str(row['seed'])+('_'+cid if row['model_role']=='Gtheta' else '')
        c=report['measurements'].get(key,{})
        for field,target in [('metrics',aid),('teacher_fit',tid)]:
            try:
                am=report['measurements'].get(target,{}).get('own_crop') or {};cm=c.get('own_crop') or {}
                require(am.get('status')==cm.get('status')=='measured','Own-crop E unavailable')
                values=attribute_metrics(am['features'],cm['features'])
                row[field].update({k:values[k] for k in ATTRIBUTE_METRICS})
            except Exception as error:row['errors'].append(field+': '+str(error))
        for name,cache in [('FaceNet',report['measurements']),('ArcFace',arc)]:
            try:
                av,cv=cache.get(aid,{}),cache.get(key,{})
                field='FaceNet' if name=='FaceNet' else 'embedding';status='FaceNet_status' if name=='FaceNet' else 'status'
                require(av.get(status)==cv.get(status)=='measured',name+' unavailable')
                row['metrics'][name+'_C_A']=cosine(av[field],cv[field])
            except Exception as error:row['errors'].append(str(error))
    require(not torch.cuda.is_initialized(),'CPU scorer initialized CUDA')
    # A global evaluator or frozen-byte failure invalidates every paired result.
    # Keep detector/features/process diagnostics, never a numerical comparison
    # from an invalid measurement run, even when some images were measured.
    invalidate_global_results(report)
    report.update(completed=not report['global_errors'],measurement_process_closed=True,CUDA_initialized=False,
        summary=summaries(report['records']),teacher_fit_summary=summaries(report['records'],'teacher_fit',ATTRIBUTE_METRICS),
        per_seed={str(s):dict(A=summaries(report['records'],seed=s),
            Xprime=summaries(report['records'],'teacher_fit',ATTRIBUTE_METRICS,s)) for s in SEEDS},
        finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
    save_new(out/'score_report.json',report)
    return report['completed']


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('inspect','freeze','score','arcface'),default='inspect')
    for name in ('protocol','measurement-plan','evaluation-terminal','request','environment-check'):
        p.add_argument('--'+name);p.add_argument('--'+name+'-sha256')
    p.add_argument('--native-review',action='append',default=[]);p.add_argument('--native-review-sha256',action='append',default=[])
    p.add_argument('--out');p.add_argument('--execute',action='store_true')
    p.add_argument('--attributes-python',default=str(ROOT/'outputs/course/bcanvas_motion_v1/richer_region_attributes_env_repair001/attributes_python_clean.sh'))
    a=p.parse_args()
    def ref(name):
        path=getattr(a,name.replace('-','_'));digest=getattr(a,name.replace('-','_')+'_sha256')
        require(path and digest,'Explicit actual path/SHA required for '+name)
        return dict(path=str(Path(path).resolve()),sha256=digest)
    if a.mode=='arcface':
        require(a.execute and a.out,'Explicit CPU execution required');arcface(ref('request'),a.out,Path(a.attributes_python));return
    measurement_ref=ref('measurement-plan') if a.measurement_plan else None
    if measurement_ref:plan,protocol,sources=frozen_plan(measurement_ref);protocol_ref=plan['protocol']
    else:protocol_ref=ref('protocol');protocol,_,_,sources=validate_protocol(protocol_ref)
    if a.mode=='inspect':
        print(json.dumps(dict(valid=True,fixed_distinct_TRAIN_sources=4,source_seed_pairs=8,arm_rows=16,
            unique_C_budget=10,unique_metric_inputs_maximum=18,models_loaded=False,GPU_used=False,scoring_executed=False)));return
    require(a.execute and a.out,'Explicit CPU execution and exclusive output required')
    if a.mode=='freeze':
        require(not measurement_ref,'Cannot refreeze an existing measurement plan')
        out=Path(a.out).resolve();require(out.parent==NAMESPACE,'Exclusive measurement namespace required');out.mkdir(exist_ok=False)
        provenance,fingerprint=E_provenance(sources)
        environment_ref=ref('environment-check');validate_environment(environment_ref)
        save_new(out/'measurement_plan.json',dict(schema=SCHEMA,frozen=True,created_utc=datetime.now(timezone.utc).isoformat(),
            protocol=protocol_ref,measurement=MEASUREMENT,metrics=METRICS,attribute_metrics=ATTRIBUTE_METRICS,pins=pins(),
            original_E_provenance=provenance,E_fingerprint=fingerprint,environment_check=environment_ref,
            future_C_read=False,models_loaded=False,GPU_used=False))
        print(json.dumps(dict(measurement_plan=binding(out/'measurement_plan.json'),GPU_used=False)));return
    require(measurement_ref and len(a.native_review)==len(a.native_review_sha256)==2,'Freeze measurement first; bind both real native reviews')
    reviews=[dict(path=str(Path(path).resolve()),sha256=digest) for path,digest in zip(a.native_review,a.native_review_sha256)]
    done=score(measurement_ref,ref('evaluation-terminal'),reviews,a.out,Path(a.attributes_python))
    print(json.dumps(dict(completed=done,GPU_used=False,fixed_distinct_TRAIN_sources=4,source_seed_pairs=8)))
    raise SystemExit(0 if done else 1)


if __name__=='__main__':main()
