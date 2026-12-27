"""Frozen CPU image measurement after two independent actual native AI reviews.

Inspect/freeze do not load networks. Source-motion and teacher-fit results stay
separate; missing detections and invalid control pairs remain NA.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
import traceback

from course.bcanvas_motion_v1.common import ROOT,binding,read_bound,require,save_new,sha
from . import evaluate,publication

SCHEMA='clfa_direction_CPU_measurement_plan_v1'
REPORT_SCHEMA='clfa_direction_actual_CPU_measurement_v1'
METRICS=dict(expression_cosine=1,expression_mse=-1,head_degrees=-1,mouth_mse=-1,
    eye_33_133_mse=-1,eye_362_263_mse=-1,FaceNet_C_A=-1,ArcFace_C_A=-1)
ATTRIBUTES={k:v for k,v in METRICS.items() if not k.endswith('_C_A')}
CHOICES=dict(primary_arm='course_E_only',additional_arm='native_FaRL_on',
    primary='Matched FaRL-off G0/G1; frozen course E is the only A input to G',
    additional='Matched FaRL-on G0/G1; comprehensive full A may contain identity',
    course_E='Same frozen E as conditioning; overlaps training condition, not independent truth',
    crop='Fresh fullframe256 MP ROI; x1.5 width/height PIL EXTENT BILINEAR512; fresh own-crop256 detection',
    attributes='Original expression51 cosine/MSE, DECA rotation angular error, mouth and eye ratios',
    FaceNet='Own crop512, original bilinear160 RGB[-1,1], normalized512; exactly one fullframe and crop face',
    ArcFace='Own RGB512 fresh MP5, original uint8 warpAffine112 ONNX CPUExecutionProvider',
    failure='NA; never zero, fallback, replacement, or a paired metric from an invalid control pair',
    comparison='G1 minus G0 within the same arm and source only; never a cross-arm improvement claim',
    teacher_fit='Separate C/Xprime attribute fit where an actual teacher exists; not A fidelity',
    summaries='Per arm four-source means/medians/directions, fixed denominator4; no significance, CI or composite',
    dependence='Course G0 shared for identical B/seed/protocol; sources share baselines',
    native_reviews='Two independent actual-original AI reviews before model measurement or numerical scores',
    raw_feature_reuse=False,hidden_role_blindness_claimed=False,identity_models_are_proxies=True,
    privacy_certified=False,test64_pixels_read=False,automatic_followup=False)
WRAPPER=ROOT/'outputs/course/bcanvas_motion_v1/richer_region_attributes_env_repair001/attributes_python_clean.sh'


def pins():
    from course.bcanvas_motion_v1.e_sideprobe_score import pins as metric_pins
    return {**metric_pins(),**evaluate.code_bindings(),**{name:binding(ROOT/name) for name in (
        'course/clfa_direction_sft_v1/measurement.py','course/clfa_direction_sft_v1/publication.py')}}


def E_provenance(protocol):
    plan=read_bound(protocol['training_plan']); old=read_bound(plan['legacy_teacher_manifest'])
    record=next(r for r in old['records'] if r['candidate_id']=='LP32_003')
    prepared=read_bound(read_bound(record['candidate_receipt'])['prepared'])
    ref=binding(Path(prepared['A_features']['path']).parent.parent/'model_audit.json')
    value=read_bound(ref)['E_fingerprint'];require(isinstance(value,str) and len(value)==64,'Actual original frozen E fingerprint required')
    return ref,value


def freeze(protocol_ref,environment_ref,out):
    from course.bcanvas_motion_v1.e_sideprobe_score import validate_environment
    protocol=evaluate.validate_protocol(protocol_ref);validate_environment(environment_ref)
    provenance,fingerprint=E_provenance(protocol)
    out=Path(out).resolve();require(out.parent==evaluate.NAMESPACE,'Exclusive measurement namespace required');out.mkdir(exist_ok=False)
    value=dict(schema=SCHEMA,frozen=True,created_utc=datetime.now(timezone.utc).isoformat(),protocol=protocol_ref,
        choices=CHOICES,metrics=METRICS,attribute_metrics=ATTRIBUTES,pins=pins(),
        original_E_provenance=provenance,E_fingerprint=fingerprint,environment_check=environment_ref,
        models_loaded=False,GPU_used=False,future_generated_images_read=False)
    save_new(out/'measurement_plan.json',value);return binding(out/'measurement_plan.json')


def frozen_plan(reference):
    from course.bcanvas_motion_v1.e_sideprobe_score import validate_environment
    plan=read_bound(reference);protocol=evaluate.validate_protocol(plan['protocol'])
    provenance,fingerprint=E_provenance(protocol)
    require(plan.get('schema')==SCHEMA and plan.get('frozen') is True and plan['choices']==CHOICES
        and plan['metrics']==METRICS and plan['attribute_metrics']==ATTRIBUTES and plan['pins']==pins()
        and plan['original_E_provenance']==provenance and plan['E_fingerprint']==fingerprint,
        'Frozen measurement choices/code/weight provenance changed')
    validate_environment(plan['environment_check']);return plan,protocol


def actual_inputs(measurement_ref,terminal_ref):
    plan,protocol=frozen_plan(measurement_ref);terminal=read_bound(terminal_ref)
    audit=evaluate.audit_terminal(terminal_ref,plan['protocol'])
    require(datetime.fromisoformat(plan['created_utc'])<datetime.fromisoformat(terminal['started_utc']),
        'Freeze measurement choices before actual sampling')
    originals=publication.inventory(protocol,terminal)
    images=[r for r in originals if any(u['role']!='B' for u in r['uses'])]
    return plan,protocol,terminal,audit,originals,images


def validate_reviews(review_refs,measurement_ref,terminal_ref,originals):
    require(len(review_refs)==2 and len({r['path'] for r in review_refs})==2,'Two distinct actual review files required')
    reviews=[read_bound(r) for r in review_refs];names=set()
    for review in reviews:
        require(review.get('schema')==publication.REVIEW_SCHEMA and review.get('frozen') is True
            and review.get('review_completed') is True and review.get('scaffold_only') is False
            and review.get('reviewer_kind')=='AI' and review.get('numerical_scores_read') is False
            and review.get('roles_visible') is True and review.get('hidden_role_blindness_claimed') is False
            and review.get('evaluation_terminal')==terminal_ref and review.get('measurement_plan')==measurement_ref
            and review.get('actual_native_originals_viewed')==originals,'Actual independent original-image AI review required')
        pub=read_bound(review['native_publication'])
        require(pub.get('schema')==publication.PUBLICATION_SCHEMA and pub['evaluation_terminal']==terminal_ref
            and pub['unique_actual_originals']==originals and pub['numerical_scores_read'] is False
            and review.get('actual_native_panels_viewed')==pub['required_native_panels_in_exact_order'],
            'Actual full-panel and original inventory review required')
        cases=review['cases'];required=[{k:r[k] for k in ('candidate_id','sample_id','arm','seed','paired')} for r in pub['records']]
        require([{k:c[k] for k in required[0]} for c in cases]==required,'Every frozen case/failure must have a review')
        for case in cases:
            require(case.get('verdict') in ('G0','G1','tie','uncertain','failed') and bool(case.get('reason','').strip())
                and all(isinstance(case.get(k),str) and bool(case[k].strip()) for k in
                    ('naturalness','A_motion_preservation','identity_change_from_A')),'Actual judgments and reasons required')
        require(isinstance(review.get('reviewer_name'),str) and bool(review['reviewer_name'].strip()),'Actual AI reviewer name required')
        names.add(review['reviewer_name'])
    require(len(names)==2,'Distinct independent reviewer names required');return reviews


def summaries(records,arm,field,metrics):
    result={}; selected=[r for r in records if r['arm']==arm]
    by={(r['candidate_id'],r['model_role']):r for r in selected}
    for metric,direction in metrics.items():
        pairs=[]
        for cid in dict.fromkeys(r['candidate_id'] for r in selected):
            a=by[(cid,'G0')][field][metric];b=by[(cid,'G1')][field][metric]
            if all(type(v) in (float,int) and math.isfinite(v) for v in (a,b)):pairs.append((a,b,b-a))
        delta=[x[2] for x in pairs]
        result[metric]=dict(fixed_source_denominator=4,valid_pairs=len(pairs),NA_pairs=4-len(pairs),
            G0_mean=statistics.mean(x[0] for x in pairs) if pairs else None,
            G1_mean=statistics.mean(x[1] for x in pairs) if pairs else None,
            G1_minus_G0_mean=statistics.mean(delta) if pairs else None,
            G1_minus_G0_median=statistics.median(delta) if pairs else None,
            improved=sum(direction*x>0 for x in delta),regressed=sum(direction*x<0 for x in delta),ties=sum(x==0 for x in delta))
    return result


def arcface(request_ref,out,attributes_python):
    require(Path(attributes_python).resolve()==WRAPPER.resolve(),'ArcFace must use the actual isolated attributes wrapper')
    request=read_bound(request_ref)
    _,_,_,_,originals,images=actual_inputs(request['measurement_plan'],request['evaluation_terminal'])
    validate_reviews(request['native_reviews'],request['measurement_plan'],request['evaluation_terminal'],originals)
    require(request.get('schema')==REPORT_SCHEMA and request['images']==images,'Actual current metric-image request required')
    import numpy as np
    import torch
    from PIL import Image
    from course.evaluation.identity_arcface import ArcFaceEvaluator
    from course.identity_geometry_probe_v1.arcface_bridge import MPWorkerClient
    out=Path(out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    require(not torch.cuda.is_initialized(),'CPU ArcFace initialized CUDA');model=ArcFaceEvaluator()
    require(model.session.get_providers()==['CPUExecutionProvider'],'CPU ArcFace required');records=[]
    with MPWorkerClient(attributes_python=attributes_python) as detector:
        for item in images:
            row=dict(input=item,status='measurement_failed',embedding=None)
            try:
                with Image.open(item['path']) as image:rgb=np.asarray(image).copy()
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
    """Close every started attempt, including imports, interrupts and late errors."""
    closure={};started=time.monotonic()
    try:
        return _score(measurement_ref,terminal_ref,review_refs,out,attributes_python,closure)
    except BaseException as error:
        if 'out' not in closure: raise  # Validation failed before an attempt began.
        report=closure.get('report')
        if report is None:
            protocol=closure['protocol'];terminal=closure['terminal']
            report=dict(schema=REPORT_SCHEMA,measurement_plan=measurement_ref,evaluation_terminal=terminal_ref,
                native_reviews=review_refs,choices=CHOICES,audit=closure['audit'],unique_metric_inputs=closure['images'],
                measurements={},records=[],global_errors=[],GPU_used=False,generator_loaded=False,
                evaluation_optimizer_updates=0,privacy_certified=False,stage=protocol['stage'],generalization_claimed=False)
            for pair in terminal['records']:
                for role in ('G0','G1'):
                    report['records'].append(dict(candidate_id=pair['candidate_id'],sample_id=pair['sample_id'],arm=pair['arm'],
                        model_role=role,generation_status=pair[role]['status'],paired=evaluate.paired(pair['G0'],pair['G1']),
                        metrics={k:None for k in METRICS},teacher_fit={k:None for k in ATTRIBUTES},errors=[]))
        message=type(error).__name__+': '+str(error)
        report['global_errors'].append('Unhandled score failure: '+message)
        for row in report['records']:
            row['metrics']={k:None for k in METRICS};row['teacher_fit']={k:None for k in ATTRIBUTES}
            row['errors'].append('Global measurement failure: all paired numeric results invalidated')
        try:
            failure_summaries={arm:dict(A=summaries(report['records'],arm,'metrics',METRICS),
                Xprime=summaries(report['records'],arm,'teacher_fit',ATTRIBUTES)) for arm in closure['protocol']['arms']}
        except BaseException as summary_error:
            failure_summaries={};report['global_errors'].append('Failure summary unavailable: '+str(summary_error))
        report.update(completed=False,measurement_process_closed=True,error=message,traceback=traceback.format_exc(),
            per_arm=failure_summaries,
            finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
            failure_closed_by_outer_handler=True,automatic_retry=False)
        destination=closure['out']/'score_report.json'
        if destination.exists():destination=closure['out']/'FAILED_closure_report.json'
        save_new(destination,report)
        return False


def _score(measurement_ref,terminal_ref,review_refs,out,attributes_python,closure):
    plan,protocol,terminal,audit,originals,images=actual_inputs(measurement_ref,terminal_ref)
    validate_reviews(review_refs,measurement_ref,terminal_ref,originals)
    require(Path(attributes_python).resolve()==WRAPPER.resolve(),'Use the actual isolated attributes wrapper')
    out=Path(out).resolve();require(out.parent==evaluate.NAMESPACE,'Exclusive current score namespace required');out.mkdir(exist_ok=False)
    closure.update(out=out,protocol=protocol,terminal=terminal,audit=audit,images=images)
    save_new(out/'execution_plan.json',dict(schema=REPORT_SCHEMA,measurement_plan=measurement_ref,evaluation_terminal=terminal_ref,
        native_reviews=review_refs,completed=False,attempt_started=True,models_loaded=False,GPU_used=False))
    claims=evaluate.NAMESPACE/'unique_CPU_score_claims';claims.mkdir(exist_ok=True)
    save_new(claims/(terminal_ref['sha256']+'.json'),dict(measurement_plan=measurement_ref,evaluation_terminal=terminal_ref,
        native_reviews=review_refs,exclusive_output=str(out)))
    import numpy as np
    import torch
    from PIL import Image
    started=time.monotonic();torch.set_num_threads(2);require(not torch.cuda.is_initialized(),'CPU scorer initialized CUDA')
    report=dict(schema=REPORT_SCHEMA,completed=False,measurement_plan=measurement_ref,evaluation_terminal=terminal_ref,
        native_reviews=review_refs,choices=CHOICES,audit=audit,unique_metric_inputs=images,measurements={},records=[],
        global_errors=[],GPU_used=False,generator_loaded=False,evaluation_optimizer_updates=0,
        privacy_certified=False,stage=protocol['stage'],generalization_claimed=False)
    for pair in terminal['records']:
        for role in ('G0','G1'):
            receipt=pair[role]
            report['records'].append(dict(candidate_id=pair['candidate_id'],sample_id=pair['sample_id'],arm=pair['arm'],
                model_role=role,generation_status=receipt['status'],paired=evaluate.paired(pair['G0'],pair['G1']),
                metrics={k:None for k in METRICS},teacher_fit={k:None for k in ATTRIBUTES},errors=[]))
    closure['report']=report
    try:
        from course.models.geometry_affine_dp2_v1 import FullGeometryAttributesV1
        from course.models.native_relearn_utils_v1 import fp
        from course.diffusion_sft_v1.score_images import FrozenIdentityCPUCompatible
        from course.ab_condition_v1.candidate_score import attribute_metrics
        from course.motion_teacher_v1.score_teacher_cpu import measure_current_attributes,cosine
        from course.bcanvas_motion_v1.e_sideprobe_score import FACENET_FP
        E=FullGeometryAttributesV1().cpu().eval().requires_grad_(False);face=FrozenIdentityCPUCompatible('cpu').eval().requires_grad_(False)
        before=dict(E=fp(E),FaceNet=fp(face));report['frozen_before']=before
        require(before==dict(E=plan['E_fingerprint'],FaceNet=FACENET_FP),'Frozen evaluator weights differ')
        for item in images:
            dest=out/'attributes'/item['image_id'];row=dict(input=item,fullframe=None,own_crop=None,FaceNet=None,FaceNet_status='measurement_failed',errors=[])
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
                require(measured.get('detected_face_count')==1,'Own-crop detection unavailable')
                tensor=torch.from_numpy(np.asarray(cropped).copy()).permute(2,0,1)[None].float()/255.
                with torch.no_grad():vector=face(tensor)[0]
                require(tuple(vector.shape)==(512,) and bool(torch.isfinite(vector).all()),'Invalid FaceNet vector')
                row.update(FaceNet=vector.tolist(),FaceNet_status='measured')
            except Exception as error:row['errors'].append(type(error).__name__+': '+str(error))
        report['frozen_after']=dict(E=fp(E),FaceNet=fp(face))
        require(before==report['frozen_after'] and all(not p.requires_grad and p.grad is None for m in (E,face) for p in m.parameters()),'Frozen evaluators changed')
        del E,face
    except Exception as error:report['global_errors'].append('E/FaceNet: '+type(error).__name__+': '+str(error))
    request=out/'arcface_request.json';save_new(request,dict(schema=REPORT_SCHEMA,measurement_plan=measurement_ref,
        evaluation_terminal=terminal_ref,native_reviews=review_refs,images=images))
    command=[str(ROOT/'.envs/course/bin/python'),'-B','-m','course.clfa_direction_sft_v1.measurement','--mode','arcface',
        '--request',str(request),'--request-sha256',sha(request),'--out',str(out/'arcface'),'--attributes-python',str(attributes_python),'--execute']
    arc={}
    try:
        process=subprocess.run(command,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',
            PYTHONPATH=str(ROOT/'.envs/face_diffusion/lib/python3.10/site-packages')),capture_output=True,text=True,timeout=max(60,60*len(images)))
        save_new(out/'arcface_process.json',dict(command=command,returncode=process.returncode,stdout=process.stdout[-4000:],stderr=process.stderr[-8000:]))
        require(process.returncode==0,'ArcFace subprocess failed');ref=binding(out/'arcface/embeddings.json');report['ArcFace_embeddings']=ref
        arc={r['input']['image_id']:r for r in read_bound(ref)['records']}
    except Exception as error:report['global_errors'].append('ArcFace: '+type(error).__name__+': '+str(error))
    by_sha={r['sha256']:r['image_id'] for r in images};sources={r['candidate_id']:r for r in protocol['records']}
    pairs={(r['arm'],r['candidate_id']):r for r in terminal['records']}
    for row in report['records']:
        if not row['paired']:row['errors'].append('Invalid control pair; paired metrics NA');continue
        source=sources[row['candidate_id']];receipt=pairs[(row['arm'],row['candidate_id'])][row['model_role']]
        if receipt.get('output') is None:row['errors'].append('No actual output');continue
        key=by_sha[receipt['output']['sha256']];c=report['measurements'].get(key,{})
        for field,target in [('metrics',source['A']),('teacher_fit',source.get('teacher'))]:
            if target is None:row['errors'].append('No held-out teacher: teacher-fit NA');continue
            try:
                a=report['measurements'].get(by_sha[target['sha256']],{}).get('own_crop') or {};cm=c.get('own_crop') or {}
                require(a.get('status')==cm.get('status')=='measured','Own-crop E unavailable')
                values=attribute_metrics(a['features'],cm['features']);row[field].update({k:values[k] for k in ATTRIBUTES})
            except Exception as error:row['errors'].append(field+': '+str(error))
        for name,cache in [('FaceNet',report['measurements']),('ArcFace',arc)]:
            try:
                a=cache.get(by_sha[source['A']['sha256']],{});v=cache.get(key,{})
                field='FaceNet' if name=='FaceNet' else 'embedding';status='FaceNet_status' if name=='FaceNet' else 'status'
                require(a.get(status)==v.get(status)=='measured',name+' unavailable');row['metrics'][name+'_C_A']=cosine(a[field],v[field])
            except Exception as error:row['errors'].append(str(error))
    require(not torch.cuda.is_initialized(),'CPU scorer initialized CUDA')
    if report['global_errors']:
        for row in report['records']:
            row['metrics']={k:None for k in METRICS};row['teacher_fit']={k:None for k in ATTRIBUTES};row['errors'].append('Global measurement failure: paired numeric results invalidated')
    report.update(completed=not report['global_errors'],measurement_process_closed=True,CUDA_initialized=False,
        per_arm={arm:dict(A=summaries(report['records'],arm,'metrics',METRICS),
            Xprime=summaries(report['records'],arm,'teacher_fit',ATTRIBUTES)) for arm in protocol['arms']},
        finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
    save_new(out/'score_report.json',report);return report['completed']


def export(reference,out):
    report=read_bound(reference);require(report.get('schema')==REPORT_SCHEMA and report.get('measurement_process_closed') is True
        and len(report.get('native_reviews',[]))==2 and report.get('GPU_used') is False,'Closed actual score required')
    out=Path(out).resolve();require(out.parent==evaluate.NAMESPACE,'Exclusive table namespace required');out.mkdir(exist_ok=False)
    rows=[]
    for row in report['records']:
        rows.append({**{k:row[k] for k in ('candidate_id','sample_id','arm','model_role','generation_status','paired')},
            **row['metrics'],**{'Xprime_fit_'+k:v for k,v in row['teacher_fit'].items()},'errors':' | '.join(row['errors'])})
    destination=out/'actual_arms.csv'
    with destination.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows({k:'NA' if v is None else v for k,v in row.items()} for row in rows)
    save_new(out/'export.json',dict(schema='clfa_direction_actual_score_export_v1',score_report=reference,CSV=binding(destination),
        rows=len(rows),new_measurements=False,GPU_used=False));return binding(out/'export.json')


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('inspect','freeze','score','arcface','export'),default='inspect')
    for name in ('protocol','measurement-plan','evaluation-terminal','request','environment-check','score-report'):
        parser.add_argument('--'+name);parser.add_argument('--'+name+'-sha256')
    parser.add_argument('--native-review',action='append',default=[]);parser.add_argument('--native-review-sha256',action='append',default=[])
    parser.add_argument('--out');parser.add_argument('--execute',action='store_true');parser.add_argument('--attributes-python',default=str(WRAPPER));args=parser.parse_args()
    def ref(name):
        key=name.replace('-','_');path=getattr(args,key);digest=getattr(args,key+'_sha256');require(path and digest,'Exact reference required: '+name)
        return dict(path=str(Path(path).resolve()),sha256=digest)
    if args.mode=='inspect':
        if args.measurement_plan:plan,protocol=frozen_plan(ref('measurement-plan'))
        else:protocol=evaluate.validate_protocol(ref('protocol'))
        print(json.dumps(dict(valid=True,models_loaded=False,GPU_used=False,metrics_computed=False,primary_arm='course_E_only',arms=protocol['arms'])));return
    require(args.out,'Exclusive output required')
    if args.mode=='freeze':print(json.dumps(dict(measurement_plan=freeze(ref('protocol'),ref('environment-check'),args.out),models_loaded=False,GPU_used=False)));return
    if args.mode=='export':print(json.dumps(dict(export=export(ref('score-report'),args.out),new_measurements=False)));return
    require(args.execute,'Explicit root CPU model-measurement execution required')
    if args.mode=='arcface':arcface(ref('request'),args.out,Path(args.attributes_python));return
    require(len(args.native_review)==len(args.native_review_sha256)==2,'Exactly two actual frozen reviews required')
    reviews=[dict(path=str(Path(p).resolve()),sha256=h) for p,h in zip(args.native_review,args.native_review_sha256)]
    done=score(ref('measurement-plan'),ref('evaluation-terminal'),reviews,args.out,Path(args.attributes_python))
    print(json.dumps(dict(completed=done,GPU_used=False)));raise SystemExit(0 if done else 1)


if __name__=='__main__':main()
