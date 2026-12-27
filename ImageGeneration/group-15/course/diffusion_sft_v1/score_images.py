"""Actual frozen E63 + FaceNet proxy scoring; CPU default, no optimizer.

Source/candidate pixels -> shared fixed source-box crops -> official CPU ROI ->
frozen E63 and FaceNet. These proxies do not certify naturalness or anonymity.
"""
import argparse,hashlib,importlib.util,json,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from course.diffusion_sft_v1.data_and_scores import ROOT,sha,write_new,load_split,allowed_rows,proxy_metrics
from course.models.geometry_affine_dp2_v1 import FullGeometryAttributesV1
from course.models.native_relearn_utils_v1 import fp
from course.models.nonidentity_deca import axis_angle_to_matrix
TASK_SHA='64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'

class FrozenIdentityCPUCompatible(nn.Module):
 def __init__(self,device):
  super().__init__();path=ROOT/'third_party/Face-Anonymization/assets/face_recognition_models/facenet.py'
  spec=importlib.util.spec_from_file_location('diffusion_sft_frozen_facenet',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  self.model=module.InceptionResnetV1(num_classes=8631,device=torch.device(device))
  weight=ROOT/'weights/face_diffusion/facenet.pth';provenance=json.loads(weight.with_name(weight.name+'.source.json').read_text())
  if sha(weight)!=provenance['sha256']:raise ValueError('FaceNet weight SHA mismatch')
  self.model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);self.to(device).eval().requires_grad_(False)
 def forward(self,rgb):return F.normalize(self.model(F.interpolate(rgb,size=(160,160),mode='bilinear',align_corners=False)*2-1),dim=-1)

class NoDuty:
 def work(self,label):
  from contextlib import nullcontext
  return nullcontext()

def pixels(path):
 with Image.open(path) as im:
  im.load()
  if im.mode!='RGB' or im.size!=(512,512):raise ValueError('Expected recorded RGB512 PNG; no implicit conversion')
  return np.array(im)

def crop(rgb,box):
 # Same source-coordinate box for original and every candidate; no candidate
 # alignment or independently selected favorable bounding box.
 coords=[float(x)*512 for x in box];image=Image.fromarray(rgb)
 return image.transform((256,256),Image.Transform.EXTENT,tuple(coords),resample=Image.Resampling.BILINEAR)

def measure(path,box,dest,E,R,device,duty,attributes_python,task):
 dest.mkdir(parents=True,exist_ok=False);rgb=pixels(path);file=dest/'fixed_box_crop256.png';crop(rgb,box).save(file)
 cmd=[str(attributes_python.absolute()),'-B',str(ROOT/'course/diffusion_sft_v1/score_roi.py'),'--image',str(file),'--input-sha256',sha(file),'--task',str(task),'--out',str(dest/'roi.json')]
 run=subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True)
 write_new(dest/'roi_process.json',dict(command=cmd,returncode=run.returncode,stdout=run.stdout[-4000:],stderr=run.stderr[-4000:]))
 roi_doc=json.loads((dest/'roi.json').read_text()) if (dest/'roi.json').exists() else {}
 if run.returncode or not roi_doc.get('completed') or roi_doc.get('face_count')!=1:
  return dict(status='face_detection_failed',failure_reason=roi_doc.get('reason','Expected exactly one detected face in fixed source crop'),detected_face_count=roi_doc.get('face_count',0),face_valid=False,output_pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
 a=np.asarray(Image.open(file)).copy();tensor=torch.from_numpy(a).permute(2,0,1)[None].float().to(device)/255
 with duty.work('score_'+dest.name),torch.no_grad():
  e=E(tensor,roi_doc['roi']);identity=R(tensor)[0];presence=float(e['presence_logit'].item());geometry_valid=bool(e['geometry_valid'].all())
  vector=dict(expression=e['expression'][0].cpu().tolist(),head_rotation_matrix=axis_angle_to_matrix(e['head'])[0].flatten().cpu().tolist(),
              geometry=e['geometry'][0].cpu().tolist(),identity=identity.cpu().tolist())
  valid=geometry_valid and presence>0 and all(torch.isfinite(v).all() for v in [e['expression'],e['head'],e['geometry'],identity])
 return dict(status='measured' if valid else 'invalid_attributes',failure_reason=None if valid else 'Nonfinite, invalid geometry or nonpositive face-presence logit',
             detected_face_count=1,face_valid=bool(valid),presence_logit=presence,geometry_valid=geometry_valid,features=vector,
             output_pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),crop_path=str(file),crop_sha256=sha(file),roi=roi_doc['roi'])

def run(a):
 if a.device=='cpu':
  if torch.cuda.is_initialized():raise ValueError('CPU scorer cannot start with CUDA already initialized')
  os.environ['CUDA_VISIBLE_DEVICES']='';torch.set_num_threads(4)
 elif os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('GPU scoring requires explicit CUDA_VISIBLE_DEVICES=0')
 d=load_split(a.manifest,a.manifest_sha256);rows={r['sample_id']:r for split in ['train','val'] for r in allowed_rows(d,split)}
 if a.sample_id not in rows:raise ValueError('Only fixed train/val can be scored; final test remains sealed')
 row=rows[a.sample_id];prep=json.loads(Path(a.source_preparation).read_text());source=Path(prep['source_512_path'])
 if not source.is_absolute():source=ROOT/source
 original=Path(prep['source_path']);original=original if original.is_absolute() else ROOT/original
 if prep['source_sha256']!=row['source_sha256'] or sha(original)!=row['source_sha256'] or sha(source)!=prep['source_512_sha256']:raise ValueError('Source preparation/original SHA differs from fixed split')
 box=prep['face_box_xyxy_norm'];candidates=[Path(p).absolute() for p in a.candidate]
 if len(candidates)!=4 or len(set(candidates))!=4:raise ValueError('Supply all four candidate files; use explicit manifest adapter for generation failures')
 task=ROOT/'weights/mediapipe/face_landmarker_float16_v1.task'
 if sha(task)!=TASK_SHA:raise ValueError('Official MediaPipe task changed')
 out=Path(a.out).absolute();out.mkdir(parents=True,exist_ok=False);started=time.monotonic();report=dict(schema='diffusion_sft_actual_proxy_scoring_v1',completed=False,sample_id=a.sample_id,split=row['split'],
  source_preparation_path=str(Path(a.source_preparation).absolute()),source_preparation_sha256=sha(a.source_preparation),manifest_sha256=a.manifest_sha256,source_path=str(source),source_sha256=sha(source),
  face_box_xyxy_norm=box,attribute_protocol='Same source-box crop256 for all; fresh official MP CPU ROI; existing frozen E63',
  identity_protocol='Existing frozen FaceNet, same source-box crop256 -> bilinear160 -> RGB[-1,1], normalized512 embedding',
  condition_E_is_separate_DECA56=True,identity_threshold=None,attribute_thresholds=None,calibration_pending=True,
  no_naturalness_score_or_privacy_certification=True,visual_review_status='pending',actual_updates=0,test_pixels_read=False,device=a.device,records=[])
 try:
  duty=NoDuty()
  if a.device=='cuda':
   from course.models.adaptive_gpu_limits_v5 import initialize,Duty
   report['resource_policy']=initialize(out);duty=Duty(out)
  with duty.work('frozen_scoring_initialize'):
   E=FullGeometryAttributesV1().to(a.device).eval().requires_grad_(False);R=FrozenIdentityCPUCompatible(a.device);before=dict(E63=fp(E),FaceNet=fp(R))
  source_record=measure(source,box,out/'source',E,R,a.device,duty,Path(a.attributes_python),task);report['source_measurement']=source_record
  if source_record['status']!='measured':raise ValueError('Source evaluator failed: '+str(source_record.get('failure_reason')))
  for index,path in enumerate(candidates):
   rec=dict(sample_id=a.sample_id,candidate_id=row['candidate_ids'][index],seed=None,planned_seed=row['candidate_seeds'][index],generation_seed_verified=False,output_path=str(path),output_sha256=sha(path) if path.is_file() else None,source_pixel_sha256=source_record['output_pixel_sha256'],status='scoring_failed',metrics=None,visual_review_status='pending')
   try:
    if not path.is_file():raise FileNotFoundError('Generation output missing: '+str(path))
    m=measure(path,box,out/rec['candidate_id'],E,R,a.device,duty,Path(a.attributes_python),task);rec.update(m)
    if m['status']=='measured':
     rec.update(status='scored',metrics=proxy_metrics(source_record['features'],m['features']),source_copy=(m['output_pixel_sha256']==source_record['output_pixel_sha256']),training_eligible=False)
   except Exception as e:rec.update(status='scoring_failed',failure_reason=type(e).__name__+': '+str(e),traceback=traceback.format_exc())
   report['records'].append(rec);write_new(out/(rec['candidate_id']+'.json'),rec)
  after=dict(E63=fp(E),FaceNet=fp(R));report.update(completed=True,fingerprints_before=before,fingerprints_after=after,frozen_unchanged=before==after,
    generated_attempts=4,scoring_success=sum(r['status']=='scored' for r in report['records']),failures=sum(r['status']!='scored' for r in report['records']))
  if before!=after or any(p.grad is not None or p.requires_grad for m in [E,R] for p in m.parameters()):raise RuntimeError('Frozen evaluator changed')
 except Exception as e:
  report.update(completed=False,failure_reason=type(e).__name__+': '+str(e),traceback=traceback.format_exc())
  recorded={v['candidate_id'] for v in report['records']}
  for index,path in enumerate(candidates):
   if row['candidate_ids'][index] not in recorded:
    report['records'].append(dict(sample_id=a.sample_id,candidate_id=row['candidate_ids'][index],seed=None,planned_seed=row['candidate_seeds'][index],generation_seed_verified=False,
      output_path=str(path),output_sha256=sha(path) if path.is_file() else None,status='scoring_blocked',metrics=None,
      failure_reason='Shared source/evaluator initialization failed: '+report['failure_reason'],training_eligible=False,visual_review_status='pending'))
  report.update(generated_attempts=4,scoring_success=sum(v['status']=='scored' for v in report['records']),failures=sum(v['status']!='scored' for v in report['records']))
 report['wall_seconds']=time.monotonic()-started;report['CUDA_initialized']=torch.cuda.is_initialized();write_new(out/'report.json',report)
 print(json.dumps(dict(completed=report['completed'],out=str(out),scoring_success=report.get('scoring_success'),failure_reason=report.get('failure_reason'))));return report

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--manifest-sha256',required=True);p.add_argument('--sample-id',required=True);p.add_argument('--source-preparation',required=True);p.add_argument('--candidate',action='append',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--out',required=True);p.add_argument('--attributes-python',default=str(ROOT/'.envs/attributes/bin/python'));a=p.parse_args();r=run(a);raise SystemExit(0 if r['completed'] else 1)
if __name__=='__main__':main()
