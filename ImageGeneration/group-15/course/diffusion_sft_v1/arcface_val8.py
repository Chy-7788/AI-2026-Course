"""Small CPU batch adapter around the already verified MP5-point/ArcFace core.

Two existing environments: attributes for landmarks, course for ONNX ArcFace.
No threshold, new model, training, candidate selection or test-set use.
"""
import argparse,hashlib,json,math,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
TASK_SHA='64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
ARC_SHA='9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f'
CORE_SHA='170ddc561df34bd1c6c0d3d0bd44d12746bbfad5f49cb23dcaf53198f1161073'
SPLIT_SHA='d34ab2a11af15284bb8ad1b712222dd0f22704785e512337be3c9f113c51507d'
PROTOCOL='outputs/course/diffusion_sft_v1/arcface_probe008_c1_review001/landmark_protocol_precommitted.json'
PROTOCOL_SHA='0dbfff71d861cfe55fd39fea87f80f4e6b8e8477fd2dc7bce9ce50ca799bc349'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(value,message):
 if not value:raise ValueError(message)
def path(value):
 p=Path(value);p=p.resolve() if p.is_absolute() else (ROOT/p).resolve()
 require(p.is_relative_to(ROOT),'Artifact outside project');return p
def write(file,value):
 with Path(file).open('x',encoding='utf8') as stream:json.dump(value,stream,indent=2,allow_nan=False)
def ref(file):return dict(path=str(path(file)),sha256=sha(file))


def requests(file,digest):
 file=path(file);require(sha(file)==digest,'Fixed request SHA differs');d=json.loads(file.read_text())
 require(d.get('schema')=='diffusion_sft_val8_arcface_requests_v1' and d.get('source_count')==8 and
         d.get('image_attempts')==24 and len(d['records'])==24,'Expected fixed val8 x3 requests')
 require(d['split']['sha256']==SPLIT_SHA,'Only the fixed diffusion split is permitted')
 splitpath=path(d['split']['path']);require(sha(splitpath)==d['split']['sha256'],'Split binding differs')
 split=json.loads(splitpath.read_text());rows=sorted([r for r in split['records'] if r['split']=='val'],key=lambda r:r['selection_rank'])[:8]
 require(d['sample_ids']==[r['sample_id'] for r in rows],'Only fixed validation ranks0..7 allowed; test remains sealed')
 expected=[(r['sample_id'],b) for r in rows for b in ['source','G0','G_tuned']]
 require([(r['sample_id'],r['branch']) for r in d['records']]==expected,'Request coverage/order differs')
 seeds={r['sample_id']:r['generation_seed'] for r in rows}
 for record in d['records']:
  require(record['seed']==seeds[record['sample_id']] and record['status'] in ['available','unavailable'],'Request seed/status differs')
  if record['status']=='available':require(sha(path(record['path']))==record['sha256'],'Requested image bytes changed')
 return d


def landmarks(request_file,request_sha,out):
 import inspect,numpy as np
 from PIL import Image,ImageDraw
 import mediapipe as mp
 from mediapipe.python.solutions import face_mesh_connections as topology
 d=requests(request_file,request_sha);out=path(out);out.mkdir(parents=True,exist_ok=False)
 require(mp.__version__=='0.10.21' and sha(ROOT/'weights/mediapipe/face_landmarker_float16_v1.task')==TASK_SHA,'Pinned MP/task differs')
 require(sha(ROOT/PROTOCOL)==PROTOCOL_SHA,'Previously verified landmark protocol differs')
 protocol=json.loads((ROOT/PROTOCOL).read_text())
 require(sha(inspect.getfile(topology))==protocol['topology_module_sha256'],'Official topology module differs')
 write(out/'protocol.json',protocol)
 options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(
  model_asset_path=str(ROOT/'weights/mediapipe/face_landmarker_float16_v1.task'),delegate=mp.tasks.BaseOptions.Delegate.CPU),
  running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=2,min_face_detection_confidence=.5,min_face_presence_confidence=.5,
  output_face_blendshapes=False,output_facial_transformation_matrixes=False)
 records=[]
 with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
  for entry in d['records']:
   record=dict(entry,landmark_status='failed',five_points_xy_pixels=None)
   try:
    require(entry['status']=='available','Input missing or matched-condition audit failed')
    with Image.open(path(entry['path'])) as image:
     image.load();require(image.mode=='RGB' and image.size==(512,512),'Expected raw generated/source RGB512 PNG')
     rgb=np.asarray(image).copy()
    result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    record['face_count']=len(result.face_landmarks);require(record['face_count']==1,'Expected exactly one MP face')
    points=np.array([[v.x,v.y,v.z] for v in result.face_landmarks[0]],dtype=np.float64)
    require(len(points)>=468 and bool(np.isfinite(points).all()),'Invalid actual mesh coordinates')
    pixel=points[:,:2]*np.array([512,512]);five=np.stack([(pixel[33]+pixel[133])/2,(pixel[362]+pixel[263])/2,pixel[1],pixel[61],pixel[291]])
    require(bool(((five>=0)&(five<=512)).all()) and five[0,0]<five[1,0] and five[3,0]<five[4,0], 'Five-point bounds/order invalid')
    require(five[:2,1].mean()<five[2,1]<five[3:,1].mean() and np.linalg.matrix_rank(five-five.mean(0))==2,'Five-point fit degenerate/order invalid')
    overlay=Image.fromarray(rgb);draw=ImageDraw.Draw(overlay)
    for i,(x,y) in enumerate(five):
     draw.ellipse((x-4,y-4,x+4,y+4),fill='red',outline='white');draw.text((x+6,y-15),str(i+1),fill='yellow')
    name=entry['sample_id']+'_'+entry['branch'];overlay.save(out/(name+'_landmarks.png'))
    record.update(landmark_status='measured',landmark_count=len(points),five_points_xy_pixels=five.tolist(),
       overlay=ref(out/(name+'_landmarks.png')),input_png_sha256=sha(path(entry['path'])))
   except Exception as exc:record['error']=type(exc).__name__+': '+str(exc)
   records.append(record);write(out/(entry['sample_id']+'_'+entry['branch']+'.json'),record)
 result=dict(schema='diffusion_sft_val8_arcface_landmarks_v1',completed=True,requests=ref(request_file),records=records,
  protocol=ref(out/'protocol.json'),image_attempts=24,measured=sum(r['landmark_status']=='measured' for r in records),
  CPU_delegate_requested=True,incidental_runtime_note='The same MP CPU SDK may initialize an EGL/OpenGL context; inference explicitly selects CPU, no CUDA model requested',
  no_threshold_or_selection=True,actual_updates=0,test_pixels_read=False)
 write(out/'index.json',result);return result


def score(request_file,request_sha,landmark_index,landmark_sha,out):
 import numpy as np
 from PIL import Image
 from course.evaluation.identity_arcface import ArcFaceEvaluator
 d=requests(request_file,request_sha);landmark_index=path(landmark_index)
 require(sha(landmark_index)==landmark_sha,'Landmark index SHA differs')
 measured=json.loads(landmark_index.read_text())
 require(measured.get('schema')=='diffusion_sft_val8_arcface_landmarks_v1' and measured.get('completed') is True and
         measured['requests']==ref(request_file) and len(measured['records'])==24,'Landmark request/coverage differs')
 protocol=path(measured['protocol']['path'])
 require(sha(protocol)==measured['protocol']['sha256'] and sha(ROOT/PROTOCOL)==PROTOCOL_SHA and
         json.loads(protocol.read_text())==json.loads((ROOT/PROTOCOL).read_text()),'Existing landmark alignment protocol differs')
 require(sha(ROOT/'course/evaluation/identity_arcface.py')==CORE_SHA and sha(ROOT/'weights/arcface/w600k_mbf.onnx')==ARC_SHA,
         'Existing verified ArcFace core/weight differs')
 out=path(out);out.mkdir(parents=True,exist_ok=False);evaluator=ArcFaceEvaluator()
 require(evaluator.session.get_providers()==['CPUExecutionProvider'],'ArcFace must use existing CPU provider')
 embeddings={};image_records=[]
 for entry,m in zip(d['records'],measured['records']):
  require((m['sample_id'],m['branch'],m['seed'])==(entry['sample_id'],entry['branch'],entry['seed']),'Landmark source/branch/seed differs')
  record=dict(sample_id=entry['sample_id'],branch=entry['branch'],status='failed',embedding=None)
  try:
   require(m['landmark_status']=='measured' and m['input_png_sha256']==entry['sha256'],'Missing/unbound actual landmarks')
   with Image.open(path(entry['path'])) as image:rgb=np.asarray(image).copy()
   value=evaluator(rgb,m['five_points_xy_pixels']);require(value.shape==(512,) and bool(np.isfinite(value).all()),'Invalid ArcFace embedding')
   embeddings[(entry['sample_id'],entry['branch'])]=value
   record.update(status='measured',embedding=value.tolist(),embedding_sha256=hashlib.sha256(value.tobytes()).hexdigest(),input_png_sha256=entry['sha256'])
  except Exception as exc:record['error']=type(exc).__name__+': '+str(exc)
  image_records.append(record)
 rows=[]
 for sid in d['sample_ids']:
  row=dict(sample_id=sid,G0_cosine=None,G_tuned_cosine=None,tuned_minus_G0=None,threshold=None,identity_pass_fail=None)
  source=embeddings.get((sid,'source'))
  for branch in ['G0','G_tuned']:
   other=embeddings.get((sid,branch))
   if source is not None and other is not None:row[branch+'_cosine']=float(np.dot(source,other))
  if row['G0_cosine'] is not None and row['G_tuned_cosine'] is not None:row['tuned_minus_G0']=row['G_tuned_cosine']-row['G0_cosine']
  row['paired_valid']=row['tuned_minus_G0'] is not None;rows.append(row)
 valid=[r for r in rows if r['paired_valid']]
 result=dict(schema='diffusion_sft_val8_independent_arcface_v1',completed=True,source_count=8,image_attempts=24,
  requests=ref(request_file),landmarks=ref(landmark_index),records=rows,image_records=image_records,
  paired_valid_sources=len(valid),failed_or_missing_pairs=8-len(valid),
  paired_mean_tuned_minus_G0=float(np.mean([r['tuned_minus_G0'] for r in valid])) if valid else None,
  threshold=None,threshold_calibrated=False,identity_pass_fail=None,anonymity_certified=False,
  interpretation='Raw independent ArcFace cosine under the existing MP5 alignment; no new threshold, no training/teacher selection use',
  model_source='Existing official InsightFace buffalo_sc w600k_mbf ONNX; non-commercial research model',
  core_sha256=CORE_SHA,weight_sha256=ARC_SHA,providers=evaluator.session.get_providers(),actual_updates=0,test_pixels_read=False,
  landmark_protocol_limitation='Project MP mesh-to-five-point adapter; not original InsightFace detector protocol; overlay accuracy needs visual checking')
 write(out/'report.json',result)
 fmt=lambda x:'—' if x is None else f'{x:.6f}'
 lines=['# 固定 val8：独立 ArcFace 交叉核查','',f'有效成对 {len(valid)}/8。仅报告原始余弦与差值，没有新阈值，不认证匿名或自然度。','',
        '|来源|G0与原图余弦|微调与原图余弦|微调−G0|','|---|---:|---:|---:|']
 lines += [f"|{r['sample_id']}|{fmt(r['G0_cosine'])}|{fmt(r['G_tuned_cosine'])}|{fmt(r['tuned_minus_G0'])}|" for r in rows]
 (out/'report.md').write_text('\n'.join(lines),encoding='utf8');return result


def main():
 os.environ['CUDA_VISIBLE_DEVICES']=''
 for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','TF_NUM_INTRAOP_THREADS']:os.environ[key]='4'
 os.environ['TF_NUM_INTEROP_THREADS']='1'
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['landmarks','score'])
 p.add_argument('--requests',required=True);p.add_argument('--requests-sha256',required=True);p.add_argument('--out',required=True)
 p.add_argument('--landmark-index');p.add_argument('--landmark-sha256');a=p.parse_args()
 if a.command=='landmarks':result=landmarks(a.requests,a.requests_sha256,a.out)
 else:
  require(a.landmark_index and a.landmark_sha256,'Actual landmark index and SHA required')
  result=score(a.requests,a.requests_sha256,a.landmark_index,a.landmark_sha256,a.out)
 print(json.dumps({k:result[k] for k in ['completed','image_attempts','actual_updates']}))


if __name__=='__main__':main()
