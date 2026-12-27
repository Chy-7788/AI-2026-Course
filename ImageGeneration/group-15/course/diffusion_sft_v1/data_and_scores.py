"""New diffusion-SFT split, safe extraction and CPU-only proxy score protocol.

No model construction, downloads, image generation or optimizer. The fixed old
final test is never reused. Current E56 conditions and E63 evaluation are distinct.
"""
import argparse,collections,datetime,hashlib,json,math,random,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SCHEMA='diffusion_sft_source_split_v1'
SEED=20261026
ARCHIVE_SHA='ead41378e4659c2171954473884bacb2b6b97d6777686fbc2fd0b5ed1c36ae4c'
ARCHIVE_BYTES=13724948480
HISTORY_SHA='55499ee41ac0fe0d423b5d89cc5977a18ca88fb43e93ecc1b387baf4b5c0d3e7'
HISTORY='outputs/course/diffusion_sft_v1/history_audit001/report.json'
PAIRS_SCHEMA='diffusion_sft_pair_v1'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8388608),b''):h.update(block)
 return h.hexdigest()

def canonical_sha(obj):
 return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def write_new(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,allow_nan=False)

def seeded(namespace):
 return int.from_bytes(hashlib.sha256((str(SEED)+'|'+namespace).encode()).digest()[:4],'big')

def _require(condition,message):
 if not condition:raise ValueError(message)

def _choose(rows,count,namespace):
 bygroup={}
 for row in rows:bygroup.setdefault(row['group_id'],[]).append(row)
 _require(len(bygroup)>=count,'Insufficient unused proxy groups: '+namespace)
 rng=random.Random(seeded(namespace));groups=sorted(bygroup);rng.shuffle(groups)
 return [dict(rng.choice(sorted(bygroup[g],key=lambda v:v['filename']))) for g in groups[:count]]

def _preflight(train,feature_file,count=24):
 import os
 _require(not os.environ.get('CUDA_VISIBLE_DEVICES') or os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU metadata command must hide CUDA')
 import torch
 cache=torch.load(feature_file,map_location='cpu',weights_only=True)
 _require(not torch.cuda.is_initialized(),'No CUDA in split preparation')
 index={n:i for i,n in enumerate(cache['members'])}
 # Index only fixed training members; no validation or held-out feature selection.
 values=torch.stack([cache['features'][index[r['archive_member']]] for r in train]).double()
 _require(values.shape==(1024,56) and bool(torch.isfinite(values).all()),'Invalid existing E56 train metadata')
 dimensions={'head_axis_x':values[:,50],'head_axis_y':values[:,51],'head_axis_z':values[:,52],
             'jaw_axis_x':values[:,53],'expression_norm':values[:,:50].norm(dim=1),'head_rotation_norm':values[:,50:53].norm(dim=1)}
 chosen=[];used=set()
 for q in [.5,.1,.9,.99]:
  for label,vector in dimensions.items():
   target=float(torch.quantile(vector,q));order=sorted(range(len(train)),key=lambda i:(abs(float(vector[i])-target),train[i]['sample_id']))
   idx=next(i for i in order if i not in used);used.add(idx)
   chosen.append(dict(sample_id=train[idx]['sample_id'],coverage_dimension=label,train_quantile=q,quantile_value=target,existing_feature_value=float(vector[idx])))
 _require(len(chosen)==count,'Preflight sample count changed')
 return dict(records=chosen,count=count,selection_uses_train_only=True,old_DECA_features_for_coverage_only=True,
             feature_units='DECA axis-angle radians / coefficient norm; not human expression labels',
             fresh_feature_extraction_required=True,not_a_training_or_quality_sample_size=True)

def build_split(out,root=ROOT):
 root=Path(root);history_path=root/HISTORY
 _require(sha(history_path)==HISTORY_SHA,'History audit changed; review before defining new holdout')
 history=json.loads(history_path.read_text());_require(not history['parse_errors'],'Incomplete retained-history audit')
 original=json.loads((root/'data/course/splits.json').read_text());legacy=json.loads((root/'data/course/scalable_v1/split_manifest.json').read_text())
 audit=json.loads((root/'data/full_png_decode_audit.json').read_text());archive=json.loads((root/'data/inspection_archive_all.json').read_text())
 _require(audit['fully_decoded_valid_images']==10024 and not audit['decode_errors'],'Dataset decode audit changed')
 archive_rows={r['archive_member']:r for r in archive['records']};valid={r['archive_member']:r for r in audit['records']}
 used=set(history['evidence']);oldtest={r['group_id'] for r in original['records'] if r['split']=='test'}
 _require({r['group_id'] for r in legacy['records']['test']}<=used,'Old final64 missing from exclusions')
 pools={s:[r for r in original['records'] if r['split']==s and r['group_id']not in used] for s in ['train','val']}
 held=_choose(pools['train'],64,'new_final_holdout_from_never_used_oldtrain');heldgroups={r['group_id'] for r in held}
 train=_choose([r for r in pools['train'] if r['group_id']not in heldgroups],1024,'new_training');val=_choose(pools['val'],128,'new_validation')
 records=[]
 for split,rows in [('train',train),('val',val),('test',held)]:
  for rank,row in enumerate(rows):
   _require(row['source_sha256']==valid[row['archive_member']]['sha256'] and archive_rows[row['archive_member']].get('sha256',row['source_sha256'])==row['source_sha256'],'PNG metadata binding differs')
   oldsplit=row['split'];row.update(sample_id=split+'_'+row['filename'][:-4],source_id=row['filename'][:-4],split=split,original_split=oldsplit,selection_rank=rank)
   seeds=[seeded(row['sample_id']+'|candidate|'+str(i)) for i in range(4)];_require(len(set(seeds))==4,'Candidate seed collision')
   row.update(generation_seed=seeds[0],candidate_seeds=seeds,candidate_ids=[row['sample_id']+'_c'+str(i) for i in range(4)],
              status='sealed_no_pixel_access' if split=='test' else 'source_selected_not_prepared',
              Xprime_role='training_supervision' if split=='train' else 'validation_reference_no_gradient' if split=='val' else 'sealed_no_access',
              historical_preparation=dict(status='new_experiment_not_prepared'),archive_record={k:archive_rows[row['archive_member']][k] for k in ['offset','bytes','compressed_bytes','crc32']})
   records.append(row)
 names=[r['source_id'] for r in records];groups=[r['group_id'] for r in records]
 _require(len(set(names))==len(set(groups))==1216,'Proxy groups/sources overlap')
 _require(not(set(groups)&used) and not(set(groups)&oldtest),'Historical use or old test group leakage')
 inputs=['data/course/splits.json','data/course/scalable_v1/split_manifest.json','data/full_png_decode_audit.json','data/inspection_archive_all.json','data/course/encoded_features.pt',HISTORY]
 doc=dict(schema=SCHEMA,frozen=True,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=SEED,
          counts=dict(train=1024,val=128,test=64),records=records,
          preflight=_preflight([r for r in records if r['split']=='train'],root/'data/course/encoded_features.pt'),
          dataset=dict(path='data/face_dataset.zip',bytes=ARCHIVE_BYTES,sha256=ARCHIVE_SHA,valid_original_PNGs=10024,
                       public_origin_verified=False,source='User-uploaded course ZIP; no added external dataset; central directory truncated'),
          history_audit=dict(path=HISTORY,sha256=HISTORY_SHA,excluded_proxy_groups=len(used)),
          source_files_sha256={p:sha(root/p) for p in inputs},source_module_sha256=sha(__file__),
          old_test_groups_excluded=True,old_final_test64_used=False,new_final_test_from_unused_old_train=True,
          original_split_roles_redefined_only_for_new_final_holdout=True,new_final_test_pixels_read=False,
          all_selected_groups_unused_in_retained_experiment_history=True,
          history_limit=history['limitation'],proxy_groups_are_not_identity_labels=True,
          source_quality_selection='Existing source-only single-face metadata; no G0/candidate identity-score exclusion',
          no_source_replacement_for_candidate_failure=True,all_candidates_and_failures_must_be_recorded=True,
          comparison='official and tuned same precommitted seed/budget; best4 teacher selection is separate',
          condition_E='Frozen DECA expression50/head3/jaw3=56; fresh extraction',
          evaluation_E='Frozen MediaPipe51/DECA head rotation9/mouth-eye3=63; shares DECA origin; proxy only',
          actual_updates=0,images_read=False,GPU_used=False)
 write_new(out,doc);return doc

def load_split(path,expected_sha):
 _require(sha(path)==expected_sha,'Fixed split SHA mismatch')
 d=json.loads(Path(path).read_text());_require(d.get('schema')==SCHEMA and d.get('frozen')is True,'Wrong split schema/state')
 _require(d.get('counts')==dict(train=1024,val=128,test=64),'Fixed counts changed')
 rows=d['records'];_require(len(rows)==1216 and len({r['source_id'] for r in rows})==1216 and len({r['group_id'] for r in rows})==1216,'Split uniqueness changed')
 _require(dict(collections.Counter(r['split'] for r in rows))==d['counts'],'Actual counts differ')
 return d

def allowed_rows(document,split='train',sample_ids=None):
 _require(split in ('train','val'),'Final test pixels remain sealed; this API cannot load test')
 rows=[r for r in document['records'] if r['split']==split]
 if sample_ids is not None:
  ids=set(sample_ids);_require(ids<={r['sample_id'] for r in rows},'Requested sample outside permitted split');rows=[r for r in rows if r['sample_id']in ids]
 return rows

def extract_originals(manifest,manifest_sha,archive,out,split='train',sample_ids=None):
 from delivery_support.extract_dataset import create_new_output,extract_bytes,file_identity,sha256_stream,write_png
 d=load_split(manifest,manifest_sha);rows=allowed_rows(d,split,sample_ids);_require(bool(rows),'No selected originals')
 dest=create_new_output(out);report=dict(schema='diffusion_sft_original_extraction_v1',manifest_sha256=manifest_sha,split=split,requested=len(rows),records=[],test_pixels_read=False,completed=False)
 start=time.monotonic()
 try:
  with Path(archive).open('rb') as stream:
   identity=file_identity(stream);_require(identity[2]==ARCHIVE_BYTES,'ZIP size mismatch')
   _require(sha256_stream(stream)==ARCHIVE_SHA,'ZIP SHA mismatch');report['archive_sha_verified']=True
   for row in rows:
    t=time.monotonic();record=dict(sample_id=row['sample_id'],source_sha256=row['source_sha256'],status='failed',output=None)
    try:
     raw=extract_bytes(stream,row,identity[2]);file=write_png(dest,row['sample_id'],raw);record.update(status='extracted',output=str(file),output_sha256=sha(file))
    except Exception as e:record['failure_reason']=type(e).__name__+': '+str(e)
    record['seconds']=time.monotonic()-t;report['records'].append(record)
   _require(file_identity(stream)==identity,'Archive changed during extraction')
  report['completed']=all(r['status']=='extracted' for r in report['records'])
 except Exception as e:report['failure_reason']=type(e).__name__+': '+str(e)
 report['wall_seconds']=time.monotonic()-start;write_new(dest/'report.json',report);return report

def _vector(x,name):
 x=[float(v) for v in x];_require(bool(x) and all(math.isfinite(v) for v in x),'Invalid finite vector '+name);return x

def cosine(a,b):
 a=_vector(a,'a');b=_vector(b,'b');_require(len(a)==len(b),'Feature dimension differs')
 na=math.sqrt(sum(x*x for x in a));nb=math.sqrt(sum(x*x for x in b));_require(min(na,nb)>1e-8,'Zero feature norm')
 return max(-1.,min(1.,sum(x*y for x,y in zip(a,b))/(na*nb)))

def proxy_metrics(source,generated):
 """CPU vectors supplied by explicit frozen evaluators, not inferred labels."""
 a=_vector(source['expression'],'source expression');b=_vector(generated['expression'],'generated expression');_require(len(a)==len(b)==51,'Expected MP51')
 sa=_vector(source['head_rotation_matrix'],'source rotation');sb=_vector(generated['head_rotation_matrix'],'generated rotation');_require(len(sa)==len(sb)==9,'Expected rotation matrix9')
 ga=_vector(source['geometry'],'source geometry');gb=_vector(generated['geometry'],'generated geometry');_require(len(ga)==len(gb)==3,'Expected mouth/eye3')
 # Validate proper rotations, then atan2 of relative antisymmetry/trace avoids
 # acos roundoff turning an identical rotation into a spurious error.
 for rotation in [sa,sb]:
  dot=lambda i,j:sum(rotation[i*3+k]*rotation[j*3+k] for k in range(3))
  _require(max(abs(dot(i,j)-(1 if i==j else 0)) for i in range(3) for j in range(3))<1e-4,'Rotation is not orthonormal')
  det=rotation[0]*(rotation[4]*rotation[8]-rotation[5]*rotation[7])-rotation[1]*(rotation[3]*rotation[8]-rotation[5]*rotation[6])+rotation[2]*(rotation[3]*rotation[7]-rotation[4]*rotation[6])
  _require(abs(det-1)<1e-4,'Rotation determinant differs from1')
 rel=[[sum(sa[i*3+k]*sb[j*3+k] for k in range(3)) for j in range(3)] for i in range(3)]
 sine=math.sqrt(sum(x*x for x in [(rel[2][1]-rel[1][2])/2,(rel[0][2]-rel[2][0])/2,(rel[1][0]-rel[0][1])/2]))
 cosine_angle=max(-1.,min(1.,(sum(rel[i][i] for i in range(3))-1)/2))
 angle=math.degrees(math.atan2(sine,cosine_angle))
 _require(len(source['identity'])==len(generated['identity'])==512,'Expected FaceNet512')
 return dict(expression_cosine=cosine(a,b),expression_mse=sum((x-y)**2 for x,y in zip(a,b))/51,
             head_degrees=angle,mouth_mse=(ga[0]-gb[0])**2,eye_33_133_mse=(ga[1]-gb[1])**2,eye_362_263_mse=(ga[2]-gb[2])**2,
             source_identity_cosine=cosine(source['identity'],generated['identity']),proxy_only=True)

def _quantile(values,q):
 values=sorted(float(x) for x in values);_require(bool(values) and all(math.isfinite(x) for x in values),'Invalid calibration values')
 x=(len(values)-1)*q;i=int(x);j=min(i+1,len(values)-1);return values[i]*(j-x)+values[j]*(x-i) if i!=j else values[i]

def calibrate_identity_proxy(control_records,manifest,manifest_sha,negative_quantile=.99,min_same_source_rejected=.95):
 """Operational proxy threshold, NOT verified identity labels/privacy assurance."""
 d=load_split(manifest,manifest_sha);train={r['sample_id']:r for r in allowed_rows(d)};pos=[];neg=[];positive_ids=set();negative_pairs=set()
 _require(0<negative_quantile<1 and 0<min_same_source_rejected<=1,'Invalid calibration settings')
 for row in control_records:
  _require(row.get('split')=='train' and row['sample_id']in train,'Calibration must use fixed train only')
  value=float(row['cosine']);_require(math.isfinite(value) and -1<=value<=1,'Invalid calibration cosine')
  if row['kind']=='same_source_augmentation':
   _require(row['sample_id']not in positive_ids,'Duplicate same-source control');positive_ids.add(row['sample_id']);pos.append(value)
  elif row['kind']=='different_proxy_group':
   _require(row['other_sample_id']in train and train[row['sample_id']]['group_id']!=train[row['other_sample_id']]['group_id'],'Invalid proxy negative')
   key=tuple(sorted([row['sample_id'],row['other_sample_id']]));_require(key not in negative_pairs,'Duplicate proxy-negative pair');negative_pairs.add(key);neg.append(value)
  else:raise ValueError('Unknown calibration control type')
 _require(len(positive_ids)>=64 and len(negative_pairs)>=256,'Calibration needs >=64 distinct same-source controls and >=256 unique proxy-negative pairs')
 threshold=_quantile(neg,negative_quantile);recall=sum(x>threshold for x in pos)/len(pos)
 passed=recall>=min_same_source_rejected
 return dict(schema='diffusion_sft_identity_proxy_calibration_v1',operational_gate_ready=passed,threshold=threshold if passed else None,
             proposed_threshold=threshold,negative_quantile=negative_quantile,same_source_rejection_rate=recall,minimum_required_same_source_rejection=min_same_source_rejected,
             positive_controls=len(pos),negative_controls=len(neg),control_records_sha256=canonical_sha(control_records),manifest_sha256=manifest_sha,
             reused_old_0245937_threshold=False,truth='Same-source augmentations and distinct heuristic groups; no real identity labels',
             anonymity_certified=False,controls=control_records)

def calibrate_attribute_gates(control_records,manifest,manifest_sha,upper_quantile=.99,error_multiplier=1.5,cosine_slack=.02):
 """Train-only perturbation tolerance; engineering proxy, not universal truth."""
 d=load_split(manifest,manifest_sha);train={r['sample_id'] for r in allowed_rows(d)}
 _require(0<upper_quantile<1 and error_multiplier>=1 and cosine_slack>=0,'Invalid attribute calibration settings')
 _require(len({r['sample_id'] for r in control_records})==len(control_records)>=64,'Need >=64 distinct train control sources without duplicates')
 keys=['expression_cosine','expression_mse','head_degrees','mouth_mse','eye_33_133_mse','eye_362_263_mse']
 for r in control_records:
  _require(r.get('split')=='train' and r['sample_id']in train and r.get('kind')=='same_source_augmentation','Attribute controls must be train-only source-preserving augmentations')
  _require(all(type(r['metrics'].get(k))in(float,int) and math.isfinite(r['metrics'][k]) for k in keys),'Invalid attribute controls')
 limits={}
 for k in keys:
  values=[r['metrics'][k] for r in control_records]
  if k=='expression_cosine':limits[k]=dict(min=max(-1.,_quantile(values,1-upper_quantile)-cosine_slack),max=1.)
  else:limits[k]=dict(min=0.,max=max(1e-8,_quantile(values,upper_quantile)*error_multiplier))
 return dict(schema='diffusion_sft_attribute_gate_calibration_v1',attribute_gates_ready=True,attribute_gates=limits,
             manifest_sha256=manifest_sha,control_records_sha256=canonical_sha(control_records),independent_train_sources=len({r['sample_id'] for r in control_records}),
             fit_settings=dict(upper_quantile=upper_quantile,error_multiplier=error_multiplier,cosine_slack=cosine_slack),
             no_candidate_images_used_to_fit=True,clinical_or_privacy_validation=False,
             limitation='Tolerance derives from evaluator response to fixed mild train augmentations; not a universal naturalness or expression threshold',controls=control_records)

def candidate_decision(record,calibration,protocol=None):
 """Hard proxy gates and explicit visual approval; detection alone never enough."""
 reasons=[]
 if record.get('status')!='scored':reasons.append('generation_or_scoring_failed')
 if record.get('detected_face_count')!=1 or record.get('face_valid')is not True:reasons.append('no_unique_valid_face')
 if not record.get('source_pixel_sha256') or not record.get('output_pixel_sha256'):reasons.append('missing_decoded_pixel_copy_check')
 elif record['source_pixel_sha256']==record['output_pixel_sha256']:reasons.append('source_pixel_copy')
 metrics=record.get('metrics') or {}
 required=['expression_cosine','expression_mse','head_degrees','mouth_mse','eye_33_133_mse','eye_362_263_mse','source_identity_cosine']
 if any(type(metrics.get(k))not in (float,int) or not math.isfinite(metrics[k]) for k in required):reasons.append('invalid_proxy_metrics')
 if calibration is None or not calibration.get('operational_gate_ready'):reasons.append('identity_proxy_calibration_pending_or_failed')
 elif 'invalid_proxy_metrics'not in reasons and metrics['source_identity_cosine']>calibration['threshold']:reasons.append('source_identity_proxy_above_operational_threshold')
 gates=(protocol or {}).get('attribute_gates',{})
 if set(gates)!=set(required)-{'source_identity_cosine'}:reasons.append('absolute_attribute_gates_pending_or_incomplete')
 elif 'invalid_proxy_metrics'not in reasons:
  for key,bounds in gates.items():
   _require(set(bounds)=={'min','max'} and all(math.isfinite(float(v)) for v in bounds.values()) and bounds['min']<=bounds['max'],'Invalid attribute gate')
   if not bounds['min']<=metrics[key]<=bounds['max']:reasons.append('attribute_outside_gate:'+key)
 if record.get('visual_review_status')=='rejected':reasons.append('visual_review_rejected')
 reviewed=record.get('visual_review_status')=='approved' and bool(record.get('visual_review_receipt'))
 return dict(status='ineligible' if reasons else 'eligible_for_training' if reviewed else 'proxy_eligible_pending_visual_review',failure_reasons=reasons,
             actual_visual_approval=bool(reviewed),detector_success_is_not_naturalness=True,anonymity_certified=False)

def select_candidate(records,calibration,protocol):
 """All4 failures stay; unreviewed proxy winner is never a train-ready teacher."""
 _require(len(records)==4 and len({r['candidate_id'] for r in records})==4,'Expected all four candidates including failures')
 _require(len({r['sample_id'] for r in records})==1,'Candidate sources differ')
 weights=protocol['ranking_weights'];scales=protocol['metric_scales'];_require(set(weights)==set(scales) and bool(weights),'Ranking weights/scales differ')
 _require(all(math.isfinite(float(v)) and float(v)>0 for v in scales.values()),'Invalid precommitted metric scale')
 results=[]
 for record in records:
  decision=candidate_decision(record,calibration,protocol);out=dict(record,decision=decision,ranking_score=None)
  if decision['status']!='ineligible':
   out['ranking_score']=sum(float(weights[k])*(1-record['metrics'][k] if k=='expression_cosine' else record['metrics'][k])/float(scales[k]) for k in weights)
  results.append(out)
 approved=[r for r in results if r['decision']['status']=='eligible_for_training'];eligible=[r for r in results if r['ranking_score']is not None]
 best=min(approved or eligible,key=lambda r:(r['ranking_score'],r['candidate_id'])) if eligible else None
 return dict(schema='diffusion_sft_candidate_selection_v1',sample_id=records[0]['sample_id'],all_candidates=results,
             selected_candidate_id=best['candidate_id'] if approved else None,review_candidate_id=best['candidate_id'] if best else None,
             status='eligible_selected' if approved else 'proxy_winner_pending_visual_review' if best else 'no_eligible_candidate',
             source_retained=True,source_permanently_excluded=False,protocol_sha256=canonical_sha(protocol),candidate_budget=4,
             no_naturalness_or_identity_truth_claim=True)

def validate_pair_binding(pair,document,manifest_sha):
 _require(pair.get('schema')==PAIRS_SCHEMA and pair.get('split')=='train','Only new train pairs can update G')
 _require(pair.get('split_manifest_sha256')==manifest_sha,'Pair split binding changed')
 rows={r['sample_id']:r for r in allowed_rows(document)};_require(pair.get('sample_id')in rows,'Pair outside fixed train')
 row=rows[pair['sample_id']];_require(pair.get('source_original_sha256')==row['source_sha256'] and pair.get('group_id')==row['group_id'],'Pair original/group differs')
 _require(pair.get('Xprime_role')=='training_supervision' and pair.get('mask_one_means_editable')is True,'Pair supervision/mask semantics differ')
 _require(pair.get('selected_candidate_id')in row['candidate_ids'] and pair.get('selected_seed')==row['candidate_seeds'][row['candidate_ids'].index(pair['selected_candidate_id'])],'Candidate identity/seed differs')
 _require(pair.get('selection',{}).get('status')=='eligible_selected','Pair teacher not explicitly accepted')
 box=pair.get('face_box_xyxy_norm',[]);_require(len(box)==4 and all(math.isfinite(x) and 0<=x<=1 for x in box) and box[2]>box[0] and box[3]>box[1],'Invalid normalized face box')
 for field in ['source','editable_mask','teacher']:
  _require(sha(pair[field+'_path'])==pair[field+'_sha256'],'Pair asset SHA changed: '+field)
 return row

def main():
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
 build=s.add_parser('freeze-split');build.add_argument('--out',required=True);build.add_argument('--root',default=str(ROOT))
 ext=s.add_parser('extract');ext.add_argument('--manifest',required=True);ext.add_argument('--manifest-sha256',required=True);ext.add_argument('--archive',required=True);ext.add_argument('--out',required=True);ext.add_argument('--split',choices=['train','val'],default='train');ext.add_argument('--sample-id',action='append');ext.add_argument('--preflight-count',type=int)
 a=p.parse_args()
 if a.command=='freeze-split':
  d=build_split(a.out,Path(a.root));print(json.dumps(dict(completed=True,path=a.out,sha256=sha(a.out),counts=d['counts'],preflight_ids=[r['sample_id'] for r in d['preflight']['records']])))
 else:
  ids=a.sample_id
  if a.preflight_count is not None:
   _require(a.split=='train' and ids is None and 1<=a.preflight_count<=24,'Preflight must select1..24 fixed train entries')
   d=load_split(a.manifest,a.manifest_sha256);ids=[r['sample_id'] for r in d['preflight']['records'][:a.preflight_count]]
  result=extract_originals(a.manifest,a.manifest_sha256,a.archive,a.out,a.split,ids);print(json.dumps(dict(completed=result['completed'],requested=result['requested'],out=a.out)));raise SystemExit(0 if result['completed'] else 2)
if __name__=='__main__':main()
