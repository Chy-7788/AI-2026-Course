"""Pure-Python frozen MP51 -> fixed non-identity attribute text template.

No model construction, GPU, training, scores or calibration modifications.
Thresholds are precommitted engineering rules, not human expression truth.
"""
import argparse,hashlib,json,math,re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
GRAPH_SOURCE_SHA='c292a7cb37f3b894255defa0a077ea69872e225560d4388a61c67c409ef92a6a'
TASK_SHA='64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
RULES=dict(smile_mean_min=.5,jaw_open_min=.35,jaw_closed_below=.10,blink_mean_closed_min=.7,squint_mean_narrowed_min=.5)
PREFIX="a realistic photograph of a real person with a natural face"

def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _canonical_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def _write_new(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2,allow_nan=False)

def verified_expression_names():
 """Verify official C++ label map and the exported graph; exclude _neutral."""
 graph=ROOT/'weights/mediapipe/frozen_torch_graph_v1/graph.json';source=ROOT/'third_party/mediapipe_graph_review_v0_10_21/face_blendshapes_graph.cc'
 metadata=json.loads(graph.read_text());actual=_sha(source)
 if actual!=GRAPH_SOURCE_SHA or metadata.get('source_graph_sha256')!=actual or metadata.get('task_sha256')!=TASK_SHA:raise ValueError('Pinned official MediaPipe provenance changed')
 matched=re.search(r'kBlendshapeNames\s*=\s*\{(.*?)\};',source.read_text(),re.S)
 if not matched:raise ValueError('Official label map missing')
 full=re.findall(r'"([^"]+)"',matched.group(1));names=[n for n in full if n!='_neutral']
 if full!=metadata['blendshape_names'] or len(full)!=52 or len(names)!=51 or len(set(names))!=51:raise ValueError('Official MP label order differs')
 return names,dict(graph_path=str(graph),graph_sha256=_sha(graph),official_graph_source_path=str(source),official_graph_source_sha256=actual,
  official_source_url='https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc',
  official_task_sha256=TASK_SHA,full52_names=full,full52_order_sha256=_canonical_sha(full),expression51_names=names,expression51_order_sha256=_canonical_sha(names),
  extraction_rule='Official52 order with _neutral removed; same as FullAttributesV1.expression_names')

def make_caption(expression,expression_names=None):
 """Map source MP51 scores by verified name, never by guessed numeric index."""
 names,provenance=verified_expression_names()
 if expression_names is not None and list(expression_names)!=names:raise ValueError('Caller MP51 name order differs from official frozen extractor')
 values=[float(v) for v in expression]
 if len(values)!=51 or not all(math.isfinite(v) and 0<=v<=1 for v in values):raise ValueError('Expected finite MP51 probabilities in[0,1]')
 named=dict(zip(names,values));smile=(named['mouthSmileLeft']+named['mouthSmileRight'])/2;blink=(named['eyeBlinkLeft']+named['eyeBlinkRight'])/2;squint=(named['eyeSquintLeft']+named['eyeSquintRight'])/2;jaw=named['jawOpen']
 smiling=smile>=RULES['smile_mean_min'];parts=[]
 if smiling:parts.append('smiling')
 parts.append('open mouth' if jaw>=RULES['jaw_open_min'] else 'mouth closed' if jaw<RULES['jaw_closed_below'] else 'slightly open mouth')
 if blink>=RULES['blink_mean_closed_min']:parts.append('eyes closed')
 elif squint>=RULES['squint_mean_narrowed_min'] and smiling:parts.append('eyes narrowed in a smile')
 prompt=', '.join([PREFIX]+parts)+'.'
 return dict(schema='diffusion_sft_source_caption_v1',prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),fixed_prefix=PREFIX,attribute_phrases=parts,
  source_expression51=values,source_named_expression=named,expression_names_provenance=provenance,derived=dict(smile_mean=smile,jawOpen=jaw,blink_mean=blink,squint_mean=squint),rules=dict(RULES),
  rule_type='Precommitted project engineering template, not calibrated semantic truth',condition_role='Source-only frozen MP51 non-identity attribute text for the existing SD2 text encoder; E56 continuous guidance remains separate',
  no_identity_age_ethnicity_gender_words_added=True,source_identity_embedding_used=False,requires_no_reference_identity_image=True,
  caption_is_not_a_naturalness_or_expression_guarantee=True,no_E_training=True,no_G_training_by_this_module=True,
  comparison_requirement='G0 and tuned G use identical caption, E, source, mask, seed and sampler budget; caption improvement alone is not fine-tuning improvement',module_sha256=_sha(__file__))

def build_receipts(out,first_score,calibration):
 from course.diffusion_sft_v1.data_and_scores import load_split,allowed_rows
 manifest=ROOT/'data/course/diffusion_sft_v1/split001.json';digest='d34ab2a11af15284bb8ad1b712222dd0f22704785e512337be3c9f113c51507d';split=load_split(manifest,digest);train={x['sample_id']:x for x in allowed_rows(split)}
 out=Path(out).absolute()
 if out.exists():raise FileExistsError('Caption receipt directory must be new')
 first=json.loads(Path(first_score).read_text());controls=json.loads(Path(calibration).read_text())
 if not controls.get('completed') or controls.get('valid_sources')!=64:raise ValueError('Expected completed64 source calibration')
 entries=[dict(sample_id=first['sample_id'],split=first['split'],features=first['source_measurement']['features'],source_preparation=first['source_preparation_path'],source_preparation_sha256=first['source_preparation_sha256'],source_report=str(Path(first_score).absolute()),source_report_sha256=_sha(first_score),role='current_preflight_source')]
 entries += [dict(sample_id=x['sample_id'],split=x['split'],features=x['source']['features'],source_preparation=x['source_preparation'],source_preparation_sha256=x['source_preparation_sha256'],source_report=str(Path(calibration).absolute()),source_report_sha256=_sha(calibration),role='fixed64_train_calibration_source') for x in controls['records'] if x['status']=='measured']
 if len(entries)!=65 or len({x['sample_id'] for x in entries})!=65:raise ValueError('Expected first source plus64 distinct fixed train controls')
 index=[]
 for item in entries:
  if item['split']!='train' or item['sample_id']not in train:raise ValueError('Only fixed training source captions permitted in this builder')
  prep=json.loads(Path(item['source_preparation']).read_text())
  if _sha(item['source_preparation'])!=item['source_preparation_sha256'] or prep['source_sha256']!=train[item['sample_id']]['source_sha256']:raise ValueError('Source/preparation binding differs')
  receipt=make_caption(item['features']['expression']);receipt.update({k:v for k,v in item.items() if k!='features'});receipt.update(split_manifest_sha256=digest,source_original_sha256=train[item['sample_id']]['source_sha256'],source_512_path=prep['source_512_path'],source_512_sha256=prep['source_512_sha256'],mask_sha256=prep['mask_sha256'],face_box_xyxy_norm=prep['face_box_xyxy_norm'],caption_uses_generated_candidate_features=False)
  path=out/(item['sample_id']+'.json');_write_new(path,receipt);index.append(dict(sample_id=item['sample_id'],role=item['role'],path=str(path),sha256=_sha(path),prompt=receipt['prompt']))
 result=dict(schema='diffusion_sft_source_caption_index_v1',completed=True,count=len(index),first_source_count=1,calibration_train_sources=64,records=index,no_final_test_read=True,actual_updates=0,source_only_frozen_attributes=True,no_scores_or_gates_modified=True)
 _write_new(out/'index.json',result);return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--first-score',default=str(ROOT/'outputs/course/diffusion_sft_v1/score_probe005/report.json'));p.add_argument('--calibration',default=str(ROOT/'outputs/course/diffusion_sft_v1/calibration001/report.json'));a=p.parse_args();d=build_receipts(a.out,a.first_score,a.calibration);print(json.dumps(dict(completed=d['completed'],count=d['count'],out=a.out)))
if __name__=='__main__':main()
