"""Pure CPU contracts, exact test CSV mapping and exclusive resumable records."""
from __future__ import annotations
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = 'formal071_test_manifest_v1'
CSV_SHA = '826404dad32fddba3c50e9aeb6c57b12d653d6b432015428714fb814991239c6'
ENV = dict(CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
WEIGHTS = {
    'motion_extractor.pth': dict(path='weights/motion_teacher/liveportrait/base_models/motion_extractor.pth', sha256='251e6a94ad667a1d0c69526d292677165110ef7f0cf0f6d199f0e414e8aa0ca5'),
    'stitching_retargeting_module.pth': dict(path='weights/motion_teacher/liveportrait/retargeting_models/stitching_retargeting_module.pth', sha256='3652d5a3f95099141a56986aaddec92fadf0a73c87a20fac9a2c07c32b28b611')}
CROP_WEIGHTS = ('weights/motion_teacher/insightface/models/buffalo_l/det_10g.onnx',
    'weights/motion_teacher/insightface/models/buffalo_l/2d106det.onnx',
    'weights/motion_teacher/liveportrait/landmark.onnx')


def need(ok, message):
    if not ok: raise ValueError(message)


def now(): return datetime.now(timezone.utc).isoformat()


def canonical(value):
    need(type(value) is str and value and '\\' not in value and ':' not in value
         and not any(ord(c)<32 or c in '<>"|?*' for c in value), 'Canonical relative POSIX path')
    q = PurePosixPath(value)
    reserved={'CON','PRN','AUX','NUL'}|{a+str(i) for a in ('COM','LPT') for i in range(1,10)}
    need(not q.is_absolute() and q.as_posix()==value and all(p not in ('.','..')
        and p.rstrip('. ')==p and p.split('.')[0].upper() not in reserved for p in q.parts), 'No aliases or traversal')
    return value


def safe_id(value):
    need(type(value) is str and re.fullmatch(r'face_[0-9]{5}',value) is not None, 'Exact safe official ID string')
    return value


def contained(path, root):
    path, root = Path(path).absolute(), Path(root).absolute()
    need(path.resolve().is_relative_to(root.resolve()), 'Path outside explicitly named root')
    for part in (path,*path.parents):
        need(not part.is_symlink(), 'No symlink artifact or ancestor')
        if part==root: break
    return path


def project(path): return contained(path if Path(path).is_absolute() else ROOT/path,ROOT)


def digest(path):
    h=hashlib.sha256(); n=0
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''): h.update(block); n+=len(block)
    return h.hexdigest(),n


def bind(path):
    p=project(path); sha,size=digest(p)
    return dict(path=p.relative_to(ROOT).as_posix(),sha256=sha,bytes=size)


def checked(ref):
    need(type(ref) is dict and {'path','sha256','bytes'}<=set(ref), 'Full file SHA-size binding')
    p=project(ref['path']); need(digest(p)==(ref['sha256'],ref['bytes']), 'Bound file SHA-size changed: '+ref['path'])
    return p


def read(ref): return json.loads(checked(ref).read_text(encoding='utf8'))


def save_new(path, value):
    path=project(path)
    with path.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False); stream.write('\n')
    return bind(path)


def source_lock():
    names = ['course/clfa_direction_sft_v1/formal071/'+name for name in ('__init__.py','data.py','stages.py','__main__.py')]
    names += ['course/clfa_direction_sft_v1/'+name for name in ('bounded_film155_probe.py',
        'train8_film_regularized071.py','train66_region_sft025.py','val20_generalization106_prepare.py',
        'lp_spatial_condition006/prepare.py','motion_delta_film031/prepare.py',
        'motion_delta_film031/runtime.py','motion_delta_film031/adapter.py','runtime.py')]
    refs=[bind(name) for name in names]
    return dict(files=refs,sha256=hashlib.sha256(json.dumps(refs,sort_keys=True,separators=(',',':')).encode()).hexdigest())


def parse_test(data):
    need(hashlib.sha256(data).hexdigest()==CSV_SHA, 'Exact actually received official test.csv bytes')
    reader=csv.DictReader(io.StringIO(data.decode('utf-8-sig'),newline=''))
    need(reader.fieldnames==['id','image_path'], 'Official id,image_path header')
    rows=list(reader)
    need(len(rows)==2000 and [safe_id(r['id']) for r in rows]==['face_'+str(i).zfill(5) for i in range(1,2001)], 'Exact2000 official test IDs/order')
    paths=[canonical(r['image_path']) for r in rows]
    need(len(set(paths))==2000 and all(p.startswith('images/') and PurePosixPath(p).suffix=='.png' for p in paths), 'Unique official source paths; no ID-derived filename')
    return rows


def model_contract():
    import yaml
    from .. import bounded_film155_probe as parent
    from ..lp_spatial_condition006 import prepare as geometry
    _,training,trained,sidecar=parent.training_metadata()
    def ref(r):
        p=geometry.path_for(r['path']); actual=bind(p)
        need(actual['sha256']==r['sha256'],'Original model metadata/source SHA')
        return actual
    model=dict(plan=ref(parent.PLAN071),terminal=ref(parent.TERMINAL071),exit=ref(parent.EXIT071),
        checkpoint=ref(parent.FINAL071),sidecar=ref(sidecar),assets_plan=ref(training['assets_plan']),
        normalization=ref(training['motion_normalization']),B_template=ref(training['B_records']['B01']['frozen_M_template']),
        B_condition=ref(training['B_records']['B01']['native_B_condition']),B_receipt=ref(training['B_records']['B01']['native_B_receipt']))
    model['E_weights']={name:bind(r['path']) for name,r in WEIGHTS.items()}
    for name,r in WEIGHTS.items(): need(model['E_weights'][name]['sha256']==r['sha256'],'Exact pretrained frozen E '+name)
    model['LP_yaml']=bind('third_party/LivePortrait/src/config/models.yaml')
    config=yaml.safe_load(checked(model['LP_yaml']).read_text(encoding='utf8'))['model_params']
    M_config=config['motion_extractor_params']; S_config=config['stitching_retargeting_module_params']['stitching']
    need(M_config==dict(num_kp=21,backbone='convnextv2_tiny') and S_config==dict(input_size=126,hidden_sizes=[128,128,64],output_size=65),'Original actual frozen LP M/S architectures')
    model['E_config']=dict(M=M_config,S=S_config)
    model['LP_source']=[bind(p) for p in sorted(project('third_party/LivePortrait/src').rglob('*.py'))]
    spec=geometry.read(geometry.binding('weights/motion_teacher/crop_weights_verified.json'))
    model['crop_weights']=[bind(p) for p in CROP_WEIGHTS]
    need({Path(r['path']).name:r['sha256'] for r in model['crop_weights']}==spec['sha256_by_name'],'Verified official CPU crop models')
    return model


def freeze_inputs(metadata_dir,dataset_root,output):
    from PIL import Image
    metadata_dir=project(metadata_dir); dataset_root=project(dataset_root)
    official=bind(metadata_dir/'test.csv'); raw=checked(official).read_bytes(); csvrows=parse_test(raw)
    meta={name:bind(metadata_dir/name) for name in ('README.md','test.csv','train.csv','val.csv','make_submission.py')}
    train=list(csv.DictReader(io.StringIO(checked(meta['train.csv']).read_text(encoding='utf-8-sig'))))
    val=list(csv.DictReader(io.StringIO(checked(meta['val.csv']).read_text(encoding='utf-8-sig'))))
    tpaths={canonical(r['image_path']) for r in train}; vpaths={canonical(r['image_path']) for r in val}
    need(len(train)==len(tpaths)==16000 and len(val)==len(vpaths)==2000 and not tpaths&vpaths
        and not {r['image_path'] for r in csvrows}&(tpaths|vpaths),'Official split path separation; no train/val data loading')
    rows=[]
    for r in csvrows:
        p=contained(dataset_root/canonical(r['image_path']),dataset_root); item=bind(p)
        with Image.open(p) as image:
            need(image.format=='PNG' and image.mode=='RGB' and image.size==(1024,1024),'Actual original FFHQ RGB1024 PNG')
            image.verify()
        rows.append(dict(id=r['id'],image_path=r['image_path'],split='test',input=item,width=1024,height=1024,mode='RGB'))
    value=dict(schema=SCHEMA,frozen=True,official=meta,dataset_root=dataset_root.relative_to(ROOT).as_posix(),
        source=source_lock(),model=model_contract(),records=rows,denominator=2000,B='B01',seed=0,native_steps=46,
        normalization_refitted=False,teachers_used=False,training_updates=0,scores_computed=False,created_utc=now())
    output=project(output); need(not output.exists(),'Exclusive new manifest, no overwrite'); output.parent.mkdir(parents=True,exist_ok=True)
    return save_new(output,value)


def load_manifest(ref):
    m=read(ref)
    need(m['schema']==SCHEMA and m['frozen'] is True and m['source']==source_lock()
        and m['denominator']==2000 and m['B']=='B01' and m['seed']==0 and m['native_steps']==46
        and m['normalization_refitted'] is m['teachers_used'] is m['scores_computed'] is False
        and m['training_updates']==0,'Exact reviewed frozen formal test-only contract')
    rows=parse_test(checked(m['official']['test.csv']).read_bytes())
    need(len(m['records'])==2000 and all(r['split']=='test' and r['id']==c['id'] and r['image_path']==c['image_path'] for r,c in zip(m['records'],rows)), 'All actual test mappings, no old IDs')
    for ref0 in m['model'].values():
        if isinstance(ref0,dict) and 'path' in ref0: checked(ref0)
    for ref0 in m['model']['E_weights'].values(): checked(ref0)
    for ref0 in m['model']['crop_weights']: checked(ref0)
    for ref0 in m['model']['LP_source']: checked(ref0)
    return m


def select_rows(manifest,start,count):
    need(type(start) is int and type(count) is int and start>=0 and count>0 and start+count<=2000,'Explicit zero-based bounded contiguous test slice')
    return manifest['records'][start:start+count]


def open_stage(output,kind,manifest_ref,manifest,rows,resume=False,upstream=None,configuration=None):
    out=project(output); contract=dict(schema='formal071_stage_contract_v1',kind=kind,manifest=manifest_ref,
        source=manifest['source'],ids=[r['id'] for r in rows],upstream=upstream or {},configuration=configuration or {},split='test',training_updates=0)
    if out.exists():
        need(resume and out.is_dir(),'Existing stage requires explicit --resume')
        need(read(bind(out/'stage.json'))==contract,'Resume exact source/manifest/IDs/upstream only')
    else:
        need(not resume,'Resume requires original stage directory')
        out.mkdir(parents=True,exist_ok=False); save_new(out/'stage.json',contract); (out/'items').mkdir()
    return out


def prior(out,row):
    folder=project(out/'items'/safe_id(row['id']))
    if not folder.exists(): return None
    need((folder/'record.json').is_file(),'Incomplete prior item preserved; use a separate explicit output attempt')
    record=read(bind(folder/'record.json'))
    need(record['id']==row['id'] and record['input']==row['input'] and record['split']=='test'
        and record['status'] in ('completed','failed'),'Exact prior own-input status')
    for artifact in record.get('artifacts',{}).values(): checked(artifact)
    for key in ('crop_record','E_record'):
        if key in record:
            upstream=read(record[key])
            need(upstream['id']==row['id'] and upstream['input']==row['input']
                and upstream['split']=='test' and upstream['status']=='completed','Resume exact successful own upstream record')
    return record


def item_folder(out,row):
    folder=project(out/'items'/safe_id(row['id'])); folder.mkdir(exist_ok=False); return folder


def write_record(folder,row,status,artifacts=None,**fields):
    return save_new(folder/'record.json',dict(id=row['id'],input=row['input'],split='test',status=status,
        artifacts=artifacts or {},finished_utc=now(),**fields))


def upstream_record(root,kind,manifest_ref,row):
    root=project(root); contract=read(bind(root/'stage.json'))
    need(contract['kind']==kind and contract['manifest']==manifest_ref and contract['source']==source_lock()
        and row['id'] in contract['ids'],'Exact own upstream stage/manifest/source/ID')
    record=prior(root,row)
    need(record is not None and record['status']=='completed','Own upstream item is not completed')
    return record


def summary(out,records,**fields):
    name=next('summary_'+str(i).zfill(4)+'.json' for i in range(1,10000) if not (out/('summary_'+str(i).zfill(4)+'.json')).exists())
    return save_new(out/name,dict(schema='formal071_stage_summary_v1',created_utc=now(),
        completed=sum(r['status']=='completed' for r in records),failed=sum(r['status']=='failed' for r in records),
        attempted=len(records),training_updates=0,records=records,automatic_followup=False,**fields))
