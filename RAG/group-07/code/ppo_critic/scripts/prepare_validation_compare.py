"""Freeze a label-independent development subset; no model calls."""
import argparse
import random
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import read_json,write_json,sha256,require
from ppo_tools.data import verify_prepared
from ppo_tools.database import jsonl


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sft-source',required=True)
    p.add_argument('--database',required=True)
    args=p.parse_args()
    prepared=ROOT/'data/ppo_protocol_v2'
    manifest=verify_prepared(prepared,formal=True)
    source=Path(args.sft_source)/'supervision_full/val.jsonl'
    raw=Path(args.database)/'processed_data/val_api.jsonl'
    require(sha256(source)==manifest['source_files']['val.jsonl'],'Validation supervision differs from SFT provenance.')
    original={r['id']:r for r in jsonl(source)}
    database={r['sample_id']:r for r in jsonl(raw)}
    rows=read_json(prepared/'validation.json')
    selected=random.Random(20261029).sample(sorted(rows,key=lambda r:r['question_id']),64)
    splits=read_json(prepared/'splits.json')
    ids={r['question_id'] for r in selected}
    require(ids<=set(splits['validation']) and not ids.intersection(splits['train']+splits['test']), 'Wrong validation split.')
    states=[]
    for row in selected:
        sid=row['question_id']; s=original[sid]; d=database[sid]
        require(row['system']==s['messages'][0]['content'] and row['instruction']==s['messages'][1]['content'], 'Changed critic input.')
        docs='\n\n'.join(f"Document {x['rank']} (Title: {x['title']}):\n{x['text']}" for x in d['ctxs'])
        states.append({'question_id':sid,'split':'validation','question':d['question'],
            'answer_prompt':docs+'\n\nQuestion: '+d['question'],'previous_answer':s['candidate']['raw'],
            'candidate_answer':s['candidate']['answer'],'candidate_rationale':s['candidate']['rationale'],
            'gold_answers':d['answers'],'gold_rationale':d['rationale']})
    out=ROOT/'data/validation_compare64'
    require(not out.exists(),'Frozen validation subset already exists.')
    write_json(out/'prompts.json',selected)
    write_json(out/'states.json',states)
    write_json(out/'manifest.json',{'purpose':'development_validation_not_final_test', 'count':64,'seed':20261029,
        'selection':'uniform sample of sorted 428 validation IDs, independent of labels and predictions',
        'protocol_sha256':manifest['protocol_sha256'],'prepared_manifest_sha256':sha256(prepared/'manifest.json'),
        'supervision_val_sha256':sha256(source),'raw_val_sha256':sha256(raw),
        'files':{n:sha256(out/n) for n in ['prompts.json','states.json']},
        'question_ids':[r['question_id'] for r in selected]})
    print('Frozen 64 development questions. Gold states are separate from generation prompts.')


if __name__=='__main__':main()
