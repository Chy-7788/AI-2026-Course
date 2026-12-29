"""Paired development diagnostics, separate from PPO rewards and final test scores."""
import json
from pathlib import Path
from .common import ROOT, read_json, write_json, require, sha256
from .trajectory_reward import token_f1, normalize, split_answer

VARIANTS=('sft','ppo15','ppo20')
EVAL_DIR=ROOT/'runs/validation-compare64-v1'
DATA_DIR=ROOT/'data/validation_compare64'
CHECKPOINTS={
    'ppo15':ROOT/'runs/5090-pilot-v2-full-seed42-001/checkpoint/checkpoint-15',
    'ppo20':ROOT/'runs/5090-pilot-v2-full-seed42-from15-001/checkpoint'}


def jsonlines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines()] if Path(path).exists() else []


def append(path,row):
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush()


def verify_data():
    from .data import verify_prepared
    prepared=ROOT/'data/ppo_protocol_v2'
    parent=verify_prepared(prepared,formal=True)
    m=read_json(DATA_DIR/'manifest.json')
    require(m['prepared_manifest_sha256']==sha256(prepared/'manifest.json') and
            m['protocol_sha256']==parent['protocol_sha256'],'Development protocol changed.')
    for name,digest in m['files'].items():require(sha256(DATA_DIR/name)==digest,'Development files changed.')
    rows=read_json(DATA_DIR/'prompts.json');states=read_json(DATA_DIR/'states.json')
    original={r['question_id']:r for r in read_json(prepared/'validation.json')}
    ids=[r['question_id'] for r in rows]
    require(ids==m['question_ids']==[r['question_id'] for r in states] and len(set(ids))==m['count']==64,'Development IDs changed.')
    require(all(r==original[r['question_id']] for r in rows),'Generation prompts must match original validation inputs exactly.')
    return rows,{r['question_id']:r for r in states}


def action(text):
    text=text.strip()
    if text=='[Good]':return 'good'
    if text.startswith('[Bad]') and text[5:].strip() and text.count('[Bad]')==1 and '[Good]' not in text:return 'bad'
    return 'invalid'


def exact_match(answer,refs):
    return bool(normalize(answer)) and any(normalize(answer)==normalize(r) for r in refs)


def correct_proxy(answer,refs):
    return exact_match(answer,refs) or token_f1(answer,refs)>=.999


def analyze_critics(directory=EVAL_DIR):
    prompts,states=verify_data()
    generated=jsonlines(directory/'critiques.jsonl')
    seen=set()
    for r in generated:
        key=(r['variant'],r['question_id'])
        require(key not in seen and r['variant'] in VARIANTS and r['question_id'] in states,'Invalid/duplicate generation record.')
        seen.add(key)
    report={'purpose':'development_validation','questions':len(prompts),'generated':len(generated),
            'complete':len(generated)==len(prompts)*len(VARIANTS),'variants':{}}
    for v in VARIANTS:
        rows=[r for r in generated if r['variant']==v]
        tally=dict(evaluated=len(rows),initial_correct=0,initial_incorrect=0,good=0,bad=0,invalid=0,
                   false_stop=0,unnecessary_revision=0,action_matches_answer_correctness=0,truncated=0)
        for r in rows:
            s=states[r['question_id']];correct=correct_proxy(s['candidate_answer'],s['gold_answers'])
            a=action(r['critique']);tally[a]+=1
            tally['initial_correct' if correct else 'initial_incorrect']+=1
            tally['false_stop']+=int(a=='good' and not correct)
            tally['unnecessary_revision']+=int(a=='bad' and correct)
            tally['action_matches_answer_correctness']+=int(a==('good' if correct else 'bad'))
            tally['truncated']+=int(r.get('hit_token_limit',False))
        tally['false_stop_over_incorrect']=tally['false_stop']/tally['initial_incorrect'] if tally['initial_incorrect'] else None
        tally['false_stop_among_good']=tally['false_stop']/tally['good'] if tally['good'] else None
        report['variants'][v]=tally
    by={(r['variant'],r['question_id']):r for r in generated}
    report['paired_action_changes']={v:sum(action(by[(v,sid)]['critique'])!=action(by[('sft',sid)]['critique'])
        for sid in states if (v,sid) in by and ('sft',sid) in by) for v in VARIANTS[1:]}
    report['note']='Answer correctness proxy only: correct final answers can still have flawed reasoning. No revised-answer Accuracy until Qwen stage completes.'
    write_json(directory/'critic_report.json',report)
    return report


def analyze_answers(directory=EVAL_DIR):
    _,states=verify_data()
    rows=jsonlines(directory/'answers.jsonl')
    report={'purpose':'single_revision_development_diagnostic_not_final_RAG_test','variants':{},
            'complete':len(rows)==len(states)*len(VARIANTS)}
    for v in VARIANTS:
        sub=[r for r in rows if r['variant']==v];n=len(sub)
        if not n:continue
        report['variants'][v]={'n':n,'initial_em':sum(r['initial_em'] for r in sub)/n,
            'final_em':sum(r['final_em'] for r in sub)/n,'initial_f1':sum(r['initial_f1'] for r in sub)/n,
            'final_f1':sum(r['final_f1'] for r in sub)/n,
            'corrected':sum(not r['initial_em'] and r['final_em'] for r in sub),
            'damaged':sum(r['initial_em'] and not r['final_em'] for r in sub),
            'revisions':sum(r['action']=='bad' for r in sub),
            'answer_parse_missing':sum(r.get('answer_parse_missing',False) for r in sub),
            'invalid':sum(r['action']=='invalid' for r in sub)}
    # Paired bootstrap uses the same resampled question indices for both models.
    import random
    index={(r['variant'],r['question_id']):r for r in rows}
    comparisons={}
    for v in VARIANTS[1:]:
        ids=[sid for sid in states if (v,sid) in index and ('sft',sid) in index]
        if len(ids)!=len(states):continue
        diff=[int(index[(v,s)]['final_em'])-int(index[('sft',s)]['final_em']) for s in ids]
        rng=random.Random(20261029)
        samples=sorted(sum(rng.choice(diff) for _ in diff)/len(diff) for _ in range(5000))
        comparisons[v]={'em_delta_vs_sft':sum(diff)/len(diff),'paired_bootstrap_95_percent':[samples[125],samples[4874]],
                        'paired_wins':diff.count(1),'paired_losses':diff.count(-1)}
    report['paired_comparisons']=comparisons
    report['note']='64 development questions; exploratory interval, not final test Accuracy. Exact duplicate revisions share one cached Qwen response. Invalid actions retain the initial answer and are reported explicitly.'
    write_json(directory/'answer_report.json',report)
    return report
