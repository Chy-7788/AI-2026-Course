"""Read-only diagnosis of checkpoint-150 training and paired evaluation. No API or GPU."""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import read_json,write_json,require,resolve
from ppo_tools.trajectory_reward import token_f1


def rows(p):
    return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]


def main():
    run=ROOT/'runs/5090-full5453-fast-nf4-seed42-001'
    evaluation=ROOT/'runs/ppo150-validation64-v1'
    plan=read_json(run/'run.json')
    metrics=rows(run/'metrics.jsonl')[:150]
    rewards=rows(run/'answer_bridge.jsonl')[:600]
    rollouts=rows(run/'rollouts.jsonl')[:600]
    require([r['step'] for r in metrics]==list(range(1,151)),'Missing successful updates.')
    require(len(rewards)==len(rollouts)==600,'Missing incorporated sample logs.')
    aligned=all(r['step']==i//4+1 and r['critique']==rewards[i]['critique']
                and abs(r['reward']-rewards[i]['total'])<1e-5 for i,r in enumerate(rollouts))
    states={r['question_id']:r for r in read_json(resolve(plan['reward']['states']))}
    groups={};reward_checks=[]
    for r in rewards:
        state=states[r['question_id']]
        initial=token_f1(state['candidate_answer'],state['gold_answers'])
        if r.get('invalid_critique'):
            label='invalid'
        else:
            final=r['components']['final_correctness']
            label=('good_' if r['stop_action'] else 'bad_')+('initial_correct' if initial>=.999 else 'initial_wrong')
            if not r['stop_action']:
                label+='_'+('damaged' if initial>=.999 and final<.999 else 'improved' if final>initial else 'no_gain')
            expected=sum(r['weights'][k]*v for k,v in r['components'].items() if r['enabled'][k])
            expected+=r.get('rm_weight',0)*r.get('rm_delta',0)
            reward_checks.append(abs(expected-r['total'])<1e-6)
        groups.setdefault(label,[]).append(r['total'])
    bands=[]
    for begin,end in [(0,50),(50,100),(100,150)]:
        data=metrics[begin:end]
        band={'steps':[begin+1,end]}
        for key in ['reward_mean','objective/kl','ppo/loss/total','ppo/loss/policy','ppo/loss/value',
                    'ppo/policy/clipfrac','ppo/policy/approxkl','ppo/val/var_explained',
                    'at_generation_limit_fraction','end_to_end_update_seconds']:
            values=[r[key] for r in data if isinstance(r.get(key),(int,float))]
            if values:band[key]={'mean':statistics.mean(values),'min':min(values),'max':max(values)}
        bands.append(band)
    val={r['question_id']:r for r in read_json(ROOT/'data/validation_compare64/states.json')}
    answers=rows(evaluation/'answers.jsonl')
    index={(r['variant'],r['question_id']):r for r in answers}
    require(len(index)==len(answers)==128,'Incomplete or duplicate paired results.')
    cases=[]
    for sid,state in val.items():
        left,right=index[('sft',sid)],index[('ppo150',sid)]
        if left['final_em']!=right['final_em'] or right['initial_em'] and not right['final_em']:
            cases.append({'question_id':sid,'question':state.get('question'), 'gold_answers':state['gold_answers'],
                'initial_answer':state['candidate_answer'],'initial_correct':right['initial_em'],
                'sft':{k:left[k] for k in ['critique','final_answer','final_em','revised_answer']},
                'ppo150':{k:right[k] for k in ['critique','final_answer','final_em','revised_answer']},
                'retrieved_evidence':state['answer_prompt'],'gold_rationale':state['gold_rationale']})
    report={'checkpoint_step':150,'incorporated_samples':600,
        'unique_training_questions':len({r['question_id'] for r in rewards}),
        'reward_rollout_order_matches':aligned,'reward_arithmetic_matches':all(reward_checks),
        'reward_config':{k:plan['reward'][k] for k in ['weights','enabled','rm_weight','rm_device']},
        'training_groups':{k:{'n':len(v),'mean_reward':statistics.mean(v),'min_reward':min(v),'max_reward':max(v)} for k,v in groups.items()},
        'training_bands':bands,'paired_difference_cases':cases,
        'note':'Training reward groups use the existing F1 correctness proxy. Validation cases use exact match. No new model calls.'}
    destination=ROOT/'artifacts/ppo150-diagnosis.json'
    write_json(destination,report)
    brief=dict(report)
    brief['paired_difference_cases']=[{k:v for k,v in c.items() if k not in ['retrieved_evidence','gold_rationale']} for c in cases]
    for c in brief['paired_difference_cases']:
        for variant in ['sft','ppo150']:
            c[variant]={k:v for k,v in c[variant].items() if k!='revised_answer'}
    print(json.dumps(brief,ensure_ascii=False,indent=2))
    print('Full evidence and answers saved to:',destination)


if __name__=='__main__':main()
