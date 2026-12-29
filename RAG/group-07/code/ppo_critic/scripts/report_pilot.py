"""Report existing pilot diagnostics and export reward components; no model calls."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import read_json, write_json
from ppo_tools.monitor import summarize


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_dir')
    args=parser.parse_args()
    run=ROOT/args.run_dir
    state=read_json(run/'status.json') if (run/'status.json').exists() else {'status':'not_created'}
    report={'run_status':state}
    if (run/'metrics.jsonl').exists(): report['ppo']=summarize(run)
    if (run/'run.json').exists():
        continuation=read_json(run/'run.json').get('continuation')
        if continuation:
            report['continuation']={'kind':continuation['kind'],'source_run':continuation['source_run'],
                'previous_updates':continuation['completed_updates'],
                'cumulative_updates':continuation['completed_updates']+report.get('ppo',{}).get('recorded_updates',0),
                'optimizer_rng_sampler_restored':False}
    rows=[]
    if (run/'answer_bridge.jsonl').exists():
        lines=(run/'answer_bridge.jsonl').read_text(encoding='utf-8').splitlines()
        for i,line in enumerate(lines):
            try: rows.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(lines)-1: raise
                report['incomplete_reward_tail_ignored']=True
    valid=[r for r in rows if not r.get('invalid_critique')]
    stopped=[r for r in valid if r['stop_action']]
    revised=[r for r in valid if r['qwen_called']]
    report['reward']={'rows':len(rows),'valid_rows':len(valid),
        'recorded_qwen_attempts':max((r['qwen_calls_total'] for r in rows),default=0),
        'mean_components':{k:sum(r['components'][k] for r in valid)/len(valid) for k in valid[0]['components']} if valid else {},
        'stops':len(stopped),'incorrect_stop_proxy_count':sum(r['components']['final_correctness']<0.999 for r in stopped),
        'revisions':len(revised),'no_answer_f1_improvement_count':sum(r['components']['f1_improvement']<=0 for r in revised)}
    report['note']='Training diagnostics; stop correctness uses the reward F1 rule. An API failure before logging a reward may add an unrecorded request. Not final test Accuracy or multi-round evaluation.'
    if run.exists():
        write_json(run/'pilot_report.json',report)
        with (run/'reward_components.csv').open('w',encoding='utf-8',newline='') as f:
            fields=['question_id','total','rm_delta','qwen_called','invalid_critique','seconds',
                    'final_correctness','f1_improvement','stop_judgment','evidence_support','revision_penalty']
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            for r in rows:
                item={**r,**r.get('components',{})}
                writer.writerow({k:item.get(k) for k in fields})
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
