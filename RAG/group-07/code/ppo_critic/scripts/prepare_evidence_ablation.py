"""Prepare matched experiments for the citation-overlap reward ablation."""
import copy
import sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import read_json,write_json,sha256,object_hash,require


def main():
    out=ROOT/'configs/evidence_ablation_v1'
    require(not out.exists(),'Preserve existing experiment definitions.')
    audit=ROOT/'artifacts/evidence-audit-v1/summary.json'
    report=read_json(audit)
    require(report['cohorts']['train']['count']==5453 and report['cohorts']['validation']['count']==428,'Audit coverage mismatch.')
    original=yaml.safe_load((ROOT/'configs/pilot_v2/full_seed42.yaml').read_text())
    reward=yaml.safe_load((ROOT/'configs/pilot_v2/reward_full.yaml').read_text())
    out.mkdir()
    entries=[]
    for name,evidence in [('control',True),('no_evidence',False)]:
        r=copy.deepcopy(reward)
        r['enabled']['evidence_support']=evidence
        r['qwen_timeout_seconds']=300
        identity={k:r[k] for k in ['weights','enabled','rm_weight','protocol_sha256','qwen_model','qwen_max_tokens','rm_adapter']}
        r['reward_id']='hua-answer-evidence-ablation-v1-'+object_hash(identity)[:12]
        rp=out/f'reward_{name}.yaml'
        rp.write_text(yaml.safe_dump(r,sort_keys=False),encoding='utf-8')
        exp=copy.deepcopy(original)
        exp['reward_config']=str(rp.relative_to(ROOT)).replace('\\','/')
        ep=out/f'{name}_seed42.yaml'
        ep.write_text(yaml.safe_dump(exp,sort_keys=False),encoding='utf-8')
        entries.append({'name':name,'experiment':str(ep.relative_to(ROOT)).replace('\\','/'),
            'run_dir':f'runs/5090-evidence-ablation-v1-{name}-seed42-001',
            'max_updates':20,'max_qwen_calls':80})
    files={str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in out.glob('*.yaml')}
    write_json(out/'plan.json',{'purpose':'paired citation-overlap reward ablation, not a proven improved reward',
        'audit_sha256':sha256(audit),'files':files,'runs':entries,'seed':42,
        'shared_initialization':'fresh PPO LoRA on identical original merged SFT base',
        'total_max_updates':40,'total_max_qwen_calls':160,
        'stopping_policy':'stop pair if any run fails; no automatic continuation or paid-call retry',
        'comparison':'same frozen 64 development questions after both complete',
        'limitations':['single seed pilot','RM delta may still reflect flawed evidence','no semantic entailment reward added',
                      'not comparable as a strict uninterrupted control to the prior 15+5 run']})
    print('Prepared two fresh matched 20-update runs; only evidence switch differs. No training started.')


if __name__=='__main__':main()
