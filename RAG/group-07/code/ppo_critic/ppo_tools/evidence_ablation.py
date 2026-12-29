"""Guard the single-factor evidence ablation against accidental changes."""
from pathlib import Path
from .common import ROOT,read_json,require,sha256
from .launch import build_plan,validate_plan,load_yaml


def pair_plans(validate_weights=False):
    spec=read_json(ROOT/'configs/evidence_ablation_v1/plan.json')
    require(sha256(ROOT/'artifacts/evidence-audit-v1/summary.json')==spec['audit_sha256'],'Evidence audit changed.')
    for name,digest in spec['files'].items():require(sha256(ROOT/name)==digest,'Ablation configuration changed.')
    require([r['name'] for r in spec['runs']]==['control','no_evidence'],'Unexpected ablation variants.')
    plans=[build_plan(r['experiment'],'train',r['run_dir']) for r in spec['runs']]
    left,right=plans
    skip={'output_dir','logging_dir'}
    require({k:v for k,v in left['training'].items() if k not in skip}==
            {k:v for k,v in right['training'].items() if k not in skip},'Training settings are not matched.')
    for p in plans:
        cfg=p['training']
        require(cfg['create_new_adapter'] and not p.get('continuation') and not cfg.get('adapter_name_or_path'),
                'Both ablation runs must start from fresh PPO adapters, not a prior PPO checkpoint.')
        require(cfg['max_steps']==20 and cfg['max_samples']==256 and cfg['seed']==42,'Unexpected bounded ablation budget.')
        require(not Path(p['run_dir']).exists(),'An ablation run already exists; do not overwrite or silently repeat it.')
    rewards=[load_yaml(p['reward_config']) for p in plans]
    require(rewards[0]['enabled']['evidence_support'] is True and rewards[1]['enabled']['evidence_support'] is False,
            'Wrong evidence switch.')
    for key in rewards[0]:
        if key=='reward_id':continue
        if key=='enabled':
            require({k:v for k,v in rewards[0][key].items() if k!='evidence_support'}==
                    {k:v for k,v in rewards[1][key].items() if k!='evidence_support'},'Other reward switches changed.')
        else:require(rewards[0][key]==rewards[1][key],f'Other reward setting changed: {key}')
    require(set(rewards[0])==set(rewards[1]),'Reward keys differ.')
    if validate_weights:plans=[validate_plan(p) for p in plans]
    return spec,plans
