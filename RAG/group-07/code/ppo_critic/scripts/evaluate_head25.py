"""User-operated paired value-head initialization answer evaluation. Does not train or change weights."""
import threading
import urllib.request
import urllib.error
import argparse
import contextlib
import copy
import gc
import getpass
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ppo_tools.common import read_json,write_json,sha256,require,object_hash
from ppo_tools.trajectory_reward import token_f1,split_answer
from ppo_tools.answer_bridge import revision_messages
import ppo_tools.validation_compare as vc

OUT=ROOT/'runs/head25-validation64-v1'
JOB=ROOT/'artifacts/jobs/head25-validation64-v1'
SOURCE=ROOT/'runs/value-head150-online25-control-v1'
WARMED=ROOT/'runs/value-head150-online25-warmed-v1'
VARIANTS=('sft','control25','warmed25')
CHECKPOINTS={'control25':SOURCE/'checkpoint','warmed25':WARMED/'checkpoint'}


def configure_helpers():
    original_critic,original_answers=vc.analyze_critics,vc.analyze_answers
    vc.EVAL_DIR=OUT;vc.VARIANTS=VARIANTS;vc.CHECKPOINTS=CHECKPOINTS
    vc.analyze_critics=lambda directory=OUT:original_critic(directory)
    def answers(directory=OUT):
        report=original_answers(directory)
        if report['complete']:
            data=vc.jsonlines(directory/'answers.jsonl')
            index={(r['variant'],r['question_id']):r for r in data}
            require(len(index)==len(data),'Duplicate answer results.')
            _,states=vc.verify_data()
            delta=[int(index[('warmed25',q)]['final_em'])-int(index[('control25',q)]['final_em']) for q in states]
            rng=random.Random(20261030)
            boots=sorted(sum(rng.choice(delta) for _ in delta)/len(delta) for _ in range(5000))
            report['primary_comparison']={'paired_questions':len(delta),'em_delta_warmed_minus_control':sum(delta)/len(delta),
                'paired_wins':delta.count(1),'paired_losses':delta.count(-1),'paired_bootstrap_95_percent':[boots[125],boots[4874]],
                'note':'Exploratory repeatedly-used development subset; not final-test evidence.'}
            write_json(directory/'answer_report.json',report)
        return report
    vc.analyze_answers=answers


def verify_sources():
    prompts,_=vc.verify_data()
    source=read_json(SOURCE/'run.json');other=read_json(WARMED/'run.json')
    audit=read_json(ROOT/'artifacts/value-head150-online25-v1/manifest.json')
    for path,digest in audit['source_sha256'].items():
        require(sha256(Path(path))==digest,'Online comparison source changed: '+path)
    ignored={'adapter_name_or_path','output_dir','logging_dir'}
    require({k:v for k,v in source['training'].items() if k not in ignored}==
            {k:v for k,v in other['training'].items() if k not in ignored},'Training settings differ.')
    require(source['reward']==other['reward'] and source['policy_identity']==other['policy_identity'],'Reward/base mismatch.')
    orders=[]
    for run in [SOURCE,WARMED]:
        require(read_json(run/'status.json')['training_completed'] is True,'Training arm incomplete.')
        require(read_json(run/'paired_coverage.json')['complete'] is True,'Coverage audit missing.')
        require([r['step'] for r in vc.jsonlines(run/'metrics.jsonl')]==list(range(1,26)),'Expected 25 updates.')
        orders.append([r['question_id'] for r in vc.jsonlines(run/'answer_bridge.jsonl')])
    require(orders[0]==orders[1] and len(orders[0])==100,'Question sequence mismatch.')
    from ppo_tools.contracts import fingerprint_model
    require(fingerprint_model(source['training']['model_name_or_path'])==source['policy_identity'],'SFT base changed.')
    import torch
    from safetensors.torch import load_file
    hashes={}
    for variant,checkpoint in CHECKPOINTS.items():
        config=read_json(checkpoint/'adapter_config.json')
        require(Path(config['base_model_name_or_path']).resolve()==Path(source['training']['model_name_or_path']).resolve(),'Adapter/base mismatch.')
        hashes[variant]={name:sha256(checkpoint/name) for name in ['adapter_config.json','adapter_model.safetensors','value_head.safetensors']}
        for name in ['adapter_model.safetensors','value_head.safetensors']:
            tensors=load_file(str(checkpoint/name))
            require(bool(tensors) and all(torch.isfinite(t).all().item() for t in tensors.values()),'Invalid checkpoint tensors.')
    identity={'source_run_sha256':{str(p):sha256(p/'run.json') for p in [SOURCE,WARMED]},'checkpoint_hashes':hashes,
        'data_manifest_sha256':sha256(vc.DATA_DIR/'manifest.json'),'policy_identity':source['policy_identity'],
        'variants':list(VARIANTS),'paired_training_questions':100,
        'generation':{'do_sample':False,'max_new_tokens':256,'precision':'NF4 base / FP32 LoRA'},
        'answer_generation':{'initial_cap':2048,'length_retry_cap':4096,'max_attempts':224},
        'purpose':'primary comparison warmed25 vs control25; single-revision development evaluation, not final test'}
    return prompts,source,identity


def generate_critics(prompts,source,identity):
    import torch
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_model,load_tokenizer
    from llamafactory.data import get_template_and_fix_tokenizer
    from ppo_tools.worker import register_native_template
    require(not OUT.exists(),'Evaluation directory exists; inspect it before rerunning.')
    OUT.mkdir();write_json(OUT/'manifest.json',identity)
    register_native_template()
    cfg=copy.deepcopy(source['training'])
    cfg.update(adapter_name_or_path=str(CHECKPOINTS['control25']),create_new_adapter=False,
               output_dir=str(OUT/'unused'),logging_dir=str(OUT/'unused_logs'),report_to=[])
    ma,da,_,fa,_=get_train_args(cfg)
    tokenizer=load_tokenizer(ma)['tokenizer'];get_template_and_fix_tokenizer(tokenizer,da)
    model=load_model(tokenizer,ma,fa,is_trainable=True,add_valuehead=False)
    require(model.is_loaded_in_4bit,'NF4 was not loaded.')
    for name,p in model.named_parameters():
        if 'lora_' in name:p.data=p.data.float()
    tokens=[]
    for r in prompts:
        ids=tokenizer.apply_chat_template([{'role':'system','content':r['system']},
            {'role':'user','content':r['instruction']}],tokenize=True,add_generation_prompt=True)
        require(len(ids)+256<=4096,'Input exceeds context budget; no truncation allowed.')
        tokens.append(ids)
    eos=list(set([tokenizer.eos_token_id]+tokenizer.additional_special_tokens_ids))
    count=0
    for variant in VARIANTS:
        if variant!='sft':
            expected=load_file(str(CHECKPOINTS[variant]/'adapter_model.safetensors'))
            set_peft_model_state_dict(model,expected,adapter_name='default')
            actual=get_peft_model_state_dict(model,adapter_name='default')
            require(set(actual)==set(expected) and all(torch.equal(t.float(),actual[k].detach().cpu().float())
                for k,t in expected.items()),'LoRA tensor reload mismatch.')
            write_json(OUT/(variant+'_loading.json'),{'exact_tensor_match':True,'tensors':len(expected)})
        model.set_adapter('default');model.eval()
        context=model.disable_adapter() if variant=='sft' else contextlib.nullcontext()
        with context,torch.inference_mode():
            for row,ids in zip(prompts,tokens):
                q=torch.tensor([ids],device='cuda');torch.cuda.synchronize();t=time.monotonic()
                output=model.generate(input_ids=q,attention_mask=torch.ones_like(q),do_sample=False,
                    temperature=None,top_p=None,top_k=None,max_new_tokens=256,use_cache=True,
                    eos_token_id=eos,pad_token_id=tokenizer.pad_token_id)
                torch.cuda.synchronize();response=output[0,len(ids):].tolist()
                vc.append(OUT/'critiques.jsonl',{'variant':variant,'question_id':row['question_id'],
                    'critique':tokenizer.decode(response,skip_special_tokens=True).strip(),
                    'response_tokens':len(response),'generation_seconds':time.monotonic()-t,
                    'hit_token_limit':len(response)>=256 and response[-1] not in eos})
                count+=1;write_json(JOB/'status.json',{'status':'generating_critics','completed':count,'total':len(prompts)*len(VARIANTS)})
                print(f'Critic comparison: {count}/{len(prompts)*len(VARIANTS)} ({variant})',flush=True)
    del model
    gc.collect();torch.cuda.empty_cache()
    report=vc.analyze_critics()
    require(report['complete'],'Incomplete critic generation.')
    print(json.dumps(report,indent=2),flush=True)


class QwenRevision:
    def __init__(self, spec, journal_path=None):
        self.spec, self.calls, self.retry_calls = spec, 0, 0
        self.journal_path = Path(journal_path) if journal_path else None
        self.lock = threading.RLock()

    def _record(self, event):
        if self.journal_path:
            with self.lock, self.journal_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'attempt': self.calls, **event}) + '\n')

    def __call__(self, messages):
        require(self.calls < self.spec['max_qwen_calls'], 'Qwen smoke call budget exhausted.')
        token = os.environ.get(self.spec['qwen_token_env'])
        require(bool(token), 'Qwen API key environment variable is missing.')
        payload = {'model': self.spec['qwen_model'], 'messages': messages, 'temperature': 0,
                   'max_tokens': self.spec.get('qwen_max_tokens', 512), 'stream': False}
        for retry in range(self.spec.get('transport_retry_limit', 0) + 1):
            with self.lock:
                require(self.calls < self.spec['max_qwen_calls'], 'Qwen request budget exhausted.')
                if retry:
                    require(self.retry_calls < self.spec.get('max_retry_attempts_total', 0), 'Qwen retry budget exhausted.')
                    self.retry_calls += 1
                self.calls += 1
                attempt = self.calls
            self._record({'attempt':attempt,'event':'request_started','retry':retry,'max_tokens':payload['max_tokens']})
            request = urllib.request.Request(self.spec['qwen_url'], data=json.dumps(payload).encode(), method='POST',
                                             headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token})
            try:
                with urllib.request.urlopen(request, timeout=self.spec.get('qwen_timeout_seconds', 120)) as response:
                    data = json.load(response)
                    choice = data['choices'][0]
                if choice.get('finish_reason') == 'length':
                    cap = self.spec.get('length_retry_max_tokens', payload['max_tokens'])
                    if (cap > payload['max_tokens'] and retry < self.spec.get('transport_retry_limit', 0)
                            and self.retry_calls < self.spec.get('max_retry_attempts_total', 0)):
                        self._record({'attempt':attempt, 'event':'truncated_retry', 'finish_reason':'length',
                                      'max_tokens':payload['max_tokens'], 'retry_max_tokens':cap})
                        print(f'Qwen truncated at {payload["max_tokens"]}; retry complete answer with cap {cap}.', flush=True)
                        payload['max_tokens'] = cap
                        continue
                break
            except Exception as exc:
                code = getattr(exc, 'code', None)
                status = f', HTTP {code}' if type(code) is int else ''
                self._record({'attempt':attempt,'event':'request_failed','error_type':type(exc).__name__,
                              'http_status':code if type(code) is int else None})
                transient = (isinstance(exc, urllib.error.HTTPError) and code in (429,500,502,503,504)) or (
                    not isinstance(exc, urllib.error.HTTPError) and isinstance(exc,(TimeoutError,urllib.error.URLError)))
                if transient and retry < self.spec.get('transport_retry_limit',0) and self.retry_calls < self.spec.get('max_retry_attempts_total',0) and self.calls < self.spec['max_qwen_calls']:
                    print(f'Qwen transient error ({type(exc).__name__}{status}); bounded retry {retry+1}.',flush=True)
                    time.sleep(5 * (retry+1))
                    continue
                raise RuntimeError(f'Qwen revision failed ({type(exc).__name__}{status}); no replacement reward.') from None
        reason = choice.get('finish_reason')
        # Report allowlisted response metadata, never credentials, prompts or response headers.
        safe_reason = reason if reason in ('stop', 'length', 'eos', 'tool_calls', 'content_filter', None) else 'other'
        completion = (data.get('usage') or {}).get('completion_tokens')
        completion = completion if type(completion) is int else None
        self._record({'attempt':attempt,'event':'response_received','finish_reason':safe_reason,'completion_tokens':completion})
        require(reason == 'stop', f'Qwen response did not finish normally: finish_reason={safe_reason!r}, '
                f'completion_tokens={completion}, max_tokens={payload["max_tokens"]}, attempt={attempt}; '
                'refusing partial reward.')
        return choice['message']['content']


def answer_stage():
    import fcntl
    lock=(OUT/'answers.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    _,states=vc.verify_data()
    require(vc.analyze_critics()['complete'],'All three critics must finish first.')
    critiques=vc.jsonlines(OUT/'critiques.jsonl')
    spec={'qwen_model':'Qwen/Qwen2.5-7B-Instruct','qwen_url':'https://api.siliconflow.cn/v1/chat/completions',
          'qwen_token_env':'SILICONFLOW_API_KEY','qwen_max_tokens':2048,'length_retry_max_tokens':4096,'transport_retry_limit':2,'max_retry_attempts_total':32,'qwen_timeout_seconds':300,'max_qwen_calls':224}
    identity={'critiques_sha256':sha256(OUT/'critiques.jsonl'),'spec':spec,'temperature':0,
              'scope':'single_revision_development_validation'}
    manifest=OUT/'answer_manifest.json'
    if manifest.exists():require(read_json(manifest)==identity,'Answer-stage inputs changed.')
    else:write_json(manifest,identity)
    rows=vc.jsonlines(OUT/'answers.jsonl')
    done={(r['variant'],r['question_id']) for r in rows}
    require(len(done)==len(rows),'Duplicate answer-stage records.')
    allowed={(r['variant'],r['question_id']) for r in critiques}
    require(done<=allowed,'Unknown answer-stage records.')
    client=QwenRevision(spec,OUT/'qwen_requests.jsonl')
    requests=[r for r in vc.jsonlines(OUT/'qwen_requests.jsonl') if r['event']=='request_started']
    client.calls=len(requests)
    client.retry_calls=sum(r.get('retry',0)>0 for r in requests)
    cache=OUT/'qwen_cache';cache.mkdir(exist_ok=True)
    # Interleave models within each question to limit time-of-service confounding.
    order={sid:i for i,sid in enumerate(states)}
    critiques.sort(key=lambda r:(order[r['question_id']],r['variant']))
    started=time.monotonic()
    for r in critiques:
        key=(r['variant'],r['question_id'])
        if key in done:continue
        s=states[r['question_id']];a=vc.action(r['critique']);cached=False;seconds=0.0;digest=None
        final=s['candidate_answer'];revised=s['previous_answer']
        if a=='bad':
            messages=revision_messages(s,r['critique'])
            digest=object_hash({'messages':messages,'spec':spec,'temperature':0})
            entry=cache/(digest+'.json')
            if not entry.exists():
                old=ROOT/'runs/ppo150-validation64-v1'
                if (old/'answer_manifest.json').exists():
                    oldspec=read_json(old/'answer_manifest.json')['spec']
                    require({k:v for k,v in oldspec.items() if k!='max_qwen_calls'}==
                            {k:v for k,v in spec.items() if k!='max_qwen_calls'},'Old cache settings differ; inspect before reuse.')
                    oldkey=object_hash({'messages':messages,'spec':oldspec,'temperature':0})
                    oldfile=old/'qwen_cache'/(oldkey+'.json')
                    if oldfile.exists():
                        saved=read_json(oldfile)
                        require(saved['request_sha256']==oldkey and isinstance(saved['answer'],str) and saved['answer'].strip(),'Invalid prior cache.')
                        write_json(entry,{'request_sha256':digest,'answer':saved['answer'],'request_seconds':saved['request_seconds']})
                        vc.append(OUT/'prior_cache_reuse.jsonl',{'old_file':str(oldfile),'sha256':sha256(oldfile),'new_request_sha256':digest})
            if entry.exists():
                saved=read_json(entry);require(saved['request_sha256']==digest,'Cache identity mismatch.')
                revised=saved['answer'];seconds=saved['request_seconds'];cached=True
            else:
                require(client.calls<spec['max_qwen_calls'],'Evaluation API attempt budget exhausted.')
                vc.append(OUT/'qwen_attempts.jsonl',{'attempt':client.calls+1,'request_sha256':digest,
                    'variant':r['variant'],'question_id':r['question_id']})
                t=time.monotonic();revised=client(messages);seconds=time.monotonic()-t
                require(isinstance(revised,str) and bool(revised.strip()),'Qwen returned an empty answer.')
                write_json(entry,{'request_sha256':digest,'answer':revised,'request_seconds':seconds})
            require(isinstance(revised,str) and bool(revised.strip()),'Cached Qwen answer is empty.')
            _,final=split_answer(revised)
        result={'variant':r['variant'],'question_id':r['question_id'],'action':a,'critique':r['critique'],
            'initial_em':vc.exact_match(s['candidate_answer'],s['gold_answers']),
            'final_em':vc.exact_match(final,s['gold_answers']),
            'initial_f1':token_f1(s['candidate_answer'],s['gold_answers']),
            'final_f1':token_f1(final,s['gold_answers']),'final_answer':final,'revised_answer':revised,
            'cache_hit':cached,'request_sha256':digest,'qwen_request_seconds':seconds,
            'answer_parse_missing':a=='bad' and not final,'qwen_attempts_total':client.calls}
        vc.append(OUT/'answers.jsonl',result);done.add(key)
        write_json(OUT/'answer_status.json',{'status':'running','completed':len(done),'total':len(critiques),
            'api_attempts':client.calls,'max_api_attempts':224,'elapsed_seconds_this_process':time.monotonic()-started})
        print(f'Answer comparison: {len(done)}/{len(critiques)}; API attempts: {client.calls}/224',flush=True)
    report=vc.analyze_answers()
    write_json(OUT/'answer_status.json',{'status':'completed','completed':len(done),'total':len(critiques),
        'api_attempts':client.calls,'elapsed_seconds_this_process':time.monotonic()-started})
    print(json.dumps(report,indent=2),flush=True)
    require(report['complete'],'Incomplete answer comparison.')
    write_json(JOB/'status.json',{'status':'completed','report':str(OUT/'answer_report.json')})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');parser.add_argument('--report',action='store_true')
    args=parser.parse_args();configure_helpers()
    if args.report:
        print((OUT/'answer_report.json').read_text());return
    if args.worker:
        prompts,source,identity=verify_sources()
        require(identity==read_json(JOB/'source_manifest.json'),'Sources changed after launch.')
        generate_critics(prompts,source,identity)
        answer_stage();return
    require(not JOB.exists() and not OUT.exists(),'Evaluation already exists; do not launch twice.')
    print('Checking completed control/warmed checkpoints, matched training data and frozen validation questions...',flush=True)
    _,_,identity=verify_sources()
    require(sys.stdin.isatty(),'Use an interactive terminal for hidden key entry.')
    key=getpass.getpass('SiliconFlow API Key (hidden; not saved): ').strip();require(bool(key),'Empty API key.')
    JOB.mkdir(parents=True,exist_ok=False);write_json(JOB/'source_manifest.json',identity)
    env={**os.environ,'SILICONFLOW_API_KEY':key,'OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','TOKENIZERS_PARALLELISM':'false'}
    log=JOB/'console.log'
    with log.open('x') as f:
        child=subprocess.Popen([sys.executable,'-u',__file__,'--worker'],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    result={'status':'started','pid':child.pid,'variants':list(VARIANTS),'questions':64,
        'max_new_qwen_attempts':224,'run_dir':str(OUT),'log':str(log)}
    write_json(JOB/'job.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        if '--worker' in sys.argv and JOB.exists():
            write_json(JOB/'status.json',{'status':'failed','error_type':type(exc).__name__,'error':str(exc)})
        raise
