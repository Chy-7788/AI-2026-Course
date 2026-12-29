"""Offline combined GPU memory check. No API, no saved trained weights, no evaluation claims."""
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from start_fast_full_ppo import prepare, fingerprints, require_idle_gpu, REPORT
    from ppo_tools.common import write_json, read_json, require
    from ppo_tools.launch import build_plan, validate_plan
    from ppo_tools.worker import register_native_template, install_hooks
    from ppo_tools.answer_bridge import CpuAnswerRM
    from llamafactory.train.ppo.trainer import CustomPPOTrainer
    from llamafactory.train.tuner import run_exp
    require_idle_gpu()
    experiment = prepare()
    directory = REPORT.parent
    require(not REPORT.exists(), 'Probe report exists; retain it and inspect before rerunning.')
    directory.mkdir(parents=True, exist_ok=True)
    print('Checking full-data/model fingerprints, then CPU vs GPU RM and combined PPO memory. No API calls.', flush=True)
    plan = validate_plan(build_plan(str(experiment), 'train', str(directory/'unused-run')))
    report = {'status': 'running', 'purpose': 'synthetic_stress_runtime_probe_not_training_or_evaluation',
              'api_calls': 0, 'saved_checkpoints': 0, 'fingerprints': fingerprints()}
    write_json(REPORT, report)
    # CPU reference before policy loading; free it before loading the two GPU models.
    states = read_json(ROOT/plan['reward']['states'])
    pair = states[0]
    answers = [pair['previous_answer'], 'Final Answer: unknown']
    cpu_spec = dict(plan['reward'], rm_device='cpu')
    started = time.monotonic()
    cpu = CpuAnswerRM(cpu_spec)
    cpu_scores = [cpu(pair['answer_prompt'], answer) for answer in answers]
    report['cpu_rm_load_and_two_scores_seconds'] = time.monotonic()-started
    del cpu
    import gc
    gc.collect()
    register_native_template()
    install_hooks(plan, directory)

    def stress(self, resume_from_checkpoint=None):
        scorer = self._answer_bridge.answer_score
        started = time.monotonic()
        gpu_scores = [scorer(pair['answer_prompt'], answer) for answer in answers]
        inputs, labels = scorer.template.encode_oneturn(scorer.tokenizer,
            [{'role': 'user', 'content': pair['answer_prompt']}, {'role': 'assistant', 'content': answers[0]}])
        check_ids = torch.tensor([inputs+labels], dtype=torch.long, device='cuda')
        with torch.inference_mode():
            wrapper_score = float(scorer.model(input_ids=check_ids, attention_mask=torch.ones_like(check_ids),
                                               use_cache=False, return_dict=True)[-1][0, -1].item())
        require(abs(wrapper_score-gpu_scores[0]) < 0.001, 'Backbone-only RM does not match TRL value head.')
        del check_ids
        torch.cuda.synchronize()
        report.update(cpu_scores=cpu_scores, gpu_nf4_scores=gpu_scores,
                      gpu_rm_two_scores_seconds=time.monotonic()-started,
                      rm_pair_order_preserved=(cpu_scores[0]-cpu_scores[1])*(gpu_scores[0]-gpu_scores[1]) > 0,
                      max_abs_score_difference=max(abs(a-b) for a,b in zip(cpu_scores, gpu_scores)))
        report['gpu_backbone_vs_wrapper_difference'] = abs(wrapper_score-gpu_scores[0])
        # Maximum supported RM context, synthetic tokens: tests memory, not quality.
        ids = torch.full((1, 8192), self.tokenizer.encode(' evidence', add_special_tokens=False)[0],
                         dtype=torch.long, device='cuda')
        with torch.inference_mode():
            backbone = scorer.model.pretrained_model.get_base_model().model
            hidden = backbone(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                              return_dict=True).last_hidden_state
            values = scorer.model.v_head(hidden)
            require(torch.isfinite(values).all().item(), 'Nonfinite RM stress values.')
        del ids, hidden, values
        longest = max(self._answer_bridge.states, key=len)
        query = torch.tensor(longest, dtype=torch.long)
        self.model.eval()
        self.tokenizer.padding_side = 'right'
        started = time.monotonic()
        self.get_inputs({'input_ids': query.unsqueeze(0).to(self.current_device),
                         'attention_mask': torch.ones_like(query).unsqueeze(0).to(self.current_device)})
        torch.cuda.synchronize()
        report['longest_prompt_generation_seconds'] = time.monotonic()-started
        # One discarded rollout batch, with all configured PPO epochs at maximum length.
        queries = [query.clone() for _ in range(self.config.batch_size)]
        response = torch.full((plan['training']['max_new_tokens'],),
                             self.tokenizer.encode(' evidence', add_special_tokens=False)[0], dtype=torch.long)
        responses = [response.clone() for _ in queries]
        scores = [torch.tensor(0.0) for _ in queries]
        before = {n: p.detach().cpu().clone() for n,p in self.model.named_parameters() if p.requires_grad and 'lora_' in n}
        self.model.train()
        stats = self.step(queries, responses, scores)
        require(self._optimizer_counter.count == self.config.ppo_epochs * plan['training']['ppo_buffer_size'],
                'Actual optimizer updates differ from configured PPO sample reuse.')
        require(any(not torch.equal(before[n], p.detach().cpu()) for n,p in self.model.named_parameters() if n in before),
                'Diagnostic update did not change LoRA.')
        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.max_memory_reserved()
        report.update(longest_policy_prompt_tokens=len(longest), discarded_rollout_batches=1,
                      discarded_optimizer_updates=self._optimizer_counter.count,
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                      peak_reserved_gib=reserved/1024**3, gpu_total_gib=total/1024**3,
                      free_after_probe_gib=free/1024**3)
        require(total-reserved > 2*1024**3, 'Less than 2 GiB headroom at stress peak; do not start this profile.')
        report['status'] = 'passed'

    CustomPPOTrainer.ppo_train = stress
    CustomPPOTrainer.save_model = lambda *a, **kw: None
    CustomPPOTrainer.save_state = lambda *a, **kw: None
    import llamafactory.train.ppo.workflow as workflow
    workflow.fix_valuehead_checkpoint = lambda *a, **kw: None
    cfg = dict(plan['training'], output_dir=str(directory/'discarded'), report_to=[], plot_loss=False)
    try:
        run_exp(cfg)
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        write_json(REPORT, report)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        from start_fast_full_ppo import REPORT
        from ppo_tools.common import read_json, write_json
        if REPORT.exists():
            previous = read_json(REPORT)
            if previous.get('status') == 'running':
                previous.update(status='failed', error_type=type(exc).__name__, error=str(exc))
                write_json(REPORT, previous)
        raise
