"""Single-GPU worker using the pinned LLaMA-Factory PPO implementation.

All runtime hooks are in this process; the upstream source tree is unmodified.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from .common import ROOT, read_json, write_json, require, finite_scores
from .contracts import request_scores
from .monitor import response_stats, check_metrics


def verify_policy_loading(model, ref_model, directory):
    """Fail before PPO can silently allocate an unquantized or duplicate base."""
    import torch
    from peft import PeftModel
    base = model.pretrained_model
    quantized = [m for m in base.modules() if getattr(getattr(m, 'weight', None), 'quant_state', None) is not None]
    report = {'is_peft_wrapper': isinstance(base, PeftModel),
              'trl_is_peft_model': bool(getattr(model, 'is_peft_model', False)),
              'is_loaded_in_4bit': bool(getattr(base, 'is_loaded_in_4bit', False)),
              'quantized_modules': len(quantized), 'separate_reference': ref_model is not None,
              'cuda_allocated_gib': torch.cuda.memory_allocated()/1024**3}
    write_json(directory / 'policy_loading.json', report)
    require(report['is_peft_wrapper'] and report['trl_is_peft_model'], 'PPO requires a recognized PEFT policy.')
    require(report['is_loaded_in_4bit'] and report['quantized_modules'] > 0,
            'NF4 was not actually loaded; check quantization_method=bnb. Refusing unquantized PPO.')
    require(ref_model is None, 'Expected adapter-disabled SFT reference, not a duplicate model.')


def register_native_template():
    from llamafactory.data.template import Template, TEMPLATES

    class NativeCriticTemplate(Template):
        def fix_jinja_template(self, tokenizer):
            require(bool(tokenizer.chat_template), 'Missing original base chat template; do not infer a replacement.')

        def encode_oneturn(self, tokenizer, messages, system=None, tools=None):
            require(not tools and len(messages) == 2 and messages[0]['role'] == 'user'
                    and messages[1]['role'] == 'assistant', 'Expected one critic question/response.')
            original = [{'role': 'system', 'content': system}, messages[0]]
            prompt = tokenizer.apply_chat_template(original, tokenize=True, add_generation_prompt=True)
            full = tokenizer.apply_chat_template(original + [messages[1]], tokenize=True, add_generation_prompt=False)
            require(full[:len(prompt)] == prompt, 'Tokenizer assistant prefix mismatch.')
            return prompt, full[len(prompt):]

    TEMPLATES['critic_native'] = NativeCriticTemplate(**vars(TEMPLATES['llama3']))


def verify_lengths(config, directory):
    from transformers import AutoTokenizer
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    tokenizer = AutoTokenizer.from_pretrained(config['model_name_or_path'], local_files_only=True)
    require(bool(tokenizer.chat_template), 'Base tokenizer chat_template not available.')
    template = get_template_and_fix_tokenizer(tokenizer, DataArguments(template='critic_native'))
    lengths = []
    for row in read_json(Path(config['dataset_dir']) / 'train.json'):
        prompt, labels = template.encode_oneturn(tokenizer, [{'role': 'user', 'content': row['instruction']},
                                               {'role': 'assistant', 'content': ''}], system=row['system'])
        expected = tokenizer.apply_chat_template([{'role': 'system', 'content': row['system']},
                                                  {'role': 'user', 'content': row['instruction']}],
                                                 tokenize=True, add_generation_prompt=True)
        require(prompt == expected, 'Prompt differs from native SFT formatting.')
        require(len(prompt) + max(len(labels), config['max_new_tokens']) <= config['cutoff_len'],
                f"{row['id']} exceeds the full context budget; no truncation is permitted.")
        lengths.append(len(prompt))
    write_json(directory / 'token_lengths.json', {'rows': len(lengths), 'max_input_tokens': max(lengths),
                                                'max_new_tokens': config['max_new_tokens'],
                                                'cutoff_len': config['cutoff_len'], 'native_template_verified': True})


def install_hooks(plan, directory):
    import torch
    import numpy as np
    import llamafactory.train.ppo.trainer as module
    trainer_cls = module.CustomPPOTrainer
    original_init, original_step = trainer_cls.__init__, trainer_cls.step
    reward_spec, cfg = plan['reward'], plan['training']

    if reward_spec['backend'] == 'answer_bridge':
        def bridge_rewards(self, queries, responses):
            return self._answer_bridge.rewards(queries, responses)
        trainer_cls.get_rewards = bridge_rewards

    if reward_spec['backend'] == 'api':
        def api_rewards(_url, messages):
            return torch.tensor(request_scores(reward_spec, messages), dtype=torch.float32)
        module.get_rewards_from_server = api_rewards

    def checked_init(self, *args, **kwargs):
        verify_policy_loading(kwargs['model'], kwargs.get('ref_model'), directory)
        if plan.get('continuation'):
            from .continuation import verify_loaded_weights
            verify_loaded_weights(kwargs['model'], plan['continuation'], directory)
        original_init(self, *args, **kwargs)
        from .training_controls import check_sampling, OptimizerCounter
        generation = self.generation_config.to_dict()
        check_sampling(generation, plan.get('sampling_contract'))
        write_json(directory / 'generation_config.json', generation)
        self._optimizer_counter = OptimizerCounter(self.optimizer)
        require(self.is_peft_model and self.ref_model is None, 'TRL created an unexpected separate reference.')
        self.model.eval()
        if reward_spec['backend'] == 'answer_bridge':
            from .answer_bridge import AnswerBridge
            self._answer_bridge = AnswerBridge(reward_spec, self.tokenizer, directory)
            self._project_step = 0
            self._project_last_update = time.monotonic()
            self._project_update_seconds = []
            torch.cuda.reset_peak_memory_stats()
            return
        probe_results = []
        for pair in plan['probes']['pairs']:
            messages = [{'role': 'system', 'content': pair['system']}, {'role': 'user', 'content': pair['instruction']}]
            query = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            scores = []
            for field in ('chosen', 'rejected'):
                full = self.tokenizer.apply_chat_template(messages + [{'role': 'assistant', 'content': pair[field]}],
                                                          tokenize=True, add_generation_prompt=False)
                require(full[:len(query)] == query and len(full) <= cfg['cutoff_len'], 'Invalid/overlong RM probe.')
                value = self.get_rewards([torch.tensor(query, device=self.current_device)],
                                         [torch.tensor(full[len(query):], device=self.current_device)])
                scores.append(float(value[0].item()))
            finite_scores(scores, 2)
            probe_results.append({'question_id': pair['question_id'], 'chosen_score': scores[0],
                                  'rejected_score': scores[1], 'margin': scores[0] - scores[1]})
        win_rate = sum(r['margin'] > 0 for r in probe_results) / len(probe_results)
        write_json(directory / 'reward_probe_results.json', {'pairs': probe_results, 'win_rate': win_rate})
        require(win_rate >= plan['monitor']['min_probe_win_rate'] and sum(r['margin'] for r in probe_results) > 0,
                'RM preference probe failed; check score direction/checkpoint quality. No PPO updates were performed.')
        self._project_step = 0
        torch.cuda.reset_peak_memory_stats()

    def monitored_step(self, queries, responses, scores, **kwargs):
        if hasattr(self, '_answer_bridge'):
            self._answer_bridge.resolve_rewards(scores)
        raw_scores = finite_scores([float(s.item()) for s in scores], len(responses))
        torch.cuda.synchronize()
        started = time.monotonic()
        updates_before = self._optimizer_counter.count
        stats = original_step(self, queries, responses, scores, **kwargs)
        torch.cuda.synchronize()
        metrics = {}
        for name, value in stats.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().float().cpu().numpy()
            if isinstance(value, (int, float, np.number, np.ndarray)):
                array = np.asarray(value)
                if array.size == 1:
                    number = float(array.reshape(-1)[0])
                    metrics[name] = number if math.isfinite(number) else None
        texts = self.tokenizer.batch_decode(responses, skip_special_tokens=True)
        self._project_step += 1
        metrics.update(step=self._project_step,
                       rollout_batches=self._project_step,
                       optimizer_updates_this_batch=self._optimizer_counter.count - updates_before,
                       optimizer_updates_this_run=self._optimizer_counter.count,
                       ppo_epochs=cfg['ppo_epochs'],
                       cumulative_step=(plan.get('continuation') or {}).get('completed_updates', 0) + self._project_step,
                       reward_mean=sum(raw_scores) / len(raw_scores),
                       reward_min=min(raw_scores), reward_max=max(raw_scores),
                       optimizer_step_seconds=time.monotonic() - started,
                       mean_response_tokens=sum(len(r) for r in responses) / len(responses),
                       at_generation_limit_fraction=sum(len(r) >= cfg['max_new_tokens'] for r in responses) / len(responses),
                       gpu_peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                       gpu_peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
                       **response_stats(texts))
        if hasattr(self, '_project_last_update'):
            now = time.monotonic()
            elapsed = now-self._project_last_update
            self._project_update_seconds.append(elapsed)
            metrics['end_to_end_update_seconds'] = elapsed
            recent = self._project_update_seconds[-20:]
            remaining = max(0, cfg['max_steps']-self._project_step)
            metrics['remaining_hours_recent_rate'] = remaining*sum(recent)/len(recent)/3600
            if self._project_step % 5 == 0:
                print(f"PPO {self._project_step}/{cfg['max_steps']}; recent {sum(recent)/len(recent):.1f}s/update; "
                      f"estimated remaining {metrics['remaining_hours_recent_rate']:.2f}h (variable, excludes future checkpoints).", flush=True)
            self._project_last_update = now
        with (directory / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + '\n')
        with (directory / 'rollouts.jsonl').open('a', encoding='utf-8') as stream:
            for query, text, reward in zip(queries, texts, raw_scores):
                item = {'step': self._project_step,
                        'query_tokens_sha256': hashlib.sha256(json.dumps(query.tolist()).encode()).hexdigest(),
                        'critique': text, 'reward': reward}
                if plan['monitor']['save_rollout_text']:
                    item['query'] = self.tokenizer.decode(query, skip_special_tokens=False)
                stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
        check_metrics(metrics, plan['monitor']['max_abs_kl'])
        return stats

    trainer_cls.__init__, trainer_cls.step = checked_init, monitored_step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    directory = Path(parser.parse_args().run_dir)
    plan = read_json(directory / 'run.json')
    try:
        runtime = plan.get('runtime_profile', 'legacy')
        require(runtime in ('legacy', 'blackwell'), 'Unknown runtime profile.')
        expected_python = (3, 12) if runtime == 'blackwell' else (3, 11)
        require(platform.system() == 'Linux' and sys.version_info[:2] == expected_python,
                f'Use the Linux Python {expected_python} training environment.')
        import torch
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expose exactly one CUDA GPU for this worker.')
        require(torch.cuda.is_bf16_supported(), 'This profile requires BF16 support.')
        if runtime == 'blackwell':
            require(torch.__version__.split('+')[0] == '2.8.0' and torch.version.cuda == '12.8'
                    and importlib.metadata.version('bitsandbytes') == '0.48.1', 'Use the pinned CUDA 12.8 Blackwell stack.')
        else:
            require(torch.cuda.get_device_capability()[0] < 10, 'Blackwell needs its dedicated runtime profile.')
        versions = {k: importlib.metadata.version(k) for k in ('torch', 'transformers', 'peft', 'trl', 'llamafactory')}
        require(versions['trl'] == '0.9.6' and versions['transformers'] == '4.50.3'
                and versions['peft'] == '0.15.1', 'Training stack differs from the pinned source baseline.')
        import llamafactory
        require(Path(llamafactory.__file__).resolve().is_relative_to(ROOT / 'vendor/LLaMA-Factory'),
                'Install the project-pinned editable LLaMA-Factory source.')
        revision = subprocess.check_output(['git', '-C', str(ROOT / 'vendor/LLaMA-Factory'), 'rev-parse', 'HEAD'], text=True).strip()
        require(revision == read_json(ROOT / 'environment/source.json')['commit'], 'Wrong LLaMA-Factory revision.')
        require(subprocess.run(['git', '-C', str(ROOT / 'vendor/LLaMA-Factory'), 'diff', '--quiet']).returncode == 0,
                'Upstream source has local changes; audit them before training.')
        write_json(directory / 'environment.json', {'versions': versions, 'source_commit': revision,
                   'gpu': torch.cuda.get_device_name(), 'total_memory_gib': torch.cuda.get_device_properties(0).total_memory / 1024**3})
        (directory / 'pip-freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')
        register_native_template()
        verify_lengths(plan['training'], directory)
        install_hooks(plan, directory)
        write_json(directory / 'status.json', {'status': 'loading_models_and_probing', 'training_completed': False})
        from llamafactory.train.tuner import run_exp
        started = time.monotonic()
        run_exp(plan['training'])
        from .full_data import verify_completed_coverage
        verify_completed_coverage(plan, directory)
        write_json(directory / 'status.json', {'status': 'completed', 'training_completed': True,
                                              'wall_seconds_including_loading_probes_and_training': time.monotonic() - started})
    except Exception as exc:
        write_json(directory / 'status.json', {'status': 'failed', 'training_completed': False,
                                              'error_type': type(exc).__name__, 'error': str(exc)})
        raise


if __name__ == '__main__':
    main()
