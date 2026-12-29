"""Engineering bridge: critic -> Qwen revision -> Hua's answer RM + trajectory reward.

The supplied RM has seen the old local holdout. Longer runs require the versioned
replacement holdout protocol; the historical delivery manifest stays unchanged.
It loads a separate, unmerged original base and never mounts it on the
merged SFT policy. CPU BF16 and independently versioned GPU NF4 are supported.
"""
import json
import math
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import urllib.request
import urllib.error
from pathlib import Path
from .common import read_json, require, finite_scores, resolve, sha256
from .trajectory_reward import trajectory_reward, split_answer

ANSWER_SYSTEM = ('Answer the multi-hop question using the numbered retrieved documents and explicit facts in the question. '
                 'Preserve the exact entity identities and all dates supplied by the question. Explain the necessary evidence '
                 'briefly and cite Document numbers. Do not replace an entity with a similarly named one. Do not invent missing '
                 "evidence. If asked to revise, check the critic's advice against the documents, repair incorrect premises as "
                 'well as the answer, and state any remaining evidence gap. End with a single line: Final Answer: <concise answer>.')


NEUTRAL_FEEDBACK = ('[Bad] Independently recheck the previous answer against the question and retrieved documents. '
                    'Revise it only where the evidence supports a correction.')


def credit_mode(spec):
    mode = spec.get('rm_credit_mode', 'answer_delta_v1')
    require(mode in ('answer_delta_v1', 'neutral_control_v1'), 'Unknown RM credit mode.')
    return mode


def requests_per_action(spec):
    return 2 if credit_mode(spec) == 'neutral_control_v1' and spec.get('rm_weight', 0.25) else 1


def revision_messages(state, critique):
    # Deliberately exclude gold_answers and gold_rationale.
    content = (state['answer_prompt'] + '\n\nPrevious answer:\n' + state['previous_answer']
               + '\n\nCritic feedback:\n' + critique + '\n\nRevise the answer and its reasoning.')
    return [{'role': 'system', 'content': ANSWER_SYSTEM}, {'role': 'user', 'content': content}]


def score_action(state, critique, revise, answer_score, weights=None, enabled=None, rm_weight=0.25,
                 rm_credit_mode='answer_delta_v1', neutral_revise=None):
    credit_mode({'rm_credit_mode': rm_credit_mode})
    critique = critique.strip()
    good = critique == '[Good]'
    bad = (critique.startswith('[Bad]') and len(critique[5:].strip()) > 0
           and critique.count('[Bad]') == 1 and '[Good]' not in critique)
    if not (good or bad):
        return {'total': -5.0, 'invalid_critique': True, 'qwen_called': False,
                'note': 'Explicit format penalty, not an RM fallback.'}
    before = state['previous_answer']
    revision_started = time.monotonic()
    after = revise(revision_messages(state, critique)) if bad else before
    qwen_seconds = time.monotonic() - revision_started if bad else 0.0
    require(isinstance(after, str) and after.strip(), 'Empty revised answer.')
    initial_parts = (state['candidate_rationale'], state['candidate_answer'])
    result = trajectory_reward([before, after] if bad else [before], state['gold_answers'],
                               state['gold_rationale'], stopped=good, weights=weights, enabled=enabled,
                               answer_parts=[initial_parts, split_answer(after)] if bad else [initial_parts])
    old_score, new_score, delta = None, None, 0.0
    neutral_answer, neutral_score, reference_score, raw_delta = None, None, None, None
    rm_started = time.monotonic()
    # With Good, after == before and tanh(RM(after)-RM(before)) is exactly zero.
    # A None value records an answer whose reward has not been evaluated.
    if rm_weight and bad:
        old_score = answer_score(state['answer_prompt'], before)
        new_score = answer_score(state['answer_prompt'], after)
        finite_scores([old_score, new_score], 2)
        raw_delta = new_score - old_score
        reference_score = old_score
        if rm_credit_mode == 'neutral_control_v1':
            require(neutral_revise is not None, 'Counterfactual Qwen control is required; no reward fallback.')
            neutral_answer = neutral_revise(revision_messages(state, NEUTRAL_FEEDBACK))
            require(isinstance(neutral_answer, str) and neutral_answer.strip(), 'Empty neutral-control answer.')
            neutral_score = answer_score(state['answer_prompt'], neutral_answer)
            finite_scores([neutral_score], 1)
            reference_score = max(old_score, neutral_score)
        delta = math.tanh(new_score - reference_score)
    result.update(total=result['total'] + rm_weight * delta, rm_delta=delta, rm_weight=rm_weight,
                  before_rm=old_score, after_rm=new_score, invalid_critique=False, qwen_called=bad,
                  rm_scored=bool(rm_weight and bad),
                  rm_skipped_unchanged_answer=bool(rm_weight and good),
                  qwen_seconds=qwen_seconds, rm_seconds=time.monotonic()-rm_started if rm_weight and bad else 0.0,
                  revised_answer=after, stop_action=good)
    result.update(rm_credit_mode=rm_credit_mode, rm_raw_answer_delta=raw_delta,
                  rm_reference_score=reference_score, neutral_answer=neutral_answer, neutral_rm=neutral_score,
                  rm_credit_margin=new_score-reference_score if reference_score is not None else None,
                  neutral_control_used=neutral_answer is not None, critique_semantics_verified=False)
    return result


def validate_bridge(spec, data_manifest, profile, training):
    per_action = requests_per_action(spec)
    protocol_training = spec.get('use_scope') == 'protocol_v2_training'
    batch = training.get('per_device_train_batch_size', 1) * training.get('gradient_accumulation_steps', 1) * training.get('ppo_buffer_size', 1)
    if protocol_training:
        require(profile == 'train', 'Protocol training uses an explicit train profile.')
        limit = spec.get('max_optimizer_updates')
        full_pass = spec.get('coverage_mode') in ('full_train_one_pass_padded_v1', 'full_train_continuation_v1')
        if full_pass:
            from .full_data import validate_full_pass
            full_call_limit = validate_full_pass(spec, data_manifest, training)
        else:
            require(type(limit) is int and 1 <= training['max_steps'] <= limit <= 200, 'Training update budget exceeded.')
        require(batch <= 4, 'Revalidate memory before increasing PPO batch size.')
        require(min(training.get('max_samples', data_manifest['counts']['train']), data_manifest['counts']['train'])
                >= training['max_steps'] * batch, 'Pilot must have enough inputs for a non-repeating pass.')
        call_limit = full_call_limit if full_pass else training['max_steps'] * batch
        if not full_pass:
            call_limit *= per_action
    else:
        require(profile == 'smoke' and training['max_steps'] <= 2 and training.get('max_samples', 33) <= 32,
                'Delivered answer RM is engineering-only: at most 2 smoke updates / 32 input samples.')
        require(spec.get('use_scope') == 'engineering_only', 'Bridge scope must remain engineering_only.')
        call_limit = 16
    require(spec.get('rm_device') in ('cpu', 'cuda_nf4'), 'Unknown RM device profile.')
    require(type(spec.get('qwen_concurrency', 1)) is int and 1 <= spec.get('qwen_concurrency', 1) <= 4,
            'Qwen concurrency must be 1..4.')
    require(spec.get('qwen_model') == 'Qwen/Qwen2.5-7B-Instruct', 'Use the course-required Qwen model.')
    require(spec.get('qwen_url') == 'https://api.siliconflow.cn/v1/chat/completions',
            'Audit a changed Qwen provider before sending requests.')
    require(type(spec.get('rm_weight')) in (int, float) and math.isfinite(spec['rm_weight'])
            and 0 <= spec['rm_weight'] <= 1, 'RM delta weight must be finite and in [0,1].')
    require(type(spec.get('max_qwen_calls')) is int and 0 < spec['max_qwen_calls'] <= call_limit,
            'Qwen call budget exceeds the bounded run.')
    timeout = spec.get('qwen_timeout_seconds', 120)
    require(type(timeout) in (int, float) and 30 <= timeout <= 300, 'Qwen timeout must be 30..300 seconds.')
    manifest = read_json(resolve(spec['delivery_manifest']))
    require(manifest['status'] == 'engineering_only_test_contaminated', 'Unrecognized source audit scope.')
    if protocol_training:
        from .protocol import verify_rm_reuse
        verify_rm_reuse(spec, training['dataset_dir'], data_manifest, manifest)
    from .trajectory_reward import DEFAULT_WEIGHTS
    require(set(spec.get('enabled', {})) == set(DEFAULT_WEIGHTS) and
            all(type(v) is bool for v in spec['enabled'].values()), 'Provide all reward switches explicitly.')
    require(set(spec.get('weights', {})) == set(DEFAULT_WEIGHTS) and
            all(type(v) in (int,float) and math.isfinite(v) and v >= 0 for v in spec['weights'].values()),
            'Invalid reward component weights.')
    directory = resolve(spec['rm_adapter'])
    for file, expected in manifest['model_sha256'].items():
        require(sha256(directory / file) == expected, f'RM delivery file changed: {file}')
    states_manifest = read_json(resolve(spec['states_manifest']))
    require(states_manifest['sft_adapter_sha256'] == data_manifest['sft_adapter_sha256'], 'Bridge/SFT mismatch.')
    require(sha256(resolve(spec['states'])) == states_manifest['states_sha256'], 'Bridge state file changed.')
    require(states_manifest['prepared_manifest_sha256'] == sha256(Path(training['dataset_dir']) / 'manifest.json'),
            'Bridge states do not match the selected prepared dataset.')
    require((resolve(spec['rm_base']) / 'config.json').is_file(), 'Original (unmerged) RM backbone missing.')
    require(resolve(spec['rm_base']) != Path(training['model_name_or_path']).resolve(),
            'Do not load the original-base RM on the merged SFT policy.')
    return manifest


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


class CpuAnswerRM:
    """Historical import name retained; device is selected explicitly by spec."""
    def __init__(self, spec):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        from trl import AutoModelForCausalLMWithValueHead
        from safetensors.torch import load_file
        from llamafactory.data.template import get_template_and_fix_tokenizer
        from llamafactory.hparams import DataArguments
        self.torch, self.cache, self.cutoff = torch, {}, 8192
        self.device = 'cuda:0' if spec.get('rm_device') == 'cuda_nf4' else 'cpu'
        base, adapter = resolve(spec['rm_base']), resolve(spec['rm_adapter'])
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        self.template = get_template_and_fix_tokenizer(self.tokenizer, DataArguments(template='llama3'))
        # This model lives entirely on CPU. Do not use a device_map: TRL 0.9.6
        # treats a CPU entry in hf_device_map as unsupported mixed-device offload.
        options = {}
        if self.device != 'cpu':
            from transformers import BitsAndBytesConfig
            options.update(device_map={'': 0}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16))
        raw = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, torch_dtype=torch.bfloat16,
                                                 low_cpu_mem_usage=True, attn_implementation='sdpa', **options)
        if self.device == 'cpu':
            require(all(p.device.type == 'cpu' for p in raw.parameters()), 'RM must remain entirely on CPU.')
        else:
            require(getattr(raw, 'is_loaded_in_4bit', False), 'RM NF4 loading failed.')
        adapted = PeftModel.from_pretrained(raw, adapter, is_trainable=False)
        self.model = AutoModelForCausalLMWithValueHead.from_pretrained(adapted).eval()
        state = load_file(str(adapter / 'value_head.safetensors'), device='cpu')
        self.model.v_head.load_state_dict({k.removeprefix('v_head.'): v for k, v in state.items()}, strict=True)
        self.model.v_head.to(self.device)

    def __call__(self, prompt, answer):
        key = (prompt, answer)
        if key in self.cache:
            return self.cache[key]
        inputs, labels = self.template.encode_oneturn(self.tokenizer,
                          [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': answer}])
        ids = inputs + labels
        require(len(ids) <= self.cutoff, 'Answer RM context exceeds 8192 tokens; no truncation.')
        ids = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        with self.torch.inference_mode():
            if self.device == 'cpu':
                values = self.model(input_ids=ids, attention_mask=self.torch.ones_like(ids),
                                    return_dict=True, use_cache=False)[-1]
            else:
                # LoRA modules are injected into the backbone. The LM vocabulary
                # projection is unused by the value head; avoid its large logits.
                backbone = self.model.pretrained_model.get_base_model().model
                hidden = backbone(input_ids=ids, attention_mask=self.torch.ones_like(ids),
                                  return_dict=True, use_cache=False).last_hidden_state
                values = self.model.v_head(hidden).squeeze(-1)
        score = float(values[0, -1].item())
        finite_scores([score], 1)
        self.cache[key] = score
        return score


@dataclass
class PendingReward:
    row: dict
    text: str
    future: object
    started: float
    neutral_future: object = None


class AnswerBridge:
    def __init__(self, spec, tokenizer, directory):
        self.spec, self.tokenizer, self.directory = spec, tokenizer, directory
        self.states = {}
        for row in read_json(resolve(spec['states'])):
            require(row['split'] == 'train', 'Engineering PPO bridge only accepts frozen train states.')
            messages = [{'role': 'system', 'content': row['system']}, {'role': 'user', 'content': row['instruction']}]
            key = tuple(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
            require(key not in self.states, 'Ambiguous bridge prompt.')
            self.states[key] = row
        self.revise = QwenRevision(spec, directory / 'qwen_requests.jsonl')
        self.answer_score = CpuAnswerRM(spec) if spec['rm_weight'] else None
        self.neutral_futures = {}
        self.pool = ThreadPoolExecutor(max_workers=spec.get('qwen_concurrency', 1)) if (
            spec.get('qwen_concurrency', 1) > 1 or requests_per_action(spec) == 2) else None

    def _neutral_future(self, row):
        # Exact request key, independent of critique and gold; deduplicates padding rows.
        messages = revision_messages(row, NEUTRAL_FEEDBACK)
        key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        if key not in self.neutral_futures:
            self.neutral_futures[key] = self.pool.submit(self._revision, messages)
        return self.neutral_futures[key]

    def _revision(self, messages):
        started = time.monotonic()
        return self.revise(messages), time.monotonic() - started

    def resolve_rewards(self, scores):
        """Called before PPO.step: only HTTP ran in threads; all GPU work stays serial."""
        import torch
        for index, pending in enumerate(scores):
            if not isinstance(pending, PendingReward):
                continue
            answer, elapsed = pending.future.result() if pending.future is not None else (None, 0.0)
            neutral, neutral_elapsed = pending.neutral_future.result() if pending.neutral_future is not None else (None, 0.0)
            result = score_action(pending.row, pending.text, lambda messages: answer, self.answer_score,
                                  weights=self.spec.get('weights'), enabled=self.spec.get('enabled'),
                                  rm_weight=self.spec.get('rm_weight', 0.25),
                                  rm_credit_mode=credit_mode(self.spec),
                                  neutral_revise=(lambda messages: neutral) if pending.neutral_future is not None else None)
            result['qwen_seconds'] = elapsed
            result['neutral_qwen_seconds'] = neutral_elapsed
            self._record_reward(pending.row, pending.text, pending.started, result)
            scores[index] = torch.tensor(result['total'], dtype=torch.float32)
        return scores

    def _record_reward(self, row, text, started, result):
        result.update(question_id=row['question_id'], critique=text, seconds=time.monotonic()-started,
                      qwen_calls_total=self.revise.calls, use_scope=self.spec['use_scope'],
                      rm_device=self.spec.get('rm_device', 'cpu'))
        with (self.directory / 'answer_bridge.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')

    def rewards(self, queries, responses):
        import torch
        scores = []
        for query, response in zip(queries, responses):
            key = tuple(query.tolist())
            require(key in self.states, 'Unknown policy prompt; cannot associate state/gold safely.')
            row = self.states[key]
            text = self.tokenizer.decode(response, skip_special_tokens=True)
            started = time.monotonic()
            if self.pool:
                stripped = text.strip()
                valid_bad = stripped.startswith('[Bad]') and len(stripped[5:].strip()) > 0 and stripped.count('[Bad]') == 1 and '[Good]' not in stripped
                future = self.pool.submit(self._revision, revision_messages(row, stripped)) if valid_bad else None
                neutral = self._neutral_future(row) if valid_bad and requests_per_action(self.spec) == 2 else None
                scores.append(PendingReward(row, text, future, started, neutral))
                continue
            result = score_action(row, text, self.revise, self.answer_score,
                                  weights=self.spec.get('weights'), enabled=self.spec.get('enabled'),
                                  rm_weight=self.spec.get('rm_weight', 0.25), rm_credit_mode=credit_mode(self.spec))
            self._record_reward(row, text, started, result)
            scores.append(torch.tensor(result['total'], dtype=torch.float32))
        return scores
