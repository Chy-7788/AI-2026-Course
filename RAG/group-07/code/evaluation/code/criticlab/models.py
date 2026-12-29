from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


class QwenAPI:
    """Qwen generates and revises answers; it does not produce critic labels."""
    def __init__(self, model="Qwen/Qwen2.5-7B-Instruct", base_url="https://api.siliconflow.cn/v1"):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = os.environ.get("SILICONFLOW_API_KEY", "")
        if not self.key:
            raise ValueError("Set SILICONFLOW_API_KEY in the process environment")

    def complete(self, messages, max_new_tokens=512):
        payload = json.dumps({"model": self.model, "messages": messages, "temperature": 0,
                              "max_tokens": max_new_tokens, "stream": False}).encode()
        started = time.perf_counter()
        for attempt in range(4):
            request = urllib.request.Request(self.url, data=payload, headers={
                "Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    result = json.load(response)
                choice = result["choices"][0]
                text = choice["message"].get("content", "")
                if not text.strip():
                    raise RuntimeError("Qwen returned empty content")
                return {"text": text.strip(), "model": self.model, "usage": result.get("usage", {}),
                        "seconds": round(time.perf_counter() - started, 4),
                        "finish_reason": choice.get("finish_reason")}
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise RuntimeError(f"Qwen HTTP {error.code}; check model, credentials and quota") from None
                time.sleep(min(2 ** (attempt + 2), 30))
            except (urllib.error.URLError, TimeoutError):
                if attempt == 3:
                    raise RuntimeError("Qwen connection failed after retries") from None
                time.sleep(min(2 ** (attempt + 2), 30))


def load_llama(base_model, adapter=None, quantized=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the local Llama model")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    options = {"device_map": {"": 0}, "torch_dtype": dtype, "attn_implementation": "sdpa"}
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(base_model, **options)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model, tokenizer


class LlamaCritic:
    def __init__(self, base_model, adapter=None, require_trained=False, max_context=8192, quantized=True):
        if require_trained:
            manifest = Path(adapter or "") / "training_complete.json"
            if not manifest.exists():
                raise ValueError("Critic adapter has no completed training manifest")
            self.training = json.loads(manifest.read_text())
            if self.training.get("steps", 0) < 1 or self.training.get("base_model") != base_model:
                raise ValueError("Training manifest and critic base model do not match")
        self.model, self.tokenizer = load_llama(base_model, adapter, quantized=quantized)
        self.name = base_model + ("+trained_critic" if adapter else "")
        self.precision = "nf4" if quantized else "full_precision"
        self.max_context = max_context

    def complete_batch(self, conversations, max_new_tokens=512, repetition_penalty=1.0):
        import torch
        try:
            return self._complete_batch(conversations, max_new_tokens, repetition_penalty)
        except torch.cuda.OutOfMemoryError:
            if len(conversations) == 1:
                raise
        # Leave the exception frame before releasing cached allocations. Split
        # only the batch: evidence, model, precision and decoding stay identical.
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        middle = len(conversations) // 2
        return (self.complete_batch(conversations[:middle], max_new_tokens, repetition_penalty)
                + self.complete_batch(conversations[middle:], max_new_tokens, repetition_penalty))

    def _complete_batch(self, conversations, max_new_tokens=512, repetition_penalty=1.0):
        import torch
        prompts = [self.tokenizer.apply_chat_template(messages, tokenize=False,
                   add_generation_prompt=True) for messages in conversations]
        encoded = self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
        width = encoded["input_ids"].shape[1]
        if width + max_new_tokens > self.max_context:
            raise ValueError(f"Input {width} + output {max_new_tokens} exceeds {self.max_context}; no evidence is truncated")
        encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(**encoded, do_sample=False, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.model.generation_config.eos_token_id, use_cache=True,
                repetition_penalty=repetition_penalty)
        torch.cuda.synchronize()
        seconds = round(time.perf_counter() - started, 4)
        results = []
        for index, tokens in enumerate(generated[:, width:]):
            ids = tokens.tolist()
            stops = self.model.generation_config.eos_token_id
            stops = stops if isinstance(stops, list) else [stops]
            count = next((i + 1 for i, token in enumerate(ids) if token in stops), len(ids))
            results.append({"text": self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                "model": self.name, "seconds": seconds / len(conversations),
                "precision": self.precision,
                "usage": {"prompt_tokens": int(encoded['attention_mask'][index].sum().item()),
                          "completion_tokens": count},
                "finish_reason": "length" if count == max_new_tokens and ids[-1] not in stops else "stop"})
        return results

    def complete(self, messages, max_new_tokens=384, repetition_penalty=1.0):
        return self.complete_batch([messages], max_new_tokens, repetition_penalty)[0]
