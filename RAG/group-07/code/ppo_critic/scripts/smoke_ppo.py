"""One synthetic tiny-model PPO update. No downloads or real reward model.

This verifies TRL/PEFT/PyTorch integration only, never task performance or 8B fit.
"""
import json
from pathlib import Path


def main():
    import torch
    from peft import LoraConfig
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer

    assert torch.cuda.is_available(), 'Run on the GPU server after preflight.'
    torch.manual_seed(42)
    vocab = {f't{i}': i for i in range(32)}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token='t3')),
                                 pad_token='t0', bos_token='t1', eos_token='t2', unk_token='t3')
    base = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=64, n_embd=32,
                                     n_layer=2, n_head=2, bos_token_id=1, eos_token_id=2, pad_token_id=0))
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        base, peft_config=LoraConfig(r=4, lora_alpha=8, target_modules=['c_attn'], task_type='CAUSAL_LM'))
    trainer = PPOTrainer(PPOConfig(batch_size=2, mini_batch_size=1, gradient_accumulation_steps=1,
                                   ppo_epochs=1, learning_rate=1e-5, log_with=None),
                         model=model, ref_model=None, tokenizer=tok)
    device = trainer.accelerator.device
    queries = [torch.tensor([1, 4, 5], device=device), torch.tensor([1, 6, 7], device=device)]
    responses = [torch.tensor([8, 9, 2], device=device), torch.tensor([10, 11, 2], device=device)]
    # Fixed synthetic rewards exercise the optimizer; they have no scientific meaning.
    scores = [torch.tensor(0.1, device=device), torch.tensor(-0.1, device=device)]
    before = {n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}
    stats = trainer.step(queries, responses, scores)
    finite = all(torch.isfinite(p).all().item() for p in trainer.model.parameters())
    changed = [n for n, p in trainer.model.named_parameters()
               if n in before and not torch.equal(before[n], p.detach())]
    assert finite and any('lora_' in n for n in changed), 'No finite LoRA update observed.'
    result = {'status': 'passed', 'kind': 'synthetic_runtime_test', 'changed_parameters': changed,
              'loss': float(stats['ppo/loss/total']), 'kl': float(stats['objective/kl'])}
    assert all(torch.isfinite(torch.tensor(result[k])) for k in ['loss', 'kl'])
    Path('artifacts').mkdir(exist_ok=True)
    Path('artifacts/synthetic-ppo-smoke.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
