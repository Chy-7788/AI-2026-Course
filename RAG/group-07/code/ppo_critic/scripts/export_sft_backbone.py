"""Optional one-time CPU merge in an environment compatible with the delivered SFT.

This export is the PPO policy/reference backbone. An answer RM trained on the
original base must keep using that original base separately.
Never merge into a quantized backbone or overwrite the delivered adapter.
"""
import argparse
import json
import hashlib
import shutil
import importlib.metadata
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True)
    p.add_argument('--adapter', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError('Output exists. Use a new directory.')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    if not tokenizer.chat_template:
        raise ValueError('Original base chat template missing; request the full tokenizer delivery.')
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16,
                                               device_map={'': 'cpu'}, local_files_only=True)
    if getattr(base, 'is_quantized', False):
        raise ValueError('Cannot merge this quantized backbone.')
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    merged = model.merge_and_unload(safe_merge=True)
    merged.save_pretrained(output, safe_serialization=True, max_shard_size='4GB')
    tokenizer.save_pretrained(output)
    # LoRA merging changes weights, not model architecture or tokenizer.
    # Transformers 5 renames rope_scaling/rope_theta to rope_parameters;
    # preserve the original schema for our Transformers 4 PPO runtime.
    for name in ('config.json', 'generation_config.json', 'tokenizer.json',
                 'tokenizer_config.json', 'special_tokens_map.json', 'chat_template.jinja'):
        source = Path(args.base) / name
        if source.is_file():
            shutil.copyfile(source, output / name)
    origin = {'sft_adapter_sha256': digest(Path(args.adapter) / 'adapter_model.safetensors'),
              'adapter_config_sha256': digest(Path(args.adapter) / 'adapter_config.json'),
              'original_base': str(Path(args.base).resolve()), 'merge_dtype': 'bfloat16',
              'base_config_sha256': digest(Path(args.base) / 'config.json'),
              'export_versions': {k: importlib.metadata.version(k) for k in ('torch', 'transformers', 'peft')},
              'note': 'Merged SFT policy/reference backbone; original-base answer RM remains separate.'}
    (output / 'sft_origin.json').write_text(json.dumps(origin, indent=2), encoding='utf-8')
    print(f'Merged SFT backbone saved to {output}. This is not an RM.')


if __name__ == '__main__':
    main()
