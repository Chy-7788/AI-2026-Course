"""RM files or HTTP interface, pinned identities and checkpoint checks."""
import json
import os
import struct
import urllib.request
from pathlib import Path
from urllib.parse import urlparse
from .common import read_json, sha256, object_hash, require, finite_scores

TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'chat_template.jinja')


def fingerprint_model(directory):
    directory = Path(directory)
    require((directory / 'config.json').is_file(), 'Missing backbone config.json.')
    weights = sorted(directory.glob('model*.safetensors'))
    require(bool(weights), 'Expected full HF model*.safetensors backbone weights.')
    names = ['config.json'] + [p.name for p in weights]
    names += [p for p in TOKENIZER_FILES if (directory / p).is_file()]
    if (directory / 'model.safetensors.index.json').is_file():
        names.append('model.safetensors.index.json')
        index = read_json(directory / 'model.safetensors.index.json')
        require(set(index['weight_map'].values()) <= {p.name for p in weights}, 'Missing weight shards.')
    require('tokenizer.json' in names and 'tokenizer_config.json' in names, 'Missing tokenizer files.')
    files = {name: sha256(directory / name) for name in names}
    return {'files': files, 'model_fingerprint': object_hash(files),
            'tokenizer_fingerprint': object_hash({k: v for k, v in files.items() if k in TOKENIZER_FILES})}


def tensor_shapes(path):
    path = Path(path)
    with path.open('rb') as stream:
        raw = stream.read(8)
        require(len(raw) == 8, 'Truncated safetensors file.')
        length = struct.unpack('<Q', raw)[0]
        require(0 < length <= min(16_000_000, path.stat().st_size - 8), 'Invalid tensor header.')
        header = json.loads(stream.read(length))
    payload_size = path.stat().st_size - 8 - length
    for key, tensor in header.items():
        if key == '__metadata__':
            continue
        start, end = tensor['data_offsets']
        require(0 <= start <= end <= payload_size, 'Truncated tensor payload.')
    return {k: v['shape'] for k, v in header.items() if k != '__metadata__'}


def validate_metadata(metadata, policy_identity, data_manifest):
    require(metadata.get('schema_version') == 1 and metadata.get('status') == 'ready', 'RM manifest is pending.')
    require(metadata.get('higher_is_better') is True, 'RM scores must have higher-is-better semantics.')
    require(metadata.get('prompt_format') == data_manifest['prompt_format'], 'RM/policy prompt format mismatch.')
    require(metadata.get('base_fingerprint') == policy_identity['model_fingerprint'],
            'RM manifest does not match this policy backbone/input version.')
    require(metadata.get('tokenizer_fingerprint') == policy_identity['tokenizer_fingerprint'], 'RM tokenizer mismatch.')
    require(isinstance(metadata.get('reward_id'), str) and metadata['reward_id'].strip(), 'Missing reward_id.')
    require(isinstance(metadata.get('reward_definition'), dict) and metadata['reward_definition'], 'Missing real reward definition.')
    require(metadata.get('sft_adapter_sha256') == data_manifest['sft_adapter_sha256'], 'RM/policy SFT origin mismatch.')


def check_reward(spec, root, policy_identity, data_manifest, hidden_size):
    require(set(spec) <= {'backend', 'reward_id', 'path', 'manifest', 'probes', 'url', 'token_env', 'timeout_seconds'},
            'Unknown RM config fields; credentials must be referenced via token_env, not embedded.')
    metadata = read_json(root / spec['manifest'])
    validate_metadata(metadata, policy_identity, data_manifest)
    backend = spec['backend']
    require(metadata.get('backend') == backend, 'RM backend mismatch.')
    require(spec.get('reward_id') == metadata['reward_id'], 'RM identity mismatch.')
    if backend == 'shared_lora':
        directory = root / spec['path']
        for file in ('adapter_config.json', 'adapter_model.safetensors', 'value_head.safetensors'):
            require(sha256(directory / file) == metadata['artifact_sha256'][file], f'RM artifact changed: {file}')
        config = read_json(directory / 'adapter_config.json')
        require(config.get('peft_type') == 'LORA' and config.get('task_type') == 'CAUSAL_LM', 'Expected causal-LM LoRA RM.')
        shapes = tensor_shapes(directory / 'value_head.safetensors')
        require(shapes.get('v_head.summary.weight') == [1, hidden_size] and shapes.get('v_head.summary.bias') == [1],
                'Wrong RM scalar value-head keys or shapes.')
        require(bool(tensor_shapes(directory / 'adapter_model.safetensors')), 'Empty RM adapter.')
    elif backend == 'api':
        parsed = urlparse(spec['url'])
        require(parsed.scheme in ('http', 'https') and parsed.hostname and not parsed.username and not parsed.password,
                'Use a valid HTTP URL without inline credentials.')
        require(not parsed.query, 'Keep API credentials/options out of URL query strings.')
        require(type(spec.get('timeout_seconds', 60)) in (int, float) and 0 < spec.get('timeout_seconds', 60) <= 600,
                'Reward API timeout must be in (0, 600] seconds.')
    else:
        raise ValueError('Supported backends: shared_lora or api. Full/cumulative RM needs an explicit separate integration.')
    return metadata


def request_scores(spec, messages):
    require(isinstance(messages, list) and all(isinstance(m, str) and m for m in messages), 'Invalid reward messages.')
    headers = {'Content-Type': 'application/json'}
    if spec.get('token_env'):
        token = os.environ.get(spec['token_env'])
        require(bool(token), f"Missing API token environment variable {spec['token_env']}")
        headers['Authorization'] = 'Bearer ' + token
    payload = json.dumps({'model': spec['reward_id'], 'messages': messages}).encode()
    request = urllib.request.Request(spec['url'], data=payload, headers=headers, method='POST')
    try:
        with urllib.request.urlopen(request, timeout=spec.get('timeout_seconds', 60)) as response:
            data = json.loads(response.read(4 * 1024 * 1024))
    except Exception as exc:
        # Avoid echoing request text, credentials, server bodies or query URLs.
        raise RuntimeError(f'Reward API request failed ({type(exc).__name__}).') from None
    require(data.get('reward_id') == spec['reward_id'], 'Reward server returned the wrong reward_id.')
    return finite_scores(data.get('scores'), len(messages))
