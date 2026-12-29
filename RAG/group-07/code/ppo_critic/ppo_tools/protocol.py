"""Versioned holdout protocol; historical RM provenance is never relabeled."""
from pathlib import Path
from .common import read_json, sha256, require


def verify_protocol(directory, manifest, splits):
    path = Path(directory) / manifest['protocol_file']
    require(sha256(path) == manifest['protocol_sha256'], 'Protocol hash changed.')
    p = read_json(path)
    require(p['protocol_id'] == 'liuran-holdout-v2' and p['status'] == 'frozen_for_project', 'Unknown protocol.')
    old = set(p['original_local_test_ids'])
    excluded = set(p['excluded_ids'])
    rm = set(p['rm_rollout_ids'])
    pairs = set(p['rm_pair_ids'])
    used = set(p['known_sft_eval_demo_ids'])
    require(pairs <= rm <= excluded <= old, 'RM exclusions incomplete.')
    require(used <= excluded, 'Known SFT evaluation/demo question was not excluded.')
    require(set(splits['test']) == old - excluded, 'Final holdout does not match protocol exclusions.')
    for key, ids in [('train', p['sft_train_ids']), ('validation', p['sft_validation_ids'])]:
        require(set(ids) <= set(splits[key]), 'SFT provenance no longer matches split.')
    require(not (set(splits['test']) & (set(splits['train']) | set(splits['validation']))), 'Holdout overlaps training/dev.')
    require({k:len(splits[k]) for k in ('train','validation','test')} == p['split_counts'], 'Protocol counts changed.')
    require(p['question_text_overlap_count'] == 0, 'Question text overlap was not cleared.')
    return p


def verify_rm_reuse(spec, directory, manifest, delivery):
    from .data import split_sets
    splits = read_json(Path(directory) / 'splits.json')
    split_sets(splits)
    p = verify_protocol(directory, manifest, splits)
    require(spec.get('protocol_sha256') == manifest['protocol_sha256'], 'Reward bound to a different protocol.')
    require(p['rm_delivery_manifest_sha256'] == sha256(Path(__file__).resolve().parents[1] / spec['delivery_manifest']),
            'Historical RM delivery changed.')
    require(set(delivery['frozen_test_pair_ids']) == set(p['rm_pair_ids']), 'RM pair provenance changed.')
    return p
