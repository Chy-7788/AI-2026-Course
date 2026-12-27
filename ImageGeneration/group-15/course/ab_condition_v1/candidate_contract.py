"""CPU-only validation and immutable candidate shard receipts; no model imports."""
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLIT_SHA = 'd34ab2a11af15284bb8ad1b712222dd0f22704785e512337be3c9f113c51507d'
CALIBRATION_SHA = '50dd3bddf4c8eb5586b218ed1c8d54ec5e7c26d841f02e36d4d12c5327450be5'
METHOD = 'official_fp32_farl_plus_residual_q025_candidate_v1'
RECEIPT_SCHEMA = 'ab_supervision_candidate_receipt_v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_new(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def safe_id(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value),
            'Unsafe identifier: ' + repr(value))
    return value


def bound_path(path, root=ROOT):
    path = Path(path).resolve(strict=True)
    require(path.is_file() and path.is_relative_to(Path(root).resolve()),
            'Input file outside project root: ' + str(path))
    return path


def valid_seed(seed):
    require(type(seed) is int and 0 <= seed <= 2**32-1,
            'Explicit uint32 seed required for upstream NumPy seeding')
    return seed


class PlannedSeed:
    """Replace upstream Optimization.run's initialize_seed(0), explicitly audited."""
    def __init__(self, initialize_seed, seed):
        self.initialize_seed = initialize_seed
        self.seed = valid_seed(seed)
        self.calls = []

    def __call__(self, requested):
        require(type(requested) is int and requested == 0,
                'Upstream seed call changed; review instead of silently overriding')
        self.initialize_seed(self.seed)
        self.calls.append(dict(upstream_requested_seed=requested, applied_seed=self.seed))

    def finalize(self):
        require(len(self.calls) == 1, 'Exactly one upstream seed reset required per single-image pair')
        return list(self.calls)


def validate_membership(plan, split_document):
    """Run all split and pairing checks before opening any source/reference pixels."""
    from course.diffusion_sft_v1.data_and_scores import allowed_rows
    require(plan.get('frozen') is True and plan.get('actual_updates_planned') == 0,
            'Frozen zero-update candidate plan required')
    require(plan.get('test_pixels_read') is False, 'Sealed test pixels must remain unread')
    rows = {row['sample_id']: row for row in allowed_rows(split_document, 'train')}
    sources, targets = {}, {}
    for role, entries, key, index in [('A', plan['sources'], 'sample_id', sources),
                                     ('B', plan['targets'], 'target_id', targets)]:
        require(isinstance(entries, list) and entries, 'Nonempty A/B list required')
        for item in entries:
            identifier = safe_id(item[key])
            require(identifier not in index, 'Duplicate ' + role + ' identifier')
            sid = item['sample_id']
            if role == 'B':
                require(item.get('reference_sample_id') == sid, 'B sample/reference ID mismatch')
            require(item.get('split') == 'train' and sid in rows,
                    role + ' is not in the frozen train split: ' + str(sid))
            row = rows[sid]
            require(item.get('group_id') == row['group_id'], role + ' proxy-group mismatch')
            require(item.get('original_sha256') == row['source_sha256'],
                    role + ' original SHA differs from frozen train split')
            index[identifier] = item
    pairs = plan['pairs']
    require(isinstance(pairs, list) and pairs, 'Nonempty pair list required')
    seen = set()
    for pair in pairs:
        pid = safe_id(pair['pair_id'])
        require(pid not in seen, 'Duplicate pair identifier')
        seen.add(pid)
        valid_seed(pair['seed'])
        require(pair['sample_id'] in sources and pair['target_id'] in targets,
                'Pair references missing A/B')
        source, target = sources[pair['sample_id']], targets[pair['target_id']]
        require(source['sample_id'] != target['sample_id'], 'Self-reference is forbidden')
        require(source['group_id'] != target['group_id'], 'Same proxy-group reference is forbidden')
        require(source['original_sha256'] != target['original_sha256'], 'Same original A/B is forbidden')
    return sources, targets


def validate_plan(plan_path, expected_sha, root=ROOT):
    from course.diffusion_sft_v1.data_and_scores import load_split
    plan_path = bound_path(plan_path, root)
    require(sha(plan_path) == expected_sha, 'Plan SHA mismatch')
    plan = json.loads(plan_path.read_text())
    require(plan['source_split_sha256'] == SPLIT_SHA, 'Only the pinned split is supported')
    split_path = bound_path(plan['source_split_path'], root)
    split_document = load_split(split_path, SPLIT_SHA)
    sources, targets = validate_membership(plan, split_document)
    # Membership was checked for every A/B before reading any image bytes.
    cache = {}
    def check(path, digest):
        path = bound_path(path, root)
        if path not in cache:
            cache[path] = sha(path)
        require(cache[path] == digest, 'Bound file SHA mismatch: ' + str(path))
        return path
    for item in [*sources.values(), *targets.values()]:
        for pathkey, hashkey in [('original_path', 'original_sha256'),
                                 ('image_path', 'image_sha256'),
                                 ('preparation_path', 'preparation_sha256')]:
            check(item[pathkey], item[hashkey])
        prep = json.loads(Path(item['preparation_path']).read_text())
        require(prep['source_sha256'] == item['original_sha256']
                and prep['source_512_sha256'] == item['image_sha256']
                and Path(prep['source_path']).resolve() == Path(item['original_path']).resolve()
                and Path(prep['source_512_path']).resolve() == Path(item['image_path']).resolve(),
                'Original/prepared image provenance mismatch')
        box = item['face_box_xyxy_norm']
        require(len(box) == 4 and all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in box)
                and box[2] > box[0] and box[3] > box[1]
                and box == prep['face_box_xyxy_norm'], 'Invalid or unbound face box')
    for item in sources.values():
        roi = item['source_roi']
        require(set(roi) == {'x_center', 'y_center', 'width', 'height', 'rotation'}
                and all(type(v) in (int, float) and math.isfinite(v) for v in roi.values())
                and roi['width'] > 0 and roi['height'] > 0, 'Invalid source ROI')
        provenance = item['source_roi_provenance']
        roi_doc = json.loads(check(provenance['path'], provenance['sha256']).read_text())
        # New candidate plans use each source's single-face CPU ROI receipt.
        require(provenance['key'] == 'source_roi' and roi_doc['source_roi'] == roi
                and roi_doc['sample_id'] == item['sample_id'] and roi_doc['split'] == 'train'
                and roi_doc['status'] == 'measured' and roi_doc['face_count'] == 1
                and roi_doc['source_image_sha256'] == item['image_sha256']
                and roi_doc['source_preparation_sha256'] == item['preparation_sha256']
                and roi_doc['face_box_xyxy_norm'] == item['face_box_xyxy_norm'],
                'Source ROI receipt is not bound to this single-face training input')
    return plan, sources, targets


def validate_calibration(path, expected_sha, root=ROOT):
    path = bound_path(path, root)
    require(expected_sha == CALIBRATION_SHA and sha(path) == CALIBRATION_SHA,
            'Only original calibration001 is supported; do not recalibrate for new B')
    calibration = json.loads(path.read_text())
    require(calibration.get('schema') == 'ab_guidance_calibration_v1'
            and calibration.get('completed') is True and calibration.get('expected_steps') == 46,
            'Completed original 46-step calibration required')
    return calibration


def select_pairs(plan, start=0, limit=None):
    pairs = plan['pairs']
    require(type(start) is int and 0 <= start < len(pairs), 'Invalid start index')
    require(limit is None or type(limit) is int and limit > 0, 'Positive limit required')
    return pairs[start:] if limit is None else pairs[start:start+limit]


def completed_receipts(shards, plan, plan_sha, code_hashes, root=ROOT, *, invalid_attribute_policy=None):
    """Accept only immutable, plan-bound successful receipts; interrupted shards work.

    Missing/failed receipts remain eligible in a NEW shard. No output is overwritten.
    The caller records every skip and the receipt digest that justified it.
    """
    require(invalid_attribute_policy in (None, 'raise', 'official_only_step'), 'Unknown requested attribute policy')
    pairs = {p['pair_id']: p for p in plan['pairs']}
    sources = {p['sample_id']: p for p in plan['sources']}
    targets = {p['target_id']: p for p in plan['targets']}
    completed = {}
    for shard in shards:
        shard = Path(shard).resolve(strict=True)
        require(shard.is_dir() and shard.is_relative_to(Path(root).resolve()), 'Shard outside root')
        selection_path = shard / 'selection.json'
        selection = json.loads(bound_path(selection_path, root).read_text())
        require(selection.get('schema') == 'ab_candidate_shard_v1'
                and selection['plan_sha256'] == plan_sha and selection['method'] == METHOD
                and selection['calibration_sha256'] == CALIBRATION_SHA
                and selection['code_hashes'] == code_hashes, 'Completed shard contract differs')
        stored_policy = selection.get('invalid_attribute_policy', 'raise')
        require(stored_policy in ('raise','official_only_step'), 'Unknown stored attribute policy')
        require(invalid_attribute_policy is None or stored_policy == invalid_attribute_policy,
                'Completed shard invalid-attribute policy differs')
        require(sha(shard/'plan.json') == plan_sha, 'Completed shard plan copy changed')
        for rel, digest in code_hashes.items():
            require(sha(bound_path(shard/'source_snapshot'/rel, root)) == digest,
                    'Completed shard implementation snapshot changed: ' + rel)
        for pid in selection['selected_pair_ids']:
            require(pid in pairs, 'Unknown pair in completed shard')
            receipt_path = shard / safe_id(pid) / 'receipt.json'
            if not receipt_path.exists():
                continue
            receipt = json.loads(receipt_path.read_text())
            pair = pairs[pid]; source = sources[pair['sample_id']]; target = targets[pair['target_id']]
            require(receipt.get('schema') == RECEIPT_SCHEMA and receipt.get('status') == 'generated'
                    and receipt.get('mode') == 'candidate' and receipt.get('accepted_Xprime') is False
                    and receipt.get('actual_updates') == 0 and receipt.get('plan_sha256') == plan_sha
                    and receipt.get('method') == METHOD and receipt.get('code_hashes') == code_hashes
                    and receipt.get('selection_sha256') == sha(selection_path)
                    and receipt.get('invalid_attribute_policy', 'raise') == stored_policy
                    and receipt.get('calibration_sha256') == CALIBRATION_SHA
                    and all(receipt.get(k) == pair[k] for k in ['pair_id', 'sample_id', 'target_id', 'seed'])
                    and receipt.get('source_image_sha256') == source['image_sha256']
                    and receipt.get('target_image_sha256') == target['image_sha256']
                    and receipt.get('all_model_parameters_frozen') is True
                    and receipt.get('evaluator_parameters_frozen') is True
                    and receipt.get('seed_calls') == [dict(upstream_requested_seed=0, applied_seed=pair['seed'])],
                    'Completed receipt contract differs: ' + pid)
            output = bound_path(receipt['output_path'], root)
            require(output.is_relative_to(shard) and sha(output) == receipt['output_sha256'],
                    'Completed image missing or changed: ' + pid)
            for pathkey, hashkey in [('guidance_trace_path','guidance_trace_sha256'),
                                     ('mask_path','mask_sha256')]:
                file = bound_path(receipt[pathkey], root)
                require(file.is_relative_to(shard) and sha(file) == receipt[hashkey],
                        'Completed artifact missing or changed: ' + pid)
            guidance = json.loads(Path(receipt['guidance_trace_path']).read_text())
            require(guidance.get('completed') is True and guidance.get('expected_steps') == 46
                    and guidance.get('recorded_steps') == 46 and guidance.get('q') == .25
                    and guidance.get('actual_updates') == 0
                    and guidance.get('official_farl_reference_kept') is True
                    and guidance.get('identity_loss_gradient_used') is False
                    and guidance.get('invalid_attribute_policy', 'raise') == stored_policy
                    and receipt.get('mask_pixels', 0) > 0 and receipt.get('changed_pixels', 0) > 0,
                    'Incomplete generation evidence: ' + pid)
            if stored_policy == 'official_only_step':
                require(type(guidance.get('residual_effective')) is bool
                        and receipt.get('residual_effective') == guidance['residual_effective']
                        and receipt.get('guidance_valid_attribute_steps') == guidance.get('valid_attribute_steps')
                        and receipt.get('guidance_official_only_steps') == guidance.get('official_only_steps'),
                        'Missing explicit fallback/residual-effectiveness receipt: ' + pid)
            require(all(isinstance(receipt.get(k), str) and re.fullmatch('[0-9a-f]{64}',receipt[k])
                        for k in ['initial_latent_sha256','source_tensor_sha256',
                                  'target_tensor_sha256','context_tensor_sha256']),
                    'Completed tensor receipts missing')
            require(pid not in completed, 'Duplicate completed pair across supplied shards: ' + pid)
            completed[pid] = dict(receipt_path=str(receipt_path), receipt_sha256=sha(receipt_path),
                                  shard_selection_sha256=sha(selection_path), output_path=str(output),
                                  output_sha256=receipt['output_sha256'],
                                  invalid_attribute_policy=stored_policy)
    return completed


def summarize_records(records):
    """Denominator includes failed and never-attempted rows; none are auto-approved."""
    statuses = ['generated', 'skipped_completed', 'exception', 'not_attempted_after_failure']
    counts = {s: sum(r['status'] == s for r in records) for s in statuses}
    require(sum(counts.values()) == len(records), 'Unknown record status')
    return dict(requested_pairs=len(records), generated=counts['generated'],
                skipped_completed=counts['skipped_completed'], exceptions=counts['exception'],
                not_attempted=counts['not_attempted_after_failure'],
                all_requested_completed=counts['generated']+counts['skipped_completed'] == len(records),
                accepted_Xprime_count=0, actual_updates=0)
