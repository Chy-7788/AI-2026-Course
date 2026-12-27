"""Read-only image/E provenance and CPU source freezing for paired evaluation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import traceback

from course.bcanvas_motion_v1.common import ROOT, binding, read_bound, require, save_new, sha

NAMESPACE = ROOT / 'outputs/course/clfa_direction_sft_v1'
SCHEMA = 'clfa_direction_paired_evaluation_sources_v1'
SANITY_IDS = ['LP32_003', 'LP32_005', 'LP32_013', 'LP32_021']
SANITY_NOTES = {
    'LP32_003': 'User-approved Xprime; strong image-left turn; teacher mouth slightly parted.',
    'LP32_005': 'Closed eyelids and partly open mouth; teacher brow tension is milder.',
    'LP32_013': 'Rounded open mouth and tense brow; hand partly occludes source lower mouth.',
    'LP32_021': 'Image-right turn with downward component; teacher angle/brow are approximate.',
}


def verify_image_reference(ref):
    require(isinstance(ref, dict) and set(ref) == {'path', 'sha256'}
            and sha(ref['path']) == ref['sha256'], 'Exact immutable image reference required')


def validate_sources(reference):
    document = read_bound(reference)
    require(document.get('schema') == SCHEMA and document.get('frozen') is True
            and document.get('stage') in ('sanity', 'final')
            and document.get('test64_pixels_read') is False,
            'Independent frozen evaluation sources required')
    rows = document.get('records', [])
    require(len(rows) == 4 and len({r['sample_id'] for r in rows}) == 4
            and len({r['group_id'] for r in rows}) == 4,
            'Exactly four distinct source/group slots required; no replacements')
    if document['stage'] == 'sanity':
        require([r['candidate_id'] for r in rows] == SANITY_IDS
                and all(r['split'] == 'train' for r in rows), 'Fixed TRAIN sanity cases differ')
    else:
        require(all(r['split'] == 'val' for r in rows), 'Final sources must come from val, never test')
    for row in rows:
        for key in ('A', 'B'):
            verify_image_reference(row[key])
        require(isinstance(row.get('source_history'), str) and bool(row['source_history'].strip()),
                'Historical exposure must be explicitly disclosed')
        motion = row.get('motion_only')
        require(isinstance(motion, dict) and set(motion) == {'path', 'sha256'}
                and sha(motion['path']) == motion['sha256'], 'Actual frozen E artifact required')
        if row.get('teacher') is not None:
            verify_image_reference(row['teacher'])
    return document


def sanity_sources(manifest_ref):
    manifest = read_bound(manifest_ref)
    require(manifest.get('formal_training_manifest') is True,
            'Existing actual formal LP provenance required')
    selection_manifest = manifest if 'selection_ledger' in manifest else read_bound(manifest['old26_manifest'])
    ledger = {r['candidate_id']: r for r in selection_manifest['selection_ledger']}
    original_records = {r['candidate_id']: r for r in selection_manifest['records']}
    indexed = {r['candidate_id']: r for r in manifest['records']}
    records = []
    for cid in SANITY_IDS:
        original = indexed[cid]
        require(original == original_records[cid], 'Keep the exact accepted original sanity teacher record')
        selection = ledger[cid]
        require(selection['selected'] is True and selection['root_decision'] == 'accept'
                and selection['independent_decision'] == 'accept', 'Existing teacher was not accepted')
        receipt = read_bound(original['candidate_receipt'])
        prepared = read_bound(receipt['prepared'])
        E_receipt = read_bound(prepared['A_features'])
        source = original['Arow']['source']
        records.append(dict(
            candidate_id=cid, sample_id=original['sample_id'], group_id=original['group_id'],
            split='train', A=dict(path=source['image_path'], sha256=source['image_sha256']),
            B=original['Brow']['image'], motion_only=E_receipt['motion_only'],
            teacher=original['teacher'], source_history=original['Arow']['historical_exposure'],
            provenance=dict(formal_teacher_manifest=manifest_ref, LP_receipt=original['candidate_receipt'],
                            LP_prepared=receipt['prepared'], E_receipt=prepared['A_features']),
            task_note=SANITY_NOTES[cid], user_approved_Xprime=(cid == 'LP32_003'),
            independent_validation_claimed=False,
        ))
    return dict(schema=SCHEMA, frozen=True, stage='sanity', records=records,
                source_manifest=manifest_ref, fixed_source_count=4, test64_pixels_read=False,
                historical_exposure_disclosed=True, human_labels_created=False,
                model_or_metric_execution=False, automatic_sampling=False)


def final_bindings(reference, training_plan_ref):
    from .training import validate_plan
    document = read_bound(reference); plan = validate_plan(training_plan_ref)
    require(document.get('schema') == 'clfa_direction_independent_val4_source_bindings_v1'
            and document.get('frozen') is True and document.get('test_payloads_read') is False,
            'Frozen four-source independent validation bindings required')
    rows = document['records']; train = plan['records']
    require(len(rows) == 4 and all(r['split'] == 'val' for r in rows)
            and len({r['sample_id'] for r in rows}) == len({r['group_id'] for r in rows}) == 4,
            'Exactly the fixed four distinct val sources/groups required')
    require(not {r['sample_id'] for r in rows}.intersection(r['sample_id'] for r in train)
            and not {r['group_id'] for r in rows}.intersection(r['group_id'] for r in train),
            'Final source/group overlaps actual current training')
    for row in rows:
        verify_image_reference(row['A']); verify_image_reference(row['B'])
        source = row['Arow']['source']
        require(row['A'] == dict(path=source['image_path'], sha256=source['image_sha256'])
                and row['B'] == row['Brow']['image']
                and 'face_box_xyxy_norm' in source and 'source_roi' in source,
                'Final E preparation must use the exact own-A crop/ROI and display source')
    return document, plan


def prepare_final_E(reference, training_plan_ref, out):
    """Root-only separate E preprocessing; this function never samples G."""
    document, plan = final_bindings(reference, training_plan_ref)
    out = Path(out).resolve()
    require(out.parent == NAMESPACE.resolve(), 'Exclusive new final-E preparation namespace required')
    out.mkdir(exist_ok=False)
    report = dict(schema='clfa_direction_final_E_preparation_terminal_v1', completed=False,
        source_bindings=reference, training_plan=training_plan_ref, records=[],
        started_utc=datetime.now(timezone.utc).isoformat(), models_loaded=False, GPU_used=False,
        sampling_executed=False, new_C_images=0, optimizer_updates=0, numerical_scoring=False,
        full_A_used_only_by_separate_frozen_E_preparation=True, A_VAE_encodes=0)
    save_new(out / 'execution_plan.json', report)
    runtime = None
    try:
        from .runtime import Runtime
        runtime = Runtime(out / 'E_preparation_runtime', plan['assets'], load_farl=False)
        report.update(models_loaded=True, GPU_used=True)
        rows = []
        for row in document['records']:
            actual = runtime.extract_E(row['Arow'])
            ready = {k: row[k] for k in ('candidate_id', 'sample_id', 'group_id', 'split', 'A', 'B', 'teacher', 'source_history')}
            ready.update(motion_only=actual['motion_only'], E_preparation_receipt=actual['receipt'],
                         source_bindings=reference, independent_validation_claimed=True,
                         pristine_or_blind_validation_claimed=False)
            rows.append(ready); report['records'].append(dict(candidate_id=row['candidate_id'], **actual['receipt']))
        require(runtime.unet_calls == 0, 'Separate E preprocessing must make zero generator UNet calls')
        runtime.check_frozen()
        value = dict(schema=SCHEMA, frozen=True, stage='final', records=rows,
            source_bindings=reference, training_plan=training_plan_ref, fixed_source_count=4,
            test64_pixels_read=False, historical_exposure_disclosed=True,
            historical_attributes_relabelled_as_current_E=False, human_labels_created=False,
            separate_actual_frozen_E_preparation=True, automatic_sampling=False)
        save_new(out / 'sources.json', value)
        report['prepared_sources'] = binding(out / 'sources.json')
        validate_sources(report['prepared_sources'])
        report.update(completed=True, actual_generator_UNet_calls=0)
    except BaseException as error:
        report.update(completed=False, error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        if runtime is not None:
            report['actual_generator_UNet_calls'] = runtime.unet_calls
            try: runtime.close()
            except BaseException as error: report.update(completed=False, cleanup_error=str(error))
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save_new(out / 'terminal_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources'); parser.add_argument('--sources-sha256')
    parser.add_argument('--formal-manifest'); parser.add_argument('--formal-manifest-sha256')
    parser.add_argument('--freeze-sanity-out')
    parser.add_argument('--final-bindings'); parser.add_argument('--final-bindings-sha256')
    parser.add_argument('--training-plan'); parser.add_argument('--training-plan-sha256')
    parser.add_argument('--out'); parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.final_bindings:
        require(args.final_bindings_sha256 and args.training_plan and args.training_plan_sha256,
                'Explicit final-source and actual training-plan references required')
        selection = dict(path=str(Path(args.final_bindings).resolve()), sha256=args.final_bindings_sha256)
        training = dict(path=str(Path(args.training_plan).resolve()), sha256=args.training_plan_sha256)
        final_bindings(selection, training)
        import json
        if not args.execute:
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            print(json.dumps(dict(valid=True, models_loaded=False, GPU_used=False,
                actual_current_E_preparation_required=True, sampling_executed=False, metrics_computed=False)))
            return
        require(args.out, 'Root execution needs an exclusive final-E preparation output')
        done = prepare_final_E(selection, training, args.out)
        print(json.dumps(dict(completed=done['completed'], terminal=binding(Path(args.out) / 'terminal_report.json'),
                              new_C_images=0, optimizer_updates=0), ensure_ascii=False))
        raise SystemExit(0 if done['completed'] else 1)
    if args.freeze_sanity_out:
        require(args.formal_manifest and args.formal_manifest_sha256, 'Explicit formal LP provenance required')
        value = sanity_sources(dict(path=str(Path(args.formal_manifest).resolve()),
                                    sha256=args.formal_manifest_sha256))
        out = Path(args.freeze_sanity_out).resolve()
        require(out.parent == NAMESPACE.resolve(), 'Exclusive new evaluation source namespace required')
        out.mkdir(exist_ok=False)
        save_new(out / 'sources.json', value)
        ref = binding(out / 'sources.json')
        validate_sources(ref)
    else:
        require(args.sources and args.sources_sha256, 'Explicit frozen sources required')
        ref = dict(path=str(Path(args.sources).resolve()), sha256=args.sources_sha256)
        validate_sources(ref)
    import json
    print(json.dumps(dict(valid=True, sources=ref, models_loaded=False, GPU_used=False,
                          sampling_executed=False, metrics_computed=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
