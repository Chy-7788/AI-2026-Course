"""Copy verified completed formal071 chunks to a flat submission image directory.

Explicit execution only; never generates images or substitutes failed cases.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--chunk', action='append', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        print(json.dumps(dict(prepared_only=True, models_loaded=0, files_written=0)))
        return 0
    if not all((args.root, args.manifest, args.chunk, args.output)):
        parser.error('Explicit root/manifest/chunks/output required')
    root = args.root.resolve()
    if root != Path(__file__).resolve().parents[1]:
        raise ValueError('Run from the actual project root')
    sys.path.insert(0, str(root))
    from course.clfa_direction_sft_v1.formal071 import data as d, stages as s

    def checked_path(path):
        path = path if path.is_absolute() else root / path
        if not path.resolve().is_relative_to(root):
            raise ValueError('Path outside root')
        for ancestor in (path, *path.parents):
            if ancestor.is_symlink():
                raise ValueError('Symlink artifact or ancestor')
            if ancestor == root:
                break
        return path

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def bound(ref):
        path = checked_path(Path(ref['path']))
        if path.stat().st_size != ref['bytes'] or digest(path) != ref['sha256']:
            raise ValueError('SHA/size mismatch: ' + str(path))
        return path

    manifest_path = checked_path(args.manifest)
    if digest(manifest_path) != 'f182c8f0bc7acf1eb9e9795a4f50da389c7aee7f53fe20cc92d3be3b33d5db75':
        raise ValueError('Original frozen official manifest required')
    manifest = json.loads(manifest_path.read_text())
    expected = {row['id']: row for row in manifest['records']}
    ids = ['face_' + str(i).zfill(5) for i in range(1, 2001)]
    if list(expected) != ids:
        raise ValueError('Exact ordered 2000 IDs required')
    records = {}
    for directory in args.chunk:
        directory = checked_path(directory)
        stage = json.loads(checked_path(directory / 'stage.json').read_text())
        if (stage['kind'] != 'sample_071' or bound(stage['manifest']) != manifest_path
                or stage['source'] != manifest['source']
                or stage['configuration'] != dict(arm='071', adapter_enabled=True)):
            raise ValueError('Only matching completed 071 sample chunks')
        closures = sorted(directory.glob('closure_*.json'))
        if not closures:
            raise ValueError('Genuine stage closure required')
        closure = json.loads(checked_path(closures[-1]).read_text())
        if (not closure['operationally_closed'] or not closure['process_globals_restored']
                or closure['restoration_errors'] or closure['model_closure_status'] not in ('passed', 'not_loaded')
                or closure['failed'] or closure['incomplete'] or closure['unattempted']
                or closure['completed'] != len(stage['ids'])
                or [r['id'] for r in closure['rows']] != stage['ids']
                or any(r['status'] != 'completed' for r in closure['rows'])):
            raise ValueError('Incomplete/failed stage closure')
        seen = []
        for path in sorted(directory.glob('items/*/record.json')):
            path = checked_path(path)
            record = json.loads(path.read_text())
            key = record['id']
            seen.append(key)
            if key in records or key not in expected:
                raise ValueError('Duplicate or unexpected ID')
            if (record['status'] != 'completed' or record['arm'] != '071'
                    or record['input'] != expected[key]['input']
                    or record['checkpoint'] != manifest['model']['checkpoint']
                    or record['actual_UNet'] != 46 or record['actual_VAE_decodes'] != 1):
                raise ValueError('Incomplete/wrong protocol or input: ' + key)
            image = bound(record['artifacts']['image'])
            condition = s.read_test_condition(json.loads(bound(record['E_record']).read_text()),
                                              expected[key], manifest['model'])
            condition_sha = hashlib.sha256(str(('torch.float32', (1, 63))).encode()
                                           + condition.tobytes(order='C')).hexdigest()
            s.check_native_audit(json.loads(bound(record['artifacts']['audit']).read_text()),
                                 '071', condition_sha)
            from PIL import Image
            with Image.open(image) as decoded:
                decoded.load()
                if decoded.mode != 'RGB' or decoded.size != (512, 512):
                    raise ValueError('Native RGB512 required')
            records[key] = (image, record['artifacts']['image'], path)
        if seen != stage['ids']:
            raise ValueError('Exact stage own IDs required')
    if set(records) != set(ids):
        raise ValueError('All 2000 completed samples required; no fallback')
    output = checked_path(args.output)
    output.mkdir(exist_ok=False)
    lineage = []
    for key in ids:
        source, ref, record_path = records[key]
        target = output / (key + '.png')
        with source.open('rb') as inp, target.open('xb') as out:
            shutil.copyfileobj(inp, out)
        if digest(target) != ref['sha256']:
            raise ValueError('Copy mismatch')
        lineage.append(dict(id=key, source=ref, record=str(record_path.relative_to(root)),
                            record_sha256=digest(record_path)))
    with (output / 'assembly_lineage.json').open('x') as stream:
        json.dump(dict(completed=True, count=2000, generated_images=0,
                       manifest_sha256=digest(manifest_path), records=lineage), stream, indent=2)
    print(json.dumps(dict(completed=True, copied=2000, generated_images=0)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
