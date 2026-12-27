"""Independently verify official CSV payloads against all original native images.

Default performs no task IO. This is format/provenance validation, not scoring.
"""
import argparse
import base64
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import traceback

TEST_SHA = '826404dad32fddba3c50e9aeb6c57b12d653d6b432015428714fb814991239c6'


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('submission', 'test', 'images', 'report', 'decoded-images'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        print(json.dumps(dict(prepared_only=True, models_loaded=0, files_written=0)))
        return 0
    need(all((args.submission, args.test, args.images, args.report)),
         'Explicit submission/test/native-images/report paths required')
    need(not args.report.exists() and not args.report.is_symlink(), 'Exclusive new report')
    report = dict(completed=False, started_utc=datetime.now(timezone.utc).isoformat(),
                  source_sha256=sha(Path(__file__)), models_loaded=0, scores_computed=False,
                  rows=[], automatic_followup=False)
    try:
        from PIL import Image, __version__ as pillow_version
        need(sha(args.test) == TEST_SHA, 'Exact official test.csv required')
        with args.test.open(encoding='utf-8-sig', newline='') as stream:
            test = csv.DictReader(stream, strict=True)
            need(test.fieldnames == ['id', 'image_path'], 'Official test mapping header')
            expected = list(test)
        ids = ['face_' + str(i).zfill(5) for i in range(1, 2001)]
        need([r['id'] for r in expected] == ids, 'Exact 2000 IDs and official order')
        images = {}
        for path in args.images.iterdir():
            if path.is_file() and path.suffix.lower() in ('.png', '.jpg', '.jpeg'):
                need(not path.is_symlink() and path.stem not in images, 'No image alias or duplicate ID')
                images[path.stem] = path
        need(set(images) == set(ids), 'Native directory must contain exactly all 2000 IDs')
        if args.decoded_images is not None:
            need(not args.decoded_images.exists() and not args.decoded_images.is_symlink(),
                 'Exclusive decoded-payload directory')
            args.decoded_images.mkdir()
        report.update(submission_sha256=sha(args.submission), test_sha256=TEST_SHA,
                      pillow_version=pillow_version, full_denominator=2000,
                      decoded_directory=str(args.decoded_images) if args.decoded_images else None)
        with args.submission.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, strict=True)
            need(next(reader) == ['id', 'image_b64'], 'Exact id,image_b64 header')
            for index, row in enumerate(reader):
                need(index < 2000 and len(row) == 2, 'Exactly 2000 two-field rows')
                image_id, encoded = row
                need(image_id == ids[index], 'Exact ID order, no duplicates or missing rows')
                need(len(encoded) <= 80000, 'Base64 length exceeds official limit')
                payload = base64.b64decode(encoded, validate=True)
                need(base64.b64encode(payload).decode('ascii') == encoded,
                     'Canonical base64 encoding required')
                need(len(payload) <= 60000, 'JPEG bytes exceed official limit')
                with Image.open(io.BytesIO(payload)) as image:
                    image.load()
                    need(image.format == 'JPEG' and image.mode == 'RGB' and image.size == (256, 256),
                         'Actual decoded RGB256 JPEG required')
                path = images[image_id]
                with Image.open(path) as native:
                    native.load()
                    need(native.mode == 'RGB' and native.size == (512, 512),
                         'Original actual native RGB512 output required')
                    repacked = io.BytesIO()
                    native.convert('RGB').resize((256, 256), Image.Resampling.LANCZOS).save(
                        repacked, format='JPEG', quality=75, optimize=True)
                need(payload == repacked.getvalue(),
                     'Payload must exactly match official packaging of this own native image')
                if args.decoded_images is not None:
                    with (args.decoded_images / (image_id + '.jpg')).open('xb') as target:
                        target.write(payload)
                report['rows'].append(dict(id=image_id, image_path=expected[index]['image_path'],
                    native_path=str(path), native_sha256=sha(path), jpeg_bytes=len(payload),
                    jpeg_sha256=hashlib.sha256(payload).hexdigest(), base64_chars=len(encoded)))
        need(len(report['rows']) == 2000, 'Missing submission rows')
        report.update(completed=True, rows_verified=2000,
                      unique_native_images=len({r['native_sha256'] for r in report['rows']}),
                      unique_submitted_payloads=len({r['jpeg_sha256'] for r in report['rows']}))
    except Exception as error:
        report.update(error=repr(error), traceback=traceback.format_exc(),
                      rows_verified=len(report['rows']))
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    with args.report.open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(completed=report['completed'], rows_verified=report['rows_verified'],
                          error=report.get('error'), report=str(args.report))))
    return 0 if report['completed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
