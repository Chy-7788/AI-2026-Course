"""Fetch only the five human teacher weights, pinned to upstream LFS digests."""
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path('/home/jihb/人工智能大作业')
REV = '82a4fa6735ca58432b6ce39301b4b9ee066dea47'
FILES = [
 ('base_models/appearance_feature_extractor.pth', 3387959, '5279bb8654293dbdf327030b397f107237dd9212fb11dd75b83dfb635211ceb5'),
 ('base_models/motion_extractor.pth', 112545506, '251e6a94ad667a1d0c69526d292677165110ef7f0cf0f6d199f0e414e8aa0ca5'),
 ('base_models/spade_generator.pth', 221813590, '4780afc7909a9f84e24c01d73b31a555ef651521a1fe3b2429bd04534d992aee'),
 ('base_models/warping_module.pth', 182180086, '2f61a6f265fe344f14132364859a78bdbbc2068577170693da57fb96d636e282'),
 ('retargeting_models/stitching_retargeting_module.pth', 2393098, '3652d5a3f95099141a56986aaddec92fadf0a73c87a20fac9a2c07c32b28b611'),
]

def fetch(spec):
    relative, size, expected = spec
    assert len(expected) == 64
    target = ROOT / 'weights/motion_teacher/liveportrait' / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://hf-mirror.com/KlingTeam/LivePortrait/resolve/{REV}/liveportrait/{relative}'
    if target.exists():
        assert target.stat().st_size == size
        assert hashlib.sha256(target.read_bytes()).hexdigest() == expected
        return dict(path=str(target), sha256=expected, bytes=size, reused=True, url=url)
    partial = target.with_suffix('.pth.partial')
    if partial.exists():
        raise RuntimeError('Preserve existing partial and choose a fresh run: '+str(partial))
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(25, 90)) as r:
        r.raise_for_status()
        with partial.open('xb') as f:
            for chunk in r.iter_content(2**20):
                if chunk:
                    f.write(chunk)
                    digest.update(chunk)
    actual = digest.hexdigest()
    assert partial.stat().st_size == size, (relative, 'size', partial.stat().st_size)
    assert actual == expected, (relative, 'sha256', actual)
    partial.replace(target)
    row = dict(path=str(target), sha256=actual, bytes=size, reused=False, url=url)
    print(json.dumps(row), flush=True)
    return row

if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(fetch, FILES))
    receipt = dict(schema='motion_teacher_weight_download_v1',
        completed=True, saved_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        upstream_repository='KlingTeam/LivePortrait', revision=REV,
        distribution_endpoint='https://hf-mirror.com',
        source_note='Mirror recommended in official README; digest matches retrieved upstream LFS metadata. Not a direct Hugging Face download.',
        model_files=rows, total_bytes=sum(r['bytes'] for r in rows),
        inference_executed=False, actual_training_updates=0)
    out=ROOT/'outputs/course/motion_teacher_v1/install001'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'weights_receipt.json').open('x') as f:
        json.dump(receipt,f,indent=2)
    print('ALL_FIVE_WEIGHTS_VERIFIED', flush=True)
