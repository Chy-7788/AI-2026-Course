"""Explicit formal test071 stages. Default is source-only, zero task IO/models.

No stage queues its successor. --source-info prints reviewed bundle references.
--dataset-root contains the images/ directory named verbatim by official CSV.
"""
from __future__ import annotations
import argparse
import json
from . import data as d


def main(argv=None):
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('action',nargs='?',choices=('freeze-inputs','crop','extract-E','sample'))
    p.add_argument('--source-info',action='store_true')
    p.add_argument('--source-digest')
    p.add_argument('--metadata-dir'); p.add_argument('--dataset-root'); p.add_argument('--out')
    p.add_argument('--manifest'); p.add_argument('--manifest-sha')
    p.add_argument('--upstream',action='append',default=[])
    p.add_argument('--start',type=int,default=0); p.add_argument('--count',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--arm',choices=('G0','071'),default='071')
    a=p.parse_args(argv)
    if a.action is None:
        d.need(a.arm=='071' and not any((a.source_digest,a.metadata_dir,a.dataset_root,a.out,a.manifest,a.manifest_sha,a.upstream,a.start,a.count,a.resume)),'Default accepts no stage arguments')
        print(json.dumps(d.source_lock() if a.source_info else dict(prepared_only=True,task_artifact_reads=0,
            models_loaded=0,network_calls=0,files_written=0,training_updates=0,automatic_followup=False)))
        return 0
    d.need(not a.source_info and a.source_digest==d.source_lock()['sha256'] and a.out,'Exact reviewed source digest and explicit output')
    d.need(a.action=='sample' or a.arm=='071','Explicit G0 arm applies only to native sampling')
    if a.action=='freeze-inputs':
        d.need(a.metadata_dir and a.dataset_root and not any((a.manifest,a.manifest_sha,a.upstream,a.start,a.count,a.resume)),'Explicit CSV/dataset roots; no model/resume arguments')
        result=d.freeze_inputs(a.metadata_dir,a.dataset_root,a.out)
    else:
        d.need(a.manifest and a.manifest_sha and a.count and not any((a.metadata_dir,a.dataset_root)),'Explicit frozen manifest/SHA and bounded slice')
        manifest_ref=d.bind(a.manifest); d.need(manifest_ref['sha256']==a.manifest_sha,'Actual frozen manifest SHA')
        from . import stages
        if a.action=='crop':
            d.need(not a.upstream,'Crop has no E/G upstream')
            result=stages.crop(manifest_ref,a.out,a.start,a.count,resume=a.resume)
        else:
            d.need(a.upstream,'Explicit completed own upstream stages')
            worker=stages.extract if a.action=='extract-E' else stages.sample
            if a.action=='sample':
                result=worker(manifest_ref,a.out,a.upstream,a.start,a.count,resume=a.resume,arm=a.arm)
            else: result=worker(manifest_ref,a.out,a.upstream,a.start,a.count,resume=a.resume)
    print(json.dumps(dict(result=result,training_updates=0,automatic_followup=False)))
    return 0


if __name__=='__main__': raise SystemExit(main())
