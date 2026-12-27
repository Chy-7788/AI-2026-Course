"""CPU metadata adapter for real-reference candidate shards; no model imports."""
import json
import importlib.util
from pathlib import Path
from .candidate_contract import ROOT, require, sha, validate_plan, completed_receipts, safe_id

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def ref(path):
    p=Path(path)
    return {"path":str(p),"sha256":sha(p)}

def write_new(path, value):
    p=Path(path)
    with p.open("x",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")

def load_batch(run_dir, expected_plan_sha, start=0, limit=16):
    run=Path(run_dir).resolve(strict=True)
    require(run.is_relative_to(ROOT.resolve()),"Run outside project")
    require(start>=0 and 1<=limit<=16,"Review batch is at most16 fixed selected pairs")
    plan_path=run/"plan.json"
    plan,sources,targets=validate_plan(plan_path,expected_plan_sha)
    selection_path=run/"selection.json"
    selection=load(selection_path)
    require(selection.get("schema")=="ab_candidate_shard_v1" and selection.get("mode")=="candidate"
            and selection["plan_sha256"]==expected_plan_sha and selection.get("actual_updates")==0
            and selection.get("accepted_Xprime_count")==0,"Unexpected candidate selection contract")
    planned={p["pair_id"]:p for p in plan["pairs"]}
    selected=selection["selected_pair_ids"]
    require(len(selected)==len(set(selected)) and all(p in planned for p in selected),"Unplanned/duplicate selected pair")
    ids=selected[start:start+limit]
    require(bool(ids),"Empty selected batch")
    shard_paths=[run]+[Path(p).resolve(strict=True) for p in selection.get("completed_shards",[])]
    require(len(set(shard_paths))==len(shard_paths),"Duplicate input shard")
    # A later retry may change its explicit invalid-frame policy. Validate each
    # shard with its own immutable metadata contract, never reinterpret an old
    # attempt through the newest runtime constants.
    completed={}
    for shard in shard_paths:
        shard_selection=load(shard/"selection.json")
        contract_path=shard/"source_snapshot/course/ab_condition_v1/candidate_contract.py"
        contract_sha=shard_selection["code_hashes"]["course/ab_condition_v1/candidate_contract.py"]
        require(sha(contract_path)==contract_sha,"Archived metadata contract changed")
        spec=importlib.util.spec_from_file_location("candidate_metadata_"+contract_sha,contract_path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        found=module.completed_receipts([shard],plan,expected_plan_sha,shard_selection["code_hashes"],root=ROOT)
        require(not (set(found)&set(completed)),"Duplicate successful attempts across supplied shards")
        completed.update(found)
    summary_path=run/"summary.json"
    summary=load(summary_path) if summary_path.is_file() else None
    log={}
    if (run/"records.jsonl").is_file():
        for line in (run/"records.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r=json.loads(line);require(r["pair_id"] not in log,"Duplicate generation record")
                log[r["pair_id"]]=r
    if summary:
        require(summary["plan_sha256"]==expected_plan_sha and summary.get("actual_updates")==0,
                "Summary plan/update mismatch")
        for r in summary.get("records",[]):
            log.setdefault(r["pair_id"],r)
    rows=[]
    for pid in ids:
        pair=planned[pid];a=sources[pair["sample_id"]];b=targets[pair["target_id"]]
        row={**pair,"plan_index":next(i for i,p in enumerate(plan["pairs"]) if p["pair_id"]==pid),
             "attempt_run":str(run),"source":a,"reference":b,"accepted_Xprime":False,"actual_updates":0,
             "status":"not_ready","error":"No completed generation receipt"}
        if pid in completed:
            binding=completed[pid];receipt=load(binding["receipt_path"])
            require(Path(receipt["source_path"]).resolve()==Path(a["image_path"]).resolve()
                    and Path(receipt["target_path"]).resolve()==Path(b["image_path"]).resolve(),
                    "Receipt A/B path binding mismatch")
            row.update(status="generated",error="",receipt=receipt,receipt_binding=binding,
                       output={"path":receipt["output_path"],"sha256":receipt["output_sha256"]})
        elif pid in log:
            row.update(status=log[pid].get("status","exception"),error=str(log[pid].get("error") or ""),
                       generation_record=log[pid])
        else:
            fp=run/safe_id(pid)/"failure_receipt.json"
            if fp.is_file():
                fail=load(fp);row.update(status=fail.get("status","exception"),
                    error=str(fail.get("error") or ""),generation_record=fail)
        rows.append(row)
    return {"schema":"candidate_review_batch_v1","run_dir":str(run),"plan":ref(plan_path),
            "selection":ref(selection_path),"summary":ref(summary_path) if summary else None,
            "selection_start":start,"selection_limit":limit,"selected_pair_ids":ids,
            "total_shard_selected":len(selected),"records":rows,
            "actual_updates":0,"accepted_Xprime_count":0,"reference_role":"real_user_train_image",
            "test_pixels_read":False,"CPU_only":True}

def require_image(path,digest):
    from PIL import Image
    p=Path(path);require(sha(p)==digest,"Image hash changed: "+str(p))
    with Image.open(p) as im:
        require(im.mode=="RGB" and im.size==(512,512),"Expected recorded RGB512")
        return im.copy()

