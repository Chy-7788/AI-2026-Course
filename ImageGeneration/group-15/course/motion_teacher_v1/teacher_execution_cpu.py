"""Read-only producer provenance for CPU diagnostics, NEVER SFT authorization.

Student training deliberately keeps its frozen, narrower validator unchanged.
This module accepts the separately reviewed aligned control only for measurement.
"""
import math
from pathlib import Path

from .student_contract import (
    ROOT, EXECUTION_SCHEMA, RECEIPT_SCHEMA, SPLIT_SHA, TEACHER_COMMIT, TEACHER_WEIGHT_SPECS,
    binding, check_file, current_run_path, normalize_candidate_ledger, read_bound, require,
    validate_execution as validate_original_execution, _not_fixture,
)

CROP_WEIGHT_SPECS = (
    ("det_10g.onnx",16923827,"5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"),
    ("2d106det.onnx",5030888,"f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf"),
    ("landmark.onnx",114666491,"31d22a5041326c31f19b78886939a634a5aedcaa5ab8b9b951a1167595d147db"),
)


def checked_weights(weights,specs):
    require(isinstance(weights,list) and len(weights)==len(specs),"Every pinned weight must be bound")
    named={Path(v["path"]).name:v for v in weights}
    require(len(named)==len(weights),"No duplicate weight files")
    for name,size,digest in specs:
        reference=named[name]
        require(reference["sha256"]==digest and Path(reference["path"]).stat().st_size==size,
                "Pinned weight metadata differs")
        check_file(reference)


def validate_execution(reference):
    """Return raw execution + normalized copies for diagnostics, not teachers."""
    terminal_path=current_run_path(reference["path"])
    execution=read_bound(reference)
    if execution.get("protocol",{}).get("schema")=="motion_teacher_absolute_centered_v1":
        return validate_original_execution(reference)
    _not_fixture(execution)
    from .generate_aligned_pilot import protocol
    arm=execution.get("protocol",{}).get("arm")
    require(arm in ("crop_only","crop_closure"),"A named eight-candidate aligned control arm required")
    require(execution.get("schema")==EXECUTION_SCHEMA and execution.get("completed") is True
            and execution.get("protocol")==protocol(arm) and execution.get("code_commit")==TEACHER_COMMIT
            and execution.get("actual_training_updates")==0 and execution.get("optimizer_created") is False,
            "Actual completed aligned frozen execution required for CPU diagnostics")
    code=execution["producer_code"]
    require(Path(code["path"]).absolute()==(ROOT/"course/motion_teacher_v1/generate_aligned_pilot.py").absolute()
            and code==binding(ROOT/"course/motion_teacher_v1/generate_aligned_pilot.py"),
            "Only the exact independently reviewed aligned producer may be diagnosed")
    check_file(code)
    before=execution.get("frozen_state_before")
    require(isinstance(before,str) and len(before)==64 and all(c in "0123456789abcdef" for c in before)
            and execution.get("frozen_state_after")==before and execution.get("frozen_weights_unchanged") is True,
            "Actual teacher before/after fingerprints must match")
    plan=read_bound(execution["input_plan"])
    _not_fixture(plan)
    require(plan["split"]["sha256"]==SPLIT_SHA,"Original immutable input split required")
    split=read_bound(plan["split"])
    train={r["sample_id"]:r for r in split["records"] if r["split"]=="train"}
    rows=normalize_candidate_ledger(execution,plan)
    execution_plan_ref=binding(terminal_path.parent/"execution_plan.json")
    require(read_bound(execution_plan_ref)==dict(input_plan=execution["input_plan"],producer_code=code,
                                               protocol=execution["protocol"]),"Actual execution-plan binding differs")
    checked_weights(execution["teacher_weights"],TEACHER_WEIGHT_SPECS)
    checked_weights(execution["crop_weights"],CROP_WEIGHT_SPECS)
    spec=read_bound(execution["crop_weights_verification"])
    require(spec.get("schema")=="motion_teacher_crop_weights_verified_v1" and spec.get("verified") is True
            and spec.get("sha256_by_name")=={name:digest for name,_,digest in CROP_WEIGHT_SPECS}
            and spec.get("size_by_name")=={name:size for name,size,_ in CROP_WEIGHT_SPECS},
            "Actual fixed-revision crop-weight verification required")
    require(execution.get("crop_config")==dict(dsize=512,scale=2.3,vx_ratio=0.,vy_ratio=-.125,
                                              flag_do_rot=False,det_thresh=.5,CPU_only=True),"Frozen crop policy differs")
    providers=execution.get("crop_session_providers",{})
    require(set(providers)=={"detection","landmark_2d_106","landmark203"}
            and all(v==["CPUExecutionProvider"] for v in providers.values()),"Every crop session must be CPU")
    expected={p["candidate_id"]:p for p in plan["pairs"]}
    for cid,row in rows.items():
        require(row["sample_id"] in train,"Motion input must belong to original train split")
        preparation=read_bound(expected[cid]["existing_prepared"])
        require(preparation.get("source_sha256")==train[row["sample_id"]]["source_sha256"]
                and preparation.get("source_512_sha256")==row["source_motion_image"]["sha256"]
                and Path(preparation["source_512_path"]).absolute()==Path(row["source_motion_image"]["path"]).absolute(),
                "Actual train motion input preparation differs")
        check_file(row["source_motion_image"])
        check_file(row["internal_identity"])
        if row["status"]=="failed":
            continue
        receipt=read_bound(row["receipt"])
        _not_fixture(receipt)
        require(receipt.get("schema")==RECEIPT_SCHEMA and receipt.get("teacher_kind")=="frozen_motion_transfer"
                and receipt.get("teacher_engine")=="LivePortrait" and receipt.get("producer_plan")==execution_plan_ref
                and receipt.get("candidate_id")==cid and receipt.get("sample_id")==row["sample_id"]
                and receipt.get("source_motion_image")==row["source_motion_image"]
                and receipt.get("internal_identity")==row["internal_identity"]
                and receipt.get("protocol")==execution["protocol"]
                and receipt.get("teacher_weights")==execution["teacher_weights"]
                and receipt.get("crop_weights")==execution["crop_weights"]
                and receipt.get("actual_training_updates")==0 and receipt.get("optimizer_created") is False,
                "Actual aligned candidate provenance differs")
        require(receipt.get("output")==row["output"]==receipt.get("raw_output")
                and receipt.get("resolution")==[512,512]
                and row["output"]["sha256"] not in (row["source_motion_image"]["sha256"],row["internal_identity"]["sha256"]),
                "Actual generated native crop required")
        for key in ("output","A_crop","T_crop","crop_diagnostic"):
            check_file(receipt[key])
        closure=receipt["closure"]
        a_eye,a_lip=closure["A_eye_opening_ratio"],closure["A_lip_opening_ratio"]
        t_eye,t_lip=closure["T_eye_opening_ratio"],closure["T_lip_opening_ratio"]
        require(all(isinstance(v,list) and len(v)==1 and isinstance(v[0],list)
                    for v in (a_eye,a_lip,t_eye,t_lip))
                and len(a_eye[0])==len(t_eye[0])==2 and len(a_lip[0])==len(t_lip[0])==1
                and all(math.isfinite(x) and x>=0 for v in (a_eye,a_lip,t_eye,t_lip) for x in v[0]),
                "Actual finite original203 opening ratios required")
        eye=arm=="crop_closure" and all(v<=.18 for v in a_eye[0])
        lip=arm=="crop_closure" and a_lip[0][0]<=.05
        require(closure.get("eye_applied") is eye and closure.get("lip_applied") is lip,
                "Actual closure application differs from frozen arm thresholds")
        for key,applied,values in (("combined_eye_ratio",eye,t_eye[0]+[a_eye[0][0]]),
                                   ("combined_lip_ratio",lip,t_lip[0]+a_lip[0])):
            combined=closure.get(key)
            require((not applied and combined is None) or (applied and isinstance(combined,list)
                    and len(combined)==1 and len(combined[0])==len(values)
                    and all(abs(x-y)<1e-6 for x,y in zip(combined[0],values))),
                    "Recorded retarget inputs differ from actual T/A203 ratio semantics")
    return execution,rows
