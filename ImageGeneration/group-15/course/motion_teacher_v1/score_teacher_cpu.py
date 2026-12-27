"""CPU current-image E63/ArcFace diagnostics; no FaceNet or acceptance labels.

Each A and C uses its own full-frame-to256 image and fresh official MP ROI.
Failed candidates/detections remain visible; scores never construct Xprime.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

from .student_contract import (
    ROOT, binding, check_file, current_run_path, read_bound, require, sha,
)
from .teacher_execution_cpu import validate_execution
from course.single_source_sft_v1.common import write

TASK_SHA = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def image_requests(rows):
    images = {}
    for row in rows.values():
        image_id = "A_" + row["sample_id"]
        source = row["source_motion_image"]
        item = dict(image_id=image_id, role="A", path=source["path"], sha256=source["sha256"])
        require(image_id not in images or images[image_id] == item, "Repeated A input bytes differ")
        images[image_id] = item
        if row["status"] == "generated":
            images["C_"+row["candidate_id"]] = dict(image_id="C_"+row["candidate_id"], role="C", **row["output"])
    return list(images.values())


def cosine(a, b):
    require(len(a) == len(b) and len(a) > 0, "Matched nonempty vectors required")
    require(all(math.isfinite(float(x)) for x in list(a)+list(b)), "Nonfinite vector")
    norms = math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(x*x for x in b))
    require(norms > 1e-8, "Nonzero vectors required")
    return max(-1., min(1., sum(x*y for x,y in zip(a,b))/norms))


def arcface_stage(reference, out, attributes_python):
    """Original uint8 ONNX evaluator in its existing CPU environment."""
    import numpy as np
    import torch
    from PIL import Image
    from course.evaluation.identity_arcface import ArcFaceEvaluator
    from course.identity_geometry_probe_v1.arcface_bridge import MPWorkerClient
    request = read_bound(reference)
    require(request["schema"] == "motion_teacher_CPU_image_request_v1", "Wrong image request schema")
    _, rows = validate_execution(request["execution"])
    require(request["images"] == image_requests(rows), "Requested images differ from actual complete teacher ledger")
    out = current_run_path(out)
    out.mkdir(parents=True, exist_ok=False)
    require(not torch.cuda.is_initialized(), "CPU stage must not initialize CUDA")
    torch.set_num_threads(2)
    evaluator = ArcFaceEvaluator()
    require(evaluator.session.get_providers() == ["CPUExecutionProvider"], "ArcFace CPU ONNX required")
    measurements = []
    with MPWorkerClient(attributes_python=attributes_python) as detector:
        for item in request["images"]:
            result = dict(item, status="measurement_failed", embedding=None)
            try:
                check_file(item)
                with Image.open(item["path"]) as image:
                    require(image.mode == "RGB" and image.size == (512, 512), "Bound RGB512 required")
                    rgb = np.asarray(image).copy()
                pixels = torch.from_numpy(rgb).permute(2,0,1)[None].float()/255.
                found = detector.detect(pixels)
                result["current_image_detection"] = found
                require(found["status"] == "ok", "Fresh fullframe MP5 detection unavailable")
                value = evaluator(rgb, found["five_points_xy_pixels"])
                require(value.shape == (512,) and bool(np.isfinite(value).all()), "Invalid ArcFace embedding")
                result.update(status="measured", embedding=value.tolist())
            except Exception as error:
                result["error"] = type(error).__name__+": "+str(error)
            measurements.append(result)
        handshake = detector.handshake
    write(out/"embeddings.json", dict(schema="motion_teacher_current_image_ArcFace_v1", completed=True,
        request=reference, records=measurements, detector_handshake=handshake,
        model=binding(ROOT/"weights/arcface/w600k_mbf.onnx"),
        evaluator_code=binding(ROOT/"course/evaluation/identity_arcface.py"),
        providers=evaluator.session.get_providers(), GPU_used=False, CUDA_initialized=torch.cuda.is_initialized(),
        preprocessing="fresh own fullframe MP5; original cv2 uint8 warpAffine112; RGB normalized127.5",
        identity_threshold=None, privacy_certified=False, automatic_acceptance=False))


def measure_current_attributes(item, out, E, attributes_python):
    import numpy as np
    import torch
    from PIL import Image
    from course.models.nonidentity_deca import axis_angle_to_matrix
    out.mkdir(parents=True, exist_ok=False)
    result = dict(input=item, status="measurement_failed", features=None, roi=None,
        fullframe_box=[0.,0.,1.,1.], fresh_current_image_ROI=True, A_ROI_reused=False)
    try:
        check_file(item)
        with Image.open(item["path"]) as image:
            require(image.mode == "RGB" and image.size == (512,512), "Bound RGB512 required")
            # Every image uses the same fullframe operator, never the A head box.
            small = image.transform((256,256), Image.Transform.EXTENT, (0.,0.,512.,512.),
                                    resample=Image.Resampling.BILINEAR)
        crop = out/"fullframe256.png"
        small.save(crop)
        result["fullframe256"] = binding(crop)
        command = [str(attributes_python), "-B", str(ROOT/"course/diffusion_sft_v1/score_roi.py"),
                   "--image",str(crop),"--input-sha256",sha(crop),
                   "--task",str(ROOT/"weights/mediapipe/face_landmarker_float16_v1.task"),
                   "--out",str(out/"roi.json")]
        process = subprocess.run(command, cwd=ROOT, env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),
                                 capture_output=True,text=True,timeout=60)
        write(out/"roi_process.json", dict(command=command,returncode=process.returncode,
              stdout=process.stdout[-4000:],stderr=process.stderr[-4000:]))
        roi = json.loads((out/"roi.json").read_text()) if (out/"roi.json").is_file() else {}
        result.update(detected_face_count=roi.get("face_count"), roi=roi.get("roi"))
        require(process.returncode == 0 and roi.get("completed") is True and roi.get("face_count") == 1,
                "Exactly one fresh current-image face required: "+str(roi.get("reason", "ROI unavailable")))
        tensor = torch.from_numpy(np.asarray(small).copy()).permute(2,0,1)[None].float()/255.
        with torch.no_grad():
            value = E(tensor, roi["roi"])
            valid = bool(value["geometry_valid"].all()) and float(value["presence_logit"].item()) > 0
            require(valid and all(bool(torch.isfinite(value[k]).all()) for k in ("expression","head","geometry")),
                    "Invalid geometry, E features or face presence")
            features = dict(expression=value["expression"][0].tolist(),
                head_rotation_matrix=axis_angle_to_matrix(value["head"])[0].flatten().tolist(),
                geometry=value["geometry"][0].tolist())
        result.update(status="measured", features=features, geometry_valid=True,
                      presence_logit=float(value["presence_logit"].item()))
    except Exception as error:
        result["error"] = type(error).__name__+": "+str(error)
    write(out/"measurement.json", result)
    return result


def own_roi_head_diagnostic(request, measurements, rows, E, out):
    """Auxiliary crop sensitivity; primary fullframe features remain untouched."""
    import numpy as np
    import torch
    from PIL import Image
    from course.models.nonidentity_deca import axis_angle_to_matrix
    from .audit_teacher_pose_cpu import angle
    diagnostic=dict(schema="motion_teacher_DECA_ownROI_head_sensitivity_v1",completed=True,
        execution=request["execution"],images={},records=[],primary_metrics_replaced=False,
        officially_calibrated_DECA_crop=False,independent_ground_truth=False,
        preprocessing="each image own fresh MP ROI width/height x1.5; unrotated PIL bilinear256; zero outside frame",
        GPU_used=False,actual_training_updates=0,automatic_acceptance=False)
    for item in request["images"]:
        result=dict(input=item,status="measurement_failed",cropped_head_rotation_matrix=None)
        try:
            measured=measurements[item["image_id"]]
            require(measured["status"]=="measured","Retained current-image E/ROI failure")
            roi=measured["roi"]
            width,height=1.5*roi["width"],1.5*roi["height"]
            xc,yc=roi["x_center"],roi["y_center"]
            extent=[512*(xc-width/2),512*(yc-height/2),512*(xc+width/2),512*(yc+height/2)]
            with Image.open(item["path"]) as image:
                cropped=image.transform((256,256),Image.Transform.EXTENT,extent,resample=Image.Resampling.BILINEAR)
            tensor=torch.from_numpy(np.asarray(cropped).copy()).permute(2,0,1)[None].float()/255.
            with torch.no_grad():
                rotation=axis_angle_to_matrix(E.deca(tensor)[:,50:53])[0].numpy()
            require(bool(np.isfinite(rotation).all()),"Nonfinite cropped DECA pose")
            full=np.asarray(measured["features"]["head_rotation_matrix"]).reshape(3,3)
            result.update(status="measured",fullframe_head_rotation_matrix=full.tolist(),
                cropped_head_rotation_matrix=rotation.tolist(),crop_extent_xyxy_pixels=extent,
                fullframe_to_ownROI_sensitivity_degrees=angle(full,rotation))
        except Exception as error:
            result["error"]=type(error).__name__+": "+str(error)
        diagnostic["images"][item["image_id"]]=result
    for cid,row in rows.items():
        result=dict(candidate_id=cid,sample_id=row["sample_id"],generation_status=row["status"],
            fullframe_head_degrees=None,ownROI_head_degrees=None)
        if row["status"]=="generated":
            a=diagnostic["images"]["A_"+row["sample_id"]]
            c=diagnostic["images"]["C_"+cid]
            if a["status"]==c["status"]=="measured":
                result.update(fullframe_head_degrees=angle(a["fullframe_head_rotation_matrix"],c["fullframe_head_rotation_matrix"]),
                    ownROI_head_degrees=angle(a["cropped_head_rotation_matrix"],c["cropped_head_rotation_matrix"]))
        diagnostic["records"].append(result)
    write(out/"ownROI_head_diagnostic.json",diagnostic)
    return binding(out/"ownROI_head_diagnostic.json")


def score(reference, out, attributes_python, own_roi_head=False):
    import torch
    from course.ab_condition_v1.candidate_score import attribute_metrics
    from course.models.geometry_affine_dp2_v1 import FullGeometryAttributesV1
    from course.models.native_relearn_utils_v1 import fp
    execution, rows = validate_execution(reference)
    out = current_run_path(out)
    out.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(2)
    require(not torch.cuda.is_initialized(), "CPU E scorer must not initialize CUDA")
    request = dict(schema="motion_teacher_CPU_image_request_v1", execution=reference, images=image_requests(rows))
    write(out/"image_requests.json", request)
    report = dict(schema="motion_teacher_current_image_CPU_diagnostics_v1", completed=False,
        execution=reference, scorer=binding(__file__), planned_candidates=len(rows),
        generated=execution["generated"], failed=execution["failed"], unattempted=execution["unattempted"],
        records=[dict(candidate_id=r["candidate_id"],sample_id=r["sample_id"],generation_status=r["status"],
                      generation_error=r.get("error"),E_metrics=None,ArcFace_C_A=None,errors=[])
                 for r in rows.values()], measurements={}, global_errors=[],
        actual_training_updates=0, accepted_Xprime_count=0, automatic_acceptance=False,
        naturalness_verified=False, privacy_certified=False, thresholds_calibrated=False,
        FaceNet_loaded=False, FaceNet_used_for_screening=False, FaceNet_reserved_for_final_crosscheck=True,
        E_same_model_as_student_condition=True, E_independent_quality_ground_truth=False,
        own_current_image_ROI_for_each_A_and_C=True, A_crop_or_alignment_reused_for_C=False,
        diagnostic_validation_authorizes_student_training=False,
        test_pixels_read=False, GPU_used=False)
    try:
        require(sha(ROOT/"weights/mediapipe/face_landmarker_float16_v1.task") == TASK_SHA, "MP task changed")
        E = FullGeometryAttributesV1().cpu().eval().requires_grad_(False)
        report["E_fingerprint_before"] = fp(E)
        for item in request["images"]:
            report["measurements"][item["image_id"]] = measure_current_attributes(
                item, out/"attributes"/item["image_id"], E, attributes_python)
        if own_roi_head:
            report["ownROI_head_diagnostic"]=own_roi_head_diagnostic(request,report["measurements"],rows,E,out)
        report["E_fingerprint_after"] = fp(E)
        require(report["E_fingerprint_before"] == report["E_fingerprint_after"]
                and all(not p.requires_grad and p.grad is None for p in E.parameters()), "Frozen E changed")
        for record in report["records"]:
            if record["generation_status"] != "generated":
                continue
            a = report["measurements"]["A_"+record["sample_id"]]
            c = report["measurements"]["C_"+record["candidate_id"]]
            if a["status"] == c["status"] == "measured":
                try:
                    record["E_metrics"] = attribute_metrics(a["features"],c["features"])
                except Exception as error:
                    record["errors"].append("E comparison: "+str(error))
            else:
                record["errors"].append("E unavailable: "+a["status"]+" / "+c["status"])
    except Exception as error:
        report["global_errors"].append("E: "+type(error).__name__+": "+str(error))
        report["E_traceback"] = traceback.format_exc()
    command = [str(ROOT/".envs/course/bin/python"),"-B","-m","course.motion_teacher_v1.score_teacher_cpu",
        "--arcface-request",str(out/"image_requests.json"),"--request-sha256",sha(out/"image_requests.json"),
        "--out",str(out/"arcface"),"--attributes-python",str(attributes_python)]
    try:
        process = subprocess.run(command,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),
                                 capture_output=True,text=True,timeout=max(60,60*len(request["images"])))
        write(out/"arcface_process.json",dict(command=command,returncode=process.returncode,
              stdout=process.stdout[-8000:],stderr=process.stderr[-8000:]))
        require(process.returncode == 0, "ArcFace stage failed; see arcface_process.json")
        measured = json.loads((out/"arcface/embeddings.json").read_text())
        report["arcface_embeddings"] = binding(out/"arcface/embeddings.json")
        indexed = {r["image_id"]:r for r in measured["records"]}
        for record in report["records"]:
            if record["generation_status"] != "generated":
                continue
            a,c = indexed["A_"+record["sample_id"]],indexed["C_"+record["candidate_id"]]
            if a["status"] == c["status"] == "measured":
                record["ArcFace_C_A"] = cosine(a["embedding"],c["embedding"])
            else:
                record["errors"].append("ArcFace current-image detection/embedding unavailable")
    except Exception as error:
        report["global_errors"].append("ArcFace: "+type(error).__name__+": "+str(error))
    report.update(completed=not report["global_errors"],
        E_measured=sum(r["E_metrics"] is not None for r in report["records"]),
        ArcFace_measured=sum(r["ArcFace_C_A"] is not None for r in report["records"]),
        CUDA_initialized=torch.cuda.is_initialized(),wall_seconds=time.monotonic()-started)
    write(out/"report.json",report)
    print(json.dumps({k:report[k] for k in ("completed","planned_candidates","generated","failed",
                                          "E_measured","ArcFace_measured","global_errors")}))
    return report


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key] = "2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution")
    parser.add_argument("--execution-sha256")
    parser.add_argument("--out",required=True)
    parser.add_argument("--attributes-python",default=str(ROOT/".envs/attributes/bin/python"))
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--own-roi-head-diagnostic",action="store_true")
    parser.add_argument("--arcface-request")
    parser.add_argument("--request-sha256")
    args = parser.parse_args()
    if args.arcface_request:
        arcface_stage(dict(path=args.arcface_request,sha256=args.request_sha256), args.out, args.attributes_python)
    else:
        require(args.execution and args.execution_sha256, "Supply exact completed execution path and SHA")
        reference = dict(path=args.execution,sha256=args.execution_sha256)
        execution, rows = validate_execution(reference)
        if not args.execute:
            print(json.dumps(dict(valid=True,planned_candidates=len(rows),generated=execution["generated"],
                failed=execution["failed"],models_loaded=False,GPU_used=False,scoring_executed=False,
                authorizes_student_training=False)))
        else:
            report = score(reference,args.out,Path(args.attributes_python).absolute(),args.own_roi_head_diagnostic)
            raise SystemExit(0 if report["completed"] else 1)


if __name__ == "__main__":
    main()
