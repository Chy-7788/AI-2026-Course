"""Post-hoc CPU diagnosis of existing teacher poses; never selects teachers.

Loads only already pinned M and DECA weights. No generator, optimizer, downloads,
GPU, image generation, replacement metric, or conversion between learned frames.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

from .student_contract import ROOT, binding, read_bound, require, sha, validate_execution, current_run_path
from .score_teacher_cpu import image_requests
from course.single_source_sft_v1.common import write


def angle(a,b):
    import numpy as np
    relative = np.asarray(a,dtype=float) @ np.asarray(b,dtype=float).T
    vector = np.array([relative[2,1]-relative[1,2],relative[0,2]-relative[2,0],relative[1,0]-relative[0,1]])/2
    return math.degrees(math.atan2(float(np.linalg.norm(vector)),float(np.clip((np.trace(relative)-1)/2,-1,1))))


def euler_xyz_column(rotation):
    """Numerical decomposition only, never a learned-frame conversion."""
    import numpy as np
    r = np.asarray(rotation)
    return [math.degrees(math.atan2(r[2,1],r[2,2])),
            math.degrees(math.asin(float(np.clip(-r[2,0],-1,1)))),
            math.degrees(math.atan2(r[1,0],r[0,0]))]


def run(args):
    import numpy as np
    import cv2
    import torch
    import yaml
    from PIL import Image
    from course.models.nonidentity_deca import DECAExpressionPose, axis_angle_to_matrix
    from course.models.native_relearn_utils_v1 import fp
    torch.set_num_threads(2)
    require(not torch.cuda.is_initialized(), "CPU-only audit required")
    execution_ref=dict(path=args.execution,sha256=args.execution_sha256)
    execution, rows=validate_execution(execution_ref)
    scored=read_bound(dict(path=args.score,sha256=args.score_sha256))
    require(scored["execution"]==execution_ref,"Scores must bind exact existing teacher run")
    out=current_run_path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(ROOT/".envs/motion_teacher_deps"))
    sys.path.insert(0,str(ROOT/"third_party/LivePortrait"))
    from src.modules.motion_extractor import MotionExtractor
    from src.utils.camera import headpose_pred_to_degree,get_rotation_matrix
    config=ROOT/"third_party/LivePortrait/src/config/models.yaml"
    weight=ROOT/"weights/motion_teacher/liveportrait/base_models/motion_extractor.pth"
    require(binding(weight) in execution["teacher_weights"],"Use already pinned frozen M only")
    model=MotionExtractor(**yaml.safe_load(config.read_text())["model_params"]["motion_extractor_params"])
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    model.eval().requires_grad_(False)
    deca=DECAExpressionPose().cpu().eval().requires_grad_(False)
    initial=dict(M=fp(model),DECA=fp(deca))
    report=dict(schema="motion_teacher_existing_pose_CPU_audit_v1",completed=False,
        execution=execution_ref,score=binding(args.score),code=binding(__file__),M_weight=binding(weight),
        model_configuration=binding(config),records=[],images={},
        M_and_DECA_frames_calibrated=False,matrices_transferred_between_models=False,
        fullframe_E_head_uses_MP_ROI=False,
        ownROI_crop_is_sensitivity_diagnostic_only=True,screening_metric_changed=False,
        GPU_used=False,downloads=False,optimizer_created=False,actual_training_updates=0,
        generators_loaded=False,new_C_images_generated=False,automatic_acceptance=False)
    started=time.monotonic()
    for item in image_requests(rows):
        with Image.open(item["path"]) as image:
            rgb=np.asarray(image).copy()
            require(rgb.shape==(512,512,3),"Bound RGB512 required")
            bilinear=image.transform((256,256),Image.Transform.EXTENT,(0.,0.,512.,512.),resample=Image.Resampling.BILINEAR)
            own_roi=scored["measurements"][item["image_id"]]["roi"]
            # Unrotated detector-centered image crop is a sensitivity experiment,
            # not official DECA preprocessing and not a replacement score.
            width,height=1.5*own_roi["width"],1.5*own_roi["height"]
            xc,yc=own_roi["x_center"],own_roi["y_center"]
            extent=[512*(xc-width/2),512*(yc-height/2),512*(xc+width/2),512*(yc+height/2)]
            centered=image.transform((256,256),Image.Transform.EXTENT,extent,resample=Image.Resampling.BILINEAR)
        area=cv2.resize(rgb,(256,256),interpolation=cv2.INTER_AREA)
        tensor=lambda data:torch.from_numpy(np.asarray(data).copy()).permute(2,0,1)[None].float()/255.
        with torch.inference_mode():
            value=model(tensor(area))
            pose={key:headpose_pred_to_degree(value[key]) for key in ("pitch","yaw","roll")}
            rotation=get_rotation_matrix(*(pose[key] for key in ("pitch","yaw","roll")))[0].numpy()
            full_R=axis_angle_to_matrix(deca(tensor(bilinear))[:,50:53])[0].numpy()
            crop_R=axis_angle_to_matrix(deca(tensor(centered))[:,50:53])[0].numpy()
        previous=np.asarray(scored["measurements"][item["image_id"]]["features"]["head_rotation_matrix"]).reshape(3,3)
        require(np.max(np.abs(full_R-previous))<1e-6,"DECA fullframe replay differs from actual scorer")
        report["images"][item["image_id"]]=dict(input=item,
            M_pose_degrees={key:float(value.item()) for key,value in pose.items()},
            M_row_rotation=rotation.tolist(),
            DECA_fullframe_rotation=full_R.tolist(),DECA_ownROI_unrotated_expansion1p5_rotation=crop_R.tolist(),
            DECA_fullframe_replay_maxabs=float(np.max(np.abs(full_R-previous))),
            DECA_crop_sensitivity_degrees=angle(full_R,crop_R),
            diagnostic_crop_extent_xyxy_pixels=extent,diagnostic_crop_zero_padding_outside_frame=True,
            own_MP_ROI=own_roi,DECA_numerical_XYZ_euler_degrees=euler_xyz_column(full_R))
    for cid,row in rows.items():
        require(row["status"]=="generated","Keep original generation failures; audit expects actual complete pilot")
        diagnostic_path=Path(row["output"]["path"]).parent/"motion_diagnostic.npz"
        diagnostic=np.load(diagnostic_path,allow_pickle=False)
        stored=diagnostic["A_rotation"][0]
        a=report["images"]["A_"+row["sample_id"]]
        c=report["images"]["C_"+cid]
        actual_a=np.asarray(a["M_row_rotation"])
        require(np.max(np.abs(stored-actual_a))<1e-5,"CPU M source replay differs from actual stored GPU teacher input")
        report["records"].append(dict(candidate_id=cid,sample_id=row["sample_id"],
            motion_diagnostic=binding(diagnostic_path),stored_fields=list(diagnostic.files),
            stored_A_R_maxabs_CPU_replay=float(np.max(np.abs(stored-actual_a))),
            M_A_to_C_geodesic_degrees=angle(a["M_row_rotation"],c["M_row_rotation"]),
            DECA_fullframe_A_to_C_geodesic_degrees=angle(a["DECA_fullframe_rotation"],c["DECA_fullframe_rotation"]),
            DECA_ownROIcrop_A_to_C_geodesic_degrees=angle(a["DECA_ownROI_unrotated_expansion1p5_rotation"],c["DECA_ownROI_unrotated_expansion1p5_rotation"]),
            M_A_pose_degrees=a["M_pose_degrees"],M_C_pose_degrees=c["M_pose_degrees"],
            stored_A_translation=diagnostic["A_translation"].tolist(),T_scale=diagnostic["T_scale"].tolist()))
    final=dict(M=fp(model),DECA=fp(deca))
    require(initial==final and all(p.device.type=="cpu" and not p.requires_grad and p.grad is None
            for model_ in (model,deca) for p in model_.parameters()),"Frozen CPU audit models changed")
    report.update(completed=True,frozen_before=initial,frozen_after=final,
        CUDA_initialized=torch.cuda.is_initialized(),wall_seconds=time.monotonic()-started)
    write(out/"report.json",report)
    print(json.dumps(dict(completed=True,records=report["records"],GPU_used=False,CUDA_initialized=torch.cuda.is_initialized())))


def main():
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key]="2"
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution",required=True)
    parser.add_argument("--execution-sha256",required=True)
    parser.add_argument("--score",required=True)
    parser.add_argument("--score-sha256",required=True)
    parser.add_argument("--out",required=True)
    run(parser.parse_args())


if __name__=="__main__":
    main()
