"""CPU-only input/provenance contract for the B-canvas/A-motion pilot."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
NAMESPACE=ROOT/"outputs/course/bcanvas_motion_v1"
BASE_SHA="2a208a7ded5d42dcb0c0ec908b23c631002091e06afe7e76d16cd11079f8d4e3"
PROTOCOL=dict(schema="bcanvas_motion_sampler_v1",resolution=512,precision="FP32",
    G0="same original SD2 inpainting",base_checkpoint_sha256=BASE_SHA,
    G_UNet_inputs="B-only local mask/masked-B latent + empty text; noisy latent initialized from B",
    original_A_RGB_to_G=False,original_A_latent_encoded=False,FaRL_loaded=False,FaRL_forward=False,
    FaRL_weight=0.,A_condition="detached frozen E expression51/rotation9/geometry3 only",
    A_condition_route="external late-step predicted-clean-latent gradient; no learned E branch in this pilot",
    G_owned_motion_branch_trained=False,UNet_direct_A_condition=False,
    B_mask_labels=[1,2,3,4,5,6,7,10,11,12],excluded_B_labels=[],
    B_initial_latent="q_sample(VAE(B), t=999)",context_encoding_seed=0,
    requested_DDIM_steps=45,actual_DDIM_steps=46,eta=1.,CFG=0.,empty_text=True,
    E_crop="A uses own source box/ROI; C uses fixed B-own box/ROI surrogate only",
    B_crop_detection="CPU own fullframe256 MP ROI -> square side=min(1,1.5*max(ROI width,height)), shifted into frame -> own crop256 MP ROI",
    crop_numerics="existing CPU bilinear grid_sample policy; E networks remain GPU",
    head_metric="DECA global-rotation crop-sensitive proxy, not pose ground truth",
    guidance_timestep_max=500,attribute_gradient_L2_cap=1.,gradient_scale_cap=1.,
    gradient_locality="multiply latent gradient by nearest-downsampled B mask before L2 cap",
    attribute_weights=dict(expression_mse=93.20724401395873,head_chordal=517.0513460919829,
        mouth_mse=200.,eye_mse_each=50.),
    guidance_mean_shift="original DDIM x_prev -= sigma_t * bounded motion gradient",
    invalid_E="late step unavailable: retain NA reason and skip only that correction; never score as zero",
    no_A_identity_guidance=True,no_B_identity_matching_loss=True,no_LivePortrait_dependency=True,
    no_posthoc_repair=True,no_source_face_paste=True,
    hyperparameters_are_engineering_pilot_not_validated=True,actual_training_updates=0,
    E_is_not_proven_identity_free=True,privacy_certified=False,quality_improvement_claimed=False)


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8<<20),b""):h.update(block)
    return h.hexdigest()


def binding(path):return dict(path=str(Path(path).absolute()),sha256=sha(path))


def read_bound(reference):
    require(isinstance(reference,dict) and isinstance(reference.get("path"),str)
        and isinstance(reference.get("sha256"),str),"Explicit actual file path/SHA required")
    require(sha(reference["path"])==reference["sha256"],"File changed: "+reference["path"])
    return json.loads(Path(reference["path"]).read_text(encoding="utf8"))


def save_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8") as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False)


def image_check(reference):
    from PIL import Image
    require(sha(reference["path"])==reference["sha256"],"Input PNG changed")
    with Image.open(reference["path"]) as image:
        require(image.mode=="RGB" and image.size==(512,512),"Bound RGB512 required")
        image.verify()


def code_bindings():
    paths=["course/bcanvas_motion_v1/common.py","course/bcanvas_motion_v1/runtime.py",
        "course/bcanvas_motion_v1/generate.py","course/official_ab_audit_v1/memory.py",
        "course/diffusion_sft_v1/resource.py","course/diffusion_sft_v1/score_roi.py",
        "course/models/geometry_affine_dp2_v1.py","course/models/attribute_cosine_dp2_v1.py",
        "course/models/nonidentity_deca.py","course/models/frozen_expression_torch_v1.py",
        "course/naturalness_deterministic_policy_v1/policy.py",
        "third_party/Face-Anonymization/optimization.py",
        "third_party/Face-Anonymization/ldm/models/diffusion/ddim.py",
        "third_party/Face-Anonymization/FaceParsing/interface.py"]
    return {path:binding(ROOT/path) for path in paths}


def validate_plan(reference):
    value=read_bound(reference)
    require(value.get("schema")=="bcanvas_motion_pilot_plan_v1" and value.get("frozen") is True,
        "Frozen actual B-canvas plan required")
    As={row["sample_id"]:row for row in value["As"]};Bs={row["b_id"]:row for row in value["Bs"]}
    require(len(As)==len(value["As"])>=2 and len(Bs)==len(value["Bs"])==2,"Distinct A/B membership differs")
    for row in As.values():
        source=row["source"]
        require(row["sample_id"].startswith("train_") and source.get("split","train")=="train","Pilot A must be train")
        image_check(dict(path=source["image_path"],sha256=source["image_sha256"]))
        box=source["face_box_xyxy_norm"];roi=source["source_roi"]
        require(len(box)==4 and all(math.isfinite(float(x)) and 0<=float(x)<=1 for x in box)
            and box[0]<box[2] and box[1]<box[3],"A own crop invalid")
        require(all(name in roi and math.isfinite(float(roi[name])) for name in ("x_center","y_center","width","height","rotation")),"A own ROI required")
    for row in Bs.values():image_check(row["image"])
    ids=[]
    for pair in value["pairs"]:
        cid=pair["candidate_id"];ids.append(cid)
        require(isinstance(cid,str) and cid.replace("_","").isalnum(),"Safe unique candidate ID required")
        require(pair["sample_id"] in As and pair["b_id"] in Bs and type(pair["seed"]) is int and 0<=pair["seed"]<2**31,"Pair binding differs")
    require(len(ids)==len(set(ids)) and len(ids)>=4,"Fixed complete pilot pairs required")
    return value,As,Bs
