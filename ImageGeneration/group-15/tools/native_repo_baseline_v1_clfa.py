"""Isolated two-PNG upstream CLFA inference. Default inspect is CPU/read-only.

No student, course attribute encoder, adapter, LoRA or parameter updates. The
official Optimization/ImageDataset/DDIM equations and defaults remain intact.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
REPO = ROOT / "third_party/Face-Anonymization"
NAMESPACE = ROOT / "outputs/course/native_repo_baseline001"
WEIGHTS = ROOT / "weights/face_diffusion"
TARGET = REPO / "assets/target_images/syn_tar_1_female.png"
COMMIT = "288509b688377e5140e0b14b13c3ce5a578b7a95"
ARCHIVE = ROOT / (".cache/source_archives/Face-Anonymization-" + COMMIT + ".zip")
CORE = ("main.py", "optimization.py", "dataset.py", "utils.py", "ldm/models/diffusion/ddim.py",
        "ldm/modules/encoders/modules.py", "configs/stable-diffusion/v2-inpainting-inference.yaml")
DEFAULTS = dict(image_size=512, diffusion_steps=45, sim_weight=1, dissim_weight=0.0,
    optim_weight=0.8, masks=[1,2,3,4,5,6,7,10,11,12], excluded_masks=[3], MTCNN_cropping=True)
SAMPLER_DEFAULTS = dict(seed=0, eta=1.0, CFG=0, requested_DDIM_steps=45,
    expected_actual_DDIM_steps=46, original_start="q_sample(VAE(A),t=999)",
    original_text="empty string", original_local_mask=True,
    target_role="official synthesized comprehensive-attribute reference; not pure identity code")


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8<<20),b""):digest.update(block)
    return digest.hexdigest()


def bind(path):return dict(path=str(Path(path).absolute()),sha256=sha(path))


def write(path,value):
    with Path(path).open("x",encoding="utf8") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def inspect_inputs(source_dir):
    from PIL import Image
    source_dir=Path(source_dir).absolute()
    if source_dir != (NAMESPACE/"inputs").absolute():
        raise ValueError("Use only the root-prepared native_repo_baseline001/inputs directory")
    paths=sorted(source_dir.glob("*.png")) if source_dir.is_dir() else []
    if len(paths)!=2 or (source_dir.is_dir() and any(p.is_file() and p.suffix.lower() not in (".png", ".json") for p in source_dir.iterdir())):
        raise ValueError("Exactly two root-prepared PNG inputs are required")
    rows=[]
    for path in paths:
        with Image.open(path) as image:
            if image.format!="PNG" or image.mode!="RGB":raise ValueError("Original RGB PNG inputs required")
            size=list(image.size);image.verify()
        rows.append(dict(input=bind(path),original_size=size))
    return rows


def inspect_assets():
    with zipfile.ZipFile(ARCHIVE) as archive:
        prefix=archive.namelist()[0].split("/")[0]
        core={}
        for relative in CORE:
            path=REPO/relative
            if path.read_bytes()!=archive.read(prefix+"/"+relative):
                raise ValueError("Upstream core differs from official archive: "+relative)
            core[relative]=bind(path)
    weights={}
    for name in ("512-inpainting-ema.ckpt","38_G.pth","FaRL-Base-Patch16-LAIONFace20M-ep64.pth","ViT-B-16.pt"):
        path=WEIGHTS/name;provenance=path.with_name(name+".source.json")
        source=json.loads(provenance.read_text(encoding="utf8"))
        value=bind(path)
        if value["sha256"]!=source["sha256"]:raise ValueError("Weight SHA differs: "+name)
        weights[name]=dict(**value,bytes=path.stat().st_size,provenance=bind(provenance))
    for relative,name in (("assets/ldm/512-inpainting-ema.ckpt","512-inpainting-ema.ckpt"),
            ("assets/face_parsing/38_G.pth","38_G.pth"),
            ("assets/farl/FaRL-Base-Patch16-LAIONFace20M-ep64.pth","FaRL-Base-Patch16-LAIONFace20M-ep64.pth")):
        path=REPO/relative
        if not path.is_file() or path.resolve()!=(WEIGHTS/name).resolve():
            raise ValueError("Existing official asset link must point to verified local weight: "+relative)
    return dict(core=core,weights=weights,target=bind(TARGET),archive=bind(ARCHIVE),
        memory=bind(ROOT/"course/official_ab_audit_v1/memory.py"),
        resource=bind(ROOT/"course/diffusion_sft_v1/resource.py"),
        compatibility_patch=bind(ROOT/"patches/face_diffusion_compatibility.patch"))


def run(args,rows,assets):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="0" or os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=":4096:8" or os.environ.get("PYTORCH_CUDA_ALLOC_CONF")!="expandable_segments:True":
        raise ValueError("Existing root GPU0/resource/determinism environment required")
    out=Path(args.out).absolute()
    if out.parent!=NAMESPACE.absolute() or out.name in ("inputs",""):
        raise ValueError("New output must be a direct child of native_repo_baseline001")
    out.mkdir(parents=True,exist_ok=False)
    (out/"code_snapshot").mkdir()
    shutil.copy2(__file__,out/"code_snapshot/wrapper.py")
    for index,relative in enumerate(CORE):
        shutil.copy2(REPO/relative,out/"code_snapshot"/("%02d_"%index+Path(relative).name))
    shutil.copy2(TARGET,out/"official_target.png")
    report=dict(schema="native_repository_CLFA_two_source_inference_v1",completed=False,
        repository="https://github.com/parham1998/Face-Anonymization",commit=COMMIT,
        started_utc=datetime.now(timezone.utc).isoformat(),wrapper=bind(__file__),assets=assets,
        upstream_defaults=DEFAULTS,sampler_defaults=SAMPLER_DEFAULTS,fixed_source_denominator=2,
        actual_updates=0,optimizer_created=False,student_loaded=False,course_E_loaded=False,LoRA_loaded=False,
        weights_finetuned=False,downloads_allowed=False,quality_improvement_claimed=False,
        actual_native_inference_started=False,records=[dict(index=i,**row,status="unattempted") for i,row in enumerate(rows)],
        compatibility=["existing parser/CLIP-cache compatibility patch; unchanged official core",
            "OpenCLIP version=None to avoid redundant pretrained initialization; require all retained G0 keys loaded",
            "cache identical official empty cond/uncond, then CPU text-encoder offload",
            "frozen eval FP32 decoder checkpointing with preserved RNG; original equations retained",
            "unchanged existing ResourceGuard GPU0 sharing/headroom/duty policy"],
        identity_or_expression_evaluation="not run; visual samples only; no privacy certification")
    write(out/"execution_plan.json",report)
    sampler=hook=memory=model=None
    started=time.monotonic()
    try:
        import torch
        import numpy as np
        from PIL import Image
        from course.diffusion_sft_v1.resource import ResourceGuard
        from course.official_ab_audit_v1.memory import install_decoder_checkpointing,offload_text_encoder_after_conditioning
        guard=ResourceGuard(out/"resources")
        os.environ.update(CLIP_DOWNLOAD_ROOT=str(WEIGHTS),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        os.chdir(REPO);sys.path.insert(0,str(REPO))
        with guard.work("import_official_CLFA",gpu_compute=False):
            from omegaconf import OmegaConf
            from torch.utils.data import DataLoader
            from torchvision import transforms
            from dataset import ImageDataset
            from main import initialize_seed
            from optimization import Optimization
            from ldm.models.diffusion.ddim import DDIMSampler
            from ldm.util import instantiate_from_config
            import clip.clip as official_clip
        # clip.load sees exactly the preverified local file; network fallback is forbidden.
        download_original=official_clip._download
        def local_only_download(url,root):
            path=Path(root)/url.rsplit("/",1)[-1]
            expected=assets["weights"].get(path.name)
            if expected is None or not path.is_file() or sha(path)!=expected["sha256"]:
                raise RuntimeError("Download forbidden; verified CLIP cache required: "+str(path))
            return str(path)
        official_clip._download=local_only_download
        report["CLIP_download_fallback_disabled"]=True
        with guard.work("load_same_original_G0",gpu_compute=False):
            initialize_seed(0)
            checkpoint=WEIGHTS/"512-inpainting-ema.ckpt"
            unsafe=torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)
            if unsafe:raise RuntimeError("Unexpected non-tensor checkpoint globals: "+repr(unsafe))
            config=OmegaConf.load(REPO/"configs/stable-diffusion/v2-inpainting-inference.yaml")
            config.model.params.cond_stage_config.params.version=None
            model=instantiate_from_config(config.model)
            state=torch.load(checkpoint,map_location="cpu",weights_only=True)["state_dict"]
            mismatch=model.load_state_dict(state,strict=False);del state
            if mismatch.missing_keys:raise RuntimeError("Missing original G0 keys: "+repr(mismatch.missing_keys))
            model=model.float().requires_grad_(False).eval().cuda()
            report.update(missing_keys=list(mismatch.missing_keys),unexpected_keys=list(mismatch.unexpected_keys),
                precision="FP32",parameterization=model.parameterization,
                torch=torch.__version__,cuda=torch.version.cuda,GPU_name=torch.cuda.get_device_name(0))
        def tsha(value):
            value=value.detach().cpu().contiguous()
            return hashlib.sha256(str((str(value.dtype),tuple(value.shape))).encode()+value.view(torch.uint8).numpy().tobytes()).hexdigest()
        with guard.work("cache_original_empty_text"):
            with torch.no_grad():
                empty=model.cond_stage_model.encode([""]).detach()
                unconditional=model.get_unconditional_conditioning(1,"").detach()
            if not torch.equal(empty,unconditional):raise RuntimeError("Original empty cond/uncond differ")
            report["empty_text_sha256"]=tsha(empty)
            report["text_offload"]=offload_text_encoder_after_conditioning(model,[empty,unconditional])
            def cached_empty(text):
                if text not in ("",[""]):raise ValueError("Original empty text only")
                return empty.clone()
            model.cond_stage_model.encode=cached_empty
        with guard.work("load_original_frozen_FaRL",gpu_compute=False):
            sampler=DDIMSampler(model,torch.device("cuda:0"))
            sampler.attribute_loss.float().requires_grad_(False).eval()
            memory=install_decoder_checkpointing(model,attribute_loss=sampler.attribute_loss,checkpoint_farl=False)
        versions=[(parameter,parameter._version) for module in (model,sampler.attribute_loss) for parameter in module.parameters()]
        def frozen():return all(not p.requires_grad and p.grad is None and p._version==version for p,version in versions)
        current={}
        original_gradient=sampler.attr_opt
        def measured_gradient(*positional,**keywords):
            gradient=original_gradient(*positional,**keywords)
            if not bool(torch.isfinite(gradient).all()):raise RuntimeError("Nonfinite official attribute gradient")
            current.setdefault("gradient_norms",[]).append(float(gradient.float().norm()))
            return gradient
        sampler.attr_opt=measured_gradient
        original_sample=sampler.sample
        def measured_sample(*positional,**keywords):
            previous_callback=keywords.get("callback")
            def after_step(step):
                current["completed_DDIM_steps"]=current.get("completed_DDIM_steps",0)+1
                if previous_callback is not None:previous_callback(step)
            keywords["callback"]=after_step
            return original_sample(*positional,**keywords)
        sampler.sample=measured_sample
        hook=model.model.diffusion_model.register_forward_hook(lambda *_:current.update(unet_calls=current.get("unet_calls",0)+1))
        transform=transforms.Compose([transforms.Resize((512,512)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
        for index,row in enumerate(rows):
            record=report["records"][index];current.clear()
            case=out/("case_%03d"%index);case.mkdir();source_dir=case/"source";source_dir.mkdir()
            source=Path(row["input"]["path"]);(source_dir/source.name).symlink_to(source)
            record.update(status="attempted",case_directory=str(case));t0=time.monotonic()
            try:
                if sha(source)!=row["input"]["sha256"]:raise RuntimeError("Root input changed")
                with guard.work("original_CLFA_source_%03d"%index):
                    data=ImageDataset(str(source_dir),str(TARGET),transform)
                    options=SimpleNamespace(**DEFAULTS,device=torch.device("cuda:0"),
                        dataloader=DataLoader(data,batch_size=1,shuffle=False),source_dir=str(source_dir),
                        target_path=str(TARGET),anonymized_image_dir=str(case))
                    operation=Optimization(options,sampler,initialize_seed)
                    original_mask=operation.create_mask_with_exclusions
                    def measured_mask(*positional,**keywords):
                        mask=original_mask(*positional,**keywords)
                        Image.fromarray((mask.detach().cpu().squeeze().numpy()*255).astype(np.uint8)).save(case/"editable_mask.png")
                        current["editable_mask_pixels"]=int(mask.sum())
                        return mask
                    operation.create_mask_with_exclusions=measured_mask
                    report["actual_native_inference_started"]=True
                    operation.run()
                    output=case/"images"/(source.name.split(".")[0]+".png")
                    with Image.open(output) as image:
                        image.load()
                        if image.mode!="RGB" or image.size!=(512,512):raise RuntimeError("Unexpected official output format")
                    actual_steps=current.get("completed_DDIM_steps",0)
                    if actual_steps!=46 or len(current.get("gradient_norms",[]))!=46 or not frozen():
                        raise RuntimeError("Actual step budget or frozen weights differ")
                    if sha(source)!=row["input"]["sha256"] or sha(TARGET)!=assets["target"]["sha256"]:
                        raise RuntimeError("Input/official target bytes changed")
                    record.update(status="generated",output=bind(output),editable_mask=bind(case/"editable_mask.png"),
                        requested_DDIM_steps=45,actual_DDIM_steps=actual_steps,
                        UNet_calls=current["unet_calls"],model_weights_unmodified=True,actual_updates=0)
                    write(case/"inference_audit.json",current)
            except BaseException as error:
                record.update(status="failed",error=type(error).__name__+": "+str(error),traceback=traceback.format_exc())
                write(case/"failure.json",record)
                if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
                if "out of memory" in str(error).lower():break
            finally:
                record["elapsed_seconds"]=time.monotonic()-t0
                write(case/"receipt.json",record)
                print(json.dumps({key:record.get(key) for key in ("index","status","output","actual_DDIM_steps","error")},ensure_ascii=False),flush=True)
        report["completed"]=all(row["status"]=="generated" for row in report["records"])
        report["weights_frozen_at_end"]=frozen()
        report["memory"]=memory.report()
        for relative,value in assets["core"].items():
            if sha(REPO/relative)!=value["sha256"]:raise RuntimeError("Official core changed during execution")
        official_clip._download=download_original
    except BaseException as error:
        report.update(completed=False,error=type(error).__name__+": "+str(error),traceback=traceback.format_exc())
    finally:
        if hook is not None:hook.remove()
        if memory is not None:memory.restore()
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
            generated=sum(row["status"]=="generated" for row in report["records"]),
            failed=sum(row["status"]=="failed" for row in report["records"]),
            unattempted=sum(row["status"]=="unattempted" for row in report["records"]))
        write(out/"terminal_report.json",report)
    print(json.dumps(dict(completed=report["completed"],generated=report["generated"],failed=report["failed"],
        unattempted=report["unattempted"],actual_updates=0,terminal=bind(out/"terminal_report.json")),ensure_ascii=False))
    return 0 if report["completed"] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",default=str(NAMESPACE/"inputs"))
    parser.add_argument("--out",default=str(NAMESPACE/"clfa001"))
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    rows=inspect_inputs(args.source_dir)
    assets=inspect_assets()
    if not args.execute:
        print(json.dumps(dict(valid=True,inputs=rows,assets=assets,upstream_defaults=DEFAULTS,
            sampler_defaults=SAMPLER_DEFAULTS,wrapper=bind(__file__),output=str(Path(args.out).absolute()),
            models_loaded=False,GPU_used=False,sampling_executed=False,actual_updates=0),ensure_ascii=False))
        return
    raise SystemExit(run(args,rows,assets))


if __name__=="__main__":main()
