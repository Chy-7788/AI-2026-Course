"""Zero-update SD2 backward engineering preflight; never saves trained weights.

Default action validates existing assets on CPU only. Root must explicitly pass
--execute-backward with CUDA_VISIBLE_DEVICES=0 to execute one GPU backward.
The teacher is a fixed old official output, an engineering fixture NOT an
accepted course Xprime and NOT permission to train on its visible failures.
"""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path("/home/jihb/人工智能大作业")
REPO=ROOT/"third_party/Face-Anonymization"
PLAN=ROOT/"outputs/course/ab_condition_v1/plan001.json"
PLAN_SHA="0908431b513d75794351e0b5f7f92aaf7f4ea859ca865f26b16e486c89338196"
PAIR_ID="train_30162_B1"
SEED=20261027
TIMESTEP=200
OBJECTIVE_CONFIG=dict(denoise_weight=1.,reference_weight=.1,
    auxiliary_weights={"identity_B":1.,"expr_mse":1.,"head_chordal":1.},
    auxiliary_timestep_range=[100,600],decoder_clamp=True,invalid_auxiliary_policy="raise")


def require(value,message):
    if not value:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):h.update(block)
    return h.hexdigest()


def ref(path):
    return dict(path=str(path),sha256=sha(path))


def write(path,obj):
    with Path(path).open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def validate_assets():
    require(sha(PLAN)==PLAN_SHA,"Frozen plan001 changed")
    plan=json.loads(PLAN.read_text())
    pair=next(p for p in plan["pairs"] if p["pair_id"]==PAIR_ID)
    require(pair["sample_id"]=="train_30162" and pair["target_id"]=="B1" and pair["seed"]==0,
            "Fixed engineering A/B/seed changed")
    source=next(s for s in plan["sources"] if s["sample_id"]==pair["sample_id"])
    target=next(s for s in plan["targets"] if s["target_id"]==pair["target_id"])
    split_path=Path(plan["source_split_path"])
    require(sha(split_path)==plan["source_split_sha256"],"Split changed")
    split=json.loads(split_path.read_text())
    row=next(r for r in split["records"] if r["sample_id"]==pair["sample_id"])
    require(row["split"]=="train" and row["source_sha256"]==source["original_sha256"],
            "Only the fixed train fixture is allowed")
    bound_files={str(PLAN):PLAN_SHA,str(split_path):plan["source_split_sha256"]}
    for item in (source,target):
        for pathkey,hashkey in (("original_path","original_sha256"),("image_path","image_sha256")):
            p=Path(item[pathkey]);require(p.is_relative_to(ROOT) and sha(p)==item[hashkey],"A/B image changed")
            bound_files[str(p)]=item[hashkey]
    roi_provenance=source["source_roi_provenance"]
    roi_file=Path(roi_provenance["path"])
    require(sha(roi_file)==roi_provenance["sha256"],"Source ROI provenance changed")
    value=json.loads(roi_file.read_text())
    for key in roi_provenance["key"].split("."):value=value[key]
    require(value==source["source_roi"],"Source ROI differs from bound report")
    bound_files[str(roi_file)]=roi_provenance["sha256"]
    receipt_path=ROOT/"outputs/course/official_ab_audit_v1/official12_001"/PAIR_ID/"receipt.json"
    receipt=json.loads(receipt_path.read_text())
    require(receipt["status"]=="generated" and receipt["actual_updates"]==0
            and receipt["source_sha256"]==source["image_sha256"]
            and receipt["target_sha256"]==target["image_sha256"],"Official fixture receipt mismatch")
    teacher=Path(receipt["output_path"])
    require(teacher.is_relative_to(receipt_path.parent/"images") and sha(teacher)==receipt["output_sha256"],
            "Engineering teacher PNG changed")
    bound_files[str(receipt_path)]=sha(receipt_path)
    bound_files[str(teacher)]=receipt["output_sha256"]
    weights={}
    for rel in ["weights/face_diffusion/512-inpainting-ema.ckpt",
                "weights/face_diffusion/38_G.pth","weights/face_diffusion/facenet.pth",
                "weights/deca/deca_model.tar"]:
        p=ROOT/rel
        provenance_path=p.with_name(p.name+".source.json")
        provenance=json.loads(provenance_path.read_text())
        require(sha(p)==provenance["sha256"],"Pinned weight differs: "+rel)
        weights[rel]=dict(path=str(p),sha256=provenance["sha256"],source=ref(provenance_path))
        bound_files[str(provenance_path)]=sha(provenance_path)
    return dict(plan=plan,pair=pair,source=source,target=target,teacher=str(teacher),
        official_receipt=receipt,official_receipt_ref=ref(receipt_path),
        bound_files=bound_files,weights=weights,
        fixture_role="engineering_supervision_fixture_not_accepted_Xprime",
        accepted_Xprime=False,actual_updates_allowed=0,test_pixels_read=False)


def make_official_mask_builder(optimization_factory,device,initialize_seed):
    """Instantiate the decorated upstream class; unwrapping is insufficient.

    Torch's context-decorator class handling inserts a constructor closure, so
    inspect.unwrap(Optimization) can still be a function. Its actual constructor
    only stores options: no sampler, GPU work or run() is invoked here.
    """
    options=SimpleNamespace(device=device,dataloader=None,source_dir="",target_path="",
        anonymized_image_dir="",image_size=512,diffusion_steps=45,sim_weight=1.,
        dissim_weight=0.,optim_weight=.8,masks=[1,2,3,4,5,6,7,10,11,12],excluded_masks=[3])
    instance=optimization_factory(options,None,initialize_seed)
    require(callable(getattr(instance,"create_mask_with_exclusions",None)),
            "Official Optimization instance does not expose mask creation")
    return instance


def install_unet_nonreentrant_checkpointing(unet):
    """Replace only legacy checkpoint boundaries, preserving original _forward."""
    from torch.utils.checkpoint import checkpoint
    import torch
    records=[]
    for name,module in unet.named_modules():
        kind=type(module).__name__
        if kind not in ("BasicTransformerBlock","ResBlock","AttentionBlock"):continue
        require(callable(getattr(module,"_forward",None)),"Expected official _forward: "+name)
        require(not hasattr(module,"_ab_preflight_checkpoint"),"Checkpoint wrapper already installed")
        original=module._forward
        def make_forward(function):
            @functools.wraps(function)
            def forward(*args,**kwargs):
                if torch.is_grad_enabled():
                    return checkpoint(function,*args,use_reentrant=False,preserve_rng_state=True,**kwargs)
                return function(*args,**kwargs)
            return forward
        module.forward=make_forward(original)
        module._ab_preflight_checkpoint=True
        records.append(dict(name=name,kind=kind,original_use_checkpoint=getattr(module,"use_checkpoint",None)))
    require(records,"No supported official checkpoint boundaries")
    return dict(method="nonreentrant checkpoint on original _forward only",modules=records,
                precision_changed=False,attention_math_changed=False,SDPA_added=False,
                upstream_source_modified=False)


def execute(run_id,assets):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="0","Only explicit GPU0 is authorized")
    require(run_id and run_id.replace("_","").isalnum(),"Unique safe run id required")
    out=ROOT/"outputs/course/ab_condition_v1"/run_id
    out.mkdir(parents=True,exist_ok=False)
    snapshot=out/"code_snapshot";snapshot.mkdir()
    for rel in ["course/ab_condition_v1/train_preflight.py","course/ab_condition_v1/train_objective.py",
                "course/ab_condition_v1/losses.py","course/diffusion_sft_v1/lora.py",
                "course/official_ab_audit_v1/memory.py"]:
        shutil.copy2(ROOT/rel,snapshot/Path(rel).name)
    write(out/"invocation.json",dict(argv=sys.argv,seed=SEED,timestep=TIMESTEP,
        objective_config=OBJECTIVE_CONFIG,config_role="engineering gradient probe; not tuned training coefficients",
        fixture_role=assets["fixture_role"],accepted_Xprime=False,actual_updates_allowed=0,
        allocator_config=os.environ.get("PYTORCH_CUDA_ALLOC_CONF")))
    audit=dict(schema="ab_actual_sd2_zero_update_backward_preflight_v1",completed=False,
        actual_updates=0,optimizer_created=False,training_checkpoint_written=False,
        accepted_Xprime=False,fixture_role=assets["fixture_role"],
        source=assets["source"],reference=assets["target"],teacher_png=ref(assets["teacher"]),
        plan=ref(PLAN),official_receipt=assets["official_receipt_ref"],weights=assets["weights"],
        source_files_unchanged=None,limitations=[],error=None)
    hooks=[];model=loss_module=None;started=time.monotonic()
    try:
        import torch
        import numpy as np
        from PIL import Image
        from course.diffusion_sft_v1.resource import ResourceGuard
        # This must run before optimization/utils import their CUDA MTCNN.
        guard=ResourceGuard(out/"resources")
        os.environ["CLIP_DOWNLOAD_ROOT"]=str(ROOT/"weights/face_diffusion")
        os.chdir(REPO);sys.path.insert(0,str(REPO))
        from omegaconf import OmegaConf
        from torchvision import transforms
        from main import initialize_seed
        from optimization import Optimization
        from FaceParsing.interface import FaceParsing
        from ldm.util import instantiate_from_config
        from course.official_ab_audit_v1.memory import install_decoder_checkpointing,offload_text_encoder_after_conditioning
        from course.diffusion_sft_v1.lora import inject,trainable
        from course.ab_condition_v1.losses import SeparatedConditionLoss
        from course.ab_condition_v1.train_objective import training_objective,tensor_sha256

        audit["environment"]=dict(torch=torch.__version__,cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0),CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"],
            precision="FP32, TF32 off",attention="Original upstream attention kernels")
        with guard.work("load_frozen_G_and_evaluators",gpu_compute=False):
            initialize_seed(0)
            ckpt=ROOT/"weights/face_diffusion/512-inpainting-ema.ckpt"
            require(not torch.serialization.get_unsafe_globals_in_checkpoint(ckpt),"Unreviewed checkpoint globals")
            cfg=OmegaConf.load("configs/stable-diffusion/v2-inpainting-inference.yaml")
            cfg.model.params.cond_stage_config.params.version=None
            model=instantiate_from_config(cfg.model)
            state=torch.load(ckpt,map_location="cpu",weights_only=True)["state_dict"]
            incompatible=model.load_state_dict(state,strict=False);del state
            require(not incompatible.missing_keys,"Missing G checkpoint keys")
            model.requires_grad_(False).eval().cuda()
            require(model.parameterization=="eps","Expected verified eps checkpoint")
            audit["unexpected_checkpoint_keys"]=list(incompatible.unexpected_keys)
        with guard.work("empty_text_encoding"):
            with torch.no_grad():
                empty=model.cond_stage_model.encode([""]).detach()
                second=model.cond_stage_model.encode("").detach()
            require(torch.equal(empty,second),"Empty text interface mismatch")
            audit["empty_text_sha256"]=tensor_sha256(empty)
            audit["text_offload"]=offload_text_encoder_after_conditioning(model,[empty,second])
            def cached_encode(text):
                require(text==[""] or text=="","Only official empty text")
                return empty.clone()
            model.cond_stage_model.encode=cached_encode
        with guard.work("load_E_identity",gpu_compute=False):
            loss_module=SeparatedConditionLoss().to("cuda:0").eval()
            E_before=loss_module.fingerprints()
            loss_module.assert_frozen(E_before)
        audit["evaluator_fingerprints_before"]=E_before
        memory=install_decoder_checkpointing(model)
        audit["VAE_checkpointing"]=memory.report()
        audit["UNet_checkpointing"]=install_unet_nonreentrant_checkpointing(model.model.diffusion_model)

        def read_rgb(path):
            with Image.open(path) as image:
                image.load();require(image.mode=="RGB" and image.size==(512,512),"RGB512 required")
                a=np.array(image)
            return torch.from_numpy(a).permute(2,0,1)[None].float().cuda()/255
        transform=transforms.Compose([transforms.Resize((512,512)),transforms.ToTensor(),
                                      transforms.Normalize([.5]*3,[.5]*3)])
        with guard.work("prepare_official_context_and_fixture"):
            source=assets["source"];target=assets["target"]
            A=read_rgb(source["image_path"]);B=read_rgb(target["image_path"])
            targets=loss_module.build_targets(A,B,source["face_box_xyxy_norm"],
                target["face_box_xyxy_norm"],source["source_roi"],
                metadata=dict(pair=assets["pair"],source_sha256=source["image_sha256"],
                    reference_sha256=target["image_sha256"],fixture_role=assets["fixture_role"]))
            with Image.open(source["original_path"]) as image:
                source_normalized=transform(image.convert("RGB"))[None].cuda()
            initialize_seed(0)
            with torch.no_grad():
                parser=FaceParsing(torch.device("cuda:0")).eval().requires_grad_(False)
                pred=parser(source_normalized)
                mask_builder=make_official_mask_builder(Optimization,torch.device("cuda:0"),initialize_seed)
                mask=mask_builder.create_mask_with_exclusions(pred,
                    [1,2,3,4,5,6,7,10,11,12],[3],dilation_kernel=7,dilate=True).float().reshape(1,1,512,512)
                masked=source_normalized*(1-mask)
                mask64=torch.nn.functional.interpolate(mask,size=(64,64))
                z_masked=model.get_first_stage_encoding(model.encode_first_stage(masked))
                context=torch.cat([mask64,z_masked],dim=1)
                z_source=model.get_first_stage_encoding(model.encode_first_stage(source_normalized))
                initial=model.q_sample(x_start=z_source,t=torch.tensor([999],device="cuda"))
            Image.fromarray((mask[0,0].cpu().numpy()*255).astype(np.uint8)).save(out/"editable_mask.png")
            controls=dict(initial_latent_sha256=tensor_sha256(initial),
                source_tensor_sha256=tensor_sha256(source_normalized),
                context_tensor_sha256=tensor_sha256(context),mask_sha256=sha(out/"editable_mask.png"))
            old=assets["official_receipt"]
            audit["official_condition_match"]={k:controls[k]==old[k] for k in controls}
            require(all(audit["official_condition_match"].values()),"Official source/context/noise/mask mismatch")
            audit["official_controls"]=controls
            del parser,pred,masked,z_masked,z_source,initial
            teacher=read_rgb(assets["teacher"])
            with torch.random.fork_rng(devices=[0]),torch.no_grad():
                initialize_seed(SEED)
                # Use official stochastic posterior sampling, never .mode().
                teacher_latent=model.get_first_stage_encoding(model.encode_first_stage(teacher*2-1)).detach()
            audit["teacher_encoding"]=dict(policy="official VAE posterior.sample",seed=SEED,
                latent_sha256=tensor_sha256(teacher_latent),accepted_Xprime=False)
            conditioning={"c_concat":[context.detach()],"c_crossattn":[empty.detach()]}
            pair_metadata=dict(pair_id=PAIR_ID,source_sha256=source["image_sha256"],
                reference_sha256=target["image_sha256"],teacher_png_sha256=sha(assets["teacher"]),
                teacher_latent_sha256=tensor_sha256(teacher_latent),supervision_role=assets["fixture_role"])
            generator=torch.Generator(device="cpu").manual_seed(SEED)
            noise=torch.randn(teacher_latent.shape,generator=generator,dtype=torch.float32).cuda()
            alpha=model.alphas_cumprod[TIMESTEP]
            noisy=alpha.sqrt()*teacher_latent+(1-alpha).sqrt()*noise
            timestep=torch.tensor([TIMESTEP],device="cuda",dtype=torch.long)

        base_parameters={id(p):(p,p._version) for p in model.parameters()}
        with guard.work("zero_LoRA_equivalence"):
            with torch.no_grad():base_prediction=model.apply_model(noisy,timestep,conditioning).detach().cpu()
            injected=inject(model.model.diffusion_model,rank=4,alpha=4.,seed=SEED)
            model.eval()
            require(len(injected)==128,"Unexpected LoRA projection count")
            named=trainable(model)
            with torch.no_grad():zero_prediction=model.apply_model(noisy,timestep,conditioning).detach().cpu()
            delta=float((base_prediction-zero_prediction).abs().max())
            require(torch.equal(base_prediction,zero_prediction),"Zero-LoRA changes the baseline prediction")
            audit["zero_LoRA_equivalence"]=dict(exact_prediction_equal=True,max_abs_delta=delta,
                projection_count=len(injected),trainable_parameters=sum(p.numel() for p in named.values()),
                scope="Fixed teacher-noise prediction; not full-sampling equivalence")
            adapter_before={name:tensor_sha256(p) for name,p in named.items()}
            del base_prediction,zero_prediction,noisy

        captures={}
        def capture_input(label):
            def hook(module,inputs,output):
                x=inputs[0]
                if isinstance(x,torch.Tensor) and x.requires_grad:
                    x.retain_grad();captures[label]=x
            return hook
        def capture_output(label):
            def hook(module,inputs,output):
                if isinstance(output,torch.Tensor) and output.requires_grad:
                    output.retain_grad();captures[label]=output
            return hook
        def capture_attribute_outputs(module,inputs,output):
            for key,label in [("expression","E_expression_output"),("head","E_head_output")]:
                value=output.get(key)
                if isinstance(value,torch.Tensor) and value.requires_grad:
                    value.retain_grad();captures[label]=value
        hooks.append(loss_module.attributes.register_forward_hook(capture_attribute_outputs))
        hooks.append(loss_module.identity.register_forward_hook(capture_output("identity_output")))
        hooks.append(model.first_stage_model.decoder.register_forward_hook(capture_output("VAE_decoder_output")))
        hooks.append(loss_module.attributes.register_forward_hook(capture_input("E_attribute_input")))
        hooks.append(loss_module.identity.register_forward_hook(capture_input("identity_input")))
        hooks.append(model.model.diffusion_model.register_forward_hook(capture_output("UNet_prediction")))
        with guard.work("single_actual_backward_zero_updates"):
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            tick=time.perf_counter()
            loss,objective=training_objective(model,conditioning,teacher_latent,loss_module,targets,
                pair_metadata=pair_metadata,config=OBJECTIVE_CONFIG,seed=SEED,timestep=TIMESTEP,noise=noise)
            objective.update(supervision_role=assets["fixture_role"],accepted_Xprime_used=False,
                Xprime_argument_is_engineering_fixture=True)
            audit["objective"]=objective
            require(loss is not None and objective["optimizer_step_allowed"],"Invalid objective cannot backward")
            loss.backward()
            torch.cuda.synchronize()
            gradients={}
            for name,p in named.items():
                gradients[name]=dict(has_gradient=p.grad is not None,
                    finite=bool(torch.isfinite(p.grad).all()) if p.grad is not None else False,
                    norm=float(p.grad.double().norm()) if p.grad is not None else None)
            require(all(v["finite"] for v in gradients.values()),"Missing/nonfinite adapter gradient")
            require(any(v["norm"]>0 for v in gradients.values()),"All adapter gradients zero")
            chain={}
            for name in ["VAE_decoder_output","E_attribute_input","identity_input","E_expression_output",
                         "E_head_output","identity_output","UNet_prediction"]:
                tensor=captures.get(name);gradient=tensor.grad if tensor is not None else None
                chain[name]=dict(captured=tensor is not None,has_gradient=gradient is not None,
                    finite=bool(torch.isfinite(gradient).all()) if gradient is not None else False,
                    norm=float(gradient.double().norm()) if gradient is not None else None)
            require(all(v["finite"] and v["norm"]>0 for v in chain.values()),
                    "Incomplete actual auxiliary-to-G gradient chain")
            base_unchanged=all(p._version==version and not p.requires_grad and p.grad is None
                               for p,version in base_parameters.values())
            require(base_unchanged,"Frozen original G/VAE parameter changed or gained gradient")
            loss_module.assert_frozen(E_before)
            require(all(tensor_sha256(p)==adapter_before[name] for name,p in named.items()),
                    "Adapter values changed without an optimizer step")
            audit.update(backward=dict(completed=True,seconds=time.perf_counter()-tick,
                gradient_chain=chain,adapter_gradients=gradients,
                original_G_VAE_unchanged=True,E_identity_frozen=True,adapter_values_unchanged=True,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                note="At zero-start LoRA, A gradients can be zero while B gradients carry the first update signal"),
                actual_updates=0,optimizer_created=False,training_checkpoint_written=False)
            for p in named.values():p.grad=None
            del loss,captures
        for p,digest in assets["bound_files"].items():
            require(sha(p)==digest,"Bound original/fixture/plan file changed: "+p)
        audit["source_files_unchanged"]=True
        audit["evaluator_fingerprints_after"]=loss_module.fingerprints()
        audit["final_VAE_checkpointing"]=memory.report()
        audit["completed"]=True
        audit["conclusion"]="Actual SD2 zero-update backward engineering passed; no training or quality improvement established"
    except Exception as exc:
        audit["error"]=type(exc).__name__+": "+str(exc)
        audit["traceback"]=traceback.format_exc()
        (out/"error.txt").write_text(audit["traceback"])
        audit["conclusion"]="Engineering preflight failed; no fallback or parameter update performed"
    finally:
        for hook in hooks:hook.remove()
        if "torch" in locals() and torch.cuda.is_initialized():
            try:
                audit["exit_cuda_memory"]=dict(allocated_bytes=torch.cuda.memory_allocated(),
                    reserved_bytes=torch.cuda.memory_reserved(),
                    current_stage_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    current_stage_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    measurement="PyTorch allocator; complete per-stage peaks in resources/resource_log.jsonl")
            except Exception as memory_error:
                audit["exit_cuda_memory_error"]=str(memory_error)
        audit["wall_seconds"]=time.monotonic()-started
        write(out/"report.json",audit)
    print(json.dumps({k:audit[k] for k in ("completed","actual_updates","error","conclusion")}),flush=True)
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group()
    action.add_argument("--validate-only",action="store_true")
    action.add_argument("--execute-backward",action="store_true")
    parser.add_argument("--run-id")
    args=parser.parse_args()
    assets=validate_assets()
    if not args.execute_backward:
        print(json.dumps(dict(assets_valid=True,plan_sha256=PLAN_SHA,
            fixture_png=ref(assets["teacher"]),fixture_role=assets["fixture_role"],
            accepted_Xprime=False,actual_updates=0,GPU_started=False),ensure_ascii=False,indent=2))
        return
    result=execute(args.run_id,assets)
    raise SystemExit(0 if result["completed"] else 2)


if __name__=="__main__":main()
