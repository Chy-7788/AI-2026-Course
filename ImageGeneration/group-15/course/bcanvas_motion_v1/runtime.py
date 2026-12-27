"""B-only native SD2 inpaint with detached A-motion latent guidance.

Only root may instantiate Runtime. No training, learned adapter, identity model,
FaRL network or A-image path is supplied to the generator.
"""
from __future__ import annotations
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types
from types import SimpleNamespace

from .common import ROOT,BASE_SHA,PROTOCOL,binding,require,save_new,sha


def detect_roi_cpu(rgb256,path,attributes_python):
    import json
    import numpy as np
    from PIL import Image
    path=Path(path);path.mkdir()
    pixels=(rgb256.detach()[0].permute(1,2,0).cpu().numpy()*255+.5).clip(0,255).astype(np.uint8)
    image=path/"detector_RGB256.png";Image.fromarray(pixels).save(image)
    command=[str(attributes_python),"-B",str(ROOT/"course/diffusion_sft_v1/score_roi.py"),
        "--image",str(image),"--input-sha256",sha(image),"--task",str(ROOT/"weights/mediapipe/face_landmarker_float16_v1.task"),
        "--out",str(path/"roi.json")]
    process=subprocess.run(command,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),capture_output=True,text=True,timeout=60)
    save_new(path/"process.json",dict(command=command,returncode=process.returncode,stdout=process.stdout,stderr=process.stderr))
    require(process.returncode==0 and (path/"roi.json").is_file(),"B-own official ROI process failed")
    result=json.loads((path/"roi.json").read_text())
    require(result.get("completed") is True and result.get("face_count")==1,"Exactly one own-B face required")
    return result["roi"],binding(path/"roi.json")


def prepare_B_geometry_cpu(row,out,attributes_python):
    """Own-B detection is completed before pilot GPU model initialization."""
    import torch
    import numpy as np
    from PIL import Image
    from course.naturalness_deterministic_policy_v1.policy import fixed_crop256_cpu
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    require(sha(row["image"]["path"])==row["image"]["sha256"],"B canvas changed")
    with Image.open(row["image"]["path"]) as image:
        require(image.mode=="RGB" and image.size==(512,512),"Bound RGB512 required")
        B=torch.from_numpy(np.asarray(image).copy()).permute(2,0,1)[None].float()/255.
    with torch.no_grad():
        full=fixed_crop256_cpu(B,[0.,0.,1.,1.])
        roi_full,full_ref=detect_roi_cpu(full,out/"fullframe_detection",attributes_python)
        side=min(1.,1.5*max(float(roi_full["width"]),float(roi_full["height"])))
        x0=min(max(float(roi_full["x_center"])-side/2,0.),1.-side)
        y0=min(max(float(roi_full["y_center"])-side/2,0.),1.-side)
        box=[x0,y0,x0+side,y0+side]
        crop=fixed_crop256_cpu(B,box)
        roi_crop,crop_ref=detect_roi_cpu(crop,out/"own_crop_detection",attributes_python)
    receipt=dict(b_id=row["b_id"],B_input=row["image"],
        B_own_crop=dict(face_box_xyxy_norm=box,source_roi=roi_crop),
        B_own_detection=dict(fullframe=full_ref,crop=crop_ref),
        crop_rule=PROTOCOL["B_crop_detection"],diffusion_E_models_loaded=False,CPU_detector_loaded=True,GPU_used=False,
        sampling_executed=False,actual_training_updates=0,A_box_or_ROI_used=False)
    save_new(out/"receipt.json",receipt)
    return dict(**receipt,receipt=binding(out/"receipt.json"))


def tensor_sha(value):
    import hashlib
    import torch
    value=value.detach().cpu().contiguous()
    return hashlib.sha256(str((str(value.dtype),tuple(value.shape))).encode()+value.view(torch.uint8).numpy().tobytes()).hexdigest()


class Runtime:
    def __init__(self,out,attributes_python,B_geometry=None):
        import torch
        from course.diffusion_sft_v1.resource import ResourceGuard
        from course.official_ab_audit_v1.memory import install_decoder_checkpointing,offload_text_encoder_after_conditioning
        from course.models.geometry_affine_dp2_v1 import FullGeometryAttributesV1
        from course.naturalness_deterministic_policy_v1.policy import mp_forward_cpu_crop
        from course.models.native_relearn_utils_v1 import fp
        self.out=Path(out);self.attributes_python=Path(attributes_python);self.torch=torch
        self.B_geometry=B_geometry or {}
        self.guard=ResourceGuard(self.out/"resources")
        require(os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","Strict cuBLAS workspace required")
        torch.use_deterministic_algorithms(True)
        repo=ROOT/"third_party/Face-Anonymization"
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        os.chdir(repo);sys.path.insert(0,str(repo))
        with self.guard.work("import_original_inpaint_interfaces",gpu_compute=False):
            from omegaconf import OmegaConf
            from ldm.util import instantiate_from_config
            from ldm.models.diffusion.ddim import DDIMSampler
            from ldm.modules.diffusionmodules.util import noise_like
            from main import initialize_seed
            from optimization import Optimization
            from FaceParsing.interface import FaceParsing
        self.seed=initialize_seed;self.Optimization=Optimization;self.FaceParsing=FaceParsing
        base=ROOT/"weights/face_diffusion/512-inpainting-ema.ckpt"
        with self.guard.work("load_same_original_G0",gpu_compute=False):
            require(sha(base)==BASE_SHA,"Original G0 changed")
            self.seed(0)
            cfg=OmegaConf.load(repo/"configs/stable-diffusion/v2-inpainting-inference.yaml")
            cfg.model.params.cond_stage_config.params.version=None
            model=instantiate_from_config(cfg.model)
            state=torch.load(base,map_location="cpu",weights_only=True)["state_dict"]
            mismatch=model.load_state_dict(state,strict=False);del state
            require(not mismatch.missing_keys and model.parameterization=="eps","Same G0/config required")
            self.model=model.float().requires_grad_(False).eval().cuda()
        with self.guard.work("cache_original_empty_text"),torch.no_grad():
            self.empty=model.cond_stage_model.encode([""]).detach()
            self.text_offload=offload_text_encoder_after_conditioning(model,[self.empty])
        with self.guard.work("load_frozen_motion_E_and_parser",gpu_compute=False):
            self.attributes=FullGeometryAttributesV1().cuda().requires_grad_(False).eval()
            self.attributes.mp.forward=types.MethodType(mp_forward_cpu_crop,self.attributes.mp)
            self.parser=FaceParsing(torch.device("cuda:0")).requires_grad_(False).eval()
            self.memory=install_decoder_checkpointing(model,checkpoint_farl=False)
        self.versions=[(p,p._version) for m in (self.model,self.attributes,self.parser) for p in m.parameters()]
        self.initial_E=fp(self.attributes)
        self.initial_parser=fp(self.parser)
        self.A_cache={};self.B_cache={};self.preparation_failures={};self.current=None;self.trace=[];self.guidance_mode="off"
        owner=self
        class MotionSampler(DDIMSampler):
            def __init__(sampler):
                # Exactly the original initializer's non-FaRL fields. The original
                # schedule/loop/p_sample remain inherited; no AttrLoss is built.
                sampler.model=model;sampler.ddpm_num_timesteps=model.num_timesteps
                sampler.schedule="linear";sampler.device=torch.device("cuda:0")
                sampler.attribute_loss=None
            def p_sample_ddim(sampler,x,c,t,index,**kwargs):
                owner.timestep=int(t[0].item());owner.current_index=int(index);owner.last_guidance=None
                rng_before=tensor_sha(torch.cuda.get_rng_state(0))
                with torch.random.fork_rng(devices=[0]):
                    replay=noise_like(x.shape,x.device,kwargs.get("repeat_noise",False))
                    noise_sha=tensor_sha(replay)
                result=super().p_sample_ddim(x,c,t,index,**kwargs)
                require(owner.last_guidance is not None,"Original step omitted motion diagnostic")
                owner.trace.append(dict(ordinal=len(owner.trace),timestep=owner.timestep,index=int(index),
                    step_noise_sha256=noise_sha,CUDA_RNG_before_sha256=rng_before,
                    CUDA_RNG_after_sha256=tensor_sha(torch.cuda.get_rng_state(0)),**owner.last_guidance))
                return result
            def attr_opt(sampler,x0,image,target_image,sim_weight,dissim_weight,optim_weight):
                gradient,diagnostic=owner.motion_gradient(x0)
                owner.last_guidance=diagnostic
                return gradient
        self.sampler=MotionSampler()
        with self.guard.work("native_DDIM_schedule"):
            self.sampler.make_schedule(45,ddim_eta=1.,verbose=False,_t=1000)
        require(len(self.sampler.ddim_timesteps)==46,"Expected original 46-step schedule")
        save_new(self.out/"model_audit.json",dict(protocol=PROTOCOL,base=binding(base),
            original_missing_keys=list(mismatch.missing_keys),E_fingerprint=self.initial_E,
            parser_fingerprint=self.initial_parser,empty_text_sha256=tensor_sha(self.empty),
            text_offload=self.text_offload,FaRL_loaded=False,identity_model_loaded=False,
            student_or_adapter_or_LoRA_loaded=False,actual_updates=0,optimizer_created=False,
            E_input_gradient_path="VAE decode -> B-own float crop -> frozen E -> A detached target",
            native_DDIM_initializer_change="omit AttrLoss construction; retain original schedule/loop/p_sample and replace only attr_opt",
            quality_improvement_claimed=False))

    def rgb(self,path):
        import numpy as np
        from PIL import Image
        with Image.open(path) as image:
            require(image.mode=="RGB" and image.size==(512,512),"Bound RGB512 required")
            rgb=np.asarray(image).copy()
        return self.torch.from_numpy(rgb).permute(2,0,1)[None].float().cuda()/255.

    def attributes_of(self,rgb,crop):
        from course.naturalness_deterministic_policy_v1.policy import fixed_crop256_cpu
        from course.models.nonidentity_deca import axis_angle_to_matrix
        measured=self.attributes(fixed_crop256_cpu(rgb,crop["face_box_xyxy_norm"]),crop["source_roi"])
        measured["rotation"]=axis_angle_to_matrix(measured["head"])
        return measured

    def extract_A(self,row):
        key=row["sample_id"]
        if key in self.A_cache:return self.A_cache[key]
        require(("A",key) not in self.preparation_failures,"A preparation previously failed; no retry: "+key)
        source=row["source"]
        dest=self.out/("A_features_"+key);dest.mkdir()
        self.preparation_failures[("A",key)]=True
        require(sha(source["image_path"])==source["image_sha256"],"A image changed")
        with self.guard.work("extract_A_motion_"+key),self.torch.no_grad():
            rgb_A=self.rgb(source["image_path"])
            measured=self.attributes_of(rgb_A,source)
            require(bool((measured["presence_logit"]>0).all()) and bool(measured["geometry_valid"].all()),"A motion E unavailable")
            target={name:measured[name].detach().clone() for name in ("expression","rotation","geometry")}
            E63=self.torch.cat((target["expression"],target["rotation"].flatten(1),target["geometry"]),dim=1)
            del rgb_A,measured
        state={name:value.cpu() for name,value in target.items()};state["E63"]=E63.cpu()
        self.torch.save(state,dest/"motion_only.pt")
        save_new(dest/"receipt.json",dict(sample_id=key,A_input=dict(path=source["image_path"],sha256=source["image_sha256"]),
            A_own_crop=dict(face_box_xyxy_norm=source["face_box_xyxy_norm"],source_roi=source["source_roi"]),
            motion_only=binding(dest/"motion_only.pt"),E63_sha256=tensor_sha(E63),
            A_RGB_to_G=False,A_VAE_encode_count=0,FaRL_A_forward_count=0,actual_updates=0))
        result=dict(target=target,E63=E63,receipt=binding(dest/"receipt.json"))
        self.A_cache[key]=result
        del self.preparation_failures[("A",key)]
        return result

    def prepare_B(self,row):
        from PIL import Image
        import numpy as np
        bid=row["b_id"]
        if bid in self.B_cache:return self.B_cache[bid]
        require(("B",bid) not in self.preparation_failures,"B preparation previously failed; no retry: "+bid)
        dest=self.out/("B_canvas_"+bid);dest.mkdir()
        self.preparation_failures[("B",bid)]=True
        require(sha(row["image"]["path"])==row["image"]["sha256"],"B canvas changed")
        geometry=self.B_geometry.get(bid)
        if geometry is None:
            geometry=prepare_B_geometry_cpu(row,dest/"geometry_CPU",self.attributes_python)
        require(geometry["B_input"]==row["image"],"Own-B CPU geometry belongs to another input")
        require(sha(geometry["receipt"]["path"])==geometry["receipt"]["sha256"],"B geometry receipt changed")
        crop_meta=geometry["B_own_crop"]
        torch=self.torch;model=self.model
        with self.guard.work("prepare_B_only_context_"+bid),torch.no_grad():
            B=self.rgb(row["image"]["path"])
            pred=self.parser(B*2-1)
            operation=self.Optimization(SimpleNamespace(device=torch.device("cuda:0"),dataloader=None,
                source_dir="B-only",target_path="unused",anonymized_image_dir=str(dest),image_size=512,
                diffusion_steps=45,sim_weight=0.,dissim_weight=0.,optim_weight=0.,
                masks=PROTOCOL["B_mask_labels"],excluded_masks=[]),self.sampler,self.seed)
            mask=operation.create_mask_with_exclusions(pred,PROTOCOL["B_mask_labels"],[],dilate=False).reshape(1,1,512,512)
            require(0<float(mask.sum())<512*512,"Nonempty local B face mask required")
            self.seed(PROTOCOL["context_encoding_seed"])
            parts=[]
            for key in model.concat_keys:
                if key==model.masked_image_key:
                    part=model.get_first_stage_encoding(model.encode_first_stage((B*2-1)*(1-mask)))
                else:
                    require(key=="mask","Unknown original inpaint key")
                    part=torch.nn.functional.interpolate(mask,size=(64,64))
                parts.append(part)
            concat=torch.cat(parts,dim=1).detach()
            B_latent=model.get_first_stage_encoding(model.encode_first_stage(B*2-1)).detach()
            latent_mask=torch.nn.functional.interpolate(mask,size=(64,64)).detach()
        Image.fromarray((mask[0,0].cpu().numpy()*255).astype(np.uint8)).save(dest/"editable_mask.png")
        Image.fromarray((((B*2-1)*(1-mask))[0].permute(1,2,0).cpu().numpy()*127.5+127.5).clip(0,255).astype(np.uint8)).save(dest/"B_masked_context.png")
        state=dict(B_concat=concat.cpu(),B_latent=B_latent.cpu())
        torch.save(state,dest/"B_conditioning.pt")
        receipt=dict(b_id=bid,B_input=row["image"],B_own_crop=crop_meta,
            B_own_detection=geometry["B_own_detection"],B_geometry_CPU=geometry["receipt"],
            crop_rule="square side=1.5 max own ROI width/height; shifted into frame without aspect distortion",
            mask=binding(dest/"editable_mask.png"),condition=binding(dest/"B_conditioning.pt"),
            B_concat_sha256=tensor_sha(concat),B_latent_sha256=tensor_sha(B_latent),
            mask_source="B only",context_source="B only",initial_latent_source="B only",
            A_RGB_to_G=False,A_crop_or_alignment_reused_for_B=False,actual_updates=0)
        save_new(dest/"receipt.json",receipt)
        result=dict(B=B,B_concat=concat,B_latent=B_latent,mask=mask,B_crop=crop_meta,
            latent_mask=latent_mask,receipt=binding(dest/"receipt.json"))
        self.B_cache[bid]=result
        del self.preparation_failures[("B",bid)]
        return result

    def prepare_case(self,Arow,Brow,out):
        out=Path(out);out.mkdir(parents=True,exist_ok=False)
        A=self.extract_A(Arow);B=self.prepare_B(Brow)
        prepared=dict(**B,A_target=A["target"],E63=A["E63"],A_receipt=A["receipt"],directory=out)
        prepared["condition"]=self.condition(prepared)
        save_new(out/"prepared.json",dict(A_features=A["receipt"],B_canvas=B["receipt"],
            A_motion_E63_sha256=tensor_sha(A["E63"]),B_condition_sha256=tensor_sha(B["B_concat"]),
            B_latent_sha256=tensor_sha(B["B_latent"]),A_RGB_in_prepared=False,
            generator_condition_roles="B canvas plus empty text; A only external motion E",actual_updates=0))
        return prepared

    def condition(self,prepared):
        return dict(c_concat=[prepared["B_concat"]],c_crossattn=[self.empty])

    def predict(self,state,timestep,prepared):
        return self.model.apply_model(state,timestep,self.condition(prepared))

    def motion_gradient(self,predicted_x0):
        torch=self.torch
        diagnostic=dict(guidance_mode=self.guidance_mode,attribute_available=None,guidance_applied=False,
            attr_loss=None,raw_gradient_l2=None,masked_gradient_l2=None,bounded_gradient_l2=0.,
            gradient_scale=None,FaRL_forward=False)
        if self.guidance_mode=="off" or self.timestep>PROTOCOL["guidance_timestep_max"]:
            diagnostic["status"]="control_off" if self.guidance_mode=="off" else "early_step_not_enabled"
            return torch.zeros_like(predicted_x0),diagnostic
        import torch.nn.functional as F
        with torch.enable_grad():
            leaf=predicted_x0.detach().requires_grad_(True)
            decoded=(self.model.decode_first_stage(leaf)+1)/2
            rgb=decoded.clamp(0,1)
            measured=self.attributes_of(rgb,self.current["B_crop"])
            finite=all(bool(torch.isfinite(measured[name]).all()) for name in ("expression","rotation","geometry","presence_logit"))
            require(finite,"Nonfinite E guidance features")
            valid=bool((measured["presence_logit"]>0).all()) and bool(measured["geometry_valid"].all())
            diagnostic.update(attribute_available=valid,clamped_pixel_fraction=float(((decoded<0)|(decoded>1)).float().mean().detach()))
            if not valid:
                diagnostic.update(status="unavailable_E_correction_skipped",unavailable_reason="fixed B-own crop E presence/geometry invalid")
                return torch.zeros_like(predicted_x0),diagnostic
            target=self.current["A_target"];weights=PROTOCOL["attribute_weights"]
            terms=dict(expression_mse=F.mse_loss(measured["expression"],target["expression"]),
                head_chordal=(measured["rotation"]-target["rotation"]).square().sum()/8,
                mouth_mse=(measured["geometry"]-target["geometry"]).square()[0,0],
                eye_mse_each=(measured["geometry"]-target["geometry"]).square()[0,1:].sum())
            loss=sum(weights[name]*value for name,value in terms.items())
            gradient=torch.autograd.grad(loss,leaf)[0].detach()
        require(bool(torch.isfinite(gradient).all()),"Nonfinite motion gradient")
        raw=float(gradient.double().norm());gradient=gradient*self.current["latent_mask"]
        masked=float(gradient.double().norm())
        scale=min(PROTOCOL["gradient_scale_cap"],PROTOCOL["attribute_gradient_L2_cap"]/masked) if masked>0 else 0.
        bounded=(gradient*scale).detach()
        sigma=float(self.sampler.ddim_sigmas[self.current_index])
        diagnostic.update(status="applied" if masked>0 else "valid_zero_gradient",guidance_applied=masked>0,
            attr_loss=float(loss.detach()),raw_gradient_l2=raw,masked_gradient_l2=masked,
            bounded_gradient_l2=float(bounded.double().norm()),gradient_scale=scale,
            actual_sigma_times_gradient_l2=sigma*float(bounded.double().norm()),
            components={name:float(value.detach()) for name,value in terms.items()})
        return bounded,diagnostic

    def sample(self,prepared,seed,guidance="motion"):
        self.current=prepared;self.trace=[];self.guidance_mode=guidance
        torch=self.torch;self.seed(seed)
        with torch.no_grad():
            initial=self.model.q_sample(prepared["B_latent"],torch.tensor([999],device="cuda:0"))
        initial_sha=tensor_sha(initial)
        latent,_=self.sampler.sample(45,1,[4,64,64],self.condition(prepared),verbose=False,
            eta=1.,unconditional_guidance_scale=0.,unconditional_conditioning=self.condition(prepared),
            x_T=initial,_t=1000,log_every_t=1,
            image=prepared["B"],target_image=prepared["B"],sim_weight=0.,dissim_weight=0.,optim_weight=0.)
        require(len(self.trace)==46 and bool(torch.isfinite(latent).all()),"Finite complete native schedule required")
        return latent,initial_sha,self.trace

    def generate(self,Arow,Brow,pair,out,guidance="motion"):
        from PIL import Image
        import numpy as np
        started=time.monotonic();out=Path(out);self.trace=[]
        record=dict(pair)
        record.update(status="failed",generated=False,protocol=PROTOCOL,A_features_only=True,B_canvas_only=True,
            guidance=guidance,actual_training_updates=0,optimizer_created=False,accepted_Xprime=False)
        prepared=None
        try:
            prepared=self.prepare_case(Arow,Brow,out)
            with self.guard.work("Bcanvas_"+pair["candidate_id"]):
                latent,initial_sha,trace=self.sample(prepared,pair["seed"],guidance)
                with self.torch.no_grad():
                    image=(self.model.decode_first_stage(latent).clamp(-1,1)[0]+1)/2
                    pixels=(image.permute(1,2,0).cpu().numpy()*255+.5).clip(0,255).astype(np.uint8)
                Image.fromarray(pixels).save(out/"C.png")
                self.check_frozen()
            save_new(out/"guidance.json",trace)
            record.update(status="generated",generated=True,output=binding(out/"C.png"),prepared=binding(out/"prepared.json"),
                initial_latent_sha256=initial_sha,step_noise_sha256=[row["step_noise_sha256"] for row in trace],
                actual_steps=len(trace),available_motion_steps=sum(row["attribute_available"] is True for row in trace),
                unavailable_late_motion_steps=sum(row["attribute_available"] is False for row in trace),
                applied_motion_steps=sum(row["guidance_applied"] for row in trace))
        except BaseException as error:
            record.update(error=type(error).__name__+": "+str(error),traceback=traceback.format_exc())
            out.mkdir(parents=True,exist_ok=True)
            if self.trace:save_new(out/"partial_guidance.json",self.trace)
            if isinstance(error,(KeyboardInterrupt,SystemExit)) or "out of memory" in str(error).lower():
                record["elapsed_seconds"]=time.monotonic()-started
                save_new(out/"receipt.json",record);raise
        record["elapsed_seconds"]=time.monotonic()-started
        save_new(out/"receipt.json",record)
        print({key:record.get(key) for key in ("candidate_id","status","actual_steps","applied_motion_steps","error")},flush=True)
        return record

    def check_frozen(self,final=False):
        require(all(not p.requires_grad and p.grad is None and p._version==version for p,version in self.versions),"Frozen G0/E/parser changed")
        if final:
            from course.models.native_relearn_utils_v1 import fp
            require(fp(self.attributes)==self.initial_E and fp(self.parser)==self.initial_parser,"Frozen E/parser bytes changed")

    def close(self):
        self.memory.restore()
