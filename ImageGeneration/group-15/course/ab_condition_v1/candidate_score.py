"""CPU candidate diagnostics: frozen A-attributes and independent ArcFace.

Real train B is a reference, not Xprime. No FaceNet candidate scoring, no GPU,
no automatic approval. Failed/unattempted rows remain in the fixed denominator.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","TF_NUM_INTRAOP_THREADS"):os.environ[k]="2"
os.environ["TF_NUM_INTEROP_THREADS"]="1"
import argparse,collections,hashlib,inspect,json,math,subprocess,sys,time,traceback
from pathlib import Path
from .candidate_review_io import ROOT,require,sha,ref,load,write_new,load_batch,require_image
from course.diffusion_sft_v1.arcface_val8 import TASK_SHA,ARC_SHA,CORE_SHA,PROTOCOL,PROTOCOL_SHA

def cosine(a,b):
    require(len(a)==len(b) and len(a)>0,"Embedding shape mismatch")
    require(all(math.isfinite(float(x)) for x in list(a)+list(b)),"Nonfinite vector")
    na=math.sqrt(sum(float(x)**2 for x in a));nb=math.sqrt(sum(float(x)**2 for x in b))
    require(min(na,nb)>1e-8,"Zero vector")
    return max(-1.,min(1.,sum(float(x)*float(y) for x,y in zip(a,b))/(na*nb)))

def attribute_metrics(a,c):
    e,f=a["expression"],c["expression"];g,h=a["geometry"],c["geometry"]
    ra,rc=a["head_rotation_matrix"],c["head_rotation_matrix"]
    require(len(e)==len(f)==51 and len(g)==len(h)==3 and len(ra)==len(rc)==9,"Unexpected E dimensions")
    require(all(math.isfinite(float(x)) for x in e+f+g+h+ra+rc),"Nonfinite E")
    for rotation in (ra,rc):
        require(max(abs(sum(rotation[i*3+k]*rotation[j*3+k] for k in range(3))-(1 if i==j else 0))
                    for i in range(3) for j in range(3))<1e-4,"Invalid head rotation")
    rel=[[sum(ra[i*3+k]*rc[j*3+k] for k in range(3)) for j in range(3)] for i in range(3)]
    sine=math.sqrt(sum(x*x for x in [(rel[2][1]-rel[1][2])/2,(rel[0][2]-rel[2][0])/2,(rel[1][0]-rel[0][1])/2]))
    angle=math.degrees(math.atan2(sine,max(-1.,min(1.,(sum(rel[i][i] for i in range(3))-1)/2))))
    return dict(expression_cosine=cosine(e,f),expression_mse=sum((x-y)**2 for x,y in zip(e,f))/51,
                head_degrees=angle,mouth_mse=(g[0]-h[0])**2,eye_33_133_mse=(g[1]-h[1])**2,
                eye_362_263_mse=(g[2]-h[2])**2,proxy_only=True)

def measure_attributes(path,source,out,E,attributes_python):
    import numpy as np
    import torch
    from PIL import Image
    from course.diffusion_sft_v1.score_images import pixels,crop
    from course.models.nonidentity_deca import axis_angle_to_matrix
    out.mkdir(parents=True,exist_ok=False)
    rgb=pixels(path);cp=out/"fixed_A_box_crop256.png";crop(rgb,source["face_box_xyxy_norm"]).save(cp)
    cmd=[str(attributes_python),"-B",str(ROOT/"course/diffusion_sft_v1/score_roi.py"),
         "--image",str(cp),"--input-sha256",sha(cp),"--task",str(ROOT/"weights/mediapipe/face_landmarker_float16_v1.task"),
         "--out",str(out/"roi.json")]
    p=subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),capture_output=True,text=True)
    write_new(out/"roi_process.json",dict(command=cmd,returncode=p.returncode,stdout=p.stdout[-4000:],stderr=p.stderr[-4000:]))
    detected=load(out/"roi.json") if (out/"roi.json").is_file() else {}
    result=dict(input=ref(path),crop=ref(cp),face_box_xyxy_norm=source["face_box_xyxy_norm"],
                roi=source["source_roi"],detection_roi=detected.get("roi"),evaluation_roi_fixed_from_A=True,
                detected_face_count=detected.get("face_count",0))
    if p.returncode or not detected.get("completed") or detected.get("face_count")!=1:
        return dict(result,status="face_detection_failed",error=str(detected.get("reason") or "Expected exactly one face in fixed A crop"))
    tensor=torch.from_numpy(np.asarray(Image.open(cp)).copy()).permute(2,0,1)[None].float()/255.
    with torch.no_grad():
        value=E(tensor,source["source_roi"])
        presence=float(value["presence_logit"].item());valid=bool(value["geometry_valid"].all())
        valid=valid and presence>0 and all(bool(torch.isfinite(value[k]).all()) for k in ("expression","head","geometry"))
        features=dict(expression=value["expression"][0].cpu().tolist(),
                      head_rotation_matrix=axis_angle_to_matrix(value["head"])[0].flatten().cpu().tolist(),
                      geometry=value["geometry"][0].cpu().tolist())
    return dict(result,status="measured" if valid else "invalid_attributes",
                error="" if valid else "Nonfinite attributes, invalid geometry or nonpositive presence",
                presence_logit=presence,geometry_valid=bool(value["geometry_valid"].all()),features=features)

def image_requests(batch):
    images={}
    for row in batch["records"]:
        if row["status"]!="generated":continue
        for role,item in (("A",row["source"]),("B",row["reference"])):
            ident=role+"_"+(item["sample_id"] if role=="A" else item["target_id"])
            images[ident]=dict(image_id=ident,role=role,path=item["image_path"],sha256=item["image_sha256"])
        images["C_"+row["pair_id"]]=dict(image_id="C_"+row["pair_id"],role="C",path=row["output"]["path"],sha256=row["output"]["sha256"])
    return list(images.values())

def checked_request(path,digest):
    require(sha(path)==digest,"ArcFace request changed")
    r=load(path);require(r["schema"]=="candidate_arcface_request_v1","Wrong request schema")
    require(sha(r["batch"]["path"])==r["batch"]["sha256"],"Batch binding changed")
    batch=load(r["batch"]["path"])
    require(sha(batch["plan"]["path"])==batch["plan"]["sha256"],"Plan binding changed")
    require(r["images"]==image_requests(batch),"ArcFace image request differs from bound batch")
    for im in r["images"]:require(sha(im["path"])==im["sha256"],"Requested image changed")
    return r

def landmarks(request_path,digest,out):
    import numpy as np
    import mediapipe as mp
    from PIL import Image,ImageDraw
    from mediapipe.python.solutions import face_mesh_connections as topology
    request=checked_request(request_path,digest)
    require(mp.__version__=="0.10.21" and sha(ROOT/"weights/mediapipe/face_landmarker_float16_v1.task")==TASK_SHA,"Pinned MP differs")
    require(sha(ROOT/PROTOCOL)==PROTOCOL_SHA,"MP5 protocol differs")
    require(sha(inspect.getfile(topology))==load(ROOT/PROTOCOL)["topology_module_sha256"],"MP topology differs")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(
        model_asset_path=str(ROOT/"weights/mediapipe/face_landmarker_float16_v1.task"),delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=2,min_face_detection_confidence=.5,
        min_face_presence_confidence=.5,output_face_blendshapes=False,output_facial_transformation_matrixes=False)
    rows=[]
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for entry in request["images"]:
            row=dict(entry,status="failed",error="")
            try:
                rgb=np.asarray(require_image(entry["path"],entry["sha256"]))
                found=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
                row["face_count"]=len(found.face_landmarks)
                require(row["face_count"]==1,"Exactly one face required; no favorable-face selection")
                points=np.array([[p.x,p.y,p.z] for p in found.face_landmarks[0]],dtype=np.float64)
                require(len(points)>=468 and bool(np.isfinite(points).all()),"Invalid mesh")
                pix=points[:,:2]*512
                five=np.stack([(pix[33]+pix[133])/2,(pix[362]+pix[263])/2,pix[1],pix[61],pix[291]])
                require(bool(((five>=0)&(five<=512)).all()) and five[0,0]<five[1,0] and five[3,0]<five[4,0],"Invalid MP5 bounds/order")
                require(five[:2,1].mean()<five[2,1]<five[3:,1].mean() and np.linalg.matrix_rank(five-five.mean(0))==2,"Degenerate MP5")
                overlay=Image.fromarray(rgb);draw=ImageDraw.Draw(overlay)
                for x,y in five:draw.ellipse((x-3,y-3,x+3,y+3),fill="red",outline="white")
                op=out/(entry["image_id"]+"_landmarks.png");overlay.save(op)
                row.update(status="measured",five_points_xy_pixels=five.tolist(),overlay=ref(op))
            except Exception as error:row["error"]=repr(error)
            rows.append(row)
    write_new(out/"index.json",dict(completed=True,request=ref(request_path),protocol=ref(ROOT/PROTOCOL),
        CPU_delegate_requested=True,records=rows,actual_updates=0,test_pixels_read=False))

def embeddings(request_path,digest,index_path,out):
    import numpy as np
    from course.evaluation.identity_arcface import ArcFaceEvaluator
    request=checked_request(request_path,digest);index=load(index_path)
    require(index["request"]==ref(request_path) and index["protocol"]==ref(ROOT/PROTOCOL),"Landmark binding differs")
    require(sha(ROOT/PROTOCOL)==PROTOCOL_SHA and sha(ROOT/"course/evaluation/identity_arcface.py")==CORE_SHA
            and sha(ROOT/"weights/arcface/w600k_mbf.onnx")==ARC_SHA,"Pinned ArcFace protocol/core/weight differs")
    evaluator=ArcFaceEvaluator();require(evaluator.session.get_providers()==["CPUExecutionProvider"],"ArcFace must use CPU")
    require(len(request["images"])==len(index["records"]),"MP5 image count differs")
    rows=[]
    for entry,mark in zip(request["images"],index["records"]):
        require(entry["image_id"]==mark["image_id"] and entry["sha256"]==mark["sha256"],"MP5 row mismatch")
        row=dict(entry,status="failed",error="")
        try:
            require(mark["status"]=="measured","Retained landmark failure: "+str(mark.get("error") or ""))
            rgb=np.asarray(require_image(entry["path"],entry["sha256"]))
            vector=evaluator(rgb,mark["five_points_xy_pixels"])
            require(vector.shape==(512,) and bool(np.isfinite(vector).all()),"Invalid ArcFace vector")
            row.update(status="measured",embedding=vector.tolist(),embedding_sha256=hashlib.sha256(vector.tobytes()).hexdigest())
        except Exception as error:row["error"]=repr(error)
        rows.append(row)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    write_new(out/"embeddings.json",dict(completed=True,request=ref(request_path),landmarks=ref(index_path),records=rows,
        providers=evaluator.session.get_providers(),core_sha256=CORE_SHA,weight_sha256=ARC_SHA,
        model_source=ref(ROOT/"weights/arcface/w600k_mbf.onnx.source.json"),identity_threshold=None,actual_updates=0))

def score(args):
    import torch
    from course.models.geometry_affine_dp2_v1 import FullGeometryAttributesV1
    from course.models.native_relearn_utils_v1 import fp
    require(not torch.cuda.is_initialized(),"Unexpected initialized CUDA")
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    batch=load_batch(args.run_dir,args.plan_sha256,args.start_index,args.limit)
    out=Path(args.out).resolve();require(out.is_relative_to(ROOT.resolve()),"Output outside project");out.mkdir(parents=True,exist_ok=False)
    write_new(out/"batch.json",batch)
    report=dict(schema="candidate_cpu_diagnostics_v1",completed=False,CPU_only=True,GPU_used=False,
        actual_updates=0,accepted_Xprime_count=0,automatic_acceptance=False,test_pixels_read=False,
        plan=batch["plan"],batch=ref(out/"batch.json"),scorer=ref(__file__),records=[],global_errors=[],
        FaceNet_candidate_scoring_used=False,attribute_E_overlaps_generation_guidance=True,
        independent_identity_model="ArcFace w600k_mbf with pinned MP5 alignment",identity_threshold=None,naturalness_score=None)
    started=time.monotonic();E=None;cache={}
    try:
        require(sha(ROOT/"weights/mediapipe/face_landmarker_float16_v1.task")==TASK_SHA,"MP task changed")
        E=FullGeometryAttributesV1().to("cpu").eval().requires_grad_(False) # Do not whole-E.float(): preserve DEQUANTIZE constants.
        report["E_fingerprint_before"]=fp(E)
        for row in batch["records"]:
            rr={k:row[k] for k in ("pair_id","sample_id","target_id","seed","plan_index","attempt_run","status","error")}
            rr.update(accepted_Xprime=False,attributes={},errors=[])
            if row["status"]=="generated":
                try:
                    key=row["sample_id"]
                    if key not in cache:
                        value=measure_attributes(row["source"]["image_path"],row["source"],out/"attributes"/("A_"+key),E,Path(args.attributes_python))
                        dp=out/("A_"+key+"_attributes.json");write_new(dp,value);cache[key]=(value,ref(dp))
                    a,ar=cache[key]
                    c=measure_attributes(row["output"]["path"],row["source"],out/"attributes"/("C_"+row["pair_id"]),E,Path(args.attributes_python))
                    cp=out/("C_"+row["pair_id"]+"_attributes.json");write_new(cp,c)
                    rr["attribute_measurements"]={"A":ar,"C":ref(cp)}
                    require(a["status"]==c["status"]=="measured","Invalid attributes: "+str(a.get("error") or "")+" / "+str(c.get("error") or ""))
                    rr["attributes"]=attribute_metrics(a["features"],c["features"])
                except Exception as error:rr["errors"].append("attributes: "+repr(error))
            else:rr["errors"].append("generation: "+str(row.get("error") or row["status"]))
            report["records"].append(rr)
        report["E_fingerprint_after"]=fp(E)
        report["E_frozen_unchanged"]=report["E_fingerprint_before"]==report["E_fingerprint_after"] and all(not p.requires_grad and p.grad is None for p in E.parameters())
        require(report["E_frozen_unchanged"],"Frozen E changed")
    except Exception as error:
        report["global_errors"].append(repr(error));report["traceback"]=traceback.format_exc()
    recorded={r["pair_id"] for r in report["records"]}
    for row in batch["records"]:
        if row["pair_id"] not in recorded:
            report["records"].append({**{k:row[k] for k in ("pair_id","sample_id","target_id","seed","plan_index","attempt_run","status","error")},
                                      "attributes":{},"errors":["Global attribute-evaluator failure"],"accepted_Xprime":False})
    # ArcFace is measured independently even if an E measurement is invalid;
    # neither valid backbone can erase a failure from the other.
    request=dict(schema="candidate_arcface_request_v1",batch=ref(out/"batch.json"),images=image_requests(batch),accepted_Xprime_count=0)
    rp=out/"arcface_requests.json";write_new(rp,request)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="")
    stages=[
        [args.attributes_python,"-B","-m","course.ab_condition_v1.candidate_score","--landmarks-request",str(rp),"--request-sha256",sha(rp),"--stage-out",str(out/"arcface_landmarks")],
        [str(ROOT/".envs/course/bin/python"),"-B","-m","course.ab_condition_v1.candidate_score","--embeddings-request",str(rp),"--request-sha256",sha(rp),"--landmarks-index",str(out/"arcface_landmarks/index.json"),"--stage-out",str(out/"arcface")]]
    arc_status="not_completed"
    for n,command in enumerate(stages):
        p=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True)
        write_new(out/f"arcface_stage{n}.json",dict(command=command,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
        if p.returncode:
            report["global_errors"].append("ArcFace CPU stage failed: "+str(n));break
    else:
        arc=load(out/"arcface/embeddings.json");am={x["image_id"]:x for x in arc["records"]};arc_status="completed"
        report["arcface_embeddings"]=ref(out/"arcface/embeddings.json")
        for rr in report["records"]:
            rr["arcface"]={}
            if rr["status"]!="generated":continue
            try:
                a=am["A_"+rr["sample_id"]];b=am["B_"+rr["target_id"]];c=am["C_"+rr["pair_id"]]
                require(all(v["status"]=="measured" for v in (a,b,c)),"Retained ArcFace failure: "+"; ".join(str(v.get("error") or "") for v in (a,b,c)))
                ca=cosine(c["embedding"],a["embedding"]);cb=cosine(c["embedding"],b["embedding"])
                rr["arcface"]=dict(source_identity_cosine=ca,reference_identity_cosine=cb,reference_minus_source_cosine=cb-ca,proxy_only=True)
            except Exception as error:rr["errors"].append("ArcFace: "+repr(error))
    report["CUDA_initialized"]=torch.cuda.is_initialized()
    if report["CUDA_initialized"]:report["global_errors"].append("Unexpected CUDA initialization")
    report["generation_status_counts"]=dict(collections.Counter(r["status"] for r in report["records"]))
    report["selected_pair_count"]=len(report["records"])
    report["attribute_valid_pairs"]=sum(bool(r["attributes"]) for r in report["records"])
    report["arcface_valid_pairs"]=sum(bool(r.get("arcface")) for r in report["records"])
    report["arcface_stage_status"]=arc_status
    report["all_selected_generated"]=all(r["status"]=="generated" for r in report["records"])
    report["all_generated_metrics_valid"]=all(bool(r["attributes"]) and bool(r.get("arcface")) for r in report["records"] if r["status"]=="generated")
    report["completed"]=not report["global_errors"] and arc_status=="completed"
    report["wall_seconds"]=time.monotonic()-started
    report["limitations"]=["Continuous proxies only; no calibrated identity, privacy or naturalness pass threshold.",
        "Attribute E participates in source guidance. ArcFace backbone is independent but uses existing MP5 alignment, not original InsightFace detection.",
        "Real B is from user train data; C remains unapproved until actual visual review. Scores never create Xprime.",
        "Failed and unattempted rows remain in the selected denominator. Repeated attempts must stay separately indexed by plan_index and attempt_run."]
    write_new(out/"report.json",report)
    print(json.dumps(dict(out=str(out),completed=report["completed"],generation=report["generation_status_counts"],
                         attribute_valid=report["attribute_valid_pairs"],arcface_valid=report["arcface_valid_pairs"],accepted_Xprime_count=0)),flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir");p.add_argument("--plan-sha256");p.add_argument("--out")
    p.add_argument("--start-index",type=int,default=0);p.add_argument("--limit",type=int,default=16)
    p.add_argument("--attributes-python",default=str(ROOT/".envs/attributes/bin/python"))
    p.add_argument("--landmarks-request");p.add_argument("--embeddings-request");p.add_argument("--request-sha256")
    p.add_argument("--landmarks-index");p.add_argument("--stage-out")
    p.add_argument("--validate-only",action="store_true")
    a=p.parse_args()
    if a.landmarks_request:landmarks(a.landmarks_request,a.request_sha256,a.stage_out)
    elif a.embeddings_request:embeddings(a.embeddings_request,a.request_sha256,a.landmarks_index,a.stage_out)
    else:
        require(all((a.run_dir,a.plan_sha256,a.out)),"Supply run-dir, plan-sha256 and out")
        if a.validate_only:
            b=load_batch(a.run_dir,a.plan_sha256,a.start_index,a.limit)
            print(json.dumps(dict(selected=b["selected_pair_ids"],statuses=[x["status"] for x in b["records"]],models_loaded=False,GPU_used=False)));return
        r=score(a);raise SystemExit(0 if r["completed"] else 2)
if __name__=="__main__":main()

