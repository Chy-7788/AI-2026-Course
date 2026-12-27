"""Persistent CPU MediaPipe MP5 service; no Torch, training or image writes.

stdin: JSON header line, then exactly 512*512*3 RGB uint8 bytes for detect.
stdout: one JSON line per response. MediaPipe logging stays on stderr.
Every detect independently processes its current full512 image in IMAGE mode.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "weights/mediapipe/face_landmarker_float16_v1.task"
TASK_SHA = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
PROTOCOL = ROOT / "outputs/course/diffusion_sft_v1/arcface_probe008_c1_review001/landmark_protocol_precommitted.json"
PROTOCOL_SHA = "0dbfff71d861cfe55fd39fea87f80f4e6b8e8477fd2dc7bce9ce50ca799bc349"
TOPOLOGY_SHA = "cc7171e44d0612db38720cb2fd2516c395992cdd7457efe341543be6f3c22d87"
FRAME_BYTES = 512 * 512 * 3
SCHEMA = "identity_only_mp5_pipe_v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit(value):
    sys.stdout.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def exact_read(stream, length):
    chunks = []
    while length:
        block = stream.read(length)
        require(bool(block), "EOF inside RGB payload")
        chunks.append(block); length -= len(block)
    return b"".join(chunks)


def fit_matrix(five):
    """Exact existing evaluator's float64 five-point SVD, then float32 M."""
    import numpy as np
    source = np.asarray(five, dtype=np.float64)
    target = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                       [41.5493,92.3655],[70.7299,92.2041]], dtype=np.float32).astype(np.float64)
    source_center = source.mean(0); target_center = target.mean(0)
    centered = source-source_center; desired = target-target_center
    u, singular, v = np.linalg.svd(desired.T@centered/len(source))
    signs = np.ones(2)
    if np.linalg.det(u)*np.linalg.det(v)<0:
        signs[-1] = -1
    rotation = u@np.diag(signs)@v
    scale = (singular*signs).sum()/((centered**2).sum()/len(source))
    offset = target_center-scale*rotation@source_center
    matrix = np.concatenate([scale*rotation,offset[:,None]],axis=1).astype(np.float32)
    require(bool(np.isfinite(matrix).all()) and abs(np.linalg.det(matrix[:,:2]))>1e-12,
            "Invalid fitted current-image affine")
    return matrix


def main():
    # Child-only CPU policy; importing this module never changes parent env.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","TF_NUM_INTRAOP_THREADS"):
        os.environ[name] = "2"
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    try:
        import numpy as np
        import mediapipe as mp
        from mediapipe.python.solutions import face_mesh_connections as topology
        require(mp.__version__=="0.10.21", "Pinned MediaPipe version differs")
        require(sha(TASK)==TASK_SHA and sha(PROTOCOL)==PROTOCOL_SHA, "Task/MP5 protocol changed")
        require(sha(inspect.getfile(topology))==TOPOLOGY_SHA, "Pinned mesh topology changed")
        options = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(
            model_asset_path=str(TASK), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=2,
            min_face_detection_confidence=.5, min_face_presence_confidence=.5,
            output_face_blendshapes=False, output_facial_transformation_matrixes=False)
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            emit(dict(schema=SCHEMA,event="ready",status="ok",CPU_delegate=True,task_sha256=TASK_SHA,
                protocol_sha256=PROTOCOL_SHA,topology_sha256=TOPOLOGY_SHA,mediapipe_version=mp.__version__,
                worker_sha256=sha(__file__),running_mode="IMAGE",num_faces=2,
                detection_confidence=.5,presence_confidence=.5,frame_bytes=FRAME_BYTES,
                full_RGB512_input=True,no_detector_ROI_from_A=True,no_cached_matrix=True,
                limitation="Project MP mesh-to-five-point adapter, not upstream InsightFace detector landmarks"))
            sequence = 0
            while True:
                line = sys.stdin.buffer.readline(4097)
                if not line:
                    break
                require(len(line)<=4096 and line.endswith(b"\n"), "Oversized/incomplete request header")
                header = json.loads(line)
                require(header.get("schema")==SCHEMA, "Wrong request schema")
                if header.get("operation")=="shutdown":
                    emit(dict(schema=SCHEMA,event="bye",status="ok",requests=sequence)); break
                require(header.get("operation")=="detect" and header.get("payload_bytes")==FRAME_BYTES,
                        "Expected exact RGB512 detect frame")
                request_id = header.get("request_id")
                require(isinstance(request_id,str) and 0<len(request_id)<=160, "Bounded request_id required")
                payload = exact_read(sys.stdin.buffer,FRAME_BYTES)
                sequence += 1; started = time.monotonic()
                row = dict(schema=SCHEMA,event="result",request_id=request_id,sequence=sequence,status="failed",
                    input_uint8_sha256=hashlib.sha256(payload).hexdigest(),face_count=None,
                    five_points_xy_pixels=None,affine_matrix=None,current_image_independently_detected=True,
                    matrix_fallback_used=False,landmarks_detached=True)
                try:
                    require(row["input_uint8_sha256"]==header.get("input_uint8_sha256"), "RGB payload SHA mismatch")
                    rgb = np.frombuffer(payload,dtype=np.uint8).reshape(512,512,3).copy()
                    found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
                    row["face_count"] = len(found.face_landmarks)
                    require(row["face_count"]==1, "Exactly one current-image face required; no favorable-face selection")
                    points = np.array([[p.x,p.y,p.z] for p in found.face_landmarks[0]],dtype=np.float64)
                    require(len(points)>=468 and bool(np.isfinite(points).all()), "Invalid current-image mesh")
                    pix = points[:,:2]*512
                    five = np.stack([(pix[33]+pix[133])/2,(pix[362]+pix[263])/2,pix[1],pix[61],pix[291]])
                    require(bool(((five>=0)&(five<=512)).all()) and five[0,0]<five[1,0] and five[3,0]<five[4,0],
                            "Invalid MP5 bounds/order")
                    require(five[:2,1].mean()<five[2,1]<five[3:,1].mean()
                            and np.linalg.matrix_rank(five-five.mean(0))==2, "Degenerate MP5")
                    matrix = fit_matrix(five)
                    row.update(status="ok",landmark_count=len(points),five_points_xy_pixels=five.tolist(),
                        affine_matrix=matrix.tolist(),mesh_xyz_float64_sha256=hashlib.sha256(points.tobytes()).hexdigest())
                except Exception as exc:
                    row["error"] = type(exc).__name__+": "+str(exc)
                row["detection_seconds"] = time.monotonic()-started
                emit(row)
    except Exception as exc:
        emit(dict(schema=SCHEMA,event="fatal",status="failed",error=type(exc).__name__+": "+str(exc)))
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
