"""Current-C detached MP5 plus continuous CPU ArcFace input autograd.

No model or process is started on import. The worker sees detached quantized
RGB512, while ArcFace sees continuous RGB512 copied to CPU without detaching.
This is a fixed-current-matrix gradient surrogate, not uint8-evaluator equality
or a derivative through landmarks/matrix selection. No fallback or training.
"""
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import threading

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from course.arcface_cpu_probe_v1.fixed_graph import FrozenArcFaceGraph, MODEL_SHA, require
from course.arcface_cpu_probe_v1.alignment512 import FixedAlignment512
from .mp_worker import ROOT, TASK_SHA, PROTOCOL_SHA, TOPOLOGY_SHA, FRAME_BYTES, SCHEMA, fit_matrix


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_rgb(rgb):
    require(isinstance(rgb,torch.Tensor) and rgb.dtype==torch.float32 and rgb.shape==(1,3,512,512),
            "Expected float32 RGB[1,3,512,512] in0..1")
    require(bool(torch.isfinite(rgb).all()) and float(rgb.detach().min())>=0 and float(rgb.detach().max())<=1,
            "RGB must already be finite/clipped to0..1 by caller")


class MPWorkerClient:
    """One owned CPU process, synchronous binary frames and bounded replies."""
    def __init__(self, attributes_python=None, *, timeout_seconds=30.0):
        require(0<float(timeout_seconds)<=60, "Worker timeout must be in(0,60]")
        self.timeout_seconds = float(timeout_seconds)
        self.worker_script = Path(__file__).with_name("mp_worker.py")
        python = Path(attributes_python) if attributes_python else ROOT/".envs/attributes/bin/python"
        require(python.is_file() and self.worker_script.is_file(), "Existing attributes Python/worker required")
        self.command = [str(python),"-B","-u",str(self.worker_script)]
        env = dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1")
        self.process = subprocess.Popen(self.command,cwd=ROOT,env=env,stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=-1)
        self._responses = queue.Queue(); self._stderr = []; self._ids = set()
        self._sequence = 0; self._closed = False; self._broken = False
        self._read_thread = threading.Thread(target=self._read_stdout,daemon=True)
        self._error_thread = threading.Thread(target=self._read_stderr,daemon=True)
        self._read_thread.start(); self._error_thread.start()
        try:
            self.handshake = self._receive()
            require(self.handshake.get("event")=="ready" and self.handshake.get("status")=="ok"
                and self.handshake.get("schema")==SCHEMA and self.handshake.get("task_sha256")==TASK_SHA
                and self.handshake.get("protocol_sha256")==PROTOCOL_SHA
                and self.handshake.get("topology_sha256")==TOPOLOGY_SHA
                and self.handshake.get("worker_sha256")==sha(self.worker_script)
                and self.handshake.get("frame_bytes")==FRAME_BYTES, "CPU worker handshake/provenance failed")
        except Exception:
            self._broken = True; self.close(); raise

    def _read_stdout(self):
        try:
            while True:
                line = self.process.stdout.readline(65537)
                if not line:
                    self._responses.put(RuntimeError("CPU worker stdout closed")); return
                if len(line)>65536 or not line.endswith(b"\n"):
                    self._responses.put(RuntimeError("Invalid/oversized CPU worker response")); return
                self._responses.put(json.loads(line))
        except Exception as exc:
            self._responses.put(exc)

    def _read_stderr(self):
        try:
            for line in iter(self.process.stderr.readline,b""):
                self._stderr.append(line.decode("utf-8",errors="replace"))
                self._stderr[:] = self._stderr[-64:]
        except (OSError,ValueError):
            pass

    def _receive(self):
        try:
            value = self._responses.get(timeout=self.timeout_seconds)
        except queue.Empty as exc:
            raise RuntimeError("CPU worker response timeout after "+str(self.timeout_seconds)+" seconds") from exc
        if isinstance(value,BaseException):
            raise RuntimeError(str(value))
        return value

    def detect(self, rgb, request_id=None):
        check_rgb(rgb)
        require(not self._closed and not self._broken, "CPU worker is closed/broken")
        request_id = str(request_id) if request_id is not None else "frame_"+str(self._sequence+1)
        require(0<len(request_id)<=160 and request_id not in self._ids, "Unique bounded request_id required")
        self._ids.add(request_id)
        # Same half-up uint8 rounding rule used by torchvision.save_image.
        # This branch alone is detached; encode() separately preserves rgb->CPU.
        with torch.no_grad():
            byte_rgb = (rgb.detach().to("cpu").mul(255).add(.5).clamp(0,255)
                        .to(torch.uint8)[0].permute(1,2,0).contiguous().numpy())
        payload = byte_rgb.tobytes(); digest = hashlib.sha256(payload).hexdigest()
        header = dict(schema=SCHEMA,operation="detect",request_id=request_id,payload_bytes=len(payload),input_uint8_sha256=digest)
        self._sequence += 1
        try:
            self.process.stdin.write(json.dumps(header,separators=(",",":")).encode()+b"\n")
            self.process.stdin.write(payload); self.process.stdin.flush()
            row = self._receive()
            require(row.get("event")=="result" and row.get("schema")==SCHEMA and row.get("request_id")==request_id
                    and row.get("sequence")==self._sequence and row.get("input_uint8_sha256")==digest,
                    "Current frame/worker response binding failed")
            require(row.get("status") in ("ok","failed") and row.get("matrix_fallback_used") is False,
                    "Unexpected detector status or matrix fallback")
            row["detector_quantization"] = "Detached RGB0to1 *255 +0.5, clamp0to255, uint8; full512"
            return row
        except Exception as exc:
            self._broken = True
            return dict(status="failed",request_id=request_id,sequence=self._sequence,
                input_uint8_sha256=digest,five_points_xy_pixels=None,affine_matrix=None,matrix_fallback_used=False,
                error="Worker transport/protocol failure: "+type(exc).__name__+": "+str(exc))

    @property
    def stderr_tail(self):
        return "".join(self._stderr)[-16000:]

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.process.poll() is None and not self._broken:
                self.process.stdin.write(json.dumps(dict(schema=SCHEMA,operation="shutdown")).encode()+b"\n")
                self.process.stdin.flush()
                bye = self._receive()
                require(bye.get("event")=="bye", "CPU worker shutdown not acknowledged")
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except Exception:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill(); self.process.wait(timeout=2)
        finally:
            self._read_thread.join(timeout=1)
            self._error_thread.join(timeout=1)
            for stream in (self.process.stdout,self.process.stderr):
                stream.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()


class ArcFaceCPUBridge(nn.Module):
    def __init__(self,worker=None,*,attributes_python=None,timeout_seconds=30.0):
        super().__init__()
        self.model = FrozenArcFaceGraph(ROOT/"weights/arcface/w600k_mbf.onnx")
        self.worker = worker if worker is not None else MPWorkerClient(attributes_python,timeout_seconds=timeout_seconds)
        self.owns_worker = worker is None
        self.eval().requires_grad_(False)
        self._initial_fingerprints = self.fingerprints()

    def train(self,mode=True):
        super().train(False)
        return self

    def fingerprints(self):
        return dict(ArcFace_parameters=self.model.fingerprint(),ArcFace_model_sha256=MODEL_SHA,
            MP_task_sha256=TASK_SHA,MP5_protocol_sha256=PROTOCOL_SHA,MP_topology_sha256=TOPOLOGY_SHA,
            MP_worker_sha256=self.worker.handshake["worker_sha256"],
            MP_worker_file_sha256=sha(self.worker.worker_script),
            bridge_code_sha256=sha(__file__),
            fixed_graph_code_sha256=sha(ROOT/"course/arcface_cpu_probe_v1/fixed_graph.py"),
            fixed_alignment_code_sha256=sha(ROOT/"course/arcface_cpu_probe_v1/alignment512.py"))

    def assert_frozen(self,expected_fingerprints=None):
        require(all(not module.training for module in self.modules()), "ArcFace must remain eval")
        require(all(p.device.type=="cpu" and not p.requires_grad and p.grad is None for p in self.parameters()),
                "ArcFace bridge parameters must remain frozen CPU with no parameter gradients")
        expected = self._initial_fingerprints if expected_fingerprints is None else expected_fingerprints
        require(self.fingerprints()==expected, "ArcFace/MP5 implementation or frozen parameters changed")
        return True

    def encode(self,rgb,request_id=None):
        check_rgb(rgb); self.assert_frozen()
        detected = self.worker.detect(rgb,request_id=request_id)
        diagnostics = dict(detection=detected,input_device=str(rgb.device),ArcFace_device="cpu",
            detector_branch_detached=True,matrix_branch_detached=True,continuous_pixel_branch_detached=False,
            sampler="bilinear, zeros padding, align_corners=False; RGB0to255 before ArcFace normalization",
            preprocessing_is_not_uint8_evaluator_equivalent=True,
            gradient_scope="Partial derivative through continuous RGB512 with the freshly detected current-image matrix held fixed",
            not_verified=["detector derivatives","matrix-selection derivatives","GPU_to_CPU_to_latent gradients","training benefit"])
        if detected["status"]!="ok":
            return dict(status="failed",embedding=None,diagnostics=diagnostics)
        try:
            five = np.asarray(detected["five_points_xy_pixels"],dtype=np.float64)
            matrix = np.asarray(detected["affine_matrix"],dtype=np.float32)
            require(five.shape==(5,2) and matrix.shape==(2,3) and np.array_equal(matrix,fit_matrix(five)),
                    "Worker MP5/matrix SVD binding failed")
        except Exception as exc:
            diagnostics["error"] = type(exc).__name__+": "+str(exc)
            return dict(status="failed",embedding=None,diagnostics=diagnostics)
        diagnostics.update(current_image_matrix_from_worker=True,no_A_or_stale_matrix_used=True,
                           diagnostic_fixed_matrix_only=False,MP5_detection_performed=True)
        return self._encode_matrix(rgb,matrix,diagnostics)

    def encode_with_matrix(self,rgb,matrix,request_id=None):
        """Diagnostic finite differences only; caller supplies the base-C M.

        Does not detect or validate that M belongs to this image. Never use this
        API as the sampler's dynamic-current-C identity path.
        """
        check_rgb(rgb); self.assert_frozen()
        diagnostics = dict(request_id=request_id,input_device=str(rgb.device),ArcFace_device="cpu",
            diagnostic_fixed_matrix_only=True,MP5_detection_performed=False,sampling_allowed=False,
            current_image_matrix_from_worker=False,matrix_branch_detached=True,
            continuous_pixel_branch_detached=False,preprocessing_is_not_uint8_evaluator_equivalent=True,
            matrix_source="Caller-supplied base-C matrix held fixed for diagnostic finite differences only",
            gradient_scope="Partial derivative through continuous RGB512 at caller-supplied fixed matrix",
            not_verified=["matrix belongs to current input","detector/matrix-selection derivatives","GPU_to_CPU_to_latent gradients"])
        return self._encode_matrix(rgb,matrix,diagnostics)

    def _encode_matrix(self,rgb,matrix,diagnostics):
        try:
            sampler = FixedAlignment512(matrix)
            sampler_before = sampler.fingerprint()
            # Do not detach: cross-device CopyBackward remains part of C graph.
            pixels = rgb.to(device="cpu",dtype=torch.float32)*255.
            aligned = sampler(pixels)
            raw = self.model((aligned-127.5)/127.5)
            norm = raw.norm(dim=-1,keepdim=True)
            require(bool(torch.isfinite(norm).all()) and bool((norm>1e-8).all()), "Degenerate ArcFace output")
            embedding = F.normalize(raw,dim=-1)
            require(embedding.shape==(1,512) and bool(torch.isfinite(embedding).all()), "Invalid ArcFace embedding")
            require(sampler.fingerprint()==sampler_before, "Current fixed matrix/grid changed")
            diagnostics.update(ArcFace_raw_norm=float(norm.detach().item()),fixed_matrix_sampler_fingerprint=sampler_before,
                embedding_requires_grad=embedding.requires_grad,rgb_requires_grad=rgb.requires_grad)
            self.assert_frozen()
            return dict(status="ok",embedding=embedding,diagnostics=diagnostics)
        except Exception as exc:
            diagnostics["error"] = type(exc).__name__+": "+str(exc)
            return dict(status="failed",embedding=None,diagnostics=diagnostics)

    def forward(self,rgb,request_id=None):
        return self.encode(rgb,request_id=request_id)

    def close(self):
        if self.owns_worker:
            self.worker.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
