"""Independent, evaluation-only official InsightFace MobileFaceNet ONNX graph."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[2]


class ArcFaceEvaluator:
    def __init__(self):
        weight=ROOT/'weights/arcface/w600k_mbf.onnx'
        record=json.loads(weight.with_name(weight.name+'.source.json').read_text())
        if hashlib.sha256(weight.read_bytes()).hexdigest()!=record['sha256']:raise RuntimeError('ArcFace checksum mismatch')
        options=ort.SessionOptions();options.intra_op_num_threads=4
        self.session=ort.InferenceSession(str(weight),sess_options=options,providers=['CPUExecutionProvider'])
        self.input=self.session.get_inputs()[0].name
        self.shape=self.session.get_inputs()[0].shape
        self.template=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]],dtype=np.float32)
    def __call__(self,rgb,landmarks):
        # Deterministic all-five-point similarity fit (no RANSAC randomness).
        source=np.asarray(landmarks,dtype=np.float64);target=self.template.astype(np.float64)
        source_center=source.mean(0);target_center=target.mean(0)
        centered=source-source_center;desired=target-target_center
        covariance=desired.T@centered/len(source)
        u,s,v=np.linalg.svd(covariance)
        signs=np.ones(2)
        if np.linalg.det(u)*np.linalg.det(v)<0:signs[-1]=-1
        rotation=u@np.diag(signs)@v
        scale=(s*signs).sum()/((centered**2).sum()/len(source))
        offset=target_center-scale*rotation@source_center
        matrix=np.concatenate([scale*rotation,offset[:,None]],axis=1).astype(np.float32)
        aligned=cv2.warpAffine(np.asarray(rgb),matrix,(112,112),flags=cv2.INTER_LINEAR,borderValue=0)
        tensor=((aligned.astype(np.float32)-127.5)/127.5).transpose(2,0,1)[None]
        value=self.session.run(None,{self.input:tensor})[0].reshape(-1)
        if not np.isfinite(value).all() or np.linalg.norm(value)==0:raise RuntimeError('Invalid ArcFace output')
        return value/np.linalg.norm(value)
