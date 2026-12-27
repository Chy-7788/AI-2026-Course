"""Autograd evaluation of a reviewed subset of the official Lite graph.

All weights are frozen original buffers. No learned surrogate or converter
package is involved. Unsupported ops/options fail explicitly. Batch1 only.
This class does not implement face detection or task ROI preprocessing.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]

class FrozenLiteTorchV2(nn.Module):
    def __init__(self,kind,folder='frozen_torch_graph_v1'):
        super().__init__();assert kind in ['landmarks','blendshapes']
        d=ROOT/'weights/mediapipe'/folder;meta=json.loads((d/'graph.json').read_text())
        assert meta['all_weights_original'] and meta['no_optimizer']
        assert hashlib.sha256((d/'constants.npz').read_bytes()).hexdigest()==meta['constants_sha256']
        self.spec=meta['graphs'][kind];self.kind=kind;self.lists={}
        with np.load(d/'constants.npz',allow_pickle=False) as arrays:
            for i in self.spec['constants']:
                value=arrays[kind+'_'+str(i)].copy();self.register_buffer('c_'+str(i),torch.from_numpy(value))
                if value.dtype.kind in 'iu':self.lists[i]=value.tolist()
        self.eval().requires_grad_(False)

    @staticmethod
    def activate(x,code):
        if code==0:return x
        if code==1:return x.relu()
        if code==2:return x.clamp(-1,1)
        if code==3:return x.clamp(0,6)
        raise NotImplementedError(('Activation',code))

    @staticmethod
    def pad_same(x,kernel,stride,dilation=(1,1),fill=0.):
        h,w=x.shape[-2:];kh,kw=kernel;sh,sw=stride;dh,dw=dilation
        ph=max(0,(math.ceil(h/sh)-1)*sh+dh*(kh-1)+1-h)
        pw=max(0,(math.ceil(w/sw)-1)*sw+dw*(kw-1)+1-w)
        return F.pad(x,(pw//2,pw-pw//2,ph//2,ph-ph//2),value=fill)

    def forward(self,x):
        assert x.shape[0]==1 and x.dtype==torch.float32,'Raw reviewed graph supports float32 batch1 only'
        values={i:getattr(self,'c_'+str(i)) for i in self.spec['constants']};values[self.spec['inputs'][0]]=x
        for number,node in enumerate(self.spec['operators']):
            op=node['op'];ids=node['inputs'];args=[values[i] for i in ids if i>=0];o=node['options']
            if op=='DEQUANTIZE':
                assert args[0].dtype==torch.float16,'Only official float16 constants reviewed';y=args[0].float()
            elif op in ['CONV_2D','DEPTHWISE_CONV_2D']:
                image=args[0].permute(0,3,1,2);weight=args[1]
                if op=='CONV_2D':weight=weight.permute(0,3,1,2);groups=1
                else:
                    assert weight.shape[0]==1;weight=weight.permute(3,0,1,2);groups=image.shape[1]
                stride=(o['strideH'],o['strideW']);dilation=(o['dilationHFactor'],o['dilationWFactor'])
                assert o['padding'] in [0,1]
                if o['padding']==0:image=self.pad_same(image,weight.shape[-2:],stride,dilation)
                bias=args[2] if len(args)>2 else None
                y=F.conv2d(image,weight,bias,stride=stride,dilation=dilation,groups=groups).permute(0,2,3,1)
            elif op=='PRELU':y=args[0].relu()-(-args[0]).relu()*args[1]
            elif op=='ADD':y=args[0]+args[1]
            elif op=='SUB':y=args[0]-args[1]
            elif op=='MUL':y=args[0]*args[1]
            elif op=='DIV':y=args[0]/args[1]
            elif op=='SQUARED_DIFFERENCE':y=(args[0]-args[1]).square()
            elif op=='SQRT':y=args[0].sqrt()
            elif op=='RSQRT':y=args[0].rsqrt()
            elif op=='NEG':y=-args[0]
            elif op=='LOGISTIC':y=args[0].sigmoid()
            elif op in ['MEAN','SUM']:
                dims=self.lists[ids[1]];dims=tuple(dims) if isinstance(dims,list) else (dims,)
                y=(args[0].mean if op=='MEAN' else args[0].sum)(dim=dims,keepdim=o['keepDims'])
            elif op=='RESHAPE':y=args[0].reshape(self.lists[ids[1]])
            elif op=='TRANSPOSE':y=args[0].permute(self.lists[ids[1]])
            elif op=='CONCATENATION':y=torch.cat(args,dim=o['axis'])
            elif op=='PAD':
                pads=self.lists[ids[1]];flat=[v for pair in pads[::-1] for v in pair];y=F.pad(args[0],flat)
            elif op=='STRIDED_SLICE':
                assert o['ellipsisMask']==o['newAxisMask']==0 and not o['offset']
                begin,end,stride=[self.lists[i] for i in ids[1:]];slices=[]
                for axis,(b,e,s) in enumerate(zip(begin,end,stride)):
                    assert s>0,'Negative strides not reviewed'
                    slices.append(b if o['shrinkAxisMask']&(1<<axis) else slice(None if o['beginMask']&(1<<axis) else b,None if o['endMask']&(1<<axis) else e,s))
                y=args[0][tuple(slices)]
            elif op=='MAX_POOL_2D':
                image=args[0].permute(0,3,1,2);kernel=(o['filterHeight'],o['filterWidth']);stride=(o['strideH'],o['strideW'])
                assert o['padding'] in [0,1]
                if o['padding']==0:image=self.pad_same(image,kernel,stride,fill=float('-inf'))
                y=F.max_pool2d(image,kernel,stride).permute(0,2,3,1)
            else:raise NotImplementedError((self.kind,number,op))
            if 'fusedActivationFunction' in o:y=self.activate(y,o['fusedActivationFunction'])
            assert len(node['outputs'])==1;values[node['outputs'][0]]=y
        return [values[i] for i in self.spec['outputs']]
