"""Research-only N-MNIST sensor event decoder and mass-conserving EC adapter.

The binary format is documented by the dataset author. The overflow-marker
semantics are also checked against the public Tonic reader. No frame decoding,
trained feature transform or implicit dataset access.
"""
from __future__ import annotations
import numpy as np
import torch

DIM=32
BINS=72
BIN_US=5000

def decode_events(raw:bytes):
    if not isinstance(raw,bytes) or not raw or len(raw)%5:
        raise ValueError("invalid 40-bit N-MNIST event stream")
    a=np.frombuffer(raw,dtype=np.uint8).reshape(-1,5).astype(np.int64)
    x,y=a[:,0],a[:,1];p=a[:,2]>>7;t=((a[:,2]&127)<<16)|(a[:,3]<<8)|a[:,4]
    overflow=y==240;t=t+np.cumsum(overflow)*8192
    keep=~overflow;x,y,p,t=x[keep],y[keep],p[keep],t[keep]
    if not len(t) or (x>=34).any() or (y>=34).any() or (np.diff(t)<0).any():
        raise ValueError("invalid native sensor coordinates or chronology")
    return x,y,p,t,int(overflow.sum())

def event_bins(raw:bytes):
    x,y,p,t,overflow=decode_events(raw)
    k=t//BIN_US;channel=((y*4//34)*4+x*4//34)*2+p
    keep=k<BINS;counts=np.zeros((BINS,DIM),dtype=np.int64)
    np.add.at(counts,(k[keep],channel[keep]),1)
    if int(counts.sum())!=int(keep.sum()):raise RuntimeError("public event mass lost")
    return torch.from_numpy(np.log1p(counts).astype(np.float32)/4.),dict(events=len(t),overflow_markers=overflow,cropped=int((~keep).sum()),first_us=int(t[0]),last_us=int(t[-1]))
