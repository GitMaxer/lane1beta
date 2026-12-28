"""Non-pickle adaptive cue index archive; external digest binds certified radii."""
from __future__ import annotations
import hashlib,struct,math
import numpy as np
import torch
from .adaptive_certified_keys import AdaptiveCertifiedKeys
MAGIC=b"LANEAK01";HEADER=struct.Struct("<8sIId32sH");PART=struct.Struct("<BBI")
MODES={"global":0,"plain":1,"rot":2};REVERSE={v:k for k,v in MODES.items()}

def _validate(a):
    if not (2<=a.count<=1_000_000 and 32<=a.width<=65536 and a.width%32==0 and math.isfinite(a.cap) and 0<a.cap<1):raise ValueError("invalid archive shape")
    seen=set();ids=[]
    for m,g,ix,code,scale,radius in a.parts:
        if m not in MODES or (m,g) in seen or (m=="global" and g!=0) or (m!="global" and g not in (16,32)):raise ValueError("invalid archive partition")
        seen.add((m,g));n=len(ix);cols=a.width if m=="global" else a.width//2;groups=() if m=="global" else (a.width//g,)
        if n<1 or ix.dtype!=torch.int32 or ix.ndim!=1 or code.shape!=(n,cols) or code.dtype!=(torch.int8 if m=="global" else torch.uint8) or scale.shape!=(n,*groups) or radius.shape!=(n,*groups) or scale.dtype!=(torch.float32 if m=="global" else torch.float16) or radius.dtype!=(torch.float64 if m=="global" else torch.float32):raise ValueError("invalid archive tensor layout")
        if not torch.isfinite(scale).all() or not torch.isfinite(radius).all() or (scale<0).any() or (radius<0).any() or (m=="global" and ((scale==0).any() or (code==-128).any())) or (m!="global" and (((code&15)==0).any() or ((code>>4)==0).any())):raise ValueError("invalid archive numeric data")
        ids.extend(ix.tolist())
    if sorted(ids)!=list(range(a.count)):raise ValueError("unbound or repeated row IDs")

def pack(a,source_sha):
    _validate(a)
    if type(source_sha) is not str or len(source_sha)!=64 or any(c not in "0123456789abcdef" for c in source_sha):raise ValueError("invalid source receipt")
    out=bytearray(HEADER.pack(MAGIC,a.width,a.count,a.cap,bytes.fromhex(source_sha),len(a.parts)))
    for m,g,ix,code,scale,radius in a.parts:
        out.extend(PART.pack(MODES[m],g,len(ix)))
        for t,dt in zip((ix,code,scale,radius),("<i4","i1" if m=="global" else "u1","<f4" if m=="global" else "<f2","<f8" if m=="global" else "<f4"),strict=True):
            out.extend(t.detach().cpu().contiguous().numpy().astype(dt,copy=False).tobytes())
    return bytes(out)

def restore(data,expected_sha,source_sha):
    if type(data) is not bytes or hashlib.sha256(data).hexdigest()!=expected_sha:raise ValueError("archive receipt mismatch")
    if len(data)<HEADER.size:raise ValueError("truncated archive")
    magic,w,n,cap,digest,part_count=HEADER.unpack_from(data);off=HEADER.size
    if magic!=MAGIC or digest.hex()!=source_sha or not (2<=n<=1_000_000 and 32<=w<=65536 and w%32==0 and 1<=part_count<=5 and math.isfinite(cap) and 0<cap<1):raise ValueError("invalid archive header")
    a=AdaptiveCertifiedKeys.__new__(AdaptiveCertifiedKeys);a.width=w;a.count=n;a.cap=cap;a.parts=[]
    def take(dt,shape):
        nonlocal off
        size=math.prod(shape)*np.dtype(dt).itemsize
        if size>len(data)-off:raise ValueError("truncated archive tensor")
        arr=np.frombuffer(data,dtype=dt,count=math.prod(shape),offset=off).copy().reshape(shape);off+=size
        return torch.from_numpy(arr)
    for _ in range(part_count):
        if len(data)-off<PART.size:raise ValueError("truncated partition")
        mid,g,k=PART.unpack_from(data,off);off+=PART.size;m=REVERSE.get(mid)
        if not 1<=k<=n or m is None or (m=="global" and g!=0) or (m!="global" and g not in (16,32)):raise ValueError("invalid partition header")
        ix=take("<i4",(k,))
        if m=="global":code=take("i1",(k,w));scale=take("<f4",(k,));radius=take("<f8",(k,))
        else:code=take("u1",(k,w//2));scale=take("<f2",(k,w//g));radius=take("<f4",(k,w//g))
        a.parts.append((m,g,ix,code,scale,radius))
    if off!=len(data):raise ValueError("unexpected archive suffix")
    _validate(a);return a
