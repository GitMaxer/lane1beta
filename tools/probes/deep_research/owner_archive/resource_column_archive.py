"""Lossless native resource archive with existing-mask binding and sparse exceptions."""
from __future__ import annotations
import hashlib,struct
import numpy as np
import torch
HEADER=struct.Struct("<8sIIBI32s32s");MAGIC=b"LANERU01"
def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).digest()
def pack(u,mask,*,modal=False):
    if u.ndim!=2 or u.shape!=mask.shape or u.dtype!=torch.float32 or mask.dtype!=torch.bool or not torch.isfinite(u).all() or u.numel()>=2**32:raise ValueError("invalid native resource")
    a=u.detach().cpu().contiguous().view(torch.int32);m=mask.detach().cpu();r,c=a.shape
    cols=torch.arange(c);i=m.to(torch.int64).argmax(0);j=(~m).to(torch.int64).argmax(0)
    active=a[i,cols].clone();inactive=a[j,cols].clone()
    if modal:
        for col in range(c):
            for subset,dst in ((m[:,col],active),(~m[:,col],inactive)):
                if bool(subset.any()):
                    vals,counts=torch.unique(a[subset,col],return_counts=True,sorted=True)
                    dst[col]=vals[int(counts.argmax())]
    base=torch.where(m,active[None,:],inactive[None,:])
    ix=(a!=base).flatten().nonzero().flatten();values=a.flatten()[ix]
    body=active.numpy().astype("<i4",copy=False).tobytes()+inactive.numpy().astype("<i4",copy=False).tobytes()+ix.numpy().astype("<u4").tobytes()+values.numpy().astype("<i4",copy=False).tobytes()
    dense=a.numpy().astype("<i4",copy=False).tobytes();mode=0 if len(body)<len(dense) else 1
    if mode:body=dense
    return HEADER.pack(MAGIC,r,c,mode,len(ix) if not mode else 0,digest(m),digest(u))+body
def unpack(blob,mask,expected_sha):
    if type(blob) is not bytes or hashlib.sha256(blob).hexdigest()!=expected_sha or len(blob)<HEADER.size:raise ValueError("archive receipt mismatch")
    magic,r,c,mode,k,md,ud=HEADER.unpack_from(blob)
    if magic!=MAGIC or mode not in (0,1) or mask.dtype!=torch.bool or mask.shape!=(r,c) or digest(mask)!=md or r*c>=2**32 or k>r*c or (mode and k):raise ValueError("invalid native mask/shape binding")
    body=blob[HEADER.size:]
    if mode:
        if len(body)!=r*c*4:raise ValueError("invalid dense bytes")
        a=torch.from_numpy(np.frombuffer(body,dtype="<i4").copy()).reshape(r,c)
    else:
        if len(body)!=8*c+8*k:raise ValueError("invalid factor bytes")
        p=torch.from_numpy(np.frombuffer(body[:8*c],dtype="<i4").copy()).reshape(2,c)
        a=torch.where(mask.detach().cpu(),p[0][None,:],p[1][None,:])
        ix=np.frombuffer(body[8*c:8*c+4*k],dtype="<u4").astype(np.int64)
        if k and (ix[-1]>=r*c or np.any(np.diff(ix)<=0)):raise ValueError("invalid exception indices")
        a.flatten()[torch.from_numpy(ix)]=torch.from_numpy(np.frombuffer(body[8*c+4*k:],dtype="<i4").copy())
    out=a.view(torch.float32)
    if not torch.isfinite(out).all() or digest(out)!=ud:raise ValueError("resource content receipt mismatch")
    return out.to(mask.device)
def archive_info(blob):
    _,r,c,mode,k,_,_=HEADER.unpack_from(blob)
    return dict(raw_bytes=r*c*4,archive_bytes=len(blob),mode="dense" if mode else "factor",exceptions=k)
