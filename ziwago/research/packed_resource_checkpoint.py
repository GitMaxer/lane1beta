"""Research-only digest-bound packed resource checkpoint without dense materialization."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from .resource_column_archive import HEADER,MAGIC,digest
from .packed_resource_state import PackedResourceState

def _validate_parts(state,mask):
    state.validate(mask);r,c=state.shape
    if mask.device.type!="cpu" or r<1 or c<1 or r*c>=2**32 or state.active.shape!=(c,) or state.inactive.shape!=(c,) or state.active.dtype!=torch.float32 or state.inactive.dtype!=torch.float32 or state.indices.ndim!=1 or state.indices.dtype!=torch.int64 or state.values.shape!=state.indices.shape or state.values.dtype!=torch.float32 or not all(torch.isfinite(t).all() for t in (state.active,state.inactive,state.values)):raise ValueError("invalid packed checkpoint fields")
    if len(state.indices) and (int(state.indices[0])<0 or int(state.indices[-1])>=r*c or bool((state.indices[1:]<=state.indices[:-1]).any())):raise ValueError("invalid packed exception indices")

def _row_digest(state,mask):
    """Streaming same byte digest as native contiguous FP32 tensor, one row at a time."""
    r,c=state.shape;h=hashlib.sha256();ix=state.indices.numpy();off=0
    for i in range(r):
        row=torch.where(mask[i],state.active,state.inactive)
        end=int(np.searchsorted(ix,(i+1)*c,side="left"))
        if end>off:row[state.indices[off:end]-i*c]=state.values[off:end]
        h.update(row.contiguous().numpy().tobytes());off=end
    return h.digest()

def pack_state(state,mask):
    _validate_parts(state,mask);r,c=state.shape;k=len(state.indices)
    if 8*c+8*k>=4*r*c:raise ValueError("dense fallback would be smaller")
    active=state.active.view(torch.int32).numpy().astype("<i4",copy=False).tobytes()
    inactive=state.inactive.view(torch.int32).numpy().astype("<i4",copy=False).tobytes()
    ix=state.indices.numpy().astype("<u4").tobytes();val=state.values.view(torch.int32).numpy().astype("<i4",copy=False).tobytes()
    return HEADER.pack(MAGIC,r,c,0,k,state.mask_sha,_row_digest(state,mask))+active+inactive+ix+val

def restore_state(blob,mask,expected_sha):
    if type(blob) is not bytes or hashlib.sha256(blob).hexdigest()!=expected_sha or len(blob)<HEADER.size:raise ValueError("packed checkpoint receipt mismatch")
    magic,r,c,mode,k,md,ud=HEADER.unpack_from(blob)
    if magic!=MAGIC or mode!=0 or mask.dtype!=torch.bool or mask.shape!=(r,c) or digest(mask)!=md or r*c>=2**32 or k>r*c or len(blob)!=HEADER.size+8*c+8*k:raise ValueError("invalid packed checkpoint shape/mask")
    body=blob[HEADER.size:];p=torch.from_numpy(np.frombuffer(body[:8*c],dtype="<i4").copy()).reshape(2,c).view(torch.float32)
    a=PackedResourceState.__new__(PackedResourceState);a.shape=(r,c);a.mask_sha=md;a.active=p[0].clone();a.inactive=p[1].clone()
    a.indices=torch.from_numpy(np.frombuffer(body[8*c:8*c+4*k],dtype="<u4").astype(np.int64));a.values=torch.from_numpy(np.frombuffer(body[8*c+4*k:],dtype="<i4").copy()).view(torch.float32)
    _validate_parts(a,mask)
    if _row_digest(a,mask)!=ud:raise ValueError("packed resource content digest mismatch")
    return a
