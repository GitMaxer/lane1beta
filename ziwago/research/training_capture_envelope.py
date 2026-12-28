"""Research-only, bounded data-only original TrainingCapture persistence.

The caller supplies an independently retained byte hash and the previously
admitted logical receipt hash. This preserves existing evidence; it does not
make a reacquired or constructed capture equivalent to native observations.
"""
from __future__ import annotations
import hashlib,json,struct
import numpy as np
import torch
from .native_continual import TrainingCapture,feature_coordinates
from .subspace_revision import receipt
MAGIC=b"LANE-CAPTURE-1\0"
MAX_META=1024*1024
MAX_BYTES=16*1024*1024
DTYPES={"float32":"<f4","float64":"<f8"}
def _canon(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=True).encode("ascii")
def _digest(raw):
    return hashlib.sha256(raw).hexdigest()
def _unique_pairs(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError("duplicate envelope key")
        out[k]=v
    return out
def encode(cap):
    if type(cap) is not TrainingCapture:raise ValueError("exact capture type required")
    cap.__post_init__()
    dt=str(cap.features.dtype).removeprefix("torch.")
    m={k:v for k,v in vars(cap).items() if k not in ("features","targets")}
    m.update(schema=1,shape=list(cap.features.shape),dtype=dt,logical_sha256=receipt(cap))
    header=_canon(m)
    if len(header)>MAX_META:raise ValueError("envelope header budget exceeded")
    data=cap.features.detach().contiguous().numpy().astype(DTYPES[dt],copy=False).tobytes()+cap.targets.detach().contiguous().numpy().astype("<i8",copy=False).tobytes()
    raw=MAGIC+struct.pack(">I",len(header))+header+data
    if len(raw)>MAX_BYTES:raise ValueError("envelope byte budget exceeded")
    return raw,_digest(raw)
def decode(loop,raw,*,expected_sha256,expected_receipt_sha256):
    if type(raw) is not bytes or len(raw)>MAX_BYTES or _digest(raw)!=expected_sha256:raise ValueError("unattested envelope bytes")
    start=len(MAGIC)
    if not raw.startswith(MAGIC) or len(raw)<start+4:raise ValueError("invalid envelope format")
    n=struct.unpack(">I",raw[start:start+4])[0];start+=4
    if not 0<n<=MAX_META or start+n>len(raw):raise ValueError("invalid envelope header size")
    try:m=json.loads(raw[start:start+n],object_pairs_hook=_unique_pairs)
    except (ValueError,TypeError,UnicodeDecodeError) as e:raise ValueError("invalid envelope header") from e
    required={"schema","shape","dtype","logical_sha256","case_id","family_id","split","prefill_sha256","vocabulary","coordinates_sha256","observed_positions","physical_ticks","eventless_positions"}
    if not isinstance(m,dict) or set(m)!=required or type(m["schema"]) is not int or m["schema"]!=1 or _canon(m)!=raw[start:start+n]:raise ValueError("noncanonical envelope schema")
    if m["logical_sha256"]!=expected_receipt_sha256 or m["coordinates_sha256"]!=feature_coordinates(loop) or m["vocabulary"]!=list(loop.token_ids):raise ValueError("unbound original envelope")
    shape=m["shape"];dt=m["dtype"]
    if not isinstance(shape,list) or len(shape)!=2 or any(type(i) is not int for i in shape) or shape[0]<0 or shape[1]!=loop.d_features or not isinstance(dt,str) or dt not in DTYPES:raise ValueError("invalid envelope dimensions")
    r,w=shape;size=np.dtype(DTYPES[dt]).itemsize;offset=start+n;cut=offset+r*w*size
    if len(raw)!=cut+r*8:raise ValueError("inconsistent envelope payload")
    x=torch.from_numpy(np.frombuffer(raw[offset:cut],dtype=DTYPES[dt]).astype(np.dtype(dt),copy=True).reshape(r,w))
    y=torch.from_numpy(np.frombuffer(raw[cut:],dtype="<i8").astype(np.int64,copy=True))
    fields={k:v for k,v in m.items() if k not in ("schema","shape","dtype","logical_sha256")};fields["vocabulary"]=tuple(fields["vocabulary"])
    cap=TrainingCapture(**fields,features=x,targets=y)
    if receipt(cap)!=expected_receipt_sha256 or encode(cap)!=(raw,expected_sha256):raise ValueError("original receipt digest mismatch")
    return cap
