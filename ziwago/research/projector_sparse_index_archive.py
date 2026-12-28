"""Research-only lossless projector archive bound to existing live vocabulary.

Unlike the portable column dictionary, this format stores a digest of the
already available ordered vocabulary, not all token IDs. Sparse exceptions
to the most frequent dictionary column save the repeated mapping. It cannot
reconstruct missing vocabulary metadata or license a decoder change.
"""
from __future__ import annotations
import hashlib,json,struct
from collections import Counter
import numpy as np
import torch
from .native_continual import feature_coordinates
from ziwago.organism.trainer_handoff import data_sha256
MAGIC=b"LANE-SPARSE-COLUMN-1\0";MAX_META=2*1024*1024;MAX_BYTES=128*1024*1024
DTYPES={"float32":"<f4","float64":"<f8"}
def _canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")
def _hash(x):return hashlib.sha256(x).hexdigest()
def _unique_pairs(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError("duplicate dictionary metadata")
        out[k]=v
    return out
@torch.no_grad()
def encode(loop,weight):
    dtype=str(weight.dtype).removeprefix("torch.")
    if weight.shape!=(loop.d_features,len(loop.token_ids)) or weight.dtype!=loop.w_projector.dtype or dtype not in DTYPES or not torch.isfinite(weight).all():raise ValueError("invalid native weight coordinates")
    a=weight.detach().cpu().T.contiguous().numpy().astype(DTYPES[dtype],copy=False);seen={};unique=[];ix=[]
    for row in a:
        raw=row.tobytes()
        if raw not in seen:seen[raw]=len(unique);unique.append(raw)
        ix.append(seen[raw])
    counts=Counter(ix);common=min(counts,key=lambda k:(-counts[k],k));sparse=dict(common=common,exceptions=[[i,k] for i,k in enumerate(ix) if k!=common]);dense=dict(indices=ix)
    mapping=sparse if len(_canon(sparse))<len(_canon(dense)) else dense
    m=dict(schema=1,width=loop.d_features,n_columns=len(ix),vocab_sha256=data_sha256(list(loop.token_ids)),coordinates=feature_coordinates(loop),dtype=dtype,mapping=mapping,n_unique=len(unique),weight_sha256=data_sha256(weight))
    header=_canon(m);raw=MAGIC+struct.pack(">I",len(header))+header+b"".join(unique)
    if len(header)>MAX_META or len(raw)>MAX_BYTES:raise ValueError("bounded sparse archive exceeded")
    return raw,_hash(raw),dict(unique_columns=len(unique),columns=len(ix),mapping="sparse" if "common" in mapping else "dense",exceptions=len(ix)-counts[common],dense_bytes=weight.numel()*weight.element_size(),archive_bytes=len(raw),dictionary_payload_bytes=sum(len(v) for v in unique))
@torch.no_grad()
def decode(loop,raw,*,expected_sha256,expected_weight_sha256):
    if type(raw) is not bytes or len(raw)>MAX_BYTES or _hash(raw)!=expected_sha256:raise ValueError("unattested sparse bytes")
    s=len(MAGIC)
    if not raw.startswith(MAGIC) or len(raw)<s+4:raise ValueError("invalid sparse header")
    n=struct.unpack(">I",raw[s:s+4])[0];s+=4
    if not 0<n<=MAX_META or s+n>len(raw):raise ValueError("invalid sparse header size")
    try:m=json.loads(raw[s:s+n],object_pairs_hook=_unique_pairs)
    except (ValueError,TypeError,UnicodeDecodeError) as e:raise ValueError("invalid sparse metadata") from e
    required={"schema","width","n_columns","vocab_sha256","coordinates","dtype","mapping","n_unique","weight_sha256"}
    if not isinstance(m,dict) or set(m)!=required or type(m["schema"]) is not int or m["schema"]!=1 or _canon(m)!=raw[s:s+n]:raise ValueError("invalid sparse schema")
    w=m["width"];k=m["n_unique"];cols=m["n_columns"];dt=m["dtype"];mapping=m["mapping"]
    if m["vocab_sha256"]!=data_sha256(list(loop.token_ids)) or m["coordinates"]!=feature_coordinates(loop) or m["weight_sha256"]!=expected_weight_sha256 or dt!=str(loop.w_projector.dtype).removeprefix("torch.") or dt not in DTYPES:raise ValueError("unbound original weight and vocabulary")
    if type(w) is not int or w!=loop.d_features or type(cols) is not int or cols!=len(loop.token_ids) or type(k) is not int or not 1<=k<=cols or not isinstance(mapping,dict):raise ValueError("invalid dictionary geometry")
    if set(mapping)=={"indices"}:
        ix=mapping["indices"]
    elif set(mapping)=={"common","exceptions"}:
        c=mapping["common"];ex=mapping["exceptions"]
        if type(c) is not int or not 0<=c<k or not isinstance(ex,list):raise ValueError("invalid sparse default")
        ix=[c]*cols;last=-1
        for v in ex:
            if not isinstance(v,list) or len(v)!=2 or any(type(i) is not int for i in v):raise ValueError("invalid sparse exception")
            i,j=v
            if not last<i<cols or not 0<=j<k or j==c:raise ValueError("invalid sparse index")
            ix[i]=j;last=i
    else:raise ValueError("invalid mapping schema")
    if not isinstance(ix,list) or len(ix)!=cols or any(type(i) is not int or not 0<=i<k for i in ix) or set(ix)!=set(range(k)):raise ValueError("invalid mapping support")
    s+=n
    if len(raw)-s!=w*k*np.dtype(DTYPES[dt]).itemsize:raise ValueError("inconsistent sparse payload")
    a=np.frombuffer(raw[s:],dtype=DTYPES[dt]).astype(np.dtype(dt),copy=True).reshape(k,w)
    if not np.isfinite(a).all():raise ValueError("nonfinite dictionary")
    weight=torch.from_numpy(a[ix].T.copy()).to(loop.w_projector)
    if data_sha256(weight)!=expected_weight_sha256 or encode(loop,weight)[:2]!=(raw,expected_sha256):raise ValueError("original dictionary digest mismatch")
    return weight
