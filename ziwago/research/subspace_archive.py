"""Research-only deterministic, pickle-free, externally attested subspace state.

The archive contains sufficient statistics and receipt digests, not original
training examples. Loading requires an independently supplied byte digest and
live coordinate match. It never writes the native readout or restores native
physiology.
"""
from __future__ import annotations
import hashlib,json,math,re,struct
import numpy as np
import torch
from .subspace_revision import SubspaceRevision
from .native_continual import feature_coordinates
MAGIC=b"LANE-SUBSPACE-1\0"
MAX_META=2*1024*1024
MAX_BYTES=64*1024*1024

def _hex(v):
    return isinstance(v,str) and re.fullmatch(r"[a-f0-9]{64}",v) is not None

def _unique_pairs(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError("duplicate archive key")
        out[k]=v
    return out

@torch.no_grad()
def encode(rev):
    if type(rev) is not SubspaceRevision:raise ValueError("native revision state required")
    b=rev.basis;active=sorted(b.cross);rank=b.q.shape[1]
    meta=dict(schema=1,coordinates=rev.coordinates,vocabulary=list(b.ids),width=b.width,rank=rank,ridge=b.ridge,tol=b.tol,
        counts=[[t,b.counts[t]] for t in active],observations=b.observations,discarded_max=b.discarded_max,discarded_sq=b.discarded_sq,
        active=rev.active,used=sorted(rev.used),used_prefills=sorted(b.used),logical_sha256=rev.sha256())
    raw=json.dumps(meta,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")
    if len(raw)>MAX_META:raise ValueError("metadata budget exceeded")
    if not b.observations:raise ValueError("empty revision archive")
    cols=torch.stack([b.cross[t] for t in active],dim=1)
    out=MAGIC+struct.pack(">I",len(raw))+raw+b"".join(v.detach().numpy().astype("<f8",copy=False).tobytes(order="C") for v in (b.q,b.gram,cols))
    if len(out)>MAX_BYTES:raise ValueError("archive budget exceeded")
    return out,hashlib.sha256(out).hexdigest()

@torch.no_grad()
def decode(loop,raw,*,expected_sha256):
    if type(raw) is not bytes or len(raw)>MAX_BYTES or not _hex(expected_sha256) or hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError("unattested archive bytes")
    offset=len(MAGIC)
    if not raw.startswith(MAGIC) or len(raw)<offset+4:raise ValueError("archive format mismatch")
    n=struct.unpack(">I",raw[offset:offset+4])[0];offset+=4
    if not 0<n<=MAX_META or offset+n>len(raw):raise ValueError("archive metadata size mismatch")
    try:m=json.loads(raw[offset:offset+n],object_pairs_hook=_unique_pairs)
    except (ValueError,TypeError,UnicodeDecodeError) as e:raise ValueError("invalid archive metadata") from e
    offset+=n
    expected={"schema","coordinates","vocabulary","width","rank","ridge","tol","counts","observations","discarded_max","discarded_sq","active","used","used_prefills","logical_sha256"}
    if not isinstance(m,dict) or set(m)!=expected or type(m["schema"]) is not int or m["schema"]!=1:raise ValueError("archive schema mismatch")
    w=m["width"];r=m["rank"];ids=m["vocabulary"];counts=m["counts"]
    if (type(w) is not int or w!=loop.d_features or type(r) is not int or not 1<=r<=w or ids!=list(loop.token_ids)
            or m["coordinates"]!=feature_coordinates(loop) or not _hex(m["logical_sha256"]) or not isinstance(counts,list) or not counts):
        raise ValueError("archive coordinate or shape mismatch")
    if not all(isinstance(z,list) and len(z)==2 and type(z[0]) is int and z[0] in ids and type(z[1]) is int and z[1]>0 for z in counts):raise ValueError("invalid archive counts")
    cols=[z[0] for z in counts];c=len(cols)
    if cols!=sorted(set(cols)) or type(m["observations"]) is not int or m["observations"]!=sum(z[1] for z in counts):raise ValueError("inconsistent archive support")
    if not all(type(m[k]) in (int,float) and math.isfinite(m[k]) and m[k]>=0 for k in ("discarded_max","discarded_sq")):raise ValueError("invalid residual receipt")
    if not all(type(m[k]) in (int,float) and math.isfinite(m[k]) for k in ("ridge","tol")) or not m["ridge"]>0 or not 0<m["tol"]<1:raise ValueError("invalid solver geometry")
    a=m["active"];used=m["used"];pref=m["used_prefills"]
    if (not isinstance(a,dict) or not a or not all(isinstance(k,str) and _hex(v) for k,v in a.items())
            or not isinstance(used,list) or not all(isinstance(k,str) for k in used) or used!=sorted(set(used)) or not set(a)<=set(used)
            or not isinstance(pref,list) or not all(_hex(v) for v in pref) or pref!=sorted(set(pref)) or len(pref)!=len(used)):
        raise ValueError("invalid active receipt ledger")
    if len(raw)-offset!=8*(w*r+r*r+r*c):raise ValueError("archive payload size mismatch")
    arr=np.frombuffer(raw,dtype="<f8",offset=offset).copy()
    if not np.isfinite(arr).all():raise ValueError("nonfinite archive statistics")
    q=torch.from_numpy(arr[:w*r].reshape(w,r).copy());g=torch.from_numpy(arr[w*r:w*r+r*r].reshape(r,r).copy());cross=torch.from_numpy(arr[w*r+r*r:].reshape(r,c).copy())
    if not torch.allclose(q.T@q,torch.eye(r,dtype=torch.float64),atol=1e-8,rtol=0):raise ValueError("nonorthogonal archive basis")
    if not torch.allclose(g,g.T,atol=1e-8,rtol=1e-10):raise ValueError("asymmetric archive covariance")
    if float(torch.linalg.eigvalsh((g+g.T)*.5).min())<-1e-8*max(1.,float(g.norm())):raise ValueError("non-PSD archive covariance")
    rev=SubspaceRevision(loop,ridge=m["ridge"]);b=rev.basis;b.tol=m["tol"];b.q=q;b.gram=g;b.cross={t:cross[:,i].clone() for i,t in enumerate(cols)};b.counts=dict(counts);b.observations=m["observations"];b.discarded_max=m["discarded_max"];b.discarded_sq=m["discarded_sq"];b.used=set(pref);rev.active=a;rev.used=set(used)
    if rev.sha256()!=m["logical_sha256"]:raise ValueError("logical archive digest mismatch")
    return rev
