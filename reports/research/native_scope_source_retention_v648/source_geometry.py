"""Actual physical source rows: novelty relative to canonical guard, no heldout."""
import json,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
def read(p):
    with np.load(p) as f:return f["x"].astype(np.float64),f["labels"].tolist()
def basis(X):
    _,s,v=np.linalg.svd(X,full_matrices=False)
    rank=int((s>max(X.shape)*np.finfo(X.dtype).eps*s[0]).sum()) if len(s) and s[0]>0 else 0
    return v[:rank].T,rank
def audit(path):
    d=json.loads(path.read_text());r=d["coupled_arms"]["slab_1"]
    w,wy=read(base/d["wide_trace"]["archive"]["file"])
    a,ay=read(base/r["dynamic_trace"]["archive"]["file"])
    b,by=read(base/r["B4_source_trace"]["archive"]["file"])
    s,sy=read(base/r["B4_scope_source_trace"]["archive"]["file"])
    q0,rank0=basis(np.concatenate([w,a]));q1,rank1=basis(np.concatenate([w,a,b]))
    q2,rank2=basis(np.concatenate([w,a,b,s]))
    def residual(x,q):
        n=float(x@x)
        return float(np.linalg.norm(x-q@(q.T@x))**2/n) if n>0 else None
    rows=[];receipts=[(r["key"],p) for r in r["B4_scope_source_trace"]["receipts"] for p in r["positions"] if p["eventful"]]
    if len(receipts)!=len(s) or len(s)!=len(sy):raise ValueError("unqualified physical inventory")
    for x,label,(key,p) in zip(s,sy,receipts,strict=True):
        if label!=p["target"]:raise ValueError("physical row label mismatch")
        rows.append(dict(key=key,target=label,role="stop" if label==50256 else "content",
                         normalized_residual_A=residual(x,q0),normalized_residual_AB=residual(x,q1)))
    out=dict(source_only=True,rank_A=rank0,rank_AB=rank1,rank_AB_scope=rank2,shapes=[list(x.shape) for x in (w,a,b,s)],rows=rows)
    for k in ("normalized_residual_A","normalized_residual_AB"):
        vals=[x[k] for x in rows if x[k] is not None]
        out[k]=dict(min=min(vals),median=float(np.median(vals)),max=max(vals),over_1e_3=sum(v>1e-3 for v in vals))
    return out
if __name__=="__main__":
 print(json.dumps({p.stem:audit(p) for p in sorted(base.glob("seed-*.json"))},indent=2))
