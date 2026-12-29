"""Paired actual source teacher rows; leave-one-identity-out feature transport."""
import json,re
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
src=base.parent/"native_dynamic_state_source_guard_v655"
def read(trace):
    with np.load(src/trace["archive"]["file"],allow_pickle=False) as f:
        X=f["x"].astype(np.float64);Y=f["labels"].tolist()
    out={};i=0
    for r in trace["receipts"]:
        for p in r["positions"]:
            if not p["eventful"]:continue
            if int(Y[i])!=int(p["target"]):raise ValueError("archive source/position mismatch")
            k=r["key"];k=k.removeprefix("A-current-").removeprefix("B-current-")
            k=k.removesuffix("-source") if k.endswith("-source") else k
            key=(k,p["position"],p["target"])
            if key in out:raise ValueError("duplicate actual physical key")
            out[key]=X[i];i+=1
    if i!=len(X):raise ValueError("physical row inventory mismatch")
    return out
def metric(X,Y):
    e=Y-X
    denom=np.linalg.norm(Y,axis=1).clip(1e-12)
    cosine=np.sum(X*Y,axis=1)/(np.linalg.norm(X,axis=1)*denom).clip(1e-12)
    rel=np.linalg.norm(e,axis=1)/denom
    return dict(relative_RMSE=float(np.sqrt(np.mean(rel**2))),cosine_mean=float(np.mean(cosine)),
                cosine_median=float(np.median(cosine)),relative_norm_error_median=float(np.median(rel)))
def pair(a,b):
    keys=sorted(set(a)&set(b));X=np.stack([a[k] for k in keys]);Y=np.stack([b[k] for k in keys])
    ids=[re.match(r"^[0-9]+",k[0]).group(0) for k in keys]
    out=dict(old_rows=len(a),new_rows=len(b),matched_rows=len(keys),keys=keys,missing_old=sorted(set(a)-set(b)),
             new_only=sorted(set(b)-set(a)),identity_geometry=metric(X,Y))
    pred={"identity":X.copy(),"translation":np.empty_like(Y),"ridge":np.empty_like(Y)}
    folds=[]
    for group in sorted(set(ids),key=int):
        held=np.array([k==group for k in ids]);train=~held
        K=X[train]@X[train].T;lam=.1*float(np.trace(K))/len(K)
        delta=Y[train]-X[train]
        pred["translation"][held]=X[held]+delta.mean(0)
        pred["ridge"][held]=X[held]+(X[held]@X[train].T)@np.linalg.solve(K+lam*np.eye(len(K)),delta)
        folds.append(dict(source_identity=group,train_rows=int(train.sum()),held_rows=int(held.sum()),ridge_lambda=lam))
    out["folds"]=folds
    out["loo_metrics"]={k:metric(v,Y) for k,v in pred.items()}
    stops=np.array([k[2]==50256 for k in keys])
    out["by_credit"]={k:{m:metric(v[mask],Y[mask]) for m,v in pred.items()} for k,mask in (("content",~stops),("STOP",stops)) if mask.any()}
    return out
def audit(path):
    d=json.loads(path.read_text());r=d["coupled_arms"]["slab_1"]
    A=read(r["dynamic_trace"]);B=read(r["B4_source_trace"]);wide=read(d["wide_trace"]);cur=read(r["post_AB_current_trace"])
    if set(A)&set(B):raise ValueError("source A/B overlap")
    old={**A,**B};current_matched={k:v for k,v in cur.items() if k[0] in {x[0] for x in old}}
    current_wide={k:v for k,v in cur.items() if k[0] in {x[0] for x in wide}}
    return dict(seed=d["seed"],source_only=True,release_permitted=False,
                B4_to_postAB=pair(old,current_matched),pre_B_wide_to_postAB=pair(wide,current_wide))
if __name__=="__main__":
 print(json.dumps({p.stem:audit(p) for p in sorted(src.glob("seed-*.json"))},indent=2))
