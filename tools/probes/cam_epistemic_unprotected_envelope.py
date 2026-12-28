"""Detached relaxation diagnostic; NEVER install unprotected candidates.

Computes numerical upper/lower witnesses for the same actual TRAIN rows and
radius after removing terminal preservation **only in mathematical analysis**.
Reports damage to real terminal logits; no inference or physical learning.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import torch
from ziwago.research.cam_certified_maxmin_credit import _dual_search

def run(raw):
    out=[]
    for f in raw["fixtures"]:
        for mode,a in f["arms"].items():
            if mode not in ("epistemic","epistemic_simplex") or a["update"] is None:continue
            fit={(r["key"],r["world"]):r for r in a["fit"]};vocab=a["fit"][0]["observed"][0]["vocab"]
            W=torch.tensor(f["start_projector"],dtype=torch.float64)
            X=torch.tensor([fit[j,w]["conditional"][p]["feature"] for j,w,p in a["selected"]],dtype=torch.float64)
            Y=torch.tensor([vocab.index(fit[j,w]["target"] if p==0 else f["eos_id"]) for j,w,p in a["selected"]])
            T=torch.tensor([fit[j,w]["conditional"][p]["feature"] for j,w,p in a["protected"]],dtype=torch.float64)
            R=2.;rr=[];yy=[];jj=[]
            for i,y in enumerate(Y.tolist()):
                for rival in range(W.shape[1]):
                    if rival!=y:rr.append(i);yy.append(y);jj.append(rival)
            r=torch.tensor(rr);y=torch.tensor(yy);j=torch.tensor(jj)
            z=X@W;g=z[r,y]-z[r,j]
            signs=((y[:,None]==y[None,:]).double()+(j[:,None]==j[None,:]).double()
                    -(y[:,None]==j[None,:]).double()-(j[:,None]==y[None,:]).double())
            gram=(X@X.T)[r[:,None],r[None,:]]*signs
            lam,it,reason=_dual_search((gram+gram.T)*.5,g,R,1024)
            e=torch.zeros((len(X),W.shape[1]),dtype=torch.float64)
            e.index_put_((r,y),lam,accumulate=True);e.index_put_((r,j),-lam,accumulate=True)
            direction=X.T@e;norm=float(direction.norm());upper=float(lam@g)+R*norm
            delta=direction*(R*(1.-1e-6)/norm) if norm>1e-14 else torch.zeros_like(W)
            temp=W+delta;zz=X@temp;lower=float((zz[r,y]-zz[r,j]).min())
            eos=vocab.index(f["eos_id"])
            def terminal_margins(w):
                logits=T@w;rivals=[i for i in range(w.shape[1]) if i!=eos]
                return (logits[:,eos]-logits[:,rivals].max(1).values).tolist()
            out.append(dict(seed=f["seed"],mode=mode,protected_upper=a["update"]["dual_upper"],relaxed_upper=upper,relaxed_lower=lower,
                            gap=upper-lower,iterations=it,reason=reason,max_terminal_drift=float((T@delta).abs().max()),
                            original_terminal_eos_margins=terminal_margins(W),relaxed_terminal_eos_margins=terminal_margins(temp),
                            installed=False))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=run(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="DESCRIPTIVE_UNPROTECTED_RELAXATION_NO_INSTALL",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["mode"],round(r["protected_upper"],4),round(r["relaxed_upper"],4),round(r["relaxed_lower"],4),round(r["max_terminal_drift"],4),min(r["relaxed_terminal_eos_margins"]))
if __name__=="__main__":main()
