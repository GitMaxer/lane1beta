"""Detached margin-preserving terminal trust-region envelope, NO INSTALL.

For the identical TRAIN physical row bank, constrain all full-vocab fit
margins >= .15 and each actual known terminal EOS rival margin >= max(.15,
alpha * original row minimum EOS margin). Optionally bound *every* terminal
logit drift by D. Optimize joint slack within R=2, report rounded native
FP32 witness. No held input; not a native quality or release claim.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import torch
from ziwago.research.cam_certified_maxmin_credit import _dual_search

GUARDS=((.5,None),(.75,None),(.5,1.),(.5,1.5))

def envelope(W,X,Y,T,eos,alpha,drift):
    w=W.double();x=X.double();t=T.double();allx=torch.cat((x,t));v=w.shape[1];r=[];vs=[];g=[]
    base=x@w;terminal=t@w;rivals=[j for j in range(v) if j!=eos]
    floors=torch.maximum(terminal[:,eos]-terminal[:,rivals].max(1).values,torch.zeros(len(t),dtype=torch.float64))*alpha
    floors=floors.clamp_min(.15)
    for i,y in enumerate(Y.tolist()):
        for j in range(v):
            if j==y:continue
            u=torch.zeros(v,dtype=torch.float64);u[y]=1;u[j]=-1
            r.append(i);vs.append(u);g.append(float(base[i,y]-base[i,j]-.15))
    for k in range(len(t)):
        for j in rivals:
            u=torch.zeros(v,dtype=torch.float64);u[eos]=1;u[j]=-1
            r.append(len(x)+k);vs.append(u);g.append(float(terminal[k,eos]-terminal[k,j]-floors[k]))
        if drift is not None:
            for j in range(v):
                for sign in (-1,1):
                    u=torch.zeros(v,dtype=torch.float64);u[j]=sign
                    r.append(len(x)+k);vs.append(u);g.append(float(drift))
    r=torch.tensor(r);U=torch.stack(vs);g=torch.tensor(g,dtype=torch.float64)
    G=(allx@allx.T)[r[:,None],r[None,:]]*(U@U.T)
    lam,it,reason=_dual_search((G+G.T)*.5,g,2.,2048)
    e=torch.zeros((len(allx),v),dtype=torch.float64);e.index_add_(0,r,U*lam[:,None])
    dual=allx.T@e;norm=float(dual.norm());upper=float(lam@g)+2*norm
    delta=dual*(2*(1.-1e-6)/norm) if norm>1e-14 else torch.zeros_like(w)
    cand=(w+delta).float();actual=cand.double()-w
    rounded=float((g+((allx@actual)[r]*U).sum(1)).min())
    xlog=torch.stack([row@cand for row in X]);tlog=torch.stack([row@cand for row in T])
    t0=torch.stack([row@W for row in T])
    fitmin=float(min(float(xlog[i,y]-xlog[i,j]) for i,y in enumerate(Y.tolist()) for j in range(v) if j!=y))
    tmargin=tlog[:,eos]-tlog[:,rivals].max(1).values
    termslack=float((tmargin.double()-floors).min())
    td=float((tlog-t0).abs().max())
    native=min(fitmin-.15,termslack,drift-td if drift is not None else float("inf"))
    status="feasible_witness_no_install" if min(rounded,native)>1e-6 and float(actual.norm())<=2 else "infeasible_bound" if upper<-1e-5 else "unresolved_no_install"
    return dict(alpha=alpha,drift_cap=drift,status=status,constraints=len(r),upper=upper,rounded_lower=rounded,native_lower=native,
                fit_margin=fitmin,terminal_min_margin=float(tmargin.min()),terminal_min_required=float(floors.min()),
                terminal_margin_slack=termslack,terminal_drift=td,norm=float(actual.norm()),iterations=it,reason=reason)

def run(raw):
    out=[]
    for f in raw["fixtures"]:
        for mode,a in f["arms"].items():
            if mode not in ("epistemic","epistemic_simplex") or a["update"] is None:continue
            fit={(r["key"],r["world"]):r for r in a["fit"]};vocab=a["fit"][0]["observed"][0]["vocab"]
            W=torch.tensor(f["start_projector"],dtype=torch.float32)
            X=torch.tensor([fit[j,w]["conditional"][p]["feature"] for j,w,p in a["selected"]],dtype=torch.float32)
            Y=torch.tensor([vocab.index(fit[j,w]["target"] if p==0 else f["eos_id"]) for j,w,p in a["selected"]])
            T=torch.tensor([fit[j,w]["conditional"][p]["feature"] for j,w,p in a["protected"]],dtype=torch.float32)
            out.append(dict(seed=f["seed"],mode=mode,guards=[envelope(W,X,Y,T,vocab.index(f["eos_id"]),a,d) for a,d in GUARDS],installed=False))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=run(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="DETACHED_TERMINAL_MARGIN_GUARD_NO_INSTALL",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["mode"],[(g["alpha"],g["drift_cap"],g["status"],round(g["upper"],4),round(g["native_lower"],4)) for g in r["guards"]])
if __name__=="__main__":main()
