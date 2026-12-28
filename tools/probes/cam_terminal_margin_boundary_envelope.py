"""Detached extended-iteration boundary check for unresolved actual TRAIN banks.
No owner, no W install. Reconstruct the same constrained problem and exact
conservative original EOS floors; independent of runtime iteration allowance.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import torch
from ziwago.research.cam_certified_maxmin_credit import _dual_search

def run(raw,steps=8192):
    out=[]
    for f in raw["fixtures"]:
        for mode,a in f["arms"].items():
            u=a["update"]
            if not u or u["status"]!="unresolved_no_write":continue
            fit={(r["key"],r["world"]):r for r in a["fit"]};vocab=a["fit"][0]["observed"][0]["vocab"]
            W=torch.tensor(f["start_projector"],dtype=torch.float32);w=W.double()
            X=torch.tensor([fit[j,k]["conditional"][p]["feature"] for j,k,p in a["selected"]],dtype=torch.float32)
            Y=torch.tensor([vocab.index(fit[j,k]["target"] if p==0 else f["eos_id"]) for j,k,p in a["selected"]])
            T=torch.tensor([fit[j,k]["conditional"][p]["feature"] for j,k,p in a["protected"]],dtype=torch.float32)
            x=X.double();t=T.double();allx=torch.cat((x,t));eos=vocab.index(f["eos_id"]);v=W.shape[1];m=u["margin"];D=u["terminal_drift_cap"];R=u["radius"]
            floors=torch.tensor(u["terminal_required_margins"],dtype=torch.float64);z=x@w;zt=t@w;r=[];vs=[];g=[]
            def add(i,p,j,slack):
                vec=torch.zeros(v,dtype=torch.float64)
                if p is not None:vec[p]+=1
                if j is not None:vec[j]-=1
                r.append(i);vs.append(vec);g.append(float(slack))
            for i,y in enumerate(Y.tolist()):
                for j in range(v):
                    if j!=y:add(i,y,j,z[i,y]-z[i,j]-m)
            rivals=[j for j in range(v) if j!=eos]
            for k in range(len(t)):
                for j in rivals:add(len(x)+k,eos,j,zt[k,eos]-zt[k,j]-floors[k])
                for j in range(v):
                    add(len(x)+k,None,j,D);add(len(x)+k,j,None,D)
            r=torch.tensor(r);U=torch.stack(vs);g=torch.tensor(g,dtype=torch.float64)
            G=(allx@allx.T)[r[:,None],r[None,:]]*(U@U.T)
            lam,it,reason=_dual_search((G+G.T)*.5,g,R,steps)
            e=torch.zeros((len(allx),v),dtype=torch.float64);e.index_add_(0,r,U*lam[:,None]);dual=allx.T@e;nn=float(dual.norm())
            upper=float(lam@g)+R*nn;delta=dual*(R*(1.-1e-6)/nn) if nn>1e-14 else torch.zeros_like(w)
            c=(w+delta).float();actual=c.double()-w
            lower=float((g+((allx@actual)[r]*U).sum(1)).min())
            nx=torch.stack([row@c for row in X]);nt=torch.stack([row@c for row in T]);nt0=torch.stack([row@W for row in T])
            native=min(min(float(nx[i,y]-nx[i,j])-m for i,y in enumerate(Y.tolist()) for j in range(v) if j!=y),
                       float(((nt[:,eos]-nt[:,rivals].max(1).values).double()-floors).min()),D-float((nt-nt0).abs().max()))
            status="feasible_witness_no_install" if min(lower,native)>1e-6 and float(actual.norm())<=R else "infeasible_bound" if upper<-1e-5 else "unresolved_no_install"
            out.append(dict(seed=f["seed"],mode=mode,original_upper=u["dual_upper"],original_native_lower=u["native_fp32_primal_lower"],
                            upper=upper,rounded_lower=lower,native_lower=native,iterations=it,reason=reason,status=status,installed=False))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=run(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="DETACHED_EXTENDED_BOUNDARY_NO_INSTALL",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r)
if __name__=="__main__":main()
