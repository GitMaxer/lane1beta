"""Offline-only radius-constrained fit-margin primal/dual certificate (optional SciPy).

No live W write, no heldout features, no native decode modifications. Any
simplex vector gives a valid upper bound in real arithmetic; explicitly
rounded candidate gives a measured lower witness, not a live accuracy result.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np

def certify(W,X,Y,T,radius=2.):
    from scipy.optimize import minimize
    W=np.asarray(W,dtype=np.float32);X=np.asarray(X,dtype=np.float32);Y=np.asarray(Y,dtype=int);T=np.asarray(T,dtype=np.float32)
    assert W.ndim==2 and X.ndim==T.ndim==2 and len(X)==len(Y) and len(T)>0 and radius==2.
    w=W.astype(np.float64);x=X.astype(np.float64);t=T.astype(np.float64)
    _,s,Vh=np.linalg.svd(t,full_matrices=False)
    Q=Vh[:int((s>max(1e-10,s.max()*1e-7)).sum())].T
    xp=x-(x@Q)@Q.T
    _,s,Vh=np.linalg.svd(xp,full_matrices=False)
    B=Vh[:int((s>max(1e-10,s.max()*1e-10)).sum())].T
    if not B.shape[1]:raise ValueError("Degenerate projected fit span")
    p=xp@B;z=x@w;a=[];g=[];row=[]
    for i,ti in enumerate(Y):
        for j in range(w.shape[1]):
            if j==ti:continue
            u=np.zeros(w.shape[1]);u[ti]=1;u[j]=-1
            a.append(np.outer(p[i],u).ravel());g.append(z[i,ti]-z[i,j]);row.append((i,int(ti),j))
    a=np.stack(a);g=np.asarray(g);n=len(g)
    def objective(lam):
        v=a.T@lam;nn=np.linalg.norm(v)
        return float(g@lam+radius*nn),g+(radius*(a@v)/nn if nn>1e-14 else 0.)
    res=minimize(objective,np.full(n,1/n),jac=True,method="SLSQP",bounds=[(0.,1.)]*n,
        constraints=[dict(type="eq",fun=lambda u:u.sum()-1.,jac=lambda u:np.ones_like(u))],
        options=dict(ftol=1e-10,maxiter=300))
    lam=np.maximum(res.x,0)
    if not np.isfinite(lam).all() or lam.sum()<=0:raise ValueError("Invalid candidate dual weights")
    lam/=lam.sum()
    # Full-space bound using actual terminal-projected rows, no truncation
    # assumption on the low-rank basis used to search the simplex.
    dual=np.zeros_like(w)
    for l,(i,ti,j) in zip(lam,row,strict=True):
        dual[:,ti]+=l*xp[i];dual[:,j]-=l*xp[i]
    nrm=float(np.linalg.norm(dual));upper=float(g@lam+radius*nrm)
    if nrm<=1e-14:delta=np.zeros_like(w)
    else:delta=radius*(1.-1e-6)*dual/nrm
    candidate=(w+delta).astype(np.float32)
    actual=candidate.astype(np.float64)-w
    actual_norm=float(np.linalg.norm(actual));drift=float(np.max(np.abs(t@actual)))
    assert actual_norm<=radius+1e-7 and drift<=1e-5
    new=x@candidate.astype(np.float64)
    lower=min(float(new[i,ti]-new[i,j]) for i,ti,j in row)
    # A numerical diagnostic; small tolerance for rounding in the projection.
    assert lower<=upper+1e-5
    return dict(n_constraints=n,rank=B.shape[1],solver_success=bool(res.success),status=int(res.status),iterations=int(res.nit),
        original_min_margin=float(g.min()),dual_upper_bound=upper,rounded_primal_lower_witness=lower,duality_gap=upper-lower,
        rounded_norm=actual_norm,max_terminal_logit_drift=drift,fit_all_positive=bool(lower>0),
        margin_015_ruled_out=bool(upper<.15-1e-5),dual_weights=lam.tolist(),fit_target_margins=[min(float(new[i,ti]-new[i,j]) for j in range(W.shape[1]) if j!=ti) for i,ti in enumerate(Y)])

def run(raw):
    out=[]
    for f in raw["fixtures"]:
        if f.get("admission","admitted")!="admitted":out.append(dict(seed=f["seed"],admission=f["admission"]));continue
        fit={(r["key"],r["world"]):r for r in f["fit"]};vocab=f["fit"][0]["observed"][0]["vocab"]
        X=[fit[tuple(k)]["observed"][0]["feature"] for k in f["selected"]]
        Y=[vocab.index(fit[tuple(k)]["target"]) for k in f["selected"]]
        T=[fit[tuple(k)]["conditional"][1]["feature"] for k in f["terminal_selected"]]
        d=certify(f["start_projector"],X,Y,T)
        out.append(dict(seed=f["seed"],admission="admitted",**d))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    r=dict(status="OFFLINE_FIT_ONLY_MARGIN_CERTIFICATE",raw_sha256=hashlib.sha256(buf).hexdigest(),live_install=False,rows=run(json.loads(buf)))
    with a.out.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
    for x in r["rows"]:print({k:v for k,v in x.items() if k!="dual_weights"})
if __name__=="__main__":main()
