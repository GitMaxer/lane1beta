"""RFC27 target-blind measured response coverage analysis (offline).
Exact archive only; not a new experiment, controller, physical prediction,
admission rule or claim that mixtures of measured responses are attainable.
"""
from pathlib import Path
import hashlib,json,itertools,resource
import numpy as np
from transport import (DEV,HOLD,INTERIOR,CORNERS,SPARSE,DOSE,DETECT,ROLES,
                       ThresholdTape,effect,rms,node_u,P,BUDGET,need,exact_repeat)
from experiment27 import SCHEMA,SCOPE

def basis(Y):
    Y=np.asarray(Y,dtype=np.float64)
    need(Y.ndim==2 and len(Y)>0 and Y.shape[1]>0 and np.isfinite(Y).all(),"response basis")
    _,s,V=np.linalg.svd(Y,full_matrices=False)
    tol=max(Y.shape)*np.finfo(float).eps*s[0] if s.size else 0
    return V[s>tol],s

def span_error(V,g):
    g=np.asarray(g,dtype=np.float64)
    need(g.ndim==1 and V.shape[1]==g.size and np.isfinite(g).all(),"response query")
    return rms(g-(g@V.T)@V)

def hull_error(Y,g):
    # Enumerate at most 2**6 - 1 faces; least squares affine projection then
    # nonnegative simplex constraint. This is *optimistic response-space* only.
    Y=np.asarray(Y,dtype=np.float64);g=np.asarray(g,dtype=np.float64)
    need(Y.ndim==2 and 0<len(Y)<=6 and g.shape==(Y.shape[1],) and np.isfinite(Y).all() and np.isfinite(g).all(),"bounded hull")
    best=float("inf")
    for n in range(1,len(Y)+1):
        for ids in itertools.combinations(range(len(Y)),n):
            F=Y[list(ids)];base=F[0]
            if n==1: q=base
            else:
                coeff=np.linalg.lstsq((F[1:]-base).T,g-base,rcond=None)[0]
                weights=np.r_[1-coeff.sum(),coeff]
                if np.min(weights)<-1e-10:continue
                weights=np.maximum(weights,0);weights/=weights.sum();q=weights@F
            best=min(best,rms(g-q))
    return best

def analyze(Y,Yeq,Ycorners,g):
    n=rms(g);v,_=basis(Y);vc,_=basis(Ycorners);ve,_=basis(Yeq)
    vals=dict(target_rms=n,detectable=bool(n>=DETECT),
        nearest_equal_dose=min(rms(y-g)for y in Yeq),
        equal_dose_span=span_error(ve,g),equal_dose_convex=hull_error(Yeq,g),
        local_all_span=span_error(v,g),pooled_corner_local_span=span_error(vc,g))
    vals["relative"]={k:(float(a/n)if n>=DETECT else None)for k,a in vals.items()if k not in ("target_rms","detectable")}
    return vals

def selftest():
    e=np.eye(4);Y=e[:2]
    assert span_error(basis(Y)[0],e[2])==.5
    assert span_error(basis(Y)[0],3*e[0])<1e-14
    assert hull_error(Y,.25*e[0]+.75*e[1])<1e-14
    assert abs(hull_error(Y,3*e[0])-1)<1e-14
    assert hull_error(np.vstack((Y,Y[0])),Y[1])<1e-14
    z=np.zeros((2,4));assert len(basis(z)[0])==0 and span_error(basis(z)[0],e[0])==.5
    a=analyze(Y,Y,Y,e[0]*1e-8);assert not a["detectable"] and all(v is None for v in a["relative"].values())
    try: hull_error(np.ones((7,4)),e[0])
    except ValueError:pass
    else:raise AssertionError("bounded hull")
    return 8

def diagnostic(path):
    raw=path.read_text();h=hashlib.sha256(raw.encode()).hexdigest()
    need(h=="a8121987d7123a63b3a6553ce3f0335f7728ecf0da8549bc0ef513b75bd126dd","exact official raw")
    prefix=json.dumps(dict(schema=SCHEMA,scope=SCOPE),separators=(",",":"))[:-1]+',"owners":['
    need(raw.startswith(prefix),"schema");pos=len(prefix);dec=json.JSONDecoder();rows=[]
    for i,seed in enumerate(DEV+HOLD):
        x,pos=dec.raw_decode(raw,pos);need(x["seed"]==seed,"owner")
        # Fixed sparse probe keys, no reference or validation in basis.
        corner=[]
        for c in CORNERS:
            A=x["arms"][c];z=ThresholdTape.decode(A["off"])
            need(exact_repeat(z,ThresholdTape.decode(A["off_repeat"])),"corner OFF repeat")
            corner.extend(effect(z.trace,ThresholdTape.decode(A[k]).trace)for k in SPARSE)
        for state in INTERIOR:
            A=x["arms"][state];z=ThresholdTape.decode(A["off"])
            need(exact_repeat(z,ThresholdTape.decode(A["off_repeat"])),"state OFF repeat")
            t=[ThresholdTape.decode(A[k])for k in SPARSE]
            Y=np.stack([effect(z.trace,v.trace)for v in t]);same=np.array([abs(v.trace.cost-DOSE)<=1e-14 for v in t])
            need(sum(same)==4,"equal dose inventory")
            Yeq=Y[same];Ypool=np.vstack([Y,corner]);V,s=basis(Y);Vp,sp=basis(Ypool)
            loo=[span_error(basis(np.delete(Y,j,axis=0))[0],Y[j])/max(rms(Y[j]),1e-30) for j in range(len(Y))]
            rr={r:effect(z.trace,ThresholdTape.decode(A["reference:"+r]).trace)for r in ROLES}
            out={r:analyze(Y,Yeq,Ypool,g)for r,g in rr.items()}
            out["role_difference"]=analyze(Y,Yeq,Ypool,rr[ROLES[0]]-rr[ROLES[1]])
            vv={k:analyze(Y,Yeq,Ypool,effect(z.trace,ThresholdTape.decode(A[k]).trace))for k in ("validation:0","validation:1")}
            rows.append(dict(seed=seed,state=state,local_rank=len(V),pooled_rank=len(Vp),
                local_singular=s.tolist(),pooled_singular=sp.tolist(),leave_one_probe_out_span_relative=loo,
                probes=[dict(key=k,rms=rms(y),cost=v.trace.cost)for k,y,v in zip(SPARSE,Y,t)],
                roles=out,validators=vv))
        del x
        if i+1<len(DEV+HOLD):need(raw[pos]==",","array separator");pos+=1
    need(raw[pos:]==']}','terminal')
    summary={}
    for split,seeds in (("dev",DEV),("hold",HOLD)):
        R=[r for r in rows if r["seed"]in seeds]
        S={}
        for group,select in (("roles",lambda r:[r["roles"][k]for k in ROLES]),
                             ("role_difference",lambda r:[r["roles"]["role_difference"]]),
                             ("validators",lambda r:list(r["validators"].values()))):
            xx=[v for r in R for v in select(r)];strong=[v for v in xx if v["detectable"]]
            keys=list(xx[0]["relative"])
            den=np.linalg.norm([v["target_rms"]for v in xx])
            S[group]=dict(total=len(xx),detectable=len(strong),weighted={k:float(np.linalg.norm([v[k]for v in xx])/den)for k in keys},
               within_half={k:sum(v["relative"][k]<=.5 for v in strong)for k in keys},
               median_relative={k:float(np.median([v["relative"][k]for v in strong]))if strong else None for k in keys})
        S["loo_span_relative_median"]=float(np.median([v for r in R for v in r["leave_one_probe_out_span_relative"]]))
        S["rank"]=[r["local_rank"]for r in R];S["pooled_rank"]=[r["pooled_rank"]for r in R];summary[split]=S
    return dict(scope="posthoc response-space projection lower error within fixed measured subspaces; no physical attainability or unseen admission",raw_sha=h,tests=selftest(),summary=summary,rows=rows,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":
    print(json.dumps(diagnostic(Path(__import__("sys").argv[1])/"rfc27-native.json"),sort_keys=True))
