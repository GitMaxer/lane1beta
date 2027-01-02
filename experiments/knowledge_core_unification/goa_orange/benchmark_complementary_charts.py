"""CSA12 empirical disjoint-support complementary chart stress.

Detached numeric benchmark, not an HKB/native interface. No source fact
is admitted. Real participants split FIT A/B, CAL A/B, fusion CAL and
HELD; repeated windows/devices of one participant are not independent.
A fixed common raw dimensionless descriptor coordinate system avoids
shared data-dependent scaling dependencies across charts. Compare with
pooled equal-total-support FIT ridge/rank/mean. Full-vector candidates
fill unknown complement ONLY for explicitly labelled evaluation.
"""
from __future__ import annotations

import argparse,json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark_hapt_cross_space import records,xy,EDGES,SEEDS as HSEEDS,HAPT_SHA,angles
from .benchmark_wisdm_interspace import arrays,weights,grouped_select,SEEDS as WSEEDS
from .rank_selection_fast import select_rank_family_fast
from .wisdm_interspace import VERSION,WISDM_SHA

@dataclass(frozen=True)
class SplitChart:
    model:object
    fit_groups:frozenset
    cal_groups:frozenset
    cal_error:np.ndarray
    fit_ms:float

def rms(x):
    return np.sqrt(np.mean(np.asarray(x)**2,axis=-1))

def fit_chart(X,Y,g,cx,cy,cg,rank):
    if set(g)&set(cg) or len(set(g))<3 or len(set(cg))<3:
        raise ValueError("independent chart FIT/CAL groups")
    t0=perf_counter()
    m=select_rank_family_fast(X,Y,g,ranks=(rank,)).selection.best_rank
    # Compare only measured row-space. An unknown target complement
    # cannot get a prediction credit or be fabricated from its mean.
    e=rms((m.predict(cx)-cy)@m.Q.T) if m.effective_rank else np.full(len(cx),np.inf)
    return SplitChart(m,frozenset(g),frozenset(cg),e,1000*(perf_counter()-t0))

def independent(charts,fusion_cal,held):
    if len(charts)<2 or any(c.fit_groups&c.cal_groups for c in charts):return False
    owners=[c.fit_groups|c.cal_groups for c in charts]
    groups=[*owners,set(fusion_cal),set(held)]
    return all(not(groups[i]&groups[j]) for i in range(len(groups)) for j in range(i))

def fused_diagnostics(charts,x,y,origin,*,min_relative_singular=.15):
    """Benchmark diagnostic only: row equations Q y = Q f(x).

    No full-point result or authority. Keep exact covered rank, consistency
    residual, projected error and matched-origin candidate-fill error.
    Reject ill-conditioned extra dimensions rather than invent them.
    """
    Q=np.concatenate([c.model.Q for c in charts])
    rhs=np.concatenate([c.model.predict(x)@c.model.Q.T for c in charts],axis=1)
    U,S,Vt=np.linalg.svd(Q,full_matrices=False)
    rank=int(np.sum(S>=min_relative_singular*S[0])) if len(S) and S[0]>0 else 0
    b=Vt[:rank]
    z=(rhs@U[:,:rank])/S[:rank]
    inconsistency=rms(rhs-z@b@Q.T) if Q.shape[0] else np.full(len(x),np.inf)
    e=rms(z-y@b.T) if rank else np.full(len(x),np.inf)
    # Unknown complement deliberately kept separate; diagnostic approximation
    # same pooled FIT mean for all partial contenders.
    f=z@b+origin-(origin@b.T)@b
    return dict(rank=rank,unknown_rank=Q.shape[1]-rank,
                spectrum=list(map(float,S)),error=e,consistency=inconsistency,fill=f,
                basis=b,coverage=float(np.mean(np.sum(((y-origin)@b.T)**2,axis=1))/
                    max(1e-15,np.mean(np.sum((y-origin)**2,axis=1)))))

def partial_diagnostics(m,x,y,origin):
    b=m.Q;rank=m.effective_rank
    z=m.predict(x)@b.T
    f=z@b+origin-(origin@b.T)@b
    return dict(rank=rank,unknown_rank=m.unknown_target_rank,spectrum=[],
                error=rms(z-y@b.T) if rank else np.full(len(x),np.inf),
                consistency=np.zeros(len(x)),fill=f,basis=b,
                coverage=float(np.mean(np.sum(((y-origin)@b.T)**2,axis=1))/
                    max(1e-15,np.mean(np.sum((y-origin)**2,axis=1)))))

def panel(X,Y,g,F1,F2,C1,C2,Cf,H,*,rank,thresholds,context,dataset,seed,known=None,held_context=None):
    mask=lambda ids:np.isin(g,ids)
    known=np.ones(len(g),dtype=bool) if known is None else known
    held_context=known if held_context is None else held_context
    def subset(ids,context=known):
        keep=mask(ids)&context
        return X[keep],Y[keep],g[keep]
    a,b,u,v=(subset(ids) for ids in (F1,F2,C1,C2))
    c,h=(subset(ids,held_context) for ids in (Cf,H))
    if min(map(lambda z:len(set(z[2])),(a,b,u,v,c,h)))<3:return None
    fit=subset((*F1,*F2));fx,fy,fg=fit
    cx,cy,cg=c;hx,hy,hg=h;origin=weights(fg)@fy
    charts=(fit_chart(*a,*u,rank),fit_chart(*b,*v,rank))
    if not independent(charts,cg,hg):
        raise AssertionError("participant dependency")
    # Same-source repeated chart or same actor crossing CAL/HELD is refused
    # even when numeric values differ. No device pseudo-independence.
    if independent((charts[0],charts[0]),cg,hg) or independent(charts,u[2],hg):
        raise AssertionError("overlapping supports accepted")
    t0=perf_counter();fc=fused_diagnostics(charts,cx,cy,origin);fh=fused_diagnostics(charts,hx,hy,origin)
    fusion_ms=1000*(perf_counter()-t0)
    # Rank-matched pooled map plus fixed rank 2k, same total FIT groups and
    # rows, identical independent final CAL; pooled gets all auxiliary CAL.
    ranks=tuple(sorted(set((rank,2*rank,max(1,fc["rank"])))))
    t0=perf_counter();pool=select_rank_family_fast(fx,fy,fg,ranks=ranks).selection
    pool_ms=1000*(perf_counter()-t0)
    candidates={"fusion":(fc,fh,sum(z.model.map_bytes for z in charts),
                         sum(z.fit_ms for z in charts)+fusion_ms,
                         max(float(np.max(z.cal_error))for z in charts))}
    for m in pool.per_rank:
        dc=partial_diagnostics(m,cx,cy,origin);dh=partial_diagnostics(m,hx,hy,origin)
        aux=max(float(np.max(partial_diagnostics(m,*z[:2],origin)["error"])) for z in (u,v))
        candidates[f"pooled_rank{m.requested_rank}"]=(dc,dh,m.map_bytes,pool_ms,aux)
    t0=perf_counter();M,t,_=grouped_select(fx,fy,fg);full_ms=1000*(perf_counter()-t0)
    for name,predict,mem,ms in (("pooled_full",lambda x:x@M+t,M.nbytes+t.nbytes,full_ms),
                                ("pooled_mean",lambda x:np.broadcast_to(origin,(len(x),len(origin))),origin.nbytes,0.)):
        def diag(x,y):
            p=predict(x)
            return dict(rank=Y.shape[1],unknown_rank=0,spectrum=[],error=rms(p-y),consistency=np.zeros(len(x)),
                        fill=p,basis=np.eye(Y.shape[1]),coverage=1.)
        candidates[name]=(diag(cx,cy),diag(hx,hy),mem,ms,max(float(np.max(diag(*z[:2])["error"])) for z in (u,v)))
    out=[]
    for name,(dc,dh,mem,ms,aux)in candidates.items():
        ce,he=dc["error"],dh["error"]
        # Same union of CAL groups allocated to every arm, no model retries.
        # Compare core partial qualification and separate all-dimension
        # diagnostic-fill outcomes, but never promote a filled complement.
        gates={}
        for threshold in thresholds:
            q=bool(np.all(ce<=threshold) and aux<=threshold and
                   np.all(dc["consistency"]<=threshold) and (name!="fusion"or dc["rank"]>0))
            gates[str(threshold)]=dict(qualified=q,served=len(he)if q else 0,
                                      correct_projected=int(np.sum((he<=threshold)&(dh["consistency"]<=threshold)))if q else 0,
                                      correct_full_fill=int(np.sum(rms(dh["fill"]-hy)<=threshold))if q else 0)
        out.append(dict(dataset=dataset,seed=seed,context=context,model=name,
            fit_groups=len(set(fg)),fit_rows=len(fg),cal_groups=len(set(np.r_[u[2],v[2],cg])),
            cal_rows=len(u[2])+len(v[2])+len(cg),held_groups=len(set(hg)),held_rows=len(hg),
            rank=dh["rank"],unknown_rank=dh["unknown_rank"],singular=dh["spectrum"],
            held_coverage=dh["coverage"],held_projected_rms=float(np.mean(he)) if np.isfinite(he).all()else None,
            held_full_fill_rms=float(np.mean(rms(dh["fill"]-hy))),
            held_full_fill_angle=float(np.mean(angles(dh["fill"],hy)))if dataset=="hapt"else None,
            cal_aux_projected_max=aux if np.isfinite(aux)else None,
            cal_fusion_projected_max=float(np.max(ce))if np.isfinite(ce).all()else None,
            held_consistency_rms=float(np.mean(dh["consistency"]))if np.isfinite(dh["consistency"]).all()else None,
            bytes=mem,fit_ms=ms,gates=gates,execution_permitted=False,
            chart_ranks=[c.model.effective_rank for c in charts],source_overlap_refused=True))
    return out

def hapt(path):
    data,users=records(path);rows=[]
    for seed in HSEEDS:
        p=np.random.default_rng(seed).permutation(users)
        groups=(p[:6],p[6:12],p[12:15],p[15:18],p[18:21],p[21:])
        for edge in EDGES:
            X,Y=xy(data,users,(edge,))
            r=panel(X,Y,np.asarray(users),*groups,rank=1,thresholds=(.10,.20,.40),
                    context=str(edge),dataset="hapt",seed=seed)
            if r:rows.extend(r)
    return rows

def wisdm(doc):
    if doc["version"]!=VERSION or doc["inner_sha"]!=WISDM_SHA:raise ValueError("pinned descriptors")
    g,act,data=arrays(doc);users=sorted(set(g));activities=sorted(set(act));rows=[]
    for seed in WSEEDS:
        rng=np.random.default_rng(seed);p=rng.permutation(users);aid=rng.permutation(activities)
        groups=(p[:10],p[10:20],p[20:25],p[25:30],p[30:35],p[35:])
        # Global known contexts for fixed primary experiment. Each participant
        # has multiple activities, weighted as one support group.
        keep=np.isin(act,aid[:12])
        for src,dst in (("phone","watch"),("watch","phone")):
            X=data[src,"invariant"].mean(axis=1);Y=data[dst,"invariant"].mean(axis=1)
            for label,context_mask in (("known",keep),("held",~keep)):
                r=panel(X,Y,g,*groups,rank=2,thresholds=(.10,.20,.40),
                    context=src+":"+label,dataset="wisdm",seed=seed,known=keep,held_context=context_mask)
                if r:rows.extend(r)
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True)
    p.add_argument("--descriptors",type=Path,required=True);a=p.parse_args()
    doc=json.loads(a.descriptors.read_bytes());rows=hapt(a.hapt)+wisdm(doc)
    print(json.dumps(dict(version="goa.complementary-charts.v1",rows=rows,hapt_sha=HAPT_SHA,
        wisdm_descriptor_sha=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()),
        sort_keys=True,indent=2,allow_nan=False))
