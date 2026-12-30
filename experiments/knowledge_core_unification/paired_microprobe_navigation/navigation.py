"""RFC29 paired calibration, independent coverage evidence, shadow navigation."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"reachability_rank_transport"))
import ranking as old
from ranking import *
DEV=(2903,)
HOLD=(2909,2917,2927)
INTERIOR={"cross29":(.375,.625),"high29":(.625,.875)}
STATES={**CORNERS,**INTERIOR}
MODES=("maximin_rank","maximin_covered","paired_rank","paired_covered")
PAIR_DISTANCE=.45
CERT_COUNT=8
STRATUM_COUNT=4
MIN_GEOMETRY_COVERAGE=.25
MIN_QUALIFIED_COVERAGE=.10
MODE_LAYOUT={m:m.split("_")[0] for m in MODES}

def factors(s):
    need(s in STATES,"declared state");a,b=STATES[s];return 1-.15*a,.12*b

def state_receipt(r,base,s):
    need(r["state"]==s and all(r[k]==base[k] for k in ("root","witness","start","masked_sha")),"same owner/source/clock/nonchemistry")
    need(all(ispin(r[k]) for k in ("root","witness","anchor","masked_sha")),"receipt pins")
    f,g=factors(s);a=arr(r["atp"],(Z,));d=arr(r["ado"],(Z,))
    need(np.allclose(a,np.asarray(base["atp"])*f,atol=1e-12,rtol=0) and np.allclose(d,np.asarray(base["ado"])+g,atol=1e-12,rtol=0),"chemical coordinates")
    need((r==base) if s=="base" else (r["anchor"]!=base["anchor"]),"anchor distinction")

def chord(X,indices,anchors):
    return np.linalg.norm((X[np.asarray(indices),None]-X[np.asarray(anchors)][None])/.18,axis=-1).min(axis=1)

def layout():
    """All coordinates frozen before outcomes. Shared panel and inverse pool.

    Each model receives 24 fit, 8 certificate, 8 blind ranking observations;
    the union is acquired once. No union-only anchor can enter another fit.
    """
    X,A,_,_=old.shell()
    coarse=list(map(int,A[:12]));picked=set(coarse);near=[]
    for i in coarse:
        d=chord(X,np.arange(len(X)),[i]);nov=chord(X,np.arange(len(X)),sorted(picked))
        j=min((j for j in range(len(X)) if j not in picked),key=lambda j:(abs(round(float(d[j]),12)-PAIR_DISTANCE),-round(float(nov[j]),12),j))
        picked.add(j);near.append(j)
    # RankShell withholds positions modulo 4. Each partner has fold +2.
    Pairs=np.empty(24,dtype=int)
    for k in range(4):
        Pairs[k::4]=[coarse[i] for i in range(12) if i%4==k]+[near[i] for i in range(12) if (i+2)%4==k]
    union=set(A)|set(Pairs);avail=set(range(len(X)))-union
    da=chord(X,np.arange(len(X)),A);dp=chord(X,np.arange(len(X)),Pairs)
    # Coordinate-only near/far extremes of both layouts, fixed strata.
    # Near: minimize worst distance. Far: maximize best distance.
    Vn=sorted(avail,key=lambda i:(round(max(da[i],dp[i]),12),i))[:STRATUM_COUNT]
    Vf=sorted(avail-set(Vn),key=lambda i:(-round(min(da[i],dp[i]),12),i))[:STRATUM_COUNT]
    avail-=set(Vn)|set(Vf)
    # Greedy set cover in the fixed *existing* normalized L1 certificate metric.
    ix=np.array(sorted(avail));d=np.array([[l1(X[i],X[j]) for j in ix] for i in ix])
    covered=np.zeros(len(ix),dtype=bool);C=[]
    for _ in range(CERT_COUNT):
        gains=np.sum((d<=CERT_RADIUS)&(~covered[None,:]),axis=1)
        gains[np.isin(ix,C)]=-1
        j=int(np.argmax(gains));C.append(int(ix[j]));covered|=d[j]<=CERT_RADIUS
    Q=np.array(sorted(avail-set(C)),dtype=int);C=np.array(C,dtype=int)
    V={"near":np.array(Vn,dtype=int),"far":np.array(Vf,dtype=int)}
    need(len(A)==len(Pairs)==24 and len(set(Pairs))==24,"paired anchors")
    need(len(set(Q)&(union|set(C)|set(Vn)|set(Vf)))==0,"inverse disjoint")
    need(len(set(C)&(union|set(Vn)|set(Vf)))==0 and not set(Vn)&set(Vf),"certificate vs blind panel disjoint")
    for a,b in zip(coarse,near,strict=True):
        need(np.where(Pairs==a)[0][0]%4!=np.where(Pairs==b)[0][0]%4,"partners held separately")
    return X,{"maximin":A,"paired":Pairs},C,V,Q,tuple(zip(coarse,near,strict=True))

def support(X,A,Q):
    folds=np.arange(24)%4
    oof=np.concatenate([chord(X,A[folds==k],A[folds!=k]) for k in range(4)])
    query=chord(X,Q,A)
    def stats(x):return {"min":float(x.min()),"median":float(np.median(x)),"max":float(x.max())}
    return {"oof":stats(oof),"query":stats(query),"median_gap":float(abs(np.median(oof)-np.median(query))),
            "oof_in_trust_radius":int(np.sum(oof<=TRUST_RADIUS)),"query_in_trust_radius":int(np.sum(query<=TRUST_RADIUS))}

def evidence_mask(X,Q,valid):
    need(len(Q)>0,"nonempty candidate set")
    # Only independently measured certificate rows, not anchors or blind panel.
    return np.array([any(v["qualified"] and l1(v["u"],X[i])<=CERT_RADIUS for v in valid) for i in Q],dtype=bool)

def coverage(X,Q,C,valid):
    g=evidence_mask(X,Q,[{"u":X[i],"qualified":True} for i in C])
    q=evidence_mask(X,Q,valid)
    need(np.all(~q|g),"qualified coverage subset")
    return {"candidate_count":len(Q),"geometric_count":int(g.sum()),"qualified_count":int(q.sum()),
            "geometric_fraction":float(g.mean()),"qualified_fraction":float(q.mean())}

def choose(q,X,goal,mode,valid):
    need(mode in MODES,"mode")
    idx=q["indices"];errs=distances(q["pred"]["rank_trust"],goal)
    s=old.scores(q,goal,"rank_trust");covered=evidence_mask(X,idx,valid)
    qualified=covered & q["trusted"]
    # Separate actual policy from forced same-dose physical diagnostic. Never
    # refer to a fallback proposal as an authorized action.
    restricted=mode.endswith("_covered")
    pool=np.flatnonzero(qualified) if restricted else np.arange(len(idx))
    i=int(pool[np.argmin(np.round(s[pool],12))]) if len(pool) else int(np.argmin(np.round(s,12)))
    n=rms(goal);rel=float(errs[i]/n) if n>EPS else None
    permit=bool(n>=DETECT and covered[i] and q["trusted"][i] and rel is not None and rel<=PRED_MAX)
    reasons=[]
    if n<DETECT:reasons.append("weak_target")
    if not covered[i]:reasons.append("no_qualified_local_evidence")
    if not q["trusted"][i]:reasons.append("untrusted")
    if rel is None or rel>PRED_MAX:reasons.append("predicted_error")
    if restricted and not len(pool):reasons.append("empty_covered_trust_pool")
    need(permit== (not reasons),"fail closed")
    return {"phase":P,"u":X[idx[i]].tolist(),"index":int(idx[i]),"pred_absolute":float(errs[i]),"pred_relative":rel,
            "score":float(s[i]),"risk":float(q["risk"][i]),"nearest":float(q["nearest"][i]),
            "trusted":bool(q["trusted"][i]),"detectable":bool(n>=DETECT),"certificate":bool(covered[i]),"permit":permit,
            "policy_index":int(idx[i]) if permit else None,"abstention":reasons,"eligible_count":int(qualified.sum()),
            "forced_fallback":bool(restricted and not len(pool))}
