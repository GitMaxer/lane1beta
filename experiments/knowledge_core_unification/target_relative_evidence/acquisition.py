"""RFC30: target-local evidence and separate protected-response feasibility.

All candidate/validator geometry and acquisition plans are frozen before
validator outcomes. Predictions and empirical risk proxies are not bounds.
"""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"paired_microprobe_navigation"))
import navigation as prev
from navigation import *
DEV=(3001,)
HOLD=(3007,3011,3037)
INTERIOR={"cross30":(.375,.875),"mid30":(.625,.375)}
STATES={**CORNERS,**INTERIOR}
MODES=("fixed_rank","fixed_covered","fixed_target","active_target","active_protected")
RESERVE_COUNT=48
VALIDATORS=8
SHORTLIST=16
TARGET_RESIDUAL_MAX=.50
TARGET_RELEVANCE_MAX=.75
PROTECTED_MAX=.10
ATP_MAX=.05

def factors(s):
    need(s in STATES,"declared state");a,b=STATES[s];return 1-.15*a,.12*b

def state_receipt(r,base,s):
    need(r["state"]==s and all(r[k]==base[k] for k in ("root","witness","start","masked_sha")),"same owner/source/clock/nonchemistry")
    need(all(ispin(r[k]) for k in ("root","witness","anchor","masked_sha")),"receipt pins")
    f,g=factors(s);a=arr(r["atp"],(Z,));d=arr(r["ado"],(Z,))
    need(np.allclose(a,np.asarray(base["atp"])*f,atol=1e-12,rtol=0) and np.allclose(d,np.asarray(base["ado"])+g,atol=1e-12,rtol=0),"chemical coordinates")
    need((r==base) if s=="base" else (r["anchor"]!=base["anchor"]),"anchor distinction")

def incidence(X,rows,cols):
    return np.array([[l1(X[i],X[j])<=CERT_RADIUS for j in cols] for i in rows],dtype=bool)

def layout():
    """Common fixed candidate universe, target-blind reserve and blind panel."""
    X,A,_,_=old.shell()
    avail=np.array(sorted(set(range(len(X)))-set(A)),dtype=int)
    d=chord(X,avail,A)
    near=sorted(avail,key=lambda i:(round(float(chord(X,[i],A)[0]),12),i))[:4]
    far=sorted(set(avail)-set(near),key=lambda i:(-round(float(chord(X,[i],A)[0]),12),i))[:4]
    V={"near":np.array(near,dtype=int),"far":np.array(far,dtype=int)}
    pool=np.array(sorted(set(avail)-set(near)-set(far)),dtype=int)
    inc=incidence(X,pool,pool);covered=np.zeros(len(pool),dtype=bool);picked=[]
    for _ in range(RESERVE_COUNT):
        gains=np.sum(inc&(~covered[None,:]),axis=1);gains[np.isin(pool,picked)]=-1
        i=int(np.argmax(gains));picked.append(int(pool[i]));covered|=inc[i]
    R=np.array(picked,dtype=int);Q=np.array(sorted(set(pool)-set(R)),dtype=int)
    # Fixed independent certificate allocation optimized for geometric coverage.
    inc=incidence(X,R,Q);covered=np.zeros(len(Q),dtype=bool);chosen=[]
    for _ in range(VALIDATORS):
        gains=np.sum(inc&(~covered[None,:]),axis=1);gains[np.isin(R,chosen)]=-1
        k=int(np.argmax(gains));chosen.append(int(R[k]));covered|=inc[k]
    F=np.array(chosen,dtype=int)
    sets=[set(A),set(R),set(Q),set(near),set(far)]
    need(sum(map(len,sets))==len(set.union(*sets))==len(X),"disjoint fixed partition")
    need(len(F)==VALIDATORS and set(F)<=set(R),"fixed acquisition reserve")
    need(inc.any(axis=0).all(),"every inverse candidate has a reserve neighbor")
    return X,A,R,F,V,Q

def acquire(X,R,Q,q,qr,goals):
    """Eight target-aware validators, exactly four assigned per role.

    Use only fitted predictions and goals. Round-robin to prevent starvation;
    give geometrically covered top-ranked queries weight 1/(rank+1).
    All eight measurements are available to BOTH roles, like fixed allocation.
    """
    need(np.array_equal(q["indices"],Q) and np.array_equal(qr["indices"],R) and set(goals)==set(ROLES),"acquisition inputs")
    inc=incidence(X,R,Q);picked=[];alloc={r:[] for r in ROLES};short={}
    weights={};reserve_score={};covered={r:np.zeros(len(Q),dtype=bool) for r in ROLES}
    for r in ROLES:
        s=old.scores(q,goals[r],"rank_trust")
        order=np.argsort(np.round(s,12),kind="stable")[:SHORTLIST]
        short[r]=Q[order].tolist()
        w=np.zeros(len(Q));w[order]=1/(1+np.arange(len(order)));weights[r]=w
        reserve_score[r]=old.scores(qr,goals[r],"rank_trust")
    for _ in range(VALIDATORS//len(ROLES)):
        for r in ROLES:
            # Marginal rank-weighted coverage first, predicted reserve score second.
            gains=inc@((~covered[r])*weights[r])
            j=min((j for j in range(len(R)) if int(R[j]) not in picked),
                  key=lambda j:(-round(float(gains[j]),12),round(float(reserve_score[r][j]),12),int(R[j])))
            idx=int(R[j]);picked.append(idx);alloc[r].append(idx)
            for role in ROLES:covered[role]|=inc[j]
    return {"selected":picked,"allocation":alloc,"shortlist":short,
            "shortlist_covered":{r:sum(bool(covered[r][np.where(Q==i)[0][0]]) for i in short[r]) for r in ROLES}}

class ProtectedModel:
    """Scalar protected RMS interpolation with OOF local absolute-error margin."""
    def __init__(self,model,y):
        self.model=model;self.y=np.asarray(y,dtype=float).copy()
        need(self.y.shape==(24,) and np.all(np.isfinite(self.y)) and np.all(self.y>=0),"finite nonnegative protected telemetry")
        self.oof=np.empty_like(self.y)
        for k in range(4):
            test=np.arange(k,24,4);train=np.array([i for i in range(24) if i not in set(test)])
            ii,w,_=model.neighbors(model.A[test],train)
            self.oof[test]=np.sum(w*self.y[ii],axis=1)
        self.err=np.abs(self.oof-self.y)
        for x in (self.y,self.oof,self.err):x.flags.writeable=False
    def query(self,indices):
        i,w,d=self.model.neighbors(indices,np.arange(24))
        pred=np.sum(w*self.y[i],axis=1);risk=np.sum(w*self.err[i],axis=1)
        return {"pred":pred,"margin":risk,"upper":pred+risk,"nearest":d}
    def record(self):
        return {"anchor_pin":pin(self.y.tolist()),"oof_rmse":rms(self.oof-self.y),
                "oof_mae":float(self.err.mean()),"q90_absolute_residual":float(np.quantile(self.err,.90)),
                "oof_pred":self.oof.tolist(),"oof_error":self.err.tolist()}

def evidence_rows(X,ids,pred,actual,protected,atp):
    return [{**err_row(X[i],p,y),"index":int(i),"effect":y.tolist(),"protected":float(h),"atp_deficit":float(a)}
            for i,p,y,h,a in zip(ids,pred,actual,protected,atp,strict=True)]

def target_evidence(valid,goal):
    n=rms(goal);out=[]
    for v in valid:
        res=v["absolute"]/n if n>EPS else None
        rel=rms(np.asarray(v["effect"])-goal)/n if n>EPS else None
        ok=bool(n>=DETECT and v["qualified"] and res is not None and res<=TARGET_RESIDUAL_MAX and rel is not None and rel<=TARGET_RELEVANCE_MAX)
        out.append({**v,"target_residual":res,"target_relevance":rel,"target_qualified":ok,
                    "protected_qualified":bool(ok and v["protected"]<=PROTECTED_MAX and v["atp_deficit"]<=ATP_MAX)})
    return out

def choose(q,X,goal,mode,valid,pq):
    need(mode in MODES,"mode")
    idx=q["indices"];e=distances(q["pred"]["rank_trust"],goal);score=old.scores(q,goal,"rank_trust")
    n=rms(goal);rel=e/n if n>EPS else np.full(len(e),np.inf);trust=q["trusted"]
    tv=target_evidence(valid,goal)
    general=prev.evidence_mask(X,idx,valid)
    local=prev.evidence_mask(X,idx,[{**v,"qualified":v["target_qualified"]} for v in tv])
    protect=prev.evidence_mask(X,idx,[{**v,"qualified":v["protected_qualified"]} for v in tv])
    safety=pq["upper"]<=PROTECTED_MAX
    eligible=trust & (rel<=PRED_MAX) & (n>=DETECT)
    restricted=mode!="fixed_rank"
    if mode=="fixed_rank":pool=np.arange(len(idx))
    elif mode=="fixed_covered":pool=np.flatnonzero(trust & general) # RFC29 control, including poor predicted diagnostics
    elif mode=="active_protected":pool=np.flatnonzero(eligible & protect & safety)
    else:pool=np.flatnonzero(eligible & local)
    fallback=restricted and not len(pool)
    i=int(pool[np.argmin(np.round(score[pool],12))]) if len(pool) else int(np.argmin(np.round(score,12)))
    cert=bool(general[i] if mode in ("fixed_rank","fixed_covered") else local[i])
    permit=bool(eligible[i] and cert and (mode!="active_protected" or (protect[i] and safety[i])))
    why=[]
    if n<DETECT:why.append("weak_target")
    if not trust[i]:why.append("untrusted")
    if not rel[i]<=PRED_MAX:why.append("predicted_error")
    if not cert:why.append("no_qualified_evidence")
    if mode=="active_protected" and not protect[i]:why.append("no_protected_local_evidence")
    if mode=="active_protected" and not safety[i]:why.append("protected_proxy")
    need(permit==(not why),"fail closed")
    return {"phase":P,"index":int(idx[i]),"u":X[idx[i]].tolist(),"pred_absolute":float(e[i]),
            "pred_relative":float(rel[i]) if np.isfinite(rel[i]) else None,"score":float(score[i]),"risk":float(q["risk"][i]),
            "trusted":bool(trust[i]),"nearest":float(q["nearest"][i]),"certificate":cert,"old_certificate":bool(general[i]),
            "target_certificate":bool(local[i]),"protected_certificate":bool(protect[i]),"protected_pred":float(pq["pred"][i]),
            "protected_upper_proxy":float(pq["upper"][i]),"protected_proxy_pass":bool(safety[i]),"permit":permit,
            "policy_index":int(idx[i]) if permit else None,"forced_fallback":bool(fallback),"abstention":why,
            "general_covered_count":int(general.sum()),"target_covered_count":int(local.sum()),"protected_covered_count":int(protect.sum()),
            "eligible_count":int((eligible & (protect & safety if mode=="active_protected" else local if mode not in ("fixed_rank","fixed_covered") else general)).sum())}
