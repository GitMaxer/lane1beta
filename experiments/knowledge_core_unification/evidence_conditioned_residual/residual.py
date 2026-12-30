"""RFC31 evidence-conditioned residual correction, strict split verification."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"target_relative_evidence"))
import acquisition as prior
from acquisition import *
DEV=(3101,)
HOLD=(3109,3119,3137)
INTERIOR={"cross31":(.125,.625),"mid31":(.875,.375)}
STATES={**CORNERS,**INTERIOR}
MODES=("frozen_rank","frozen_target","frozen_full","residual_target","residual_verified")
PREDICTOR={"frozen_rank":"frozen","frozen_target":"frozen","frozen_full":"frozen","residual_target":"kernel","residual_verified":"guarded"}
PREDICTORS=("frozen","kernel","guarded")
ADAPT_N=4
CERT_N=4
LOCAL_RADIUS=.68
LOCAL_WIDTH=.40
PRIOR_MASS=.25

def factors(s):
    need(s in STATES,"declared state");a,b=STATES[s];return 1-.15*a,.12*b

def state_receipt(r,base,s):
    need(r["state"]==s and all(r[k]==base[k] for k in ("root","witness","start","masked_sha")),"same owner/source/clock/nonchemistry")
    need(all(ispin(r[k]) for k in ("root","witness","anchor","masked_sha")),"receipt pins")
    f,g=factors(s);a=arr(r["atp"],(Z,));d=arr(r["ado"],(Z,))
    need(np.allclose(a,np.asarray(base["atp"])*f,atol=1e-12,rtol=0) and np.allclose(d,np.asarray(base["ado"])+g,atol=1e-12,rtol=0),"chemical coordinates")
    need((r==base) if s=="base" else (r["anchor"]!=base["anchor"]),"anchor distinction")

def weights(X, left, right):
    d=np.linalg.norm((X[np.asarray(left),None]-X[np.asarray(right)][None])/.18,axis=-1)
    return np.where(d<=LOCAL_RADIUS,np.exp(-d*d/(2*LOCAL_WIDTH**2)),0.),d

def allocate(X,R,Q,q,qr,goals):
    """Freeze 4 certificate +4 adaptation coordinates before ANY outcomes.

    Certificate placement covers the frozen shortlist. Adaptation maximizes
    localized support of those candidates AND the independent certificate
    sites. Both role budgets are equal and disjoint. No outcome enters this.
    """
    need(np.array_equal(q["indices"],Q) and np.array_equal(qr["indices"],R) and set(goals)==set(ROLES),"acquisition inputs")
    inc=incidence(X,R,Q); picked=[];alloc={r:{"certificate":[],"adaptation":[]} for r in ROLES}
    short={};target_weights={};scores_by={};coverage={r:np.zeros(len(Q),dtype=bool) for r in ROLES}
    for r in ROLES:
        s=old.scores(q,goals[r],"rank_trust");order=np.argsort(np.round(s,12),kind="stable")[:SHORTLIST]
        short[r]=Q[order].tolist();w=np.zeros(len(Q));w[order]=1/(1+np.arange(len(order)));target_weights[r]=w
        scores_by[r]=old.scores(qr,goals[r],"rank_trust")
    cert=[]
    for _ in range(CERT_N//len(ROLES)):
        for r in ROLES:
            gains=inc@((~coverage[r])*target_weights[r])
            j=min((j for j in range(len(R)) if int(R[j]) not in picked),
                  key=lambda j:(-round(float(gains[j]),12),round(float(scores_by[r][j]),12),int(R[j])))
            i=int(R[j]);cert.append(i);picked.append(i);alloc[r]["certificate"].append(i)
            for role in ROLES:coverage[role]|=inc[j]
    kernel,_=weights(X,R,Q);cert_kernel,_=weights(X,R,cert)
    support=np.zeros(len(Q));cs=np.zeros(len(cert));adapt=[]
    for _ in range(ADAPT_N//len(ROLES)):
        for r in ROLES:
            w=target_weights[r]*(.25+.75*coverage[r])
            cw=np.array([.5 if i in alloc[r]["certificate"] else 0. for i in cert])
            gain=np.maximum(0.,kernel-support[None,:])@w + np.maximum(0.,cert_kernel-cs[None,:])@cw
            j=min((j for j in range(len(R)) if int(R[j]) not in picked),
                  key=lambda j:(-round(float(gain[j]),12),round(float(scores_by[r][j]),12),int(R[j])))
            i=int(R[j]);adapt.append(i);picked.append(i);alloc[r]["adaptation"].append(i)
            support=np.maximum(support,kernel[j]);cs=np.maximum(cs,cert_kernel[j])
    need(len(set(picked))==ADAPT_N+CERT_N and set(picked)<=set(R),"independent physical allocation")
    return {"adaptation":adapt,"certificate":cert,"roles":alloc,"shortlist":short,
            "cert_shortlist_covered":{r:sum(bool(coverage[r][np.where(Q==i)[0][0]]) for i in short[r]) for r in ROLES},
            "joint_shortlist_covered":{r:sum(bool(coverage[r][np.where(Q==i)[0][0]] and support[np.where(Q==i)[0][0]]>0) for i in short[r]) for r in ROLES},
            "certificate_supported":int(np.sum(cs>0))}

class ResidualModel:
    """State-bound residual transfer in effect-vector space, never target-space fitting.

    Four adaptation observations only. Compact local kernel with zero-prior
    mass, plus guarded LOO shrinkage. Certificate/goal outcomes cannot refit.
    """
    def __init__(self,base,indices,Y,certificate_indices):
        self.base=base;self.X=base.X;self.I=np.asarray(indices,dtype=int).copy();self.C=np.asarray(certificate_indices,dtype=int).copy()
        need(self.I.shape==(ADAPT_N,) and self.C.shape==(CERT_N,) and len(set(self.I))==ADAPT_N and len(set(self.C))==CERT_N
             and not set(self.I)&set(self.C) and not (set(self.I)|set(self.C))&set(base.A)
             and all(0<=i<len(self.X) for i in list(self.I)+list(self.C)),"split evidence domain")
        self.Y=np.array(Y,dtype=float,copy=True);f=base.query(self.I)["pred"]["rank_trust"]
        need(self.Y.shape==f.shape and np.isfinite(self.Y).all(),"adaptation vector observations")
        self.res=self.Y-f
        w,_=weights(self.X,self.I,self.I);np.fill_diagonal(w,0)
        loo=w@self.res/(w.sum(axis=1,keepdims=True)+PRIOR_MASS)
        self.base_err=np.sqrt(np.mean(self.res*self.res,axis=1));self.loo_err=np.sqrt(np.mean((self.res-loo)**2,axis=1))
        self.loo_supported=w.sum(axis=1)>0
        # Same error -> ~1/2 shrink; severe cross-pred failure -> smaller.
        # This is an empirical shrinkage heuristic, NOT a calibrated bound.
        self.reliability=np.divide(self.base_err,self.base_err+self.loo_err+EPS)
        self.loo_kernel=loo
        for a in (self.I,self.C,self.Y,self.res,self.base_err,self.loo_err,self.loo_supported,self.reliability,self.loo_kernel):a.flags.writeable=False
    def query(self,indices,variant):
        need(variant in PREDICTORS,"predictor")
        ind=np.asarray(indices,dtype=int);q=self.base.query(ind);f=q["pred"]["rank_trust"]
        w,d=weights(self.X,ind,self.I);den=w.sum(axis=1,keepdims=True)+PRIOR_MASS
        c=w@self.res/den
        if variant=="guarded":c=(w*self.reliability[None,:])@self.res/den
        if variant=="frozen":c=np.zeros_like(f)
        q["pred"]={**q["pred"],"rank_trust":f+c}
        q["correction_rms"]=np.sqrt(np.mean(c*c,axis=1));q["adapt_neighbors"]=np.sum(w>0,axis=1)
        q["adapt_nearest"]=d.min(axis=1);q["variant"]=variant
        return q
    def record(self):
        return {"adapt_indices":self.I.tolist(),"certificate_indices":self.C.tolist(),
                "base_receipt":pin(self.base.record()),"adapt_pin":pin({"indices":self.I.tolist(),"effects":self.Y.tolist()}),
                "residual_pin":pin(self.res.tolist()),"base_errors":self.base_err.tolist(),"loo_errors":self.loo_err.tolist(),
                "loo_support":self.loo_supported.tolist(),"reliability":self.reliability.tolist()}

def choose(q,X,goal,mode,valid,pq):
    """Identical target/protected certificate and protected proxy across arms."""
    need(mode in MODES and q["variant"]==PREDICTOR[mode],"mode")
    idx=q["indices"];e=distances(q["pred"]["rank_trust"],goal);score=old.scores(q,goal,"rank_trust")
    n=rms(goal);rel=e/n if n>EPS else np.full(len(e),np.inf);trust=q["trusted"]
    tv=target_evidence(valid,goal)
    general=prev.evidence_mask(X,idx,valid)
    local=prev.evidence_mask(X,idx,[{**v,"qualified":v["target_qualified"]} for v in tv])
    protect=prev.evidence_mask(X,idx,[{**v,"qualified":v["protected_qualified"]} for v in tv])
    safety=pq["upper"]<=PROTECTED_MAX
    eligible=trust & (rel<=PRED_MAX) & (n>=DETECT) & protect & safety
    pool=np.arange(len(idx)) if mode=="frozen_rank" else np.flatnonzero(eligible)
    fallback=mode!="frozen_rank" and not len(pool)
    i=int(pool[np.argmin(np.round(score[pool],12))]) if len(pool) else int(np.argmin(np.round(score,12)))
    permit=bool(eligible[i]);why=[]
    if n<DETECT:why.append("weak_target")
    if not trust[i]:why.append("untrusted")
    if not rel[i]<=PRED_MAX:why.append("predicted_error")
    if not local[i]:why.append("no_target_evidence")
    if not protect[i]:why.append("no_protected_local_evidence")
    if not safety[i]:why.append("protected_proxy")
    need(permit==(not why),"fail closed")
    return {"phase":P,"index":int(idx[i]),"u":X[idx[i]].tolist(),"predictor":q["variant"],"pred_absolute":float(e[i]),
            "pred_relative":float(rel[i]) if np.isfinite(rel[i]) else None,"score":float(score[i]),"risk":float(q["risk"][i]),
            "correction_rms":float(q["correction_rms"][i]),"adapt_neighbors":int(q["adapt_neighbors"][i]),"adapt_nearest":float(q["adapt_nearest"][i]),
            "trusted":bool(trust[i]),"nearest":float(q["nearest"][i]),"certificate":bool(protect[i]),"old_certificate":bool(general[i]),
            "target_certificate":bool(local[i]),"protected_certificate":bool(protect[i]),"protected_pred":float(pq["pred"][i]),
            "protected_upper_proxy":float(pq["upper"][i]),"protected_proxy_pass":bool(safety[i]),"permit":permit,
            "policy_index":int(idx[i]) if permit else None,"forced_fallback":bool(fallback),"abstention":why,
            "general_covered_count":int(general.sum()),"target_covered_count":int(local.sum()),"protected_covered_count":int(protect.sum()),
            "pred_pass_count":int((trust & (rel<=PRED_MAX) & (n>=DETECT)).sum()),"eligible_count":int(eligible.sum()),
            "min_pred_relative":float(np.min(rel)) if n>EPS else None}
