"""RFC28 finite equal-dose shell / cross-fit action ranking / research trust region.

All fit observations are target-blind; the independent panel is never fitted.
Trust scores are empirical error proxies, not certified confidence bounds.
"""
from pathlib import Path
import sys,itertools
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"metabolic_semantic_transport"))
from transport import (T,W,D,Z,P,BUDGET,DOSE,DETECT,EPS,ROLES,SHAPES,CONTRAST,REAL_MAX,PRED_MAX,
    CERT_RADIUS,CORNERS,SPARSE,Address,Source,ThresholdTape,Corner,Transport,need,arr,rms,pin,ispin,
    schedule,action_rows,validation_actions,query_rows,node_u,event_distance,effect,metrics,tape_match,
    role_gate,l1,reference_action,exact_repeat,err_row,weighted,gain,state_weights)

DEV=(2801,)
HOLD=(2803,2819,2833)
SOURCE_ID="hold6"
SCENE="scene6 delta gives alpha"
INTERIOR={"cross":(.25,.75),"high":(.75,.75)}
STATES={**CORNERS,**INTERIOR}
MODES=("bilinear","event_transport","shell_forward","shell_rank","rank_trust")
VARIANTS=("local","bilinear","transport","event_transport")
ANCHORS=24
PANEL=8
FOLDS=4
K=4
WIDTH=.40  # normalized chord distance on L2 shell
TRUST_RADIUS=.80
RISK_MULT=1.5
RISK_PENALTY=.5
TIE=1e-12

def factors(state):
    need(state in STATES,"declared state");a,b=STATES[state];return 1-.15*a,.12*b

def state_receipt(r,base,s):
    need(r["state"]==s and all(r[k]==base[k] for k in ("root","witness","start","masked_sha")),"same owner/source/clock/nonchemistry")
    need(all(ispin(r[k]) for k in ("root","witness","anchor","masked_sha")),"receipt pins")
    f,g=factors(s);a=arr(r["atp"],(Z,));d=arr(r["ado"],(Z,))
    need(np.allclose(a,np.asarray(base["atp"])*f,atol=1e-12,rtol=0) and
         np.allclose(d,np.asarray(base["ado"])+g,atol=1e-12,rtol=0),"chemical coordinates")
    need((r==base) if s=="base" else (r["anchor"]!=base["anchor"]),"anchor distinction")

def same_dose(U):
    X=query_rows(U)
    need(np.allclose(np.sum(X*X,axis=1),DOSE,rtol=0,atol=1e-14),"equal squared input dose")
    return X

def shell():
    """New shell (1,2,3,5) vs RFC27 (1,2,3,4), deterministic maximin split.
    Selection uses coordinates only, before any physical outcome.
    """
    banned=[a[P-1,:D] for a in list(action_rows().values())+validation_actions(P)]
    X=same_dose([np.array(p)*np.array(s)*(.18/np.sqrt(39)) for p in itertools.permutations((1,2,3,5))
                 for s in itertools.product((-1,1),repeat=D)
                 if min(l1(np.array(p)*np.array(s)*(.18/np.sqrt(39)),b) for b in banned)>=.025])
    need(len(X)>=300 and len(set(map(tuple,X)))==len(X),"unique novel shell")
    selected=[0];dist=np.sum(((X-X[0])/.18)**2,axis=1)
    while len(selected)<ANCHORS+PANEL:
        score=np.round(dist,12);score[selected]=-1
        idx=int(np.argmax(score));selected.append(idx)
        dist=np.minimum(dist,np.sum(((X-X[idx])/.18)**2,axis=1))
    a=np.asarray(selected[:ANCHORS],dtype=int);v=np.asarray(selected[ANCHORS:],dtype=int)
    q=np.array([i for i in range(len(X)) if i not in set(selected)],dtype=int)
    need(len(set(a)&set(v))==0 and len(set(q)&set(selected))==0,"split disjoint")
    return X,a,v,q

def concordance(p,y):
    """Fraction of correctly ordered non-tied observed pairs; forecast ties = .5."""
    p=np.asarray(p,dtype=float);y=np.asarray(y,dtype=float)
    need(p.ndim==1 and p.shape==y.shape and np.isfinite(p).all() and np.isfinite(y).all(),"finite rank vectors")
    i,j=np.triu_indices(len(y),1)
    yd=y[i]-y[j];pd=p[i]-p[j];mask=np.abs(yd)>TIE
    if not mask.any():return {"score":None,"pairs":0}
    yy=yd[mask];pp=pd[mask]
    count=float(np.sum((yy*pp>0)&(np.abs(pp)>TIE))+.5*np.sum(np.abs(pp)<=TIE))
    return {"score":count/int(mask.sum()),"pairs":int(mask.sum())}

def distances(Y,g):
    Y=np.asarray(Y,dtype=float);g=np.asarray(g,dtype=float)
    need(Y.ndim==2 and g.shape==(Y.shape[1],) and np.isfinite(Y).all() and np.isfinite(g).all(),"target effect shape")
    return np.sqrt(np.mean((Y-g)**2,axis=1))

class RankShell:
    """State-bound measured anchor effects, cross-fit calibration and local secants."""
    def __init__(self,X,A,Y,priors):
        self.X=same_dose(X).copy();self.A=np.array(A,dtype=int,copy=True);self.Y=np.array(Y,dtype=float,copy=True)
        n=len(self.X)
        need(self.A.shape==(ANCHORS,) and len(set(self.A))==ANCHORS and np.all((self.A>=0)&(self.A<n)),"anchor indices")
        need(self.Y.ndim==2 and len(self.Y)==ANCHORS and self.Y.shape[1]>0 and np.isfinite(self.Y).all(),"anchor effects")
        need(set(priors)==set(VARIANTS[1:]),"prior variants")
        self.F={"local":np.zeros((n,self.Y.shape[1]))}
        for m in VARIANTS[1:]:
            f=np.array(priors[m],dtype=float,copy=True)
            need(f.shape==(n,self.Y.shape[1]) and np.isfinite(f).all(),"prior shell prediction")
            self.F[m]=f
        # Each anchor appears in exactly one withheld fold. Pseudo targets/candidates
        # from a fold are both absent from that fold's local evidence.
        self.oof={m:np.empty_like(self.Y) for m in VARIANTS}
        rank={m:[] for m in VARIANTS}
        self.fold_manifest=[]
        for k in range(FOLDS):
            held=np.arange(k,ANCHORS,FOLDS);train=np.array([i for i in range(ANCHORS) if i not in set(held)],dtype=int)
            self.fold_manifest.append({"train":self.A[train].tolist(),"held":self.A[held].tolist()})
            for m in VARIANTS:
                pred,_,_=self.local(self.A[held],train,m)
                self.oof[m][held]=pred
                for j,t in enumerate(held):
                    mask=np.arange(len(held))!=j
                    r=concordance(distances(pred[mask],self.Y[t]),distances(self.Y[held[mask]],self.Y[t]))
                    if r["score"] is not None:rank[m].append(r)
        self.calibration={}
        self.errors={}
        for m in VARIANTS:
            e=distances_rows(self.oof[m],self.Y);self.errors[m]=e
            counts=sum(r["pairs"] for r in rank[m])
            score=sum(r["score"]*r["pairs"] for r in rank[m])/counts if counts else None
            self.calibration[m]={"forward_rms":rms(self.oof[m]-self.Y),"rank_concordance":score,
                                 "rank_pairs":counts,"error_q90":float(np.quantile(e,.9))}
        self.forward_variant=min(VARIANTS,key=lambda m:(round(self.calibration[m]["forward_rms"],12),VARIANTS.index(m)))
        self.rank_variant=min(VARIANTS,key=lambda m:(-(round(self.calibration[m]["rank_concordance"],12)
                                        if self.calibration[m]["rank_concordance"] is not None else -1.),
                                        round(self.calibration[m]["forward_rms"],12),VARIANTS.index(m)))
        self.risk_cap=RISK_MULT*max(DETECT,self.calibration[self.rank_variant]["error_q90"])
        # Defensive local immutability; no panel or reference method can refit.
        for a in (self.X,self.A,self.Y,*self.F.values(),*self.oof.values(),*self.errors.values()):a.flags.writeable=False

    def neighbors(self,indices,train):
        indices=np.asarray(indices,dtype=int);train=np.asarray(train,dtype=int)
        need(indices.ndim==1 and len(indices)>0 and np.all((indices>=0)&(indices<len(self.X))) and
             train.ndim==1 and len(train)>=K and len(set(train))==len(train) and np.all((train>=0)&(train<ANCHORS)),"neighbor domain")
        d=np.sum(((self.X[indices,None]-self.X[self.A[train]][None])/.18)**2,axis=2)
        order=np.argsort(np.round(d,12),axis=1,kind="stable")[:,:K]
        local_d=np.take_along_axis(d,order,axis=1)
        w=np.exp(-local_d/(2*WIDTH**2));w/=w.sum(axis=1,keepdims=True)
        return train[order],w,np.sqrt(local_d[:,0])

    def local(self,indices,train,m):
        need(m in VARIANTS,"variant")
        idx=np.asarray(indices,dtype=int)
        nearest,w,d=self.neighbors(idx,train)
        correction=self.Y[nearest]-self.F[m][self.A[nearest]]
        pred=self.F[m][idx]+np.einsum("nk,nkf->nf",w,correction)
        return pred,nearest,(w,d)

    def query(self,indices):
        idx=np.asarray(indices,dtype=int);train=np.arange(ANCHORS)
        variants={m:self.local(idx,train,m) for m in VARIANTS}
        y,near,(w,d)=variants[self.rank_variant]
        # OOF held-anchor error interpolated at query, plus cross-model disagreement.
        # This is an empirical proxy, not a probabilistic or mathematical bound.
        disagreement=np.mean(np.stack([distances_rows(v[0],y) for v in variants.values()]),axis=0)
        risk=np.sum(w*self.errors[self.rank_variant][near],axis=1)+.25*disagreement
        trusted=(d<=TRUST_RADIUS)&(risk<=self.risk_cap)
        return {"pred":{"bilinear":self.F["bilinear"][idx],"event_transport":self.F["event_transport"][idx],
                        "shell_forward":variants[self.forward_variant][0],"shell_rank":y,"rank_trust":y},
                "risk":risk,"nearest":d,"trusted":trusted,"indices":idx}

    def record(self):
        return {"calibration":self.calibration,"forward_variant":self.forward_variant,"rank_variant":self.rank_variant,
                "risk_cap":float(self.risk_cap),"folds":self.fold_manifest,
                "anchor_pin":pin({"indices":self.A.tolist(),"effects":self.Y.tolist()})}

def distances_rows(a,b):return np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2,axis=1))

def scores(q,goal,mode):
    need(mode in MODES,"mode")
    err=distances(q["pred"][mode],goal)
    if mode!="rank_trust":return err
    risk=np.asarray(q["risk"]);trust=np.asarray(q["trusted"])
    score=err+RISK_PENALTY*risk
    # Lexicographic trust-first order; unsupported candidates follow supported.
    return score+(~trust)*(float(np.max(score))+1.)

def choose(q,X,goal,mode,valid):
    """Validators may qualify/reject but are never used in choice or scoring."""
    e=distances(q["pred"][mode],goal);score=scores(q,goal,mode)
    i=int(np.argmin(np.round(score,12)));n=rms(goal);idx=int(q["indices"][i]);u=X[idx]
    cert=any(v["qualified"] and l1(v["u"],u)<=CERT_RADIUS for v in valid)
    trust=bool(q["trusted"][i]);relative=float(e[i]/n) if n>EPS else None
    permit=bool(n>=DETECT and cert and relative is not None and relative<=PRED_MAX and (mode!="rank_trust" or trust))
    return {"phase":P,"u":u.tolist(),"index":idx,"pred_absolute":float(e[i]),"pred_relative":relative,
            "score":float(score[i]),"risk":float(q["risk"][i]),"nearest":float(q["nearest"][i]),
            "trusted":trust,"detectable":bool(n>=DETECT),"certificate":bool(cert),"permit":permit}
