"""RFC32: event-local reciprocal residual evidence and baseline-preserving arbitration."""
from pathlib import Path
from types import MappingProxyType
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"evidence_conditioned_residual"))
import residual as r31
from residual import *
from morphogenesis import GOAL_T,N

DEV=(3203,)
HOLD=(3209,3217,3251)
INTERIOR={"cross32":(.25,.625),"mid32":(.625,.875)}
STATES={**CORNERS,**INTERIOR}
MODES=("frozen_rank","frozen_target","frozen_full","residual_kernel","paired_only","arbitrated")
PREDICTORS=("frozen","kernel","paired")
PREDICTOR={"frozen_rank":"frozen","frozen_target":"frozen","frozen_full":"frozen","residual_kernel":"kernel","paired_only":"paired"}
PAIR_GAIN=.05
PAIR_COS=.50
EVENT_FLOOR32=.02
EVENT_MULT=2.
SWITCH_MARGIN=.05
LOCAL_RADIUS=r31.LOCAL_RADIUS
LOCAL_WIDTH=r31.LOCAL_WIDTH

def _frozen_array(a):
    """Immutable owned value; unlike flags.writeable=False, cannot be re-enabled."""
    a=np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

def factors(s):
    need(s in STATES,"declared state");a,b=STATES[s];return 1-.15*a,.12*b

def state_receipt(r,base,s):
    need(r["state"]==s and all(r[k]==base[k] for k in ("root","witness","start","masked_sha")),"same owner/source/clock/nonchemistry")
    need(all(ispin(r[k]) for k in ("root","witness","anchor","masked_sha")),"receipt pins")
    f,g=factors(s);a=arr(r["atp"],(Z,));d=arr(r["ado"],(Z,))
    need(np.allclose(a,np.asarray(base["atp"])*f,atol=1e-12,rtol=0) and np.allclose(d,np.asarray(base["ado"])+g,atol=1e-12,rtol=0),"chemical coordinates")
    need((r==base) if s=="base" else (r["anchor"]!=base["anchor"]),"anchor distinction")

def event_vector(z,t):
    """Signed OFF-relative events, then weighted normalized Euclidean metric.
    Source categories use one-hot deltas; threshold gap is clipped after scaling.
    Only pre-answer ticks, only measured tapes.
    """
    s=slice(P-1,GOAL_T)
    a=t.trace.layer("spikes")[s]-z.trace.layer("spikes")[s]
    def src(q):return np.eye(5)[q.trace.layer("source")[s].astype(int)+2]
    b=src(t)-src(z)
    scale=np.array([1,N,N,N,N,N,1,5.])
    c=np.clip((t.physical[s]-z.physical[s])/scale,-1.,1.)
    return np.concatenate([a.ravel()*np.sqrt(.5/a.size),b.ravel()*np.sqrt(.3/(b.size/5*2)),
                           c.ravel()*np.sqrt(.2/c.size)])

def edistance(x,y):
    # No target, effects or actual unknown-action event in metric.
    x=np.asarray(x);y=np.asarray(y)
    return np.sqrt(np.maximum(0.,np.sum(x*x,axis=1)[:,None]+np.sum(y*y,axis=1)[None,:]-2*x@y.T))

class EventMap:
    """Target-blind event surrogate from 24 already measured base anchors.
    Scale from exact four-fold OOF event error, NOT adaptation or cert outcomes.
    """
    def __init__(self,base,events):
        self.base=base;self.E=np.array(events,dtype=float,copy=True)
        need(self.E.ndim==2 and len(self.E)==len(base.A) and self.E.shape[1]>0 and np.isfinite(self.E).all(),"anchor events")
        oof=np.empty_like(self.E)
        for k in range(4):
            test=np.arange(k,24,4);train=np.array([i for i in range(24) if i not in set(test)])
            ii,w,_=base.neighbors(base.A[test],train)
            oof[test]=np.einsum("nk,nkf->nf",w,self.E[ii])
        self.err=np.linalg.norm(oof-self.E,axis=1)
        self.width=max(EVENT_FLOOR32,float(np.median(self.err)))
        self.radius=EVENT_MULT*self.width
        ii,w,_=base.neighbors(np.arange(len(base.X)),np.arange(24))
        self.all=np.einsum("nk,nkf->nf",w,self.E[ii])
        self.E,self.err,self.all=map(_frozen_array,(self.E,self.err,self.all))
    def affinity(self,left,right):
        d=edistance(self.all[np.asarray(left)],self.all[np.asarray(right)])
        return np.where(d<=self.radius,np.exp(-d*d/(2*self.width**2)),0.),d
    def record(self):
        return {"anchor_event_pin":pin(self.E.tolist()),"pred_event_pin":pin(self.all.tolist()),"oof_errors":self.err.tolist(),
                "width":self.width,"radius":self.radius}

def allocate(X,R,Q,q,qr,goals,emap):
    """Joint pair-first acquisition. Exactly one disjoint geometric pair per
    role, then 2 independent certificates per role. Pair score favors support
    of BOTH members in predicted event/chord neighborhood of frozen shortlist.
    No outcomes from any of the eight observations are accessed.
    """
    need(np.array_equal(q["indices"],Q) and np.array_equal(qr["indices"],R) and set(goals)==set(ROLES),"acquisition inputs")
    kk,dd=weights(X,R,R);ee,ed=emap.affinity(R,R)
    kq,_=weights(X,R,Q);eq,_=emap.affinity(R,Q);kq*=eq
    cand=np.argwhere(np.triu(dd<=LOCAL_RADIUS,1))
    need(len(cand)>0,"pair geometry")
    inc=incidence(X,R,Q);role={};short={};w_by={};s_by={}
    for r in ROLES:
        scores=old.scores(q,goals[r],"rank_trust");order=np.argsort(np.round(scores,12),kind="stable")[:SHORTLIST]
        short[r]=Q[order].tolist();w=np.zeros(len(Q));w[order]=1/(1+np.arange(len(order)));w_by[r]=w
        s_by[r]=old.scores(qr,goals[r],"rank_trust")
        role[r]={"adaptation":[],"certificate":[]}
    pairs=[];adapt=[];support=np.zeros(len(Q));support_r=np.zeros(len(R))
    for r in ROLES:
        options=[(int(i),int(j)) for i,j in cand if int(R[i]) not in adapt and int(R[j]) not in adapt]
        need(len(options)>0,"disjoint pair geometry")
        # Hard predicted event matching when feasible; if unavailable acquire
        # nearest event pair as diagnostic, never call it verified.
        def score(ij):
            i,j=ij;both=np.minimum(kq[i],kq[j]);marg=np.maximum(0,both-support)
            return (int(ee[i,j]<=0),-round(float(marg@w_by[r]),12),round(float(ed[i,j]),12),
                    round(float(dd[i,j]),12),round(float(s_by[r][i]+s_by[r][j]),12),int(R[i]),int(R[j]))
        i,j=min(options,key=score);pair=[int(R[i]),int(R[j])]
        role[r]["adaptation"]=pair;pairs.append(pair);adapt.extend(pair)
        support=np.maximum(support,np.minimum(kq[i],kq[j]))
        support_r=np.maximum(support_r,np.minimum(kk[i]*ee[i],kk[j]*ee[j]))
    cert=[];covered=np.zeros(len(Q),dtype=bool)
    # Cert coverage + actual pair-site predicted overlap. Prefer validation
    # sites that can distinguish the pair correction, but keep target coverage.
    for _ in range(2):
        for r in ROLES:
            gains=inc@((~covered)*w_by[r]*(.25+.75*(support>0)))+.5*support_r
            j=min((j for j in range(len(R)) if int(R[j]) not in adapt+cert),
                  key=lambda j:(-round(float(gains[j]),12),round(float(s_by[r][j]),12),int(R[j])))
            i=int(R[j]);cert.append(i);role[r]["certificate"].append(i);covered|=inc[j]
    need(len(set(adapt+cert))==8,"split evidence domain")
    return {"adaptation":adapt,"certificate":cert,"pairs":pairs,"roles":role,"shortlist":short,
            "cert_shortlist_covered":{r:sum(bool(covered[np.where(Q==i)[0][0]]) for i in short[r]) for r in ROLES},
            "joint_shortlist_covered":{r:sum(bool(covered[np.where(Q==i)[0][0]] and support[np.where(Q==i)[0][0]]>0) for i in short[r]) for r in ROLES},
            "certificate_supported":int(sum(support_r[np.where(R==i)[0][0]]>0 for i in cert)),
            "pair_chord":[float(dd[np.where(R==i)[0][0],np.where(R==j)[0][0]]) for i,j in pairs],
            "pair_pred_event":[float(ed[np.where(R==i)[0][0],np.where(R==j)[0][0]]) for i,j in pairs]}

class PairedResidual:
    def __init__(self,base,emap,allocation,Y,events):
        self.base=base;self.emap=emap;self.X=base.X
        self.I=np.asarray(allocation["adaptation"],dtype=int).copy();self.C=np.asarray(allocation["certificate"],dtype=int).copy()
        need(allocation["pairs"]==[self.I[:2].tolist(),self.I[2:].tolist()],"pair order")
        self.raw=r31.ResidualModel(base,self.I,Y,self.C)
        self.E=np.array(events,dtype=float,copy=True)
        need(self.E.shape==(4,emap.E.shape[1]) and np.isfinite(self.E).all(),"adapt event evidence")
        self.res=_frozen_array(self.raw.res)
        w,d=weights(self.X,self.I,self.I);_,dp=emap.affinity(self.I,self.I);da=edistance(self.E,self.E)
        self.events_error=np.linalg.norm(self.E-emap.all[self.I],axis=1)
        pairs=[]
        for k in range(2):
            i,j=2*k,2*k+1;need(d[i,j]<=LOCAL_RADIUS,"geometric pair")
            a,b=self.res[i],self.res[j];norm=float(np.linalg.norm(a)*np.linalg.norm(b))
            cos=float(a@b/norm) if norm>EPS else None
            base_err=float(np.sqrt((rms(a)**2+rms(b)**2)/2));cross=rms(a-b)
            g=gain(cross,base_err)
            ev_ok=bool(dp[i,j]<=emap.radius and da[i,j]<=emap.radius
                       and max(self.events_error[i],self.events_error[j])<=emap.radius)
            accepted=bool(ev_ok and cos is not None and cos>=PAIR_COS and g is not None and g>=PAIR_GAIN)
            pairs.append(MappingProxyType({"indices":(int(self.I[i]),int(self.I[j])),"pred_event_distance":float(dp[i,j]),
                               "actual_event_distance":float(da[i,j]),"chord":float(d[i,j]),"event_match":ev_ok,
                               "cosine":cos,"reciprocal_base_rms":base_err,"reciprocal_cross_rms":cross,"reciprocal_gain":g,
                               "accepted":accepted}))
        self._pairs=tuple(pairs)
        self.I,self.C,self.E,self.events_error=map(_frozen_array,(self.I,self.C,self.E,self.events_error))
    @property
    def pairs(self):
        return self._pairs
    def query(self,indices,variant):
        need(variant in PREDICTORS,"predictor");idx=np.asarray(indices,dtype=int)
        q=self.raw.query(idx,"kernel" if variant=="kernel" else "frozen")
        g,_=weights(self.X,idx,self.I);e,_=self.emap.affinity(idx,self.I)
        # Both endpoints required, including candidate's PREDICTED event
        # distance to measured adaptation events (not only surrogate pair).
        d=edistance(self.emap.all[idx],self.E)
        ea=np.where(d<=self.emap.radius,np.exp(-d*d/(2*self.emap.width**2)),0.)
        w=g*np.minimum(e,ea)
        pw=np.stack([np.minimum(w[:,0],w[:,1]),np.minimum(w[:,2],w[:,3])],axis=1)
        for i,p in enumerate(self.pairs):
            if not p["accepted"]:pw[:,i]=0
        means=np.stack([(self.res[0]+self.res[1])*.5,(self.res[2]+self.res[3])*.5])
        rel=np.array([max(0.,float(p["reciprocal_gain"] or 0.)) if p["accepted"] else 0. for p in self.pairs])
        delta=(pw*rel[None,:])@means/(r31.PRIOR_MASS+pw.sum(axis=1,keepdims=True))
        if variant=="paired":
            q["pred"]={**q["pred"],"rank_trust":q["pred"]["rank_trust"]+delta}
            q["correction_rms"]=np.sqrt(np.mean(delta*delta,axis=1))
        q["variant"]=variant;q["pair_support"]=(pw>0);q["pair_weight"]=pw
        return q
    def cert_event_match(self,actual):
        actual=np.asarray(actual,dtype=float)
        need(actual.shape==(len(self.C),self.E.shape[1]),"cert events")
        d=edistance(actual,self.E);own=np.linalg.norm(actual-self.emap.all[self.C],axis=1)
        return np.stack([(d[:,2*k]<=self.emap.radius)&(d[:,2*k+1]<=self.emap.radius)&(own<=self.emap.radius) for k in range(2)],axis=1)
    def record(self):
        return {"base":self.raw.record(),"event_map_receipt":pin(self.emap.record()),"adapt_event_pin":pin(self.E.tolist()),
                "adapt_event_errors":self.events_error.tolist(),
                "pairs":[{**pair,"indices":list(pair["indices"])} for pair in self.pairs]}

def choice(q,X,goal,mode,valid,pq):
    # The RFC31 chooser maintains all original thresholds and score.
    oldmode={"frozen_rank":"frozen_rank","frozen_target":"frozen_target","frozen_full":"frozen_full",
             "residual_kernel":"residual_target","paired_only":"residual_verified"}[mode]
    oldq={**q,"variant":"guarded" if mode=="paired_only" else "kernel" if mode=="residual_kernel" else "frozen"}
    p=r31.choose(oldq,X,goal,oldmode,valid,pq);p["predictor"]=q["variant"]
    ii=int(np.where(q["indices"]==p["index"])[0][0]);p["pair_support"]=q["pair_support"][ii].tolist()
    p["switched"]=False;p["arbitration_certificates"]=[];return p

def arbitration_mask(q0,q1,c0,c1,X,goal,cert0,cert1,cert_events):
    """Independent comparison at cert sites with shared accepted pair. Require
    forecast gain + target-relative forecast error noninferiority, protected
    target qualification and measured cert-event support. This is a gate,
    not a fit. Candidate unknown events are never consulted.
    """
    idx=q0["indices"];need(np.array_equal(idx,q1["indices"]) and len(cert0)==len(cert1)==len(cert_events),"arbitration domain")
    tv=target_evidence(cert1,goal);n=rms(goal);qualified=[]
    for j,(f,p,t) in enumerate(zip(cert0,cert1,tv,strict=True)):
        need(f["index"]==p["index"] and f["index"]==int(c0["indices"][j])==int(c1["indices"][j]),"cert alignment")
        y=np.asarray(p["effect"]);need(np.array_equal(y,np.asarray(f["effect"])),"same actual certificate")
        ef=rms(c0["pred"]["rank_trust"][j]-y);ep=rms(c1["pred"]["rank_trust"][j]-y)
        target_actual=rms(y-goal)
        err0=abs(rms(c0["pred"]["rank_trust"][j]-goal)-target_actual)
        err1=abs(rms(c1["pred"]["rank_trust"][j]-goal)-target_actual)
        pair=c1["pair_support"][j]&cert_events[j]
        ok=bool(n>=DETECT and t["protected_qualified"] and ef>EPS and ep<=(1-PAIR_GAIN)*ef and err1<=err0+1e-12)
        qualified.append({"index":f["index"],"local_gain":gain(ep,ef),"target_distance_error_before":err0,
                          "target_distance_error_after":err1,"pairs":pair.tolist(),"qualified":bool(ok and pair.any())})
    mask=np.zeros(len(idx),dtype=bool);sources=[[] for _ in idx]
    for v in qualified:
        if not v["qualified"]:continue
        support=(q1["pair_support"]&np.asarray(v["pairs"])[None,:]).any(axis=1)
        local=np.array([l1(X[v["index"]],X[i])<=CERT_RADIUS for i in idx])
        for j in np.flatnonzero(support&local):sources[j].append(v["index"])
        mask|=support&local
    return mask,sources,qualified

def arbitrate(q0,q1,c0,c1,X,goal,cert0,cert1,cert_events,pq):
    base=choice(q0,X,goal,"frozen_target",cert0,pq)
    mask,sources,records=arbitration_mask(q0,q1,c0,c1,X,goal,cert0,cert1,cert_events)
    # Inherited chooser on an evidence-restricted trust mask. No corrected
    # diagnostic fallback: a failure to switch returns exact frozen action.
    q={**q1,"trusted":q1["trusted"]&mask}
    alt=choice(q,X,goal,"paired_only",cert1,pq)
    n=rms(goal);i=int(np.where(q1["indices"]==alt["index"])[0][0])
    # Scores computed on original trust so restricted-pool penalty cannot
    # influence counterfactual comparison. For eligible rows risk is unchanged.
    switch=bool(alt["permit"] and (not base["permit"] or alt["score"]<=base["score"]-SWITCH_MARGIN*n)
                and (not base["permit"] or alt["index"]!=base["index"]))
    out=dict(alt if switch else base);out["switched"]=switch
    out["arbitration_certificates"]=sources[i] if switch else []
    out["arbitration_qualified_sites"]=sum(v["qualified"] for v in records)
    out["arbitration_supported_candidates"]=int(mask.sum())
    out["arbitration_records"]=records
    out["baseline_index"]=base["index"];out["baseline_permit"]=base["permit"];out["baseline_score"]=base["score"]
    out["alternative_index"]=alt["index"];out["alternative_permit"]=alt["permit"]
    out["alternative_score"]=alt["score"];out["alternative_mask_count"]=int(mask.sum())
    # Do not let a same-action switch change baseline authority (or label).
    need(not base["permit"] or out["permit"],"baseline preserving permits")
    return out
