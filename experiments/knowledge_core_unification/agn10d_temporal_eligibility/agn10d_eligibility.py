"""Experimental causal scheduling. No stock physiology or persistent memory writes.

The episode clock is the verified native tick index, not the number of zone
callbacks. Evidence may survive a gap, but cannot authorize a different
context, sign, closed contact or zero current receiver. A shared, conservative
risk ledger limits accumulated conditional margin erosion across atoms.
"""
from collections import Counter
import numpy as np
from agn10c_temporal import (Episode as PreviousEpisode, Trace as PreviousTrace,
    zero_report, ACTION_TICKS, HORIZON, DOSE, Spec)
from agn10b_transport import guard_for, activation, metric_step
from agn10_manifold import TURNS, EPS

MODES=("temporal","spread","pulse","late","pullback","shuffled","no_trace")
ARMS=("base",)+MODES
MATCH_TOL=3e-6
DECAY=.65
MIN_COS=.80
MAX_GAP=3

class EventTrace(PreviousTrace):
    def __init__(self,n,cap=DOSE,target=None,enabled=True):
        super().__init__(n,cap)
        if target is not None and (not np.isfinite(target) or not 0<=target<=cap+1e-7):
            raise ValueError("measured target")
        self.target=target;self.enabled=enabled;self.opened=np.zeros(n,bool)
        self.stats={}
    @property
    def remaining(self):
        # FP32 numerical headroom; exact receipt matching is independently
        # checked, not assumed just because a ceiling was copied.
        cap=self.cap if self.target is None else min(self.cap,self.target+2e-6)
        return max(0.,cap-self.spent)
    def antecedent(self,q,feature,step,opened=None):
        q,feature=np.asarray(q,float),np.asarray(feature,float)
        if self.pending is not None or step<=self.last or q.shape!=self.q.shape or not np.isfinite(np.r_[q,feature]).all():
            raise RuntimeError("event order/ABI")
        opened=np.ones_like(q,bool) if opened is None else np.asarray(opened,bool)
        if opened.shape!=q.shape:raise ValueError("event support")
        gap=step-self.last if self.feature is not None else 0
        norm=float(np.linalg.norm(q));fn=float(np.linalg.norm(feature))
        cosine=float(self.feature@feature/max(EPS,np.linalg.norm(self.feature)*fn)) if self.feature is not None else 0.
        nonzero=abs(q)>EPS
        same_sign=(q*self.q>0)&nonzero
        debt=(self.debt>EPS)
        compatible=0<gap<=MAX_GAP and cosine>MIN_COS
        eligible=debt&same_sign&opened&self.opened
        carry=np.where(eligible&compatible,self.debt*DECAY**gap,0.)
        reason=("no_predecessor" if self.feature is None else "expired" if gap>MAX_GAP else
                "role_changed" if not compatible else "zero_response" if not nonzero.any() else
                "no_unmet_predecessor" if not debt.any() else "sign_mismatch" if not (debt&same_sign).any() else
                "closed_or_uncertified" if not eligible.any() else "continued")
        self.stats=dict(predecessor=int(self.last),elapsed_ticks=int(gap),role_cosine=cosine,
            feature_norm=fn,response_norm=norm,prior_unmet=int(debt.sum()),
            nonzero=int(nonzero.sum()),sign_compatible=int((debt&same_sign).sum()),
            support_compatible=int(eligible.sum()),eligible=int(np.count_nonzero(carry)),
            trace_reason=reason,trace_enabled=bool(self.enabled))
        if not self.enabled:carry.fill(0.)
        self.pending=(q.copy(),feature.copy(),step,carry,opened.copy())
        return carry
    def settle(self,margin,width,opened):
        if self.pending is None:raise RuntimeError("missing event")
        q,f,step,carry,ante=self.pending
        margin,width=np.asarray(margin,float),np.asarray(width,float)
        opened=ante&np.asarray(opened,bool)
        if margin.shape!=q.shape or width.shape!=q.shape or not np.isfinite(np.r_[margin,width]).all() or np.any(width<=0):
            raise ValueError("settlement")
        unmet=(q*margin<0)&opened&(abs(q)>EPS)
        self.debt=np.where(unmet,np.minimum(1.,carry+.35*np.minimum(1.,abs(margin)/width)),0.)
        self.q=q;self.feature=f;self.opened=opened;self.last=step;self.pending=None
        return int(unmet.sum())

class RiskLedger:
    """One ledger per zone, shared by its atoms, reset between exact forks.

    Keep newly protected cells protected for the remainder of an episode.
    Debit predicted worst-lag conditional erosion, in margin units. This is
    an extra conservative model guard, not a proof of future spike retention.
    Actual role/context retention remains a hard gate.
    """
    def __init__(self,n):
        self.protected=np.zeros(n,bool);self.limit=np.full(n,np.inf)
        self.spent=np.zeros(n);self.sign=np.zeros(n)
    def prepare(self,p,q,risk,role):
        mean=np.asarray(p.expected(p.physical(p.direction)),float)
        confident=abs(q)>max(EPS,.05*np.max(abs(q),initial=0.))
        protect=np.asarray(risk,bool)|(np.asarray(role,bool)&(~confident|(q*mean>=0)))
        self.protected|=protect
        tube,_=guard_for(p,q,self.protected,role)
        now=tube.risk
        self.limit[now]=np.minimum(self.limit[now],.5*np.maximum(tube.reserve[now],0.))
        unseen=now&(self.sign==0);self.sign[unseen]=np.sign(mean[unseen])
        return tube
    def debit(self,tube,y,peak):
        mean=np.asarray(tube.p.expected(y),float)
        # Compare from live antecedent, never from a future control branch.
        # Positive erosion only, no credit for a later compensatory change.
        signed=np.sign(tube.mean)
        harm=np.where(tube.risk,np.maximum(0.,signed*(tube.mean-mean))*peak,0.)
        if np.any((self.sign*mean<0)&tube.risk&(self.sign!=0)):return None
        if np.any((self.spent+harm>self.limit+2e-6)&tube.risk):return None
        return harm
    def commit(self,harm):self.spent+=harm

def action(p,atom,risk,role,trace,ledger,step,kernel,mode,reach_scale=1.):
    q=atom.receiver.respond(p.feature)
    debt=trace.antecedent(q,p.feature,step,p.opened&p.cert)
    out=zero_report("inactive")|trace.stats|dict(risk_debit=0.,protected=0,
        trace_active=int(np.count_nonzero(debt)),reach_scale=float(reach_scale))
    if step>=ACTION_TICKS:return p,out|dict(reason="release")
    remain=trace.remaining
    if mode=="pulse" and trace.calls or mode=="late" and step!=ACTION_TICKS-1:
        return p,out|dict(reason="scheduled_off")
    act=activation(q)
    if atom.receiver.rank==0:return p,out|dict(reason="zero_rank")
    if remain<3e-6:return p,out|dict(reason="budget")
    if act<=EPS:return p,out|dict(reason="zero_response")
    if p.metabolic<.05:return p,out|dict(reason="metabolic")
    tube=ledger.prepare(p,q,risk,role);f=tube.fiber;j=p.jacobian()
    out["protected"]=int(tube.risk.sum())
    if not f.active or p.scale<=EPS:return p,out|dict(reason="support")
    mean=tube.mean;gap=np.maximum(0.,-np.sign(q)*mean)/p.width
    confidence=abs(q)>max(EPS,.05*np.max(abs(q),initial=0.))
    target=confidence&f.free&(j>EPS)&(gap>0)
    diag=np.zeros(len(q));diag[f.ids]=np.maximum(0.,1-np.sum(f.U**2,axis=1)-f.axis[f.ids]**2)
    max_chord=min(tube.max_chord(TURNS[0],act),(remain-2e-6)/p.scale)
    reach=j*max_chord*np.sqrt(diag)
    peak=np.max(np.asarray(kernel,float)[:HORIZON-step],axis=0)
    if peak.shape!=q.shape or not np.isfinite(peak).all() or np.any(peak<1-1e-9) or not 0<=reach_scale<=1:raise ValueError("carry gain")
    # Keep raw worst-lag envelope for retention, calibrate only useful reach.
    useful=1.+reach_scale*(peak-1.)
    longreach=reach*useful
    out.update(target=int(target.sum()),one_tick_reachable=int((target&(gap<=reach)).sum()),
        temporal_reachable=int((target&(gap<=longreach)).sum()),peak_factor=float(np.max(useful[target],initial=1.)))
    if not target.any():return p,out|dict(reason="aligned_or_closed")
    left=ACTION_TICKS-step
    temporal=mode in ("temporal","pullback","shuffled","no_trace")
    near=np.exp(-.5*(gap/(longreach+1.))**2)
    urgency=float(np.max(near[target],initial=0.))
    cap=remain if mode in ("pulse","late") or left==1 else (remain/left if not temporal else remain*min(1.,(.5+urgency)/left))
    out["offered"]=cap
    if temporal:
        mod=np.where(target,(.2+.8*near)*(1.+.5*debt),.10)
        jj=j*useful;eff=q*p.weights*mod
    else:jj=j;eff=q*p.weights
    active=jj[target]
    cheap=mode=="pullback" or (temporal and np.std(active)<=.15*max(np.mean(active),EPS))
    if cheap:w=f.steer(jj*eff);info={};solver="pullback"
    else:
        x,info=metric_step(f,jj,eff);w=f.steer(x);solver="metric"
    out.update(solver=solver,max_constraint_error=info.get("constraint_error",0.))
    if w is None:return p,out|dict(reason="direction")
    best=min(max_chord,max(0.,cap-2e-6)/p.scale);risk_veto=False
    for scale in (1.,.75,.5,.25,.125):
        d=tube.check(w,best*scale)
        if d is None:continue
        y=p.physical(d);delta=(np.asarray(p.expected(y),float)-mean)/p.width
        utility=float((q*p.weights)@delta)
        boundary=float((q*p.weights*target)@delta)
        if utility<=1e-10 or boundary<=1e-10:continue
        harm=ledger.debit(tube,y,peak)
        if harm is None:risk_veto=True;continue
        cost=float(np.linalg.norm(y.astype(float)-tube.base))
        if cost>min(cap,remain)+1e-7 or cost<=EPS:continue
        trace.charge(cost);ledger.commit(harm)
        return p.with_direction(d),out|dict(reason="active",dose=cost,utility=utility,risk_debit=float(harm.sum()))
    return p,out|dict(reason="trajectory_risk" if risk_veto else "tube_or_utility")

class EventEpisode(PreviousEpisode):
    def __init__(self,specs,arm="temporal",targets=None,reach_scale=1.,stable_scales=()):
        super().__init__(specs)
        self.arm=arm;self.scale=reach_scale;self.stable_scales=tuple(stable_scales);self.ledgers=[RiskLedger(s.n) for s in specs]
        self.pending=[];self.records=[]
        self.traces=[]
        for z,s in enumerate(specs):
            atoms=s.stable.atoms+(() if s.atom is None else (s.atom,))
            row=[]
            for i,a in enumerate(atoms):
                cap=DOSE if a.receiver.rank else 0.
                target=None if targets is None else targets.get((z,i),0.)
                # Existing stable atoms remain subject to the same guard and
                # trace semantics in every arm; only new atom is ablated.
                enabled=not (arm=="no_trace" and i>=len(s.stable.atoms))
                row.append(EventTrace(s.n,cap,target,enabled))
            self.traces.append(row)
    def transport(self,p,z,step,kernel):
        s=self.specs[z];atoms=s.stable.atoms+(() if s.atom is None else (s.atom,))
        risk=np.zeros(s.n,bool);role=risk.copy();reports=[]
        self.pending.append((z,p.width,p.opened&p.cert))
        for i,(a,t) in enumerate(zip(atoms,self.traces[z],strict=True)):
            risk|=a.risk;role|=a.role
            mode="temporal" if i<len(s.stable.atoms) else ("no_trace" if self.arm=="no_trace" else s.mode)
            scale=self.stable_scales[i] if i<len(self.stable_scales) else self.scale
            p,r=action(p,a,risk,role,t,self.ledgers[z],step,kernel,mode,scale)
            reports.append(r);self.records.append(dict(zone=z,atom=i,step=step,mode=mode,**r))
        return p,reports
    def settle(self,events):
        for z,width,opened in self.pending:
            e=events[z]
            for i,t in enumerate(self.traces[z]):
                unmet=t.settle(e["margin"],width,opened&e["open"])
                # At most HORIZON×zones×atoms entries, no raw cell arrays.
                for r in reversed(self.records):
                    if (r["zone"],r["atom"])==(z,i):
                        r["settled_unmet"]=unmet;break
        self.pending.clear()
    def summary(self):
        s=super().summary()
        for x in s["per_atom"]:
            t=self.traces[x["zone"]][x["atom"]];x["target"]=t.target
        s["risk_debit"]=float(sum(x.spent.sum() for x in self.ledgers))
        s["trace_reasons"]=dict(Counter(r["trace_reason"] for r in self.records))
        return s

def atom_targets(path):
    return {(r["zone"],r["atom"]):r["dose"] for r in path["per_atom"]}

def matched_receipt(candidate,control):
    a,b=atom_targets(candidate),atom_targets(control)
    if set(a)!=set(b):raise ValueError("zone/atom mismatch")
    delta=[abs(a[k]-b[k]) for k in a]
    # Require total AND individual actual consumption match. Both zero is
    # a valid inactive receipt, never counted as positive comparison.
    return dict(exact=all(d<=MATCH_TOL for d in delta) and
        abs(candidate["total_dose"]-control["total_dose"])<=MATCH_TOL,
        positive=candidate["total_dose"]>MATCH_TOL and control["total_dose"]>MATCH_TOL,
        max_atom_error=max(delta,default=0.),total_error=abs(candidate["total_dose"]-control["total_dose"]))
