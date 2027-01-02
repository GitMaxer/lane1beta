"""Finite-budget causal covector transport on an actual recurrent trajectory.

Each atom has its own disposable eligibility state. Only the current role
response can authorize action; a previous event cannot replay a stale cue.
The two-compartment frozen kernel is a scheduling heuristic, not a future
native prediction. The immediate nonlinear comparator/tube stays authoritative.
"""
from dataclasses import dataclass
import numpy as np
from agn10b_transport import JacobianPoint,Stable,Covector,metric_step,guard_for,activation
from receptor import orthogonal_chart,role_feature
from geometry import ROLE,ANGLE_LADDER
from agn10_manifold import TURNS,EPS

ACTION_TICKS=4
RELEASE_TICKS=2
HORIZON=ACTION_TICKS+RELEASE_TICKS
DOSE=.8
MODES=("temporal","spread","pulse","late","pullback","shuffled")
ARMS=("base",)+MODES

def frozen_kernel(qd,qs,kd,h,horizon):
    """Impulse of D,V linearization with other physiology frozen.
    B=(1,h), A=[[qd,kd],[h*qd,qs+h*kd]], return V_k/V_0.
    Positive local decay/transfer; no future innovation or target.
    """
    qd,qs,kd,h=map(lambda x:np.asarray(x,float),(qd,qs,kd,h))
    if not (qd.shape==qs.shape==kd.shape==h.shape) or not np.isfinite(np.r_[qd,qs,kd,h]).all():raise ValueError("kernel")
    if min(np.min(x,initial=0.) for x in (qd,qs,kd,h))<0 or max(np.max(qd+kd,initial=0.),np.max(qs+h,initial=0.))>1+1e-6 or not 1<=horizon<=HORIZON:
        raise ValueError("non-contractive frozen compartment")
    d=np.ones_like(h);v=h.copy();out=[]
    for _ in range(horizon):
        out.append(np.divide(v,h,out=np.ones_like(h),where=h>EPS))
        d=qd*d+kd*v;v=qs*v+h*d
    return np.stack(out)

@dataclass(frozen=True)
class Spec:
    stable:Stable
    atom:Covector|None=None
    mode:str="temporal"
    def __post_init__(self):
        if self.mode not in MODES or (self.atom is not None and self.atom.n!=self.stable.n):raise ValueError("spec")
    @property
    def n(self):return self.stable.n
    @property
    def rank(self):return self.stable.rank+(0 if self.atom is None else self.atom.receiver.rank)

class Trace:
    def __init__(self,n,cap=DOSE):
        self.cap=float(cap);self.spent=0.;self.calls=0;self.last=-2
        self.q=np.zeros(n);self.feature=None;self.debt=np.zeros(n);self.pending=None
    def antecedent(self,q,feature,step):
        if self.pending is not None or step<=self.last:raise RuntimeError("temporal settlement order")
        same=self.last+1==step and self.feature is not None and float(self.feature@feature)>.80
        carry=np.where((self.q*q>0)&same,self.debt,0.)
        # Even if the trace was large, only current nonzero covector cells
        # can get continuation credit; gaps/role changes erase eligibility.
        carry=np.where(abs(q)>EPS,carry,0.)
        self.pending=(q.copy(),feature.copy(),step,carry)
        return carry
    def charge(self,cost):
        if not np.isfinite(cost) or cost<0 or self.spent+cost>self.cap+1e-7:raise RuntimeError("trajectory dose exceeded")
        self.spent+=cost;self.calls+=int(cost>EPS)
    def settle(self,margin,width,opened):
        if self.pending is None:raise RuntimeError("missing antecedent")
        q,f,step,carry=self.pending
        margin,width=np.asarray(margin,float),np.asarray(width,float)
        if margin.shape!=q.shape or width.shape!=q.shape or not np.isfinite(np.r_[margin,width]).all() or np.any(width<=0):raise ValueError("trace event")
        unmet=(q*margin<0)&np.asarray(opened,bool)&(abs(q)>EPS)
        self.debt=np.where(unmet,.65*carry+.35*np.minimum(1.,abs(margin)/width),0.)
        self.q=q;self.feature=f;self.last=step;self.pending=None

def zero_report(reason):
    return dict(reason=reason,dose=0.,offered=0.,utility=0.,target=0,one_tick_reachable=0,
        temporal_reachable=0,peak_factor=1.,max_constraint_error=0.,solver="none",trace_active=0)

def action(p,atom,risk,role,trace,step,kernel,mode):
    """Current-state action. No actual comparator or future word argument."""
    q=atom.receiver.respond(p.feature);debt=trace.antecedent(q,p.feature,step)
    out=zero_report("inactive")
    if step>=ACTION_TICKS:return p,out|dict(reason="release")
    remain=max(0.,trace.cap-trace.spent)
    if mode=="pulse" and trace.calls or mode=="late" and step!=ACTION_TICKS-1:
        return p,out|dict(reason="scheduled_off")
    act=activation(q)
    if atom.receiver.rank==0 or remain<3e-6 or act<=EPS or p.metabolic<.05:return p,out
    tube,_=guard_for(p,q,risk,role);f=tube.fiber;j=p.jacobian()
    if not f.active or p.scale<=EPS:return p,out|dict(reason="support")
    mean=tube.mean;gap=np.maximum(0.,-np.sign(q)*mean)/p.width
    confidence=abs(q)>max(EPS,.05*np.max(abs(q),initial=0.))
    target=confidence&f.free&(j>EPS)&(gap>0)
    # Per-coordinate *indicative* reach at frozen physiology; no joint
    # feasibility claim. Preserve conditional tube on the actual candidate.
    diag=np.zeros(len(q));diag[f.ids]=np.maximum(0.,1-np.sum(f.U**2,axis=1)-f.axis[f.ids]**2)
    max_chord=min(tube.max_chord(TURNS[0],act),(remain-2e-6)/p.scale)
    reach=j*max_chord*np.sqrt(diag)
    peak=np.max(np.asarray(kernel,float)[:HORIZON-step],axis=0)
    if peak.shape!=q.shape or not np.isfinite(peak).all() or np.any(peak<1-1e-9):raise ValueError("carry gain")
    longreach=reach*peak
    out.update(target=int(target.sum()),one_tick_reachable=int((target&(gap<=reach)).sum()),
        temporal_reachable=int((target&(gap<=longreach)).sum()),peak_factor=float(np.max(peak[target],initial=1.)),
        trace_active=int(np.count_nonzero(debt)))
    if not target.any():return p,out|dict(reason="aligned_or_closed")
    # Pure bound-aware scheduling priority, soft even outside frozen reach.
    # q itself (not the eligibility trace) preserves the acquired direction.
    left=ACTION_TICKS-step
    temporal=mode in ("temporal","pullback","shuffled")
    near=np.exp(-.5*(gap/(longreach+1.))**2)
    urgency=float(np.max(near[target],initial=0.))
    cap=remain if mode in ("pulse","late") or left==1 else (remain/left if not temporal else remain*min(1.,(.5+urgency)/left))
    out["offered"]=cap
    if temporal:
        mod=np.where(target,(.2+.8*near)*(1.+.5*debt),.10)
        jj=j*peak;eff=q*p.weights*mod
    else:
        jj=j;eff=q*p.weights
    active=jj[target]
    # Cheap path when the active response is approximately isotropic. The
    # matched pullback arm always uses this path at the same offered budget.
    cheap=mode=="pullback" or (temporal and np.std(active)<=.15*max(np.mean(active),EPS))
    if cheap:w=f.steer(jj*eff);info={};solver="pullback"
    else:
        x,info=metric_step(f,jj,eff);w=f.steer(x);solver="metric"
    out.update(solver=solver,max_constraint_error=info.get("constraint_error",0.))
    if w is None:return p,out|dict(reason="direction")
    best=min(max_chord,max(0.,cap-2e-6)/p.scale)
    # Search within a closed physical tube. An exact instantaneous
    # directional utility veto prevents a nominal long-horizon proxy from
    # moving the live comparator against its learned covector.
    for scale in (1.,.75,.5,.25,.125):
        d=tube.check(w,best*scale)
        if d is None:continue
        y=p.physical(d);delta=(np.asarray(p.expected(y),float)-mean)/p.width
        utility=float((q*p.weights)@delta)
        boundary=float((q*p.weights*np.where(target,1.,0.))@delta)
        if utility<=1e-10 or boundary<=1e-10:continue
        cost=float(np.linalg.norm(y.astype(float)-tube.base))
        if cost>min(cap,remain)+1e-7 or cost<=EPS:continue
        trace.charge(cost)
        return p.with_direction(d),out|dict(reason="active",dose=cost,utility=utility)
    return p,out|dict(reason="tube_or_utility")

class Episode:
    """Single fork lifetime. New atoms get independent fixed physical budgets."""
    def __init__(self,specs):
        self.specs=tuple(specs);self.traces=[];self.pending=[];self.records=[]
        for s in specs:
            atoms=s.stable.atoms+(() if s.atom is None else (s.atom,))
            self.traces.append([Trace(s.n,DOSE if a.receiver.rank else 0.) for a in atoms])
    def transport(self,p,z,step,kernel):
        s=self.specs[z];atoms=s.stable.atoms+(() if s.atom is None else (s.atom,))
        risk=np.zeros(s.n,bool);role=risk.copy();reports=[]
        self.pending.append((z,p.width,p.opened&p.cert))
        for i,(a,t) in enumerate(zip(atoms,self.traces[z],strict=True)):
            risk|=a.risk;role|=a.role
            mode="temporal" if i<len(s.stable.atoms) else s.mode
            p,r=action(p,a,risk,role,t,step,kernel,mode);reports.append(r)
            self.records.append(dict(zone=z,atom=i,step=step,mode=mode,**r))
        return p,reports
    def settle(self,events):
        for z,width,opened in self.pending:
            if z not in events:raise RuntimeError("future observation not settled")
            for t in self.traces[z]:t.settle(events[z]["margin"],width,opened)
        self.pending.clear()
    def summary(self):
        if self.pending:raise RuntimeError("unsettled trajectory")
        actual=sum(t.spent for row in self.traces for t in row)
        return dict(total_dose=actual,offered_cap=sum(t.cap for row in self.traces for t in row),
            per_atom=[dict(zone=z,atom=i,dose=t.spent,calls=t.calls) for z,row in enumerate(self.traces) for i,t in enumerate(row)],
            actions=self.records)

def pack(g,alpha,branch,ff,contacts,weights,opened,cert,sd,budget,expected,derivative,episode,z,step,carry):
    g=np.asarray(g,float);n=len(g);f=role_feature(branch,contacts)
    u,rho,d,Q=orthogonal_chart(g,alpha,branch,ff,contacts,weights)
    diag=dict(feature=f,basis=Q,radius=float(rho),angle=0.,point=None,kernel=None,residual_norm={})
    if Q.shape[1]!=3 or rho<EPS:return g.astype(np.float32),0.,0.,diag
    for angle in ANGLE_LADDER:
        center=g.mean()+rho*np.cos(angle)*u;scale=float(rho*np.sin(angle))
        if np.any((center+scale*d<0)|(center+scale*d>8)):continue
        p=JacobianPoint(u,Q[:,2],d,center,scale,f,weights,alpha[:,list(ROLE)]@branch[list(ROLE)],
                        opened,cert,sd,budget,expected,derivative)
        kernel=carry(p.physical(d))
        x,rr=episode.transport(p,z,step,kernel)
        y=x.physical(x.direction);v=y.astype(float)
        if np.any((v<0)|(v>8)) or not np.isclose(v.sum(),g.sum(),rtol=2e-7,atol=2e-6) or not np.isclose(v@v,g@g,rtol=2e-7,atol=2e-6):
            raise RuntimeError("physical geometric invariants")
        diag.update(angle=angle,point=x,kernel=kernel,local_base=p.physical(d),reports=rr,
                    residual_norm={"arm":float(np.linalg.norm(x.direction-d))})
        return y,angle,float(np.linalg.norm(v-g)),diag
    return g.astype(np.float32),0.,0.,diag
