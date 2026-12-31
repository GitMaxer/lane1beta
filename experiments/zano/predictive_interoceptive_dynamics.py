"""Wave56 research: causal renewal hazards, multi-timescale state experts,
and prequential confidence. No hidden task labels or future tape; no model
prediction can grant a structural edit, mint tokens, or alter native dynamics.
"""
from collections import deque
from dataclasses import dataclass,replace
import math
import numpy as np
from predictive_structural_arbitration import SelfStateHistory,ContactPrediction


@dataclass(frozen=True)
class InteroceptionPolicy:
    age_cap:int=6
    shrink:float=4.
    short:int=3
    long:int=24
    loss_decay:float=.80
    min_reports:int=6
    margin:float=.005
    calibration_window:int=24
    settle:int=3
    def __post_init__(self):
        if (type(self.age_cap) is not int or not 2<=self.age_cap<=12
                or not math.isfinite(self.shrink) or not 1<=self.shrink<=16
                or type(self.short) is not int or not 2<=self.short<=8
                or type(self.long) is not int or not self.short<=self.long<=64
                or not .5<=self.loss_decay<1 or type(self.min_reports) is not int
                or not 2<=self.min_reports<=self.calibration_window<=64
                or not 0<=self.margin<=.1 or type(self.settle) is not int or not 1<=self.settle<=8):
            raise ValueError("interoception bounds")


def joint_sequence(history,source,target):
    if not (type(source) is int and type(target) is int and 0<=source<history.width
            and 0<=target<history.width and source!=target):
        raise ValueError("contact geometry")
    return tuple(int(bool(r.sources[source//8]&(1<<(source%8))) and
                     bool(r.targets[target//8]&(1<<(target%8)))) for r in history.rows)


def renewal_hazards(seq,policy=InteroceptionPolicy()):
    """Age after the last actual opportunity; left-censored prefix ignored for
    conditional hazards. Sparse buckets shrink to same past stationary mean.
    Cap the age (tail bucket), not the duration of a real validation tape."""
    if len(seq)>64 or any(type(x) is not int or x not in (0,1) for x in seq):
        raise ValueError("opportunity sequence")
    prior=(1+sum(seq))/(4+len(seq));cap=policy.age_cap
    age=None;counts=[0]*(cap+1);hits=[0]*(cap+1)
    for x in seq:
        if age is not None:counts[age]+=1;hits[age]+=x
        age=0 if x else (min(cap,age+1) if age is not None else None)
    hazard=tuple((h+policy.shrink*prior)/(n+policy.shrink) for h,n in zip(hits,counts))
    return dict(age=age,stationary=prior,counts=tuple(counts),hits=tuple(hits),hazards=hazard)


def renewal_tails(hazards,age,prior,horizon,required):
    """Finite renewal-state recursion. Absorb paths with enough opportunities;
    failures age by one, successes reset age. Exact model probability (not
    a calibrated biological prediction). Unknown age uses prior until hit.
    O(horizon*required*number_of_age_buckets) with no sampling."""
    cap=len(hazards)-1
    if (not 2<=cap<=12 or age is not None and (type(age) is not int or not 0<=age<=cap)
            or not 0<=prior<=1 or any(not math.isfinite(p) or not 0<=p<=1 for p in hazards)
            or type(horizon) is not int or not 1<=horizon<=32
            or type(required) is not int or not 1<=required<=horizon):
        raise ValueError("renewal domain")
    # Reserved index cap+1 denotes unknown age; no conditioning on unknown prefix.
    unknown=cap+1;states=np.zeros((required,cap+2),np.float64)
    states[0,unknown if age is None else age]=1.
    probs=np.array((*hazards,prior),np.float64);out=[0.]
    for _ in range(horizon):
        success=states*probs;fail=states*(1-probs);nxt=np.zeros_like(states)
        nxt[:,1:cap+1]=fail[:,:cap];nxt[:,cap]+=fail[:,cap];nxt[:,unknown]=fail[:,unknown]
        if required>1:nxt[1:,0]=success[:-1].sum(axis=1)
        states=nxt
        out.append(min(1.,max(out[-1],1.-float(states.sum()))))
    return tuple(out)


@dataclass(frozen=True)
class ScalarPrediction:
    cutoff:int
    count:int
    experts:tuple # last, short, long
    losses:tuple
    selected:int
    value:float
    unsettled:int


class StateExpert:
    """Prequential expert competition, with causal reset after observed change.
    Discounted absolute errors, explicit current regime history. Last-value
    expert remains available; no learned label or synthetic chemical process.
    """
    def __init__(self,lo,hi,default,jump,policy=InteroceptionPolicy(),prefer_last=False):
        if (not all(math.isfinite(x) for x in (lo,hi,default,jump)) or not lo<=default<=hi
                or not 0<jump<=hi-lo):
            raise ValueError("expert domain")
        self.lo,self.hi,self.default,self.jump=lo,hi,float(default),float(jump)
        self.policy=policy;self.prefer_last=prefer_last
        self.rows=deque(maxlen=policy.long);self.last_id=-1;self.losses=[0.,0.,0.]
        self.unsettled=0;self.sign=0;self.run=0;self.resets=0

    def predict(self):
        if self.rows:
            xs=list(self.rows);vals=(xs[-1],math.fsum(xs[-self.policy.short:])/min(len(xs),self.policy.short),math.fsum(xs)/len(xs))
        else:vals=(self.default,)*3
        # Cold-start and exact ties are deterministic; prefer long mean for noisy
        # channels and persistence for discrete minted budget.
        order=(0,1,2) if self.prefer_last or self.unsettled else (2,1,0)
        k=min(order,key=lambda j:self.losses[j]) if not self.unsettled else (0 if self.prefer_last else 1)
        return ScalarPrediction(self.last_id,len(self.rows),vals,tuple(self.losses),k,vals[k],self.unsettled)

    def observe(self,episode_id,value):
        if (type(episode_id) is not int or episode_id<=self.last_id
                or not math.isfinite(value) or not self.lo<=value<=self.hi):
            raise ValueError("expert sample")
        x=float(value);pred=self.predict();p=self.policy
        err=[abs(v-x) for v in pred.experts]
        self.losses=[p.loss_decay*l+(1-p.loss_decay)*e for l,e in zip(self.losses,err)]
        # For discrete minted units a large step is solid state evidence. For
        # noisy activity/tempo require two consecutive same-direction residuals.
        residual=x-pred.experts[2];sign=1 if residual>=self.jump else (-1 if residual<=-self.jump else 0)
        self.run=(self.run+1 if sign==self.sign else 1) if sign else 0;self.sign=sign
        reset=bool(self.rows) and (abs(x-pred.experts[0])>=self.jump if self.prefer_last else self.run>=2 and len(self.rows)>=p.short)
        if reset:
            self.rows.clear();self.losses=[0.,0.,0.];self.unsettled=p.settle;self.resets+=1;self.sign=0;self.run=0
        elif self.unsettled:self.unsettled-=1
        self.rows.append(x);self.last_id=episode_id
        return dict(prediction=pred,actual=x,error=abs(pred.value-x),reset=reset)


class InteroceptiveBank:
    CHANNELS=("minted","ticks","active_fraction","post_mean")
    def __init__(self,policy=InteroceptionPolicy()):
        self.experts=dict(minted=StateExpert(0,64,4,2,policy,True),
                          ticks=StateExpert(2,16,4,2.5,policy),
                          active_fraction=StateExpert(0,1,0,.15,policy),
                          post_mean=StateExpert(0,2,0,.15,policy))
    def observe(self,i,minted,ticks,pre,post,source_floor):
        if (pre.shape!=post.shape or pre.ndim!=1 or not len(pre)
                or not np.isfinite(pre).all() or not np.isfinite(post).all()
                or np.any(pre<0) or np.any(pre>2) or np.any(post<0) or np.any(post>2)):
            raise ValueError("internal activity domain")
        actual=(minted,ticks,float(np.count_nonzero(pre.astype(np.float64)>=source_floor))/len(pre),float(np.mean(post,dtype=np.float64)))
        return {k:self.experts[k].observe(i,v) for k,v in zip(self.CHANNELS,actual)}
    def state(self):return {k:e.predict() for k,e in self.experts.items()}


def _reprice(pred,span,mint,ticks,tokens,cap,edit_cost,remaining):
    cost=2*ticks*span;fund=min(float(cap),tokens+mint*span)
    return replace(pred,expected_span=span,minted_per_episode=mint,paired_ticks_per_episode=2*ticks,
                   nominal_ticks=cost,expected_tokens=fund,headroom=fund-cost-edit_cost,
                   affordable=fund>=cost+edit_cost and cost<=remaining)


def forecasts(history,bank,source,target,minimum,maximum,required,tokens,token_cap,edit_cost,remaining,policy=InteroceptionPolicy()):
    base=history.contact(source,target,minimum,maximum,required,tokens,token_cap,edit_cost,remaining)
    model=renewal_hazards(joint_sequence(history,source,target),policy)
    tails=renewal_tails(model["hazards"],model["age"],model["stationary"],maximum,required)
    span=minimum+math.fsum(1-tails[k] for k in range(minimum,maximum))
    state=bank.state();mint=state["minted"].value;ticks=state["ticks"].value
    hazard=replace(base,p_next=model["stationary"] if model["age"] is None else model["hazards"][model["age"]],
                   p_minimum=tails[minimum],p8=tails[min(8,maximum)],p_maximum=tails[maximum])
    return dict(stationary=base,adaptive_stationary=_reprice(base,base.expected_span,mint,ticks,tokens,token_cap,edit_cost,remaining),
                renewal=_reprice(hazard,span,mint,ticks,tokens,token_cap,edit_cost,remaining),hazard=model,
                state=state)


class Reliability:
    """Bounded matched prequential Brier losses of horizon-8 predictions.
    Empirical baseline is issued BEFORE the candidate's later coverage.
    Only completed coverage windows (including timeout) enter scores. No
    causal outcome, edit gain, task labels, or UID credit transferred."""
    def __init__(self,policy=InteroceptionPolicy()):
        self.policy=policy;self.rows=deque(maxlen=policy.calibration_window)
    def snapshot(self):
        n=len(self.rows);base=(1+sum(r[0] for r in self.rows))/(2+n)
        scores=tuple(math.fsum(r[k] for r in self.rows)/n if n else 0. for k in (1,2,3))
        best="renewal" if scores[0]<scores[1] else "adaptive_stationary"
        # Require meaningful advantage over a strong empirical baseline.
        good=n>=self.policy.min_reports and min(scores[:2])+self.policy.margin<scores[2]
        return dict(count=n,baseline=base,losses=scores,winner=best if good else None)
    def settle(self,event,renewal,stationary,baseline):
        if type(event) is not bool or any(not math.isfinite(x) or not 0<=x<=1 for x in (renewal,stationary,baseline)):
            raise ValueError("reliability sample")
        self.rows.append((int(event),(renewal-event)**2,(stationary-event)**2,(baseline-event)**2))
