"""Wave57: bounded action-conditional forecast of coverage and resource state.

Early nomination vs four-observation delay, conditional on the same live
candidate and frozen scenario. It does NOT predict the causal gain of an
untested contact. Future other-UID spending, reranking and chemistry changes
are not supplied. Actual validation uses the unmodified native contract.
"""
from collections import Counter, deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ControlPolicy:
    history: int = 12
    rate_window: int = 24
    local_reports: int = 4
    min_funded: float = .50
    margin: float = .015
    work_weight: float = .18
    reserve_fraction: float = .20
    reserve_weight: float = .20
    downside: float = .25

    def __post_init__(self):
        if (type(self.history) is not int or not 4 <= self.history <= 24
                or type(self.rate_window) is not int or not 4 <= self.rate_window <= 64
                or type(self.local_reports) is not int or not 2 <= self.local_reports <= self.rate_window
                or any(not math.isfinite(x) or not 0 <= x <= 1 for x in
                       (self.min_funded,self.margin,self.work_weight,self.reserve_fraction,self.reserve_weight,self.downside))):
            raise ValueError("control policy")


def coverage_pmf(hazards, age, prior, delay, minimum, maximum, required):
    """First passage at a valid stopping time; PMF over absolute future index.
    During delay the latent age proceeds, but observations cannot count toward
    validation. Saturate hits until the mandatory minimum has elapsed.
    Timeout mass is separate; total mass is conserved.
    """
    cap=len(hazards)-1
    if (not 2<=cap<=12 or age is not None and (type(age) is not int or not 0<=age<=cap)
            or any(not math.isfinite(x) or not 0<=x<=1 for x in (*hazards,prior))
            or any(type(x) is not int for x in (delay,minimum,maximum,required))
            or not 0<=delay<=16 or not 1<=minimum<=maximum<=32 or not 1<=required<=maximum):
        raise ValueError("coverage forecast")
    states={(age,0):1.}
    pmf=[0.]*(delay+maximum+1)
    for i in range(1,len(pmf)):
        nxt={}
        for (a,k),mass in states.items():
            p=prior if a is None else hazards[a]
            for hit,pr in ((0,1-p),(1,p)):
                if not pr:continue
                na=0 if hit else (None if a is None else min(cap,a+1))
                nk=0 if i<=delay else min(required,k+hit)
                m=mass*pr
                if i>=delay+minimum and nk==required:pmf[i]+=m
                else:nxt[na,nk]=nxt.get((na,nk),0.)+m
        states=nxt
    timeout=math.fsum(states.values())
    if not math.isclose(math.fsum(pmf)+timeout,1.,abs_tol=1e-12):
        raise ArithmeticError("probability mass")
    return tuple(pmf),timeout


class VerdictRate:
    """Prequential acceptance rate conditional on an actual paired verdict.
    Not a causal estimator, and never an input to nominal credit/ranking.
    Timeout, stale candidate, budget veto are not fictitious rejected verdicts.
    Use small symmetric prior and bounded UID/global history.
    """
    def __init__(self,policy=ControlPolicy()):
        self.policy=policy;self.rows=deque(maxlen=policy.rate_window)
    def observe(self,accepted,early):
        if type(accepted) is not bool or type(early) is not bool:raise ValueError("verdict observation")
        self.rows.append((accepted,early))
    def snapshot(self):
        n=len(self.rows);a=sum(x[0] for x in self.rows)
        return dict(count=n,accepted=a,early_count=sum(x[1] for x in self.rows),
                    early_accepted=sum(x[0] and x[1] for x in self.rows),rate=(2+a)/(4+n))


def state_scenarios(history,state,policy=ControlPolicy()):
    """Central scalar experts plus recent *joint* empirical pairs, not
    independent marginal extremes. Historical pairs weighted uniformly in
    latest bounded window; scenario is held constant, not a physical rollout.
    """
    central=(state["minted"].value,state["ticks"].value)
    past=list(history.rows)[-policy.history:]
    freq=Counter((r.minted,r.suffix_ticks) for r in past)
    empirical=tuple((float(m),float(t),n/len(past)) for (m,t),n in sorted(freq.items())) if past else ((*central,1.),)
    return dict(central=central,empirical=empirical)


def action_value(pmf,timeout,delay,minted,ticks,tokens,cap,edit_cost,remaining,edit_available,
                 accept_rate,horizon,policy=ControlPolicy()):
    """Integrate token-capped cost over stopping-time mass. Only terminal
    coverage can spend. Model prices *nominal* paired ticks even where native
    cone may save work. Accept_rate is a conditional descriptive prior.
    Accounts for rejected work (no refund), accepted edit cost, and reserve.
    No alternative is allowed to mint or debit real tokens.
    """
    if (not 0<=minted<=64 or not 2<=ticks<=16 or not 0<=tokens<=cap or cap<=0
            or not 0<edit_cost<=cap or remaining<0 or type(edit_available) is not bool
            or not 0<=accept_rate<=1 or not 0<=delay<horizon or len(pmf)>horizon+1
            or any(not math.isfinite(x) or x<0 for x in (*pmf,timeout))
            or any(pmf[:delay+1]) or not math.isclose(math.fsum(pmf)+timeout,1.,abs_tol=1e-12)):
        raise ValueError("action scenario")
    out=Counter();reserve=cap*policy.reserve_fraction
    def add_end(prob,i,residual):
        out["terminal_tokens"]+=prob*residual
        out["horizon_tokens"]+=prob*min(cap,residual+minted*(horizon-i))
        out["reserve_gap"]+=prob*max(0.,reserve-residual)
        out["reserve_risk"]+=prob*(residual<reserve)
    for i,prob in enumerate(pmf):
        if not prob:continue
        fund=min(cap,tokens+minted*i);cost=2*ticks*(i-delay)
        out["covered"]+=prob;out["span"]+=prob*i
        if edit_available and fund>=cost+edit_cost and cost<=remaining:
            out["funded"]+=prob;out["work"]+=prob*cost
            out["accepted"]+=prob*accept_rate
            out["timely"]+=prob*accept_rate*(horizon-i+1)/horizon
            add_end(prob*(1-accept_rate),i,fund-cost)
            add_end(prob*accept_rate,i,fund-cost-edit_cost)
        else:
            out["unfunded"]+=prob;add_end(prob,i,fund)
    i=len(pmf)-1
    out["timeout"]+=timeout;out["span"]+=timeout*i
    add_end(timeout,i,min(cap,tokens+minted*i))
    out["score"]=out["timely"]-policy.work_weight*out["work"]/cap-policy.reserve_weight*out["reserve_gap"]/cap
    keys=("covered","funded","unfunded","timeout","span","work","accepted","timely","terminal_tokens",
          "horizon_tokens","reserve_gap","reserve_risk","score")
    return {k:float(out[k]) for k in keys}


def compare_actions(hazard,scenarios,tokens,cap,edit_cost,remaining,edit_available,accept_rate,
                    delay,minimum,maximum,required,policy=ControlPolicy()):
    """Two model families (renewal, stationary), two state families (central,
    empirical joint state). Central renewable model has half ensemble mass;
    empirical scenarios across both hazards have the other half. Predict
    early vs delay using identical state trajectory assumptions.
    """
    horizon=delay+maximum
    models=(("renewal",hazard["hazards"]),("stationary",(hazard["stationary"],)*len(hazard["hazards"])))
    dists={name:tuple(coverage_pmf(h,hazard["age"],hazard["stationary"],d,minimum,maximum,required)
                      for d in (0,delay)) for name,h in models}
    rows=[]
    def scenario(name,m,t,weight,central):
        early,wait=(action_value(p,z,d,m,t,tokens,cap,edit_cost,remaining,edit_available,accept_rate,horizon,policy)
                    for (p,z),d in zip(dists[name],(0,delay)))
        return dict(model=name,minted=m,ticks=t,weight=weight,central=central,early=early,wait=wait,
                    advantage=early["score"]-wait["score"])
    rows.append(scenario("renewal",*scenarios["central"],.5,True))
    for name,_ in models:
        for m,t,w in scenarios["empirical"]:rows.append(scenario(name,m,t,.25*w,False))
    def ensemble(action):
        return {k:math.fsum(r["weight"]*r[action][k] for r in rows) for k in rows[0][action]}
    early,wait=ensemble("early"),ensemble("wait")
    gain=early["score"]-wait["score"];worst=min(r["advantage"] for r in rows)
    robust=gain-policy.downside*(gain-worst)
    central=rows[0];eligible=lambda p,a: p>=policy.min_funded and a>=policy.margin
    return dict(horizon=horizon,delay=delay,accept_rate=accept_rate,tokens=tokens,remaining=remaining,
                edit_available=edit_available,scenarios=tuple(rows),early=early,wait=wait,advantage=gain,
                worst_advantage=worst,robust_advantage=robust,
                nominal_early=eligible(central["early"]["funded"],central["advantage"]),
                robust_early=eligible(early["funded"],robust))
