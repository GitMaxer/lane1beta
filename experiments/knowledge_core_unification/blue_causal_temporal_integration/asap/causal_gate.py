"""Prospective same-dose causal-benefit gate, DETACHED experiment only.

Clock/repeat/sham use the same immutable leased inventory and exact slot
zone/weight/dose. No action gets reward from coverage. A toy environment
provides evaluator labels, never an actual intermediate native decoder.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections import defaultdict,Counter
from types import MappingProxyType
import math,json,argparse
import numpy as np

ROLES=('object','relation','context','trajectory','fact','ca3')
N=7
SLOTS=4
COST=.04

@dataclass(frozen=True)
class Route:
    address:int
    role:int
    zone:int
    weight:float
    source:int
    lease:int
    revision:int
    epoch:int
    geometry:int
    authorized:bool
    diagnostic:float
    def __post_init__(self):
        if (type(self.address) is not int or not 0<=self.address<len(ROLES)
            or type(self.role) is not int or not 0<=self.role<len(ROLES)
            or type(self.zone) is not int or self.zone not in (0,1)
            or any(type(v) is not int or v<0 for v in (self.source,self.lease,self.revision,self.epoch,self.geometry))
            or not math.isfinite(self.weight) or not 0<self.weight<=1
            or not math.isfinite(self.diagnostic) or not 0<=self.diagnostic<=1
            or type(self.authorized) is not bool):raise ValueError('route')

@dataclass(frozen=True)
class Observation:
    source:int
    lease:int
    revision:int
    epoch:int
    routes:tuple[Route,...]
    prefix:tuple[int,...]
    clock:tuple[int,...]
    repeat:tuple[int,...]
    sham:tuple[int,...]
    confidence:tuple[float,float,float]
    def __post_init__(self):
        if any(type(x) is not tuple for x in (self.routes,self.prefix,self.clock,self.repeat,self.sham,self.confidence)):
            raise ValueError('mutable observation')
        if any(not isinstance(r,Route) for r in self.routes) or any(type(v) is not int or v<0 for v in (self.source,self.lease,self.revision,self.epoch)) or len(set(r.address for r in self.routes))!=len(self.routes) or len(self.confidence)!=3 or any(
            not math.isfinite(x) or x<0 for x in self.confidence):raise ValueError('invalid observation')
        if any(len(x)!=SLOTS for x in (self.clock,self.repeat,self.sham)):raise ValueError('control duration')
    @property
    def by(self):return {r.address:r for r in self.routes}

@dataclass(frozen=True)
class Resource:
    energy:tuple[float,float]
    remaining:int
    caution:float
    def __post_init__(self):
        if type(self.energy) is not tuple or len(self.energy)!=2 or any(not math.isfinite(x) or not 0<=x<=1 for x in self.energy) or type(self.remaining) is not int or self.remaining<0 or not math.isfinite(self.caution) or not 0<=self.caution<=1:
            raise ValueError('resource')

@dataclass(frozen=True)
class Candidate:
    address:int
    schedule:tuple[int,...]

def pin_ok(o,r):
    return r.authorized and (r.source,r.lease,r.revision,r.epoch)==(o.source,o.lease,o.revision,o.epoch)

def signature(o,b,schedule):
    """Prospective abstract physical slots. Energy spend is deterministic in
    this fixture; real native receipts require observed actual dose instead."""
    if len(schedule)!=SLOTS or b.remaining<SLOTS:return None
    by=o.by;energy=list(b.energy);sig=[]
    for a in schedule:
        if a not in by:return None
        r=by[a]
        if not pin_ok(o,r) or energy[r.zone]<.12:return None
        dose=.1*energy[r.zone]*r.weight
        sig.append((r.zone,r.weight,dose))
        energy[r.zone]-=.08
    return tuple(sig)

def eligible(o,b):
    # Every candidate and all three comparator schedules must be admissible
    # and EXACTLY dose-matched prospectively. No artificial same-dose output
    # is constructed by rewriting route weights.
    sig=signature(o,b,o.clock)
    if sig is None:return (), 'clock_unavailable'
    if any(signature(o,b,s)!=sig for s in (o.repeat,o.sham)):
        return (), 'control_unmatched_or_ineligible'
    out=[]
    for r in o.routes:
        a=r.address
        if a==o.clock[0]:continue
        if a in o.clock:
            # Move an existing scheduled lane ahead; no add/remove.
            ls=list(o.clock);i=ls.index(a);ls[0],ls[i]=ls[i],ls[0];sched=tuple(ls)
        else:
            # Replacement of one slot with another ALREADY authorized lane;
            # source/lease and slot dose must remain exact.
            sched=(a,)+o.clock[1:]
        if sched in (o.clock,o.repeat,o.sham):continue
        if signature(o,b,sched)==sig:out.append(Candidate(a,sched))
    return tuple(out),('eligible' if out else 'no_distinct_matched_action')

def features(o,c):
    # ONLY physical diagnostic proxies, source/lease IDs are used solely
    # for route-authority validation and never become learned features.
    by=o.by;d=by[c.address].diagnostic
    clock=by[o.clock[0]].diagnostic
    sh=by[o.sham[0]].diagnostic
    rp=by[o.repeat[0]].diagnostic
    u=np.array([1/(1+x) for x in o.confidence])
    op=np.eye(len(ROLES))[by[c.address].role]
    # Coverage deliberately omitted from features and reward.
    contrast=np.array([d-clock,d-sh,d-rp])
    return np.r_[1.,u,d,clock,sh,rp,contrast,contrast*u[1],contrast*u[2],op,op*d]

@dataclass(frozen=True)
class Row:
    source:int
    query:int
    obs:Observation
    candidate:Candidate
    outcomes:tuple[float,float,float,float,float] # candidate, stop, clock, repeat, sham
    def target(self):
        a,b,c,d,e=self.outcomes
        # All control continuation work is same dose/slots; subtract cost
        # only for gain over stopping.
        return np.array([a-b-COST,a-c,a-d,a-e],dtype=float)

@dataclass(frozen=True)
class Model:
    w:np.ndarray
    sources:frozenset
    def predict(self,o,c):return features(o,c)@self.w

def distinct(*groups):
    seen=set()
    for g in groups:
        if seen&set(g):raise ValueError('source overlap')
        seen.update(g)

def fit(rows):
    if not rows:raise ValueError('empty FIT')
    ids=set()
    for r in rows:
        k=(r.source,r.query,r.candidate.address)
        if k in ids or r.obs.source!=r.source or len(r.outcomes)!=5 or any(not math.isfinite(x) or not 0<=x<=1.2 for x in r.outcomes):
            raise ValueError('bad paired utility receipt')
        ids.add(k)
    x=np.stack([features(r.obs,r.candidate) for r in rows])
    y=np.stack([r.target() for r in rows]);reg=np.eye(x.shape[1])*10;reg[0,0]=1e-8
    w=np.linalg.solve(x.T@x+reg,x.T@y)
    return Model(np.frombuffer(w.tobytes(),dtype=w.dtype).reshape(w.shape),frozenset(r.source for r in rows))

def bin_key(o,c):
    return (o.by[c.address].role,int(min(o.confidence)>=.8))

@dataclass(frozen=True)
class Risk:
    model:Model
    offsets:dict
    sources:frozenset
    def __post_init__(self):
        distinct(self.model.sources,self.sources)
        if any(len(v)!=4 or not all(math.isfinite(x) for x in v) for v in self.offsets.values()):raise ValueError('invalid calibration')
        object.__setattr__(self,'offsets',MappingProxyType({k:tuple(v) for k,v in self.offsets.items()}))
    def lower(self,o,c):
        k=bin_key(o,c)
        if k not in self.offsets:return None
        return self.model.predict(o,c)+np.asarray(self.offsets[k])

def risk_fit(m,rows):
    sources={r.source for r in rows};distinct(m.sources,sources)
    if len(sources)<2:raise ValueError('independent CAL-R')
    g=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));ids=set()
    for r in rows:
        k=(r.source,r.query,r.candidate.address)
        if k in ids:raise ValueError('duplicate CAL-R')
        ids.add(k);g[bin_key(r.obs,r.candidate)][r.source][r.query].append(r.target()-m.predict(r.obs,r.candidate))
    offsets={}
    for k,src in g.items():
        if set(src)!=sources:continue
        lower=[]
        for qs in src.values():
            a=np.stack([np.mean(v,axis=0) for v in qs.values()])
            if len(a)<20:break
            lower.append(a.mean(0)-1.0*a.std(0,ddof=1)/math.sqrt(len(a)))
        if len(lower)==len(sources):offsets[k]=np.min(np.stack(lower),axis=0)
    return Risk(m,offsets,frozenset(sources))

def choose(risk,o,b,price=0.,protect=1.0,force=False):
    if not math.isfinite(price) or price<0 or not math.isfinite(protect) or protect<0:raise ValueError('risk thresholds')
    candidates,reason=eligible(o,b)
    if not candidates:return None,reason
    if force:
        # Exact same ranking by calibrated lower estimate wherever available,
        # but fixed depth ignores stop/confidence. Fail-soft only for absent
        # calibration: raw learned means, not hidden targets.
        def rank(c):
            lo=risk.lower(o,c)
            return (lo is not None,float(np.min(lo if lo is not None else risk.model.predict(o,c))),-c.address)
        return max(candidates,key=rank),'forced_fixed_depth'
    if min(o.confidence)>=protect:return None,'protected_confidence'
    options=[]
    for c in candidates:
        lo=risk.lower(o,c)
        if lo is not None:options.append((float(np.min(lo)),c))
    if not options:return None,'no_calibration_proof'
    v,c=max(options,key=lambda x:(x[0],-x[1].address))
    if v<=price+.015*b.caution:return None,'no_incremental_benefit_proof'
    return c,'selected'

# Synthetic environment. Relevant route and token targets are PRIVATE
# evaluation state. The same noise is used in each matched-dose arm so
# causal contrasts isolate schedule effects in this fixture.
@dataclass(frozen=True)
class Case:
    source:int
    query:int
    simple:bool
    target:tuple[int,int]
    hidden_lane:int
    z:np.ndarray
    noise:np.ndarray
    o:Observation
    b:Resource

def make_case(source,q,shift='nominal'):
    rng=np.random.default_rng(source*100000+q)
    h=int(rng.integers(len(ROLES)));target=tuple(map(int,rng.integers(N,size=2)))
    simple=bool(rng.random()<.42)
    z=rng.normal(0,.60,(3,N))
    z[0,target[0]]+=3.1 if simple else 1.8
    z[1,target[1]]+=3.1 if simple else .8
    z[2,0]+=3.1 if simple else 1.0
    d=rng.normal(.22,.15,len(ROLES));d[h]+=.62
    order=tuple(map(int,rng.permutation(len(ROLES))))
    clock=order[:4];prefix=order[2:]+order[:1] # physical previous observed coverage
    repeat=(prefix[0],prefix[1],prefix[2],prefix[3])
    sham=clock[1:]+clock[:1]
    lease=source*100000+q;revision=1;epoch=0
    weight=float(rng.uniform(.25,.65))
    # Some queries contain authorized yet physically unmatched lanes; rank
    # candidates cannot force zones or relabel source/lease.
    if shift=='scramble':d=np.roll(d,2)
    if shift=='attenuate':d=.5+.3*(d-.5)
    routes=[]
    for i in range(len(ROLES)):
        bad=bool(i==order[-1] and rng.random()<.25)
        auth=not (i==order[-2] and rng.random()<.10)
        zone=1 if bad else 0
        w=weight*.7 if bad else weight
        routes.append(Route(i,i,zone,w,source,lease,revision,epoch,lease*10+i,auth,float(np.clip(d[i],0,1))))
    o=Observation(source,lease,revision,epoch,tuple(routes),tuple(prefix),clock,repeat,sham,
        tuple(map(float,np.sort(z,axis=1)[:,-1]-np.sort(z,axis=1)[:,-2])))
    e=float(rng.uniform(.45,.9))
    if shift=='low_energy':e*=.45
    if shift=='revoked':o=replace(o,revision=revision+1)
    b=Resource((e,.6),SLOTS,float(rng.uniform(0,1)))
    return Case(source,q,simple,target,h,z,rng.normal(0,.38,z.shape),o,b)

def quality(c,z):
    a=tuple(map(int,z[:2].argmax(1)));e=bool(z[2].argmax()==0)
    pref=0 if a[0]!=c.target[0] else (.5 if a[1]!=c.target[1] else 1.)
    full=a==c.target and e
    return float(full)+.2*pref,full

def apply(c,sched):
    if signature(c.o,c.b,sched) is None:raise ValueError('unauthorized continuation')
    y=c.z+c.noise
    # Earlier exact role evidence can interact with retained temporal state.
    # This intentionally synthetic temporal gain is NOT a native finding.
    # Ordinary clock may already provide exactly the needed role early.
    if not c.simple:
        strength=sum((1.,.32,.11,.04)[i] for i,a in enumerate(sched) if a==c.hidden_lane)
        # Repeated prior observation weakens marginal evidence, but does not
        # make mere novelty a correctness label.
        if c.hidden_lane in c.o.prefix:strength*=.82
        y=y.copy();y[0,c.target[0]]+=.35*strength
        y[1,c.target[1]]+=2.6*strength;y[2,0]+=1.7*strength
    return y

def rows(cases):
    out=[]
    for c in cases:
        candidates,_=eligible(c.o,c.b)
        if not candidates:continue
        base=quality(c,c.z)[0]
        controls=tuple(quality(c,apply(c,s))[0] for s in (c.o.clock,c.o.repeat,c.o.sham))
        for a in candidates:
            out.append(Row(c.source,c.query,c.o,a,(quality(c,apply(c,a.schedule))[0],base,*controls)))
    return out

def summarize(cases,actions,mode='candidate'):
    full=simple_total=simple_correct=prior_correct_simple_lost=prior_correct_simple=work=0;net=dose=0.
    for c,a in zip(cases,actions,strict=True):
        before,prior=quality(c,c.z)
        if a is None:
            v,ok=before,prior
        else:
            schedule=(a.schedule if mode=='candidate' else getattr(c.o,mode))
            v,ok=quality(c,apply(c,schedule));work+=SLOTS
            dose+=sum(x[2] for x in signature(c.o,c.b,schedule))
        full+=ok;simple_total+=c.simple;simple_correct+=c.simple and ok
        prior_correct_simple+=bool(c.simple and prior)
        prior_correct_simple_lost+=bool(c.simple and prior and not ok)
        net+=v-(COST if a is not None else 0.)
    return dict(n=len(cases),full=int(full),simple=[int(simple_correct),int(simple_total)],
                prior_correct_simple=int(prior_correct_simple),lost_prior_correct_simple=int(prior_correct_simple_lost),extra_slots=work,total_slots=len(cases)*SLOTS+work,extra_dose=float(dose),net=float(net))

def panel(risk,cases,price,protect,enabled=True):
    distinct(risk.model.sources,risk.sources,{c.source for c in cases})
    chosen=[];why=Counter()
    for c in cases:
        a,reason=choose(risk,c.o,c.b,price,protect) if enabled else (None,'cal_gate_disabled')
        chosen.append(a);why[reason]+=1
    k=sum(a is not None for a in chosen)
    # Strong fixed depth 2 with same controller, independently precommitted
    # case order; no target or hidden lane. Exact actual continuation count
    # if enough cases are physically eligible, otherwise retain refusal.
    fixed=[None]*len(cases)
    for i in np.random.default_rng(991).permutation(len(cases)):
        if sum(a is not None for a in fixed)>=k:break
        c=cases[i];a,_=choose(risk,c.o,c.b,force=True);fixed[i]=a
    p=dict(policy=summarize(cases,chosen),single=summarize(cases,[None]*len(cases)),
                paired_clock=summarize(cases,chosen,'clock'),paired_repeat=summarize(cases,chosen,'repeat'),
                paired_sham=summarize(cases,chosen,'sham'),matched_fixed=summarize(cases,fixed),reasons=dict(why))
    # Strict exact dose equality for each actual selected case's four paired
    # controls. Fixed policy uses different cases, so only slot count is
    # matched; report its measured total dose instead of pretending equality.
    p['paired_dose_exact']=all(p[k]['extra_dose']==p['policy']['extra_dose'] for k in ('paired_clock','paired_repeat','paired_sham'))
    coverage=Counter()
    for c,a in zip(cases,chosen):
        if a is None:continue
        coverage['same_coverage' if set(a.schedule)==set(c.o.clock) else 'different_coverage']+=1
        g=quality(c,apply(c,a.schedule))[0]-quality(c,apply(c,c.o.clock))[0]
        coverage['useful_vs_clock' if g>1e-8 else 'harm_vs_clock' if g<-1e-8 else 'no_quality_effect_vs_clock']+=1
    p['coverage_diagnostic']=dict(coverage)
    return p

def passed(p):
    a=p['policy']
    return (p['paired_dose_exact'] and a['lost_prior_correct_simple']==0 and a['extra_slots']==p['matched_fixed']['extra_slots']
            and all(a['full']>p[k]['full'] and a['net']>p[k]['net'] for k in ('paired_clock','paired_repeat','paired_sham','matched_fixed'))
            and a['full']>=p['single']['full'] and a['net']>p['single']['net'])

def calibrate(risk,groups):
    distinct(risk.model.sources,risk.sources,*({c.source for c in g} for g in groups))
    valid=[]
    for price in (0.,.025,.05,.1):
        for protect in (.5,.8,1.1,1.5,2.0):
            p=[panel(risk,g,price,protect) for g in groups]
            if all(passed(x) for x in p):
                valid.append((sum(x['policy']['net']-x['paired_clock']['net'] for x in p),price,protect))
    if not valid:return dict(enabled=False,price=None,protect=None,passing=0)
    _,price,protect=max(valid)
    return dict(enabled=True,price=price,protect=protect,passing=len(valid))

def sweep(worlds):
    out=[]
    for w in range(worlds):
        s=19100+20*w
        fitcases=[make_case(s+j,i) for j in (0,1) for i in range(160)]
        calr=[make_case(s+j,i) for j in (2,3) for i in range(128)]
        calp=[[make_case(s+j,i) for i in range(96)] for j in (4,5)]
        model=fit(rows(fitcases));risk=risk_fit(model,rows(calr));cal=calibrate(risk,calp)
        held={}
        for shift in ('nominal','scramble','attenuate','low_energy','revoked'):
            groups=[[make_case(s+j,i,shift) for i in range(96)] for j in (6,7)]
            distinct(model.sources,risk.sources,*({c.source for c in g} for g in calp+groups))
            # CAL-disabled fallback is single. Diagnostic unrestricted variant
            # is labelled separately and may fail, never offered as enabled.
            p=[panel(risk,g,cal['price'] if cal['enabled'] else .05,
                cal['protect'] if cal['enabled'] else 1.,cal['enabled']) for g in groups]
            diagnostic=[panel(risk,g,cal['price'] if cal['enabled'] else .05,
                cal['protect'] if cal['enabled'] else 1.) for g in groups]
            held[shift]=dict(cal_policy=p,diagnostic=diagnostic,strict_pass=bool(cal['enabled'] and all(passed(x) for x in p)))
        out.append(dict(world=w,cal=cal,risk_buckets=len(risk.offsets),held=held,
                        native_policy_admitted=False))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worlds',type=int,default=8);a=p.parse_args()
    print(json.dumps(sweep(a.worlds),indent=2,allow_nan=False))
