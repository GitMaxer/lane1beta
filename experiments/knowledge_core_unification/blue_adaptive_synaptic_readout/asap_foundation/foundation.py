"""Conservative fitted continuation-value controller (detached, no native ticks).

A decision accepts only observed margins, lane diagnostics, and capability/
budget state. Outcome labels occur solely in offline FIT/CAL/HELD evaluators.
One step is an abstract unit. Chemistry is a feasibility/risk gate, never a
feature of the utility model and never a reward.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from types import MappingProxyType
import argparse,json,math
import numpy as np

OPS=("hkb","attractor","role","trajectory","ca3","fact")
COST=.035
MAX_DEPTH=3
NCLASS=7

@dataclass(frozen=True)
class Candidate:
    address:int
    operation:int
    zone:int
    novelty:float
    resonance:float
    conflict:float
    authorized:bool
    def __post_init__(self):
        if (type(self.address) is not int or not 0<=self.address<2*len(OPS)
                or type(self.operation) is not int or not 0<=self.operation<len(OPS)
                or type(self.zone) is not int or self.zone not in (0,1)
                or type(self.authorized) is not bool
                or any(not math.isfinite(x) or not 0<=x<=1 for x in (self.novelty,self.resonance,self.conflict))):
            raise ValueError("invalid candidate")

@dataclass(frozen=True)
class Observation:
    margins:tuple[float,float,float]
    candidates:tuple[Candidate,...]
    used:tuple[int,...]
    def __post_init__(self):
        if (type(self.margins) is not tuple or type(self.candidates) is not tuple or type(self.used) is not tuple
                or len(self.margins)!=3 or any(not math.isfinite(x) or x<0 for x in self.margins)
                or len(self.used)>MAX_DEPTH-1 or len(set(self.used))!=len(self.used)
                or any(not isinstance(c,Candidate) for c in self.candidates)
                or any(type(a) is not int or a not in {c.address for c in self.candidates} for a in self.used)
                or len(set(c.address for c in self.candidates))!=len(self.candidates)):
            raise ValueError("invalid observation")

@dataclass(frozen=True)
class Budget:
    remaining:int
    energy:tuple[float,float]
    caution:float
    def __post_init__(self):
        if (type(self.remaining) is not int or not 0<=self.remaining<=MAX_DEPTH-1
                or type(self.energy) is not tuple or len(self.energy)!=2 or any(not math.isfinite(x) or not 0<=x<=1 for x in self.energy)
                or not math.isfinite(self.caution) or not 0<=self.caution<=1):
            raise ValueError("invalid budget")
    def admitted(self,c,used):
        return bool(self.remaining>0 and c.authorized and c.address not in used and self.energy[c.zone]>=.18)
    def spend(self,c,used):
        if not self.admitted(c,used):raise ValueError("unauthorized expenditure")
        e=list(self.energy);e[c.zone]=max(0.,e[c.zone]-.18)
        return Budget(self.remaining-1,tuple(e),self.caution)

@dataclass(frozen=True)
class Receipt:
    source:int
    query:int
    parent:tuple[int,...]
    observation:Observation
    candidate:Candidate
    before:float
    after:float
    work:int=1
    def validate(self):
        if (self.parent!=self.observation.used or self.work!=1 or self.candidate not in self.observation.candidates
                or not self.candidate.authorized or self.candidate.address in self.parent
                or not all(math.isfinite(x) and 0<=x<=1.2 for x in (self.before,self.after))):
            raise ValueError("invalid paired receipt")
    @property
    def net(self):return self.after-self.before-COST*self.work

def distinct(*groups):
    seen=set()
    for g in groups:
        if seen&set(g):raise ValueError("source leak")
        seen.update(g)

def confidence(o):
    return min(o.margins[1:])

def feature(o,c):
    # No target, hidden class, source ID, chemistry, energy, or score label.
    if type(o) is not Observation or type(c) is not Candidate:raise ValueError("synthetic utility schema required")
    u=np.array([1/(1+x) for x in o.margins])
    d=np.array([c.novelty,c.resonance,c.conflict])
    op=np.eye(len(OPS))[c.operation]
    return np.r_[1.,u,d,d*u[1],d*u[2],len(o.used),op,op*c.conflict,op*c.resonance]

@dataclass(frozen=True)
class Value:
    coefficients:tuple[np.ndarray,...]
    sources:frozenset
    def prediction(self,o,c):
        return float(feature(o,c)@self.coefficients[len(o.used)])

def fit(rows):
    by=defaultdict(list); seen=set()
    for r in rows:
        r.validate();key=(r.source,r.query,r.parent,r.candidate.address)
        if key in seen:raise ValueError("duplicate receipt")
        seen.add(key);by[len(r.parent)].append(r)
    if set(by)!={0,1}:raise ValueError("FIT needs both continuation depths")
    ws=[]
    for k in (0,1):
        x=np.stack([feature(r.observation,r.candidate) for r in by[k]])
        y=np.array([r.net for r in by[k]])
        reg=np.eye(x.shape[1])*10.;reg[0,0]=1e-8
        w=np.linalg.solve(x.T@x+reg,x.T@y);ws.append(np.frombuffer(w.tobytes(),dtype=w.dtype))
    return Value(tuple(ws),frozenset(r.source for t in by.values() for r in t))

def bucket(o):
    # Fixed observed-risk partition (no held target or complexity label).
    return int(confidence(o)>=.8)

@dataclass(frozen=True)
class Risk:
    value:Value
    corrections:dict
    calibration_sources:frozenset
    def __post_init__(self):
        distinct(self.value.sources,self.calibration_sources)
        if any(not math.isfinite(x) for x in self.corrections.values()):raise ValueError("invalid calibration")
        object.__setattr__(self,"corrections",MappingProxyType(dict(self.corrections)))
    def lower(self,o,c):
        k=(len(o.used),c.operation,bucket(o))
        if k not in self.corrections:return -math.inf
        return self.value.prediction(o,c)+self.corrections[k]

def fit_risk(value,rows):
    # Source-level conservative residual estimates. Worst lower estimate
    # across CAL-R sources, no individual-query residual borrowed at inference.
    # This is not a finite-sample confidence guarantee under domain shift.
    grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));seen=set()
    for r in rows:
        r.validate();identity=(r.source,r.query,r.parent,r.candidate.address)
        if identity in seen:raise ValueError("duplicate CAL receipt")
        seen.add(identity)
        k=(len(r.parent),r.candidate.operation,bucket(r.observation))
        # Cluster dependent candidate/depth branches by ORIGINAL QUERY.
        grouped[k][r.source][r.query].append(r.net-value.prediction(r.observation,r.candidate))
    sources={r.source for r in rows}
    distinct(sources,value.sources)
    if len(sources)<2:raise ValueError("independent risk sources required")
    corr={}
    for k,g in grouped.items():
        if set(g)!=sources:continue
        means=[]
        for queries in g.values():
            a=np.array([np.mean(x) for x in queries.values()])
            if len(a)<20:break
            means.append(float(a.mean()-1.28*a.std(ddof=1)/math.sqrt(len(a))))
        if len(means)==len(sources):corr[k]=min(means)
    return Risk(value,corr,frozenset(sources))

def choose(risk,o,b,price=0.,fixed=False):
    """Fixed policy uses same utility predictor and eligible candidates;
    adaptive uses calibrated expected-value lower bound and stopping.
    Returns address or None, never a target or vocabulary prediction.
    """
    if not math.isfinite(price) or price<0:raise ValueError("price")
    eligible=[c for c in o.candidates if b.admitted(c,o.used)]
    if not eligible:return None
    if fixed:
        return max(eligible,key=lambda c:(risk.value.prediction(o,c),-c.address))
    scores=[(risk.lower(o,c),-c.address,c) for c in eligible]
    low,_,c=max(scores,key=lambda x:(x[0],x[1]))
    # Chemistry raises a risk floor but does not estimate truth.
    return c if low>price+.025*b.caution else None

# Detached simulation: target and relevant lane are PRIVATE environment state.
# Candidate observations intentionally contain noisy physical proxies correlated
# with *some* utility, not an oracle label. Evaluation targets never enter
# Observation, Candidate, Budget, choose(), or feature().
@dataclass(frozen=True)
class Case:
    source:int
    query:int
    simple:bool
    target:tuple[int,int]
    hidden_lane:int
    initial:np.ndarray
    candidates:tuple[Candidate,...]
    budget:Budget
    noise:np.ndarray

def case(source,query,shift='nominal'):
    rng=np.random.default_rng(source*100000+query)
    hidden=int(rng.integers(12));target=tuple(map(int,rng.integers(NCLASS,size=2)))
    simple=bool(rng.random()<.42)
    z=rng.normal(0,.65,(3,NCLASS))
    z[0,target[0]]+=3.0 if simple else 2.0
    z[1,target[1]]+=3.0 if simple else .75
    z[2,0]+=3.0 if simple else 1.0
    di=rng.normal(.28,.18,12);di[hidden]+=.52
    re=rng.normal(.45,.22,12);re[hidden]+=.38
    no=rng.uniform(.25,.95,12)
    if shift=='scramble':
        di=np.roll(di,5);re=np.roll(re,5)
    elif shift=='attenuate':
        di=.5+.4*(di-.5);re=.5+.4*(re-.5)
    c=tuple(Candidate(i,i//2,i%2,float(np.clip(no[i],0,1)),float(np.clip(re[i],0,1)),
                            float(np.clip(di[i],0,1)),bool(rng.random()>.13)) for i in range(12))
    e=tuple(map(float,rng.uniform(.22,.85,2)))
    if shift=='low_energy':e=tuple(float(x*.43) for x in e)
    b=Budget(2,e,float(rng.uniform(0,1)))
    # Common counterfactual seed draws retained across policies.
    noise=rng.normal(0,.48,(2,12,3,NCLASS))
    return Case(source,query,simple,target,hidden,z,c,b,noise)

def observe(c,z,used):
    s=np.sort(z,axis=1)
    return Observation(tuple(map(float,s[:,-1]-s[:,-2])),c.candidates,tuple(used))

def quality(c,z):
    a=tuple(map(int,z[:2].argmax(1)));e=bool(z[2].argmax()==0)
    prefix=0 if a[0]!=c.target[0] else (1 if a[1]==c.target[1] else .5)
    return float(a==c.target and e)+.2*prefix,bool(a==c.target and e),e

def advance(c,z,action,used):
    # Measured usefulness is outcome, not lane count. Relevant lane is only a
    # simulator mechanism; not all authorized lanes aid the response.
    d=c.noise[len(used),action.address].copy()
    if action.address==c.hidden_lane and not c.simple:
        d[0,c.target[0]]+=.40;d[1,c.target[1]]+=2.05;d[2,0]+=1.45
    elif action.operation==c.hidden_lane//2 and not c.simple:
        d[1,c.target[1]]+=.45;d[2,0]+=.22
    return z+d

def receipts(cases):
    out=[]
    for c in cases:
        o=observe(c,c.initial,())
        for a in c.candidates:
            if not c.budget.admitted(a,()):continue
            z=advance(c,c.initial,a,());b=c.budget.spend(a,())
            out.append(Receipt(c.source,c.query,(),o,a,quality(c,c.initial)[0],quality(c,z)[0]))
            o2=observe(c,z,(a.address,))
            for d in c.candidates:
                if not b.admitted(d,(a.address,)):continue
                out.append(Receipt(c.source,c.query,(a.address,),o2,d,quality(c,z)[0],
                    quality(c,advance(c,z,d,(a.address,)))[0]))
    return out

def evaluate(risk,cases,mode,price=0.,cap=None):
    if mode not in ('adaptive','single','fixed2','fixed3','matched_fixed','matched_random'):raise ValueError("mode")
    distinct({c.source for c in cases},risk.value.sources,risk.calibration_sources)
    if cap is not None and (type(cap) is not int or not 0<=cap<=len(cases)):raise ValueError('invalid cohort cap')
    # Strong matched comparator independent of target: precommitted random
    # query order, fixed depth 2 (one extra). No retrospective choice of
    # profitable cases. The adaptive cap is <= one extra on average;
    # every case's own continuation runs to completion before another starts.
    rng=np.random.default_rng(55021); order=list(rng.permutation(len(cases)))
    states=[(c.initial.copy(),(),c.budget) for c in cases]
    remaining=(len(cases) if cap is None else int(cap)) if mode in ('adaptive','matched_fixed','matched_random') else 2*len(cases)
    if mode=='single':remaining=0
    for i in (range(len(cases)) if mode=='adaptive' else order):
        c=cases[i];z,h,b=states[i]
        depth_limit=1 if mode in ('matched_fixed','matched_random','fixed2') else 2
        for stage in range(depth_limit):
            if remaining<=0:break
            o=observe(c,z,h)
            if mode=='matched_random':
                allowed=[a for a in c.candidates if b.admitted(a,h)]
                a=allowed[int(rng.integers(len(allowed)))] if allowed else None
            else:a=choose(risk,o,b,price,fixed=(mode!='adaptive'))
            if a is None:break
            z=advance(c,z,a,h);h=h+(a.address,);b=b.spend(a,h[:-1]);remaining-=1
        states[i]=(z,h,b)
    result=[]
    for c,(z,h,b) in zip(cases,states):
        q,complete,eos=quality(c,z)
        result.append(dict(source=c.source,query=c.query,simple=c.simple,complete=complete,
                           eos=eos,quality=q,extra=len(h),net=q-COST*len(h),chosen=list(h)))
    return result

def stats(rows):
    return dict(n=len(rows),full=sum(x['complete'] for x in rows),eos=sum(x['eos'] for x in rows),
                simple=[sum(x['complete'] and x['simple'] for x in rows),sum(x['simple'] for x in rows)],
                complex=[sum(x['complete'] and not x['simple'] for x in rows),sum(not x['simple'] for x in rows)],
                extra=sum(x['extra'] for x in rows),work=len(rows)+sum(x['extra'] for x in rows),
                net=sum(x['net'] for x in rows),depth=[sum(x['extra']==i for x in rows) for i in range(3)])

def panel(risk,cases,price):
    a=stats(evaluate(risk,cases,'adaptive',price));cap=a['extra']
    return dict(adaptive=a,single=stats(evaluate(risk,cases,'single')),
                matched_fixed=stats(evaluate(risk,cases,'matched_fixed',cap=cap)),
                matched_random=stats(evaluate(risk,cases,'matched_random',cap=cap)),
                fixed2=stats(evaluate(risk,cases,'fixed2')),
                fixed3=stats(evaluate(risk,cases,'fixed3')))

def gate(risk,groups):
    # Calibration threshold may use offline evaluator labels. Require both
    # held-out CAL-P sources independently preserve simple answers and
    # beat same predicted-utility fixed-depth allocation.
    distinct(risk.value.sources,risk.calibration_sources,*({c.source for c in g} for g in groups))
    if len(groups)<2:raise ValueError("independent policy CAL groups required")
    passing=[]
    for price in (0.,.025,.05,.1,.15,.25):
        rows=[panel(risk,g,price) for g in groups]
        if all(r['adaptive']['extra']==r['matched_fixed']['extra'] and
               r['adaptive']['simple'][0]>=r['single']['simple'][0] and
               r['adaptive']['full']>r['matched_fixed']['full'] and
               r['adaptive']['net']>r['matched_fixed']['net'] for r in rows):
            passing.append((sum(r['adaptive']['net']-r['matched_fixed']['net'] for r in rows),price))
    if not passing:return dict(enabled=False,price=None,passing=0)
    return dict(enabled=True,price=max(passing)[1],passing=len(passing))

def sweep(worlds=8):
    result=[]
    for w in range(worlds):
        s=18700+20*w
        ft=[case(s+j,i) for j in (0,1) for i in range(80)]
        cr=[case(s+j,i) for j in (2,3) for i in range(64)]
        cp=[[case(s+j,i) for i in range(80)] for j in (4,5)]
        held={h:[case(s+j,i,h) for j in (6,7) for i in range(96)] for h in ('nominal','scramble','attenuate','low_energy')}
        distinct({c.source for c in ft},{c.source for c in cr},
                 {c.source for g in cp for c in g},{c.source for c in held['nominal']})
        v=fit(receipts(ft));r=fit_risk(v,receipts(cr));g=gate(r,cp)
        h={k:panel(r,cs,g['price'] if g['enabled'] else .1) for k,cs in held.items()}
        for p in h.values():
            p['cal_policy']=p['adaptive'] if g['enabled'] else p['single']
            p['cal_matched_fixed']=p['matched_fixed'] if g['enabled'] else p['single']
            p['cal_matched_random']=p['matched_random'] if g['enabled'] else p['single']
        result.append(dict(world=w,gate=g,calibration_buckets=len(r.corrections),held=h))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worlds',type=int,default=8);a=p.parse_args()
    print(json.dumps(sweep(a.worlds),indent=2,allow_nan=False))
