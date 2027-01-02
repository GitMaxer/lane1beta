#!/usr/bin/env python3
"""GOA detached operator lab: exact scored-probe envelopes, fit/held worlds.

No native organism, no external dataset or credential. Python 3.10+ and NumPy.
Each evaluated action consumes its allocated number of edge/candidate/empty-index
probes. Actual dense scores, graph index operations, and latency are recorded
separately. Equal probe counts do NOT establish equal compute time or energy.
"""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, math, time
from pathlib import Path
from typing import Optional
import numpy as np


MODES = ("geo", "path", "refine")
BUDGETS = (8, 16, 24)
ACTIONS = tuple((m,b) for b in BUDGETS for m in MODES)
PRI = 3
ROLES = 9
CTX = 4
TWO_PI = 2*np.pi


@dataclasses.dataclass(frozen=True)
class Fact:
    source: int
    context: int
    subject: int
    role: int
    obj: int
    verified: bool


@dataclasses.dataclass(frozen=True)
class Query:
    start: int
    context: int
    roles: tuple[int,...]


@dataclasses.dataclass
class Work:
    probes: int=0
    dots: int=0
    edge_reads: int=0
    empty_reads: int=0
    geo_reads: int=0
    index_lookups: int=0
    elapsed_ns: int=0


@dataclasses.dataclass
class Result:
    answer: Optional[int]
    kind: str
    certificate: tuple[tuple[int,...], ...]
    refusal: str
    work: Work
    correct: bool=False
    verified_valid: bool=False
    utility: float=0.0


def circular_error(a,b,size):
    return (np.asarray(a)-np.asarray(b)+size/2)%size-size/2


class World:
    """Immutable observed fact store separate from hidden synthetic truth."""
    def __init__(self, seed:int, side:int=20, dim:int=64, drift:bool=False):
        if dim<4 or dim%2 or side<6:
            raise ValueError("side >= 6 and even dim >= 4")
        self.seed=seed; self.side=side; self.n=side*side; self.dim=dim; self.drift=drift
        rng=np.random.default_rng(seed)
        x=np.arange(self.n)
        self.coords=np.stack([x//side,x%side],axis=-1).astype(float)
        # Axes with harmonics; all operators use the same accessible embeddings.
        self.freq=np.concatenate([np.eye(2),rng.integers(-3,4,size=(dim//2-2,2))])
        self.freq[np.all(self.freq==0,axis=1),0]=1
        self.embedding=self.embed(self.coords)
        self.calibration=rng.permutation(self.n)[:max(12,self.n//4)]
        self.noncal=np.setdiff1d(x,self.calibration)
        self.gold=np.empty((CTX,ROLES,self.n),dtype=np.int32)
        self.observed={}
        self.source={}
        # Context-specific evidence availability and relation distortion.
        # Drift changes underlying statistical relationships, not just seed.
        settings=np.array([[.91,.37,.025,.02,.7], [.28,.94,.045,.02,1.3],
                           [.35,.44,.01,.015,.6], [.60,.60,.24,.055,2.2]])
        if drift:
            settings=np.array([[.42,.81,.19,.04,2.0], [.76,.35,.30,.05,.6],
                               [.27,.58,.06,.035,1.5], [.49,.70,.38,.08,2.4]])
        self.settings=settings
        self.source_corruption=np.array([.003,.005,.003,.008] if not drift else [.012,.022,.028,.04])
        sid=0
        for c in range(CTX):
            direct,primitive,jitter,conflict,fanout=settings[c]
            for p in range(PRI):
                for sub in (PRI+2*p,PRI+2*p+1):
                    delta=rng.integers(-max(2,side//4), max(2,side//4)+1,size=2)
                    shifted=(self.coords.astype(int)+delta)%side
                    perm=(shifted[:,0]*side+shifted[:,1]).astype(np.int32)
                    swaps=rng.permutation(self.n)[:2*int(self.n*jitter/2)]
                    if len(swaps):
                        a,b=swaps[::2],swaps[1::2]
                        perm[a],perm[b]=perm[b].copy(),perm[a].copy()
                    self.gold[c,sub]=perm
                self.gold[c,p]=self.gold[c,PRI+2*p+1,self.gold[c,PRI+2*p]]
            for r in range(ROLES):
                avail=direct if r<PRI else primitive
                for s in range(self.n):
                    t=int(self.gold[c,r,s]); rec=[]
                    if rng.random()<avail:
                        if rng.random()<self.source_corruption[c]:
                            other=int(rng.integers(self.n-1)); other+=int(other>=t)
                            rec.append((other,True))
                        else:
                            rec.append((t,True))
                        if rng.random()<conflict:
                            existing=rec[0][0]
                            other=int(rng.integers(self.n-1)); other+=int(other>=existing)
                            rec.append((other,True))
                    for _ in range(min(7,rng.poisson(fanout))):
                        other=int(rng.integers(self.n-1)); other+=int(other>=t)
                        if all(other!=k for k,_ in rec):
                            rec.append((other,False))
                    rng.shuffle(rec)
                    facts=[]
                    for obj,v in rec:
                        f=Fact(sid,c,s,r,obj,v)
                        facts.append(f); self.source[sid]=f; sid+=1
                    self.observed[c,s,r]=tuple(facts)
        # Fixed split calibration. Only unique verified direct facts are fitted,
        # not query answers, hidden gold maps, or the evaluated policy outcomes.
        self.offset=np.zeros((CTX,ROLES,2),dtype=float)
        self.coverage=np.zeros((CTX,ROLES),dtype=float)
        self.coherence=np.zeros((CTX,ROLES),dtype=float)
        self.fanout=np.zeros((CTX,ROLES),dtype=float)
        for c in range(CTX):
            for r in range(ROLES):
                delta=[]; fan=[]
                for s in self.calibration:
                    rr=self.observed[c,int(s),r]
                    true=[f for f in rr if f.verified]
                    fan.append(len(rr))
                    if len(true)==1:
                        delta.append(self.coords[true[0].obj]-self.coords[s])
                self.coverage[c,r]=len(delta)/len(self.calibration)
                self.fanout[c,r]=np.mean(fan)
                if delta:
                    z=np.mean(np.exp(1j*TWO_PI*np.array(delta)/side),axis=0)
                    self.offset[c,r]=np.angle(z)*side/TWO_PI
                    self.coherence[c,r]=np.mean(np.abs(z))
        # Same global geometry retrieval index offsets for all queries/worlds.
        d=range(-(side//2),(side+1)//2)
        self.grid_offsets=sorted(((i,j) for i in d for j in d),
                                 key=lambda v:(v[0]*v[0]+v[1]*v[1],v[0],v[1]))

    def embed(self,coord):
        z=TWO_PI*np.asarray(coord)@self.freq.T/self.side
        return np.concatenate([np.cos(z),np.sin(z)],axis=-1)/np.sqrt(self.dim//2)

    def truth(self,q):
        node=q.start
        for r in q.roles:
            node=int(self.gold[q.context,r,node])
        return node

    def queries(self,count:int)->list[Query]:
        rng=np.random.default_rng(self.seed+100_000_003)
        out=[]
        for i in range(count):
            c=i%CTX
            depth=1+int(rng.integers(4))
            start=int(rng.choice(self.noncal))
            roles=tuple(map(int,rng.integers(PRI,size=depth)))
            out.append(Query(start,c,roles))
        # Order independent of policy. Balance contexts in every panel.
        return [out[int(i)] for i in rng.permutation(count)]

    def prediction(self,q):
        c=q.context
        # Compose the independently fitted geometry. Unknown components yield
        # zero fitted offset and low coherence, visible to all policy selectors.
        ds=[]
        for r in q.roles:
            a,b=PRI+2*r,PRI+2*r+1
            if (self.coverage[c,r]*self.coherence[c,r] >=
                self.coverage[c,a]*self.coverage[c,b]*self.coherence[c,a]*self.coherence[c,b]):
                ds.append(self.offset[c,r])
            else:
                ds.append(self.offset[c,a]+self.offset[c,b])
        return (self.coords[q.start]+np.sum(ds,axis=0))%self.side

    def features(self,q):
        c=q.context
        rr=np.array(q.roles)
        aa=PRI+2*rr; bb=aa+1
        cov=self.coverage[c,rr]
        comp=self.coverage[c,aa]*self.coverage[c,bb]
        # Fit-only information: no observed target or outcome, no hidden truth.
        depth=len(rr)
        return np.array([1.,depth/4, float(np.mean(cov)),float(np.prod(cov)),
                         float(np.mean(comp)),float(np.prod(comp)),
                         float(np.mean(self.coherence[c,rr])),
                         float(np.mean(self.coherence[c,aa]*self.coherence[c,bb])),
                         float(np.mean(self.fanout[c,rr])/8),
                         float(np.mean(self.fanout[c,aa]+self.fanout[c,bb])/16),
                         float(np.prod(np.maximum(cov,comp))),
                         depth/4*float(np.mean(comp)),depth/4*float(np.mean(cov))])

    def certificate_check(self,q,answer,cert):
        """Independent provenance and role-law check using observed facts."""
        if len(cert)!=len(q.roles):
            return False
        node=q.start
        for r,chain in zip(q.roles,cert):
            if len(chain)==1:
                roles=(r,)
            elif len(chain)==2:
                roles=(PRI+2*r, PRI+2*r+1)
            else:
                return False
            for rr,sid in zip(roles,chain):
                f=self.source.get(sid)
                if f is None or not f.verified or (f.context,f.subject,f.role)!=(q.context,node,rr):
                    return False
                # A functional assertion must not use a conflicting direct
                # observation for this role/subject/context.
                vv={u.obj for u in self.observed[q.context,node,rr] if u.verified}
                if vv!={f.obj}:
                    return False
                node=f.obj
        return node==answer


class Meter:
    def __init__(self,w,q,b):
        self.w=w;self.q=q;self.b=b;self.work=Work()
        self.pred=w.prediction(q)
        self.vector=w.embed(self.pred)
        self.geo_best=(-np.inf,None)
        self.geo_iter=iter(w.grid_offsets)
        self.center=np.rint(self.pred).astype(int)%w.side

    @property
    def remaining(self):return self.b-self.work.probes

    def score(self,node,kind):
        if self.remaining<=0:raise RuntimeError('budget exhausted')
        self.work.probes+=1
        if kind=="empty":
            self.work.empty_reads+=1
            return -np.inf
        val=float(self.w.embedding[node]@self.vector)
        self.work.dots+=1
        if kind=="edge":self.work.edge_reads+=1
        else:self.work.geo_reads+=1
        return val

    def inspect(self,s,r):
        if self.remaining<=0:return None,(),"budget"
        self.work.index_lookups+=1
        records=self.w.observed[self.q.context,s,r]
        if not records:
            self.score(s,"empty")
            return None,(),"missing"
        verified={}
        for f in records:
            if self.remaining<=0:return None,(),"budget"
            self.score(f.obj,"edge")
            if f.verified:verified[f.obj]=f.source
        if len(verified)>1:return None,(),"conflict"
        if not verified:return None,(),"missing"
        obj,sid=next(iter(verified.items()))
        return obj,(sid,),"ok"

    def geometry(self):
        while self.remaining:
            i,j=next(self.geo_iter)
            x=(int(self.center[0])+i)%self.w.side
            y=(int(self.center[1])+j)%self.w.side
            obj=x*self.w.side+y
            v=self.score(obj,"geo")
            if v>self.geo_best[0]:
                self.geo_best=(v,obj)
        return self.geo_best[1]


def execute(w,q,mode,budget):
    if mode not in MODES or budget<=0 or budget>w.n:
        raise ValueError("unsupported mode/budget")
    t=time.perf_counter_ns()
    meter=Meter(w,q,budget)
    node=q.start; cert=[]; ref=""
    if mode!="geo":
        for r in q.roles:
            obj,cc,state=meter.inspect(node,r)
            if state=="missing" and mode=="refine":
                a,b=PRI+2*r,PRI+2*r+1
                mid,c1,s1=meter.inspect(node,a)
                if s1=="ok":
                    obj,c2,s2=meter.inspect(mid,b)
                    cc=c1+c2;state=s2
                else:
                    obj=None;cc=();state=s1
            if state!="ok":
                ref=state;break
            cert.append(cc);node=obj
    # Fixed allocation: continue geometric candidate search using unused slots.
    # This common fallback is meaningful when graph proof is incomplete;
    # after verified proof it is optional exploration, not required work.
    # We explicitly report proof cost before this matched envelope continuation.
    productive=meter.work.probes
    geo=meter.geometry()
    if mode!="geo" and len(cert)==len(q.roles):
        answer=node;kind="proof"
    elif ref=="conflict":answer=None;kind="abstain"
    elif geo is not None:answer=geo;kind="hypothesis"
    else:answer=None;kind="abstain"
    meter.work.elapsed_ns=time.perf_counter_ns()-t
    result=Result(answer,kind,tuple(cert),ref,meter.work)
    truth=w.truth(q)
    result.correct=answer==truth
    result.verified_valid=kind=="proof" and w.certificate_check(q,answer,tuple(cert))
    # No proof-by-proximity. Hypotheses get lower utility, false proof heavily
    # penalized. Sensitivity to these values is retained in aggregate counts.
    if kind=="proof":result.utility=1. if result.correct and result.verified_valid else -2.
    elif kind=="hypothesis":result.utility=.4 if result.correct else -.5
    else:result.utility=0.
    # Earliest graph termination probe count; not meaningful as a standalone
    # cost for geometry, which uses full search.
    result.graph_prefix_probes=productive
    result.productive_probes=productive if kind=="proof" or ref=="conflict" else budget
    return result


def collect(seeds,side,dim,qcount,drift=False):
    panels=[]
    for seed in seeds:
        w=World(seed,side,dim,drift)
        qs=w.queries(qcount)
        x=np.stack([w.features(q) for q in qs])
        results=[[execute(w,q,m,b) for m,b in ACTIONS] for q in qs]
        utility=np.array([[a.utility for a in row] for row in results])
        panels.append({"seed":seed,"drift":drift,"queries":qs,"features":x,
                       "results":results,"utility":utility})
    return panels


def model_fit(panels,ridge=1.0):
    x=np.concatenate([v["features"] for v in panels])
    y=np.concatenate([v["utility"] for v in panels])
    penalty=ridge*np.eye(x.shape[1]);penalty[0,0]=1e-8
    return np.linalg.solve(x.T@x+penalty,x.T@y)


def action_ix(mode,budget):
    return ACTIONS.index((mode,budget))


def budget_policy(scores,lam,base=16):
    out=[];credit=0
    n=len(scores)
    for i,score in enumerate(scores):
        remaining=n-i-1
        feasible=[a for a,(_,b) in enumerate(ACTIONS)
                  if 0<=credit+base-b<=8*remaining]
        # At each step, the token bucket has only past saved budget.
        # Equal total reserved budget forced at the terminal query.
        chosen=max(feasible,key=lambda a: (score[a]-lam*(ACTIONS[a][1]-base),-a))
        out.append(chosen);credit+=base-ACTIONS[chosen][1]
    assert credit==0
    return np.array(out,dtype=int)


def summarize(p,choice):
    rr=[row[int(a)] for row,a in zip(p["results"],choice)]
    n=len(rr)
    counts={}
    def add(k,v):counts[k]=counts.get(k,0)+v
    for r,a,q in zip(rr,choice,p['queries']):
        mode,b=ACTIONS[int(a)]
        add(f"action_{mode}_{b}",1)
        add("correct",int(r.correct))
        add(f"kind_{r.kind}",1)
        add("verified_correct",int(r.kind=="proof" and r.verified_valid and r.correct))
        add("false_proof",int(r.kind=="proof" and (not r.verified_valid or not r.correct)))
        add("correct_hypothesis",int(r.kind=="hypothesis" and r.correct))
        add("wrong_hypothesis",int(r.kind=="hypothesis" and not r.correct))
        add("conflict_abstention",int(r.kind=="abstain" and r.refusal=="conflict"))
        add("utility",r.utility)
        group='simple' if len(q.roles)==1 else 'complex'
        add(f'{group}_queries',1);add(f'{group}_utility',r.utility)
        add(f'{group}_correct',int(r.correct))
        add(f'{group}_proof',int(r.kind=='proof' and r.verified_valid and r.correct))
        add('certificate_valid',int(r.verified_valid))
        add("allocated_probes",b)
        add("graph_prefix_probes",r.graph_prefix_probes)
        add("productive_probes",r.productive_probes)
        for k,v in dataclasses.asdict(r.work).items():add(k,v)
    assert counts["allocated_probes"]==counts["probes"]
    counts["queries"]=n
    counts["mean_utility"]=counts["utility"]/n
    counts["accuracy"]=counts["correct"]/n
    return counts


def fit_controls(panels):
    fit=np.concatenate([p["utility"] for p in panels])
    fixed={}
    for b in BUDGETS:
        aa=[action_ix(m,b) for m in MODES]
        fixed[b]=int(max(aa,key=lambda i:fit[:,i].mean()))
    x=np.concatenate([p["features"] for p in panels])
    depth={}
    aa=[action_ix(m,16) for m in MODES]
    for d in range(1,5):
        sel=np.isclose(x[:,1],d/4)
        depth[d]=int(max(aa,key=lambda i:fit[sel,i].mean()))
    return fixed,depth


def eval_policies(panels,fit,model,lam,shuffle_repeats=8):
    fixed,depth=fit_controls(fit)
    out={}
    for p in panels:
        x=p["features"];n=len(x);score=x@model
        aa=np.array([action_ix(m,16) for m in MODES])
        adaptive=aa[np.argmax(score[:,aa],axis=1)]
        dynamic=budget_policy(score,lam)
        restricted=np.full_like(score,-1e9)
        for b in BUDGETS:restricted[:,fixed[b]]=score[:,fixed[b]]
        depth_only=budget_policy(restricted,lam)
        rng=np.random.default_rng(p["seed"]+400_000_037)
        stat_mix=np.array([fixed[8]]*(n//2)+[fixed[24]]*(n//2)+[fixed[16]]*(n%2))
        rng.shuffle(stat_mix)
        plans={f"fixed_{m}":np.repeat(action_ix(m,16),n) for m in MODES}
        plans.update({"fit_best_fixed":np.repeat(fixed[16],n),
                      "depth_fixed_control":np.array([depth[len(q.roles)] for q in p["queries"]]),
                      "adaptive_fixed_budget":adaptive,
                      "adaptive_budget":dynamic,
                      "adaptive_depth_only":depth_only,
                      "static_budget_mixture":stat_mix,
                      # Held oracle: upper bound only, not a deployable method.
                      "oracle_fixed_budget":aa[np.argmax(p["utility"][:,aa],axis=1)]})
        for i in range(shuffle_repeats):
            plans[f"quota_shuffle_{i}"]=rng.permutation(dynamic)
            plans[f"mode_shuffle_{i}"]=rng.permutation(adaptive)
        per={k:summarize(p,v) for k,v in plans.items()}
        for k,v in per.items():
            assert v["allocated_probes"]==n*16,(k,v)
        out[str(p["seed"])]=per
    return out


def pooled(panels):
    names=next(iter(panels.values())).keys()
    out={}
    for name in names:
        rows=[p[name] for p in panels.values()]
        d={}
        for r in rows:
            for k,v in r.items():
                if k not in ("mean_utility","accuracy"):d[k]=d.get(k,0)+v
        d["mean_utility"]=d["utility"]/d["queries"]
        d["accuracy"]=d["correct"]/d["queries"]
        d["mean_probes"]=d["probes"]/d["queries"]
        d["mean_wall_us"]=d["elapsed_ns"]/d["queries"]/1e3
        d['mean_productive_probes']=d['productive_probes']/d['queries']
        d['simple_mean_utility']=d.get('simple_utility',0)/max(1,d.get('simple_queries',0))
        d['complex_mean_utility']=d.get('complex_utility',0)/max(1,d.get('complex_queries',0))
        d['proof_first_utility']=(d.get('verified_correct',0)-3*d.get('false_proof',0)-.5*d.get('wrong_hypothesis',0)+.1*d.get('correct_hypothesis',0))/d['queries']
        out[name]=d
    return out


def mean_quota(pool,prefix):
    vals=[v for k,v in pool.items() if k.startswith(prefix)]
    return {k:float(np.mean([v.get(k,0) for v in vals])) for k in
            ("mean_utility","accuracy","verified_correct","false_proof",
             "correct_hypothesis","wrong_hypothesis","kind_abstain","probes","dots",
             "edge_reads","geo_reads","empty_reads","index_lookups","mean_wall_us")}


def contrasts(per):
    rng=np.random.default_rng(2027010202)
    result={}
    for candidate in ('adaptive_budget','adaptive_fixed_budget','adaptive_depth_only'):
        pools=['fit_best_fixed','depth_fixed_control','quota_shuffle_mean','mode_shuffle_mean']
        for control in pools:
            values=[]
            for w in per.values():
                if control.endswith('_shuffle_mean'):
                    prefix=control.removesuffix('mean')
                    ref=np.mean([p['mean_utility'] for k,p in w.items() if k.startswith(prefix)])
                else:ref=w[control]['mean_utility']
                values.append(w[candidate]['mean_utility']-ref)
            v=np.asarray(values)
            bootstrap=np.mean(v[rng.integers(0,len(v),size=(10000,len(v)))],axis=1)
            result[f'{candidate}_minus_{control}']={'mean_delta':float(v.mean()),
                'worlds_win':int(np.sum(v>1e-10)),'worlds_tie':int(np.sum(np.abs(v)<=1e-10)),
                'worlds_total':len(v),'bootstrap_world_95ci':np.quantile(bootstrap,[.025,.975]).tolist(),
                'per_world_delta':v.tolist()}
    return result


def choose_lambda(train,model):
    # Fit only, with explicit held-independent scalar search.
    options=(0.,.005,.01,.02,.04,.08)
    values=[]
    for lam in options:
        vv=[]
        for p in train:
            aa=budget_policy(p["features"]@model,lam)
            vv.append(float(np.mean(p["utility"][np.arange(len(aa)),aa])))
        values.append(float(np.mean(vv)))
    best=int(np.argmax(values))
    return options[best],dict(zip(map(str,options),values))


def digest_no_timing(obj):
    if isinstance(obj,dict):
        return {k:digest_no_timing(v) for k,v in obj.items() if k not in
                ("elapsed_ns","mean_wall_us","elapsed_seconds","deterministic_sha256")}
    if isinstance(obj,list):return [digest_no_timing(x) for x in obj]
    return obj


def campaign(side=20,dim=64,qcount=256,fit_count=8,held_count=8,drift_count=8,seed=20270102):
    t=time.perf_counter()
    ss=np.random.SeedSequence(seed).generate_state(fit_count+held_count+drift_count)
    sets=[list(map(int,ss[:fit_count])),
          list(map(int,ss[fit_count:fit_count+held_count])),
          list(map(int,ss[fit_count+held_count:]))]
    fit=collect(sets[0],side,dim,qcount)
    model=model_fit(fit)
    lam,lam_grid=choose_lambda(fit,model)
    held=collect(sets[1],side,dim,qcount)
    drift=collect(sets[2],side,dim,qcount,True)
    result={"scope":"detached synthetic GOA graph/geometry; no native language claims",
            "params":{"side":side,"entities":side*side,"dim":dim,"queries_per_world":qcount,
                      "fit_count":fit_count,"held_count":held_count,"drift_count":drift_count,
                      "seed":seed,"base_budget":16,"budgets":list(BUDGETS)},
            "seeds":{"fit":sets[0],"held":sets[1],"drift":sets[2]},
            "policy":{"actions":ACTIONS,"model":model.tolist(),"lambda":lam,"fit_lambda_grid":lam_grid,
                      "fit_controls":fit_controls(fit)}}
    for label,panels in (("held",held),("drift",drift)):
        per=eval_policies(panels,fit,model,lam)
        po=pooled(per)
        result[label]={"worlds":per,"pooled":po,"paired_contrasts":contrasts(per),
                       "adaptive_quota_shuffle_mean":mean_quota(po,"quota_shuffle_"),
                       "fixed_mode_shuffle_mean":mean_quota(po,"mode_shuffle_")}
    result["elapsed_seconds"]=time.perf_counter()-t
    payload=json.dumps(digest_no_timing(result),sort_keys=True,separators=(",",":"))
    result["deterministic_sha256"]=hashlib.sha256(payload.encode()).hexdigest()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--side",type=int,default=20)
    p.add_argument("--dim",type=int,default=64)
    p.add_argument("--queries",type=int,default=256)
    p.add_argument("--fit-worlds",type=int,default=8)
    p.add_argument("--held-worlds",type=int,default=8)
    p.add_argument("--drift-worlds",type=int,default=8)
    p.add_argument("--seed",type=int,default=20270102)
    p.add_argument("--out",type=Path,default=Path("goa_result.json"))
    a=p.parse_args()
    if min(a.queries,a.fit_worlds,a.held_worlds,a.drift_worlds)<1:raise ValueError("positive campaign sizes")
    r=campaign(a.side,a.dim,a.queries,a.fit_worlds,a.held_worlds,a.drift_worlds,a.seed)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    for label in ("held","drift"):
        print(label)
        for k,v in r[label]["pooled"].items():
            if k.startswith(("quota_shuffle_","mode_shuffle_")):continue
            print(f"{k:24s} utility={v['mean_utility']:.4f} acc={v['accuracy']:.4f} "
                  f"proof={v.get('verified_correct',0)} false_proof={v.get('false_proof',0)} "
                  f"probes={v['probes']} us={v['mean_wall_us']:.1f}")
        print("quota shuffled mean",r[label]["adaptive_quota_shuffle_mean"]["mean_utility"])
    print("deterministic_sha256",r["deterministic_sha256"])
    print("elapsed_seconds",r["elapsed_seconds"])

if __name__=="__main__":
    import sys
    sys.argv=[sys.argv[0],"--side","48","--dim","128","--queries","768","--fit-worlds","12","--held-worlds","12","--drift-worlds","12","--seed","2027010299","--out","goa_kaggle.json"]
    print("SOURCE_SHA256", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    main()
