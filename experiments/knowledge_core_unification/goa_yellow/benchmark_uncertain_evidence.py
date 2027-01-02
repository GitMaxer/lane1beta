"""Detached stochastic external fulfillment of actual HKB evidence plans.

No source is contacted and no live fact is written. Labels are actual supported
values from pinned HKB read, not proposal count. Work is logical: explicit
plan/model operations, external fixture materialization rows, and actual HKB
lookup rows / result trace rows. No wall-clock or physical energy claim.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json, random, math
try:
    from .benchmark_evidence_schedule import world_of,load_core,OWNER,BASE,view_for,Query,evidence_obligations,schedule_evidence,EXTERNAL
except ImportError:
    from evidence_snapshot.benchmark_evidence_schedule import world_of,load_core,OWNER,BASE,view_for,Query,evidence_obligations,schedule_evidence,EXTERNAL

PARTS={k:tuple(range(s,s+48)) for k,s in [('fit',139103),('cal',139311),('gate',139701),('held',140209)]}
CAPS=(6,12)
WORK=30000
CONTROLS=('ratio','exact','greedy','random','adaptive_rate','kind_rate','residual_exact')
MODELS=('learned','conservative')
MODES=CONTROLS+MODELS

class Bound(Exception):pass
@dataclass
class Meter:
    cap:int=WORK
    n:int=0
    def charge(self,n=1):
        if self.n+n>self.cap:raise Bound()
        self.n+=n

class ReadProxy:
    def __init__(self,map,meter):self.map=map;self.meter=meter
    def __getattr__(self,k):return getattr(self.map,k)
    def lookup(self,*args):
        rows=self.map.lookup(*args);self.meter.charge(1+len(rows));return rows
    def check(self,law,subject):
        self.meter.charge(2+len(law.path)+bool(law.guard));return self.map.check(law,subject)

def checked(core,world,laws,meter):
    answer=core.read(ReadProxy(world,meter),laws,'scope','a',budget=40000)
    meter.charge(1+sum(1+len(t.premises)+len(t.observed) for t in answer.traces))
    if answer.status in ('stale_law','map_conflict','path_conflict','law_conflict','collision','dependent_mismatch','deferred'):return frozenset()
    return frozenset(t.expected for t in answer.traces if t.status=='supported' and t.expected is not None)

def stable(seed,*xs):
    return int.from_bytes(sha256(repr((seed,*xs)).encode()).digest()[:8],'big')/2**64

def fixture(core,seed,part):
    world,laws=world_of(core,seed)
    # Distinct topology family: held adds independent branches of variable
    # multiplicity and uses different availability mixtures; no held fit.
    if part=='held':
        rng=random.Random(seed+1)
        entities=dict(world.entities);rows=list(world.facts)
        for i in range(1+seed%3):
            b='held-b'+str(i);entities[b]='B'
            rows.append(core.Fact('heldp'+str(i),'scope','a','p',b,rng.choice(('train0','fresh-p'))))
            for j in range(1+rng.randrange(3)):
                c=f'held-c{i}-{j}';d=f'held-d{i}-{j}';entities[c]='C';entities[d]='D'
                rows.append(core.Fact(f'heldq{i}-{j}','scope',b,'q',c,rng.choice(('train1','fresh-q'))))
                rows.append(core.Fact(f'heldu{i}-{j}','scope',c,'u',d,rng.choice(('train0','fresh-u'))))
        world=core.Map(entities,world.roles,tuple(rows))
        if laws[0].fit_versions:
            from dataclasses import replace
            laws=(replace(laws[0],fit_versions=(('scope',world.scope_versions['scope']),)),)
    result=evidence_obligations(world,view_for(world,laws),Query('a','h'),laws,owner=OWNER,
                               verification_budget=BASE,extension_budget=BASE,budget=200000)
    rng=random.Random(seed+9000)
    costs={o.id:rng.randrange(1,4) for o in result.obligations if o.kind in EXTERNAL}
    return world,laws,result,costs

def availability(seed,part,o):
    """Fixed per obligation external outcome, common across arms. Hidden latent
    group correlated availability; distinct synthetic groups can be dependent
    epistemically, which is independently rejected before Map insertion."""
    k=o.kind
    context=seed%3 # explicitly declared synthetic workload descriptor
    p=((.84,.30,.67),(.35,.82,.62),(.56,.58,.52))[context][0 if k=='head_observation' else 1 if k=='independent_head_source' else 2]
    # Held family shift, same qualitative contexts not same probabilities.
    if part=='held':p=.12+.78*p
    # Group outages correlated among observations in same role and target region;
    # all independent evidence groups still distinct as source provenance.
    region=o.subject.split('-')[0]
    latent=stable(seed,'outage',o.predicate,region)
    p=max(.10,min(.95,p+(latent-.5)*.62))
    u=stable(seed,'observation',o.subject,o.predicate,o.object,o.kind,o.id)
    if u>=p:return 'unavailable'
    if stable(seed,'independence',o.id)<.10:return 'dependent'
    return 'verified'

@dataclass
class Episode:
    gain:int
    cost:int
    work:int
    attempted:int
    verified:int
    refusal:int
    bound:bool
    samples:list
    switches:int
    status:str
    incidental:int=0
    unavailable:int=0
    dependent:int=0

def feature_set(context,remaining,table,cost,covered,successes,attempted,meter):
    # Coarse pre-action features, no IDs / target / availability oracle.
    meter.charge(7+3*len(remaining))
    kinds=tuple(sorted(Counter(table[i].kind for i in remaining).items()))
    kind='head' if all(k in ('head_observation','independent_head_source') for k,_ in kinds) else 'mixed'
    hist=0 if attempted==0 else 1 if 2*successes<attempted else 2
    dep=any(table[i].depends_on for i in remaining)
    return (context,kind,min(len(remaining),3),hist,dep),cost,covered

def predict(model,key,prior,conservative,meter):
    meter.charge(8)
    n,s,ss=model.get(key,(0,0.,0.))
    if n<12:return prior,False
    mean=(s+8*prior)/(n+8)
    if conservative:
        se=math.sqrt(max(0.,ss/n-(s/n)**2)/n)
        mean=max(0.,mean-1.28*se)
    return min(1.0,mean),True

def episode(core,seed,part,fixture_data,cap,method,model=None):
    original,laws,result,costs=fixture_data
    original_version,original_facts=original.version,original.facts
    meter=Meter();obs=0;attempted=verified=refusal=unavailable=dependent=0;samples=[];switches=0
    world=original;done={};failed=set();context=seed%3;by_kind=defaultdict(lambda:[0,0])
    # Cost of common original obligation generation shared independently;
    # charged in separate receipt, and all methods have identical remaining cap.
    if not result.complete or any(l.fit_versions for l in laws):
        return Episode(0,0,0,0,0,0,False,[],0,'revision_or_incomplete')
    table={o.id:o for o in result.obligations}
    plans={p.object:frozenset(p.obligations) for p in result.plans
           if p.sufficient_under_current_law_declarations and not p.requires_law_revalidation
           and not p.execution_permitted and p.obligations}
    if not plans:return Episode(0,0,0,0,0,0,False,[],0,'no_plan')
    before=frozenset();current=frozenset();bound=False;queued=()
    rng=random.Random(seed+cap+112)
    try:
        meter.charge(len(table)+sum(1+len(p) for p in plans.values()))
        before=current=checked(core,world,laws,meter)
        if method in ('exact','greedy'):
            sch=schedule_evidence(result,observation_budget=cap,work_budget=min(8000,meter.cap-meter.n),
                 costs=costs,method=method)
            meter.charge(sch.work);queued=sch.ordered
        while obs<cap:
            options=[]
            for obj,req in plans.items():
                meter.charge(2+len(req))
                if obj in current or req&failed:continue
                missing=req-done.keys()
                if not missing:continue
                c=sum(costs[i] for i in missing);meter.charge(len(missing))
                if c>cap-obs:continue
                # Whole AND completion can satisfy several currently viable values.
                covered=0
                for other,r in plans.items():
                    meter.charge(1+len(r))
                    if other not in current and r<=req|done.keys():covered+=1
                if covered==0:continue
                options.append((obj,missing,c,covered))
            if not options:break
            static=max(options,key=lambda o:(o[3]/o[2],-o[2],o[0]))
            meter.charge(len(options))
            best=static
            if method in ('exact','greedy') and queued:
                # Strong whole-schedule baseline: prefer residual plans covered
                # by exact/greedy initial union; replan ratio after refusals.
                qset=set(queued)-failed
                subset=[]
                for x in options:
                    meter.charge(1+len(x[1]))
                    if x[1]<=qset:subset.append(x)
                if subset:best=max(subset,key=lambda x:(x[3]/x[2],-x[2],x[0]));meter.charge(len(subset))
            elif method=='random':
                meter.charge();best=rng.choice(options)
            elif method=='residual_exact':
                # Exhaustive affordable unions of residual AND sets, bounded
                # by an explicit per-decision work quota. Retain best feasible
                # incumbent; choose a whole plan from its union.
                start=meter.n;seen={frozenset()};stack=[frozenset()]
                winning=frozenset();gain=0;mincost=0
                while stack and meter.n-start<4000 and meter.n+1000<meter.cap:
                    mask=stack.pop()
                    meter.charge(1+len(mask))
                    cost=sum(costs[i] for i in mask)
                    value=0
                    for x in options:
                        meter.charge(1+len(x[1]))
                        if x[1]<=mask:value+=1
                    if value>gain or (value==gain and cost<mincost):
                        winning,gain,mincost=mask,value,cost
                    for x in options:
                        meter.charge(1+len(x[1])+len(mask))
                        union=mask|x[1]
                        if union in seen:continue
                        seen.add(union);meter.charge(len(union))
                        if sum(costs[i] for i in union)<=cap-obs:stack.append(union)
                candidate=[]
                for x in options:
                    meter.charge(1+len(x[1]))
                    if x[1]<=winning:candidate.append(x)
                if candidate:best=max(candidate,key=lambda x:(x[3]/x[2],-x[2],x[0]));meter.charge(len(candidate))
            elif method in ('adaptive_rate','kind_rate','learned','conservative'):
                scores=[]
                for x in options:
                    obj,missing,c,covered=x
                    key,_,_=feature_set(context,missing,table,c,covered,verified,attempted,meter)
                    # Static context-aware empirical per-kind posterior baseline:
                    # fixed Beta(2,2) online availability; no cross-episode learning.
                    prior=(2+verified)/(4+attempted)
                    prob=prior**len(missing);meter.charge(2+len(missing))
                    if method=='kind_rate':
                        prob=1.
                        for i in missing:
                            n,y=by_kind[table[i].kind];meter.charge(4)
                            prob*=(4*prior+y)/(4+n)
                    elif method in MODELS:
                        prob,_=predict(model,key,prob,method=='conservative',meter)
                    scores.append((prob*covered/c,-c,obj,x))
                best=max(scores,key=lambda a:a[:3])[3];meter.charge(len(scores))
                switches+=best!=static
            obj,missing,c,covered=best
            # Training feature recording is metered for FIT/CAL only. Held
            # inference already paid per-candidate features above.
            key=None
            if part in ('fit','cal'):
                key,_,_=feature_set(context,missing,table,c,covered,verified,attempted,meter)
            old=len(current-before);new_rows=[]
            # Execute only a synthetic plan's currently missing members, in
            # topological receipt order. Refusal blocks all dependent actions.
            for o in result.obligations:
                meter.charge()
                if o.id not in missing:continue
                meter.charge(1+len(o.depends_on)+len(o.source_exclusions))
                if not set(o.depends_on)<=done.keys():continue
                if obs+costs[o.id]>cap:raise AssertionError('observation cap')
                obs+=costs[o.id];attempted+=1
                out=availability(seed,part,o)
                by_kind[o.kind][0]+=1;meter.charge()
                if out!='verified':
                    failed.add(o.id);refusal+=1;unavailable+=out=='unavailable';dependent+=out=='dependent';break
                source='external-fixture-'+o.id
                forbidden=set(o.source_exclusions)|{done[d] for d in o.exclude_sources_from}
                meter.charge(len(forbidden)+1)
                if source in forbidden:failed.add(o.id);refusal+=1;break
                assert not o.write_permitted and not o.execution_permitted
                done[o.id]=source;verified+=1;by_kind[o.kind][1]+=1;meter.charge()
                new_rows.append(core.Fact('external-row-'+o.id,o.context,o.subject,o.predicate,o.object,source))
            if new_rows:
                meter.charge(len(world.facts)+len(new_rows))
                world=world.revise(add=tuple(new_rows))
                current=checked(core,world,laws,meter)
            reward=max(0,len(current-before)-old)
            if key is not None:samples.append((key,min(1.,reward/covered)))
            if not new_rows and not (missing&failed):break
    except Bound:
        bound=True
        # Last fully verified state only; no unfinished proof credit.
    assert original.version==original_version and original.facts==original_facts and obs<=cap and meter.n<=WORK
    return Episode(len(current-before),obs,meter.n,attempted,verified,refusal,bound,samples,switches,'done',len((current-before)-plans.keys()),unavailable,dependent)

def train(rows):
    out=defaultdict(lambda:[0,0.,0.])
    work=0
    for key,gain in rows:
        rec=out[key];rec[0]+=1;rec[1]+=gain;rec[2]+=gain*gain;work+=4
    return dict(out),work

def summarize(rows,mode):
    rr=[r[mode] for r in rows]
    return {k:sum(getattr(e,k) for e in rr) for k in ('gain','cost','work','attempted','verified','refusal','bound','switches','incidental','unavailable','dependent')}|{'episodes':len(rr),'revision_or_incomplete':sum(e.status=='revision_or_incomplete' for e in rr),'no_plan':sum(e.status=='no_plan' for e in rr)}

def run(core):
    model={};parts={};raw={};training=[];fit_work=0;selected=None;prep={}
    for part,seeds in PARTS.items():
        rows=[];prep[part]=0
        for seed in seeds:
            f=fixture(core,seed,part);prep[part]+=f[2].work*len(CAPS)
            for cap in CAPS:
                arms=CONTROLS if part=='fit' else MODES
                rr={}
                for method in arms:
                    rr[method]=episode(core,seed,part,f,cap,method,model)
                    if part=='fit' and method in ('ratio','random'):training.extend(rr[method].samples)
                rows.append(rr)
        if part=='fit':model,fit_work=train(training)
        raw[part]=rows
        parts[part]={m:summarize(rows,m) for m in rows[0]}
        if part=='cal':
            controls=CONTROLS
            baseline=max(controls,key=lambda m:(parts[part][m]['gain'],-parts[part][m]['work']))
            candidate=max(MODELS,key=lambda m:(parts[part][m]['gain'],-parts[part][m]['work']))
            selected=(baseline,candidate)
    b,m=selected
    # Strict prospective gate: >=2% aggregate gain, no budget-subgroup loss,
    # no extra compute >10%, including offline training work amortized over gate.
    g=parts['gate'];paired=raw['gate']
    groups={str(cap):{x:sum(rr[x].gain for i,rr in enumerate(paired) if CAPS[i%len(CAPS)]==cap) for x in (b,m)} for cap in CAPS}
    admit=(g[m]['gain']>=math.ceil(g[b]['gain']*1.02) and g[m]['gain']>g[b]['gain'] and
           g[m]['work']+fit_work<=g[b]['work']*1.1 and all(v[m]>=v[b] for v in groups.values()))
    return {'parts':parts,'common_obligation_work_per_arm':prep,'seeds':PARTS,'caps':CAPS,'work_cap':WORK,'fit_training_samples':len(training),
            'fit_training_work':fit_work,'fit_data_collection_work':sum(parts['fit'][x]['work'] for x in ('ratio','random')),'fit_data_collection_observation_cost':sum(parts['fit'][x]['cost'] for x in ('ratio','random')),'model_bins':len(model),'supported_bins':sum(v[0]>=12 for v in model.values()),
            'cal_baseline':b,'cal_candidate':m,'gate_groups':groups,'admitted':admit,'held_used':m if admit else b,
            'source_pins':{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).with_name('evidence_snapshot') if Path(__file__).with_name('evidence_snapshot').exists() else Path(__file__).parent).glob('*.py') if p.name in ('benchmark_evidence_schedule.py','benchmark_evidence_obligations.py','benchmark_source_support.py','benchmark_proofs_hkb.py','evidence_obligations.py','evidence_schedule.py','source_support.py','proofs.py','extraction.py')},
            'scope':'detached synthetic availability and source independence; actual HKB supported-value gain only; all common initial obligation generation excluded from incremental work, identical across arms'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_core(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
