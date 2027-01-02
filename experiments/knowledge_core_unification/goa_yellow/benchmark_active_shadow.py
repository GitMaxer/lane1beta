"""Bounded *offline* active acquisition of actual sealed structural shadow pairs.

No learned user-facing routing. Acquisition sees only declared challenger,
caller gap objective, cap, assigned fixture owner group and prior actual
aggregate receipts; no HKB graph/facts/answers or future outcomes.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict,Counter
from hashlib import sha256
from pathlib import Path
import json,random,math
try:
    from .structural_shadow_feedback import StructuralShadowFeedback,StructuralUtility
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
    from .cognitive_menu import GraphIntent
    from .extraction import GraphRequest
except ImportError:
    from structural_shadow_feedback import StructuralShadowFeedback,StructuralUtility
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.cognitive_menu import GraphIntent
    from experiments.knowledge_core_unification.goa_yellow.extraction import GraphRequest

PARTS={'fit':311101,'cal':311401,'gate':311701,'held':312001}
OWNERS=6
MODES=('incremental_partition','hybrid_three')
GAPS=(0,2)
CAPS=(8192,32768)
POLICIES=('balanced','random','random2','random3','coverage','uncertainty')
STRATA=tuple((m,g,c) for m in MODES for g in GAPS for c in CAPS)
ACQ_BUDGET=720000

@dataclass(frozen=True)
class Descriptor:
    index:int
    stratum:tuple
    owner:int

@dataclass(frozen=True)
class Candidate:
    descriptor:Descriptor
    world:object
    intent:GraphIntent
    # Fixture generation only, never provided to selection method.
    family:str
    size:int

def owner_name(part,i):return f'{part}_fixture_owner_{i}'
def manifest():return {owner_name(p,i):p for p in PARTS for i in range(OWNERS)}

def generate(core,part,reps):
    out=[];seed=PARTS[part]
    for si,(mode,gap,cap) in enumerate(STRATA):
        for owner in range(OWNERS):
            for rep in range(reps):
                index=len(out);rng=random.Random(seed*100003+si*7919+owner*313+rep)
                n=rng.randrange(12,33) if part!='held' else rng.randrange(26,53)
                family=('dense_same_subject','source_split','functional_conflict','typed_join')[rng.randrange(4)]
                if part=='held' and rng.random()<.5:family='held_mixed_join_conflict'
                roots=('x0','x1','x2','x3');entities={f'x{i}':'T' for i in range(n+4)}
                roles=(core.Role('r','T','T',False),core.Role('f','T','T',True),core.Role('s','T','T',False))
                rows=[]
                for i in range(n):
                    if family=='dense_same_subject':a,p,b,source='x0','r',f'x{i+4}','one'
                    elif family=='source_split':a,p,b,source='x0','r',f'x{i+4}',f's{rng.randrange(3)}'
                    elif family=='functional_conflict':a,p,b,source=rng.choice(roots),'f' if i%2 else 'r',f'x{i+4}',f's{rng.randrange(2)}'
                    elif family=='typed_join':a,p,b,source=rng.choice(roots),'r',rng.choice(roots) if i%3==0 else f'x{i+4}',f's{rng.randrange(2)}'
                    else:a,p,b,source=rng.choice(roots),rng.choice(('r','f','s')),rng.choice(roots) if i%4==0 else f'x{i+4}',f's{rng.randrange(4)}'
                    # source IDs identify fixture observations only; never
                    # retained by active scheduler. Distinct Map generation.
                    rows.append(core.Fact(f'{seed}_{si}_{owner}_{rep}_{i}','C',a,p,b,source))
                world=core.Map(entities,roles,tuple(rows));req=GraphRequest(owner_name(part,owner),world.version,'C',('r','f','s'),subjects=roots,expected_scope_version=world.scope_versions['C'])
                out.append(Candidate(Descriptor(index,(mode,gap,cap),owner),world,GraphIntent(req,'compatibility_interval','escrow_cover'),family,n))
    return out

def collectors(binding):
    return {(m,g):StructuralShadowFeedback(binding,manifest(),utility=StructuralUtility('compatibility_interval',g,16384),challenger=m,max_receipts=512,min_per_group=1,min_group_pairs=2) for m in MODES for g in GAPS}

def observe(cs,c):
    d=c.descriptor;m,g,cap=d.stratum;col=cs[m,g];version=c.world.version
    a=col.observe(c.world,c.intent,cap=cap)
    assert 0<=a.charged<=2*cap and c.world.version==version
    if a.receipt is None:raise AssertionError(('unqualified_shadow_fixture',a.reason,d))
    assert col.audit_receipt(a.receipt)
    r=a.receipt;assert r.champion_work+r.challenger_work==a.charged
    # Only verified aggregate receipt returned to acquisition policy.
    return r,a.charged

@dataclass
class Stats:
    n:int=0
    cost:int=0
    sum_gain:float=0.
    sum_sq:float=0.
    regress:int=0
    cert:int=0
    owner_counts:dict=None
    def __post_init__(self):
        if self.owner_counts is None:self.owner_counts={}
    def add(self,r,owner,cost):
        x=(r.challenger_quality_utility-r.champion_quality_utility)/1_000_000
        self.n+=1;self.cost+=cost;self.sum_gain+=x;self.sum_sq+=x*x
        self.regress+=int(r.challenger_accepted<r.champion_accepted or r.challenger_valid<r.champion_valid or r.challenger_exact<r.champion_exact or x<0)
        self.cert+=r.champion_accepted+r.challenger_accepted;self.owner_counts[owner]=self.owner_counts.get(owner,0)+1
    def uncertainty(self):
        # Bounded prior variance keeps n=0/1 unresolved; empirical gain only.
        var=max(0.,self.sum_sq/max(1,self.n)-(self.sum_gain/max(1,self.n))**2)
        return math.sqrt((var+.25)/(self.n+1))

def choose(descriptors,policy,stats,remaining,rng):
    # Full bounded scan is explicitly charged, not free proposal selection.
    # No access to Candidate.world/intent/family/size. Static balanced and
    # random pay only bounded ranking/scan; active includes estimate arithmetic.
    fee=2+len(descriptors)*(12 if policy=='uncertainty' else 5 if policy=='coverage' else 2)
    if fee>=remaining:return None,0
    feasible=[d for d in descriptors if 2*d.stratum[2]+fee<=remaining]
    if not feasible:return None,fee
    if policy.startswith('random'):return rng.choice(feasible),fee
    if policy=='balanced':return min(feasible,key=lambda d:(stats[d.stratum].n,stats[d.stratum].owner_counts.get(d.owner,0),d.index)),fee
    if policy=='coverage':
        return min(feasible,key=lambda d:(stats[d.stratum].owner_counts.get(d.owner,0),len(stats[d.stratum].owner_counts),stats[d.stratum].n,d.index)),fee
    def priority(d):
        x=stats[d.stratum];mean_cost=x.cost/max(1,x.n) if x.n else d.stratum[2]
        # First cover unseen owner strata, then highest conservative
        # uncertainty reduction per estimated paid observation cost.
        return (int(x.owner_counts.get(d.owner,0)==0),int(x.n==0),x.uncertainty()/math.sqrt(max(1,mean_cost)), -d.index)
    return max(feasible,key=priority),fee

def collect_fit(binding,pool,policy,budget,seed):
    cs=collectors(binding);stats={s:Stats() for s in STRATA};pending={x.descriptor.index:x.descriptor for x in pool};work=fee_total=0;rows=[];rng=random.Random(seed)
    byindex={x.descriptor.index:x for x in pool}
    while pending:
        if policy=='full':
            d=min(pending.values(),key=lambda d:(stats[d.stratum].n,stats[d.stratum].owner_counts.get(d.owner,0),d.index));fee=2+2*len(pending)
        else:d,fee=choose(list(pending.values()),policy,stats,budget-work,rng)
        if fee>budget-work:raise AssertionError('acquisition proposal cap')
        work+=fee;fee_total+=fee
        if d is None:break
        assert 2*d.stratum[2]<=budget-work
        r,cost=observe(cs,byindex[d.index]);work+=cost;assert work<=budget
        stats[d.stratum].add(r,d.owner,cost);rows.append((d,r,cost,work));del pending[d.index]
    ready={str(k):v.freeze() for k,v in cs.items()}
    return cs,stats,rows,dict(work=work,actual_pair_work=sum(x[2] for x in rows),selection_work=fee_total,pairs=len(rows),owner_strata=sum(len(x.owner_counts) for x in stats.values()),strata_covered=sum(x.n>0 for x in stats.values()),negative_pairs=sum(x.regress for x in stats.values()),certified_accepted=sum(x.cert for x in stats.values()),fit_frozen=ready,mean_uncertainty=sum(x.uncertainty() for x in stats.values())/len(stats),per_stratum={str(k):dict(samples=v.n,owner_groups=len(v.owner_counts),work=v.cost,mean_utility_gain=v.sum_gain/max(1,v.n),negative=v.regress) for k,v in stats.items()})

def held_collect(cs,panels,ready):
    # No acquisition or predictor tuning follows. Validating actual collectors
    # execute identical frozen CAL/GATE/HELD panels for each ready objective.
    work=0;out={};raw={}
    for part,cases in panels.items():
        stats={s:Stats() for s in STRATA}
        for c in cases:
            d=c.descriptor;m,g,cap=d.stratum
            if not ready[str((m,g))]:continue
            r,cost=observe(cs,c);work+=cost;stats[d.stratum].add(r,d.owner,cost)
        for k,v in cs.items():
            if ready[str(k)]:assert v.freeze()
        raw[part]=stats
        out[part]={str(k):dict(pairs=v.n,negative=v.regress,accepted=v.cert,mean_gain=v.sum_gain/max(1,v.n),work=v.cost) for k,v in stats.items()}
    reviews={str(k):v.review().__dict__ for k,v in cs.items()}
    return {'actual_validation_work':work,'panels':out,'reviews':reviews},raw

def predictions(fit,held):
    # Offline diagnostic only: predict presence of any adverse paired result
    # from actual FIT sample; do not infer safety from no sampled negatives.
    # Presence of negative is an evidence signal; absence remains uncertain.
    negative_total=sum(v.regress>0 for v in held.values());detected=sum(v.regress>0 and fit[k].regress>0 for k,v in held.items())
    unsupported=sum(fit[k].n<2 or len(fit[k].owner_counts)<2 for k in held)
    return {'held_negative_strata':negative_total,'fit_detected_held_negative_strata':detected,'fit_unseen_held_negative_strata':negative_total-detected,'unsupported_fit_strata':unsupported,'mean_absolute_utility_transfer_error':sum(abs(v.sum_gain/max(1,v.n)-fit[k].sum_gain/max(1,fit[k].n)) for k,v in held.items())/len(held)}

def run(core):
    binding=bind_hkb_read(core.read);fit=generate(core,'fit',4)
    panels={p:generate(core,p,2) for p in ('cal','gate','held')}
    versions={p:{x.world.version for x in cs} for p,cs in {'fit':fit,**panels}.items()}
    assert all(not a&b for p,a in versions.items() for q,b in versions.items() if p!=q)
    # Collect all policies without reading held outcomes. Full balanced full
    # pool reference cost separate, same-cap balanced is the fair comparison.
    acquired={}
    for p in ('full',*POLICIES):
        budget=40_000_000 if p=='full' else ACQ_BUDGET
        acquired[p]=collect_fit(binding,fit,p,budget,{'random2':88193,'random3':88194}.get(p,88192))
    results={};held_reference=None
    for p,(cs,st,rows,r) in acquired.items():
        v,raw=held_collect(cs,panels,r['fit_frozen']);r['validation']=v
        if p=='full':held_reference=raw['held']
        r['held_diagnostic']=predictions(st,held_reference)
        # Cost-matched actual-data prefix at common envelope, no interpolation
        # of hypothetical unobserved outcomes.
        results[p]=r
    common=min(results[p]['work'] for p in POLICIES)
    common_pair=min(results[p]['actual_pair_work'] for p in POLICIES)
    for p,(cs,st,rows,r) in acquired.items():
        used=[x for x in rows if x[3]<=common]
        pair_prefix=[];pair_used=0
        for row in rows:
            if pair_used+row[2]>common_pair:break
            pair_prefix.append(row);pair_used+=row[2]
        r['matched_pair_dispatch_work_prefix']={'ceiling':common_pair,'pair_work':pair_used,'pairs':len(pair_prefix),'owner_strata':len({(d.stratum,d.owner) for d,_,_,_ in pair_prefix}),'certified_accepted':sum(x.champion_accepted+x.challenger_accepted for _,x,_,_ in pair_prefix),'negative_pairs':sum(x.challenger_quality_utility<x.champion_quality_utility or x.challenger_accepted<x.champion_accepted or x.challenger_exact<x.champion_exact or x.challenger_valid<x.champion_valid for _,x,_,_ in pair_prefix)}
        r['matched_actual_work_prefix']={'ceiling':common,'work':used[-1][3] if used else 0,'pairs':len(used),'owner_strata':len({(d.stratum,d.owner) for d,_,_,_ in used}),'certified_accepted':sum(x.champion_accepted+x.challenger_accepted for _,x,_,_ in used),'negative_pairs':sum(x.challenger_quality_utility<x.champion_quality_utility or x.challenger_accepted<x.champion_accepted or x.challenger_exact<x.champion_exact or x.challenger_valid<x.champion_valid for _,x,_,_ in used)}
    return {'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'fit_candidates':len(fit),'held_candidates':len(panels['held']),'strata':STRATA,'offline_budget':ACQ_BUDGET,'fixture_groups':OWNERS,'seed_parts':PARTS,'results':results,'scope':'actual pinned HKB public sealed structural shadow; offline acquisition only; no user-facing operator change or learned activation'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();r=run(load_core(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
