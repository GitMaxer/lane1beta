"""Learn marginal verified value on cheap query-local continuation actions.

Multi-intent pooled resource budget; no HKB memory/identity/new geometry.
External low-resource tiers are synthetic caller limits, not physiology.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import math,random,json
try:
    from .navigation_continuation import NavigationContinuation
    from .navigation_continuation_fixture import fixture,oracle,score,operate,terminal,choose,load_actual,NOVEL,NavigationSeed
    from .hkb_direct import bind_hkb_read
except ImportError:
    from navigation_continuation import NavigationContinuation
    from navigation_continuation_fixture import fixture,oracle,score,operate,terminal,choose,load_actual,NOVEL,NavigationSeed
    from nav_snapshot.hkb_direct import bind_hkb_read

SEEDS={k:tuple(range(s,s+8)) for k,s in [('fit',187101),('cal',187311),('gate',187701),('held',188209)]}
CAPS=(1024,2048,4096,8192)
CHUNKS=(512,1024)
BASE_FAMILIES=('near_tie','cross_zone_duplicate','dense_overflow','dense_invariant','wrong_type','malformed','stale_nav','source_flood','open_world','late_collision')
HELD_FAMILIES=('late_active_clash','same_value_late_missing','dense_duplicate_source','unknown_active','source_flood','dense_invariant','near_tie','late_collision')
STATIC=('one_equal','one_short','one_proportional','round512','round1024','short512','short1024','finish1024','partial512')
MODELS=('learned','conservative')

def new_fixture(core,seed,family):
    base={'late_active_clash':'late_collision','same_value_late_missing':'late_collision','dense_duplicate_source':'source_flood','unknown_active':'near_tie'}.get(family,family)
    c=fixture(core,seed,base,rotate=True)
    w=c.world;nav=c.nav;q=c.intent.request
    if family=='late_active_clash':
        a=nav.candidates[0].subject
        w=w.revise(add=(core.Fact('held-clash','C',a,'r','y','independent-held-source'),))
    elif family=='same_value_late_missing':
        a=nav.candidates[-1].subject
        w=w.revise(retract=tuple(f.key for f in w.lookup('C',a,'r')))
    elif family=='dense_duplicate_source':
        nav=replace(nav,candidates=nav.candidates+tuple(NavigationSeed(a.subject,1-a.zone,a.vector) for a in nav.candidates[:8]))
    elif family=='unknown_active':
        nav=replace(nav,candidates=nav.candidates+(NavigationSeed('unknown-owner-entity',0,q.cue),))
    if family!=base:
        q=replace(q,generation=w.version,expected_scope_version=w.scope_versions['C'])
        nav=replace(nav,generation=w.version)
        c=replace(c,world=w,intent=replace(c.intent,request=q),nav=nav,family=family)
    return c

@dataclass
class State:
    case:object
    truth:object
    session:object
    token:object
    result:object=None
    last:object=None
    history:list=None
    def __post_init__(self):
        if self.history is None:self.history=[]

def state(binding,c,cap):
    token=object();return State(c,oracle(c),NavigationContinuation(binding,c.world,c.intent,c.nav,token=token,total_budget=cap),token)

def result_score(s):
    if s.result is None:return {'exact':0,'partial':0.,'closed':0,'unsafe':0,'status':'unresolved'}
    return score(s.case,s.truth,s.result)

def quality(s):
    x=result_score(s);return x['exact']+.25*x['partial']

def complete(s):return s.result is not None and terminal(s.result)
def eligible(s):return not complete(s) and len(s.history)<8

def next_limits(s):
    n=len(s.history)
    return (8,4) if n==0 else (24,8) if n==1 else (256,16)

def step(s,allowance,limits=None):
    if not eligible(s) or allowance<=0:return 0
    candidate_limit,seed_limit=next_limits(s) if limits is None else limits
    c=s.case
    r=s.session.advance(c.world,c.intent,c.nav,token=s.token,budget=allowance,candidate_limit=candidate_limit,seed_limit=seed_limit)
    s.last=r;s.history.append((allowance,candidate_limit,seed_limit))
    s.result=r.read if s.result is None else choose(s.result,r.read)
    return r.work_units

def replay(binding,s,cap):
    t=state(binding,s.case,cap);work=0
    for allowance,cl,sl in s.history:
        work+=step(t,allowance,(cl,sl))
    # Exact replay same owner query state; actual HKB outcomes deterministic.
    assert (t.result is None)==(s.result is None)
    if t.result is not None:assert t.result==s.result
    return t,work

def key(s,chunk,remaining):
    # Only declared envelope and current charged continuation receipts.
    c=s.case;last=s.last;r=s.result
    n=len(c.nav.candidates)
    scan=last.scanned if last else 0
    cached=last.cached_slots if last else 0
    alts=r.alternatives if r else ()
    gap=alts[0].score-alts[1].score if len(alts)>1 else None
    status=r.status if r else 'unstarted'
    # No family/subject labels, hidden geometry, oracle quality or true target.
    return (min(n//8,5),bool(c.intent.source_group),min(len(s.history),3),
            min((n-scan)//8,5),min(cached//4,4),
            min(len(alts)//4,4),0 if gap is None else 1 if abs(gap)<1.e-8 else 2 if gap<.05 else 3,
            status,chunk//512,min(remaining//1024,8))

def levels(k):
    return (k,k[:9],k[:8],(k[0],k[2],k[3],k[8]),(k[2],k[8]),(k[8],))

def feature_fee(s):
    return 8+2*(len(s.result.alternatives) if s.result else 0)

def model_fee(active):
    # precharge all bounded feature and hierarchy/table arithmetic operations
    return 4+sum(len(CHUNKS)*(feature_fee(s)+14) for _,s in active)

def train(rows):
    t=defaultdict(lambda:[0,0.,0.,0.,set()]);w=0
    for owner,k,g,c in rows:
        for xx in levels(k):
            a=t[xx];a[0]+=1;a[1]+=g;a[2]+=g*g;a[3]+=c;a[4].add(owner);w+=5
    return dict(t),w

def predict(k,table,conservative):
    for xx in levels(k):
        a=table.get(xx)
        if a and a[0]>=12 and len(a[4])>=3:
            n,g,gg,c,_=a;mu=g/n;var=max(0.,gg/n-mu*mu)
            return (mu-(1.28*math.sqrt(var/n) if conservative else 0))/(max(c/n,1.))
    return -1.

def static_action(active,method,remaining):
    if method.startswith('round'):
        i,s=min(active,key=lambda a:(len(a[1].history),a[0]))
    elif method.startswith('short'):
        i,s=min(active,key=lambda a:(max(0,len(a[1].case.nav.candidates)-(a[1].last.scanned if a[1].last else 0)),
                                     len(a[1].history),a[0]))
    elif method.startswith('finish'):
        i,s=min(active,key=lambda a:(not bool(a[1].history),max(0,len(a[1].case.nav.candidates)-(a[1].last.scanned if a[1].last else 0)),a[0]))
    else: # partial-first receipt-based priority, not a truth score
        i,s=max(active,key=lambda a:(a[1].last.cached_slots if a[1].last else 0,-len(a[1].history),-a[0]))
    chunk=1024 if method.endswith('1024') else 512
    return i,min(chunk,remaining)

def run_policy(binding,cases,cap,method,table=None,collector=None,owner=None):
    states=[state(binding,c,cap) for c in cases];work=0;fee_paid=0;calls=0;stops=0;training_work=0
    if method.startswith('one_'):
        pending=list(range(len(states)))
        if method=='one_short':
            fee=2*len(pending);work+=fee;fee_paid+=fee
            pending.sort(key=lambda i:(len(states[i].case.nav.candidates),i))
        elif method=='one_proportional':
            fee=2*len(pending);work+=fee;fee_paid+=fee
        while pending and work<cap:
            i=pending.pop(0);s=states[i];left=cap-work
            if left<=1:break
            work+=1;fee_paid+=1;left=cap-work
            if method=='one_proportional':
                weights=[len(states[j].case.nav.candidates)+1 for j in (i,*pending)]
                charge=len(weights)
                if left<=charge:break
                work+=charge;fee_paid+=charge;left=cap-work
                offer=max(1,left*weights[0]//sum(weights))
            else:offer=max(1,left//(len(pending)+1))
            s.result=operate(s.case,'deep',offer);work+=s.result.work_units;calls+=1
    else:
        while work<cap:
            active=[(i,s) for i,s in enumerate(states) if eligible(s)]
            if not active:break
            remaining=cap-work
            if collector is not None:
                # Actual independent paired action trials after replay, same
                # residual cap minus learning fee. FIT-only collection cost.
                trial_room=remaining-model_fee(active)
                if trial_room>=64:
                    for i,s in active:
                        for chunk in CHUNKS:
                            offer=min(chunk,trial_room)
                            t,replay_work=replay(binding,s,cap)
                            before=quality(t);used=step(t,offer);after=quality(t)
                            training_work+=replay_work+used+model_fee(active)
                            collector.append((owner,key(s,chunk,remaining),after-before,used+model_fee(active)))
            if method in MODELS:
                cost=model_fee(active)
                if remaining<=cost+8:break
                work+=cost;fee_paid+=cost;remaining=cap-work
                options=[]
                for i,s in active:
                    for chunk in CHUNKS:
                        val=predict(key(s,chunk,remaining+cost),table,method=='conservative')
                        options.append((val,-chunk,-i,i,min(chunk,remaining)))
                best=max(options)
                if best[0]<=0:stops+=1;break
                i,offer=best[3:]
            else:
                cost=1+len(states)+2*len(active)
                if remaining<=cost+8:break
                work+=cost;fee_paid+=cost
                i,offer=static_action(active,method,cap-work)
            used=step(states[i],offer);work+=used;calls+=1
            if used==0:break
    assert work<=cap
    vals=[result_score(s) for s in states]
    return {'exact':sum(x['exact'] for x in vals),'partial':sum(x['partial'] for x in vals),'closed':sum(x['closed'] for x in vals),
            'unsafe':sum(x['unsafe'] for x in vals),'work':work,'fee':fee_paid,'calls':calls,'stops':stops,
            'unattempted':sum(s.result is None for s in states),'training_work':training_work,
            'statuses':dict(Counter(x['status'] for x in vals)),'intent_scores':tuple((s.case.family,x['exact'],x['partial']) for s,x in zip(states,vals))}

def workload(core,seed,idx,part):
    families=HELD_FAMILIES if part=='held' else BASE_FAMILIES
    rng=random.Random(seed*721+idx)
    # 3 independent navigation intents in each episode. Their owner Maps and
    # query tokens stay separate even though resource pool is shared.
    chosen=rng.sample(families,3)
    return tuple(new_fixture(core,seed*100+idx*3+j,f) for j,f in enumerate(chosen))

def sum_status(items):
    c=Counter()
    for x in items:c.update(x)
    return c

def run(core):
    binding=bind_hkb_read(core.read);samples=[];model={};parts={};rows={};fit_data_work=fit_work=0
    for part,seeds in SEEDS.items():
        rr=[]
        for seed in seeds:
            for i in range(6):
                cases=workload(core,seed,i,part)
                for cap in CAPS:
                    if part=='fit':
                        # FIT collection from two strong, distinct, predefined
                        # continuation trajectories; actual replay labels only.
                        for m in ('round1024','short512'):
                            z=run_policy(binding,cases,cap,m,collector=samples,owner=str(seed));fit_data_work+=z['work']+z['training_work']
                    else:
                        arm={m:run_policy(binding,cases,cap,m,model) for m in (*STATIC,*MODELS)}
                        rr.append((seed,i,cap,arm))
        if part=='fit':model,fit_work=train(samples);continue
        rows[part]=rr;parts[part]={m:{k:sum(z[3][m][k] for z in rr) for k in ('exact','partial','closed','unsafe','work','fee','calls','stops','unattempted')}
            |{'episodes':len(rr),'intents':3*len(rr),'statuses':dict(sum_status(z[3][m]['statuses'] for z in rr))} for m in (*STATIC,*MODELS)}
    cal=parts['cal'];baseline=max(STATIC,key=lambda m:(cal[m]['exact'],cal[m]['partial'],-cal[m]['work']))
    candidate=max(MODELS,key=lambda m:(cal[m]['exact'],cal[m]['partial'],-cal[m]['work']))
    g=parts['gate'];groups={}
    for seed,i,cap,a in rows['gate']:
        for k in ('owner:'+str(seed),'cap:'+str(cap)):
            z=groups.setdefault(k,[0,0,0.,0.]);z[0]+=a[baseline]['exact'];z[1]+=a[candidate]['exact'];z[2]+=a[baseline]['partial'];z[3]+=a[candidate]['partial']
        for left,right in zip(a[baseline]['intent_scores'],a[candidate]['intent_scores']):
            assert left[0]==right[0]
            z=groups.setdefault('family:'+left[0],[0,0,0.,0.]);z[0]+=left[1];z[1]+=right[1];z[2]+=left[2];z[3]+=right[2]
    admit=g[candidate]['exact']>=g[baseline]['exact'] and g[candidate]['partial']>=g[baseline]['partial'] and all(z[1]>=z[0] and z[3]+1e-9>=z[2] for z in groups.values()) and g[candidate]['work']+fit_work<.98*g[baseline]['work']
    return {'parts':parts,'seeds':SEEDS,'caps':CAPS,'model_bins':len(model),'fit_labels':len(samples),'fit_work':fit_work,'fit_data_work':fit_data_work,
           'cal_baseline':baseline,'cal_candidate':candidate,'gate_regressing_groups':{k:v for k,v in groups.items() if v[1]<v[0] or v[3]+1e-9<v[2]},
           'admitted':admit,'selected':candidate if admit else baseline,
           'source_pins':{p:sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in ('navigation_continuation.py','navigation_continuation_fixture.py')},
           'scope':'actual immutable HKB Map / owner 64D inputs, pooled logical resource cap only, no native physiology or identity'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_actual(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
