"""Exact nested memo/shared-prefix portfolio under verified replay contract.

Owner-context compile amortized; no fact/value/identity storage, no oracle
at decision time. Online history only verified terminal completion and cost.
Independent HKB oracle used exclusively by evaluator/test harness.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections import Counter,defaultdict,deque
from hashlib import sha256
from pathlib import Path
import math,random,json
try:
    from .benchmark_nested_prefix import fixture
    from .benchmark_nested_reasoning import FULL,VERIFY,SCOPE,oracle,actual
    from .benchmark_proofs_hkb import load_core,OWNER
    from .nested_reasoning import nested_reason,verify_nested_witnesses
except ImportError:
    from nested_snapshot.benchmark_nested_prefix import fixture
    from nested_snapshot.benchmark_nested_reasoning import FULL,VERIFY,SCOPE,oracle,actual
    from nested_snapshot.benchmark_proofs_hkb import load_core,OWNER
    from nested_snapshot.nested_reasoning import nested_reason,verify_nested_witnesses

SEEDS={k:tuple(range(s,s+6)) for k,s in [('fit',199101),('cal',199311),('gate',199701),('held',200209)]}
CAPS=(4096,16384,65536)
BASE=('shared','disjoint','guarded','conflicting','sparse_shared','mutual')
NOVEL=('short_shared','inner_shared','guard_sparse','sparse_shared','mutual','conflicting')
STATIC=('memo','prefix','shape_any','shape_strong','shape_unconditional')
MODELS=('compiled','online','online_reset')
LENGTH=8

@dataclass(frozen=True)
class Shape:
    groups:int
    count:int
    guards:int
    shared:int
    compatible:int
    unconditional:int
    longest:int
    compatible_pairs:int
    work:int

def declaration_shape(laws):
    # Caller-supplied typed law declarations only. Actual explicit cost for
    # tokens and pairwise compatible prefix/guard checks; no Map lookup.
    by=defaultdict(list);work=0
    for l in laws:
        work+=2+len(l.path)+(2 if l.guard else 0)+len(l.fit_versions)
        by[l.head].append(l)
    shared=compatible=unconditional=longest=pairs=0
    for lst in by.values():
        for i,a in enumerate(lst):
            for b in lst[i+1:]:
                work+=1
                common=0
                for x,y in zip(a.path,b.path):
                    work+=1
                    if x!=y:break
                    common+=1
                if not common:continue
                shared+=common
                ga,gb=a.guard,b.guard
                # A single functional observed guard cannot have two required
                # values simultaneously. Different guards may co-activate.
                work+=1
                if ga and gb and ga[0]==gb[0] and ga[1]!=gb[1]:continue
                compatible+=common;longest=max(longest,common);pairs+=1
                if ga is None and gb is None:unconditional+=common
    return Shape(len(by),len(laws),sum(l.guard is not None for l in laws),shared,compatible,unconditional,longest,pairs,work)

def context(s,cap):
    return (min(s.count//4,3),0 if s.compatible==0 else 1 if s.longest==1 else 2,
            min(s.guards,3),min(s.compatible_pairs//3,3),bool(s.unconditional),CAPS.index(cap))

def static_mode(method,s):
    if method=='memo':return False
    if method=='prefix':return True
    if method=='shape_any':return bool(s.compatible)
    if method=='shape_strong':return s.longest>=2 or s.compatible_pairs>=3
    if method=='shape_unconditional':return bool(s.unconditional) or s.compatible_pairs>=3 and s.longest>=2
    raise ValueError(method)

def variant(core,seed,regime,width,count,phase):
    # Stable law structure within an episode; abrupt hidden HKB density/
    # observed-guard activation change is not revealed to the policy.
    base={'short_shared':'disjoint','inner_shared':'disjoint','guard_sparse':'guarded','sparse_shared':'shared','mutual':'guarded'}.get(regime,regime)
    w,q,laws=fixture(core,width,count,seed,base)
    if regime=='short_shared':
        laws=tuple(replace(l,path=('m0',l.path[0],l.path[-1])) if l.head=='h' else l for l in laws)
    elif regime=='inner_shared':
        laws=laws+(replace(laws[0],key='inner-extra'),)
    elif regime=='mutual':
        # Two mutually exclusive guards, at most one law each if count2.
        pass
    elif regime=='guard_sparse':
        # Distinct declared guards can co-activate in principle, actual held
        # only one or none observed. No guard truth leaks into selector.
        roles=list(w.roles);facts=list(w.facts);new=[]
        for i,l in enumerate(laws):
            if l.head!='h':new.append(l);continue
            g='guard_unique_'+str(i);roles.append(core.Role(g,'T','T',True));new.append(replace(l,guard=(g,'yes')))
            if not phase and i==3:facts.append(core.Fact('held-guard-'+str(i),SCOPE,'a',g,'yes','external'))
        laws=tuple(new);w=core.Map(dict(w.entities),tuple(roles),tuple(facts))
    if regime=='sparse_shared' and phase:
        # Keep scope nonempty, actual p0 root absent; declaration unchanged.
        w=w.revise(retract=tuple(f.key for f in w.lookup(SCOPE,'a','p0')))
    if regime in ('guarded','mutual') and phase:
        # All guards missing after drift; no negative observation.
        w=w.revise(retract=tuple(f.key for f in w.lookup(SCOPE,'a','g')))
    return w,q,laws

def workloads(core,part):
    families=NOVEL if part=='held' else BASE
    for seed in SEEDS[part]:
        for gi,regime in enumerate(families):
            rng=random.Random(seed*217+gi);count=2 if regime=='mutual' else rng.randint(2,5)
            for cap in CAPS:
                episode=[];declared=None;drift=(seed+gi)%2==0
                for j in range(LENGTH):
                    phase=drift and j>=LENGTH//2
                    width=rng.randint(3,5) if not phase else rng.randint(5,7)
                    if regime in ('guard_sparse','sparse_shared','mutual','guarded') and phase:width=rng.randint(3,5)
                    w,q,laws=variant(core,seed*1000+gi*100+j,regime,width,count,phase)
                    if declared is None:declared=laws
                    else:
                        assert laws==declared
                        laws=declared # caller's same immutable declaration object
                    expect=oracle(w,q,laws)
                    episode.append((w,q,laws,expect))
                yield str(seed),regime,cap,drift,tuple(episode)

@dataclass(frozen=True)
class Receipt:
    verified:bool
    exact:bool
    positive:bool
    status:str
    work:int
    unsafe:bool
    local_work:int
    verify_work:int
    replay_work:int

def solve(case,mode,cap):
    w,q,laws,expect=case
    r=nested_reason(w,q,laws,owner=OWNER,context=SCOPE,expected_generation=w.version,
         expected_scope_version=w.scope_versions[SCOPE],budget=replace(FULL,max_work_units=max(0,cap)),
         memoize=True,shared_prefix=mode)
    used=r.work;vwork=replaywork=0;ok=False
    terminal=r.status in ('fact','conditional_derived','unknown','refused')
    positive=r.status in ('fact','conditional_derived') and r.complete
    if terminal and (not r.status in ('fact','conditional_derived') or positive):
        valid=True
        if positive:
            v=verify_nested_witnesses(w,r,laws,owner=OWNER,verification_budget=replace(VERIFY,max_work_units=min(VERIFY.max_work_units,max(0,cap-used))))
            vwork=v.work;used+=vwork;valid=v.ok
        if valid and used<cap:
            fresh=nested_reason(w,q,laws,owner=OWNER,context=SCOPE,expected_generation=w.version,
                 expected_scope_version=w.scope_versions[SCOPE],budget=replace(FULL,max_work_units=cap-used),
                 memoize=True,shared_prefix=mode)
            replaywork=fresh.work;used+=replaywork
            # Explicit bounded receipt comparison/hash shape cost; no free
            # acceptance when proof construction consumes the cap.
            compare=1+len(r.nodes)+len(r.values)+len(r.view.edges)+len(r.view.slots)
            if compare<=cap-used:
                used+=compare;replaywork+=compare
                ok=fresh==r and fresh.certificate==r.certificate
    # Policy sees only verified status/cost. Oracle not consulted in decision.
    exact=ok and expect[0]!='oracle_bound' and actual(r)==expect
    unsafe=bool(ok and positive and expect[0]!='oracle_bound' and actual(r)!=expect)
    assert used<=cap and not r.execution_permitted and not r.write_permitted and not unsafe
    return Receipt(ok,exact,bool(exact and positive),r.status if ok else 'unresolved',used,unsafe,r.work,vwork,replaywork)

def utility(receipt,cap,fee=0):
    # Actual verified completion, not oracle labels or node visits.
    return float(receipt.verified)-.1*(receipt.work+fee)/cap

def collect(core,part):
    return list(workloads(core,part))

def baseline_run(ep,method,cache,shape=None,extra_shape=False):
    owner,regime,cap,drift,cases=ep
    if shape is None and method.startswith('shape'):shape=declaration_shape(cases[0][2])
    mode=static_mode(method,shape)
    rows=[]
    for i,c in enumerate(cases):
        fee=(shape.work+2 if i==0 and (method.startswith('shape') or extra_shape) else 1)
        if i and (method.startswith('shape') or extra_shape):
            assert c[2] is cases[0][2]
            fee+=1 # immutable same declaration identity check
        key=(id(c),mode,cap-fee)
        if key not in cache:cache[key]=solve(c,mode,cap-fee)
        rows.append((cache[key],fee,mode))
    return rows

def metrics(outputs):
    rr=[z for ep in outputs for z in ep]
    return {'queries':len(rr),'exact':sum(r.exact for r,_,_ in rr),'positive':sum(r.positive for r,_,_ in rr),
            'verified':sum(r.verified for r,_,_ in rr),'work':sum(r.work+f for r,f,_ in rr),
            'fees':sum(f for _,f,_ in rr),'unsafe':sum(r.unsafe for r,_,_ in rr),'prefix':sum(m for _,_,m in rr),
            'statuses':dict(Counter(r.status for r,_,_ in rr))}

def paired_data(episodes,anchor,cache):
    rows=[];work=0
    for ep in episodes:
        owner,regime,cap,drift,cases=ep;shape=declaration_shape(cases[0][2]);base=static_mode(anchor,shape);k=context(shape,cap)
        # No model or exploration when no compatible shared prefix: theorem
        # that prefix setup cannot help if zero compatible active prefix.
        if not shape.compatible:continue
        for i,c in enumerate(cases):
            fee=shape.work+4 if i==0 else 3 # compiled context lookup once, identity check
            pair=[]
            for mode in (base,not base):
                key=(id(c),mode,cap-fee)
                if key not in cache:cache[key]=solve(c,mode,cap-fee)
                pair.append(cache[key]);work+=cache[key].work+fee
            rows.append((k,owner,pair[0],pair[1]))
    return rows,work

def table_fit(fit,cal):
    def group(rows):
        out=defaultdict(list)
        for k,owner,a,b in rows:out[k].append((owner,a,b))
        return out
    f,c=group(fit),group(cal);table=set();audit={};work=0
    for k,data in f.items():
        other=c.get(k,[]);work+=len(data)*4+len(other)*4
        def stat(xs):
            return (len(xs),len({x[0] for x in xs}),sum(a.verified for _,a,b in xs),sum(b.verified for _,a,b in xs),
                    sum(a.work for _,a,b in xs),sum(b.work for _,a,b in xs),
                    sum(a.verified and not b.verified for _,a,b in xs))
        a,b=stat(data),stat(other);audit[str(k)]=(a,b)
        # Strict no prior verified-terminal regression in any paired row, and
        # meaningful >3% actual cost gain in both independent panels.
        if (min(a[0],b[0])>=16 and min(a[1],b[1])>=3 and a[-1]==b[-1]==0
            and a[3]>=a[2] and b[3]>=b[2] and a[5]<.97*a[4] and b[5]<.97*b[4]):
            table.add(k)
    return table,audit,work

def run_online(ep,anchor,table,method,cache):
    # No runtime model fee for empty offline table: exact static dispatch.
    if method=='compiled' and not table:return baseline_run(ep,anchor,cache),0,0
    owner,regime,cap,drift,cases=ep;shape=declaration_shape(cases[0][2]);base=static_mode(anchor,shape);k=context(shape,cap)
    if not shape.compatible:return baseline_run(ep,anchor,cache,shape,not anchor.startswith('shape')),0,0
    if method=='compiled' and k not in table:
        # Amortized one context lookup, no repeated policy fee in fallback.
        out=baseline_run(ep,anchor,cache,shape,not anchor.startswith('shape'))
        r0,fee0,mode0=out[0];fee0+=2
        qkey=(id(cases[0]),mode0,cap-fee0)
        if qkey not in cache:cache[qkey]=solve(cases[0],mode0,cap-fee0)
        out[0]=(cache[qkey],fee0,mode0)
        return out,0,0
    champion=(not base) if k in table else base
    history={False:deque(maxlen=4),True:deque(maxlen=4)};rows=[];switches=resets=0;bad=0;previous=None
    for i,c in enumerate(cases):
        fee=shape.work+4 if i==0 else 2
        assert c[2] is cases[0][2]
        mode=champion
        if method!='compiled':
            # Cheap challenger every fourth query, actual status/work only.
            # No counterfactual execution or oracle in deployment.
            fee+=3
            if i%4==2:mode=not champion
            elif len(history[False])>=2 and len(history[True])>=2:
                fee+=4
                a=sum(history[champion])/len(history[champion])
                b=sum(history[not champion])/len(history[not champion])
                if b>a+.05:champion=not champion;mode=champion;switches+=1
        key=(id(c),mode,cap-fee)
        if key not in cache:cache[key]=solve(c,mode,cap-fee)
        r=cache[key];rows.append((r,fee,mode))
        if method!='compiled':
            observed=utility(r,cap,fee);history[mode].append(observed)
            if mode==champion:
                if not r.verified or (previous is not None and r.work+fee>previous*1.6):bad+=1
                else:bad=0
                previous=r.work+fee
                if method=='online_reset' and bad>=2:
                    champion=base;history={False:deque(maxlen=4),True:deque(maxlen=4)}
                    bad=0;previous=None;resets+=1
            # Learning stores only algorithm aggregate verified status/work;
            # never answer values, proof IDs, HKB state or source evidence.
    return rows,switches,resets

def run(core):
    panels={p:collect(core,p) for p in SEEDS};caches={p:{} for p in SEEDS}
    static={p:{m:[baseline_run(ep,m,caches[p]) for ep in panels[p]] for m in STATIC} for p in ('fit','cal')}
    cal={m:metrics(v) for m,v in static['cal'].items()}
    anchor=max(STATIC,key=lambda m:(cal[m]['exact'],cal[m]['positive'],-cal[m]['work']))
    fd,fw=paired_data(panels['fit'],anchor,caches['fit']);cd,cw=paired_data(panels['cal'],anchor,caches['cal'])
    table,audit,fitwork=table_fit(fd,cd)
    parts={};raw={};drifts={};switch_counts={}
    for part in ('cal','gate','held'):
        outs={m:[baseline_run(ep,m,caches[part]) for ep in panels[part]] for m in STATIC}
        sw={}
        for m in MODELS:
            z=[run_online(ep,anchor,table,m,caches[part]) for ep in panels[part]]
            outs[m]=[a[0] for a in z];sw[m]={'switches':sum(a[1] for a in z),'resets':sum(a[2] for a in z)}
        switch_counts[part]=sw;raw[part]=outs;parts[part]={m:metrics(v) for m,v in outs.items()}
        drifts[part]={m:metrics([v[i][LENGTH//2:] for i,ep in enumerate(panels[part]) if ep[3]]) for m,v in outs.items()}
    candidate=max(MODELS,key=lambda m:(parts['cal'][m]['exact'],parts['cal'][m]['positive'],-parts['cal'][m]['work']))
    g=parts['gate'];group={}
    for i,ep in enumerate(panels['gate']):
        owner,regime,cap,drift,_=ep
        for k in ('owner:'+owner,'regime:'+regime,'cap:'+str(cap),'drift:'+str(drift)):
            z=group.setdefault(k,[0,0]);z[0]+=sum(r.exact for r,_,_ in raw['gate'][anchor][i]);z[1]+=sum(r.exact for r,_,_ in raw['gate'][candidate][i])
    admit=(g[candidate]['exact']>=g[anchor]['exact'] and g[candidate]['positive']>=g[anchor]['positive']
           and all(b>=a for a,b in group.values()) and g[candidate]['work']+fitwork<.98*g[anchor]['work'])
    return {'parts':parts,'drift_second_half':drifts,'switches':switch_counts,'seeds':SEEDS,'caps':CAPS,'episode_length':LENGTH,
           'anchor':anchor,'candidate':candidate,'fit_paired':len(fd),'cal_paired':len(cd),'fit_collection_work':fw,'cal_collection_work':cw,
           'table_fit_work':fitwork,'safe_table_keys':len(table),'candidate_keys':len(audit),'admitted':admit,'selected':candidate if admit else anchor,
           'regressing_groups':{k:v for k,v in group.items() if v[1]<v[0]},
           'oracle_bound':{p:sum(c[3][0]=='oracle_bound' for ep in e for c in ep[4]) for p,e in panels.items()},
           'source_pins':{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).with_name('nested_snapshot') if Path(__file__).with_name('nested_snapshot').exists() else Path(__file__).parent).glob('*.py') if p.name in ('nested_reasoning.py','benchmark_nested_reasoning.py','benchmark_nested_prefix.py','proofs.py','extraction.py')},
           'scope':'detached actual HKB nested memo/prefix; witness and current replay paid; caller law tuple, no HKB support promotion or native authority'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_core(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
