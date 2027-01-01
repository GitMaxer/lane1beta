"""Actual HKB source support repair, matched independent acquisition budget."""
import json,sys,gc
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write,Revoke
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build,variant,authored
from ..purple_hkb_transfer_prior_jan01.prior import learn
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_active_calibration_jan01.fixture import Address,author
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_mixed_transfer_jan01.gate import Gate as Fixed
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slot
from ..purple_hkb_triple_route_jan01.fixture import build_triple
from ..purple_hkb_triple_route_jan01.routes import ALL,HIDDEN,descriptor,mask_for,side
from ..purple_hkb_triple_route_jan01.lookup import discover
from ..purple_hkb_triple_route_jan01.bench import init,measured,exact_off_domain
from ..purple_hkb_triple_route_jan01.control import local_given_route,tree_lookup
from .planner import plan,plan_cap,meta,PARTS,coords

def tag(seed,part,z):return f'w{seed}-support-{part}-'+''.join(map(str,z))
def ids(seed,part,z):return tuple(f'{tag(seed,part,z)}-{j}'for j in range(4))

@dataclass(frozen=True,slots=True)
class Eligibility:
    target:object
    guard:object
    target_token:object
    guard_token:object
    pool:tuple
    digest:str
def issue_pool(b,g,pool):
    pool=tuple(sorted(set(map(tuple,pool))));seed=b.w.seed
    for p in PARTS:
        owner=b.guard.owner if p=='guard'else b.gate.owner
        prefix=f'w{seed}-independent-support-{p}'
        for z in pool:
            assert all(i in owner._anchors for i in ids(seed,p,z)), 'unregistered candidate entity'
            assert all(f"{tag(seed,p,z)}-event-{j}.{prefix}-{grp}" not in owner._atlas._heads for j in range(3)for grp in ('red','blue')), 'candidate source already has history'
    h=sha256(bytes(n for z in pool for n in z)).hexdigest()
    return Eligibility(b.gate,b.guard,g.tape.token,g.guard.token,pool,h)
def validate_pool(b,g,receipt,picked):
    assert receipt.target is b.gate and receipt.guard is b.guard and receipt.target_token is g.tape.token and receipt.guard_token is g.guard.token,'stale/foreign eligibility'
    assert sha256(bytes(n for z in receipt.pool for n in z)).hexdigest()==receipt.digest
    cells=[tuple(z)for p in PARTS for z in picked[p]]
    assert len(cells)==len(set(cells))and set(cells)<=set(receipt.pool),'outside eligible/disjoint source pool'

def reserved(seed,fa,fb,hidden,enriched=True):
    """Fixture reserves identities of metadata-eligible unused cells, not facts.
    All fit/cal/guard owners disjoint; labels authored only after selection."""
    b=build_triple(seed,fa,fb,hidden,'structured',enriched)
    used={s.cell for ss in (b.fit,b.cal,b.guard_samples,b.held)for s in ss}
    pool=[tuple(map(int,z))for z in ALL if slot(z)==0 and tuple(z)not in used]
    t=perf_counter();o=KnowledgeBody(f'support-target-{seed}',[i for s in b.fit+b.cal for i in s.ids]+[j for z in pool for p in ('fit','cal')for j in ids(seed,p,z)],SCHEMA,deep_limit=4096)
    b.w.install(o,b.fit,(0,1,2),f'w{seed}-fit');b.w.install(o,b.cal,(0,1,2),f'w{seed}-cal');PersistentAtlas.attach(o);b.gate=TapeGate(o);b.build_ms=(perf_counter()-t)*1000
    t=perf_counter();q=KnowledgeBody(f'support-guard-{seed}',[i for s in b.guard_samples for i in s.ids]+[j for z in pool for j in ids(seed,'guard',z)],SCHEMA,deep_limit=4096)
    b.w.install(q,b.guard_samples,(0,1,2),f'w{seed}-guard-cal');PersistentAtlas.attach(q);b.guard=TapeGate(q);b.guard_build_ms=(perf_counter()-t)*1000
    gc.collect();return b,pool

def child(samples,route,v):return [s for s in samples if slot(s.cell)==0 and side(s.cell,route)==v]
def remove_plan(b,route,v,pool):
    """Deterministic metadata-only challenge: thin fit and remove two joint
    categories in each cal/guard with eligible fresh source capacity. No
    held response or existing target outcome used to choose removed source."""
    axes,_=descriptor(route);key=lambda z:tuple(z[k]for k in axes)
    cp=[z for z in pool if side(z,route)==v];avail={}
    for z in cp:avail[key(z)]=avail.get(key(z),0)+1
    ff=sorted(child(b.fit,route,v),key=lambda s:s.cell)
    # Keep four fixed categorical observations. Min fit count remains unmet.
    drop={'fit':ff[4:],'cal':[],'guard':[]};chosen={}
    for p,samples in [('cal',b.cal),('guard',b.guard_samples)]:
        ss=child(samples,route,v);keys=sorted({key(s.cell)for s in ss if avail.get(key(s.cell),0)>0})
        # Deliberately let different independent partitions compete for
        # shared eligible joint slots where two new witnesses exist.
        if p=='guard':keys.sort(key=lambda k:(k not in chosen['cal']or avail[k]<2,k))
        else:keys.sort(key=lambda k:(avail[k]<2,k))
        keep=keys[:2]
        if p=='guard':keep=[k for k in keys if k not in chosen['cal']or avail[k]>=2][:2]
        assert len(keep)==2,(p,keys,avail)
        chosen[p]=keep;drop[p]=[s for s in ss if key(s.cell)in keep]
    return drop,chosen

def revoke_drop(b,g,drop):
    n=0;affected=[]
    for p,samples in drop.items():
        owner=b.guard.owner if p=='guard'else b.gate.owner
        prefix=f'w{b.w.seed}-'+('guard-cal'if p=='guard'else p)
        ops=[Revoke(_receipt(owner._active[s.tag+'-event-2.'+prefix+'-red'][0]))for s in samples]
        for j in range(0,len(ops),60):
            a,_=g.transact('guard'if p=='guard'else'target',ops[j:j+60]);affected.extend(a)
        n+=len(ops)
    return n,affected

def authored_new(b,z,part,fa,fb,route,mode):
    tag0=''.join(map(str,z));a=Address(z,'fit'if part=='fit'else'validate',tag0)
    s=author(b.w,a,DOMAINS[0],'structured')
    fam=side(z,route);mat=variant(b.w,fa if fam==0 else fb,'related')
    s=authored(b.w,s,mat,'random'if mode=='conflict'else'related',a.part,'support-'+part)
    assert s.ids==ids(b.w.seed,part,z)
    return s

def packet_list(b,s,part,revision=0,final_only=False):
    prefix=f'w{b.w.seed}-independent-support-{part}';ops=[]
    for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
        if final_only and j!=2:continue
        for group in ('red','blue'):
            if final_only and group!='red':continue
            p=paired(s.tag+'-event-'+str(j),prefix+'-'+group,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=('lab',s.context,s.time-2+j),revision=revision)
            ops.append(Write(p,None if revision==0 else revision-1))
    return ops

def acquire(b,g,picked,fa,fb,route,mode):
    out={};ops_n=0
    for p in PARTS:
        out[p]=[authored_new(b,tuple(z),p,fa,fb,route,mode)for z in picked[p]];ops=[op for s in out[p]for op in packet_list(b,s,p)]
        for j in range(0,len(ops),60):
            affected,_=g.transact('guard'if p=='guard'else'target',ops[j:j+60]);assert not affected
        ops_n+=len(ops)
    return out,ops_n

def stress_pool(lib,fam,route,v,current,pool,budget,seed):
    """Preregistered metadata-selected counterexample search; never target
    labels or held outcomes. Restrict collector availability to a witness
    plus 2-4 distractors. Compare strongest greedy before authoring.
    This is adversarial stress, not random prevalence or tuning of output."""
    t=perf_counter();base=plan(lib,fam,0,route,v,current,pool,budget,seed,'milp')
    if base['state']!='feasible':return pool,dict(state='base infeasible',wall_ms=(perf_counter()-t)*1000)
    core={z for xs in base['picked'].values()for z in xs};rest=sorted(set(pool)-core);rng=np.random.default_rng(seed+1907)
    for n in range(32):
        k=min(len(rest),2+n%3);extra=[rest[int(j)]for j in rng.choice(len(rest),k,replace=False)] if k else []
        p=sorted(core|set(extra));q=plan(lib,fam,0,route,v,current,p,budget,seed,'greedy')
        if q['state']=='unsupported':
            a=plan(lib,fam,0,route,v,current,p,budget,seed,'milp')
            if a['state']=='feasible':return p,dict(state='greedy metadata counterexample',attempts=n+1,pool_before=len(pool),pool_after=len(p),wall_ms=(perf_counter()-t)*1000)
    return pool,dict(state='no counterexample in bound',attempts=32,wall_ms=(perf_counter()-t)*1000)

def run_arm(seed,fa,fb,lib,hidden,method,v,mode,budget):
    b,pool=reserved(seed,fa,fb,hidden);g,r=init(b,lib)
    if descriptor(g.layout(0))!=descriptor(hidden)or g.state.handles[1-v]is None:
        return dict(skipped='initial route/sibling not qualified',initial=r['route'],active=r['split']['active'],preselected=r['split']['preselected'],guard=r['split']['guard'])
    route=g.layout(0);old=g.state.handles;fam=g.row(v)[3] if old[v] is not None else r['split']['preselected'][str((0,route,v))];pre=g.predictions(ALL);outside=~mask_for(ALL,0,route,v)
    drop,missing=remove_plan(b,route,v,pool);dropped,affected=revoke_drop(b,g,drop)
    assert affected==([v]if old[v]is not None else [])and (old[v]is None or not old[v].current()) and all(g.state.handles[j]is h and h.current()for j,h in enumerate(old)if h is not None and j!=v)
    check=g.admit([0],force_layout=True,only=[v]);assert g.state.handles[v]is None
    np.testing.assert_array_equal(g.predictions(ALL[outside]),pre[outside])
    current=meta(g.tape,g.guard,0,route,v);p0=[z for z in pool if side(z,route)==v];stress=None
    if mode=='allocation_stress':p0,stress=stress_pool(lib,fam,route,v,current,p0,budget,seed+2217)
    tick=issue_pool(b,g,p0)
    p=plan(lib,fam,0,route,v,current,p0,budget,seed+2217,method)
    # All actual held answer measurement starts after predeclared metadata
    # plan selection; the planner and author receive no held answers.
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem)
    before=measured(b,mem,q,g)
    if not any(p['picked'].values()) or method=='milp' and p['state']!='feasible':return dict(plan=p,drop=dropped,before=before,skipped='no acquisition permitted',missing=missing)
    assert sum(map(len,p['picked'].values()))==sum(budget.values())
    validate_pool(b,g,tick,p['picked'])
    assert g.state.library is lib and lib.current(fam),'source prior changed before acquisition'
    bad={k:list(v)for k,v in p['picked'].items()};bad['fit'].append(next(iter(bad['cal'])))
    try:validate_pool(b,g,tick,bad)
    except AssertionError:pass
    else:raise AssertionError('duplicate witness eligibility accepted')
    t=perf_counter();new,acq=acquire(b,g,p['picked'],fa,fb,route,mode);acq_ms=(perf_counter()-t)*1000
    try:validate_pool(b,g,tick,p['picked'])
    except AssertionError:pass
    else:raise AssertionError('stale eligibility accepted')
    rr=g.admit([0],force_layout=True,only=[v]);np.testing.assert_array_equal(g.predictions(ALL[outside]),pre[outside])
    assert all(g.state.handles[j]is h and h.current()for j,h in enumerate(old)if h is not None and j!=v)
    after=measured(b,mem,q,g);rec=g.state.handles[v]is not None
    if mode=='conflict':assert not rec
    # Actual strong bounded lookup controls and exact flat/target-only control
    # share the same post-acquisition source, with no route selected on held.
    route2,lup2=discover(g.tape,lib,max_arity=2);g2,r2=init(b,lib,route_subset=route2,max_arity=2,work_cap=30_000_000-lup2['work'])
    route3,lup3=discover(g.tape,lib,max_arity=3);g3,r3=init(b,lib,route_subset=route3,work_cap=30_000_000-lup3['work'])
    fixed=Fixed(b.gate,b.guard,lib);f=fixed.admit()
    outputs=dict(pair_lookup=measured(b,mem,q,g2),triple_lookup=measured(b,mem,q,g3),fixed=measured(b,mem,q,fixed,'fixed'))
    # Thin fit can prevent discovery of both leaves; old layout is trusted
    # prior capability, never recomputed from held answers. Fresh discovery
    # is intentionally granted exactly same current source budget.
    lcs=local_given_route(g.tape,g.guard,route,seed);tr=tree_lookup(g.tape,g.guard)
    result=dict(plan=p,allocation_stress=stress,drop=dropped,missing=missing,before=before,acq=acq,acq_ms=acq_ms,after=after,recovered=rec,heap=g.size(),joint_heap=rr['joint_heap'],
                preserved=True,eligibility_digest=tick.digest,eligibility_duplicate_and_stale_refused=True,initially_active=old[v]is not None,old_handle_stale=old[v]is None or not old[v].current(),lookup=outputs,lookup_work=dict(pair=lup2['work']+r2['split']['work'],triple=lup3['work']+r3['split']['work']),
                local_controls=lcs,tree_lookup=tr,off_scope=exact_off_domain(g),target_check=exact_tape(g.tape,True),guard_check=exact_tape(g.guard,True),
                target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard),current_counts={p:len(x)for p,x in current.items()})
    if rec:
        # Revoke first newly acquired source receipt; prove local invalidation
        # and explicit ABA. Recovery may retain support via redundant rows.
        s=new['guard'][0];sid=s.tag+'-event-2.'+f'w{seed}-independent-support-guard-red';old1=g.state.handles;pre1=g.predictions(ALL)
        a,_=g.transact('guard',[Revoke(_receipt(b.guard.owner._active[sid][0]))]);assert a==[v]and not old1[v].current()
        retry=g.admit([0],force_layout=True,only=[v]);revoked=g.state.handles[v]is None
        g.transact('guard',packet_list(b,s,'guard',1,True));g.admit([0],force_layout=True,only=[v]);assert g.state.handles[v]is not None and not old1[v].current()
        for j,h in enumerate(old1):
            if h is not None and j!=v:assert g.state.handles[j]is h and h.current()
        # Guard-only revoke does not refit target operator.
        np.testing.assert_array_equal(g.predictions(ALL),pre1)
        result['revoke_restore']=dict(affected=a,revoked=revoked,old_stale=True,exact_all=True,actual=measured(b,mem,q,g))
    return result

def run(rep,idx=0,mode='structured',v=0,budget=None):
    if budget is None:budget={'fit':4,'cal':3,'guard':3}
    sa,sb=rep+1,rep+11;fa,fb=family(sa),family(sb)
    ba=[build(sa,fa,'related','anchor'),build(sa+2,fa,'related','validation'),build(sa+6,fa,'related','validation')]
    bb=[build(sb,fb,'related','anchor'),build(sb+2,fb,'related','validation'),build(sb+6,fb,'related','validation')]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb);lib=make((pa,pb));sa_m=source_summary(ba,pa,ra);sb_m=source_summary(bb,pb,rb)
    hidden=HIDDEN[idx]
    if mode=='rare':
        b,pool=reserved(rep+21,fa,fb,hidden);x=meta(b.gate.tape,b.guard.tape,0,hidden,0);p=[z for z in pool if side(z,hidden)==0]
        r=plan(lib,0,0,hidden,0,x,p,budget,rep,'milp');flex=plan_cap(lib,0,0,hidden,0,x,p,sum(budget.values()),rep)
        return dict(rep=rep,mode=mode,hidden=hidden,rare=r,flexible_cap=flex,source_a=sa_m,source_b=sb_m,actual_source_no_acquisition=True,counts={p:len(y)for p,y in x.items()})
    arms={}
    for method in ('milp','greedy','passive'):
        arms[method]=run_arm(rep+21,fa,fb,lib,hidden,method,v,mode,budget)
        print(json.dumps(dict(progress=rep,method=method,plan=arms[method].get('plan',{}).get('state'),recovered=arms[method].get('recovered'),after=arms[method].get('after'))),file=sys.stderr,flush=True)
        gc.collect()
        if arms[method].get('skipped')=='initial route/sibling not qualified':break
    return dict(rep=rep,mode=mode,hidden=hidden,child=v,budget=budget,arms=arms,source_a=sa_m,source_b=sb_m)
if __name__=='__main__':
    rep=int(sys.argv[1]);idx=int(sys.argv[2])if len(sys.argv)>2 else 0;mode=sys.argv[3]if len(sys.argv)>3 else 'structured';v=int(sys.argv[4])if len(sys.argv)>4 else 0
    print(json.dumps(run(rep,idx,mode,v)),flush=True)
