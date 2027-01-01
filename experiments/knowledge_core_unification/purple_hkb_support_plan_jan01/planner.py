"""Finite source support planning on coordinates, never target/held labels.

Experimental CPU MILP feasibility on source metadata only. An exact feasible
witness gets independent post-solve rank and coverage checks. Solver timeout
or numerical search exhaustion is UNKNOWN, not globally impossible.
"""
from itertools import product
from time import perf_counter
from hashlib import sha256
import numpy as np
from ..purple_hkb_triple_route_jan01.routes import WHOLE,all_cells,descriptor,mask_for,full_support,support_report
from ..purple_hkb_triple_route_jan01.scope import design,certify_rows,structural_upper,fit_cells
PARTS=('fit','cal','guard')

def meta(tape,guard,i,route,v):
    return {'fit':fit_cells(tape,i,route,v),'cal':fit_cells(tape,i,route,v,'validate'),
            'guard':fit_cells(guard,i,route,v,'validate')}

def coords(x):return {tuple(map(int,z)) for z in x}
def arr(x):return np.asarray(sorted(x),dtype=int).reshape(-1,6)
def requirements(cells,axes):
    req=[(k,(int(z),))for k in range(6)for z in sorted(set(cells[:,k]))]
    if len(axes)>1:req += [(6,q)for q in sorted({tuple(int(x[k])for k in axes)for x in cells})]
    return req
def has(cell,req,axes):
    k,q=req
    return tuple(cell[j]for j in axes)==q if k==6 else cell[k]==q[0]
def missing(x,req,axes):return [r for r in req if not any(has(z,r,axes)for z in x)]
def witness(lib,fam,i,route,v,current,picked):
    cells=all_cells(i,route,v);D=design(lib,fam,cells);upper=structural_upper(lib,fam,cells);metrics={};ok=True
    for part in PARTS:
        x=arr(coords(current[part])|set(picked[part]))
        _,p=certify_rows(D,design(lib,fam,x),upper)if len(x)else (None,{'ok':False})
        sup=support_report(x,i,route,v)
        count=len(x);passed=count>=((8 if route==WHOLE else 6)if part=='fit'else 12)and p['ok']and(part=='fit'or sup['full'])
        ok=ok and passed;metrics[part]=dict(ok=bool(passed),count=count,rank=p,support=sup)
    return bool(ok),metrics

def plan(lib,fam,i,route,v,current,pool,budget,seed,method='milp',max_rounds=16):
    assert set(budget)==set(PARTS)and all(type(x)is int and x>=0 for x in budget.values())
    t=perf_counter();cells=all_cells(i,route,v);allowed=coords(cells);axes,_=descriptor(route);req=requirements(cells,axes)
    cur={p:coords(current[p])for p in PARTS};pool=sorted(set(map(tuple,pool)))
    assert not(set(pool)&set.union(*cur.values())) and set(pool)<=allowed
    assert sum(map(len,cur.values()))==len(set.union(*cur.values()))and set.union(*cur.values())<=allowed
    missing_req={p:[] if p=='fit' else missing(cur[p],req,axes)for p in PARTS}
    # Each joint category needs a distinct coordinate in each independent
    # cal/guard source partition. Existing other-partition cells unavailable.
    min_count={p:max(0,((8 if route==WHOLE else 6)if p=='fit'else max(12,len([r for r in req if r[0]==6])))-len(cur[p]),
                           len([r for r in missing_req[p]if r[0]==6]))for p in PARTS}
    def finish(state,picked=None,**extra):return dict(state=state,method=method,picked=picked or {p:[]for p in PARTS},min_count=min_count,
                      allowed=len(allowed),current={p:len(cur[p])for p in PARTS},pool=len(pool),missing_joint={p:[r[1]for r in missing_req[p]if r[0]==6]for p in PARTS},
                      budget=budget,wall_ms=(perf_counter()-t)*1000,**extra)
    if sum(min_count.values())>len(pool):return finish('infeasible_capacity',reason='disjoint count/joint lower bound')
    if sum(budget.values())>len(pool):return finish('infeasible_budget',reason='fixed acquisition count exceeds eligible source pool')
    if any(budget[p]<min_count[p]for p in PARTS):return finish('infeasible_budget',reason='fixed allocation below necessary lower bound')
    conflicts=[]
    for r in (q for q in req if q[0]==6):
        need=sum(r in missing_req[p]for p in ('cal','guard'));avail=sum(has(c,r,axes)for c in pool)
        if need>avail:conflicts.append((r[1],need,avail))
    if conflicts:return finish('infeasible_capacity',reason='joint category lacks disjoint source slots',conflicts=conflicts)
    if any(not any(has(c,r,axes)for c in pool)for p in ('cal','guard')for r in missing_req[p]):
        return finish('infeasible_capacity',reason='marginal/category absent from eligible pool')
    if hasattr(lib,'current')and not lib.current(fam):return finish('source_prior_stale',reason='current source prior required')
    D=design(lib,fam,cells);_,struct=certify_rows(D,D,structural_upper(lib,fam,cells))
    if not struct['ok']:return finish('scope_design_not_certifiable',reason='current source prior cannot certify allowed rowspace',proof=struct)
    rng=np.random.default_rng(seed);picked={p:[] for p in PARTS}
    if method=='passive':
        order=[pool[int(j)]for j in rng.permutation(len(pool))]
        pos=0
        for p in PARTS:picked[p]=order[pos:pos+budget[p]];pos+=budget[p]
        ok,m=witness(lib,fam,i,route,v,current,picked);return finish('feasible'if ok else'unsupported',picked,proof=m)
    if method=='greedy':
        # Strong metadata-only baseline, favors unmet joint/marginal support
        # and robust rank/conditioning globally. No solver lookahead.
        remaining=pool.copy()
        for p in ('cal','guard','fit'):
            for _ in range(budget[p]):
                seen=cur[p]|set(picked[p]);need=missing(seen,req,axes)if p!='fit'else []
                ranked=[]
                for c in remaining:
                    a=design(lib,fam,arr(seen|{c}));s=np.linalg.svd(a,compute_uv=False)
                    r=int(np.sum(s/s[0]>=1e-4))if s[0]else 0;cond=float(s[r-1]/s[0])if r else 0
                    ranked.append(((sum(q[0]==6 and has(c,q,axes)for q in need),sum(has(c,q,axes)for q in need),r,cond),c))
                _,c=max(ranked);remaining.remove(c);picked[p].append(c)
        ok,m=witness(lib,fam,i,route,v,current,picked);return finish('feasible'if ok else'unsupported',picked,proof=m)
    assert method=='milp'
    try:from scipy.optimize import milp,Bounds,LinearConstraint
    except ImportError:return finish('unknown_solver_unavailable',reason='optional experimental SciPy not installed')
    n=len(pool);N=3*n;rows=[];lo=[];hi=[]
    def add(idx,a,b):
        x=np.zeros(N);x[list(idx)]=1;rows.append(x);lo.append(a);hi.append(b)
    for k in range(n):add((j*n+k for j in range(3)),0,1)
    for j,p in enumerate(PARTS):
        add(range(j*n,(j+1)*n),budget[p],budget[p])
        for r in missing_req[p]:add((j*n+k for k,c in enumerate(pool)if has(c,r,axes)),1,np.inf)
    # Deterministic objective solely on coordinates and partition tag.
    cost=np.asarray([int.from_bytes(sha256(bytes(c)+p.encode()+seed.to_bytes(8,'little')).digest()[:4],'little')/2**32 for p in PARTS for c in pool])
    attempts=[]
    for _ in range(max_rounds):
        if not n:
            ok,m=witness(lib,fam,i,route,v,current,picked);return finish('feasible'if ok else'unsupported',picked,proof=m,attempts=attempts)
        r=milp(cost,integrality=np.ones(N),bounds=Bounds(0,1),constraints=LinearConstraint(np.asarray(rows),lo,hi),options={'time_limit':2.0,'mip_rel_gap':0.0})
        if r.status==2:
            return finish('infeasible_metadata'if not attempts else'no_feasible_witness',reason='exact discrete coverage/count constraints'if not attempts else'bounded rank witness exclusions',attempts=attempts)
        if r.x is None:return finish('unknown_solver',reason=str(r.message),attempts=attempts)
        picked={p:[c for k,c in enumerate(pool)if r.x[j*n+k]>.5]for j,p in enumerate(PARTS)}
        assert all(len(picked[p])==budget[p]for p in PARTS)and sum(map(len,picked.values()))==len(set.union(*(set(v)for v in picked.values())))
        ok,m=witness(lib,fam,i,route,v,current,picked)
        attempts.append(dict(status=int(r.status),ok=ok,failed=[p for p in PARTS if not m[p]['ok']]))
        if ok:return finish('feasible',picked,proof=m,attempts=attempts)
        # Exclude exact failed subset, not an approximated continuous span.
        # Since fixed allocation, this is valid even for ill-conditioning.
        for j,p in enumerate(PARTS):
            if not m[p]['ok']:
                if not picked[p]:return finish('unknown_rank',picked,proof=m,attempts=attempts)
                add((j*n+pool.index(c)for c in picked[p]),0,len(picked[p])-1)
    return finish('unknown_rank',picked,proof=m,attempts=attempts)

def plan_cap(lib,fam,i,route,v,current,pool,cap,seed,max_allocations=32):
    """Minimum observed feasible support plan under a total source budget cap.
    The equal-allocation experiment uses plan() directly; this helper does not
    waste available capacity just because a maximum budget exceeds the pool.
    """
    t=perf_counter();base=plan(lib,fam,i,route,v,current,pool,{p:0 for p in PARTS},seed)
    if base['state'] in ('feasible','infeasible_capacity','scope_design_not_certifiable','source_prior_stale'):
        return dict(state=base['state'],cap=cap,result=base,attempts=1,wall_ms=(perf_counter()-t)*1000)
    floor=base['min_count'];history=[];tries=0
    for total in range(sum(floor.values()),min(cap,len(pool))+1):
        for f in range(floor['fit'],total-floor['cal']-floor['guard']+1):
            for c in range(floor['cal'],total-f-floor['guard']+1):
                g=total-f-c
                if g<floor['guard']:continue
                if tries>=max_allocations:return dict(state='unknown_allocation_cap',cap=cap,attempts=tries,history=history,wall_ms=(perf_counter()-t)*1000)
                b=dict(fit=f,cal=c,guard=g);q=plan(lib,fam,i,route,v,current,pool,b,seed);tries+=1
                history.append(dict(budget=b,state=q['state']))
                if q['state'] in ('feasible','infeasible_capacity','scope_design_not_certifiable','source_prior_stale'):
                    return dict(state=q['state'],cap=cap,result=q,attempts=tries,history=history,wall_ms=(perf_counter()-t)*1000)
    return dict(state='no_metadata_witness_under_cap',cap=cap,attempts=tries,history=history,min_count=floor,wall_ms=(perf_counter()-t)*1000)

def plan_hybrid(lib,fam,i,route,v,current,pool,budget,seed):
    """Metadata-only greedy-first certified witness, exact discrete fallback.
    No source acquisition/outcome is queried between methods. Return unknown
    if neither produces independently certified scope support.
    """
    t=perf_counter();g=plan(lib,fam,i,route,v,current,pool,budget,seed,'greedy')
    if g['state']=='feasible' or g['state']!='unsupported':
        return dict(state=g['state'],selected='greedy'if g['state']=='feasible'else None,result=g,wall_ms=(perf_counter()-t)*1000)
    m=plan(lib,fam,i,route,v,current,pool,budget,seed,'milp')
    return dict(state=m['state'],selected='milp'if m['state']=='feasible'else None,result=m,greedy=g,wall_ms=(perf_counter()-t)*1000)
