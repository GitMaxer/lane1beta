"""Fresh actual HKB regular recursive continuation vs one-shot/restarts."""
from __future__ import annotations
from dataclasses import replace
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,random
try:
    from .right_recursive_continuation import issue_right_continuation
    from .regular_recursive import certified_regular_read,regular_recursive,verify_regular
    from .recursive_portfolio import recursive_portfolio_read
    from .recursive_reasoning import certified_recursive_read
    from .benchmark_recursive_reasoning import fixture,oracle,FULL,S
    from .benchmark_regular_recursive import scaling
    from .benchmark_recursive_portfolio import background,sem
    from .benchmark_proofs_hkb import load_core,OWNER
    from .hkb_direct import bind_hkb_read
    from .law_catalog import caller_catalog_pin,CatalogBudget
except ImportError:
    from right_recursive_continuation import issue_right_continuation
    from recursive_snapshot.regular_recursive import certified_regular_read,regular_recursive,verify_regular
    from recursive_snapshot.recursive_portfolio import recursive_portfolio_read
    from recursive_snapshot.recursive_reasoning import certified_recursive_read
    from recursive_snapshot.benchmark_recursive_reasoning import fixture,oracle,FULL,S
    from recursive_snapshot.benchmark_regular_recursive import scaling
    from recursive_snapshot.benchmark_recursive_portfolio import background,sem
    from recursive_snapshot.benchmark_proofs_hkb import load_core,OWNER
    from recursive_snapshot.hkb_direct import bind_hkb_read
    from recursive_snapshot.law_catalog import caller_catalog_pin,CatalogBudget

SEEDS=tuple(range(284101,284107))
FAMILIES=('chain','cycle','branch','guarded','narrow_right','empty_seed')
SIZES=(9,27,65)
CAPS=(4096,16384,65536,262144)
POLICIES=('regular','reserved_regular','portfolio','generic','restart_two','restart_three','restart_reserved_two','restart_reserved_three','continue_once','continue_two','continue_three')
CB=CatalogBudget(max_work_units=1000000,max_catalog_laws=1024,max_selected_laws=32,max_dependency_roles=1024,max_dependency_depth=16)

def world_case(binding,core,seed,family,n):
    if family in ('narrow_right','empty_seed','guarded_narrow'):
        es=[(i,i+1) for i in range(n-1)]
        if seed%2:es.append((n-1,0))
        guards=()
        if family=='guarded_narrow':
            es.extend((i,i+2) for i in range(1,n-2))
            guards=tuple((i,'yes' if i%4 else 'no') for i in range(n) if i%5)
        w,q,laws=fixture(core,n,es,direction='right',seed=family!='empty_seed',
                         guarded=family=='guarded_narrow',guards=guards,
                         extra=[('x0','reach','x1','external')] if family=='narrow_right' else ())
    else:w,q,laws=scaling(core,n,family,2+seed%2)
    expect=oracle(w,q,laws)
    bg=(0,24,96)[seed%3];w,laws=background(core,w,laws,bg)
    pin,pc=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S,budget=CB)
    return w,q,laws,pin,pc,expect

def run_case(binding,c,cap,policy):
    w,q,laws,pin,pc,expected=c;room=cap-pc
    if room<1:return {'exact':0,'work':min(pc,cap),'read':0,'verify':0,'controller':0,'stages':0,'paused':0,'unsafe':0}
    reserve=2*room//5 # explicit caller budget reserve, not guarantee
    read=verify=controller=paused=stages=0;result=None;complete=False;op='right_regular';work=0
    if policy=='portfolio':
        r=recursive_portfolio_read(binding,w,pin,q,laws,total_work_units=room,budget=FULL,catalog_budget=CB)
        read=r.read_work;verify=r.verification_work;work=r.work;complete=r.complete;result=r.result;op=r.operator;stages=1
    elif policy=='generic':
        r=certified_recursive_read(binding,w,pin,q,laws,total_work_units=room,budget=FULL,catalog_budget=CB)
        read=r.read_work;verify=r.verification_work;work=r.work;complete=r.complete;result=r.result;op='generic';stages=1
    elif policy=='reserved_regular':
        r=regular_recursive(binding,w,pin,q,laws,budget=replace(FULL,max_work_units=room-reserve),catalog_budget=CB)
        read=r.work;work=read;stages=1
        if r.complete:
            v=verify_regular(binding,w,laws,r,pin=pin,query=q,budget=replace(FULL,max_work_units=room-work),catalog_budget=CB)
            verify=v.work;work+=verify
            if v.ok:result=r;complete=True
    elif policy=='regular':
        r=certified_regular_read(binding,w,pin,q,laws,total_work_units=room,budget=FULL,catalog_budget=CB)
        read=r.read_work;verify=r.verification_work;work=r.work;complete=r.complete;result=r.result;stages=1
    elif policy.startswith('restart'):
        limits=(room//3,room) if policy.endswith('two') else (room//4,room//3,room)
        for limit in limits:
            if complete or work>=room:break
            offer=min(limit,room-work)
            if 'reserved' in policy:
                rr=regular_recursive(binding,w,pin,q,laws,budget=replace(FULL,max_work_units=offer*3//5),catalog_budget=CB)
                used=rr.work;read+=rr.work;stages+=1
                if rr.complete:
                    vv=verify_regular(binding,w,laws,rr,pin=pin,query=q,budget=replace(FULL,max_work_units=offer-used),catalog_budget=CB)
                    used+=vv.work;verify+=vv.work
                    if vv.ok:complete=True;result=rr
                work+=used
                if not complete:paused+=1
            else:
                r=certified_regular_read(binding,w,pin,q,laws,total_work_units=offer,budget=FULL,catalog_budget=CB)
                work+=r.work;read+=r.read_work;verify+=r.verification_work;stages+=1
                if r.complete:complete=True;result=r.result
                else:paused+=1
    else:
        token=object();issue=issue_right_continuation(binding,w,pin,q,laws,token=token,total_work_units=room,
            admission_budget=room-reserve,verification_reserve=reserve,budget=FULL,catalog_budget=CB)
        work=issue.work;read=issue.read_work;controller=issue.controller_work
        if issue.session is not None:
            # Admission is explicit paid setup; stage caps are remaining
            # computation allocations. Initial envelopes include actual setup.
            limits=(room,) if policy.endswith('once') else (max(0,room//3-work),room) if policy.endswith('two') else (max(0,room//4-work),room//3,room)
            s=issue.session
            for i,limit in enumerate(limits):
                if work>=room:break
                method=s.advance_final if i==len(limits)-1 else s.advance
                z=method(w,token=token,budget=min(limit,room-work));stages+=1
                assert z.total_work>=work and z.stage_work==z.total_work-work
                work=z.total_work;read=z.read_work;verify=z.verification_work;controller=z.controller_work
                if z.complete:complete=True;result=z.result;break
                assert z.result is None
                if z.status=='refused':break
                paused+=1
    assert work<=room
    exact=bool(complete and sem(result,op)==expected)
    if complete and not exact:raise AssertionError(('incorrect_certificate',policy,expected,sem(result,op)))
    if not complete:assert result is None
    return {'exact':int(exact),'work':pc+work,'read':read,'verify':verify,'controller':controller,'stages':stages,'paused':paused,'unsafe':0,'_certificate':result.certificate if complete and op=='right_regular' else None}

def stats(rows):
    return {p:{k:sum(z[3][p][k] for z in rows) for k in ('exact','work','read','verify','controller','stages','paused','unsafe')}|{'queries':len(rows)} for p in POLICIES}

def panel(binding,core,seeds,families,sizes):
    rows=[];parity=Counter()
    for seed in seeds:
        for family in families:
            for n in sizes:
                c=world_case(binding,core,seed,family,n);version=c[0].version
                for cap in CAPS:
                    a={p:run_case(binding,c,cap,p) for p in POLICIES}
                    assert c[0].version==version
                    for p in ('continue_once','continue_two','continue_three'):
                        left=a[p].get('_certificate');right=a['reserved_regular'].get('_certificate')
                        if left is not None and right is not None:
                            parity[p+'_paired']+=1;parity[p+'_same']+=left==right
                            assert left==right
                    for x in a.values():x.pop('_certificate',None)
                    rows.append((family,n,cap,a,seed))
    regressions={}
    for name in ('two','three'):
        groups={}
        for family,n,cap,arm,seed in rows:
            for k in ('family:'+family,'size:'+str(n),'cap:'+str(cap),'owner:'+str(seed)):
                z=groups.setdefault(k,[0,0]);z[0]+=arm['restart_reserved_'+name]['exact'];z[1]+=arm['continue_'+name]['exact']
        regressions[name]={k:v for k,v in groups.items() if v[1]<v[0]}
    return {'summary':stats(rows),'by_cap':{str(c):stats([z for z in rows if z[2]==c]) for c in CAPS},
            'by_family':{f:stats([z for z in rows if z[0]==f]) for f in families},
            'by_size':{str(n):stats([z for z in rows if z[1]==n]) for n in sizes},
            'seeds':seeds,'sizes':sizes,'caps':CAPS,'exact_producer_certificate_parity':dict(parity),'reserved_restart_regressions':regressions}

def run(core):
    binding=bind_hkb_read(core.read)
    primary=panel(binding,core,SEEDS,FAMILIES,SIZES)
    confirm=panel(binding,core,tuple(range(294101,294105)),(*FAMILIES,'guarded_narrow'),(13,35,81))
    return primary|{'confirmation':confirm,'source_sha256':sha256(Path(__file__).with_name('right_recursive_continuation.py').read_bytes()).hexdigest(),
            'source_pins':{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).with_name('recursive_snapshot') if Path(__file__).with_name('recursive_snapshot').exists() else Path(__file__).parent).glob('*.py') if p.name in ('regular_recursive.py','recursive_reasoning.py','recursive_portfolio.py','law_catalog.py','hkb_direct.py','slot_signatures.py')},
            'scope':'actual pinned immutable HKB right-linear product grammar; retained private producer generator; independent full current closure certificate mandatory; no partial value, HKB write/native authority'}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_core(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
