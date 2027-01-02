"""Actual HKB central linear recursion with current independent full closure."""
from dataclasses import replace
from itertools import product
import random
from .test_multi_root_regular import hc
from .benchmark_recursive_reasoning import FULL,S,oracle,actual
from .proofs import Query
from .law_catalog import caller_catalog_pin
from .recursive_reasoning import certified_recursive_read,verify_recursive
from .central_linear_recursive import certified_central_linear_read

def fixture(h,n,edges,*,guarded=False,guards=(),terminal=True,extra=(),qrole='h'):
    entities={f'x{i}':'T' for i in range(n)}|{'yes':'Flag','no':'Flag'}
    roles=tuple(h.Role(p,'T','T',False) for p in ('h','k','p','q','t','u'))+(h.Role('g','T','Flag',True),)
    rows=[(f'x{a}',p,f'x{b}',f's{i%7}') for i,(a,p,b) in enumerate(edges)]+[(f'x{a}','g',v,'actual-guard') for a,v in guards]+list(extra)
    w=h.Map(entities,roles,tuple(h.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows)))
    laws=[h.Law('fold',('k',),'h'),h.Law('central',('p','h','q'),'k',guard=('g','yes') if guarded else None)]
    if terminal:laws+=[h.Law('terminal',('t',),'h'),h.Law('terminal2',('u',),'k')]
    return w,Query('x0',qrole),tuple(laws)

def solve(b,w,q,laws,method='shared',cap=1000000):
    p,_=caller_catalog_pin(b,w,laws,owner='central-owner',context=S)
    return certified_central_linear_read(b,w,p,q,laws,method=method,total_work_units=cap,budget=FULL),p

def check(b,w,q,laws):
    expected=oracle(w,q,laws);out=[]
    for method in ('shared','scalar'):
        a,p=solve(b,w,q,laws,method);assert a.complete,a.reason;assert actual(a.result)==expected
        assert verify_recursive(b,w,laws,a.result,pin=p,query=q,budget=FULL,completeness_mode='closure').ok
        for m in ('delta','dirty_scan','scan'):
            z=certified_recursive_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL,method=m);assert z.complete,z.reason
            assert actual(z.result)==expected and z.result.demand_keys==a.result.demand_keys and z.result.missing_guards==a.result.missing_guards
        out.append(a)
    return out[0],p

def test_matched_nested_prefix_suffix_not_plain_reachability(hc):
    h,b=hc;w,q,laws=fixture(h,8,[(0,'p',1),(1,'p',2),(2,'t',4),(4,'q',5),(5,'q',6),(6,'q',7),(1,'t',3),(3,'q',0)],extra=(('x0','h','x1','direct'),))
    a,p=check(b,w,q,laws);assert actual(a.result)==('conditional_derived',{'x0':'conditional_law','x1':'observed','x6':'conditional_law'})
    n=a.result.nodes[dict(a.result.values)['x6']];assert n.rank>=4
    assert not verify_recursive(b,w,laws,replace(a.result,values=a.result.values[:-1]),pin=p,query=q,budget=FULL,completeness_mode='closure').ok
    for cap in (0,1,16,a.work//2,a.work-1):
        x,_=solve(b,w,q,laws,cap=cap);assert not x.complete and x.result is None and x.work<=cap
    assert solve(b,w,q,laws,cap=a.work)[0].complete

def test_no_self_support_and_alternative_guard_conflict(hc):
    h,b=hc;edges=[(0,'p',1),(1,'p',0),(0,'q',1),(1,'q',0)];w,q,laws=fixture(h,4,edges,terminal=False);a,p=check(b,w,q,laws);assert a.status=='unknown'
    w,q,laws=fixture(h,4,edges,terminal=False,extra=(('x1','h','x2','ground'),('x2','q','x3','suffix')),guarded=True,guards=((0,'yes'),));a,p=check(b,w,q,laws);assert actual(a.result)[1]=={'x3':'conditional_law'} and a.result.missing_guards==(('x1','g'),)
    n=w.revise(add=(h.Fact('clash',S,'x0','g','no','contrary'),));z,_=solve(b,n,q,laws);assert not z.complete and z.status=='refused'
    laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws);n=w.revise(add=(h.Fact('actualnew',S,'x3','q','x2','actual'),));z,_=solve(b,n,q,laws);assert not z.complete and z.reason=='stale_law'
    bad=(*laws,h.Law('nonlinear',('k','k'),'h'));z,_=solve(b,w,q,bad);assert not z.complete and z.status=='ineligible'

def test_fresh_mixed_multiple_productions(hc):
    h,b=hc
    for i in range(32):
        rng=random.Random(26150961+i*101);n=rng.randrange(3,8);edges=[(a,p,z) for a,p,z in product(range(n),('p','q','t','u'),range(n)) if rng.random()<.14]
        w,q,laws=fixture(h,n,edges,guarded=i%3==0,guards=[(a,rng.choice(('yes','no'))) for a in range(n) if rng.random()<.8],terminal=i%5!=0,qrole='k' if i%2 else 'h')
        laws=(*laws,h.Law('other-central',('q','k','p'),'h'),h.Law('left',('h','q'),'k'),h.Law('right',('p','k'),'h')) if i%4==0 else laws
        check(b,w,q,laws)
