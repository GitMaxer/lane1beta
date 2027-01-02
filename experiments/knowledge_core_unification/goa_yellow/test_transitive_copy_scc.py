"""Actual HKB nonlinear copy-SCC closure and ordered witness controls."""
from dataclasses import replace
from itertools import product
import os,random
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,oracle
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_reasoning import certified_recursive_read
from .transitive_copy_scc import (transitive_scc_read,verify_transitive_scc,certified_transitive_scc_read,
    expand_transitive_witness,verify_expanded_transitive_witness)

@pytest.fixture(scope='module')
def hc():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p:pytest.skip('requires pinned actual HKB')
    h=load_core(p);return h,bind_hkb_read(h.read)


def fixture(c,n,edges,*,roles_n=2,guards=(),guarded=False,extra=(),functional=False,fit=False,terminal=True,ternary=False,other_laws=()):
    names=[f'x{i}' for i in range(n)];entities={a:'T' for a in names}|{f'y{i}':'U' for i in range(n)}|{'yes':'Flag','no':'Flag'};hs=[f'h{i}' for i in range(roles_n)]
    roles=tuple(c.Role(h,'T','T',False) for h in hs)+(c.Role('edge','T','T',functional),c.Role('p','T','U',False),c.Role('q','U','T',False),c.Role('g','T','Flag',True))
    rows=[(names[a],'edge',names[b],f'e{i%3}') for i,(a,b) in enumerate(edges)]+[(names[a],'g',v,'actual-guard') for a,v in guards]+list(extra)
    w=c.Map(entities,roles,tuple(c.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows)))
    laws=[c.Law(f'copy{i}',(hs[(i+1)%roles_n],),h) for i,h in enumerate(hs)]
    lhs=hs[0];other=hs[1];third=hs[2] if roles_n>2 else other;laws.append(c.Law('binary',(other,third),lhs))
    if ternary:laws.append(c.Law('redundant-concat',(hs[0],hs[0],hs[0]),hs[1]))
    if terminal:
        laws.append(c.Law('base-edge',('edge',),hs[-1],guard=('g','yes') if guarded else None))
        laws.append(c.Law('typed-terminal',('p','q'),hs[0]))
    laws.extend(other_laws)
    if fit:laws=[replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws]
    return w,Query(names[0],hs[0]),tuple(laws)


def solve(b,w,q,laws,cap=1000000,budget=FULL):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    return certified_transitive_scc_read(b,w,p,q,laws,total_work_units=cap,budget=budget),p

def sem(r):return r.status,{x.object:x.status for x in r.values}

def check(b,w,q,laws):
    a,p=solve(b,w,q,laws);z=certified_recursive_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL)
    assert a.complete,(a.status,a.reason)
    assert z.complete,(z.status,z.reason)
    expected=oracle(w,q,laws);assert sem(a.result)==expected==(z.status,{v:z.result.nodes[i].kind for v,i in z.result.values})
    assert a.result.missing_guards==z.result.missing_guards
    for v in a.result.values:
        e=expand_transitive_witness(a.result,v.object,total_work_units=1000000,budget=FULL);assert e.complete,e.reason
        assert e.nodes[-1].rank<=v.rank_bound
        check=verify_expanded_transitive_witness(b,w,laws,a.result,e,pin=p,query=q,budget=FULL);assert check.ok,check.reason
    return a,p


def test_nonempty_transitive_cycles_root_observed_and_copy_support(hc):
    h,b=hc
    # No reflexivity from copy/concat cycles alone.
    w,q,laws=fixture(h,6,[],terminal=False);r,p=check(b,w,q,laws);assert r.status=='unknown' and not r.result.values and r.result.root_cycle is None
    # Rooted nonempty transitive cycle across actual observed SCC roles.
    w,q,laws=fixture(h,6,[],roles_n=3,terminal=False,ternary=True,extra=(('x0','h1','x1','one'),('x1','h2','x2','two'),('x2','h0','x0','three'),('x0','h0','x4','direct'),('x4','h2','x5','four')))
    r,p=check(b,w,q,laws);assert set(dict(sem(r.result)[1]))=={'x0','x1','x2','x4','x5'}
    assert dict(sem(r.result)[1])['x4']=='observed' and dict(sem(r.result)[1])['x0']=='conditional_law'
    assert r.result.root_cycle.depth==3
    z=expand_transitive_witness(r.result,'x0',total_work_units=1000000,budget=FULL);assert z.complete and z.nodes[-1].rank>0 and any(x.law=='binary' for x in z.nodes)
    assert w.lookup(S,'x0','h0')==(w.records['f3'],)
    # Direct actual self-observation dominates conditional cycle proof.
    n=w.revise(add=(h.Fact('actual-root-loop',S,'x0','h0','x0','actual-new-source'),))
    z,p2=check(b,n,q,laws);assert z.result.root_cycle.depth==1 and dict(sem(z.result)[1])['x0']=='observed'
    ex=expand_transitive_witness(z.result,'x0',total_work_units=1000000,budget=FULL);assert len(ex.nodes)==1 and ex.nodes[0].receipts[0].id=='actual-root-loop'
    assert not verify_transitive_scc(b,n,laws,r.result,pin=p2,query=q,budget=FULL).ok


def test_typed_terminal_guard_and_functional_conflict(hc):
    h,b=hc;w,q,laws=fixture(h,6,[(0,1),(1,2),(2,3)],guarded=True,guards=((0,'yes'),(1,'no'),(2,'yes')),extra=(('x1','p','y1','typed-a'),('y1','q','x2','typed-b'),('x2','h1','x4','direct-mutual')))
    r,p=check(b,w,q,laws);assert set(sem(r.result)[1])=={'x1','x2','x3','x4'} and ('x3','g') in r.result.missing_guards and ('x4','g') in r.result.missing_guards
    # Actual reached guard conflict must refuse, though outer copy/concat
    # algebra itself would otherwise remain transitive.
    n=w.revise(add=(h.Fact('contrary',S,'x1','g','yes','new-conflict'),));a,p2=solve(b,n,q,laws)
    z=certified_recursive_read(b,n,p2,q,laws,total_work_units=1000000,budget=FULL)
    assert not a.complete and not z.complete and a.status=='refused' and z.status=='refused'
    assert not verify_transitive_scc(b,n,laws,r.result,pin=p2,query=q,budget=FULL).ok
    # Functional extensional role supported if unambiguous; hidden actual
    # conflict does not refuse before root becomes connected to it.
    w,q,laws=fixture(h,6,[(0,1),(3,4),(3,5)],functional=True)
    a,p=solve(b,w,q,laws);assert a.complete and set(sem(a.result)[1])=={'x1'}
    z=certified_recursive_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL);assert z.complete
    n=w.revise(add=(h.Fact('bridge',S,'x1','edge','x3','actual-bridge'),));a,p=solve(b,n,q,laws);z=certified_recursive_read(b,n,p,q,laws,total_work_units=1000000,budget=FULL);assert not a.complete and not z.complete


def test_nonlinear_grammar_admission_and_stale_fit(hc):
    h,b=hc;w,q,laws=fixture(h,6,[(0,1)],roles_n=3,fit=True)
    a,p=check(b,w,q,laws);assert a.complete
    bad=(tuple(l for l in laws if l.key!='copy1'),tuple(l for l in laws if l.key!='binary'),
         tuple(replace(l,guard=('g','yes')) if l.key=='copy0' else l for l in laws),
         tuple(replace(l,guard=('g','yes')) if l.key=='binary' else l for l in laws),
         tuple(replace(l,path=('edge','h1')) if l.key=='binary' else l for l in laws),
         tuple(replace(l,path=('h1','h2','h1')) if l.key=='binary' else l for l in laws))
    for z in bad:
        x,_=solve(b,w,q,z);assert not x.complete and x.status=='ineligible',(x.status,x.reason)
    n=w.revise(add=(h.Fact('external',S,'x0','edge','x2','fresh'),));x,np=solve(b,n,q,laws);assert not x.complete and x.status=='refused'
    assert not verify_transitive_scc(b,n,laws,a.result,pin=np,query=q,budget=FULL).ok
    assert not solve(b,w,Query('x0','h0','x1'),laws)[0].complete


def test_exact_cap_tamper_and_balanced_rank(hc):
    h,b=hc;w,q,laws=fixture(h,64,[(i,i+1) for i in range(63)],roles_n=4,ternary=True)
    # Specialized cold path need not materialize O(n^2) relations; balanced
    # expansion logarithmic rank certificate for the long path.
    a,p=solve(b,w,q,laws);assert a.complete and len(a.result.values)==63
    v=a.result.values[-1] if a.result.values[-1].object=='x63' else next(v for v in a.result.values if v.object=='x63')
    x=expand_transitive_witness(a.result,'x63',total_work_units=1000000,budget=FULL);assert x.complete and x.nodes[-1].rank<=v.rank_bound<64
    assert verify_expanded_transitive_witness(b,w,laws,a.result,x,pin=p,query=q,budget=FULL).ok
    for cap in (0,1,16,a.work//2,a.work-1):
        z,_=solve(b,w,q,laws,cap=cap);assert not z.complete and z.result is None and z.work<=cap
    assert solve(b,w,q,laws,cap=a.work)[0].complete
    for cap in (0,1,x.work//2,x.work-1):assert not expand_transitive_witness(a.result,'x63',total_work_units=cap,budget=FULL).complete
    assert expand_transitive_witness(a.result,'x63',total_work_units=x.work,budget=FULL).complete
    def verify(z):return verify_transitive_scc(b,w,laws,z,pin=p,query=q,budget=FULL).ok
    assert not verify(replace(a.result,tree=a.result.tree[:-1])) and not verify(replace(a.result,values=a.result.values[:-1]))
    assert not verify(replace(a.result,execution_permitted=0))
    l=a.result.tree[1];bad=replace(l,edge=replace(l.edge,hops=(replace(l.edge.hops[0],receipts=()),)))
    assert not verify(replace(a.result,tree=(a.result.tree[0],bad,*a.result.tree[2:])))
    assert not verify_expanded_transitive_witness(b,w,laws,a.result,replace(x,nodes=x.nodes[:-1]),pin=p,query=q,budget=FULL).ok


def test_fresh_random_typed_nonlinear_oracle(hc):
    h,b=hc
    for i in range(32):
        rng=random.Random(10431671+i*317);n=rng.randrange(3,8);edges=[(a,b) for a,b in product(range(n),repeat=2) if rng.random()<.20];r=rng.randrange(2,5)
        guards=[(a,rng.choice(('yes','no'))) for a in range(n) if rng.random()<.65]
        extra=[(f'x{a}',f'h{rng.randrange(r)}',f'x{d}','actual-role-seed') for a,d in product(range(n),repeat=2) if rng.random()<.05]
        for a in range(n):
            if rng.random()<.4:extra.extend(((f'x{a}','p',f'y{a}','typed-left'),(f'y{a}','q',f'x{rng.randrange(n)}','typed-right')))
        w,q,laws=fixture(h,n,edges,roles_n=r,guarded=i%2==0,guards=guards,extra=extra,ternary=i%3==0)
        check(b,w,q,laws)
