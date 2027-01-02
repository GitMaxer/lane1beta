"""Actual HKB root-only copy-cone theorem and lower-role negatives."""
from dataclasses import replace
from itertools import product
import random
from .test_transitive_copy_scc import hc,fixture as scc_fixture
from .benchmark_recursive_reasoning import FULL,S,oracle
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_reasoning import certified_recursive_read
from .transitive_copy_scc import certified_transitive_scc_read,verify_transitive_scc
from .transitive_copy_cone import certified_transitive_copy_cone_read,verify_transitive_copy_cone,expand_copy_cone_witness,verify_expanded_copy_cone_witness
OWNER='copy-cone-test-owner'


def fixture(c,n=8,*,root_n=2,lower_n=2,edges=(),guarded=False,guards=(),extra=(),fit=False,cross=True,base_terminal=True,functional=False):
    hs=[f'h{i}' for i in range(root_n)];ls=[f'l{i}' for i in range(lower_n)];names=[f'x{i}' for i in range(n)];entities={a:'T' for a in names}|{f'y{i}':'U' for i in range(n)}|{'yes':'Flag','no':'Flag'}
    roles=tuple(c.Role(p,'T','T',False) for p in hs+ls)+(c.Role('edge','T','T',functional),c.Role('p','T','U',False),c.Role('q','U','T',False),c.Role('g','T','Flag',True))
    rows=[(names[a],'edge',names[b],f'e{i%3}') for i,(a,b) in enumerate(edges)]+[(names[a],'g',v,'actual-guard') for a,v in guards]+list(extra)
    w=c.Map(entities,roles,tuple(c.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows)))
    laws=[c.Law(f'root-copy{i}',(hs[(i+1)%root_n],),h) for i,h in enumerate(hs)]
    laws.append(c.Law('root-binary',(hs[1],hs[-1]),hs[0]))
    # Every lower role copies UP to root, never automatically root→lower.
    laws.append(c.Law('import0',(ls[0],),hs[-1]))
    for i in range(1,lower_n):laws.append(c.Law(f'import{i}',(ls[i],),ls[i-1]))
    if lower_n>=2 and cross:
        laws.append(c.Law('cross-pure-concat',(ls[0],ls[1]),hs[0]))
        laws.append(c.Law('lower-concat',(ls[1],ls[1]),ls[0]))
    if base_terminal:
        laws.append(c.Law('lower-terminal',('edge',),ls[-1],guard=('g','yes') if guarded else None))
        laws.append(c.Law('typed-lower-terminal',('p','q'),ls[0]))
    if fit:laws=[replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws]
    return w,Query('x0',hs[0]),tuple(laws)


def solve(b,w,q,laws,cap=1000000,budget=FULL):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    return certified_transitive_copy_cone_read(b,w,p,q,laws,total_work_units=cap,budget=budget),p

def sem(r):return r.status,{x.object:x.status for x in r.compact.values}

def check(b,w,q,laws):
    a,p=solve(b,w,q,laws);z=certified_recursive_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL)
    assert a.complete,(a.status,a.reason);assert z.complete,(z.status,z.reason)
    assert sem(a.result)==oracle(w,q,laws)==(z.status,{v:z.result.nodes[i].kind for v,i in z.result.values})
    assert a.result.compact.missing_guards==z.result.missing_guards and a.result.root_relation_only and not a.result.lower_roles_equal_root_claimed and not a.result.hkb_support_qualified
    assert verify_transitive_copy_cone(b,w,laws,a.result,pin=p,query=q,budget=FULL).ok
    for v in a.result.compact.values:
        x=expand_copy_cone_witness(a.result,v.object,total_work_units=1000000,budget=FULL);assert x.complete,x.reason
        assert x.nodes[-1].claim.predicate==q.predicate and x.nodes[-1].rank<=v.rank_bound
        z=verify_expanded_copy_cone_witness(b,w,laws,a.result,x,pin=p,query=q,budget=FULL);assert z.ok,z.reason
    return a,p


def test_root_only_lower_not_equal_and_actual_cycle(hc):
    h,b=hc;w,q,laws=fixture(h,8,extra=(('x0','l0','x1','lower-observed'),('x1','l1','x2','lower2-observed'),('x2','h0','x3','root-observed'),('x3','p','y3','typed-a'),('y3','q','x0','typed-return'),('x0','h0','x5','actual-direct')))
    a,p=check(b,w,q,laws);assert a.result.root_copy_scc==('h0','h1') and a.result.lower_roles==('l0','l1')
    assert set(sem(a.result)[1])=={'x0','x1','x2','x3','x5'} and sem(a.result)[1]['x5']=='observed' and sem(a.result)[1]['x0']=='conditional_law'
    assert a.result.compact.root_cycle.depth==4
    x=expand_copy_cone_witness(a.result,'x0',total_work_units=1000000,budget=FULL);assert x.complete and any(n.law=='root-binary' for n in x.nodes) and any(n.law=='import0' for n in x.nodes)
    # Lower role query has its own generic observed/derived claims, not the
    # root's full transitive endpoints. Explicit cone must refuse because
    # no lower root strongly connected binary. Old all-copy SCC likewise
    # refuses this genuine one-way shape.
    lower=Query('x0','l0');z,lp=solve(b,w,lower,laws);g=certified_recursive_read(b,w,lp,lower,laws,total_work_units=1000000,budget=FULL)
    assert not z.complete and z.status=='ineligible' and g.complete and set(v for v,_ in g.result.values)=={'x1'}
    assert not certified_transitive_scc_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL).complete
    assert not verify_transitive_scc(b,w,laws,a.result.compact,pin=p,query=q,budget=FULL).ok
    assert not verify_transitive_copy_cone(b,w,laws,a.result,pin=lp,query=lower,budget=FULL).ok


def test_lower_own_transitive_component_and_binary_location_negative(hc):
    h,b=hc;w,q,laws=fixture(h,7,cross=False,extra=(('x0','h0','x1','root-edge'),('x1','l0','x2','lower-edge'),('x2','l1','x3','lower-edge2'),('x0','l0','x4','lower-direct')))
    laws+=(h.Law('lower-backcopy',('l0',),'l1'),h.Law('lower-binary',('l1','l1'),'l0'))
    a,p=check(b,w,q,laws);assert sem(a.result)[1]['x3']=='conditional_law'
    low=Query('x0','l0');z,lp=check(b,w,low,laws);assert z.result.root_copy_scc==('l0','l1') and not z.result.lower_roles
    assert sem(z.result)[1]=={'x4':'observed'} # no root->lower copy, root edge not imported
    bad=tuple(l for l in laws if l.key!='root-binary')
    z,p=solve(b,w,q,bad);g=certified_recursive_read(b,w,p,q,bad,total_work_units=1000000,budget=FULL)
    assert not z.complete and z.status=='ineligible' and z.reason=='binary_concatenation_inside_root_copy_SCC_required'
    assert g.complete and 'x2' not in {v for v,_ in g.result.values}
    # A pure concat-only role without a copy path to root must be rejected:
    # its single observed edge would otherwise be falsely flattened.
    w,q,laws=fixture(h,6,cross=True,base_terminal=False,extra=(('x0','l1','x1','concat-only-edge'),))
    bad=tuple(l for l in laws if l.key!='import1')+(h.Law('l1-terminal',('edge',),'l1'),);z,p=solve(b,w,q,bad);g=certified_recursive_read(b,w,p,q,bad,total_work_units=1000000,budget=FULL)
    assert not z.complete and z.reason=='relevant_role_has_no_unguarded_copy_path_to_root' and g.complete and not g.result.values


def test_guard_conflict_fit_source_and_exact_caps(hc):
    h,b=hc;w,q,laws=fixture(h,8,edges=((0,1),(1,2),(2,3)),guarded=True,guards=((0,'yes'),(1,'yes'),(2,'no')),extra=(('x2','p','y2','typed-a'),('y2','q','x4','typed-b'),('x4','l1','x5','lower-observed')),fit=True)
    a,p=check(b,w,q,laws);assert set(sem(a.result)[1])=={'x1','x2','x4','x5'} and ('x5','g') in a.result.compact.missing_guards
    for cap in (0,1,16,a.work//2,a.work-1):
        z,_=solve(b,w,q,laws,cap=cap);assert not z.complete and z.result is None and z.work<=cap
    assert solve(b,w,q,laws,cap=a.work)[0].complete
    for key in ('import0','cross-pure-concat','root-binary'):
        bad=tuple(replace(l,guard=('g','yes')) if l.key==key else l for l in laws);z,_=solve(b,w,q,bad);assert not z.complete and z.status=='ineligible'
    # Current same-scope addition invalidates original lower/root fit.
    n=w.revise(add=(h.Fact('external-same-scope',S,'x7','edge','x6','fresh'),));z,np=solve(b,n,q,laws);assert not z.complete and z.status=='refused'
    assert not verify_transitive_copy_cone(b,n,laws,a.result,pin=np,query=q,budget=FULL).ok
    # Actual reached lower terminal guard conflict refuses, while hidden
    # unrelated conflict has no effect until reached via actual bridge.
    w,q,laws=fixture(h,8,edges=((0,1),(1,2),(4,5)),guarded=True,guards=((0,'yes'),(1,'yes'),(4,'yes'),(4,'no')))
    z,p=solve(b,w,q,laws);assert z.complete and set(sem(z.result)[1])=={'x1','x2'}
    n=w.revise(add=(h.Fact('actual-bridge',S,'x2','l0','x4','fresh'),));z,np=solve(b,n,q,laws);g=certified_recursive_read(b,n,np,q,laws,total_work_units=1000000,budget=FULL);assert not z.complete and not g.complete and z.status=='refused'
    # Reached functional extensional lower terminal ambiguity, exact refusal.
    w,q,laws=fixture(h,6,edges=((0,1),(0,2)),functional=True);z,p=solve(b,w,q,laws);g=certified_recursive_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL);assert not z.complete and not g.complete and z.status=='refused'


def test_forged_scope_witness_and_local_source_type(hc):
    h,b=hc;w,q,laws=fixture(h,6,edges=((0,1),(1,2)),extra=(('x2','l1','x3','lower-observed'),));a,p=check(b,w,q,laws)
    def v(z):return verify_transitive_copy_cone(b,w,laws,z,pin=p,query=q,budget=FULL).ok
    assert not v(replace(a.result,lower_roles=())) and not v(replace(a.result,root_copy_scc=a.result.inbound_roles)) and not v(replace(a.result,lower_roles_equal_root_claimed=True))
    assert not v(replace(a.result,compact=replace(a.result.compact,values=a.result.compact.values[:-1])))
    x=expand_copy_cone_witness(a.result,'x3',total_work_units=1000000,budget=FULL);assert x.complete
    assert not verify_expanded_copy_cone_witness(b,w,laws,a.result,replace(x,nodes=x.nodes[:-1]),pin=p,query=q,budget=FULL).ok
    class Spoof(h.Fact):
        def __getattribute__(self,name):
            if name=='source':return 'fake-source'
            return super().__getattribute__(name)
    n=h.Map(w.entities,w.roles,tuple(Spoof(**vars(f)) if f.key=='f0' else f for f in w.facts));assert n.version==w.version
    z,_=solve(b,n,q,laws);assert not z.complete and z.reason=='noncanonical_actual_fact_type'
    assert not verify_transitive_copy_cone(b,n,laws,a.result,pin=p,query=q,budget=FULL).ok
    assert not verify_expanded_copy_cone_witness(b,n,laws,a.result,x,pin=p,query=q,budget=FULL).ok


def test_full_SCC_control_and_fresh_typed_cones(hc):
    h,b=hc;w,q,laws=scc_fixture(h,8,[(0,1),(1,2)],roles_n=3);z,p=check(b,w,q,laws);a=certified_transitive_scc_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL)
    assert a.complete and not z.result.lower_roles and sem(z.result)==(a.status,{v.object:v.status for v in a.result.values})
    for i in range(32):
        rng=random.Random(20147117+337*i);n=rng.randrange(3,8);rn=rng.randrange(2,5);ln=rng.randrange(2,5);edges=[(a,b) for a,b in product(range(n),repeat=2) if rng.random()<.20];guards=[(a,rng.choice(('yes','no'))) for a in range(n) if rng.random()<.65]
        rs=[f'h{j}' for j in range(rn)]+[f'l{j}' for j in range(ln)]
        extra=[(f'x{a}',rng.choice(rs),f'x{d}','actual-role-seed') for a,d in product(range(n),repeat=2) if rng.random()<.06]
        for a in range(n):
            if rng.random()<.40:extra.extend(((f'x{a}','p',f'y{a}','typed-left'),(f'y{a}','q',f'x{rng.randrange(n)}','typed-right')))
        w,q,laws=fixture(h,n,root_n=rn,lower_n=ln,edges=edges,guarded=i%2==0,guards=guards,extra=extra,cross=i%3!=0)
        q=Query(f'x{rng.randrange(n)}',f'h{rng.randrange(rn)}');check(b,w,q,laws)
