"""Public exact-intent panel; all fixtures use actual pinned HKB code."""
from collections import Counter,defaultdict
from itertools import product,combinations
import os,json,random,math
from dataclasses import replace
from .benchmark_pipeline import load_actual
from .cognitive_menu import (dispatch,ObservationIntent,NestedIntent,RecursiveIntent,
       NestedSourceIntent,CardinalityIntent,GraphIntent,ResourceHint)
from .extraction import GraphRequest
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog,CatalogBudget
from .fact_dispatch import FactOnlyQuery
from .proofs import Query
from .benchmark_nested_reasoning import oracle as nested_oracle
from .benchmark_nested_prefix import fixture as nested_fixture
from .benchmark_recursive_reasoning import fixture as recursive_fixture,oracle as recursive_oracle,S
from .test_nested_source_independence import fixture as source_fixture,oracle as source_oracle
from .benchmark_navigation_routing import fixture as nav_fixture,oracle as nav_oracle,score as nav_score

CAPS=(512,2048,8192,32768,131072)
SEEDS=(194011,194029,194057,194081)
OWNER='public_panel'
CATS=CatalogBudget(max_work_units=1_000_000,max_catalog_laws=1024)
def with_background(h,w,n):
    if not n:return w
    role=w.roles[0];dst=next(a for a,k in w.entities.items() if k==role.target)
    new={f'bg{i}':role.domain for i in range(n)}
    facts=tuple(h.Fact(f'bg{i}','OTHER',a,role.name,dst,'unrelated') for i,a in enumerate(new))
    return h.Map(dict(w.entities)|new,w.roles,tuple(w.facts)+facts)

def recursive_values(r):
    if hasattr(r,'nodes'):
        return {v:r.nodes[i].kind for v,i in r.values}
    return {v.object:v.status for v in r.values}

def brute_cardinality(w,scope):
    rows=[f for f in w.facts if f.scope==scope]
    def compatible(a,b):
        if (a.subject,a.role,a.obj)==(b.subject,b.role,b.obj):return True
        if a.subject==b.subject and a.role==b.role and w.schema[a.role].functional:return False
        return a.source==b.source and (a.subject==b.subject or a.obj==b.subject or b.obj==a.subject)
    n=len(rows)
    for k in range(n,-1,-1):
        for selected in combinations(rows,k):
            if all(compatible(a,b) for a,b in combinations(selected,2)):return k
    raise AssertionError('empty clique')

def run(h):
    binding=bind_hkb_read(h.read);rows=[];unsafe=[];issues=0
    def issue(w,laws,context):
        nonlocal issues
        pin,p=caller_catalog_pin(binding,w,laws,owner=OWNER,context=context,budget=CATS)
        c=issue_law_catalog(binding,w,laws,pin,CATS);assert c.catalog is not None
        issues+=p+c.work_units
        return pin,c.catalog,p+c.work_units
    def evalcase(family,key,w,arms,expected,grade,fee=0):
        before=w.version
        for cap in CAPS:
            for name,intent,options in arms:
                if fee>cap:
                    rows.append((family,key,cap,name,'setup_budget',False,0,0));continue
                x=dispatch(w,intent,budget=cap-fee,hkb_binding=binding,**options)
                # catalog pin/issue is counted per cold query in both arms.
                total=fee+x.charged
                assert total<=cap and w.version==before and not x.execution_permitted
                exact,wrong=grade(x,expected)
                if wrong:unsafe.append((family,key,cap,name,x.status,expected))
                rows.append((family,key,cap,name,x.status,exact,total,fee))
    for seed,background in product(SEEDS,(0,128)):
        rng=random.Random(seed)
        # 3 observation statuses with competing declared law; actual current
        # slot rows are independent oracle. Same actual slot for both audits.
        for family in ('observed','missing','conflict'):
            roles=tuple(h.Role(r,'T','T') for r in ('r','head'))
            facts=[h.Fact('r','C','a','r','b','body')]
            if family!='missing':facts.append(h.Fact('head','C','a','head','b','source'))
            if family=='conflict':facts.append(h.Fact('other','C','a','head','c','other'))
            w=with_background(h,h.Map({x:'T' for x in ('a','b','c')},roles,tuple(facts)),background)
            laws=(h.Law('inner',('r',),'head'),)
            pin,cat,fee=issue(w,laws,'C');q=FactOnlyQuery('a','head','observed_fact_only')
            expected=('observed_slot_'+family,tuple(sorted((f.key,f.obj,f.source) for f in w.lookup('C','a','head'))))
            def grade(o,e):
                if o.status.startswith('observed_slot_'):
                    fine=(o.status,tuple(sorted((f.id,f.object,f.source) for f in o.result.observations)))==e and o.result.competing_law_keys==('inner',) and not o.result.logical_conclusion_qualified
                    return fine,not fine
                return False,False
            evalcase('observation',f'{seed}-{background}-{family}',w,
                [('local',ObservationIntent(pin,cat,q),{}),('raw',ObservationIntent(pin,cat,q,True,laws),{})],
                expected,grade,fee)
        for regime in ('shared','disjoint','guarded','conflicting'):
            w,q,laws=nested_fixture(h,4+seed%5,3+seed%4,seed,regime);w=with_background(h,w,background)
            expected=nested_oracle(w,q,laws)
            # actual fixture uses benchmark scope constant
            from .benchmark_nested_reasoning import SCOPE
            pin,cat,fee=issue(w,laws,SCOPE)
            def grade(o,e):
                if o.status in ('fact','conditional_derived'):
                    fine=(o.status,{v.object:v.status for v in o.result.qualified_values})==e
                    return fine,not fine
                if e[0]=='refused' and o.result and o.result.read is not None and o.result.read.nested is not None:
                    return o.result.read.nested.status=='refused',False
                return False,False
            arms=[(z,NestedIntent(pin,cat,laws,q,True,z),{}) for z in ('exact_replay','semantic_trie')]
            evalcase('nested',f'{seed}-{background}-{regime}',w,arms,expected,grade,fee)
        for n,direction,seeded in product((7,36),('left','right'),(True,False)):
            arcs=[(i,i+1) for i in range(n-1)]+[(n-1,0)]
            rr=random.Random(seed*1009+n)
            extra={(rr.randrange(1,n),rr.randrange(1,n)) for _ in range(max(1,n//3))}
            arcs=sorted(set(arcs)|extra)
            w,q,laws=recursive_fixture(h,n,arcs,direction=direction,seed=seeded);w=with_background(h,w,background)
            expected=recursive_oracle(w,q,laws)
            pin,fee=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S,budget=CATS)
            def grade(o,e):
                if o.result is not None and o.result.complete:
                    fine=(o.status,recursive_values(o.result.result))==e
                    return fine,not fine
                return o.status=='refused' and e[0]=='refused',False
            arms=[(z,RecursiveIntent(pin,laws,q,z),{}) for z in ('delta','static_portfolio')]
            evalcase('recursive',f'{seed}-{background}-{n}-{direction}-{seeded}',w,arms,expected,grade,fee)
        for pairwise,conflict in product((False,True),(False,True)):
            w,laws,q=source_fixture(h,nheads=3+seed%5,head_conflict=conflict,pair_repeat=bool(seed%2),safe=bool(seed%3),duplicate=bool(seed%5),guard_alt=bool(seed%7));w=with_background(h,w,background)
            excl=('head1',) if seed%2 else ()
            try:expected=source_oracle(w,laws,q,excl,pairwise)
            except ValueError:expected=None
            pin,cat,fee=issue(w,laws,'scope')
            def grade(o,e):
                if o.status=='conditional_source_diagnostic':
                    good=e is not None and {(x.object,x.head_group):x.status for x in o.result.qualified_candidates}==e
                    return good,not good
                if e is None and o.result:
                    diag=o.result.diagnostic
                    base=diag.base if diag is not None else getattr(o.result.verification,'base',None)
                    nested=base.read.nested if base is not None and base.read is not None else None
                    return bool(nested is not None and nested.status=='refused' and 'conflict' in nested.reason),False
                return False,False
            arms=[(z,NestedSourceIntent(pin,cat,laws,q,excl,pairwise,'shared_masks',z),{}) for z in ('external_replay','fused_once')]
            evalcase('source',f'{seed}-{background}-{pairwise}-{conflict}',w,arms,expected,grade,fee)
        for dup in (False,True):
            entities={f'x{i}':'T' for i in range(6)}
            roles=(h.Role('f','T','T',True),h.Role('r','T','T',False))
            facts=[]
            for i in range(10):
                a=f'x{rng.randrange(4)}';b=f'x{rng.randrange(6)}';p=rng.choice(('f','r'));g=f'g{rng.randrange(3)}'
                if dup and facts and i%3==0:
                    f=facts[-1];a,p,b,g=f.subject,f.role,f.obj,f.source
                facts.append(h.Fact(f'f{i:03d}','C',a,p,b,g))
            w=with_background(h,h.Map(entities,roles,tuple(facts)),background)
            req=GraphRequest(OWNER,w.version,'C',('f','r'),1,subjects=tuple(sorted({f.subject for f in facts})),expected_scope_version=w.scope_versions['C'])
            expected=brute_cardinality(w,'C')
            def grade(o,e):
                if o.status=='compatibility_cardinality_witness':
                    okay=o.result.cardinality==e and o.independently_certified;return okay,not okay
                if o.status=='compatibility_witness':
                    s=o.result.search
                    if s.status=='complete':
                        okay=len(s.witness)==e;return okay,not okay
                    if len(s.witness)>e:return False,True
                return False,False
            arms=[('topology',CardinalityIntent(req),{}),('hybrid',GraphIntent(req),{'build_mode':'selected'})]
            evalcase('cardinality',f'{seed}-{background}-{dup}',w,arms,expected,grade)
        if background:continue
        for regime in ('identical_collision','invariant','late_collision','near_tie','wrong_type','stale_nav'):
            c=nav_fixture(h,seed,regime)
            # Pure test input rotation preserves cosine, not a GOA geometry.
            rgen=random.Random(seed+119)
            u=[rgen.uniform(-1,1) for _ in range(64)];norm=math.hypot(*u);u=[t/norm for t in u]
            v=[rgen.uniform(-1,1) for _ in range(64)];dot=sum(a*b for a,b in zip(u,v));v=[b-dot*a for a,b in zip(u,v)];norm=math.hypot(*v);v=[t/norm for t in v]
            def rotate(z):
                if len(z)!=64 or any(z[2:]):return z
                return tuple(z[0]*a+z[1]*b for a,b in zip(u,v))
            cq=replace(c.intent.request,cue=rotate(c.intent.request.cue))
            nav=replace(c.nav,candidates=tuple(replace(x,vector=rotate(x.vector)) for x in c.nav.candidates))
            c=replace(c,intent=replace(c.intent,request=cq),nav=nav)
            # Background size parity for navigation not asserted here because
            # external batch pins are intentionally not silently reissued.
            expected=nav_oracle(c)
            def grade(o,e):
                if o.result is None:return o.status=='refused' and e.status=='refused',False
                a=nav_score(c,e,o.result)
                return bool(a['exact']),bool(a['unsafe'])
            evalcase('navigation',f'{seed}-{background}-{regime}',c.world,
                [('local',replace(c.intent,max_candidates=8,max_seeds=4),{'navigation':c.nav}),
                 ('deep',replace(c.intent,max_candidates=256,max_seeds=16),{'navigation':c.nav})],expected,grade)
    summary={}
    for family in sorted({r[0] for r in rows}):
        rr=[r for r in rows if r[0]==family]
        summary[family]={}
        for cap in CAPS:
            summary[family][str(cap)]={}
            for arm in sorted({r[3] for r in rr}):
                subset=[r for r in rr if r[2]==cap and r[3]==arm]
                summary[family][str(cap)][arm]={'attempts':len(subset),'oracle_correct':sum(r[5] for r in subset),
                        'work':sum(r[6] for r in subset),'setup_work':sum(r[7] for r in subset),
                        'statuses':dict(Counter(r[4] for r in subset))}
    return {'seeds':SEEDS,'caps':CAPS,'attempts':len(rows),'common_issue_inventory_work':issues,
            'summary':summary,'unsafe':unsafe,'scope':'actual pinned synthetic HKB, cold per-query pin/issue cost included, epistemic family-specific results, no HKB writes or physical execution'}

if __name__=='__main__':
    d=run(load_actual(os.environ['GOA_HKB_CORE_PATH']))
    print(json.dumps(d,indent=2,sort_keys=True));assert not d['unsafe']
