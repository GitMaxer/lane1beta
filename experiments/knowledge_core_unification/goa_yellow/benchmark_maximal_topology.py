import hashlib,json,random
from itertools import combinations
from pathlib import Path
from dataclasses import replace
try:
    from .maximal_topology import MODES,maximal_compatibility_witnesses
    from .test_grouped_fact_masks import load_actual
    from .benchmark_cardinality_topology import make_fixture as cardinal_fixture,FAMILIES as CF,graph_builder
    from .operators import maximal_cliques
    from .budget_audit import audit_enumeration_result,worst_case_audit_reserve
except ImportError:
    from maximal_topology import MODES,_maximal_witnesses
    from test_grouped_fact_masks import load_actual
    from benchmark_cardinality_topology import make_fixture as cardinal_fixture,FAMILIES as CF,graph_builder
    from operators import maximal_cliques
    from budget_audit import audit_enumeration_result,worst_case_audit_reserve
HERE=Path(__file__).parent
LOCK='1db358aa2c8bb65452852b37172f2442608f89088081269f675bf24dc2dc293e'
FAMILIES=CF+('functional_product','mixed_singleton_multisource')
SEEDS=(91001,91007,91013);SIZES=(8,24,64,128);CAP=2_000_000

def make_fixture(h,Request,Budget,extract,n,f,seed):
    if f in CF:return cardinal_fixture(h,Request,Budget,extract,n,f,seed)
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    entities={f'a{i}':'T' for i in range(n+8)};obs=[]
    if f=='functional_product':
        roles=tuple(h.Role(f'f{i:03d}','T','T',True) for i in range(n//2))
        for i,role in enumerate(roles):
            for b in (1,2):obs.append(h.Fact(f'r{i:03d}_{b}','C','a0',role.name,f'a{b}','same'))
    else:
        roles=(h.Role('f','T','T',True),h.Role('r','T','T',False))
        for i in range(n):
            if i%4==0:a,p,b,s='a0','f','a1',f'cross{i%11}'
            elif i%4==1:a,p,b,s='a0','f','a2',f'cross{i%11}'
            else:a,p,b,s=f'a{i}', 'r', f'a{i+1}',f'sparse{i}'
            obs.append(h.Fact(f'r{i:04d}','C',a,p,b,s))
    w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
    req=Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=Budget(max_work_units=CAP,max_edges=n,max_nodes=2*n+8,max_seeds=len(subjects)+4,max_roles=len(roles)+4,
             max_lookups=max(16,len(subjects)*len(roles)),max_rows=n,max_role_checks=max(16,len(subjects)*len(roles)))
    v=extract(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb

def call(w,v,eb,cap,limit,mode,verify):
    if __package__:return maximal_compatibility_witnesses(w,v,eb,owner='owner',total_budget=cap,output_limit=limit,mode=mode)
    return _maximal_witnesses(w,v,eb,'owner',cap,limit,mode,verify)

def graph_state(w,v,eb,cap,builder,verify,sunk_graph=None):
    ver=verify(w,v,replace(eb,max_work_units=min(eb.max_work_units,cap)),owner='owner');vw=ver.work_units
    if not ver.ok or not v.complete:return None,vw,0
    if sunk_graph is not None:return sunk_graph,vw,0
    g,gw=graph_builder(w,v,cap-vw,builder);return g,vw,gw

def control(state,cap,limit,degeneracy,allocation):
    g,vw,gw=state;sw=aw=0
    def finish(witnesses=(),complete=False,status='budget_exhausted',local=False):
        return dict(witnesses=witnesses,complete=complete,independent_complete=False,status=status,local=local,
                    verify=vw,graph=gw,solve=sw,audit=aw,work=vw+gw+sw+aw)
    if g is None:return finish(status='graph_or_view_budget')
    remaining=cap-vw-gw;safe=worst_case_audit_reserve(g.size,'enumeration',output_limit=limit)
    reserve=safe if allocation=='safe' else (min(safe,remaining//2) if allocation=='half' else 0)
    if reserve>remaining:return finish(status='audit_reserve')
    sb=remaining-reserve
    r=maximal_cliques(g,sb,degeneracy=degeneracy,pivoting=True,output_limit=limit);sw=r.work
    a=audit_enumeration_result(g,r,solver_budget=sb,audit_budget=remaining-sw,degeneracy=degeneracy,pivoting=True,output_limit=limit);aw=a.work
    if a.ok:return finish(r.witnesses,r.complete,r.status,True)
    # The independent audit increments checked_witnesses only after the actual
    # pairwise/maximality check. A cutoff retains its verified prefix, no
    # exhaustive claim. Refusal (e.g. invalid metadata) retains nothing.
    if a.status=='budget_exhausted':return finish(r.witnesses[:a.checked_witnesses],False,'audit_budget_exhausted',a.checked_witnesses>0)
    return finish(status='audit_refused')

def main():
    assert hashlib.sha256((HERE/'MAXIMAL_TOPOLOGY_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb=make_fixture(h,Request,Budget,extract,n,f,seed)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                neighbors={k:set() for k in p.ids}
                for a,b in p.compatible:neighbors[a].add(b);neighbors[b].add(a)
                vcheck=verify(w,v,eb,owner='owner');assert vcheck.ok
                sg,sgwork=graph_builder(w,v,CAP,'selected');assert sg is not None
                full=call(w,v,eb,CAP,32,'hash_topology',verify)
                truth=set(full.witnesses) if full.complete else None
                if f=='functional_product':exact_count=2**(n//2)
                else:exact_count=len(truth) if truth is not None else None
                def check(witnesses,complete):
                    assert len(set(witnesses))==len(witnesses)
                    for ws in witnesses:
                        assert len(ws)==len(set(ws)) and tuple(sorted(ws))==ws
                        assert all(b in neighbors[a] for a,b in combinations(ws,2))
                        extend=set(p.ids)-set(ws)
                        for a in ws:extend&=neighbors[a]
                        assert not extend
                    if complete:
                        if truth is not None:assert set(witnesses)==truth
                        if exact_count is not None:assert len(witnesses)==exact_count
                        if full.status=='output_limit':raise AssertionError('complete vs proven more than 32')
                for cap in (CAP,n*150,n*600):
                    states={b:graph_state(w,v,eb,cap,b,verify,sg if b=='sunk' else None) for b in ('selected','grouped','sunk')}
                    for limit in (8,32):
                        for mode in MODES:
                            r=full if cap==CAP and limit==32 and mode=='hash_topology' else call(w,v,eb,cap,limit,mode,verify)
                            assert r.work<=cap and len(r.witnesses)<=limit
                            check(r.witnesses,r.complete)
                            charges=dict(r.charges)
                            rows.append(dict(seed=seed,n=n,family=f,cap=cap,limit=limit,mode=mode,outputs=len(r.witnesses),status=r.status,
                                complete=r.complete,independent_complete=r.complete,local=r.locally_verified,exact_count=exact_count,
                                work=r.work,verify=r.verification_work,graph=0,solve=charges.get('production',0)+charges.get('preparation',0)+charges.get('output',0)+charges.get('entry',0),
                                audit=charges.get('audit_preparation',0)+charges.get('local_audit',0)+charges.get('audit_traversal',0)+charges.get('final_pin',0),
                                prod_candidates=r.production_candidates,audit_candidates=r.audit_candidates,production_complete=r.production_complete,common_sunk_graph=0))
                        for b,state in states.items():
                            for deg in (False,True):
                                for allocation in ('safe','half','optimistic'):
                                    r=control(state,cap,limit,deg,allocation);assert r['work']<=cap
                                    witnesses=r.pop('witnesses');check(witnesses,r['complete'])
                                    rows.append(dict(seed=seed,n=n,family=f,cap=cap,limit=limit,mode=b+('_deg' if deg else '_pivot')+'_'+allocation,
                                        outputs=len(witnesses),exact_count=exact_count,common_sunk_graph=sgwork if b=='sunk' else 0,**r))
                # Tight exact completion boundary for feasible full traversal.
                if full.complete:
                    r=call(w,v,eb,full.work,32,'hash_topology',verify);under=call(w,v,eb,full.work-1,32,'hash_topology',verify)
                    assert r.complete and r.work==full.work and not under.complete and under.locally_verified and under.witnesses==full.witnesses
    (HERE/'MAXIMAL_TOPOLOGY_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
