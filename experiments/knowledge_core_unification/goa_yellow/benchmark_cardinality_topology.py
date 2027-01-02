import hashlib,json,random
from itertools import combinations
from pathlib import Path
from dataclasses import replace
try:
    from .cardinality_topology import MODES,cardinality_compatibility_witness
    from .test_grouped_fact_masks import load_actual
    from .benchmark_proposition_diversity import make_fixture as prop_fixture,FAMILIES as PF
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .grouped_fact_masks import grouped_fact_graph,verify_group_certificate
    from .hybrid_clique import hybrid_max_clique
    from .root_certificate import root_certificate_max_clique
    from .budget_audit import audit_hybrid_result,audit_root_certificate,worst_case_audit_reserve
except ImportError:
    from cardinality_topology import MODES,_cardinality_witness
    from test_grouped_fact_masks import load_actual
    from benchmark_proposition_diversity import make_fixture as prop_fixture,FAMILIES as PF
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from grouped_fact_masks import grouped_fact_graph,verify_group_certificate
    from hybrid_clique import hybrid_max_clique
    from root_certificate import root_certificate_max_clique
    from budget_audit import audit_hybrid_result,audit_root_certificate,worst_case_audit_reserve
HERE=Path(__file__).parent
LOCK='d932cb93029ff0574496ae733d6657d389cfc9011e0d1896d031e21bb8eb7d05'
FAMILIES=PF+('duplicated_functional_skew','multisource_identical')
SEEDS=(81001,81007,81013);SIZES=(8,24,64,128);CAP=10**9

def make_fixture(h,Request,Budget,extract,n,f,seed):
    if f in PF:
        w,v,eb,_=prop_fixture(h,Request,Budget,extract,n,f,seed);return w,v,eb
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    entities={f'a{i}':'T' for i in range(n+8)};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False));obs=[]
    for i in range(n):
        if f=='duplicated_functional_skew':
            mode=i%8
            if mode<3:a,p,b,src='a0','f','a1','one'
            elif mode<5:a,p,b,src='a0','f','a2','one'
            elif mode<7:a,p,b,src='a0','r','a1','one'
            else:a,p,b,src='a1','r',f'a{3+i%4}','one'
        else:
            if i%5<3:a,p,b,src='a0','f','a1',f's{rng.randrange(max(2,n//8))}'
            elif i%5==3:a,p,b,src='a0','f','a2',f's{rng.randrange(4)}'
            else:a,p,b,src='a1','r','a0',f's{rng.randrange(4)}'
        obs.append(h.Fact(f'r{i:04d}','C',a,p,b,src))
    w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
    req=Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=Budget(max_work_units=CAP,max_edges=n,max_nodes=2*n+8,max_seeds=len(subjects)+4,
              max_lookups=max(16,len(subjects)*len(roles)),max_rows=n,max_role_checks=max(16,len(subjects)*len(roles)))
    v=extract(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb

def call(w,v,eb,cap,mode,verify):
    if __package__:return cardinality_compatibility_witness(w,v,eb,owner='owner',total_budget=cap,mode=mode)
    return _cardinality_witness(w,v,eb,'owner',cap,mode,verify)

def graph_builder(w,v,budget,builder):
    if builder=='selected':
        if budget<ENTRY_FEE:return None,0
        rep,_=_from_verified_edges(w,v,'owner',budget);return rep.graph if rep.ok else None,rep.work
    g=grouped_fact_graph(w,keys=tuple(e.id for e in v.edges),owner='owner',generation=w.version,scope=v.context,scope_version=v.scope_version,budget=budget)
    work=g.work
    if not g.ok:return None,work
    a=verify_group_certificate(w,g,owner='owner',budget=budget-work);work+=a.work
    return g.graph if a.ok else None,work

def control(w,v,eb,cap,builder,solver,optimistic,verify,sunk_graph=None):
    vcheck=verify(w,v,replace(eb,max_work_units=min(eb.max_work_units,cap)),owner='owner');vw=vcheck.work_units;gw=sw=aw=0
    def finish(ok=False,witness=(),complete=False,ind=False,upper=None):
        return dict(ok=ok,witness_ids=witness,count=len(witness) if ok else None,complete=complete,ind=ind,upper=upper,
                    verify=vw,graph=gw,solve=sw,audit=aw,work=vw+gw+sw+aw)
    if not vcheck.ok or not v.complete:return finish()
    if sunk_graph is not None:g=sunk_graph
    else:g,gw=graph_builder(w,v,cap-vw,builder)
    if g is None:return finish()
    remaining=cap-vw-gw;kind='hybrid' if solver=='hybrid' else 'root_certificate'
    reserve=0 if optimistic else worst_case_audit_reserve(g.size,kind)
    if reserve>remaining:return finish()
    sb=remaining-reserve
    if solver=='hybrid':
        r=hybrid_max_clique(g,sb,policy='always_color');s=r.search;sw=s.work
        a=audit_hybrid_result(g,r,solver_budget=sb,audit_budget=remaining-sw);upper=g.size
        ind=a.ok and len(s.witness)==g.size
    else:
        r=root_certificate_max_clique(g,sb);s=r.search;sw=s.work
        a=audit_root_certificate(g,r,solver_budget=sb,audit_budget=remaining-sw);upper=r.independent_upper
        ind=a.ok and a.independently_certified
    aw=a.work
    if not a.ok:return finish()
    return finish(True,s.witness,s.complete,ind,upper)

def main():
    assert hashlib.sha256((HERE/'CARDINALITY_TOPOLOGY_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb=make_fixture(h,Request,Budget,extract,n,f,seed)
                truth=call(w,v,eb,CAP,'cardinality_direct',verify);assert truth.ok and truth.independently_optimal
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                allowed={frozenset(x) for x in p.compatible}
                vcheck=verify(w,v,eb,owner='owner');assert vcheck.ok
                sg,sgwork=graph_builder(w,v,CAP,'selected');assert sg is not None
                for cap in (CAP,n*150,n*600):
                    for mode in MODES:
                        r=call(w,v,eb,cap,mode,verify);assert r.work<=cap
                        if r.ok:
                            assert r.cardinality==truth.cardinality and r.upper_bound==truth.cardinality
                            assert all(frozenset(x) in allowed for x in combinations(r.witness,2))
                        elif cap==CAP:raise AssertionError((f,n,r))
                        stats=r.audit.stats if r.ok else None
                        rows.append(dict(seed=seed,n=n,family=f,cap=cap,mode=mode,ok=r.ok,count=r.cardinality,truth=truth.cardinality,
                             optimal=r.independently_optimal,complete=r.independently_optimal,ind=r.independently_optimal,
                             work=r.work,verify=r.verification_work,graph=0,prep=r.preparation_work,solve=r.solver_work,audit=r.audit_work,
                             duplicate_rows=stats.compressed_duplicate_rows if stats else None,winning_kind=stats.winning_kind if stats else None,
                             pairs=stats.pair_candidates if stats else None,triangles=stats.triangle_candidates if stats else None,
                             multisource_props=stats.multisource_propositions if stats else None,extraction=v.cost.work_units))
                    for builder in ('selected','grouped','sunk'):
                        for solver in ('hybrid','root'):
                            for opt in (False,True):
                                r=control(w,v,eb,cap,builder,solver,opt,verify,sg if builder=='sunk' else None)
                                assert r['work']<=cap
                                if r['ok']:
                                    assert r['count']<=truth.cardinality<=r['upper']
                                    assert all(frozenset(x) in allowed for x in combinations(r['witness_ids'],2))
                                    if r['complete']:assert r['count']==truth.cardinality
                                r.pop('witness_ids')
                                rows.append(dict(seed=seed,n=n,family=f,cap=cap,mode=builder+'_'+solver+('_optimistic' if opt else '_safe'),
                                    truth=truth.cardinality,optimal=r['ok'] and r['count']==truth.cardinality,
                                    common_sunk_graph=sgwork if builder=='sunk' else 0,extraction=v.cost.work_units,**r))
                for mode in MODES:
                    r=call(w,v,eb,CAP,mode,verify);eq=call(w,v,eb,r.work,mode,verify);under=call(w,v,eb,r.work-1,mode,verify)
                    assert eq.ok and eq.work==r.work and not under.ok and not under.witness and under.work<=under.budget
    (HERE/'CARDINALITY_TOPOLOGY_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
