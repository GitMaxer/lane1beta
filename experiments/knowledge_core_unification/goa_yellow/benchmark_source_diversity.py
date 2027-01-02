import hashlib,json,random
from pathlib import Path
try:
    from .source_diversity import MODES,source_diverse_witness
    from .test_grouped_fact_masks import load_actual
    from .benchmark_representation_selector import fixture
except ImportError:
    from source_diversity import MODES,_source_diverse_witness
    from test_grouped_fact_masks import load_actual
    from benchmark_representation_selector import fixture
HERE=Path(__file__).parent
LOCK='6a76ba2f39c36d9c27ea09f78658628043ed767f2922218436909b56077a23be'
FAMILIES=('sparse','dense','forbidden_heavy','typed_chain','mixed','duplicate_source','multi_source_proposition')
SEEDS=(61001,61007,61013);SIZES=(8,24,64,128);CAP=10**9

def make_fixture(h,Request,Budget,extract,n,f,seed):
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    if f in ('duplicate_source','multi_source_proposition'):
        entities={f'a{i}':'T' for i in range(n+2)}
        roles=(h.Role('f','T','T',True),h.Role('r','T','T',False));obs=[]
        for i in range(n):
            if f=='duplicate_source':
                # Many observations from one source, many propositions, no
                # multiple independent support despite large cardinal clique.
                s,p,o,src='a0','r',f'a{i%max(2,n//4)+1}','repeat'
            else:
                # Several functional alternatives with repeated and truly
                # distinct recorded sources per proposition, no false joining.
                s,p,o,src='a0','f',f'a{i%4+1}',f's{rng.randrange(max(2,n//6))}'
            obs.append(h.Fact(f'r{i:04d}','C',s,p,o,src))
        world=h.Map(entities,roles,tuple(obs));keys=tuple(x.key for x in obs)
    else:world,keys=fixture(h,f,n,seed)
    subjects=tuple(sorted({world.records[k].subject for k in keys}));roles=tuple(r.name for r in world.roles)
    req=Request('owner',world.version,'C',roles,1,subjects=subjects,expected_scope_version=world.scope_versions['C'])
    eb=Budget(max_work_units=CAP,max_edges=n,max_nodes=2*n+8,max_seeds=len(subjects)+4,
              max_lookups=max(16,len(subjects)*len(roles)),max_rows=n,max_role_checks=max(16,len(subjects)*len(roles)))
    view=extract(world,req,eb,owner='owner');assert view.complete and set(keys)=={e.id for e in view.edges}
    # Explicit caller-chosen integer objective; no inferred credibility.
    utilities=tuple((s,rng.randrange(0,12)) for s in sorted({e.source for e in view.edges}))
    return world,view,eb,utilities

def call(w,v,eb,utilities,cap,mode,verify):
    if __package__:return source_diverse_witness(w,v,eb,utilities,owner='owner',total_budget=cap,mode=mode)
    return _source_diverse_witness(w,v,eb,utilities,'owner',cap,mode,verify)

def main():
    assert hashlib.sha256((HERE/'SOURCE_DIVERSITY_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb,utilities=make_fixture(h,Request,Budget,extract,n,f,seed)
                truth=call(w,v,eb,utilities,CAP,'sorted_reference',verify)
                assert truth.ok and truth.independently_optimal
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                for cap in (CAP,n*100,n*400):
                    for mode in MODES:
                        r=call(w,v,eb,utilities,cap,mode,verify)
                        assert r.work<=cap
                        if r.ok:
                            assert r.upper_bound==truth.objective and r.objective<=truth.objective
                            if mode in ('theorem','sorted_reference') or r.search_complete:assert r.objective==truth.objective
                            if cap==CAP and mode!='greedy':assert r.independently_optimal
                            lookup={e.id:e for e in v.edges};weights=dict(utilities)
                            chosen=[lookup[k] for k in r.witness]
                            assert len({e.source for e in chosen})==len(chosen)
                            assert sum(weights[e.source] for e in chosen)==r.objective
                            allowed={tuple(sorted(x)) for x in p.compatible}
                            from itertools import combinations
                            assert all(tuple(sorted((a.id,b.id))) in allowed for a,b in combinations(chosen,2))
                        elif cap==CAP:raise AssertionError((f,n,mode,r))
                        rows.append(dict(seed=seed,n=n,family=f,cap=cap,mode=mode,ok=r.ok,score=r.objective,
                             truth=truth.objective,optimal=r.independently_optimal,complete=r.search_complete,
                             work=r.work,verify=r.verification_work,graph=r.graph_work,prep=r.preparation_work,
                             solve=r.solver_work,audit=r.audit_work,reason=r.reason,witness=len(r.witness),sources=len(utilities),extraction=v.cost.work_units))
                # Exact cap/one-less boundaries for grouped methods.
                for mode in ('theorem','sorted_reference'):
                    r=call(w,v,eb,utilities,CAP,mode,verify)
                    eq=call(w,v,eb,utilities,r.work,mode,verify);under=call(w,v,eb,utilities,r.work-1,mode,verify)
                    assert eq.ok and eq.work==r.work and not under.ok and not under.witness and under.work<=under.budget
    (HERE/'SOURCE_DIVERSITY_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
