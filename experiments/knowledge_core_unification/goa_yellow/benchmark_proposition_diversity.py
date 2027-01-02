import hashlib,json,random
from itertools import combinations
from pathlib import Path
try:
    from .proposition_diversity import MODES,proposition_diverse_witness
    from .test_grouped_fact_masks import load_actual
    from .benchmark_source_diversity import make_fixture as source_fixture
except ImportError:
    from proposition_diversity import MODES,_proposition_diverse_witness
    from test_grouped_fact_masks import load_actual
    from benchmark_source_diversity import make_fixture as source_fixture
HERE=Path(__file__).parent
LOCK='223e468ee6fefe249be13a9a273a9edeb2a5a47833945beee3d8918b8c916b94'
FAMILIES=('sparse','dense','forbidden_heavy','typed_chain','mixed','duplicate_source','multi_source_proposition','subject_cycle','two_subject_asymmetric','many_subject')
SEEDS=(71001,71003,71009);SIZES=(8,24,64,128);CAP=10**9

def make_fixture(h,Request,Budget,extract,n,f,seed):
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    if f in FAMILIES[:7]:w,v,eb,_=source_fixture(h,Request,Budget,extract,n,f,seed)
    else:
        entities={f'a{i}':'T' for i in range(n+8)}
        roles=tuple(h.Role(f'r{i}','T','T',i%3==0) for i in range(6));obs=[]
        for i in range(n):
            if f=='subject_cycle':
                k=i//12;local=i%12;a=local%3;b=(a+1)%3
                s,p,o,src=f'a{3*k+a}',f'r{local//3}',f'a{3*k+b}',f'cycle{k%3}'
            elif f=='two_subject_asymmetric':
                # A->B subset; A also points elsewhere, B unrestricted with
                # functional alternatives. Reverse alternative exists too.
                a=i%2;target=1-a if i%5<3 else 2+i%max(2,n//4)
                s,p,o,src=f'a{a}',f'r{i%6}',f'a{target}','shared'
            else:
                width=max(4,int(n**.5)*2);a=rng.randrange(width);b=rng.randrange(width)
                s,p,o,src=f'a{a}',f'r{rng.randrange(6)}',f'a{b}',f's{rng.randrange(2)}'
            obs.append(h.Fact(f'r{i:04d}','C',s,p,o,src))
        w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
        req=Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=Budget(max_work_units=CAP,max_edges=n,max_nodes=2*n+8,max_seeds=len(subjects)+4,
                  max_lookups=max(16,len(subjects)*len(roles)),max_rows=n,max_role_checks=max(16,len(subjects)*len(roles)))
        v=extract(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    utilities=tuple((p,rng.randrange(16)) for p in sorted({(e.subject,e.predicate,e.object) for e in v.edges}))
    return w,v,eb,utilities

def call(w,v,eb,utilities,cap,mode,verify):
    if __package__:return proposition_diverse_witness(w,v,eb,utilities,owner='owner',total_budget=cap,mode=mode)
    return _proposition_diverse_witness(w,v,eb,utilities,'owner',cap,mode,verify)

def main():
    assert hashlib.sha256((HERE/'PROPOSITION_DIVERSITY_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb,u=make_fixture(h,Request,Budget,extract,n,f,seed)
                truth=call(w,v,eb,u,CAP,'direct_topology',verify);assert truth.ok and truth.independently_optimal,(f,n,truth)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                allowed={frozenset(x) for x in p.compatible};lookup={e.id:e for e in v.edges};weights=dict(u)
                for cap in (CAP,n*150,n*600):
                    for mode in MODES:
                        r=call(w,v,eb,u,cap,mode,verify);assert r.work<=cap
                        if r.ok:
                            assert r.upper_bound==truth.objective and r.objective<=truth.objective,(f,n,mode,r,truth)
                            if mode in ('subject_topology','direct_topology') or r.search_complete:assert r.objective==truth.objective
                            if cap==CAP:assert r.independently_optimal
                            selected=[lookup[k] for k in r.witness];props={(x.subject,x.predicate,x.object) for x in selected}
                            assert len(props)==len(selected) and sum(weights[x] for x in props)==r.objective
                            assert all(frozenset((a.id,b.id)) in allowed for a,b in combinations(selected,2))
                        elif cap==CAP:raise AssertionError((f,n,mode,r))
                        stats=r.audit.stats if r.ok else None
                        rows.append(dict(seed=seed,n=n,family=f,cap=cap,mode=mode,ok=r.ok,score=r.objective,truth=truth.objective,
                             optimal=r.independently_optimal,complete=r.search_complete,work=r.work,verify=r.verification_work,graph=r.graph_work,
                             prep=r.preparation_work,solve=r.solver_work,audit=r.audit_work,reason=r.reason,witness=len(r.witness),props=len(u),
                             duplicates=stats.duplicate_rows if stats else None,subjects=stats.single_subjects if stats else None,
                             pairs=stats.pair_candidates if stats else None,triangles=stats.triangle_candidates if stats else None,
                             extraction=v.cost.work_units))
                for mode in ('subject_topology','direct_topology'):
                    r=call(w,v,eb,u,CAP,mode,verify);eq=call(w,v,eb,u,r.work,mode,verify);under=call(w,v,eb,u,r.work-1,mode,verify)
                    assert eq.ok and eq.work==r.work and not under.ok and not under.witness and under.work<=under.budget
    (HERE/'PROPOSITION_DIVERSITY_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
