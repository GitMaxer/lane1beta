import hashlib,json,random
from itertools import combinations
from pathlib import Path
try:
    from .benchmark_degree_sum_cache import (make_fixture as old_fixture,FAMILIES as BF,load_actual,CAP,ENTRY,brute,structured_truth,generic,run_call)
    from .view_representation_selector import _from_verified_edges
    from .relaxed_cover_interval import _qualified_interval
    from .direct_relaxed_interval import _qualified_direct
    from .allocated_relaxed_interval import _qualified_allocated
    from .hard_relaxed_cover import _qualified_hard_interval
    from .disjoint_hard_cover import _qualified_disjoint,MODES
except ImportError:
    from benchmark_degree_sum_cache import (make_fixture as old_fixture,FAMILIES as BF,load_actual,CAP,ENTRY,brute,structured_truth,generic,run_call)
    from view_representation_selector import _from_verified_edges
    from relaxed_cover_interval import _qualified_interval
    from direct_relaxed_interval import _qualified_direct
    from allocated_relaxed_interval import _qualified_allocated
    from hard_relaxed_cover import _qualified_hard_interval
    from disjoint_hard_cover import _qualified_disjoint,MODES
HERE=Path(__file__).parent
LOCK='60fba7d93e02132d8286329d058856d716133266f303347d95b6737409bf5f9a'
FAMILIES=BF+('hard_sparse_mix','hard_dense_mix')
def make_fixture(h,R,B,E,n,f,seed):
    if f in BF:return old_fixture(h,R,B,E,n,f,seed)
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    entities={f'a{i}':'T' for i in range(2*n+10)};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False));obs=[]
    # Distinct functional conflicts in first half, independent sparse or
    # compatible coobserved rows in second half, no cross source joins.
    for i in range(n):
        if i<n//2:a,p,b,s='a0','f',f'a{1+(i%max(2,n//6))}','hard'
        elif f=='hard_sparse_mix':a,p,b,s=f'a{n+i}','r',f'a{n+i+1}',f'other{i}'
        else:a,p,b,s=f'a{n}','r',f'a{n+i+1}','dense'
        obs.append(h.Fact(f'r{i:04d}','C',a,p,b,s))
    rng.shuffle(obs);w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
    req=R('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=B(max_work_units=CAP,max_edges=n,max_nodes=2*n+8,max_seeds=len(subjects)+4,max_roles=8,max_rows=n,max_lookups=max(16,len(subjects)*len(roles)),max_role_checks=max(16,len(subjects)*len(roles)))
    v=E(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb

def main():
    assert hashlib.sha256((HERE/'DISJOINT_HARD_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,R,B,E,V=load_actual();rows=[]
    for seed in (111101,111127,111139):
        for n in (12,32,96):
            for f in FAMILIES:
                w,v,eb=make_fixture(h,R,B,E,n,f,seed)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                pos={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden}
                verified=V(w,v,eb,owner='owner');assert verified.ok
                rep,_=_from_verified_edges(w,v,'owner',CAP);assert rep.ok;graph=rep.graph;common=ENTRY+verified.work_units+rep.work
                for param in ({'k':3},{'numerator':2,'denominator':3}):
                    truth=brute(p,param) if n==12 else (structured_truth(w,v,f,param) if f in BF else None)
                    for factor in (100,200,1000):
                        total=common+n*factor
                        def add(mode,ws,U,work,**extra):
                            assert work<=total
                            L=0 if ws is None else len(ws)
                            if ws is not None:
                                ps=tuple(frozenset(x) for x in combinations(ws,2));assert not any(x in hard for x in ps)
                                deg=[sum(x in pos and a in x for x in ps) for a in ws]
                                if 'k' in param:assert all(L-1-d<=2 for d in deg)
                                else:assert all(3*d>=2*(L-1) for d in deg)
                                assert 0<=L<=U<=n
                            else:U=n
                            if truth is not None:assert L<=truth<=U
                            rows.append(dict(seed=seed,n=n,family=f,criterion='k3' if 'k' in param else 'qc23',factor=factor,mode=mode,ok=ws is not None,L=L,U=U,gap=U-L,equal=ws is not None and L==U,work=work,increment=work-common,truth=truth,**extra))
                        for mode in MODES:
                            r=_qualified_disjoint(w,v,eb,'owner',total,param.get('k'),param.get('numerator'),param.get('denominator'),mode,V)
                            add(mode,r.lower.witness if r.ok else None,r.U if r.ok else n,r.work,parts=len(r.upper.hard.partitions) if r.ok else 0,classes=len(r.upper.classes) if r.ok else 0)
                        for mode in ('greedy_combined','functional_combined'):
                            r=_qualified_hard_interval(w,v,eb,'owner',total,param.get('k'),param.get('numerator'),param.get('denominator'),mode,V)
                            add(mode,r.lower.witness if r.ok else None,r.U if r.ok else n,r.work)
                        r=_qualified_direct(w,v,eb,'owner',total,param.get('k'),param.get('numerator'),param.get('denominator'),V)
                        add('identity_interval',r.lower.witness if r.ok else None,r.U if r.ok else n,r.work)
                        z=_qualified_allocated(w,v,eb,'owner',total,param.get('k'),param.get('numerator'),param.get('denominator'),'cost_cap',V);r=z.result
                        add('allocated_cost_cap',r.lower.witness if r.ok else None,r.U if r.ok else n,r.work)
                        r=_qualified_interval(w,v,eb,'owner',total,param.get('k'),param.get('numerator'),param.get('denominator'),V)
                        add('weighted_interval',r.lower.search.witness if r.ok else None,r.U if r.ok else n,r.work)
                        r=generic(graph,n*factor,param,'pruned','half');s=r['search']
                        add('generic_half',s.witness if s else None,n,common+r['work'])
    (HERE/'DISJOINT_HARD_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
