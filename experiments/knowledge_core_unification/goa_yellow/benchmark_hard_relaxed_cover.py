import hashlib,json
from itertools import combinations
from pathlib import Path
try:
    from .benchmark_degree_sum_cache import (make_fixture,FAMILIES,load_actual,SIZES,CAP,ENTRY,brute,structured_truth,generic,active_call,run_call)
    from .view_representation_selector import _from_verified_edges
    from .relaxed_cover_interval import _qualified_interval
    from .direct_relaxed_interval import _qualified_direct
    from .allocated_relaxed_interval import _qualified_allocated
    from .hard_relaxed_cover import _qualified_hard_interval,MODES
    from .anytime_cover import audited_cover_escrow
except ImportError:
    from benchmark_degree_sum_cache import (make_fixture,FAMILIES,load_actual,SIZES,CAP,ENTRY,brute,structured_truth,generic,active_call,run_call)
    from view_representation_selector import _from_verified_edges
    from relaxed_cover_interval import _qualified_interval
    from direct_relaxed_interval import _qualified_direct
    from allocated_relaxed_interval import _qualified_allocated
    from hard_relaxed_cover import _qualified_hard_interval,MODES
    from anytime_cover import audited_cover_escrow
HERE=Path(__file__).parent
LOCK='c36d9616911730f9389ff588ed3fb39b6420c3d793e96736256270cd616ede17'
def main():
    assert hashlib.sha256((HERE/'HARD_RELAXED_COVER_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,R,B,E,V=load_actual();rows=[]
    for seed in (110101,110107,110121,110127):
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb=make_fixture(h,R,B,E,n,f,seed)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                pos={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden}
                verified=V(w,v,eb,owner='owner');assert verified.ok
                rep,_=_from_verified_edges(w,v,'owner',CAP);assert rep.ok;graph=rep.graph;common=ENTRY+verified.work_units+rep.work
                for param in ({'k':3},{'numerator':2,'denominator':3}):
                    truth=brute(p,param) if n<=12 else structured_truth(w,v,f,param)
                    cell=[]
                    for factor in (50,100,200,1000):
                        total=common+n*factor
                        def add(mode,ws,U,work,complete=False,**extra):
                            assert work<=total
                            L=0 if ws is None else len(ws)
                            if ws is not None:
                                ps=tuple(frozenset(x) for x in combinations(ws,2))
                                assert not any(x in hard for x in ps)
                                deg=[sum(x in pos and a in x for x in ps) for a in ws]
                                if 'k' in param:assert all(L-1-d<=2 for d in deg)
                                else:assert all(3*d>=2*(L-1) for d in deg)
                                assert 0<=L<=U<=n
                            else:U=n
                            if truth is not None:assert L<=truth<=U
                            cell.append(dict(seed=seed,n=n,family=f,criterion='k3' if 'k' in param else 'qc23',factor=factor,mode=mode,ok=ws is not None,L=L,U=U,gap=U-L,equal=ws is not None and L==U,work=work,increment=work-common,complete=complete,truth=truth,**extra))
                        for mode in MODES:
                            r=_qualified_hard_interval(w,v,eb,'owner',total,param.get('k'),param.get('numerator'),param.get('denominator'),mode,V)
                            add(mode,r.lower.witness if r.ok else None,r.U if r.ok else n,r.work,False,hard_parts=len(r.upper.hard.partitions) if r.ok else 0,hard_upper=r.upper.hard.upper if r.ok else n)
                        z=_qualified_allocated(w,v,eb,'owner',total,param.get('k'),param.get('numerator'),param.get('denominator'),'cost_cap',V);r=z.result
                        add('allocated_cost_cap',r.lower.witness if r.ok else None,r.U if r.ok else n,r.work,False)
                        d=_qualified_direct(w,v,eb,'owner',total,param.get('k'),param.get('numerator'),param.get('denominator'),V)
                        add('identity_interval',d.lower.witness if d.ok else None,d.U if d.ok else n,d.work,False,
                            classes=len(d.upper.classes) if d.ok else 0,trace=len(d.upper.trace) if d.ok else 0)
                        z=_qualified_interval(w,v,eb,'owner',total,param.get('k'),param.get('numerator'),param.get('denominator'),V)
                        add('weighted_interval',z.lower.search.witness if z.ok else None,z.U if z.ok else n,z.work,
                            z.lower.search.complete if z.ok else False,classes=len(z.bound.certificate.classes) if z.ok else 0,trace=len(z.bound.certificate.trace) if z.ok else 0)
                        for route in ('old_count_auto',):
                            r=run_call(w,v,eb,total,'singleton_bypass',param,V) if route=='old_count_auto' else active_call(w,v,eb,total,'count','minimum','singleton_bypass',V,param).result
                            add(route,r.search.witness if r.ok else None,n,r.work,r.search.complete if r.ok else False)
                        for allocation in ('half',):
                            r=generic(graph,n*factor,param,'pruned',allocation);s=r['search']
                            add('generic_'+allocation,s.witness if s else None,n,common+r['work'],s.complete if s else False)
                        # Strict clique is a valid relaxed lower. Its color
                        # bound is NOT a valid relaxed upper. Charge mask
                        # conversion and witness tuple before returning.
                        fee=3+n*(2+3*max(1,(n+63)//64))
                        a=audited_cover_escrow(graph,max(0,n*factor-fee))
                        if a.ok:
                            mask=a.result.clique;ws=tuple(graph.ids[i] for i in range(n) if mask>>i&1)
                            add('anytime_clique_lower',ws,n,common+a.work+fee)
                        else:add('anytime_clique_lower',None,n,common+a.work)
                    complete={r['L'] for r in cell if r['complete']};assert len(complete)<=1
                    if truth is not None:assert not complete or complete=={truth}
                    rows.extend(cell)
    (HERE/'HARD_RELAXED_COVER_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
