import hashlib,json,random
from itertools import combinations
from pathlib import Path
try:
    from .focus_topk import _qualified_focus,MODES
    from .benchmark_degree_sum_cache import load_actual,CAP,ENTRY
    from .view_representation_selector import _from_verified_edges
except ImportError:
    from focus_topk import _qualified_focus,MODES
    from benchmark_degree_sum_cache import load_actual,CAP,ENTRY
    from view_representation_selector import _from_verified_edges
HERE=Path(__file__).parent
LOCK='7970799a4d1856ac922cfe62b9e044d01409cfaaecb60958f00de02ca3e05715'
FAMILIES=('skew_duplicates','multisource_identical','single_subject','forward_pair','incoming_pair','triangle','source_ties','sparse_noise','dense_conflicts','mixed_sources')
FOCUS=('a0','f')
def make_fixture(h,R,B,E,n,f,seed):
    rng=random.Random(seed*10000+n*10+FAMILIES.index(f))
    entities={f'a{i}':'T' for i in range(2*n+20)}
    roles=(h.Role('f','T','T',True),h.Role('f2','T','T',True),h.Role('f3','T','T',True),h.Role('r','T','T',False),h.Role('q','T','T',False))
    obs=[];focal=max(4,n//3);values=2 if f=='skew_duplicates' else min(5,max(2,focal//2))
    for i in range(n):
        if i<focal:
            val=1+i%values
            if f=='skew_duplicates' and i>=2:val=1
            if f in ('multisource_identical','source_ties','mixed_sources'):src=f's{i%max(2,values)}'
            elif f=='sparse_noise':src=f's{i}'
            else:src='s0' if i%3 else 's1'
            a,p,b='a0','f',f'a{val}'
        else:
            j=i-focal;src='s0' if i%3 else 's1';v=1+j%values
            if f=='single_subject':a,p,b='a0',('f2','f3','r','q')[j%4],f'a{values+1+j%6}'
            elif f=='forward_pair':a,p,b=f'a{v}',('r','q','f2')[j%3],f'a{values+1+j%6}'
            elif f=='incoming_pair':a,p,b=f'a{values+1+j%4}','r','a0'
            elif f=='triangle':
                c=values+1+j%3
                if j%2:a,p,b=f'a{v}','r',f'a{c}'
                else:a,p,b=f'a{c}','q','a0'
            elif f=='dense_conflicts':a,p,b='a0',('f2','f3','r')[j%3],f'a{values+1+j%max(3,n//6)}'
            elif f=='sparse_noise':a,p,b=f'a{n+i}','r',f'a{n+i+1}';src=f'other{i}'
            elif f=='multisource_identical':a,p,b='a0','r',f'a{values+1+j%6}';src=f'other{i}'
            elif f=='source_ties':a,p,b='a0','r',f'a{values+1+j%6}';src=f's{j%max(2,values)}'
            elif f=='mixed_sources':
                a,p,b=(('a0','r',f'a{values+1+j%6}') if j%3==0 else (f'a{v}','q',f'a{values+1+j%6}'))
                src=f's{j%max(2,values)}'
            else:a,p,b='a0','r',f'a{values+1+j%6}'
        obs.append(h.Fact(f'r{i:04d}','C',a,p,b,src))
    rng.shuffle(obs);w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
    req=R('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=B(max_work_units=CAP,max_edges=n,max_nodes=2*n+20,max_seeds=len(subjects)+4,max_roles=16,max_rows=n,max_lookups=max(32,len(subjects)*len(roles)),max_role_checks=max(32,len(subjects)*len(roles)))
    v=E(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb

def exact_objects(graph,view):
    byid={e.id:e for e in view.edges};focal={i:byid[k].object for i,k in enumerate(graph.ids) if (byid[k].subject,byid[k].predicate)==FOCUS}
    best={obj:0 for obj in focal.values()}
    for mask in range(1<<graph.size):
        vals={obj for i,obj in focal.items() if mask>>i&1}
        if len(vals)!=1:continue
        if all((graph.rows[i]&(mask^(1<<i)))==(mask^(1<<i)) for i in range(graph.size) if mask>>i&1):
            o=next(iter(vals));best[o]=max(best[o],mask.bit_count())
    return best

def main():
    assert hashlib.sha256((HERE/'FOCUS_TOPK_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    h,oracle,R,B,E,V=load_actual();rows=[]
    for seed in (112101,112127,112139):
        for n in (12,32,96):
            for f in FAMILIES:
                w,v,eb=make_fixture(h,R,B,E,n,f,seed)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                pos={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden}
                verified=V(w,v,eb,owner='owner');assert verified.ok
                rep,_=_from_verified_edges(w,v,'owner',CAP);assert rep.ok;graph=rep.graph;common=ENTRY+verified.work_units+rep.work
                truth=exact_objects(graph,v) if n==12 else None
                byid={e.id:e for e in v.edges}
                cell=[]
                for factor in (100,300,1000):
                    total=common+n*factor
                    for mode in MODES:
                        z=_qualified_focus(w,v,eb,'owner',total,FOCUS,3,mode,V);assert z.work<=total
                        for a in z.alternatives:
                            assert len(a.witness)==a.cardinality and a.excluded_rows==n-a.cardinality and a.minimum_excluded_lower==n-a.upper_bound
                            ps=tuple(frozenset(x) for x in combinations(a.witness,2));assert all(x in pos and x not in hard for x in ps)
                            assert {byid[x].object for x in a.witness if (byid[x].subject,byid[x].predicate)==FOCUS}=={a.object}
                            assert a.sources==tuple(sorted({byid[x].source for x in a.witness}))
                            if truth is not None:
                                assert a.cardinality<=truth[a.object]<=a.upper_bound
                                if a.conditional_optimal:assert a.cardinality==truth[a.object]
                        if z.ranking_complete and truth is not None:
                            expected=tuple(sorted(truth,key=lambda o:(-truth[o],o))[:3]);assert tuple(a.object for a in z.alternatives)==expected
                        cell.append(dict(seed=seed,n=n,family=f,factor=factor,mode=mode,ok=z.ok,rank=z.ranking_complete,values=z.value_count,audited=z.audited_values,exact=z.exact_values,output=len(z.alternatives),
                            cardinality=sum(a.cardinality for a in z.alternatives),excluded=sum(a.excluded_rows for a in z.alternatives),work=z.work,increment=z.work-common,solver=z.solver_work,audit=z.audit_work,reason=z.reason,
                            alternatives=[(a.object,a.cardinality,a.upper_bound,a.conditional_optimal) for a in z.alternatives]))
                ranks={tuple((a[0],a[1]) for a in r['alternatives']) for r in cell if r['rank']};assert len(ranks)<=1,(seed,n,f,ranks)
                rows.extend(cell)
    (HERE/'FOCUS_TOPK_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
