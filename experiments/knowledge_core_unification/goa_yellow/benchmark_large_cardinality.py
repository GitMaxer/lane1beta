import json,random
from itertools import combinations
from pathlib import Path
try:
    from .large_cardinality_topology import _run,CONTRACT
    from .benchmark_cardinality_topology import call,control
    from .test_grouped_fact_masks import load_actual
except ImportError:
    from large_cardinality_topology import _run,CONTRACT
    from benchmark_cardinality_topology import call,control
    from test_grouped_fact_masks import load_actual

FAMILIES=('triangle','functional_pair','multisource','mixed','sparse_disjoint','cycle4','dense16','irrelevant')
SEEDS=(73109,73123);SIZES=(128,512,1024,2048,4096)

def fixture(h,Request,Budget,extract,n,f,seed):
    rng=random.Random(seed+n);roles=(h.Role('f','T','T',True),h.Role('r','T','T',False));spec=[]
    prototypes={
        'triangle':(('a','r','b','one'),('b','r','c','one'),('c','r','a','one'),('a','f','z','two')),
        'functional_pair':(('a','f','b','one'),('a','f','z','one'),('a','r','b','one'),('b','r','z','one'),('b','f','c','one'),('a','r','z','one')),
        'multisource':(('a','f','b','one'),('a','f','b','two'),('a','f','b','three'),('a','f','z','one'),('a','f','z','two'),('a','r','c','one')),
        'mixed':(('a','f','b','one'),('a','f','c','one'),('a','r','b','one'),('b','r','c','one'),('c','r','a','one'),('a','f','b','two'),('b','f','a','two'),('d','r','e','three'),('a','r','z','one'))}
    if f in prototypes:
        p=prototypes[f];spec=[rng.choice(p) for _ in range(n)]
    elif f in ('sparse_disjoint','irrelevant'):
        spec=[(f'a{i}','r',f'b{i}','one') for i in range(n)]
    elif f=='cycle4':
        spec=[(f'a{i//4}_{i%4}','r',f'a{i//4}_{(i+1)%4}','one') for i in range(n)]
    else:
        p=[(f'a{i:02d}','r',f'a{j:02d}','one') for i in range(16) for j in range(16) if i!=j]
        spec=[rng.choice(p) for _ in range(n)]
    obs=[h.Fact(f'k{i:05d}','C',a,p,b,s) for i,(a,p,b,s) in enumerate(spec)];subjects=tuple(sorted({a for a,p,b,s in spec}));entities={x:'T' for a,p,b,s in spec for x in (a,b)}
    if f=='irrelevant':
        for i in range(n):
            a=f'global{i}';entities[a]='T';obs.append(h.Fact(f'extra{i:05d}','other',a,'r',a,'global'))
    w=h.Map(entities,roles,tuple(obs));req=Request('owner',w.version,'C',tuple(r.name for r in roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=Budget(max_work_units=10**9,max_edges=n,max_nodes=2*n+8,max_seeds=len(subjects),max_rows=n,max_lookups=len(subjects)*2,max_role_checks=len(subjects)*2)
    v=extract(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb,spec

def independent(w,v,spec,f,oracle):
    from collections import Counter
    weights=Counter(spec)
    # Distinct sparse motifs have a known exact upper independent of solver:
    # all isolated directed rows incompatible; chordless disjoint 4-cycle
    # any compatible 2 rows adjacent arcs, no compatible triple.
    if f in ('sparse_disjoint','irrelevant'):return 1
    if f=='cycle4':return 2
    if f=='dense16':
        # Exhaustive tiny subject-pair/triple orientations independently via
        # weighted arc counts; one subject free, pairs require one side's
        # complete outgoing set directed to the other, or all cycle arcs.
        sub=sorted({a for a,p,b,s in spec});c={(a,b):z for (a,p,b,s),z in weights.items()};tot={a:sum(z for (x,b),z in c.items() if x==a) for a in sub}
        return max([*tot.values(),*(c.get((a,b),0)+tot[b] for a in sub for b in sub if a!=b),*(c.get((a,b),0)+c.get((b,d),0)+c.get((d,a),0) for a,b,d in __import__('itertools').permutations(sub,3) if c.get((a,b),0) and c.get((b,d),0) and c.get((d,a),0))])
    # Actual representative pair classification, exhaustive weighted subsets.
    representatives={}
    for e in v.edges:representatives.setdefault((e.subject,e.predicate,e.object,e.source),e.id)
    keys=tuple(representatives.values());q=oracle(w,scope=v.context,version=w.version,scope_version=v.scope_version,keys=keys,budget=len(keys)+len(keys)*(len(keys)-1)//2)
    allowed={frozenset(x) for x in q.compatible};weighted={k:weights[p] for p,k in representatives.items()}
    return max(sum(weighted[k] for k in ks) for r in range(len(keys)+1) for ks in combinations(keys,r) if all(frozenset(pair) in allowed for pair in combinations(ks,2)))

def main():
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb,spec=fixture(h,Request,Budget,extract,n,f,seed);truth=independent(w,v,spec,f,oracle);xc=v.cost.work_units
                for factor in (100,300,10000):
                    total=n*factor;cap=total-xc;assert cap>=0
                    for mode in ('large','cardinality_topology','cardinality_direct'):
                        r=_run(w,v,eb,'owner',cap,n,CONTRACT,verify) if mode=='large' else call(w,v,eb,cap,mode,verify)
                        assert r.work+xc<=total
                        if r.ok:assert r.independently_optimal and r.cardinality==truth
                        else:assert not r.witness
                        if factor==10000 and (mode=='large' or n<=512):assert r.ok,(seed,n,f,mode,r.reason)
                        rows.append(dict(seed=seed,n=n,family=f,factor=factor,mode=mode,ok=r.ok,ind=r.independently_optimal,truth=truth,count=r.cardinality,work=r.work+xc,extraction=xc,verify=r.verification_work,prep=r.preparation_work,solve=r.solver_work,audit=r.audit_work,reason=r.reason))
                    if n<=512:
                        for b in ('selected','grouped'):
                            r=control(w,v,eb,cap,b,'root',True,verify);assert r['work']+xc<=total
                            if r['ok']:assert r['count']<=truth and (not r['complete'] or r['count']==truth)
                            rows.append(dict(seed=seed,n=n,family=f,factor=factor,mode=b+'_root',ok=r['ok'],ind=r['ind'],truth=truth,count=r['count'],work=r['work']+xc,extraction=xc,verify=r['verify'],prep=r['graph'],solve=r['solve'],audit=r['audit']))
                print(seed,n,f,truth,flush=True)
    Path(__file__).with_name('LARGE_CARDINALITY_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
