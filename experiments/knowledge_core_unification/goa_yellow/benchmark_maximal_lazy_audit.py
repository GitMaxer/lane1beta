import hashlib,json
from itertools import combinations
try:
    from .benchmark_maximal_topology import *
    from .maximal_lazy_audit import maximal_compatibility_witnesses_lazy
except ImportError:
    from benchmark_maximal_topology import *
    from maximal_lazy_audit import _lazy_witnesses
LOCK2='9ad9f38a31b95a9d054a50aeac26233e37c9b8f43bef3abcfadd23d091d6a2d8'

def lazy_call(w,v,eb,cap,limit,mode,strategy,verify):
    if __package__:return maximal_compatibility_witnesses_lazy(w,v,eb,owner='owner',total_budget=cap,output_limit=limit,mode=mode,strategy=strategy)
    return _lazy_witnesses(w,v,eb,'owner',cap,limit,mode,strategy,verify)

def main():
    assert hashlib.sha256((HERE/'MAXIMAL_LAZY_AUDIT_PROTOCOL.md').read_bytes()).hexdigest()==LOCK2
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in (91101,91109):
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb=make_fixture(h,Request,Budget,extract,n,f,seed)
                p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                neighbors={k:set() for k in p.ids}
                for a,b in p.compatible:neighbors[a].add(b);neighbors[b].add(a)
                sg,sgwork=graph_builder(w,v,CAP,'selected');assert sg is not None
                full=call(w,v,eb,CAP,32,'hash_topology',verify);truth=set(full.witnesses) if full.complete else None
                exact_count=2**(n//2) if f=='functional_product' else len(truth) if truth is not None else None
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
                        if full.status=='output_limit':raise AssertionError
                for cap in (CAP,n*150,n*600):
                    states={b:graph_state(w,v,eb,cap,b,verify,sg if b=='sunk' else None) for b in ('selected','grouped','sunk')}
                    for limit in (8,32):
                        for mode in MODES:
                            for strategy in ('compiled','lazy','adaptive'):
                                if strategy=='compiled':
                                    r=call(w,v,eb,cap,limit,mode,verify);lazy=compiled=0;switched=False;I=excess=0
                                else:
                                    x=lazy_call(w,v,eb,cap,limit,mode,strategy,verify);r=x.enumeration;lazy=x.lazy_checks;compiled=x.compiled_checks;switched=x.switched;I=x.compilation_charge;excess=x.signed_excess
                                assert r.work<=cap and len(r.witnesses)<=limit;check(r.witnesses,r.complete)
                                charges=dict(r.charges)
                                rows.append(dict(seed=seed,n=n,family=f,cap=cap,limit=limit,mode=strategy+'_'+mode,outputs=len(r.witnesses),status=r.status,
                                    complete=r.complete,independent_complete=r.complete,local=r.locally_verified,exact_count=exact_count,work=r.work,
                                    verify=r.verification_work,graph=0,solve=charges.get('production',0)+charges.get('preparation',0)+charges.get('output',0)+charges.get('entry',0),
                                    audit=charges.get('audit_preparation',0)+charges.get('local_audit',0)+charges.get('audit_traversal',0)+charges.get('final_pin',0),
                                    lazy_checks=lazy,compiled_checks=compiled,switched=switched,compile_charge=I,signed_excess=excess))
                        for b,state in states.items():
                            for allocation in ('half','optimistic'):
                                r=control(state,cap,limit,False,allocation);assert r['work']<=cap
                                witnesses=r.pop('witnesses');check(witnesses,r['complete'])
                                rows.append(dict(seed=seed,n=n,family=f,cap=cap,limit=limit,mode=b+'_pivot_'+allocation,outputs=len(witnesses),
                                   exact_count=exact_count,common_sunk_graph=sgwork if b=='sunk' else 0,**r))
    (HERE/'MAXIMAL_LAZY_AUDIT_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
