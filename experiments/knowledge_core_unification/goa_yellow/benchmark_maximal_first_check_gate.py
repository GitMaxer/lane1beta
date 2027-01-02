import hashlib,json
from itertools import combinations
try:
    from .benchmark_maximal_lazy_audit import *
    from .maximal_first_check_gate import guarded_maximal_compatibility_witnesses
except ImportError:
    from benchmark_maximal_lazy_audit import *
    from maximal_first_check_gate import _guarded_witnesses
LOCK3='ce6e041813f8b0e8ef74c4e18fddf9e0dac2b17c2a0433ad9c2bd09daf2c9fec'

def guard_call(w,v,eb,cap,limit,verify):
    if __package__:return guarded_maximal_compatibility_witnesses(w,v,eb,owner='owner',total_budget=cap,output_limit=limit)
    return _guarded_witnesses(w,v,eb,'owner',cap,limit,verify)

def main():
    assert hashlib.sha256((HERE/'MAXIMAL_FIRST_CHECK_GATE_PROTOCOL.md').read_bytes()).hexdigest()==LOCK3
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in (91201,91207):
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
                        for strategy in ('compiled','lazy','adaptive','guarded'):
                            extra={}
                            if strategy=='compiled':r=call(w,v,eb,cap,limit,'hash_topology',verify)
                            elif strategy=='guarded':
                                q=guard_call(w,v,eb,cap,limit,verify);r=q.enumeration
                                extra=dict(route=q.route,gate_reason=q.gate_reason,remaining_before=q.remaining_before,remaining_after=q.remaining_after,
                                           compilation_charge=q.compilation_charge,first_check_charge=q.first_check_charge,selector_work=q.selector_work)
                                if q.gate_reason=='proved_compiled_first_check_infeasible':
                                    assert q.remaining_before<q.compilation_charge+q.first_check_charge
                            else:r=lazy_call(w,v,eb,cap,limit,'hash_topology',strategy,verify).enumeration
                            assert r.work<=cap and len(r.witnesses)<=limit;check(r.witnesses,r.complete)
                            charges=dict(r.charges)
                            rows.append(dict(seed=seed,n=n,family=f,cap=cap,limit=limit,mode=strategy+'_hash',outputs=len(r.witnesses),status=r.status,
                                complete=r.complete,independent_complete=r.complete,local=r.locally_verified,exact_count=exact_count,work=r.work,
                                verify=r.verification_work,graph=0,solve=charges.get('production',0)+charges.get('preparation',0)+charges.get('output',0)+charges.get('entry',0)+charges.get('selector',0),
                                audit=charges.get('audit_preparation',0)+charges.get('local_audit',0)+charges.get('audit_traversal',0)+charges.get('final_pin',0),**extra))
                        for b,state in states.items():
                            for allocation in ('half','optimistic'):
                                r=control(state,cap,limit,False,allocation);assert r['work']<=cap
                                witnesses=r.pop('witnesses');check(witnesses,r['complete'])
                                rows.append(dict(seed=seed,n=n,family=f,cap=cap,limit=limit,mode=b+'_pivot_'+allocation,outputs=len(witnesses),
                                   exact_count=exact_count,common_sunk_graph=sgwork if b=='sunk' else 0,**r))
    (HERE/'MAXIMAL_FIRST_CHECK_GATE_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
