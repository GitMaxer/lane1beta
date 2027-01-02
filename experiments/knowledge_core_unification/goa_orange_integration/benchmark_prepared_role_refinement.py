"""Paired exact source-current reference and prepared engine cost."""
import json
from statistics import median
from time import perf_counter
from .test_role_refinement import world
from .role_refinement import refine_roles

def run():
    rows=[]
    for seed in (22721,22739,22751):
        for mode in ('easy','hard','misleading'):
            for n in (8,32,64,128):
                b,z=world(seed,n,mode);ns=b._owner.namespace;before=b.dumps()
                for pol in ('fixed','best_first'):
                    t={'reference':[],'prepared':[]}
                    for r in range(3):
                        result={}
                        for engine in (('reference','prepared')if (r+seed+n)%2 else ('prepared','reference')):
                            start=perf_counter();out=refine_roles(b,namespace=ns,blocks=z,budget=3*(n+1),policy=pol,engine=engine);t[engine].append((perf_counter()-start)*1000);result[engine]=out
                        assert result['reference']==result['prepared']
                    assert b.dumps()==before
                    out=result['prepared'];rows.append(dict(seed=seed,mode=mode,n=n,policy=pol,reference_ms=median(t['reference']),prepared_ms=median(t['prepared']),exact_repeats=3,reads=out.hkb_calls,inspected=out.hkb_inspected,receipt_bytes=out.receipt_bytes,bound_matrix_bytes=out.numeric_matrix_bytes,extra_exact_query_arrays=3*(3*(24+1+8+8)+8),packet_count=out.total_inventory_packets))
    summary={}
    for pol in ('fixed','best_first'):
        for mode in ('easy','hard','misleading'):
            rr=[r for r in rows if r['policy']==pol and r['mode']==mode]
            summary[f'{pol}/{mode}']=dict(panels=len(rr),exact=sum(r['exact_repeats']for r in rr),live_reads=sum(r['reads']*r['exact_repeats']*2 for r in rr),median_speed=median(r['reference_ms']/r['prepared_ms']for r in rr),min_speed=min(r['reference_ms']/r['prepared_ms']for r in rr),max_speed=max(r['reference_ms']/r['prepared_ms']for r in rr),wins=sum(r['reference_ms']>r['prepared_ms']for r in rr))
    return dict(caveat='Paired wall times on shared host. Exact result/frame digest/recipe/order/read counts parity per run. Extra query numeric arrays only, not parsed Python object memory; source frame byte retention proxy not RSS.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
