"""Actual HKB exact fresh/incremental paired star computation."""
import json
from dataclasses import replace
from statistics import median
from time import perf_counter
from .role_refinement import refine_roles
from .test_shared_query_star import world_partial_query

def comparable(r):
    return replace(r,pairwise_comparisons=0,pairwise_engine='',pairwise_cache_bytes=0,pairwise_reused=0)
def run():
    rows=[]
    for seed in (22931,22937,22943):
        for n in (8,32,64,128):
            for weighted in (False,True):
                b,z=world_partial_query(seed,n);ns=b._owner.namespace
                if weighted:z=(replace(z[0],weights=(8.,8.)),*z[1:])
                before=b.dumps();budget=3*(n+1)
                for cap in (4096,65536):
                    result={};timing={}
                    for r in range(2):
                        for engine in (('fresh','incremental')if (r+seed+n)%2 else ('incremental','fresh')):
                            start=perf_counter();out=refine_roles(b,namespace=ns,blocks=z,budget=budget,engine='prepared',shared_query=True,star_comparison_cap=cap,star_engine=engine)
                            timing.setdefault(engine,[]).append((perf_counter()-start)*1000);result[engine]=out
                    a,c=result['fresh'],result['incremental']
                    assert before==b.dumps()
                    if cap==65536:assert comparable(a)==comparable(c)
                    assert all(r.separated_candidate in (None,z[0].candidates[0].anchor)for r in (a,c))
                    rows.append(dict(seed=seed,n=n,weighted=weighted,cap=cap,exact=int(comparable(a)==comparable(c)),fresh_calls=a.hkb_calls,incremental_calls=c.hkb_calls,fresh_correct=int(a.separated_candidate==z[0].candidates[0].anchor),incremental_correct=int(c.separated_candidate==z[0].candidates[0].anchor),fresh_terms=a.pairwise_comparisons,incremental_terms=c.pairwise_comparisons,reused_terms=c.pairwise_reused,value_bytes=c.pairwise_value_bytes,cache_bytes=c.pairwise_cache_bytes,fresh_ms=median(timing['fresh']),incremental_ms=median(timing['incremental'])))
    summary={}
    for cap in (4096,65536):
        for w in (False,True):
            rr=[r for r in rows if r['cap']==cap and r['weighted']==w]
            summary[f'{cap}/{w}']=dict(panels=len(rr),**{k:sum(r[k]for r in rr)for k in ('exact','fresh_calls','incremental_calls','fresh_correct','incremental_correct','fresh_terms','incremental_terms','reused_terms')},median_speed=median(r['fresh_ms']/r['incremental_ms']for r in rr),wins=sum(r['fresh_ms']>r['incremental_ms']for r in rr))
    return dict(caveat='Actual HKB controlled source-current tests; full current frame/role/order/proof equality at high cap, default cap may differ only in geometric work scheduling, both never confer source authority for unread.',rows=rows,summary=summary)
if __name__=='__main__':print(json.dumps(run(),indent=2))
