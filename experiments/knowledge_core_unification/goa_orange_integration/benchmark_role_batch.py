"""Actual HKB explicit overlapping candidate role batches."""
import json
from statistics import median
from time import perf_counter
from .role_batch_fixture import world_batch
from .role_refinement import refine_roles
from .role_refinement_batch import RoleBatchRequest,refine_role_batch

def run():
    rows=[]
    for seed in (23003,23011,23017):
        for n in (8,32):
            for nq in (1,4,8,16):
                b,z,centers=world_batch(seed,n,nq);ns=b._owner.namespace;before=b.dumps();budget=3*(n+1)
                result={}
                for policy in ('best_first','fixed'):
                    req=tuple(RoleBatchRequest(x,budget,policy)for x in z)
                    def serial():
                        start=perf_counter();r=tuple(refine_roles(b,namespace=ns,blocks=x,budget=budget,policy=policy,engine='prepared')for x in z);return r,(perf_counter()-start)*1000
                    def batch():
                        start=perf_counter();r=refine_role_batch(b,namespace=ns,requests=req);return r,(perf_counter()-start)*1000
                    if (seed+n+nq)%2:sr,st=serial();br,bt=batch()
                    else:br,bt=batch();sr,st=serial()
                    assert br.results==sr and b.dumps()==before
                    assert all(r.separated_candidate==blocks[0].candidates[i].anchor for r,blocks,i in zip(sr,z,centers,strict=True))
                    result[policy]=dict(serial_calls=br.logical_calls,actual_calls=br.actual_calls,serial_inspected=br.logical_inspected,actual_inspected=br.actual_inspected,serial_bytes=br.logical_receipt_bytes,actual_bytes=br.actual_receipt_bytes,serial_ms=st,batch_ms=bt,inventory=br.canonical_inventory,correct=nq,actual_frame_cache_bytes=br.actual_receipt_bytes)
                rows.append(dict(seed=seed,n=n,queries=nq,**result))
    summary={}
    for nq in (1,4,8,16):
        rr=[r for r in rows if r['queries']==nq]
        summary[str(nq)]={}
        for p in ('best_first','fixed'):
            summary[str(nq)][p]=dict(panels=len(rr),**{k:sum(r[p][k]for r in rr)for k in ('serial_calls','actual_calls','serial_inspected','actual_inspected','serial_bytes','actual_bytes','correct')},median_speed=median(r[p]['serial_ms']/r[p]['batch_ms']for r in rr),wins=sum(r[p]['serial_ms']>r[p]['batch_ms']for r in rr))
        summary[str(nq)]['lazy_vs_full_union']=dict(lazy_actual=sum(r['best_first']['actual_calls']for r in rr),full_actual=sum(r['fixed']['actual_calls']for r in rr),median_full_over_lazy=median(r['fixed']['batch_ms']/r['best_first']['batch_ms']for r in rr))
    return dict(caveat='Actual HKB current source API over controlled explicit multi-query roles, per-plan result objects identical to serial. Packet+frame bytes are logical current cache volume, not RSS. No cross-call authority, geometric only, no source truth of unread.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
