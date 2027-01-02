"""G20 complete target-only batched direct ranking; same exact HKB packets."""
import json
from time import perf_counter
from statistics import median
from ..goa_orange.test_cross_space_ranked import rectangular_world
from ..goa_orange.cross_space_ranked import align_ranked
from .active_target_read import acquire,acquire_direct_batch

def run():
    rows=[]
    for seed in (4111,4127,4153):
        for ds,dt in ((6,4),(4,6),(8,12)):
            for nh in (12,48):
                b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=24,ncal=6,nhold=nh)
                m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
                assert m
                r=tuple(zip(h,s[1].packets[len(f)+len(c):],strict=True));before=b.dumps()
                for nqs in (3,6,12):
                    queries=(*c,*f)[:nqs]
                    start=perf_counter();serial=[acquire(b,a,m,q,r,budget=nh,policy='fixed')for q in queries];serial_ms=1000*(perf_counter()-start)
                    start=perf_counter();batch=acquire_direct_batch(b,a,m,queries,r);batch_ms=1000*(perf_counter()-start)
                    assert all((u.status,u.ranked,u.refused,u.order)==(v.status,v.ranked,v.refused,v.order)for u,v in zip(serial,batch.results,strict=True))
                    assert b.dumps()==before
                    rows.append(dict(seed=seed,ds=ds,dt=dt,targets=nh,queries=nqs,exact_rows=nh*nqs,serial_calls=sum(x.hkb_calls for x in serial),batch_calls=batch.hkb_calls,serial_ms=serial_ms,batch_ms=batch_ms,serial_inspected=sum(x.hkb_inspected for x in serial),batch_inspected=batch.hkb_inspected))
    return dict(caveat='Actual HKB API, synthetic observed geometry, fixed explicit candidate inventory, no graph or semantic claim. Batch charges every unique current read; no cross-call cache.',summary=dict(panels=len(rows),exact_rows=sum(r['exact_rows']for r in rows),serial_calls=sum(r['serial_calls']for r in rows),batch_calls=sum(r['batch_calls']for r in rows),median_speed=median(r['serial_ms']/r['batch_ms']for r in rows),min_speed=min(r['serial_ms']/r['batch_ms']for r in rows),max_speed=max(r['serial_ms']/r['batch_ms']for r in rows)),rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
