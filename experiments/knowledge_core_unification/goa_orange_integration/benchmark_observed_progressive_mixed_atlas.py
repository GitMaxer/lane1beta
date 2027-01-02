"""Actual typed source progressive atlas vs fixed intrinsic cells."""
import json
from statistics import median
from time import perf_counter
import numpy as np
from .benchmark_observed_compact_mixed_atlas import world
from .observed_compact_mixed_atlas import observed_compact_mixed_intersection
from .observed_mixed_atlas import observed_mixed_intersection
from .observed_progressive_mixed_atlas import observed_progressive_mixed_intersection

def run():
    rows=[]
    for seed in (25201,25207,25211):
        for d in (9,24,64):
            for regime in ('incompatible','measured','excluded'):
                b,s,c,g,e,truth=world(seed,d,12,regime);ns=b._owner.namespace;before=b.dumps()
                kw=dict(namespace=ns,spec=s,positive=g,exclusions=e,candidates=c)
                t=perf_counter();full=observed_mixed_intersection(b,**kw,mode='dual');dt=(perf_counter()-t)*1000
                arms=[('full_dual',None,full,None,dt)]
                for depth in (3,6):
                    t=perf_counter();r=observed_compact_mixed_intersection(b,**kw,codec='triangle',mode='independent',precision=np.full(d,depth),engine='vectorized');dt=(perf_counter()-t)*1000
                    arms.append(('fixed',2*d*depth,r,None,dt))
                for policy in ('uniform','static','active'):
                    t=perf_counter();r=observed_progressive_mixed_intersection(b,**kw,budgets=(6*d,12*d),policy=policy);dt=(perf_counter()-t)*1000
                    for i,budget in enumerate((6*d,12*d)):arms.append((policy,budget,r,i,dt if i==1 else 0.))
                for mode,budget,r,stage,ms in arms:
                    assert r.source_calls==full.source_calls and r.source_bytes==full.source_bytes and r.anchors==full.anchors
                    assert tuple(x.source for x in r.rows)==tuple(x.source for x in full.rows)
                    if stage is None:
                        states=[v.state for v in r.rows];bits=getattr(r,'logical_bits',0);callbacks=0;payload=getattr(r,'coordinate_wire_bytes',0)
                    else:
                        states=[v.stages[stage].state for v in r.rows];bits=sum(v.stages[stage].logical_bits for v in r.rows);callbacks=sum(v.stages[stage].callbacks for v in r.rows);payload=r.path_wire_bytes if stage==1 else 0
                    assert r.scope_complete and b.dumps()==before and all(v==0 or v==t for v,t in zip(states,truth,strict=True)),(seed,d,regime,mode,budget)
                    rows.append(dict(seed=seed,facets=d,regime=regime,mode=mode,budget=budget,inside=states.count(1),outside=states.count(-1),unknown=states.count(0),source_calls=r.source_calls,source_bytes=r.source_bytes,coordinate_bytes=payload,logical_bits=bits,callbacks=callbacks,ms=ms))
    summary={}
    for regime in ('incompatible','measured','excluded'):
        for mode in ('full_dual','fixed','uniform','static','active'):
            for stage in range(1 if mode=='full_dual'else 2):
                rr=[r for r in rows if r['regime']==regime and r['mode']==mode and (r['budget'] is None if mode=='full_dual'else r['budget']==r['facets']*(6 if stage==0 else 12))]
                summary[f'{regime}/{mode}/{stage}']=dict(panels=len(rr),**{k:sum(r[k]for r in rr)for k in ('inside','outside','unknown','source_calls','source_bytes','coordinate_bytes','logical_bits','callbacks')},median_ms=median(r['ms']for r in rr))
    return dict(caveat='Actual typed HKB source, constructed coordinates/oracle, 9/24/64 facets and explicit missing. Local progressive geometry callbacks only; no source read saving vs fixed G77, no native or truth authority.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
