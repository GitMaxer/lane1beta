"""Actual typed source progress: sparse metadata and equal observed bit cap."""
import json
from time import perf_counter
from statistics import median
import numpy as np
from .benchmark_observed_compact_mixed_atlas import world
from .observed_progressive_mixed_atlas import observed_progressive_mixed_intersection
from .observed_compact_mixed_atlas import observed_compact_mixed_intersection
from .progressive_triangle_wire import decode_triangle_prefix_stream
from .sparse_triangle_stream import decode_sparse_triangle_stream

def run():
    rows=[]
    for seed in (25201,25207,25211):
        for d in (9,24,64):
            for regime in ('incompatible','measured','excluded'):
                b,s,c,g,e,truth=world(seed,d,12,regime);ns=b._owner.namespace;before=b.dumps()
                kw=dict(namespace=ns,spec=s,positive=g,exclusions=e,candidates=c)
                arms=[]
                for depth in (3,6):
                    t=perf_counter();r=observed_compact_mixed_intersection(b,**kw,codec='triangle',mode='independent',precision=np.full(d,depth),engine='vectorized');dt=(perf_counter()-t)*1000
                    arms.append(('fixed',2*d*depth,r,None,dt))
                progress={}
                for basis,codec in (('requested','dense'),('observed','dense'),('observed','sparse')):
                    t=perf_counter();r=observed_progressive_mixed_intersection(b,**kw,budgets=(6*d,12*d),policy='active',budget_basis=basis,stream_codec=codec);dt=(perf_counter()-t)*1000
                    progress[basis,codec]=r
                    for i,budget in enumerate((6*d,12*d)):arms.append((basis+'_'+codec,budget,r,i,dt if i==1 else 0.))
                a=progress['observed','dense'];z=progress['observed','sparse']
                assert a.model_sha==z.model_sha and a.source_calls==z.source_calls and a.source_bytes==z.source_bytes
                for x,y in zip(a.rows,z.rows):
                    assert x.source==y.source and x.stages==y.stages and decode_triangle_prefix_stream(x.path_stream)==decode_sparse_triangle_stream(y.path_stream)
                for mode,budget,r,stage,ms in arms:
                    if stage is None:states=[v.state for v in r.rows];bits=r.logical_bits;payload=r.coordinate_wire_bytes;callbacks=0
                    else:
                        states=[v.stages[stage].state for v in r.rows];bits=sum(v.stages[stage].logical_bits for v in r.rows);payload=r.path_wire_bytes if stage==1 else 0;callbacks=sum(v.stages[stage].callbacks for v in r.rows)
                        if mode.startswith('observed'):assert all(v.stages[stage].logical_bits<=v.stages[stage].effective_budget<=v.stages[stage].budget for v in r.rows)
                    assert r.scope_complete and b.dumps()==before and all(v==0 or v==t for v,t in zip(states,truth,strict=True))
                    rows.append(dict(seed=seed,facets=d,regime=regime,mode=mode,budget=budget,inside=states.count(1),outside=states.count(-1),unknown=states.count(0),source_calls=r.source_calls,source_bytes=r.source_bytes,coordinate_bytes=payload,logical_bits=bits,callbacks=callbacks,ms=ms))
    summary={}
    for regime in ('incompatible','measured','excluded'):
        for mode in ('fixed','requested_dense','observed_dense','observed_sparse'):
            for stage in range(2):
                rr=[r for r in rows if r['regime']==regime and r['mode']==mode and r['budget']==r['facets']*(6 if stage==0 else 12)]
                summary[f'{regime}/{mode}/{stage}']=dict(panels=len(rr),**{k:sum(r[k]for r in rr)for k in ('inside','outside','unknown','source_calls','source_bytes','coordinate_bytes','logical_bits','callbacks')},median_ms=median(r['ms']for r in rr))
    return dict(caveat='Actual typed HKB constructed observations; identical observed quota dense/sparse path cells and decisions, source reads unchanged. Coordinate paths not full proof wire; no native authority.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
