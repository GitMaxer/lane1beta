"""G24 held relation displacements, actual HKB controlled fixture."""
from dataclasses import replace
from time import perf_counter
from statistics import median
import json
import numpy as np
from ..goa_orange.test_cross_space_ranked import rectangular_world
from ..goa_orange.cross_space_ranked import align_ranked
from ..goa_orange.cross_space import extract
from .partial_relation_path import relation_paths

def run():
    rows=[]
    for seed in (4751,4783,4793):
        for ds,dt in ((6,4),(4,6),(8,12)):
            b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=24,ncal=6,nhold=24)
            m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
            assert m
            rng=np.random.default_rng(seed);paths=tuple(tuple(rng.choice(h,3,replace=False).tolist())for _ in range(12))
            before=b.dumps();start=perf_counter();batch=relation_paths(b,a,m,paths);batch_ms=1000*(perf_counter()-start)
            start=perf_counter();serial=[relation_paths(b,a,m,(p,))for p in paths];serial_ms=1000*(perf_counter()-start)
            assert all(x==y.paths[0]for x,y in zip(batch.paths,serial,strict=True))
            # Direct target observation is a stronger reference; acquire only
            # after fixing all partial hypotheses. No invented full complement.
            start=perf_counter();truth=extract(b,(replace(s[1],packets=s[1].packets[len(f)+len(c):]),));direct_ms=1000*(perf_counter()-start)
            actual=[];pred=[];full=[];closure=0
            region=truth.region('target')
            for path in batch.paths:
                for edge in path.edges:
                    d=np.asarray(region.point(edge.right).coordinate)-np.asarray(region.point(edge.left).coordinate)
                    actual.append(d@m.map.Q.T);pred.append(edge.delta);full.append(d)
                closure=max(closure,float(np.linalg.norm(np.sum([x.delta for x in path.edges],axis=0)-np.asarray(path.displacement))))
            actual=np.asarray(actual);pred=np.asarray(pred);full=np.asarray(full)
            rows.append(dict(seed=seed,source_width=ds,target_width=dt,paths=len(paths),edges=len(pred),exact_paths=len(paths),unknown_rank=int(m.map.unknown_target_rank),overlap_rmse=float(np.sqrt(np.mean((pred-actual)**2))),zero_rmse=float(np.sqrt(np.mean(actual**2))),unobserved_complement_rms=float(np.sqrt(np.mean((full-actual@m.map.Q)**2))),closure_max=closure,serial_calls=sum(x.hkb_calls for x in serial),batch_calls=batch.hkb_calls,serial_ms=serial_ms,batch_ms=batch_ms,direct_held_calls=truth.hkb_calls,direct_read_ms=direct_ms))
            assert b.dumps()==before
    return dict(caveat='Actual HKB KnowledgeBody, controlled synthetic chart fixture, partial relation displacements not factual or full target coordinates, direct held audit after selection, no graph or native claim.',summary=dict(panels=len(rows),edges=sum(r['edges']for r in rows),exact_paths=sum(r['exact_paths']for r in rows),median_overlap_rmse=median(r['overlap_rmse']for r in rows),median_zero_rmse=median(r['zero_rmse']for r in rows),max_closure=max(r['closure_max']for r in rows),serial_calls=sum(r['serial_calls']for r in rows),batch_calls=sum(r['batch_calls']for r in rows),median_speed=median(r['serial_ms']/r['batch_ms']for r in rows),direct_calls=sum(r['direct_held_calls']for r in rows)),rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
