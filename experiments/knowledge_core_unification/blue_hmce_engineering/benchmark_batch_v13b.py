#!/usr/bin/env python3
"""Independent repeated inference profiling: initial V13 vs bounded V13b.
Fresh shapes/seed, actual archived q64 when available; no owner.
"""
import argparse,json,os,resource,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from packed_bridge_v13 import Shape,PackedBridge,byte_sha
from packed_batch_v13b import BoundedBatchBridge,TILE_BYTES
from benchmark_packed_v13 import archive_q,require_env
from test_packed_bridge_v13 import ref_shape,assert_state
from typed_geometry import require
SEED=8623
SHAPES=(Shape(32,8,10),Shape(64,64,10),Shape(256,64,12),Shape(1024,256,16),Shape(2048,512,24),
        Shape(48,16,8),Shape(128,128,12),Shape(768,128,16),Shape(1536,384,20))
def profile(fns,loops):
    vals={k:dict(cpu=[],wall=[])for k in fns}
    for fn in fns.values():fn();fn()
    names=list(fns)
    for rep in range(5):
        seq=names[rep%len(names):]+names[:rep%len(names)]
        if rep%2:seq=seq[::-1]
        for k in seq:
            fn=fns[k];t=time.process_time_ns();w=time.perf_counter_ns()
            for _ in range(loops):fn()
            vals[k]['cpu'].append((time.process_time_ns()-t)/loops/1e3)
            vals[k]['wall'].append((time.perf_counter_ns()-w)/loops/1e3)
    return {k:dict(cpu_us=statistics.median(v['cpu']),cpu_min_us=min(v['cpu']),cpu_max_us=max(v['cpu']),cpu_reps_us=v['cpu'],
                  wall_us=statistics.median(v['wall']),wall_min_us=min(v['wall']),wall_max_us=max(v['wall']),wall_reps_us=v['wall'],loops=loops)for k,v in vals.items()}
def traced_peak(fn):
    tracemalloc.start();y=fn();cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return dict(traced_current_bytes=cur,traced_peak_bytes=peak,output_bytes=y.nbytes)
def run(out):
    require_env();Q,src=archive_q();rows=[]
    for s in SHAPES:
        with ref_shape(s)as ref:
            a=ref.Bridge('adaptive',SEED);b=PackedBridge('adaptive',SEED,s);c=BoundedBatchBridge('adaptive',SEED,s)
            rng=np.random.default_rng(s.nin+SEED)
            for i in range(8):
                x=rng.normal(size=s.nin);y=rng.normal(size=s.nout)
                require(a.update(x,y)==b.update(x,y)==c.update(x,y),'exact revised state trajectory initial')
            require(a.adapt(True)==b.adapt(True)==c.adapt(True),'exact revised structural reallocation');assert_state(a,b);assert_state(a,c)
            X=Q if s.nin==64 else rng.normal(size=(64,s.nin));fns={'reference_loop':lambda:np.stack([a.predict(x)for x in X]),
                'initial_v13':lambda:b.predict_batch(X),'bounded_v13b':lambda:c.predict_batch(X)}
            hashes={k:byte_sha(fn())for k,fn in fns.items()};require(len(set(hashes.values()))==1,'exact revised batch64 bytes')
            timing=profile(fns,120 if s.nin<1024 else 60);mem={k:traced_peak(fn)for k,fn in fns.items()}
            row=dict(shape=s.__dict__,density=s.width/s.nin,source='actual_native_archived_q64_inference_only'if s.nin==64 else'synthetic_fresh_shape_stress',input_sha=byte_sha(X),
                     output_sha=hashes['reference_loop'],policy=c.batch_policy(X),timing=timing,memory=mem,
                     speedup=dict(initial_vs_ref=timing['reference_loop']['cpu_us']/timing['initial_v13']['cpu_us'],bounded_vs_ref=timing['reference_loop']['cpu_us']/timing['bounded_v13b']['cpu_us'],
                                  bounded_vs_initial=timing['initial_v13']['cpu_us']/timing['bounded_v13b']['cpu_us']))
            rows.append(row);print(s,row['policy'],row['speedup'],flush=True)
    (out/'batch_summary.json').write_text(json.dumps(dict(seed=SEED,tile_bytes=TILE_BYTES,blas_threads=1,native_owner=False,actual_archive_sources=src,rows=rows,
          peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,status='EXACT_ALL_9'),sort_keys=True,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);run(a.out)
