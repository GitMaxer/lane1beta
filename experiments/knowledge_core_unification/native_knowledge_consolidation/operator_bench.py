"""Equal hash maps and widths; separate sparse/dense CPU evidence from native work."""
import json,time
import numpy as np
from ziwago.memory.native_knowledge_core import Layout,CountSketchInteraction,PAIRS,unit

def run():
    rows=[]
    for width in (256,512):
        for dims in ((24,24,16),(22,22,20),(20,20,24)):
            layout=Layout(dims,width)
            for nz in (2,4,8,64):
                rng=np.random.default_rng(20270101)
                examples=[]
                for _ in range(80):
                    fs=[]
                    for d in dims:
                        a=np.zeros(d);idx=rng.choice(d,min(nz,d),replace=False);a[idx]=rng.normal(size=len(idx));fs.append(unit(a))
                    examples.extend((fs[i],fs[j],k) for k,(i,j) in enumerate(PAIRS))
                a,b,c=(CountSketchInteraction(layout,17,v) for v in ("direct","fft","auto"))
                readings={};wall={}
                # Pairwise interleaved timing, warmup before measurement.
                for op in (a,b,c):op.pair(*examples[0])
                for op in (a,b,c):
                    t=time.perf_counter_ns();readings[op.name]=[op.pair(*x) for x in examples];wall[op.name]=(time.perf_counter_ns()-t)/len(examples)
                err=max(float(np.max(abs(x-y))) for mode in ("fft","auto") for x,y in zip(readings["direct"],readings[mode]))
                rows.append(dict(width=width,roles=list(dims),active_per_field=nz,pairs=len(examples),mapping_bytes=a.mapping_bytes,
                                 max_abs_error=err,ns_per_pair=wall))
    return dict(schema="nkb_operator_benchmark.v1",origin="numpy_cpu",rows=rows)

if __name__=="__main__":print(json.dumps(run(),indent=2,allow_nan=False))
