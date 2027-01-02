"""Reproducible detached arithmetic evidence; no physical ticks."""
from __future__ import annotations
import argparse, hashlib, json, statistics, time
from pathlib import Path
import numpy as np
from random_field import Field,Stream, quantile_table,table_sha

SEEDS=(19201,19207,19211,19213)
ZONES=8
N=512
MASK=2**32-1

def old_key(seed,z,t):
    # Reproduce AGN5C's old folded-key translated permutation address.
    h=hashlib.sha256(b"ziwago/noise-seed/v1\x00")
    h.update(seed.to_bytes(8,"big"))
    for s in ("AGN5-portable-background-v1",str(z),str(t)):
        p=s.encode();h.update(len(p).to_bytes(8,"big"));h.update(p)
    k=int.from_bytes(h.digest()[:8],"big")
    return ((k>>32)^k)&MASK

def old_overlap(seed,ticks=10000):
    starts=sorted(old_key(seed,z,t) for t in range(ticks) for z in range(ZONES))
    intervals=[]
    for a in starts:
        intervals.append((a,min(a+N,2**32)))
        if a+N>2**32: intervals.append((0,a+N-2**32))
    end=0;union=0
    for a,b in sorted(intervals):
        union+=max(0,b-max(a,end));end=max(end,b)
    total=len(starts)*N
    return dict(words=total,distinct_input_addresses=union,
                repeated_input_addresses=total-union,
                identical_start_addresses=len(starts)-len(set(starts)),
                philox_repeated_counter_word_addresses=0)

def corr(a,b):
    return float(np.corrcoef(a.astype(np.float64).ravel(),b.astype(np.float64).ravel())[0,1])

def run(seed, clocks=256):
    f=Field(seed)
    t0=time.process_time()
    u=np.stack([[f.uniform((N,),Stream.BACKGROUND,z,t) for z in range(ZONES)] for t in range(clocks)])
    o=np.stack([[f.normal((N,),Stream.SOMATIC_OU,z,t) for z in range(ZONES)] for t in range(clocks)])
    elapsed=time.process_time()-t0
    q=quantile_table()
    ev=(u<.012)
    # OU innovations are independent of background law under separate counter lanes;
    # p=.012 is a fixed arithmetic panel, not native metabolic probability.
    return dict(seed=seed,values_each=u.size,uniform_mean=float(u.mean(dtype=np.float64)),
                uniform_variance=float(u.var(dtype=np.float64)),
                normal_mean=float(o.mean(dtype=np.float64)),normal_variance=float(o.var(dtype=np.float64)),
                event_count=int(ev.sum()),event_rate=float(ev.mean()),
                normal_abs_gt3=int((np.abs(o)>3).sum()),
                correlations=dict(uniform_adjacent=corr(u[:,:,:-1],u[:,:,1:]),
                    uniform_temporal=corr(u[:-1],u[1:]),
                    uniform_zone=corr(u[:,:-1],u[:,1:]),
                    uniform_lag17=corr(u[:-17],u[17:]),
                    ou_temporal=corr(o[:-1],o[1:]),ou_zone=corr(o[:,:-1],o[:,1:]),
                    cross_stream=corr(u,o),event_vs_ou=corr(ev,o)),
                old_address_overlap=old_overlap(seed),
                math_cpu_seconds=elapsed,physical_ticks=0)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    rows=[run(s) for s in SEEDS]
    for r in rows:
        assert abs(r["uniform_mean"]-.5)<.002
        assert abs(r["uniform_variance"]-1/12)<.001
        assert abs(r["normal_mean"])<.006
        assert abs(r["normal_variance"]-1)<.01
        assert abs(r["event_rate"]-.012)<.0006
        assert max(map(abs,r["correlations"].values()))<.007
    q=quantile_table()
    output=dict(physical_ticks=0,table_sha256=table_sha(),table_bytes=q.nbytes,
                table_variance=float(q.astype(float).var()),
                table_max_abs=float(q[-1]),normal_cdf_midpoint_bound=1/(2*len(q)),
                seeds=rows)
    a.output.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps(output,indent=2))
