"""Post-audit strong compact control: exactly matched structural support.

This qualification addresses the main flat-control confound in bench_geometry.py:
all-448 mixing spreads compact zeros. Here both flat operators are restricted
to the same 160 structurally occupied coordinates of the typed frame; neither
uses held values to choose that support. Same HMT worlds, budgets, and source
layout. No native physiology claim. Run with PYTHONPATH=. and one BLAS
thread. A support-preserving permutation is a particularly strong control for
compression quality; inversion is only a detached mathematical operation.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np

from ziwago.core import harmonic_microzones as hmt
from .agn import AGNEncoder,SparseEventCodec
from .bench_geometry import SEEDS,REGIMES,BUDGETS,HELD,sources,combos,select,noisy_fields,norm


def main():
    start=time.perf_counter()
    rows=[]
    for seed in SEEDS:
        for regime in REGIMES:
            rng=np.random.default_rng(seed)
            widths=(24,24,16)
            bins=sources(rng,regime)
            _,held=combos(rng)
            banks=tuple(select(hmt.encode(bins[r],dtype=np.float32),w) for r,w in enumerate(widths))
            clean=tuple(banks[r][held[:,r]] for r in range(3))
            noisy=noisy_fields(rng,bins,held,widths)
            e=AGNEncoder(seed+1)
            # Fixed artificial probe determines structural support before any
            # held sample is observed; no target label or value enters it.
            support=np.flatnonzero(e.encode(tuple(np.ones(w,np.float32) for w in widths)).values.ravel()!=0)
            assert len(support)==160
            x=np.stack([e.encode(tuple(f[i] for f in clean)).values.ravel() for i in range(HELD)])
            n=np.stack([e.encode(tuple(f[i] for f in noisy)).values.ravel() for i in range(HELD)])
            outside=np.setdiff1d(np.arange(448),support,assume_unique=True)
            assert not np.any(x[:,outside]) and not np.any(n[:,outside])
            rr=np.random.default_rng(seed+30001)
            perm=rr.permutation(len(support)); unperm=np.argsort(perm)
            q=np.linalg.qr(rr.normal(size=(len(support),len(support))))[0].astype(np.float32)
            codec=SparseEventCodec(levels=15,min_per_lane=0)
            for arm in ("flat_support_permutation","flat_support_orthogonal"):
                def pack(a,budget):
                    buf=np.zeros(448,np.float32)
                    buf[support]=a[support][perm] if arm=="flat_support_permutation" else q@a[support]
                    packet=codec.encode_values(buf.reshape(7,64),budget=budget)
                    observed=packet.reconstruct().ravel()
                    out=np.zeros(448,np.float32)
                    out[support]=observed[support][unperm] if arm=="flat_support_permutation" else q.T@observed[support]
                    return out,packet
                for budget in BUDGETS:
                    r=[]; nr=[]; ms=[]; wires=[]; pulses=[]; ts=[]
                    for i in range(HELD):
                        t=time.perf_counter_ns();y,p=pack(x[i],budget);ts.append((time.perf_counter_ns()-t)/1000.)
                        ny,_=pack(n[i],budget)
                        r.append(y);nr.append(ny)
                        ms.append(float(np.sum((x[i]-y)**2,dtype=np.float64)/np.sum(x[i]**2,dtype=np.float64)))
                        wires.append(p.wire_nbytes);pulses.append(p.rate_pulses)
                    c=norm(np.array(r,dtype=np.float64))@norm(x.astype(np.float64)).T
                    nc=norm(np.array(nr,dtype=np.float64))@norm(x.astype(np.float64)).T
                    truth=np.arange(HELD);other=c.copy();np.fill_diagonal(other,-np.inf)
                    rows.append(dict(seed=seed,regime=regime,arm=arm,budget=budget,
                                     nmse_mean=float(np.mean(ms)),clean_key_recall=float(np.mean(c.argmax(1)==truth)),
                                     noise_key_recall=float(np.mean(nc.argmax(1)==truth)),
                                     full_frame_cosine_mean=float(np.mean(c[truth,truth])),false_max_cos_mean=float(np.mean(other.max(1))),
                                     wire_bytes_mean=float(np.mean(wires)),rate_pulses_mean=float(np.mean(pulses)),
                                     codec_inverse_us_median=float(np.median(ts)),
                                     actual_control_parameter_bytes=int(perm.nbytes+unperm.nbytes+support.nbytes if arm=="flat_support_permutation" else q.nbytes+support.nbytes)))
    groups=defaultdict(list)
    for r in rows:groups[(r['regime'],r['arm'],r['budget'])].append(r)
    summarized=[]
    for (regime,arm,budget),v in groups.items():
        item=dict(regime=regime,arm=arm,budget=budget,seeds=[x['seed'] for x in v])
        for key in v[0]:
            if key in ('seed','regime','arm','budget'):continue
            values=[x[key] for x in v];item[key]={'mean':float(np.mean(values)),'per_seed':values}
        summarized.append(item)
    out=dict(schema='agd.geometry.support_control.v1',source_layout=[24,24,16],frame_coordinates=448,
             structural_support=160,scope='Detached support-matched compact control; same independent HMT source worlds as bench_geometry.py; no native evidence.',
             groups=summarized,wall_seconds=time.perf_counter()-start)
    p=Path(__file__).with_name('support_control.json');p.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    print(p,round(out['wall_seconds'],3),'seconds')

if __name__=='__main__':main()
