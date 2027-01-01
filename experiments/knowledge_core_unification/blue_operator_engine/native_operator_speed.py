"""One real Flat physical tick per query; all operators + stock comparator.

This is direct physical tick latency (not full language generation throughput).
Raw stock q uses native BPE source and is common/precomputed; timed ingress
reconstructs immutable C frame, selects a plan and reads the HKB route.
Every arm/repetition starts at the same complete native state/RNG.
"""
import argparse,json,random,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from .native_operator_bank import PLANS,build
from .native_operator import combine,f64
from ..blue_zone_activation import native as base
from ..blue_zone_activation.geometry import Geometry
from ..blue_wave17_hypergraph.native_candidate import data_sha256,hasharray,req

def run(seed,assets,reps=3,count=40):
    core=base.make_core(seed,assets);geo=Geometry(seed+12150)
    rows,prov=base.corpus(core,seed,'conditional')
    fr={tuple(r['key']):geo.frame(r['roles'],'factorized') for r in rows}
    provider=build('A','static',seed,geo,rows,fr,None,eos_id=core.eos_token_id)
    panel=[r for r in rows if r['split']=='held' and r['stage']=='A']
    req(len(panel)>=count,'panel cardinality')
    panel=panel[:count]
    raw=[f64(core.compute_stimulus_vec64(core.encode_text(base.prompt(r,1)))) for r in panel]
    basis=np.linalg.qr(np.random.default_rng(seed+392).normal(size=(64,24)))[0].T
    snap=core.export_runtime_state();pin=data_sha256(snap);tstate=torch.random.get_rng_state().clone()
    py=random.getstate();npr=np.random.get_state()
    def restore():
        core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr)
        req(data_sha256(core.export_runtime_state())==pin,'same physical start')
    data={name:[] for name in ('stock',*PLANS)}
    try:
        for rep in range(reps):
            order=np.random.default_rng(seed+rep).permutation(('stock',*PLANS)).tolist()
            for name in order:
                restore()
                for i,(r,q) in enumerate(zip(panel,raw)):
                    start=time.perf_counter_ns()
                    costs={};route=[];atp=float(core.chemistry.zone_atp.mean());ado=float(core.chemistry.zone_ado.mean())
                    if name=='stock':y=q
                    else:
                        f=geo.frame(r['roles'],'factorized');pin_h=f.digest
                        # All four candidate banks pay same selector call. Fixed
                        # no exploration, updates forbidden throughout benchmark.
                        choice=provider.selector.choose(f.h,context=(1.,),atp=max(0.,atp),ado=max(0.,ado),history=.5,
                            budget=max(p.cost for p in provider.selector.plans),explore=False,mode='fixed',fixed=name)
                        rs,idx,g,c=provider.readers[choice.name].read(f,atp,ado)
                        y,_=combine(q,rs.ravel()@basis);costs=asdict(c);route=idx.tolist()
                        req(f.digest==pin_h,'immutable C')
                    read_end=time.perf_counter_ns();t=int(core.chemistry.tick)
                    o=core._single_tick_cortical_step(torch.as_tensor(y,dtype=torch.float32,device=core.moe_cortex.w_router.device))
                    end=time.perf_counter_ns()
                    req(int(core.chemistry.tick)-t==1,'one actual physical tick')
                    data[name].append(dict(rep=rep,i=i,warmup=i<8,reader_ns=read_end-start,physical_ns=end-read_end,total_ns=end-start,
                       clock_before=t,clock_after=int(core.chemistry.tick),raw=hasharray(q),presented=hasharray(y),
                       spikes=int(o.zone_spikes.count_nonzero()),atp=atp,ado=ado,pages=route,cost=costs))
        restore()
        result={}
        for name,records in data.items():
            w=[r for r in records if not r['warmup']]
            result[name]=dict(n_total=len(records),n_timing=len(w),
                    median_reader_us=float(np.median([r['reader_ns']for r in w])/1000),
                    median_tick_ms=float(np.median([r['physical_ns']for r in w])/1e6),
                    median_total_ms=float(np.median([r['total_ns']for r in w])/1e6),
                    p95_total_ms=float(np.quantile([r['total_ns']for r in w],.95)/1e6),
                    mean_cost={k:float(np.mean([r['cost'][k]for r in w]))for k in w[0]['cost']},records=records)
        return dict(seed=seed,physical_ticks=sum(len(v)for v in data.values()),nbytes=provider.nbytes,
            owner_pin=pin,rollback_exact=True,source=prov,arms=result,source_cal=provider.cal_metrics,
            runtime=torch.__version__,cuda_available=torch.cuda.is_available())
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[12161,12163]);a=p.parse_args()
    res=[]
    for seed in a.seeds:
        res.append(run(seed,a.assets));a.out.write_text(json.dumps(res,allow_nan=False));print(seed,'ticks',res[-1]['physical_ticks'],flush=True)
