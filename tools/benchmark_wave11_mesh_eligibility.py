#!/usr/bin/env python3
"""Alternated benchmark of unchanged winner-gated reduction and Wave11 batching."""
from pathlib import Path
import argparse, sys, json, statistics, time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from ziwago.cortex import moe_cortex as mc

def reference(spikes,final_source,targets,weights):
    return torch.stack([spikes[z].clamp(0,1).unsqueeze(-1)
                        * (final_source==z)[:,targets[z]].to(spikes.dtype)
                        * weights[z] for z in range(spikes.shape[0])]).mean(1)
def benchmark(device, threads, repeat, iterations):
    torch.set_num_threads(threads)
    g=torch.Generator().manual_seed(20261225); d=torch.device(device); z,p,k=16,1024,4
    sync=lambda:torch.cuda.synchronize(d) if d.type=='cuda' else None
    target=torch.randint(p,(z,p,k),generator=g).to(d); weights=torch.rand(z,p,k,generator=g).to(d)
    results=[]
    for batch in (1,8):
        spikes=(torch.rand(z,batch,p,generator=g)<.1).float().to(d)
        source=torch.randint(-2,z,(batch,p),generator=g).to(d)
        a=reference(spikes,source,target,weights);b=mc._zonal_winner_eligibility(spikes,source,target,weights)
        equal=torch.equal(a,b);assert equal
        timings={name:[] for name in ('reference','batched')}
        funcs={'reference':reference,'batched':mc._zonal_winner_eligibility}
        for rep in range(repeat):
            for name in (('reference','batched') if rep%2==0 else ('batched','reference')):
                f=funcs[name]
                for i in range(4):f(spikes,source,target,weights)
                sync();start=time.perf_counter()
                for i in range(iterations):f(spikes,source,target,weights)
                sync();timings[name].append((time.perf_counter()-start)*1000/iterations)
        old,new=(statistics.median(timings[n]) for n in ('reference','batched'))
        results.append({'batch':batch,'exact_equal':equal,'reference_median_ms':old,'batched_median_ms':new,'operator_speedup':old/new,'timings_ms':timings})
    return {'device':device,'torch':str(torch.__version__),'threads':threads,'shape':[z,p,k],'replicates':repeat,'iterations_per_rep':iterations,'scope':'isolated Mesh eligibility operator, NOT full organism or generation','results':results}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--repeat',type=int,default=10);p.add_argument('--iterations',type=int,default=30);a=p.parse_args()
    print(json.dumps(benchmark(a.device,a.threads,a.repeat,a.iterations),indent=2))
