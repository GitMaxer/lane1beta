"""Reproduce the Wave13 CPU tile-host optimization microbenchmark."""
import argparse
import statistics
import time
import torch
from ziwago.core.multirate import MinicolumnStateHierarchy


class Scalar(MinicolumnStateHierarchy):
    def _tier_host_values(self,aff,spk):
        return None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repeats',type=int,default=8)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    g=torch.Generator().manual_seed(74)
    n=1024; rows=[]
    for tick in range(128):
        aff=torch.randn(1,n,generator=g)*.01;spk=torch.zeros_like(aff)
        if tick%32>=23:
            aff[:,::17]=.2;spk[:,::19]=1
        if tick%31==28:aff[0,-1]=float('nan')
        v=torch.randn(1,n,generator=g)-70;ad=torch.rand(1,n,generator=g)
        cond={} if tick<32 else {k:torch.rand(1,n,generator=g) for k in ('g_ampa','g_nmda','g_gaba')}
        rows.append(((tick,aff,spk,v,ad),cond))
    result={Scalar:[],MinicolumnStateHierarchy:[]}
    for repeat in range(args.repeats+1):
        order=list(result) if repeat%2==0 else list(reversed(result))
        for cls in order:
            h=cls(n,causal_check_interval=16)
            start=time.perf_counter()
            for a,k in rows:h.update_tiers(*a,**k)
            elapsed=(time.perf_counter()-start)*1000/len(rows)
            if repeat:result[cls].append(elapsed)
    slow,fast=(statistics.median(v) for v in result.values())
    print(f'CPU scalar {slow:.6f} ms/tick; packed {fast:.6f} ms/tick; speedup {slow/fast:.3f}x')
if __name__=='__main__':main()
