"""Bounded native NO actuator microbenchmark (no organism/checkpoint/training).

Windows: use tools/limited_run.py per AGENTS.md. Example elsewhere:
python -m tools.benchmark_volume_tick --device cuda --repeats 200
"""
import argparse
import statistics
import time
import torch
from ziwago.chemistry.volume import VolumeTransmission


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--repeats',type=int,default=200)
    args=p.parse_args()
    if not 1<=args.repeats<=1000 or (args.device=='cuda' and not torch.cuda.is_available()):
        p.error('repeats must be 1..1000 and requested device available')
    if args.device=='cpu':torch.set_num_threads(2)
    v=VolumeTransmission(16*1024)
    v.no=torch.rand(v.n,generator=torch.Generator().manual_seed(7)).to(args.device)
    v.last_eject=torch.rand(v.n,generator=torch.Generator().manual_seed(8)).to(args.device)
    def old():return tuple((z['no_ltp'],z['eject']) for z in (v.zone_fields(i*1024,1024) for i in range(16)))
    def new():return v.cortical_actuator_fields(16,1024)
    ref=old();candidate=new()
    assert all(torch.equal(a,b) for pair1,pair2 in zip(ref,candidate) for a,b in zip(pair1,pair2))
    def sync():
        if args.device=='cuda':torch.cuda.synchronize()
    for _ in range(5):old();new()
    timings=[[],[]]
    for i in range(7):
        for k in (range(2) if i%2==0 else (1,0)):
            fn=(old,new)[k];sync();start=time.perf_counter()
            for _ in range(args.repeats):fn()
            sync();timings[k].append((time.perf_counter()-start)/args.repeats)
    a,b=map(statistics.median,timings)
    print(dict(device=args.device,torch=str(torch.__version__),zones=16,neurons_per_zone=1024,
        repeats=args.repeats,reference_seconds=a,candidate_seconds=b,isolated_speedup=a/b,
        exact_value_parity=True,full_normalizations_per_call_before=16,full_normalizations_per_call_after=1,
        scope='isolated NO distribution only; not full tick speedup'))


if __name__=='__main__':main()
