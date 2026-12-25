#!/usr/bin/env python3
"""CPU-only synthetic raw+scaled CE benchmark; no organism/corpus/weights."""
from pathlib import Path
import argparse,json,statistics,sys,time
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from ziwago.cognition.language.sll_bulk_objective import exact_chunked_loss
from ziwago.cognition.language.trace_dual_ce import dual_temperature_ce


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--positions',type=int,default=128);p.add_argument('--features',type=int,default=516)
    p.add_argument('--vocab',type=int,default=8192);p.add_argument('--chunk',type=int,default=2048)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args()
    if min(a.positions,a.features,a.vocab,a.chunk,a.threads,a.repeats)<1 or a.vocab<2:
        p.error('Positive dimensions required')
    # Hard cap synthetic fixture size; this is not a GPU training entry point.
    if a.features*a.vocab>30_000_000 or a.positions*min(a.vocab,a.chunk)>8_000_000 or a.repeats>20:
        p.error('Benchmark fixture exceeds CPU-only budget')
    torch.set_num_threads(a.threads);g=torch.Generator().manual_seed(20261225)
    x=torch.randn(a.positions,a.features,generator=g)*.05;w=torch.randn(a.features,a.vocab,generator=g)*.03
    y=torch.randint(a.vocab,(a.positions,),generator=g)
    def run(mode):
        xx=x.clone().requires_grad_();ww=w.clone().requires_grad_();t=time.perf_counter()
        if mode=='two_pass':loss=.25*exact_chunked_loss(xx,ww,y,chunk=a.chunk)+.75*exact_chunked_loss(xx*8,ww,y,chunk=a.chunk)
        else:loss=dual_temperature_ce(xx,ww,y,scale=8.,raw_weight=.25,chunk=a.chunk)
        loss.backward();return time.perf_counter()-t,float(loss.detach()),xx.grad,ww.grad
    reference=run('two_pass');candidate=run('fused');times={'two_pass':[],'fused':[]}
    for i in range(a.repeats):
        for mode in ('two_pass','fused') if i%2==0 else ('fused','two_pass'):
            times[mode].append(run(mode)[0])
    result={'scope':'synthetic CPU readout CE forward+backward only; not full trainer','torch':torch.__version__,
        'threads':a.threads,'positions':a.positions,'features':a.features,'vocab':a.vocab,'chunk':a.chunk,
        'two_pass_s':times['two_pass'],'fused_s':times['fused'],
        'median_speedup':statistics.median(times['two_pass'])/statistics.median(times['fused']),
        'loss_abs_delta':abs(reference[1]-candidate[1]),'feature_grad_max_abs':float((reference[2]-candidate[2]).abs().max()),
        'weight_grad_max_abs':float((reference[3]-candidate[3]).abs().max())}
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
