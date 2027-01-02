"""Portable CPU/CUDA microbenchmark of linear grounded moment kernel.

Zone-first is legal ONLY for zone-independent temporal gates after true
per-zone event grounding; role/context gated inputs must retain zone identity.
No native physical ticks or score intervention. CPU and CUDA optional.
"""
import argparse,json,sys,time,statistics
from pathlib import Path
import numpy as np
import torch
from temporal_readout import Tape,batch_moment_reference,_temporal_bank,_permutation
from actual_receipts import load_tape

def moment(x,mode,seed=719):
    if x.ndim!=4 or x.shape[-1]!=64 or mode not in ('dense','zone_first'):raise ValueError('B,T,Z,64 moment kernel')
    b,t,z,d=x.shape
    p=torch.as_tensor(_permutation(seed).copy(),device=x.device)
    g=torch.as_tensor(_temporal_bank(t).T.copy(),device=x.device,dtype=x.dtype)
    if mode=='dense':
        a=x.index_select(-1,p).reshape(b,t,z,4,16)
        out=torch.einsum('btzgi,tg->bgi',a,g)
    else:
        # Exact distributivity over Z in real arithmetic; floating addition
        # order changes, so qualification is tolerance-based, not bitwise.
        a=x.sum(2).index_select(-1,p).reshape(b,t,4,16)
        out=torch.einsum('btgi,tg->bgi',a,g)
    return out.reshape(b,64)/(t*z)

def load_physical(folder,release):
    sys.path.insert(0,str(release));from verify_wave import load,array,check_prefix
    from grounded_replay import extract
    tapes=[]
    for path in sorted(folder.glob('*_raw.json.xz')):
        stem=path.name.split('_')[0];m=load(folder/(stem+'.json.xz'))
        if m['registered_vocab']!=50257:continue
        for c in load(path):
            arms=c['arms'];names=('balanced_relative','balanced_permuted') if 'balanced_relative'in arms else ('relative','permuted_amplitude')
            for k in names:
                t,d,_=load_tape(arms[k]['captures'][0],extract,array,check_prefix)
                tapes.extend((t,d))
    if len(tapes)!=24:raise RuntimeError('historical full-vocab tapes unavailable')
    return tapes

def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)

def bench(x,mode,repeats):
    device=x.device
    for _ in range(5):moment(x,mode)
    sync(device);ts=[]
    for _ in range(repeats):
        start=time.perf_counter_ns();moment(x,mode);sync(device);ts.append((time.perf_counter_ns()-start)/1000)
    return dict(p50_us=statistics.median(ts),p95_us=float(np.quantile(ts,.95)),min_us=min(ts),n=repeats)

def run(folder,release,device):
    tapes=load_physical(folder,release)
    ref=np.stack([batch_moment_reference(t) for t in tapes])
    x=np.stack([t.x for t in tapes]);correct=[]
    for dtype in (torch.float64,torch.float32):
        v=torch.as_tensor(x,device=device,dtype=dtype)
        for mode in ('dense','zone_first'):
            a=moment(v,mode).cpu().numpy();err=np.abs(a-ref)
            maxerr=float(err.max());tol=1e-12 if dtype==torch.float64 else 2e-6
            if maxerr>tol:raise RuntimeError('numerical parity exceeded')
            correct.append(dict(dtype=str(dtype),mode=mode,n=len(x),max_abs=maxerr,bitwise_exact=int(sum(np.array_equal(u,w) for u,w in zip(a,ref))),tolerance=tol))
    timings=[];rng=np.random.default_rng(20270101)
    for b in (1,16,128,1024):
        inp=torch.as_tensor(rng.normal(size=(b,8,2,64)).astype(np.float32),device=device)
        a=moment(inp,'dense');f=moment(inp,'zone_first')
        err=float((a-f).abs().max())
        timings.append(dict(batch=b,dense_products=b*8*2*64,zone_first_products=b*8*64,
                            same_reduction_adds=b*64*(8*2-1),max_abs_difference=err,
                            dense=bench(inp,'dense',40),zone_first=bench(inp,'zone_first',40)))
    return dict(torch=torch.__version__,cuda_available=torch.cuda.is_available(),device=str(device),
                gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                scope='grounded linear readout kernel only; wall timings include table materialization, not Flat ticks',
                actual_historical_tapes=len(tapes),correctness=correct,timings=timings)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',type=Path,required=True);p.add_argument('--release',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda','auto'),default='auto');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; no quota retry')
    a.output.write_text(json.dumps(run(a.receipts,a.release,device),indent=2))
