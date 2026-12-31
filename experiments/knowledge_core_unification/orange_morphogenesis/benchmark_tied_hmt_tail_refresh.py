"""M445 full native codebook stress: tied/quantized micro-weight windows.
Deliberate all-equal test followed by genuine observed learning. Exact
cutoff tie fallback compared to canonical WTA and auto method selection.
This is an adversarial numerical fixture, not typical biological state.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hierarchical_harmonic_binding import documents
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from .hmt_prefix_composer import HMTPrefixComposer
from .incremental_hmt_tail_refresh import TailRefreshIndex
from .direct_hmt_tail_refresh import refresh_direct,refresh_auto

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);ids=tuple(range(enc.vocab_size));old,_=HMTPrefixComposer(enc).compile(ids);index=TailRefreshIndex(enc,old,cache_cells=True);docs=documents(enc,assets);observed=np.array([i for _,_,z in docs for i in z]);waves=[]
    for i in range(3):
        if i==0:enc.hashed_sdr.encode_tokens(torch.tensor(rng.choice(observed,128,replace=False)),learn=True,lr=.01)
        elif i==1:enc.hashed_sdr.micro_weights.fill_(.5)
        else:enc.hashed_sdr.encode_tokens(torch.tensor(rng.choice(observed,128,replace=False)),learn=True,lr=.01)
        t=time.perf_counter();a,r=index.refresh(enc,expected_source=index.source);dense=time.perf_counter()-t;t=time.perf_counter();b,q=refresh_direct(index,enc,expected_source=index.source);direct=time.perf_counter()-t;t=time.perf_counter();c,auto=refresh_auto(index,enc,expected_source=index.source);adaptive=time.perf_counter()-t;t=time.perf_counter();full,_=HMTPrefixComposer(enc).compile(ids);fulltime=time.perf_counter()-t
        for x in(a,b,c):assert np.array_equal(x.bins,full.bins)and np.array_equal(x.coordinates,full.coordinates)
        waves.append(dict(kind=('observed_normal','artificial_all_equal','observed_after_tie')[i],tied_windows=q.tied_windows,native_fallback_keys=q.native_fallback_keys,changed_address_rows=q.actual_changed_address_rows,all_address_values=a.bins.size,all_coordinate_values=a.coordinates.size,native_tail_seconds=dense,direct_seconds=direct,auto_seconds=adaptive,full_seconds=fulltime,auto=auto))
    enc.hashed_sdr.hash_offsets[0]+=1
    refused=False
    try:refresh_auto(index,enc,expected_source=index.source)
    except ValueError:refused=True
    assert refused
    return dict(seed=seed,n=len(ids),static_hash_mutation_refused=refused,waves=waves)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in(445101,445111,445121):
        r=run(seed,args.assets);out.append(r);print(r,flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='actual native full source under ordinary and adversarial tied micro weights; exact tie fallback and adaptive computational strategy only',panels=out),indent=2,sort_keys=True)+'\n')
