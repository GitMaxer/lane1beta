"""M440 actual full native GPT2 HMT codebook repair after Hebbian source update."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hierarchical_harmonic_binding import documents
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from .hmt_prefix_composer import HMTPrefixComposer
from .incremental_hmt_tail_refresh import TailRefreshIndex
from .direct_hmt_tail_refresh import refresh_direct

def run(seed,assets,direct=False):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);ids=tuple(range(enc.vocab_size));docs=documents(enc,assets);observed=np.array([i for _,_,z in docs for i in z]);t=time.perf_counter();old,_=HMTPrefixComposer(enc).compile(ids);initial=time.perf_counter()-t
    t=time.perf_counter();a=TailRefreshIndex(enc,old,cache_cells=True);abuild=time.perf_counter()-t;t=time.perf_counter();b=TailRefreshIndex(enc,old,cache_cells=False);bbuild=time.perf_counter()-t;waves=[]
    for i in range(2):
        enc.hashed_sdr.encode_tokens(torch.tensor(rng.choice(observed,128,replace=False)),learn=True,lr=.01)
        t=time.perf_counter();x,r=a.refresh(enc,expected_source=a.source);fast=time.perf_counter()-t;t=time.perf_counter();y,s=b.refresh(enc,expected_source=b.source);uncached=time.perf_counter()-t;t=time.perf_counter();full,_=HMTPrefixComposer(enc).compile(ids);fulltime=time.perf_counter()-t
        assert np.array_equal(x.bins,full.bins)and np.array_equal(y.bins,full.bins)and np.array_equal(x.coordinates,full.coordinates)and np.array_equal(y.coordinates,full.coordinates)and r==s
        if direct:
            t=time.perf_counter();z,q=refresh_direct(a,enc,expected_source=a.source);fast_direct=time.perf_counter()-t;t=time.perf_counter();u,qq=refresh_direct(b,enc,expected_source=b.source);uncached_direct=time.perf_counter()-t;assert q==qq and np.array_equal(z.bins,full.bins)and np.array_equal(u.bins,full.bins)and np.array_equal(z.coordinates,full.coordinates)and np.array_equal(u.coordinates,full.coordinates)
        waves.append(dict(wave=i+1,changed_weight_cells=r.changed_weight_cells,affected_unique_tail_keys=r.affected_keys,recomputed_token_rows=r.recomputed_rows,actual_changed_address_rows=r.changed_address_rows,all_address_values=x.bins.size,all_coordinate_values=x.coordinates.size,cached_refresh_s=fast,uncached_refresh_s=uncached,full_refresh_s=fulltime,**(dict(direct_cached_s=fast_direct,direct_uncached_s=uncached_direct,affected_module_windows=q.affected_module_windows,tied_windows=q.tied_windows,native_fallback_keys=q.native_fallback_keys)if direct else {})))
    return dict(seed=seed,n=len(ids),initial_full_s=initial,unique_tail_keys=len(a.keys),tail_rows=len(a.rows),cached_prepare_s=abuild,uncached_prepare_s=bbuild,cached_metadata_bytes=a.logical_bytes(),uncached_metadata_bytes=b.logical_bytes(),waves=waves)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--direct',action='store_true');args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in((441101,441111,441121)if args.direct else(440101,440111,440121)):
        r=run(seed,args.assets,args.direct);out.append(r);print(r,flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='actual canonical full GPT2 addresses and HMT coordinates; native genuine hashed SDR Hebbian updates; exact incremental source refresh, no runtime default',panels=out),indent=2,sort_keys=True)+'\n')
