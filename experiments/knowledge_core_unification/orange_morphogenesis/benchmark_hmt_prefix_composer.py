"""M408 actual GPT2 canonical BPE composition parity; detached prefix cache."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from .hmt_prefix_composer import HMTPrefixComposer,generation
def run(seed,assets):
    v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);theta=generation(enc);rng=np.random.default_rng(seed)
    ids=tuple(map(int,rng.choice(enc.vocab_size,4096,replace=False)))
    # Add 1024 repeat queries to measure reusable prefix trajectories without
    # conflating the result with a full native generation trace.
    ids=ids+ids[:1024];c=HMTPrefixComposer(enc)
    t=time.perf_counter();a=enc.compile_harmonic_microzones(ids);direct=time.perf_counter()-t
    t=time.perf_counter();b,stats=c.compile(ids);elapsed=time.perf_counter()-t
    assert a.token_ids==b.token_ids and np.array_equal(a.bins,b.bins)and np.array_equal(a.coordinates,b.coordinates)and generation(enc)==theta
    return dict(seed=seed,queries=len(ids),unique=len(set(ids)),exact_addresses=len(ids)*40,exact_coordinates=len(ids)*64,reference_seconds=direct,prefix_seconds=elapsed,ratio=direct/elapsed,**stats,theta_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);panels=[]
    for seed in (408101,408111,408121):
        r=run(seed,a.assets);panels.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='actual native GPT2 BPE exact source address and HMT coordinate compilation parity, artificial repeat queries; not full runtime or semantic acceleration',vocab_sha=VOCAB_SHA,merges_sha=MERGES_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
