"""M407 exact sparse overlap retrieval on all actual GPT2 vocabulary rows.
Comparisons at identical results and deterministic ties. No semantic
retrieval or full-organism acceleration claim.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA,pin
from .harmonic_sparse_postings import HarmonicSparsePostings
def run(seed,assets):
    vocab=assets/'data/gpt2/vocab.json';merges=assets/'data/gpt2/merges.txt';verify(vocab,VOCAB_SHA);verify(merges,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(vocab),str(merges),seed=seed)
    theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()));generation=sha256(repr(theta).encode()).hexdigest()
    t=time.perf_counter();table=enc.compile_harmonic_microzones(range(enc.vocab_size));capture=time.perf_counter()-t
    t=time.perf_counter();idx=HarmonicSparsePostings(table,source_generation=generation);build=time.perf_counter()-t
    rng=np.random.default_rng(seed);queries=rng.choice(enc.vocab_size,32,replace=False);direct=[];sparse=[];bitset=[];top_direct=[];top_bit=[];top_idx=[];equal=0;top=0;B=table.bins;n=len(B)
    distinct=len(np.unique(B.reshape(n,40),axis=0));packed=np.zeros((n,8,4),dtype=np.uint64)
    for module in range(8):
        for k in range(5):
            x=B[:,module,k];packed[np.arange(n),module,x//64]|=np.left_shift(np.uint64(1),(x%64).astype(np.uint64))
    def choose(a,k):
        cut=np.partition(a,len(a)-k)[len(a)-k];higher=np.flatnonzero(a>cut);eq=np.flatnonzero(a==cut);ii=np.concatenate((higher,eq[:k-len(higher)]));return ii[np.lexsort((ii,-a[ii].astype(np.int16)))]
    for i in queries:
        q=B[i];t=time.perf_counter();a=h.sparse_overlap(q,B).sum(-1);direct.append(time.perf_counter()-t)
        t=time.perf_counter();b=idx.scores(q,expected_index=idx.pin(),expected_source=generation);sparse.append(time.perf_counter()-t)
        t=time.perf_counter();z=np.bitwise_count(packed&packed[i]).sum(axis=(1,2));bitset.append(time.perf_counter()-t)
        assert np.array_equal(a,b)and np.array_equal(a,z);equal+=n
        t=time.perf_counter();expected=choose(a,16);top_direct.append(direct[-1]+time.perf_counter()-t)
        t=time.perf_counter();alt=choose(z,16);top_bit.append(bitset[-1]+time.perf_counter()-t);assert np.array_equal(expected,alt)
        t=time.perf_counter();r=idx.topk(q,16,expected_index=idx.pin(),expected_source=generation);top_idx.append(time.perf_counter()-t);assert r.token_ids==tuple(map(int,expected))and r.scores==tuple(map(int,a[expected]))and idx.verify(r,q,expected_index=idx.pin(),expected_source=generation);top+=16
    assert theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    return dict(seed=seed,tokens=n,capture_seconds=capture,index_seconds=build,queries=len(queries),exact_rows=equal,topk_exact=top,direct_ms=float(np.median(direct)*1000),index_ms=float(np.median(sparse)*1000),speedup=float(np.median(direct)/np.median(sparse)),bytes=idx.bytes(),bitset_ms=float(np.median(bitset)*1000),bitset_speedup=float(np.median(bitset)/np.median(sparse)),direct_topk_ms=float(np.median(top_direct)*1000),bitset_topk_ms=float(np.median(top_bit)*1000),index_topk_ms=float(np.median(top_idx)*1000),bitset_bytes=packed.nbytes,actual_address_aliases=n-distinct,hmt_float32_bytes=table.coordinates.nbytes,theta_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);panels=[]
    for seed in (407101,407111,407121):
        r=run(seed,a.assets);panels.append(r);print(r,flush=True)
        a.out.write_text(json.dumps(dict(complete=len(panels)==3,scope='actual GPT2 BPE native encoder all vocabulary source addresses, exact address overlap only, three seeds, no semantic quality or native runtime acceleration',vocab_sha=VOCAB_SHA,merges_sha=MERGES_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
