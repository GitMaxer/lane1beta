"""M411 full actual source codebook exact retrieval, palette vs M407 index."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA,pin
from .harmonic_address_palette import HarmonicAddressPalette
from .harmonic_sparse_postings import HarmonicSparsePostings
from .harmonic_palette_postings import HarmonicPalettePostings
def run(seed,assets):
    v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates);source=sha256(repr(theta).encode()).hexdigest()
    table=enc.compile_harmonic_microzones(range(enc.vocab_size));B=table.bins;n=len(B)
    archive=HarmonicAddressPalette(table,source_generation=source);blob,p,address=archive.seal();cold=HarmonicAddressPalette.restore(blob,expected_archive=p,expected_address=address,expected_source=source)
    t=time.perf_counter();a=HarmonicSparsePostings(table,source_generation=source);build_a=time.perf_counter()-t
    t=time.perf_counter();b=HarmonicPalettePostings(cold,expected_archive=p,expected_address=address,expected_source=source);build_b=time.perf_counter()-t
    ka=dict(expected_index=a.pin(),expected_source=source);kb=dict(expected_index=b.pin(),expected_source=source,expected_archive=p);rng=np.random.default_rng(seed);queries=rng.choice(n,32,replace=False);time_a=[];time_b=[];top_a=[];top_b=[];equal=0
    for i in queries:
        q=B[i];t=time.perf_counter();x=a.scores(q,**ka);time_a.append(time.perf_counter()-t);t=time.perf_counter();y=b.scores(q,**kb);time_b.append(time.perf_counter()-t)
        assert np.array_equal(x,y);equal+=n
        t=time.perf_counter();ra=a.topk(q,16,**ka);top_a.append(time.perf_counter()-t);t=time.perf_counter();rb=b.topk(q,16,**kb);top_b.append(time.perf_counter()-t);assert ra.token_ids==rb.token_ids and ra.scores==rb.scores and b.verify(rb,q,**kb)
    assert theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
    return dict(seed=seed,tokens=n,queries=len(queries),exact_rows=equal,topk_exact=512,archive_bytes=len(blob),flat_index_bytes=a.bytes(),palette_index_bytes=b.bytes(),flat_index_s=build_a,palette_index_s=build_b,flat_score_ms=float(np.median(time_a)*1000),palette_score_ms=float(np.median(time_b)*1000),flat_topk_ms=float(np.median(top_a)*1000),palette_topk_ms=float(np.median(top_b)*1000),theta_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);panels=[]
    for seed in(411101,411111,411121):
        r=run(seed,a.assets);panels.append(r);print(r,flush=True)
        a.out.write_text(json.dumps(dict(complete=len(panels)==3,scope='actual source canonical native GPT2 full vocab, exact warm address index tradeoff, palette archive retained separately; no semantic/runtime claims',vocab_sha=VOCAB_SHA,merges_sha=MERGES_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
