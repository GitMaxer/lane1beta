"""M410 actual full GPT2 source address archive, exact cold roundtrip."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA,pin
from .harmonic_address_palette import HarmonicAddressPalette
def run(seed,assets):
    v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates);source=sha256(repr(theta).encode()).hexdigest()
    table=enc.compile_harmonic_microzones(range(enc.vocab_size));B=table.bins;n=len(B)
    t=time.perf_counter();o=HarmonicAddressPalette(table,source_generation=source);blob,p,address=o.seal();seal=time.perf_counter()-t
    t=time.perf_counter();r=HarmonicAddressPalette.restore(blob,expected_archive=p,expected_source=source,expected_address=address);restore=time.perf_counter()-t
    ids,actual=r.read(np.arange(n),expected_archive=p,expected_source=source);assert np.array_equal(actual,B)and np.array_equal(ids,np.arange(n))
    ix=np.random.default_rng(seed).choice(n,1024,replace=True);t=time.perf_counter();_,q=r.read(ix,expected_archive=p,expected_source=source);lookup=time.perf_counter()-t;assert np.array_equal(q,B[ix])
    runs=[];direct=[]
    for _ in range(5):
        t=time.perf_counter();a=r.coordinates(expected_archive=p,expected_source=source);runs.append(time.perf_counter()-t)
        t=time.perf_counter();b=h.encode(B,dtype=np.float32);direct.append(time.perf_counter()-t);assert np.array_equal(a,b)and np.array_equal(a,table.coordinates)
    assert theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
    return dict(seed=seed,tokens=n,archive_bytes=len(blob),raw_address_bytes=B.nbytes,hmt_float32_bytes=table.coordinates.nbytes,block_stats=r.stats(),seal_s=seal,restore_s=restore,random1024_ms=lookup*1000,coordinate_ms=float(np.median(runs)*1000),raw_encode_ms=float(np.median(direct)*1000),exact_addresses=n*40,exact_coordinates=n*64,random_exact=len(ix),theta_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);panels=[]
    for seed in(410101,410111,410121):
        r=run(seed,a.assets);panels.append(r);print(r,flush=True)
        a.out.write_text(json.dumps(dict(complete=len(panels)==3,scope='actual native GPT2 full vocab lossless canonical address archive, cold exact payload verification and dictionary HMT encoding; no semantic/runtime acceleration claim',vocab_sha=VOCAB_SHA,merges_sha=MERGES_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
