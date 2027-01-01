"""M412 full native GPT2 exact combinadic cold archive v2 vs v1."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA,pin
from .harmonic_address_palette import HarmonicAddressPalette
from .combinadic_harmonic_archive import seal,restore
def run(seed,assets):
    v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates);source=sha256(repr(theta).encode()).hexdigest()
    table=enc.compile_harmonic_microzones(range(enc.vocab_size));B=table.bins;n=len(B)
    t=time.perf_counter();p=HarmonicAddressPalette(table,source_generation=source);v,pin0,address=p.seal();seal1=time.perf_counter()-t
    t=time.perf_counter();r1=HarmonicAddressPalette.restore(v,expected_archive=pin0,expected_address=address,expected_source=source);restore1=time.perf_counter()-t
    t=time.perf_counter();blob,q,stats=seal(p,expected_archive=pin0,expected_address=address,expected_source=source);seal2=time.perf_counter()-t
    t=time.perf_counter();r=restore(blob,expected_archive=q,expected_address=address,expected_source=source);restore2=time.perf_counter()-t
    assert r.seal()==p.seal()==r1.seal();ids,actual=r.read(np.arange(n),expected_archive=pin0,expected_source=source);assert np.array_equal(actual,B)and np.array_equal(ids,np.arange(n));assert np.array_equal(r.coordinates(expected_archive=pin0,expected_source=source),table.coordinates)
    assert theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
    return dict(seed=seed,tokens=n,raw_address_bytes=B.nbytes,v1_bytes=len(v),v2_bytes=len(blob),v2_block_stats=stats,v1_seal_s=seal1,v1_restore_s=restore1,v2_seal_s=seal2,v2_restore_s=restore2,exact_addresses=n*40,exact_coordinates=n*64,theta_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);panels=[]
    for seed in(412101,412111,412121):
        r=run(seed,a.assets);panels.append(r);print(r,flush=True)
        a.out.write_text(json.dumps(dict(complete=len(panels)==3,scope='actual native full GPT2 canonical address cold archive v2, exact v1 source identity and HMT coordinate restore; no runtime activation',vocab_sha=VOCAB_SHA,merges_sha=MERGES_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
