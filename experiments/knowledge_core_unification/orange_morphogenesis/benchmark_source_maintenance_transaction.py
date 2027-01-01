"""M442 actual full-source maintenance A/B: codebook refresh + 4096 frame leases.
Legacy full compile/scalar rebind vs direct tail kernel/lean batch. All
outputs compared exactly after timing; source and frames cannot diverge.
No native inference or energy claim.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hierarchical_harmonic_binding import documents
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from .hmt_prefix_composer import HMTPrefixComposer,generation
from .ordered_frame_archive import OrderedFrameStore,rebind
from .source_maintenance_transaction import PreparedSourceMaintenance,source_pin

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);ids=tuple(range(enc.vocab_size));docs=documents(enc,assets)
    t=time.perf_counter();table,_=HMTPrefixComposer(enc).compile(ids);old=OrderedFrameStore(table,source_generation=source_pin(generation(enc)));initial=time.perf_counter()-t;frames=[]
    for i in range(4096):
        _,_,z=docs[int(rng.integers(len(docs)))];L=(16,32,64)[i%3];j=int(rng.integers(len(z)-L+1));frames.append(z[j:j+L])
    blobs=[old.encode(s,expected_source=old.source,expected_owner=old.owner)for s in frames];t=time.perf_counter();a=PreparedSourceMaintenance(enc,table,blobs,cache_cells=True);aprep=time.perf_counter()-t;t=time.perf_counter();b=PreparedSourceMaintenance(enc,table,blobs,cache_cells=False);bprep=time.perf_counter()-t
    observed=np.array([i for _,_,z in docs for i in z]);waves=[]
    for k in range(2):
        enc.hashed_sdr.encode_tokens(torch.tensor(rng.choice(observed,128,replace=False)),learn=True,lr=.01)
        t=time.perf_counter();x=a.refresh(enc,expected_old_owner=old.owner);fast=time.perf_counter()-t;t=time.perf_counter();y=b.refresh(enc,expected_old_owner=old.owner);compact=time.perf_counter()-t
        t=time.perf_counter();direct,_=HMTPrefixComposer(enc).compile(ids);new=OrderedFrameStore(direct,source_generation=source_pin(generation(enc)));result=[]
        for blob in blobs:
            try:r=rebind(blob,old,new,expected_old_source=old.source,expected_old_owner=old.owner,expected_new_source=new.source,expected_new_owner=new.owner)
            except ValueError:r=None
            result.append(r)
        scalar=time.perf_counter()-t
        assert np.array_equal(x.table.bins,direct.bins)and np.array_equal(y.table.bins,direct.bins)and np.array_equal(x.table.coordinates,direct.coordinates)and np.array_equal(y.table.coordinates,direct.coordinates);assert x.frames==y.frames and x.frames.rebound==tuple(result)and x.store.owner==new.owner
        waves.append(dict(wave=k+1,source_rows=len(ids),exact_address_values=direct.bins.size,exact_coordinate_values=direct.coordinates.size,affected_frames=len(x.frames.affected),unaffected_exact=len(frames)-len(x.frames.affected),cached_pipeline_seconds=fast,uncached_pipeline_seconds=compact,full_scalar_pipeline_seconds=scalar))
    return dict(seed=seed,frames=len(frames),source_inventory_initial_seconds=initial,cached_prepare_seconds=aprep,uncached_prepare_seconds=bprep,cached_metadata_bytes=a.tail.logical_bytes()+a.revision.bytes(),uncached_metadata_bytes=b.tail.logical_bytes()+b.revision.bytes(),waves=waves)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in(442101,442111,442121):
        r=run(seed,args.assets);out.append(r);print(r,flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='actual source maintenance A/B end-to-end component: full codebook plus 4096 archived frame revisions; no whole runtime/energy',panels=out),indent=2,sort_keys=True)+'\n')
