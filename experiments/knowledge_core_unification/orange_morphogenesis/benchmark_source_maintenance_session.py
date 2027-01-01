"""M443 sequential native source revisions, then exact reversion.
Current active frames remain exact; retired references stay historical even
if owner bytes return to initial source. Compare every epoch to scalar
full-codebook maintenance on current active references. No new facts or
native semantic claims.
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
from .source_maintenance_transaction import source_pin
from .source_maintenance_session import SourceMaintenanceSession

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);ids=tuple(range(enc.vocab_size));docs=documents(enc,assets)
    t=time.perf_counter();table,_=HMTPrefixComposer(enc).compile(ids);old=OrderedFrameStore(table,source_generation=source_pin(generation(enc)));initial_seconds=time.perf_counter()-t;frames=[]
    for i in range(4096):
        _,_,z=docs[int(rng.integers(len(docs)))];L=(16,32,64)[i%3];j=int(rng.integers(len(z)-L+1));frames.append(z[j:j+L])
    blobs=[old.encode(s,expected_source=old.source,expected_owner=old.owner)for s in frames];t=time.perf_counter();session=SourceMaintenanceSession(enc,table,blobs,cache_cells=True);prepare_seconds=time.perf_counter()-t;state=session.state;initial=state;stock=enc.hashed_sdr.export_state_dict();observed=np.array([i for _,_,z in docs for i in z]);live=dict(enumerate(blobs));history=set();waves=[]
    for i in range(3):
        if i<2:enc.hashed_sdr.encode_tokens(torch.tensor(rng.choice(observed,128,replace=False)),learn=True,lr=.01)
        else:enc.hashed_sdr.load_state_dict(stock)
        t=time.perf_counter();r=session.update(enc,expected_epoch=state.epoch,expected_owner=state.owner);fast=time.perf_counter()-t;s,got,active,retired=session.snapshot()
        t=time.perf_counter();full,_=HMTPrefixComposer(enc).compile(ids);new=OrderedFrameStore(full,source_generation=source_pin(generation(enc)));rebound={};retired_now=[]
        for k,b in live.items():
            try:rebound[k]=rebind(b,old,new,expected_old_source=old.source,expected_old_owner=old.owner,expected_new_source=new.source,expected_new_owner=new.owner)
            except ValueError:retired_now.append(k)
        scalar=time.perf_counter()-t;history.update(retired_now);assert np.array_equal(got.bins,full.bins)and np.array_equal(got.coordinates,full.coordinates);assert r.active_ids==tuple(rebound)and r.retired_ids==tuple(retired_now)and tuple(rebound.values())==active and {x.frame_id for x in retired}==history
        stale_refused=0
        for k in sorted(history)[:32]:
            try:session.decode_active(k,expected_epoch=r.epoch,expected_owner=r.owner)
            except ValueError:stale_refused+=1
            else:raise AssertionError('tombstoned live read accepted')
        old_epoch_refused=False
        if rebound:
            try:session.decode_active(next(iter(rebound)),expected_epoch=state.epoch,expected_owner=state.owner)
            except ValueError:old_epoch_refused=True
            else:raise AssertionError('old epoch accepted')
        waves.append(dict(epoch=r.epoch,reversion=i==2,source_reverted_to_initial=r.owner==initial.owner,active=len(rebound),new_retired=len(retired_now),historical=len(history),changed_rows=r.changed_address_rows,all_address_values=full.bins.size,all_coordinate_values=full.coordinates.size,stale_refused_sample=stale_refused,old_epoch_refused=old_epoch_refused,session_s=fast,full_scalar_s=scalar));live=rebound;old=new;state=s
    assert waves[-1]['source_reverted_to_initial']and waves[-1]['new_retired']==0 and len(history)>0
    return dict(seed=seed,n=len(frames),source_build_initial_s=initial_seconds,session_prepare_s=prepare_seconds,waves=waves)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in(443101,443111,443121):
        r=run(seed,args.assets);out.append(r);print(r,flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='actual source encoder consecutive learning and exact reversion; live source epoch and historical exclusion; memory maintenance component only',panels=out),indent=2,sort_keys=True)+'\n')
