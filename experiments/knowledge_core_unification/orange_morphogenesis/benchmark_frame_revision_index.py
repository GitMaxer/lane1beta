"""M436 4096 real ordered windows, exact batch source revision, two genuine updates."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hierarchical_harmonic_binding import documents
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from .benchmark_ordered_frame_archive import gen
from .hmt_prefix_composer import HMTPrefixComposer
from .ordered_frame_archive import OrderedFrameStore,rebind
from .frame_revision_index import FrameRevisionIndex
from .lean_frame_revision import LeanFrameRevision

def run(seed,assets,lean=False):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);docs=documents(enc,assets)
    t=time.perf_counter();table,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));old=OrderedFrameStore(table,source_generation=gen(enc));source_build=time.perf_counter()-t
    frames=[]
    for i in range(4096):
        _,_,z=docs[int(rng.integers(len(docs)))];L=(16,32,64)[i%3];start=int(rng.integers(len(z)-L+1));frames.append(z[start:start+L])
    blobs=[old.encode(seq,expected_source=old.source,expected_owner=old.owner)for seq in frames];t=time.perf_counter();index=FrameRevisionIndex(old,blobs,expected_source=old.source,expected_owner=old.owner);prep=time.perf_counter()-t
    if lean:
        t=time.perf_counter();lite=LeanFrameRevision(old,blobs,expected_source=old.source,expected_owner=old.owner);lean_prep=time.perf_counter()-t
    revisions=[];ids=np.asarray([i for _,_,z in docs for i in z],dtype=np.int64)
    for wave in range(2):
        enc.hashed_sdr.encode_tokens(torch.tensor(rng.choice(ids,128,replace=False),dtype=torch.long),learn=True,lr=.01);newtable,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));new=OrderedFrameStore(newtable,source_generation=gen(enc));base=[];t=time.perf_counter()
        for b in blobs:
            try:r=rebind(b,old,new,expected_old_source=old.source,expected_old_owner=old.owner,expected_new_source=new.source,expected_new_owner=new.owner)
            except ValueError:r=None
            base.append(r)
        scalar=time.perf_counter()-t;t=time.perf_counter();A=index.revise(new,expected_new_source=new.source,expected_new_owner=new.owner,strategy='inverse');inv=time.perf_counter()-t;t=time.perf_counter();S=index.revise(new,expected_new_source=new.source,expected_new_owner=new.owner,strategy='scan');scan=time.perf_counter()-t;assert A==S and A.rebound==tuple(base)
        if lean:
            t=time.perf_counter();L=lite.revise(new,expected_new_source=new.source,expected_new_owner=new.owner);lean_seconds=time.perf_counter()-t;assert L==A
        # Independent actual codebook diff and all reconstructed unaffected
        # archives checked after timing, not just receipt hash comparison.
        changed=np.any(table.bins!=newtable.bins,axis=(1,2));affected=tuple(i for i,s in enumerate(frames)if changed[list(s)].any());assert affected==A.affected
        checked=0
        for i,b in enumerate(A.rebound):
            if b is None:continue
            f=new.decode(b,expected_source=new.source,expected_owner=new.owner);assert f.token_ids==frames[i]and np.array_equal(f.bins,table.bins[list(frames[i])]);checked+=1
        revisions.append(dict(wave=wave+1,source_rows_changed=int(changed.sum()),affected=len(affected),unaffected_exact=checked,scalar_seconds=scalar,inverse_seconds=inv,scan_seconds=scan,**(dict(lean_seconds=lean_seconds)if lean else {})))
    return dict(seed=seed,n=len(frames),source_build_seconds=source_build,frame_archive_bytes=sum(map(len,blobs)),revision_index_logical_bytes=index.bytes(),prepare_seconds=prep,revisions=revisions,**(dict(lean_metadata_bytes=lite.bytes(),lean_prepare_seconds=lean_prep)if lean else {}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--lean',action='store_true');args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in((438101,438111,438121) if args.lean else (436101,436111,436121)):
        r=run(seed,args.assets,args.lean);out.append(r);print(r,flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='real overlapping source document windows, actual native source encoder learning; batch frame revision; no semantic claim',panels=out),indent=2,sort_keys=True)+'\n')
