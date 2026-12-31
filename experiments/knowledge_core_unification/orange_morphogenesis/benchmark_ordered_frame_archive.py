"""M435 exact ordered source reference archive under actual encoder plasticity.
A separate fresh native GPT2 encoder receives genuine hashed SDR Hebbian
updates on observed document token IDs; frame rebind checks actual changed
canonical source rows, never invents unchanged semantics.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hierarchical_harmonic_binding import documents
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA,pin
from .hmt_prefix_composer import HMTPrefixComposer
from .ordered_frame_archive import OrderedFrameStore,rebind

def gen(enc):return hashlib.sha256(repr((pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)).encode()).hexdigest()
def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);docs=documents(enc,assets)
    t=time.perf_counter();oldtable,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));oldsource=gen(enc);old=OrderedFrameStore(oldtable,source_generation=oldsource);build_old=time.perf_counter()-t;frames=[];blobs=[];encode_t=[];decode_t=[]
    for L in (16,32,64):
        for i in rng.choice(len(docs),min(32,len(docs)),replace=False):
            src,doc,z=docs[i];start=int(rng.integers(len(z)-L+1));seq=z[start:start+L];frames.append(seq);t=time.perf_counter();r=old.encode(seq,expected_source=old.source,expected_owner=old.owner);encode_t.append(time.perf_counter()-t);t=time.perf_counter();f=old.decode(r,expected_source=old.source,expected_owner=old.owner);decode_t.append(time.perf_counter()-t);assert f.token_ids==seq and np.array_equal(f.bins,oldtable.bins[list(seq)]);blobs.append(r)
    # Genuine local native learning, independent of which stored frames will
    # change; learn IDs sampled from observed documents, not forced bins.
    exposed=[i for _,_,z in docs for i in z];ids=np.asarray(exposed,dtype=np.int64);batch=rng.choice(ids,128,replace=False);before=pin(enc.hashed_sdr.micro_weights);enc.hashed_sdr.encode_tokens(torch.tensor(batch,dtype=torch.long),learn=True,lr=.01);assert before!=pin(enc.hashed_sdr.micro_weights)
    t=time.perf_counter();newtable,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));newsource=gen(enc);new=OrderedFrameStore(newtable,source_generation=newsource);build_new=time.perf_counter()-t;changed=np.any(oldtable.bins!=newtable.bins,axis=(1,2));assert new.source!=old.source
    affected=0;unaffected=0;stale=0;refused=0;requalified=0;timings=[]
    for seq,blob in zip(frames,blobs):
        hit=bool(changed[list(seq)].any());affected+=hit;unaffected+=not hit
        try:new.decode(blob,expected_source=new.source,expected_owner=new.owner)
        except ValueError:stale+=1
        else:raise AssertionError('stale source falsely current')
        t=time.perf_counter()
        try:out=rebind(blob,old,new,expected_old_source=old.source,expected_old_owner=old.owner,expected_new_source=new.source,expected_new_owner=new.owner)
        except ValueError:
            if not hit:raise
            refused+=1
        else:
            assert not hit;f=new.decode(out,expected_source=new.source,expected_owner=new.owner);assert np.array_equal(f.bins,oldtable.bins[list(seq)]);requalified+=1
        timings.append(time.perf_counter()-t)
    return dict(seed=seed,frames=len(frames),source_vocab=len(oldtable.bins),actual_hebb_update_count=enc.hashed_sdr.learn_updates,observed_learning_ids=len(batch),actual_changed_source_rows=int(changed.sum()),affected_frames=affected,unaffected_frames=unaffected,stale_rejected=stale,affected_refused=refused,unaffected_exact_requalified=requalified,raw_ordered_bytes=sum(len(s)*40 for s in frames),reference_archive_bytes=sum(map(len,blobs)),old_source=old.source,new_source=new.source,median_encode_ms=float(np.median(encode_t)*1000),median_decode_ms=float(np.median(decode_t)*1000),median_rebind_ms=float(np.median(timings)*1000),source_build_old_seconds=build_old,source_build_new_seconds=build_new)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in(435101,435111,435121):
        r=run(seed,args.assets);out.append(r);print(r,flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='actual source documents, ordered reference archive depends on verified codebook; genuine isolated native Hebbian update; no novel semantic memory or native speech claim',panels=out),indent=2,sort_keys=True)+'\n')
