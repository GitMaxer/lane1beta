"""M462: repeated batch and individual exact native source-frame reads over real corpus and live revision.
Measure legacy double linear scan, binary search, and separate session lease.
No hardware energy or whole-organism acceleration claims.
"""
import argparse,json,time,random,statistics
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hierarchical_harmonic_binding import documents
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from .hmt_prefix_composer import HMTPrefixComposer,generation
from .ordered_frame_archive import OrderedFrameStore
from .source_maintenance_transaction import source_pin
from .qualified_frame_session import QualifiedFrameSession

def run(seed,assets):
    rng=np.random.default_rng(seed)
    v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt'
    verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed)
    table,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)))
    store=OrderedFrameStore(table,source_generation=source_pin(generation(enc)))
    docs=documents(enc,assets);obs=np.array([i for _,_,z in docs for i in z])
    seqs=[]
    for i in range(16384):
        _,_,z=docs[int(rng.integers(len(docs)))];L=(16,32,64)[i%3]
        j=int(rng.integers(len(z)-L+1));seqs.append(tuple(z[j:j+L]))
    blobs=[store.encode(s,expected_source=store.source,expected_owner=store.owner) for s in seqs]
    start=time.perf_counter();q=QualifiedFrameSession(enc,table,blobs,cache_cells=False)
    prep=time.perf_counter()-start;lease=q.lease
    # Compare against previous exact algorithm on same owner state,
    # including the identical lock, epoch and source checks.
    engine=q._engine
    def legacy(ident):
        with engine._lock:
            engine._require(lease.epoch,lease.source_owner)
            if ident not in engine._active:raise ValueError('historical')
            i=engine._active.index(ident)
            return engine._store.decode(engine._blobs[i],expected_source=engine._store.source,expected_owner=engine._store.owner)
    def bare(i):return engine.decode_active(i,expected_epoch=lease.epoch,expected_owner=lease.source_owner)
    def leased(i):return q.read(i,expected=lease)
    def read_case(call,ident):
        try:return call(ident)
        except ValueError:return None
    results=[]
    for epoch in range(3):
        state=engine.state;active=set(state.active_ids)
        cases=list(map(int,rng.integers(0,len(seqs)+1024,8192)))
        def measure(fn):
            t=time.perf_counter();rows=[read_case(fn,i) for i in cases];elapsed=time.perf_counter()-t
            return elapsed,rows
        methods=[('legacy',legacy),('binary',bare),('lease',leased),('batch',None)]
        trials={k:[] for k,_ in methods};baseline=None
        for rep in range(3):
            random.Random(seed+epoch*10+rep).shuffle(methods)
            for name,fn in methods:
                if name=='batch':
                    start=time.perf_counter();rows=q.read_batch(tuple(cases),expected=lease,allow_missing=True);secs=time.perf_counter()-start
                else:secs,rows=measure(fn)
                trials[name].append(secs)
                if baseline is None:baseline=rows
                else:
                    for a,b in zip(baseline,rows):
                        assert (a is None)==(b is None)
                        if a is not None:assert a.token_ids==b.token_ids and a.frame_sha==b.frame_sha and np.array_equal(a.bins,b.bins)
                assert all((r is not None)==(i in active)for i,r in zip(cases,rows))
                for i,r in zip(cases,rows):
                    if r is not None:assert r.token_ids==seqs[i]
        times={k:statistics.median(v)for k,v in trials.items()}
        results.append(dict(epoch=epoch,active=len(active),reads=len(cases),active_reads=sum(i in active for i in cases),times=times,trials=trials,source_owner=lease.source_owner))
        if epoch<2:
            old=lease
            enc.hashed_sdr.encode_tokens(torch.tensor(rng.choice(obs,128,replace=False)),learn=True,lr=.01)
            lease,r=q.revise(enc,expected=old)
            assert lease.epoch==epoch+1
            try:q.read(0,expected=old)
            except ValueError:pass
            else:raise AssertionError('stale lease accepted')
    return dict(seed=seed,frames=len(seqs),initial_prepare_s=prep,results=results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out=[]
    for seed in (462101,462111,462121):
        result=run(seed,a.assets);out.append(result);print(result,flush=True)
        a.out.write_text(json.dumps(dict(complete=len(out)==3,scope='actual GPT2 BPE and UD windows, three repeated timings, batch owner/session verification amortized; exact read cost only',panels=out),indent=2,sort_keys=True)+'\n')
