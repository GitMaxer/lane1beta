"""M434 write-time validation of minimal nested harmonic view per source chunk.
Known observed input identities may be used for *memory roundtrip* tests,
never to infer unknown facts. Choose minimal width that strictly retrieves
all stored piece identities under full vocabulary competition. If none,
explicit weighted sparse fallback; no promise of future unqualified queries.
"""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hierarchical_harmonic_binding import documents
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from .hmt_prefix_composer import HMTPrefixComposer
from .ordered_harmonic_binding import encode,rotate,bundle,sparse_bundle,shift

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);docs=documents(enc,assets)
    t=time.perf_counter();table,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=table.bins;capture=time.perf_counter()-t;source=hashlib.sha256(B.tobytes()).hexdigest()
    chunks=[];frame_pins=[]
    for i in rng.choice(len(docs),8,replace=False):
        src,doc,z=docs[i];start=int(rng.integers(len(z)-64+1));seq=z[start:start+64];frame_pins.append(hashlib.sha256(B[list(seq)].tobytes()).hexdigest());chunks+= [seq[i:i+8]for i in range(0,64,8)]
    T=np.asarray(chunks,dtype=np.int64);targets=T.ravel();DIMS=(64,128,256,512,1024);full={};per_position={};timings={};winner=np.zeros(len(chunks),dtype=np.int32)
    for D in DIMS:
        t=time.perf_counter();planes=D//16;X=encode(B,planes);flat=X.reshape(len(B),D).astype(np.float32);unit=flat/np.maximum(np.linalg.norm(flat,axis=-1,keepdims=True),1e-12);delta=time.perf_counter()-t
        q=[]
        for ids in T:
            y=bundle(X[ids],planes)
            q.extend(rotate(y,planes,j,inverse=True).ravel()for j in range(len(ids)))
        q=np.asarray(q,dtype=np.float32);q/=np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12);ok=[];t=time.perf_counter()
        for start in range(0,len(q),64):
            end=min(start+64,len(q));sc=q[start:end]@unit.T;own=sc[np.arange(end-start),targets[start:end]];higher=(sc>own[:,None]+1e-6).sum(-1);ties=(np.abs(sc-own[:,None])<=1e-6).sum(-1);ok.extend((higher==0)&(ties==1))
        elapsed=time.perf_counter()-t;mask=np.asarray(ok,dtype=bool).reshape(-1,8);full[D]=int(mask.all(-1).sum());per_position[D]=int(mask.sum());qualified=mask.all(-1)&(winner==0);winner[qualified]=D;timings[D]=dict(codebook=delta,full_readback=elapsed);del X,flat,unit,q
    # Fallback is still inference over exact weighted source counts, not
    # indexing the target token ID directly. Ambiguity explicitly retained.
    sparse_ok=0;sparse_total=0
    for k in np.flatnonzero(winner==0):
        ids=T[k];f=sparse_bundle(B[ids])
        for j,t in enumerate(ids):
            unbound=np.stack([np.roll(f[m],-int(shift(j)[m]))for m in range(8)]);score=sum(unbound[m,B[:,m,:]].sum(-1)for m in range(8));sparse_ok+=int(np.sum(score>=score[t])==1);sparse_total+=1
    return dict(seed=seed,source_pin=source,frame_pins=frame_pins,chunks=len(chunks),positions=len(targets),strict_full_chunks=full,strict_positions=per_position,selected_width_counts={str(D):int((winner==D).sum())for D in (0,*DIMS)},selected_width_per_frame=[list(map(int,w))for w in winner.reshape(-1,8)],total_cached_harmonic_float_bytes=int(winner.sum()*4),authoritative_ordered_sparse_bytes=int(T.size*40),fallback_positions=sparse_total,fallback_exact=sparse_ok,all_positions_exact=int((winner>0).sum()*8+sparse_ok),capture_seconds=capture,timings=timings)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in(434101,434111,434121):
        r=run(seed,args.assets);out.append(r);print(seed,r['selected_width_counts'],r['all_positions_exact'],r['positions'],r['total_cached_harmonic_float_bytes'],r['authoritative_ordered_sparse_bytes'],flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='write-time constituent fidelity of known observed ordered source memory; adaptive width, exact sparse fallback; no semantics or energy claims',panels=out),indent=2,sort_keys=True)+'\n')
