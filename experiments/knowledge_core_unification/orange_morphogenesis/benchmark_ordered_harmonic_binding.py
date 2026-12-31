"""M428 real multi-piece corpus sequences, full native GPT2 vocabulary retrieval.
Fixed nested phase charts 64/128/256/512D versus equal-width signed random
position permutations, unordered bundle and exact sparse positional field.
Targets are not used in field construction except the actual source frame.
This tests constituent readout, not output generation or whole-Flat speed.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_multitoken_leaf_operator import pairs
from .benchmark_ordered_leaf_cross_corpus import EXT
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from .hmt_prefix_composer import HMTPrefixComposer
from .ordered_harmonic_binding import encode,rotate,shift,bundle,sparse_bundle

def rank(scores,targets,tol):
    own=scores[np.arange(len(scores)),targets];gt=(scores>own[:,None]+tol).sum(-1);tie=(np.abs(scores-own[:,None])<=tol).sum(-1)
    return dict(n=len(own),strict_top1=int(((gt==0)&(tie==1)).sum()),top1_including_ties=int((gt==0).sum()),top16=int((gt<16).sum()),ties=int((tie>1).sum()),mean_rank=float(np.mean(gt+1)),median_rank=float(np.median(gt+1)))
def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed)
    sequences=set()
    for src,sha in EXT.items():
        for role,l,x,y in pairs(assets/f'ud-{src}/en_{src}-ud-test.conllu',enc,sha):
            for z in (x,y):
                if 2<=len(z)<=8 and len(set(z))>1:sequences.add(z)
    seq=sorted(sequences);chosen=[seq[i]for i in rng.choice(len(seq),min(128,len(seq)),replace=False)];positions=[int(rng.integers(len(s)))for s in chosen];targets=np.array([s[j]for s,j in zip(chosen,positions)])
    t=time.perf_counter();table,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));capture_seconds=time.perf_counter()-t;B=table.bins
    sample=rng.choice(len(B),1024,replace=False);actual=enc.compile_harmonic_microzones(list(map(int,sample))).bins;assert np.array_equal(B[sample],actual)
    # Exact sparse positional count field. Integer ranking over all candidate
    # source addresses is an independent stronger (larger) comparator.
    sparse=[]
    for s,j in zip(chosen,positions):
        field=sparse_bundle(B[list(s)]);unbound=np.stack([np.roll(field[k],-int(shift(j)[k]))for k in range(8)]);score=sum(unbound[k,B[:,k,:]].sum(-1)for k in range(8));sparse.append(score)
    sparse_rank=rank(np.stack(sparse),targets,0);views=[]
    for planes in (4,8,16,32):
        D=16*planes;t=time.perf_counter();V=encode(B,planes);flat=V.reshape(len(B),D).astype(np.float32);unit=flat/np.maximum(np.linalg.norm(flat,axis=-1,keepdims=True),1e-12);encoding_seconds=time.perf_counter()-t
        perm=[rng.permutation(D)for _ in range(8)];sign=[rng.choice((-1.,1.),size=D)for _ in range(8)];phaseq=[];randomq=[];unorderedq=[];phase_separated=0;random_separated=0;unordered_separated=0;max_transport_error=0.
        for s,j in zip(chosen,positions):
            ids=list(s);X=V[ids];Y=bundle(X,planes);phaseq.append(rotate(Y,planes,j,inverse=True).ravel());unorderedq.append(X.sum(0).ravel());
            F=flat[ids];z=sum(F[k][perm[k]]*sign[k]for k in range(len(s)));q=np.empty(D);q[perm[j]]=z*sign[j];randomq.append(q)
            # Permute distinct real observed pieces, keeping multiset fixed.
            k=next(k for k in range(1,len(ids))if ids[k]!=ids[0]);sw=ids.copy();sw[0],sw[k]=sw[k],sw[0];phase_separated+=np.linalg.norm(Y-bundle(V[sw],planes))>1e-10;random_separated+=np.linalg.norm(z-sum(flat[sw][k][perm[k]]*sign[k]for k in range(len(s))))>1e-10;unordered_separated+=np.linalg.norm(X.sum(0)-V[sw].sum(0))>1e-10
            for k,tid in enumerate(ids):max_transport_error=max(max_transport_error,float(np.max(abs(rotate(V[tid],planes,k)-encode(h.shift_bins(B[tid],shift(k)),planes)))))
        def score(q):
            q=np.asarray(q,dtype=np.float32);q/=np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12);t=time.perf_counter();scores=q@unit.T;elapsed=time.perf_counter()-t;return dict(rank(scores,targets,1e-6),score_seconds=elapsed)
        views.append(dict(dim=D,encoding_seconds=encoding_seconds,coordinate_bytes=flat.nbytes,phase=score(phaseq),random_orthogonal=score(randomq),unordered=score(unorderedq),phase_separated=int(phase_separated),random_separated=int(random_separated),unordered_separated=int(unordered_separated),permutations=len(chosen),max_transport_error=max_transport_error))
    return dict(seed=seed,captured=len(B),capture_seconds=capture_seconds,exact_spotcheck=len(sample),sequence_lengths={str(k):sum(len(s)==k for s in chosen)for k in range(2,9)},sparse=sparse_rank,views=views)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (428101,428111,428121):
        r=run(seed,args.assets);out.append(r);print(seed,r['sparse'],[(q['dim'],q['phase']['strict_top1'],q['random_orthogonal']['strict_top1'],q['unordered']['strict_top1'])for q in r['views']],flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='actual multi-piece source sequences and full GPT2 vocabulary, nested positional harmonic bundle; actual source witness; no physical ticks or whole runtime speed',panels=out),indent=2,sort_keys=True)+'\n')
