"""M433 equal-total-budget hierarchical position binding on real document windows.
Query position is provided (not inferred). Segmentation reduces collision
load without increasing total per-frame logical floats. Full native GPT2
vocabulary competition; no native speech or semantic claim.
"""
from __future__ import annotations
import argparse,json,collections,time,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app import tokenizer
from .benchmark_ordered_leaf_cross_corpus import EXT
from .benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from .hmt_prefix_composer import HMTPrefixComposer
from .ordered_harmonic_binding import encode,bundle,rotate
from .benchmark_ordered_harmonic_binding import rank

def documents(enc,assets):
    out=[];cache={}
    for src,sha in EXT.items():
        path=assets/f'ud-{src}/en_{src}-ud-test.conllu';verify(path,sha);docs=[];cur=[]
        for line in path.read_text().splitlines():
            if line.startswith('# newdoc'):
                if cur:docs.append(tuple(cur));cur=[]
            elif line.startswith('# text = '):
                for p in tokenizer._GPT2_PAT.findall(line[9:]):cur.extend(tokenizer._bpe_encode_piece(p,enc.vocab,enc.bpe_ranks,cache))
        if cur:docs.append(tuple(cur))
        out.extend((src,i,z)for i,z in enumerate(docs)if len(z)>=64)
    return out

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);docs=documents(enc,assets);assert len(docs)>=12
    table,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=table.bins;views={}
    for D in (64,128,256,512):
        X=encode(B,D//16);flat=X.reshape(len(B),D).astype(np.float32);unit=flat/np.maximum(np.linalg.norm(flat,axis=-1,keepdims=True),1e-12);views[D]=(X,flat,unit)
    result=[]
    for L in (16,32,64):
        cases=[]
        # Fixed source documents, at most one window per doc at each length;
        # selected independently of retrieval accuracy.
        for i in rng.choice(len(docs),min(32,len(docs)),replace=False):
            src,doc,z=docs[i];start=int(rng.integers(len(z)-L+1));seq=z[start:start+L];pos=int(rng.integers(L));cases.append((src,doc,seq,pos))
        targets=np.array([seq[pos]for _,_,seq,pos in cases])
        for total,C in [(128,1),(128,2),(256,1),(256,2),(256,4),(512,1),(512,2),(512,4),(512,8)]:
            D=total//C;planes=D//16;X,flat,unit=views[D];chunk=L//C;assert L%C==0;perm=[rng.permutation(D)for _ in range(chunk)];sign=[rng.choice((-1.,1.),size=D)for _ in range(chunk)];phaseq=[];randomq=[]
            for src,doc,seq,pos in cases:
                k=pos//chunk;local=pos%chunk;items=list(seq[k*chunk:(k+1)*chunk]);xx=X[items];z=bundle(xx,planes);phaseq.append(rotate(z,planes,local,inverse=True).ravel());F=flat[items];z=sum(F[j][perm[j]]*sign[j]for j in range(len(items)));q=np.empty(D);q[perm[local]]=z*sign[local];randomq.append(q)
            def score(v):
                q=np.asarray(v,dtype=np.float32);q/=np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12);t=time.perf_counter();s=q@unit.T;elapsed=time.perf_counter()-t;return dict(rank(s,targets,1e-6),score_seconds=elapsed)
            result.append(dict(window=L,logical_floats_total=total,chunks=C,chunk_dim=D,chunk_tokens=chunk,query_count=len(cases),phase=score(phaseq),random_orthogonal=score(randomq),metadata_chunk_boundaries=C*2))
    return dict(seed=seed,documents=len(docs),source_vocab=len(B),results=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in(433101,433111,433121):
        r=run(seed,args.assets);out.append(r);print(seed,[(v['window'],v['logical_floats_total'],v['chunks'],v['phase']['strict_top1'],v['random_orthogonal']['strict_top1'])for v in r['results']],flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='actual real document BPE windows 16/32/64, equal total float budget, position supplied, full vocabulary; no native speech/energy claim',panels=out),indent=2,sort_keys=True)+'\n')
