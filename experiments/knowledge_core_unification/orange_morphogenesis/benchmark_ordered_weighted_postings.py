"""M429 full GPT2 weighted exact positional retrieval, warm score/top-k.
Compare direct dense source gather, flat weighted M407 postings and compact
M411 dictionary gather; no whole runtime or semantic claim.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hmt_native_morphology import verify as vf,VOCAB_SHA,MERGES_SHA,pin
from .benchmark_multitoken_leaf_operator import pairs
from .benchmark_ordered_leaf_cross_corpus import EXT
from .hmt_prefix_composer import HMTPrefixComposer
from .harmonic_address_palette import HarmonicAddressPalette
from .harmonic_sparse_postings import HarmonicSparsePostings
from .harmonic_palette_postings import HarmonicPalettePostings
from .ordered_weighted_postings import count_field,scores,topk,verify

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';vf(v,VOCAB_SHA);vf(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed)
    theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates);source=hashlib.sha256(repr(theta).encode()).hexdigest();table,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=table.bins;n=len(B)
    seq=set()
    for src,sha in EXT.items():
        for role,l,x,y in pairs(assets/f'ud-{src}/en_{src}-ud-test.conllu',enc,sha):
            for z in (x,y):
                if 2<=len(z)<=8 and len(set(z))>1:seq.add(z)
    seq=sorted(seq);chosen=[seq[i]for i in rng.choice(len(seq),96,replace=False)];positions=[int(rng.integers(len(s)))for s in chosen]
    t=time.perf_counter();a=HarmonicSparsePostings(table,source_generation=source);flat_build=time.perf_counter()-t
    t=time.perf_counter();archive=HarmonicAddressPalette(table,source_generation=source);blob,p,addr=archive.seal();cold=HarmonicAddressPalette.restore(blob,expected_archive=p,expected_address=addr,expected_source=source);archive_seconds=time.perf_counter()-t
    t=time.perf_counter();b=HarmonicPalettePostings(cold,expected_archive=p,expected_address=addr,expected_source=source);palette_build=time.perf_counter()-t
    ka=dict(expected_index=a.pin(),expected_source=source);kb=dict(expected_index=b.pin(),expected_source=source);times={k:[]for k in ('direct','flat','palette','flat_top16','palette_top16')};exact=0;top=0;target_rank=0
    for s,j in zip(chosen,positions):
        frame=B[list(s)];t=time.perf_counter();z,q=count_field(frame,j);direct=sum(q[m,B[:,m,:]].sum(-1,dtype=np.uint16)for m in range(8));times['direct'].append(time.perf_counter()-t)
        t=time.perf_counter();x=scores(a,frame,j,**ka);times['flat'].append(time.perf_counter()-t);t=time.perf_counter();y=scores(b,frame,j,**kb);times['palette'].append(time.perf_counter()-t);assert np.array_equal(x,direct)and np.array_equal(y,direct);exact+=n
        t=time.perf_counter();r=topk(a,frame,j,16,**ka);times['flat_top16'].append(time.perf_counter()-t);t=time.perf_counter();u=topk(b,frame,j,16,**kb);times['palette_top16'].append(time.perf_counter()-t);assert r.token_ids==u.token_ids and r.scores==u.scores and verify(u,b,frame,**kb);top+=16;target_rank+=r.token_ids[0]==s[j]
    assert theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates)
    return dict(seed=seed,n=n,queries=len(chosen),exact_rows=exact,exact_topk=top,strict_target_top1=target_rank,flat_index_bytes=a.bytes(),palette_index_bytes=b.bytes(),flat_build=flat_build,palette_build=palette_build,archive_build_and_restore=archive_seconds,archive_bytes=len(blob),median_ms={k:float(np.median(v)*1e3)for k,v in times.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (429101,429111,429121):
        r=run(seed,args.assets);out.append(r);print(r,flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='actual ordered real corpus BPE sequences, exact weighted source retrieval over full vocabulary; warm CPU component only',panels=out),indent=2,sort_keys=True)+'\n')
