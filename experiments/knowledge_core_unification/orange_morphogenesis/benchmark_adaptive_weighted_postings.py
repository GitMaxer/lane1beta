"""M430 exact sparse palette weighted query and prepared batch performance."""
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
from .ordered_weighted_postings import scores as old,topk as oldtop
from .adaptive_weighted_postings import prepare,scores,topk,verify

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';vf(v,VOCAB_SHA);vf(m,MERGES_SHA);enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);theta=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates);source=hashlib.sha256(repr(theta).encode()).hexdigest();table,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=table.bins;n=len(B)
    seq=set()
    for src,sha in EXT.items():
        for role,l,x,y in pairs(assets/f'ud-{src}/en_{src}-ud-test.conllu',enc,sha):
            for z in(x,y):
                if 2<=len(z)<=8 and len(set(z))>1:seq.add(z)
    seq=sorted(seq);chosen=[seq[i]for i in rng.choice(len(seq),96,replace=False)];positions=[int(rng.integers(len(s)))for s in chosen]
    a=HarmonicSparsePostings(table,source_generation=source);pal=HarmonicAddressPalette(table,source_generation=source);blob,p,ad=pal.seal();b=HarmonicPalettePostings(pal,expected_archive=p,expected_address=ad,expected_source=source);ka=dict(expected_index=a.pin(),expected_source=source);kb=dict(expected_index=b.pin(),expected_source=source)
    times={k:[]for k in('prepare','old_flat','old_palette','new_flat','new_palette_sparse','new_palette_auto','new_palette_dense','old_flat_top','old_palette_top','new_flat_top','new_palette_top')};exact=0;top=0
    for s,j in zip(chosen,positions):
        frame=B[list(s)];t=time.perf_counter();q=prepare(frame,j);times['prepare'].append(time.perf_counter()-t)
        t=time.perf_counter();x=old(a,frame,j,**ka);times['old_flat'].append(time.perf_counter()-t);t=time.perf_counter();y=old(b,frame,j,**kb);times['old_palette'].append(time.perf_counter()-t);assert np.array_equal(x,y)
        for key,index,kw,strategy in [('new_flat',a,ka,'auto'),('new_palette_sparse',b,kb,'sparse'),('new_palette_auto',b,kb,'auto'),('new_palette_dense',b,kb,'dense')]:
            t=time.perf_counter();z=scores(index,q,**kw,strategy=strategy);times[key].append(time.perf_counter()-t);assert np.array_equal(x,z)
        exact+=n;t=time.perf_counter();r=oldtop(a,frame,j,16,**ka);times['old_flat_top'].append(time.perf_counter()-t);t=time.perf_counter();u=oldtop(b,frame,j,16,**kb);times['old_palette_top'].append(time.perf_counter()-t);assert r.token_ids==u.token_ids and r.scores==u.scores
        for key,index,kw in [('new_flat_top',a,ka),('new_palette_top',b,kb)]:
            t=time.perf_counter();z=topk(index,q,16,**kw);times[key].append(time.perf_counter()-t);assert r.token_ids==z.token_ids and r.scores==z.scores and verify(z,index,q,**kw)
        top+=16
    return dict(seed=seed,n=n,queries=len(chosen),exact_rows=exact,exact_topk=top,median_ms={k:float(np.median(v)*1e3)for k,v in times.items()},flat_bytes=a.bytes(),palette_bytes=b.bytes(),source_state_unchanged=theta==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in(430101,430111,430121):
        r=run(seed,args.assets);out.append(r);print(r,flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==3,scope='actual source full GPT2 vocabulary weighted position score, same query pins; warm CPU only',panels=out),indent=2,sort_keys=True)+'\n')
