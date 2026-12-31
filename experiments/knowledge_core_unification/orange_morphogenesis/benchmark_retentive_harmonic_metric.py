"""M415 independent seeds, real held source ranking and lemma transfer."""
from __future__ import annotations
import argparse,json, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_hmt2_held_morphology import candidate_pairs,allocation,triples,fresh_vocab_rows,metrics,SHA,verify,VOCAB_SHA,MERGES_SHA,pin
from .retentive_harmonic_metric import plane_gap,source_rows,fit_metric

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed)
    rows={s:candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,s) for s in SHA};groups,ids=allocation(rows,seed)
    fresh=rng.choice(np.array(sorted(set(range(enc.vocab_size))-ids)),4096,replace=False);allids=sorted(ids|set(map(int,fresh)));lookup={x:i for i,x in enumerate(allids)}
    before=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    B=enc.compile_harmonic_microzones(allids,dtype=np.float64).bins
    assert before==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    used=set();panels={};counts={}
    for name in ('held','cal','protected','fit'):panels[name],counts[name]=triples(groups[name],lookup,B,used)
    freshidx=[]
    for t in fresh:
        k=lookup[int(t)];key=B[k].tobytes()
        if key not in used:used.add(key);freshidx.append(k)
    # Four source-disjoint vocabulary pools: fit/cal/protected/held. Each
    # uses label-free exact sparse overlap, never lemma truth.
    for name,idx in zip(('fit','cal','protected','held'),np.array_split(freshidx,4)):
        panels[name+'_vocab']=fresh_vocab_rows(B,idx,256 if name!='held'else 512,rng)
    def sources(name):
        x,y,z=(B[panels[name][:,i]] for i in range(3));return source_rows(x,y,z)
    # Fit source margins from morphology and independent generic source rows.
    f,c,p=(np.concatenate((sources(n),sources(n+'_vocab')),axis=0) for n in ('fit','cal','protected'))
    t=time.perf_counter();proposal=fit_metric(f,c,p);elapsed=time.perf_counter()-t
    raw=np.array(proposal.candidate);selected=np.array(proposal.weights)
    def eval_rows(name,w):
        x,y,z=(B[panels[name][:,i]] for i in range(3));gap=h.sparse_overlap(x,y).sum(-1)-h.sparse_overlap(x,z).sum(-1);A=plane_gap(x,y,z);o=A.sum(-1);n=A@w
        return dict(source=metrics(o*np.sign(gap),n*np.sign(gap),gap!=0),lemma_l2=metrics(o,n,np.ones(len(o),bool)),sparse_win=int((gap>0).sum()),ties=int((gap==0).sum()),n=len(o))
    controls=[]
    for i in range(32):
        w=rng.permutation(raw);controls.append({n:eval_rows(n,w) for n in ('held','held_vocab')})
    return dict(seed=seed,captured=len(B),split_counts=counts,proposal=asdict(proposal),fit_seconds=elapsed,source_unchanged=True,admitted={n:eval_rows(n,selected)for n in panels},raw={n:eval_rows(n,raw)for n in panels},random_same_coefficient_spectrum=controls)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (415101,415111,415121,415131,415141,415151):
        r=run(seed,args.assets);out.append(r);print(seed,r['proposal']['status'],{k:r['proposal'][k] for k in ('fit_gain','cal_gain','fit_lost','cal_lost','protected_lost')},r['raw']['held'],r['raw']['held_vocab'],flush=True)
        args.out.write_text(json.dumps(dict(complete=len(out)==6,scope='real BPE source rows; fixed 64D geometry with detached metric, no physiology/spikes; independent split identities but one corpus',panels=out),indent=2,sort_keys=True)+'\n')
