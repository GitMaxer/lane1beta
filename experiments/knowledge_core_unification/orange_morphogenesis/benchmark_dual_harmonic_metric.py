"""M417: independent CAL-A/B, held morphology plus generic source ranks."""
from __future__ import annotations
import argparse,json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_hmt2_held_morphology import candidate_pairs,allocation,triples,fresh_vocab_rows,metrics,SHA,verify,VOCAB_SHA,MERGES_SHA,pin
from .retentive_harmonic_metric import plane_gap,source_rows,fit_metric
from .dual_harmonic_metric import qualify,apply

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed)
    rows={s:candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,s)for s in SHA};groups,ids=allocation(rows,seed)
    # CAL-A/B identity split before constructing same-role negatives.
    groups['gateA']={k:v[:len(v)//2]for k,v in groups['cal'].items()};groups['gateB']={k:v[len(v)//2:]for k,v in groups.pop('cal').items()}
    fresh=rng.choice(np.array(sorted(set(range(enc.vocab_size))-ids)),5120,replace=False);allids=sorted(ids|set(map(int,fresh)));lookup={x:i for i,x in enumerate(allids)}
    before=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    B=enc.compile_harmonic_microzones(allids,dtype=np.float64).bins
    assert before==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    used=set();panels={};counts={}
    for name in ('held','gateA','gateB','protected','fit'):panels[name],counts[name]=triples(groups[name],lookup,B,used)
    freshidx=[]
    for t in fresh:
        k=lookup[int(t)];key=B[k].tobytes()
        if key not in used:used.add(key);freshidx.append(k)
    for name,idx in zip(('fit','gateA','gateB','protected','held'),np.array_split(freshidx,5)):
        panels[name+'_vocab']=fresh_vocab_rows(B,idx,256 if name!='held'else 512,rng)
    F={};G={}
    for name,z in panels.items():
        x,y,q=(B[z[:,i]] for i in range(3));F[name]=plane_gap(x,y,q);G[name]=h.sparse_overlap(x,y).sum(-1)-h.sparse_overlap(x,q).sum(-1)
    def fitpanel(n):
        f=np.concatenate((F[n],F[n+'_vocab']));g=np.concatenate((G[n],G[n+'_vocab']));ok=g!=0
        return f[ok]*np.sign(g[ok,None])/(2*abs(g[ok,None]))
    proposal=fit_metric(fitpanel('fit'),fitpanel('gateA'),fitpanel('protected'));raw=np.asarray(proposal.candidate)
    def panel(n,w):
        f=F[n];g=G[n];return np.c_[f.sum(-1),f@w,np.sign(g)]
    def combined(n,w):return np.concatenate((panel(n,w),panel(n+'_vocab',w)))
    gate=qualify(combined('gateA',raw),combined('gateB',raw),combined('protected',raw))
    def compare(n,w,g):
        x=panel(n,w);o,r,s=x.T;pred=apply(g,o,r);audit=apply(g,o,r,allow_unqualified=True)
        return {k:dict(source=metrics(o*s,y*s,s!=0),lemma_l2=metrics(o,y,np.ones(len(o),bool)),changed_ties=int(((s==0)&(np.sign(o)!=np.sign(y))).sum()),overrides=int((np.sign(o)!=np.sign(y)).sum()))for k,y in [('admitted',pred),('candidate_gate',audit),('raw',r)]}
    controls=[]
    for i in range(32):
        w=rng.permutation(raw);g=qualify(combined('gateA',w),combined('gateB',w),combined('protected',w));controls.append(dict(status=g.status,held=compare('held',w,g),held_vocab=compare('held_vocab',w,g)))
    return dict(seed=seed,captured=len(B),split_counts=counts,raw_proposal=asdict(proposal),gate=asdict(gate),results={n:compare(n,raw,gate) for n in panels},random_same_spectrum=controls,source_state_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in range(417101,417221,10):
        r=run(seed,args.assets);out.append(r);print(seed,r['gate'],r['results']['held']['admitted'],r['results']['held_vocab']['admitted'],flush=True)
        args.out.write_text(json.dumps(dict(complete=len(out)==12,scope='real BPE, UD EWT split files and independently disjoint CAL A/B identities; fixed source geometry, no physical ticks',panels=out),indent=2,sort_keys=True)+'\n')
