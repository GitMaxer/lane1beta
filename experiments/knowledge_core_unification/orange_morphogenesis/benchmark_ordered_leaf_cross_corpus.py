"""M421 independent GUM/PUD corpus, excluding all eligible EWT identities.
EWT-only training, CAL and protected data. External corpus read only after
all candidate models are frozen. No external example selects a rule.
Only aggregate metrics and salted source witnesses are recorded.
"""
from __future__ import annotations
import argparse,json,collections,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_hmt2_held_morphology import candidate_pairs,allocation,SHA,verify,VOCAB_SHA,MERGES_SHA,pin
from .ordered_leaf_operator import OrderedLeafOperator,bind_predicted_leaves
EXT={'gum':'cd96a285e7339f401f4803dd0f4f61109c51692e3ef6f9186a1f977544080b69','pud':'c80584f2bc2b31d5bada78a1136f9feec7ac49e5e18898db02dea434b5b8f0aa'}

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);rows={s:candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,s)for s in SHA};groups,ids=allocation(rows,seed)
    known_lemma={l for rr in rows.values()for _,l,x,y in rr};known_id={i for rr in rows.values()for _,l,x,y in rr for i in (x,y)}
    before=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    ids=sorted(ids);lookup={x:i for i,x in enumerate(ids)};B=enc.compile_harmonic_microzones(ids).bins;leaves={i:tuple(enc.decompose_to_base_tokens(i))for i in ids};valid=lambda x:bool(x)and all(0<=i<enc.n_base for i in x)
    used_leaf=set();used_addr=set();panels={}
    for name in ('held','cal','protected','fit'):
        panels[name]={}
        for role,rr in groups[name].items():
            kept=[]
            for _,_,x,y in rr:
                u,v=leaves[x],leaves[y];p,q=B[lookup[x]].tobytes(),B[lookup[y]].tobytes()
                if not valid(u)or not valid(v)or u==v or u in used_leaf or v in used_leaf or p==q or p in used_addr or q in used_addr:continue
                used_leaf.update((u,v));used_addr.update((p,q));kept.append((u,v))
            panels[name][role]=kept
    models={}
    for role in sorted(set.intersection(*(set(g)for g in panels.values()))):
        fit,cal,prot=(tuple(panels[n][role])for n in ('fit','cal','protected'))
        if min(map(len,(fit,cal,prot)))<8:continue
        models[role]={'learned':OrderedLeafOperator(fit,cal,prot),'shuffle':OrderedLeafOperator(tuple((x,fit[j][1])for (x,y),j in zip(fit,rng.permutation(len(fit)))),cal,prot)}
    # No external data read above. Filter lexical IDs even against unused
    # EWT candidates; then filter exact leaf/address aliases from selected EWT.
    output={}
    for source,sha in EXT.items():
        rows=candidate_pairs(assets/f'ud-{source}/en_{source}-ud-test.conllu',enc,'test',expected_sha=sha)
        candidates=[(role,l,x,y)for role,l,x,y in rows if role in models and l not in known_lemma and x not in known_id and y not in known_id]
        eids=sorted({i for _,_,x,y in candidates for i in (x,y)});L={i:tuple(enc.decompose_to_base_tokens(i))for i in eids};table=enc.compile_harmonic_microzones(eids).bins;look={x:i for i,x in enumerate(eids)}
        uleaf=set(used_leaf);uaddr=set(used_addr);ulemma=set();uid=set();held=collections.defaultdict(list)
        for role,l,x,y in sorted(candidates,key=lambda row:hashlib.sha256(repr(row).encode()).digest()):
            u,v=L[x],L[y];p,q=table[look[x]].tobytes(),table[look[y]].tobytes()
            if l in ulemma or x in uid or y in uid or not valid(u)or not valid(v)or u==v or p==q or u in uleaf or v in uleaf or p in uaddr or q in uaddr:continue
            ulemma.add(l);uid.update((x,y));uleaf.update((u,v));uaddr.update((p,q));held[role].append((u,v,x,y))
        result={}
        for role,rr in held.items():
            mr={}
            for name,model in models[role].items():
                modes={}
                for raw in (False,True):
                    pred=[];target=[];old=[];witness=[];matches=0
                    for u,v,x,y in rr:
                        z=model.predict(u,audit_raw=raw)
                        if z is None:continue
                        pred.append(z);target.append(y);old.append(x);matches+=z==v;witness.append(hashlib.sha256(f'{source}:{role}:{x}:{y}'.encode()).hexdigest())
                    predicted=bind_predicted_leaves(enc,pred);obs=table[[look[t]for t in target]];base=table[[look[t]for t in old]];s=h.sparse_overlap(predicted,obs).sum(-1);b=h.sparse_overlap(base,obs).sum(-1)
                    modes['raw'if raw else 'admitted']=dict(coverage=len(pred),exact_leaves=matches,exact_addresses=int((s==40).sum()),gains=int((s>b).sum()),losses=int((s<b).sum()),overlap=int(s.sum()),identity_overlap=int(b.sum()),witness=witness,exact_witness=[w for w,q in zip(witness,s)if q==40])
                mr[name]=modes
            result[role]=dict(n=len(rr),results=mr)
        output[source]=dict(candidate_pairs=len(candidates),captured=len(eids),after_disjoint=sum(map(len,held.values())),roles=result)
    assert before==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    return dict(seed=seed,external=output,source_state_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in range(421101,421161,10):
        r=run(seed,args.assets);out.append(r);print(seed,{s:{'n':p['after_disjoint'],'admitted':sum(q['results']['learned']['admitted']['coverage'] for q in p['roles'].values()),'exact':sum(q['results']['learned']['admitted']['exact_addresses'] for q in p['roles'].values())}for s,p in r['external'].items()},flush=True)
        args.out.write_text(json.dumps(dict(complete=len(out)==6,scope='independent GUM/PUD corpus, all EWT eligible lexical IDs excluded, EWT-only qualification, no semantic generation',source_sha=EXT,panels=out),indent=2,sort_keys=True)+'\n')
