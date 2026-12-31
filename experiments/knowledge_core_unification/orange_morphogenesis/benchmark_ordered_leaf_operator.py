"""M420 actual source-leaf edits; held target token opened only for evaluation."""
from __future__ import annotations
import argparse,json,collections
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_hmt2_held_morphology import candidate_pairs,allocation,SHA,verify,VOCAB_SHA,MERGES_SHA,pin
from .ordered_leaf_operator import OrderedLeafOperator,bind_predicted_leaves

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);rows={s:candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,s)for s in SHA};groups,ids=allocation(rows,seed)
    ids=sorted(ids);lookup={x:i for i,x in enumerate(ids)};before=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    B=enc.compile_harmonic_microzones(ids).bins;leaves={i:tuple(enc.decompose_to_base_tokens(i))for i in ids};valid=lambda x:bool(x)and all(0<=i<enc.n_base for i in x)
    used_leaf=set();used_addr=set();panels={};drops=collections.Counter()
    for name in ('held','cal','protected','fit'):
        panels[name]={}
        for role,rr in groups[name].items():
            kept=[]
            for _,_,x,y in rr:
                u,v=leaves[x],leaves[y];p,q=B[lookup[x]].tobytes(),B[lookup[y]].tobytes()
                if not valid(u)or not valid(v):drops['fallback']+=1;continue
                if u==v or u in used_leaf or v in used_leaf or p==q or p in used_addr or q in used_addr:drops['alias']+=1;continue
                used_leaf.update((u,v));used_addr.update((p,q));kept.append((u,v,x,y))
            panels[name][role]=kept
    out=[]
    for role in sorted(set.intersection(*(set(g)for g in panels.values()))):
        data={n:g[role]for n,g in panels.items()};counts={n:len(r)for n,r in data.items()}
        fit,cal,prot=(tuple((x,y)for x,y,_,_ in data[n])for n in ('fit','cal','protected'));held=data['held']
        if min(map(len,(fit,cal,prot,held)))<8:out.append(dict(role=role,status='insufficient',counts=counts));continue
        # All policies are learned with opaque observed role and leaf witnesses.
        models={'learned':OrderedLeafOperator(fit,cal,prot),'shuffle':OrderedLeafOperator(tuple((x,fit[j][1])for (x,y),j in zip(fit,rng.permutation(len(fit)))),cal,prot)}
        results={}
        for model_name,model in models.items():
            modes={}
            for raw in (False,True):
                pred=[];target=[];old=[];matches=0;rule_used=collections.Counter()
                for x,y,i,j in held:
                    p=model.predict(x,audit_raw=raw)
                    if p is None:continue
                    matches+=p==y;pred.append(p);target.append(j);old.append(i);rule_used[model.select(x)]+=1
                predB=bind_predicted_leaves(enc,pred);obs=B[[lookup[t]for t in target]];base=B[[lookup[t]for t in old]]
                rank=h.sparse_overlap(predB,obs).sum(-1);baseline=h.sparse_overlap(base,obs).sum(-1)
                modes['raw'if raw else 'admitted']=dict(coverage=len(pred),exact_leaves=matches,exact_addresses=int((rank==40).sum()),overlap=int(rank.sum()),identity_overlap=int(baseline.sum()),gains=int((rank>baseline).sum()),losses=int((rank<baseline).sum()),rules_used=len(rule_used))
            results[model_name]=dict(status_counts=dict(collections.Counter(v.status for v in model.status.values())),modes=modes)
        out.append(dict(role=role,status='evaluated',counts=counts,results=results))
    assert before==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    return dict(seed=seed,captured=len(B),dropped=dict(drops),roles=out,source_state_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in range(420101,420221,10):
        r=run(seed,args.assets);out.append(r);print(seed,[(x['role'],x['results']['learned'])for x in r['roles']if x['status']=='evaluated'],flush=True)
        args.out.write_text(json.dumps(dict(complete=len(out)==12,scope='actual opaque ordered native BPE leaves, real morphology data, source identity/address disjoint, predicted leaf bind without target token id; no physical ticks',panels=out),indent=2,sort_keys=True)+'\n')
