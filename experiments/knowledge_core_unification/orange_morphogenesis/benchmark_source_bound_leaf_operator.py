"""M422 real source qualification, selective revocation and unchanged role.
Source annotations are not shared: record aggregate counts and owner pins.
"""
from __future__ import annotations
import argparse,json,hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_hmt2_held_morphology import candidate_pairs,allocation,SHA,verify,VOCAB_SHA,MERGES_SHA,pin
from .source_bound_leaf_operator import LeafObservation,SourceBoundLeafOperator
from .ordered_leaf_operator import bind_predicted_leaves

def H(s):return hashlib.sha256(s.encode()).hexdigest()
def run(seed,assets):
    v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);rows={s:candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,s)for s in SHA};groups,ids=allocation(rows,seed)
    ids=sorted(ids);lookup={x:i for i,x in enumerate(ids)};B=enc.compile_harmonic_microzones(ids).bins;L={i:tuple(enc.decompose_to_base_tokens(i))for i in ids};valid=lambda x:bool(x)and all(0<=i<enc.n_base for i in x)
    used_leaf=set();used_addr=set();obs=[];held=[]
    for name in ('held','cal','protected','fit'):
        for role,rr in groups[name].items():
            for _,lemma,x,y in rr:
                u,v=L[x],L[y];p,q=B[lookup[x]].tobytes(),B[lookup[y]].tobytes()
                if not valid(u)or not valid(v)or u==v or u in used_leaf or v in used_leaf or p==q or p in used_addr or q in used_addr:continue
                used_leaf.update((u,v));used_addr.update((p,q))
                if name=='held':held.append((role,u,v,x,y));continue
                source='ewt:'+H(f'{name}:{role}:{lemma}:{x}:{y}');group='lemma:'+H(lemma);srcsha=SHA['dev'if name=='cal'else'train'];obs.append(LeafObservation(source,group,srcsha,role,name,u,v))
    owner=SourceBoundLeafOperator(obs);roles={r.role for r in obs};receipts=[]
    for role,u,v,x,y in held:
        if role not in roles:continue
        r=owner.receipt(role,u,expected_owner=owner.owner,expected_generation=owner.generation(role))
        if r is not None:assert owner.verify(r,u,expected_owner=owner.owner);receipts.append((r,u,v,x,y))
    # Receipt execution uses predicted leaves, no target IDs until evaluation.
    P=bind_predicted_leaves(enc,[r.output for r,*_ in receipts]);Y=B[[lookup[y]for _,_,_,_,y in receipts]];exact=int((h.sparse_overlap(P,Y).sum(-1)==40).sum())
    if not receipts:return dict(seed=seed,held=len(held),qualified=0,exact=0,withdrawn=False)
    target=max(roles,key=lambda z:(sum(r.role==z for r,*_ in receipts),z));chosen=next(r for r,*_ in receipts if r.role==target);rule=chosen.rule
    source=next(r for r in obs if r.role==target and r.split=='cal'and rule.apply(r.before)==r.after)
    failed_alias=False
    try:SourceBoundLeafOperator(obs+[replace(source,source=source.source+'-alias',group=source.group+'-alias')])
    except ValueError:failed_alias=True
    freshgen=owner.withdraw(source.source,expected_owner=owner.owner,expected_source_pin=source.pin,expected_generation=chosen.generation)
    stale=0;unrelated=0;fresh=[]
    for r,u,v,x,y in receipts:
        if r.role==target:
            assert not owner.verify(r,u,expected_owner=owner.owner);stale+=1
            new=owner.receipt(target,u,expected_owner=owner.owner,expected_generation=freshgen)
            if new is not None:assert owner.verify(new,u,expected_owner=owner.owner);fresh.append((new,u,v,x,y))
        else:
            assert owner.verify(r,u,expected_owner=owner.owner);assert owner.receipt(r.role,u,expected_owner=owner.owner,expected_generation=r.generation)==r;unrelated+=1
    fP=bind_predicted_leaves(enc,[r.output for r,*_ in fresh]);fY=B[[lookup[y]for _,_,_,_,y in fresh]];fexact=int((h.sparse_overlap(fP,fY).sum(-1)==40).sum())
    return dict(seed=seed,owner=owner.owner,held=len(held),qualified=len(receipts),exact=exact,withdrawn=True,role=target,alias_refused=failed_alias,stale_rejected=stale,unrelated_exact=unrelated,fresh=len(fresh),fresh_exact=fexact,new_generation=freshgen)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in range(422101,422221,10):
        r=run(seed,args.assets);out.append(r);print(seed,r,flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==12,scope='actual EWT source and BPE; source alias refusal, role-specific withdrawal with exact current proof; no native execution',panels=out),indent=2,sort_keys=True)+'\n')
