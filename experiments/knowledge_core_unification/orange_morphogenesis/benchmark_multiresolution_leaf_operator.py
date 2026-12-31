"""M424 A/B: full opaque byte merge geometry vs native base leaf geometry.
All training and independent qualification are EWT-only. GUM/PUD unseen
lexical IDs are held. No target ID is consulted to predict a new token.
"""
from __future__ import annotations
import argparse,json,collections,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from .benchmark_hmt2_held_morphology import candidate_pairs,allocation,SHA,verify,VOCAB_SHA,MERGES_SHA,pin
from .benchmark_ordered_leaf_cross_corpus import EXT
from .ordered_leaf_operator import OrderedLeafOperator,bind_predicted_leaves
from .opaque_byte_codec import build_codec
from .single_token_leaf_operator import SingleTokenLeafOperator

def run(seed,assets,domain_aware=False):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);codec=build_codec(enc);rows={s:candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,s)for s in SHA};groups,ids=allocation(rows,seed)
    known_lemma={l for rr in rows.values()for _,l,x,y in rr};known_id={i for rr in rows.values()for _,l,x,y in rr for i in (x,y)};ids=sorted(ids);lookup={x:i for i,x in enumerate(ids)}
    before=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    B=enc.compile_harmonic_microzones(ids).bins;coarse={x:tuple(enc.decompose_to_base_tokens(x))for x in ids};fine={x:codec.expand((x,))for x in ids}
    valid=lambda x:bool(x)and all(0<=i<enc.n_base for i in x);used_addr=set();used_coarse=set();used_fine=set();panels={};roundtrip=sum(codec.collapse(fine[x])==(x,)for x in ids)
    for name in ('held','cal','protected','fit'):
        panels[name]={}
        for role,rr in groups[name].items():
            kept=[]
            for _,_,x,y in rr:
                u,v=coarse[x],coarse[y];a,b=fine[x],fine[y];p,q=B[lookup[x]].tobytes(),B[lookup[y]].tobytes()
                if not valid(u)or not valid(v)or u==v or u in used_coarse or v in used_coarse or a==b or a in used_fine or b in used_fine or p==q or p in used_addr or q in used_addr or codec.collapse(a)!=(x,)or codec.collapse(b)!=(y,):continue
                used_coarse.update((u,v));used_fine.update((a,b));used_addr.update((p,q));kept.append((u,v,a,b))
            panels[name][role]=kept
    models={}
    for role in sorted(set.intersection(*(set(g)for g in panels.values()))):
        splits=[panels[n][role]for n in ('fit','cal','protected')]
        if min(map(len,splits))<8:continue
        c=[tuple((u,v)for u,v,_,_ in rr)for rr in splits];f=[tuple((a,b)for _,_,a,b in rr)for rr in splits]
        models[role]={'coarse':OrderedLeafOperator(*c),'fine':OrderedLeafOperator(*f),'shuffle_fine':OrderedLeafOperator(tuple((x,f[0][j][1])for (x,y),j in zip(f[0],rng.permutation(len(f[0])))),f[1],f[2])}
        if domain_aware:models[role]['domain_fine']=SingleTokenLeafOperator(codec,*f)
    out={}
    for source,sha in EXT.items():
        rr=candidate_pairs(assets/f'ud-{source}/en_{source}-ud-test.conllu',enc,'test',expected_sha=sha);candidates=[(role,l,x,y)for role,l,x,y in rr if role in models and l not in known_lemma and x not in known_id and y not in known_id]
        eids=sorted({i for _,_,x,y in candidates for i in (x,y)});L={i:tuple(enc.decompose_to_base_tokens(i))for i in eids};Q={i:codec.expand((i,))for i in eids};table=enc.compile_harmonic_microzones(eids).bins;look={x:i for i,x in enumerate(eids)}
        uc=set(used_coarse);uf=set(used_fine);ua=set(used_addr);ul=set();uid=set();held=collections.defaultdict(list)
        for role,l,x,y in sorted(candidates,key=lambda row:hashlib.sha256(repr(row).encode()).digest()):
            u,v=L[x],L[y];a,b=Q[x],Q[y];p,q=table[look[x]].tobytes(),table[look[y]].tobytes()
            if l in ul or x in uid or y in uid or not valid(u)or not valid(v)or u==v or p==q or u in uc or v in uc or a==b or a in uf or b in uf or p in ua or q in ua or codec.collapse(a)!=(x,)or codec.collapse(b)!=(y,):continue
            ul.add(l);uid.update((x,y));uc.update((u,v));uf.update((a,b));ua.update((p,q));held[role].append((u,v,a,b,x,y))
        result={}
        for role,heldrows in held.items():
            mr={}
            for mode,model in models[role].items():
                mm={}
                for raw in (False,True):
                    predicted=[];target=[];old=[];witness=[];proposed=0;multi=0;exact_token=0
                    for u,v,a,b,x,y in heldrows:
                        modefine=mode!='coarse';z=model.predict(a if modefine else u,audit_raw=raw)
                        if z is None:continue
                        proposed+=1
                        if modefine:
                            tok=codec.collapse(z)
                            if len(tok)!=1:multi+=1;continue
                            exact_token+=tok==(y,);pred=tuple(enc.decompose_to_base_tokens(tok[0]))
                            if not valid(pred):multi+=1;continue
                        else:pred=z
                        predicted.append(pred);target.append(y);old.append(x);witness.append(hashlib.sha256(f'{source}:{role}:{x}:{y}'.encode()).hexdigest())
                    P=bind_predicted_leaves(enc,predicted);Y=table[[look[t]for t in target]];B0=table[[look[t]for t in old]];s=h.sparse_overlap(P,Y).sum(-1);base=h.sparse_overlap(B0,Y).sum(-1)
                    mm['raw'if raw else 'admitted']=dict(proposed=proposed,rejected_multitoken=multi,coverage=len(predicted),exact_token=exact_token if mode!='coarse'else None,exact_addresses=int((s==40).sum()),gains=int((s>base).sum()),losses=int((s<base).sum()),overlap=int(s.sum()),identity_overlap=int(base.sum()),witness=witness,exact_witness=[w for w,q in zip(witness,s)if q==40])
                mr[mode]=mm
            result[role]=dict(n=len(heldrows),results=mr)
        out[source]=dict(n=sum(map(len,held.values())),roles=result)
    assert before==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    return dict(seed=seed,codec_pin=codec.pin,source_roundtrip=roundtrip,source_ids=len(ids),external=out,source_state_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--domain-aware',action='store_true');args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (range(426101,426161,10) if args.domain_aware else range(424101,424161,10)):
        r=run(seed,args.assets,args.domain_aware);out.append(r);print(seed,{s:{m:(sum(q['results'][m]['admitted']['coverage']for q in p['roles'].values()),sum(q['results'][m]['admitted']['exact_addresses']for q in p['roles'].values()))for m in (('coarse','fine','shuffle_fine','domain_fine') if args.domain_aware else ('coarse','fine','shuffle_fine'))}for s,p in r['external'].items()},flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==6,scope='same source partitions, independent external GUM/PUD, full 50k BPE ranked merge byte edits vs base cutoff',source_sha=EXT,domain_aware=args.domain_aware,panels=out),indent=2,sort_keys=True)+'\n')
