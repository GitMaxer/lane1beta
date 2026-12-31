"""M425: no role ID to model; observed context demonstrations infer operator.
Catalog acquired from pooled EWT pairs with roles removed; EWT test gives
previously unseen demonstration source pairs for episodes. External GUM/PUD
query excludes all EWT eligible lexical IDs. Role only organizes benchmark
contexts, never inputs to rule learning or prediction. Mixed context is a
negative/ambiguous control. No native speech semantics claimed.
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
from .opaque_byte_codec import build_codec
from .anonymous_edit_catalog import AnonymousEditCatalog

def H(x):return hashlib.sha256(x.encode()).hexdigest()
def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);codec=build_codec(enc);rows={s:candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,s)for s in SHA};groups,ids=allocation(rows,seed)
    known_lemma={l for rr in rows.values()for _,l,x,y in rr};known_id={i for rr in rows.values()for _,l,x,y in rr for i in (x,y)};ids=sorted(ids);lookup={x:i for i,x in enumerate(ids)}
    before=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    B=enc.compile_harmonic_microzones(ids).bins;L={x:codec.expand((x,))for x in ids};used=set();used_addr=set();panels={}
    for name in ('held','cal','protected','fit'):
        panels[name]={}
        for role,rr in groups[name].items():
            kept=[]
            for _,_,x,y in rr:
                u,v=L[x],L[y];p,q=B[lookup[x]].tobytes(),B[lookup[y]].tobytes()
                if u==v or u in used or v in used or p==q or p in used_addr or q in used_addr or codec.collapse(u)!=(x,)or codec.collapse(v)!=(y,):continue
                used.update((u,v));used_addr.update((p,q));kept.append((u,v))
            panels[name][role]=kept
    fit,cal,prot=(tuple(row for rr in panels[n].values()for row in rr)for n in ('fit','cal','protected'));catalog=AnonymousEditCatalog(fit,cal,prot)
    # Fixed independent episode draw; no query outcome used to choose demos.
    episodes={}
    for role,rr in panels['held'].items():
        other=[row for r,z in panels['held'].items()if r!=role for row in z]
        if len(rr)<3 or not other:continue
        es=[]
        for i in range(6):
            a,b,c=(rr[j]for j in rng.choice(len(rr),3,replace=False));bad=other[int(rng.integers(len(other)))];es.append({'one':catalog.bind([a]),'two':catalog.bind([a,b]),'three':catalog.bind([a,b,c]),'mixed':catalog.bind([a,bad]),'no_demo':catalog.bind([])})
        episodes[role]=es
    out={};predicted_cache={}
    for source,sha in EXT.items():
        rr=candidate_pairs(assets/f'ud-{source}/en_{source}-ud-test.conllu',enc,'test',expected_sha=sha);candidates=[(role,l,x,y)for role,l,x,y in rr if role in episodes and l not in known_lemma and x not in known_id and y not in known_id]
        eids=sorted({i for _,_,x,y in candidates for i in (x,y)});Q={i:codec.expand((i,))for i in eids};table=enc.compile_harmonic_microzones(eids).bins;look={x:i for i,x in enumerate(eids)};uf=set(used);ua=set(used_addr);ul=set();uid=set();held=collections.defaultdict(list)
        for role,l,x,y in sorted(candidates,key=lambda row:H(repr(row))):
            a,b=Q[x],Q[y];p,q=table[look[x]].tobytes(),table[look[y]].tobytes()
            if l in ul or x in uid or y in uid or a==b or a in uf or b in uf or p==q or p in ua or q in ua or codec.collapse(a)!=(x,)or codec.collapse(b)!=(y,):continue
            ul.add(l);uid.update((x,y));uf.update((a,b));ua.update((p,q));held[role].append((a,x,y))
        result={}
        for role,query in held.items():
            modes={}
            for mode in ('one','two','three','mixed','no_demo'):
                total=0;coverage=0;exact=0;correct_token=0;ambiguous=0;invalid=0;gain=0;loss=0;exact_ids=set();pred_ids=set()
                for ep in episodes[role]:
                    for a,x,y in query:
                        total+=1;r=ep[mode].predict(a)
                        if r.output is None:ambiguous+=r.status=='ambiguous';continue
                        pred=codec.collapse(r.output)
                        if len(pred)!=1:invalid+=1;continue
                        t=pred[0];coverage+=1;correct_token+=t==y;w=H(f'{source}:{role}:{x}:{y}');pred_ids.add(w)
                        if t not in predicted_cache:predicted_cache[t]=h._canonical_bins(enc._token_bins(t).detach().cpu().numpy())
                        s=int(h.sparse_overlap(predicted_cache[t],table[look[y]]).sum());base=int(h.sparse_overlap(table[look[x]],table[look[y]]).sum());exact+=s==40;gain+=s>base;loss+=s<base
                        if s==40:exact_ids.add(w)
                modes[mode]=dict(n=total,coverage=coverage,exact_addresses=exact,exact_tokens=correct_token,ambiguous=ambiguous,rejected_multitoken=invalid,gains=gain,losses=loss,witness=sorted(pred_ids),exact_witness=sorted(exact_ids))
            result[role]=dict(unique_queries=len(query),modes=modes)
        out[source]=dict(unique_queries=sum(len(q)for q in held.values()),roles=result)
    assert before==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    return dict(seed=seed,catalog_rules=len(catalog.rules),source_state_unchanged=True,external=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in range(425101,425161,10):
        r=run(seed,args.assets);out.append(r);print(seed,r['catalog_rules'],{s:{m:(sum(q['modes'][m]['coverage']for q in v['roles'].values()),sum(q['modes'][m]['exact_addresses']for q in v['roles'].values()))for m in ('one','two','three','mixed','no_demo')}for s,v in r['external'].items()},flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==6,scope='anonymous operator catalog, source-only examples grouped offline by role, no role ID to predictor; independent external unseen roots; repeated episodes',panels=out),indent=2,sort_keys=True)+'\n')
