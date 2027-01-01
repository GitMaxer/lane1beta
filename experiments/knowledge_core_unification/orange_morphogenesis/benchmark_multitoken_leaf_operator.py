"""M427 broad real morphology; predicted piece sequence, not single-token filter.
Train EWT source pairs (including multi-piece forms); lexical group and
whole token sequence disjoint; individual base pieces may be shared on
purpose. External GUM/PUD new whole forms, no test output enters prediction.
Actual ordered native sparse address frames are compared, and exact token
sequence reported separately. Role is supplied to known-role model; for
anonymous catalog only one/two observations supplied, labels hidden.
"""
from __future__ import annotations
import argparse,json,collections,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from ziwago.app import tokenizer
from .benchmark_hmt2_held_morphology import SHA,verify,VOCAB_SHA,MERGES_SHA,pin
from .benchmark_ordered_leaf_cross_corpus import EXT
from .opaque_byte_codec import build_codec
from .ordered_leaf_operator import OrderedLeafOperator
from .anonymous_edit_catalog import AnonymousEditCatalog

def H(x):return hashlib.sha256(repr(x).encode()).hexdigest()
def pairs(path,enc,expected):
    verify(path,expected);out={}
    for line in path.read_text().splitlines():
        if line.startswith('#'):continue
        r=line.split('\t')
        if len(r)!=10 or not r[0].isdigit():continue
        w,l,u,f=r[1].lower(),r[2].lower(),r[3],set(r[5].split('|'))
        if w==l or not(w.isascii()and l.isascii()and w.isalpha()and l.isalpha()):continue
        role=('plural'if u=='NOUN'and 'Number=Plur'in f else 'past'if u=='VERB'and 'Tense=Past'in f and 'VerbForm=Fin'in f else 'gerund'if u=='VERB'and('VerbForm=Ger'in f or 'VerbForm=Part'in f and w.endswith('ing'))else 'comparative'if u=='ADJ'and 'Degree=Cmp'in f else None)
        if role is None:continue
        x=tuple(tokenizer._bpe_encode_piece(' '+l,enc.vocab,enc.bpe_ranks,{}));y=tuple(tokenizer._bpe_encode_piece(' '+w,enc.vocab,enc.bpe_ranks,{}))
        if 1<=len(x)<=8 and 1<=len(y)<=8 and x!=y:out.setdefault((role,l),set()).add((x,y))
    return [(role,l,*min(p))for(role,l),p in out.items()]

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);codec=build_codec(enc);rows={s:pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,SHA[s])for s in SHA}
    known_lemma={l for rr in rows.values()for _,l,x,y in rr};known_seq={i for rr in rows.values()for _,l,x,y in rr for i in(x,y)}
    before=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    ul=set();us=set();ub=set();panels={};addr_cache={}
    def addr(seq):
        if seq not in addr_cache:addr_cache[seq]=b''.join(h._canonical_bins(enc._token_bins(t).detach().cpu().numpy()).tobytes()for t in seq)
        return addr_cache[seq]
    def select(data,salt,limit,ul,us,ub):
        result=collections.defaultdict(list);n=0
        for role,l,x,y in sorted(data,key=lambda q:H((salt,q))):
            a,b=codec.expand(x),codec.expand(y);p,q=addr(x),addr(y)
            if l in ul or x in us or y in us or x==y or a==b or p==q or p in ub or q in ub or codec.collapse(a)!=x or codec.collapse(b)!=y:continue
            ul.add(l);us.update((x,y));ub.update((p,q));result[role].append((a,b,x,y));n+=1
            if n==limit:break
        return result
    for name,src,limit in [('demos','test',400),('cal','dev',400),('protected','train',400),('fit','train',1200)]:panels[name]=select(rows[src],(seed,name),limit,ul,us,ub)
    roles=set.intersection(*(set(g)for g in panels.values()));known={}
    for role in roles:
        f,c,p=(tuple((a,b)for a,b,x,y in panels[n][role])for n in ('fit','cal','protected'))
        if min(map(len,(f,c,p)))>=8:known[role]=OrderedLeafOperator(f,c,p)
    pooled=[tuple((a,b)for rr in panels[n].values()for a,b,x,y in rr)for n in ('fit','cal','protected')];catalog=AnonymousEditCatalog(*pooled);episodes={}
    for role,rr in panels['demos'].items():
        other=[(a,b)for k,ss in panels['demos'].items()if k!=role for a,b,x,y in ss]
        if len(rr)<2 or not other:continue
        es=[]
        for i in range(3):
            aa,bb=(rr[j][:2]for j in rng.choice(len(rr),2,replace=False));bad=other[int(rng.integers(len(other)))];es.append({'one':catalog.bind([aa]),'two':catalog.bind([aa,bb]),'mixed':catalog.bind([aa,bad])})
        episodes[role]=es
    out={}
    for src,sha in EXT.items():
        rr=pairs(assets/f'ud-{src}/en_{src}-ud-test.conllu',enc,sha);query=select([r for r in rr if r[0]in episodes and r[0]in known and r[1]not in known_lemma and r[2]not in known_seq and r[3]not in known_seq],src,100000,set(ul),set(us),set(ub));stats={}
        for role,data in query.items():
            modes={}
            for mode in ('known','known_raw','one','two','mixed'):
                repeat=[None] if mode.startswith('known')else episodes[role];groups={k:dict(n=0,coverage=0,exact_tokens=0,exact_frames=0,wrong=0)for k in ('single','multi')}
                seen=set();exact_seen=set()
                for ep in repeat:
                    for a,b,x,y in data:
                        t='multi'if max(len(x),len(y))>1 else 'single';g=groups[t];g['n']+=1
                        z=known[role].predict(a,audit_raw=(mode=='known_raw'))if mode.startswith('known')else ep[mode].predict(a).output
                        if z is None:continue
                        pred=codec.collapse(z);g['coverage']+=1;g['exact_tokens']+=pred==y;ok=addr(pred)==addr(y);g['exact_frames']+=ok;g['wrong']+=not ok;w=H((src,role,x,y));seen.add(w)
                        if ok:exact_seen.add(w)
                modes[mode]=dict(groups=groups,unique_witness=sorted(seen),unique_exact=sorted(exact_seen))
            stats[role]=dict(unique=len(data),modes=modes)
        out[src]=dict(unique=sum(map(len,query.values())),roles=stats)
    assert before==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    return dict(seed=seed,catalog_rules=len(catalog.rules),source_pairs={n:sum(map(len,g.values()))for n,g in panels.items()},actual_ordered_addr_frames=len(addr_cache),external=out,source_state_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in range(427101,427161,10):
        r=run(seed,args.assets);out.append(r);print(seed,{s:{mode:{group:(sum(q['modes'][mode]['groups'][group]['coverage']for q in v['roles'].values()),sum(q['modes'][mode]['groups'][group]['exact_frames']for q in v['roles'].values()))for group in ('single','multi')}for mode in ('known','known_raw','one','two','mixed')}for s,v in r['external'].items()},flush=True);args.out.write_text(json.dumps(dict(complete=len(out)==6,scope='real multi-piece morphology full token sequence and actual ordered native sparse frames, held independent source, anonymous examples without role ID; no native ticks',panels=out),indent=2,sort_keys=True)+'\n')
