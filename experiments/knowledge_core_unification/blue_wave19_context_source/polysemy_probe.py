"""Actual BPE experiment: shared literals across three learned typed roles.
No predeclared role markers or exact prompt inventory. Source tuples are
synthetic observations for lexical induction; no HKB/native acquisition claim.
"""
import argparse,json,itertools
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..blue_wave18_ca3_source_gate.native_dynamic import codec
from .learned_lexicon import learn,resolve
V=('amber','ivory','indigo')
def run(assets):
    enc,dec=codec(assets);train=tuple((f'{i}-{j}-{k}',f'Actor {V[i]} receives patient {V[j]} under room {V[k]}.',(i,j,k))for i,j,k in itertools.product(range(3),repeat=3)if i!=j)
    pin=sha256(json.dumps(train).encode()).hexdigest();lex=learn(train,enc,dec,pin)
    rows=[]
    for f in ('Room {c}, patient {b} beside actor {a}.','Actor {a} faces patient {b} in room {c}.','Patient {b} in room {c} encounters actor {a}.'):
        for i,j,k in itertools.product(range(3),repeat=3):
            text=f.format(a=V[i],b=V[j],c=V[k]);s,v,sp=resolve(lex,text,enc,dec,pin);rows.append(dict(text=text,bpe=enc(text),status=s,expected=(i,j,k),observed=v,spans=sp,exact=v==(i,j,k),newpair=i==j))
    # Opposite participants have exactly the same BPE token multiset but
    # different typed relational binding. All three values are polysemous.
    swaps=[]
    for i,j in itertools.combinations(range(3),2):
        for k in range(3):
            a=f'actor {V[i]} patient {V[j]} room {V[k]}';b=f'actor {V[j]} patient {V[i]} room {V[k]}'
            sa,va,_=resolve(lex,a,enc,dec,pin);sb,vb,_=resolve(lex,b,enc,dec,pin)
            swaps.append(dict(first=a,second=b,bpe_multiset_equal=sorted(enc(a))==sorted(enc(b)),first_visible=va,second_visible=vb,exact=va==(i,j,k)and vb==(j,i,k)))
    refused=[]
    for text in ('actor amber patient ivory','actor amber patient ivory room amber actor ivory','actor cobalt patient ivory room amber','actor amber patient ivory room cobalt','actor amber room ivory room indigo','actor amber patient ivory room amber patient amber'):
        s,v,_=resolve(lex,text,enc,dec,pin);refused.append(dict(text=text,status=s,visible=v))
    shuffle=[]
    for seed in (11321,11329,11351,11353,11369):
        rng=np.random.default_rng(seed);perm=rng.permutation(len(train));r=tuple((s,t,train[i][2])for (s,t,_),i in zip(train,perm,strict=True))
        try:q=learn(r,enc,dec,pin);shuffle.append(dict(seed=seed,refused=False,bindings=[vars(x)for x in q.bindings]))
        except ValueError as e:shuffle.append(dict(seed=seed,refused=True,reason=str(e)))
    return dict(lexicon=lex.digest(),source_pin=pin,bindings=[vars(x)for x in lex.bindings],train=[dict(source=s,text=t,bpe=enc(t),visible=v)for s,t,v in train],held=rows,swaps=swaps,refusals=refused,shuffle_controls=shuffle,
                exact=sum(r['exact']for r in rows),newpair_exact=sum(r['exact']and r['newpair']for r in rows),same_multiset_role_swaps=sum(r['exact']and r['bpe_multiset_equal']for r in swaps),refused=sum(r['visible']is None for r in refused),shuffles_refused=sum(r['refused']for r in shuffle),native_ticks=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(a.assets);a.out.write_text(json.dumps(r,indent=2));print({k:r[k]for k in ('exact','newpair_exact','same_multiset_role_swaps','refused','shuffles_refused')})
