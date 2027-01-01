"""A65 floor allocation explicit source chart policy, actual witnessed
insert/delete/key-move/value correction, stale permits and exact rebuild.
No true temporal revision claim: synthetic record lifecycle with real
observed UD SVO tuples. Source check never masks numerical candidate."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit
from .benchmark_crossed_readers import TRAIN,DEV,top
from .benchmark_blocked_relation_atlas import pin
from .lazy_phase_source import CanonicalPhaseSource
from .role_binding import RoleBinding
from .nested_role_binding import NestedBinding
from .source_relation_atlas import Fact
from .source_band_atlas import SourceBandAtlas
from .adaptive_atlas_bands import MedianTree
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ziwago.core.sdr import CompositionalVSABPEEncoder
def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/'data/gpt2/vocab.json';mp=assets/'data/gpt2/merges.txt';verify(vp,ASSETS['vocab.json']);verify(mp,ASSETS['merges.txt'])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    f=set(triples(assets/'ud-ewt/en_ewt-ud-train.conllu',TRAIN,enc));cal=set(triples(assets/'ud-ewt/en_ewt-ud-dev.conllu',DEV,enc))-f
    held=sorted(set(triples(assets/'ud-gum/en_gum-ud-test.conllu',UD['gum'],enc)+triples(assets/'ud-pud/en_pud-ud-test.conllu',UD['pud'],enc))-f-cal)
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));src=CanonicalPhaseSource(tab.bins,pin(g0),256)
    z=np.concatenate([src.rows(np.arange(i,min(i+512,src.vocab_size)))for i in range(0,src.vocab_size,512)])
    V=RoleBinding.real(z).astype(np.float32);cache={}
    binder=NestedBinding.seeded(seed+20000,4);keys=np.asarray(sorted({x[:2]for x in f}),int);zz=z[keys];b=binder.bands[0]
    tree=MedianTree.fit(RoleBinding.real(b.role(zz[:,0,:32],0)*b.role(zz[:,1,:32],1)),4)
    srcpairs=defaultdict(set)
    for s,p,o in held:srcpairs[s,p].add(o)
    pairs=sorted(k for k,v in srcpairs.items()if len(v)>1);rng.shuffle(pairs)
    # Frozen observed source record identities across both policies.
    # Initial alternate key witnesses permit value-only correction; other
    # actual tuples provide key change and insertion candidates.
    active={};ops=[];available=list(pairs)
    pool=list(held);rng.shuffle(pool)
    def fresh(slot,roles,i,identity=None):
        return Fact(identity or f'{seed}:{i}:{slot}','actual held UD tuple',pin((seed,i,slot,roles)),roles)
    for i in range(16):
        k=available.pop();active[i]=fresh(i,(*k,min(srcpairs[k])),-1)
    initial=tuple(active.values())
    for i in range(72):
        occupied=sorted(active);free=sorted(set(range(32))-set(active))
        kind=i%4
        if kind==0 or not occupied:
            slot=int(rng.choice(free))if free else int(rng.choice(occupied));old=active.get(slot)
            r=pool.pop();v=fresh(slot,r,i,old.identity if old else None)
        elif kind==1:
            slot=int(rng.choice(occupied));v=None
        elif kind==2:
            slot=int(rng.choice(occupied));old=active[slot];alts=sorted(srcpairs[old.roles[:2]]-{old.roles[2]})
            if alts:v=fresh(slot,(*old.roles[:2],alts[0]),i,old.identity)
            else:
                k=available.pop()if available else pairs[0];v=fresh(slot,(*k,min(srcpairs[k])),i,old.identity)
        else:
            slot=int(rng.choice(occupied));old=active[slot];v=fresh(slot,pool.pop(),i,old.identity)
        if v is None:del active[slot]
        else:active[slot]=v
        # Prospectively fixed query slot (first sorted active), no answer selection.
        key=active[min(active)].roles[:2]if active else None
        values={x.roles[2]for x in active.values()if x.roles[:2]==key}
        ops.append((slot,v,key,values))
    out=[]
    for policy in ('greedy','floor'):
        a=SourceBandAtlas(src,binder,tree,32,initial=initial,policy=policy);l=a.lease
        stats=defaultdict(int);read_dims=[]
        for i,(slot,v,key,values)in enumerate(ops):
            old=l;old_geo=a.geometry(l)
            n,r=a.revise(l,slot,v);assert a.verify_rebuild(n);new_geo=a.geometry(n)
            stats['exact_rebuild']+=1;stats['layout_changes']+=int(r.layout_changed);stats['preserved_coordinates']+=r.preserved_coordinates
            try:a.geometry(old)
            except ValueError:stats['stale_layout_refused']+=1
            else:raise AssertionError
            allocation,counts,_=a.layout(n);stats['unfunded_occupied_cells']+=sum(k==0 and c>0 for k,c in zip(allocation,counts))
            if key is not None:
                try:q,p=a.request(n,key)
                except ValueError:
                    stats['refused_before_rank']+=1
                    if len(values)!=1:stats['correct_conflict_refused']+=1
                else:
                    assert len(values)==1
                    d=2*len(q);read_dims.append(d)
                    if d not in cache:cache[d]=unit(V[:,:d]).astype(np.float32)
                    pred=int(top(unit(RoleBinding.real(q)[None]).astype(np.float32)@cache[d].T)[0])
                    ok=a.check_candidate(p,pred)if pred>=0 else False
                    assert ok==(pred in values);stats['ranked']+=1;stats['qualified']+=int(ok)
            l=n
        r=dict(policy=policy,steps=len(ops),**dict(stats),mean_read_dims=float(np.mean(read_dims))if read_dims else 0.);out.append(r);print(seed,r,flush=True)
    assert generation(enc)==g0;return dict(seed=seed,rows=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (12201,12202,12203):
        r=run(seed,a.assets);out.append(r);Path(__file__).with_name('A65_RESULTS.json').write_text(json.dumps(dict(scope='actual witnessed tuples synthetic current-source lifecycle; floor policy separate chart digest, no native',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
