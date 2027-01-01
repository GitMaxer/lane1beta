"""A59 actual source-current value-only revisions, local physical geometry
qualification, full-BPE numerical candidate and one post-rank receipt.
Alternative observed witnesses are not temporal changes in the world."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit
from .benchmark_crossed_readers import TRAIN,DEV,top
from .benchmark_factored_binding import banks
from .benchmark_blocked_relation_atlas import pin
from .lazy_phase_source import CanonicalPhaseSource
from .role_binding import RoleBinding
from .nested_role_binding import NestedBinding
from .source_relation_atlas import Fact,SourceRelationAtlas
from .source_band_atlas import SourceBandAtlas
from .adaptive_atlas_bands import MedianTree
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ziwago.core.sdr import CompositionalVSABPEEncoder
def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/'data/gpt2/vocab.json';mp=assets/'data/gpt2/merges.txt';verify(vp,ASSETS['vocab.json']);verify(mp,ASSETS['merges.txt'])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    f=set(triples(assets/'ud-ewt/en_ewt-ud-train.conllu',TRAIN,enc));cal=set(triples(assets/'ud-ewt/en_ewt-ud-dev.conllu',DEV,enc))-f
    held=sorted(set(triples(assets/'ud-gum/en_gum-ud-test.conllu',UD['gum'],enc)+triples(assets/'ud-pud/en_pud-ud-test.conllu',UD['pud'],enc))-f-cal)
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));src=CanonicalPhaseSource(tab.bins,pin(g0),512)
    z=np.concatenate([src.rows(np.arange(i,min(i+512,src.vocab_size)))for i in range(0,src.vocab_size,512)])
    V=RoleBinding.real(z).astype(np.float32);cache={}
    b=NestedBinding.seeded(seed+20000,8);keys=np.asarray(sorted({x[:2]for x in f}),int);zz=z[keys]
    x=RoleBinding.real(b.bands[0].role(zz[:,0,:32],0)*b.bands[0].role(zz[:,1,:32],1));t4=MedianTree.fit(x,4);t2=MedianTree.fit(x,2)
    srcpairs=defaultdict(set)
    for s,p,o in held:srcpairs[s,p].add(o)
    pairs=sorted(k for k,v in srcpairs.items()if len(v)>1);rng.shuffle(pairs);pairs=pairs[:24]
    revisions=[]
    for i,k in enumerate(pairs):
        old,new=sorted(srcpairs[k])[:2];pool=np.asarray([r for r in held if r[:2]!=k],int);d=banks(pool,[15],1,rng)[0]
        rows=[(*k,old)]+[tuple(map(int,a))for a in d];facts=tuple(Fact(f'{i}:{j}','held UD observed tuple',pin((seed,i,j,r)),r)for j,r in enumerate(rows))
        changed=Fact(facts[0].identity,'held UD alternative witness',pin((seed,i,'alternative',new)),(*k,new))
        revisions.append((facts,changed))
    stats=[]
    for mode in ('global','local4','hybrid2'):
        acc=defaultdict(int);read_dims=[]
        for facts,changed in revisions:
            if mode=='global':
                a=SourceRelationAtlas(src,b,16,batched=True);l=a.lease
                for j,q in enumerate(facts):l,_=a.revise(l,j,q)
                def request(l,key):return a.request(l,{0:key[0],1:key[1]},2)
            else:
                a=SourceBandAtlas(src,b,t4 if mode=='local4'else t2,16,global_bands=int(mode=='hybrid2'),initial=facts);l=a.lease
                def request(l,key):return a.request(l,key,weight=0. if mode=='local4'else .5)
            assert a.verify_rebuild(l)
            def eval(l,f):
                try:q,p=request(l,f.roles[:2])
                except ValueError:return -1,None
                d=len(q)*2;read_dims.append(d)
                if d not in cache:cache[d]=unit(V[:,:d]).astype(np.float32)
                pred=int(top(unit(RoleBinding.real(q)[None]).astype(np.float32)@cache[d].T)[0])
                valid=(a.check_candidate(p,pred)if pred>=0 else False)
                assert valid==(pred==f.roles[2])
                return pred,q
            p0,_=eval(l,facts[0]);pro0=[eval(l,f)for f in facts[1:5]]
            try:_,stale=request(l,facts[0].roles[:2])
            except ValueError:stale=None
            geo0=a.geometry(l);n,rec=a.revise(l,0,changed);geo1=a.geometry(n)
            assert a.verify_rebuild(n)
            if stale is not None:
                try:a.check_candidate(stale,changed.roles[2])
                except ValueError:acc['stale_refused']+=1
                else:raise AssertionError('stale permit accepted')
            p1,_=eval(n,changed);pro1=[eval(n,f)for f in facts[1:5]]
            acc['both_correct']+=int(p0==facts[0].roles[2]and p1==changed.roles[2]);acc['old_correct']+=int(p0==facts[0].roles[2]);acc['new_correct']+=int(p1==changed.roles[2])
            acc['primary_no_wrong_qualified']+=2
            if mode!='global':
                assert not rec.layout_changed;acc['protected_coordinates']+=rec.preserved_coordinates
                acc['local_exact_revision']+=1
            for f,(v0,q0),(v1,q1)in zip(facts[1:5],pro0,pro1):
                acc['protected_total']+=1;acc['protected_old_correct']+=int(v0==f.roles[2]);acc['protected_correct_retained']+=int(v0==f.roles[2]and v1==f.roles[2]);acc['protected_query_exact']+=int(q0 is not None and q1 is not None and np.array_equal(q0,q1))
        q=dict(mode=mode,alternatives=len(revisions),**dict(acc),mean_read_dims=float(np.mean(read_dims)));stats.append(q);print(seed,q,flush=True)
    assert generation(enc)==g0;return dict(seed=seed,vocab=len(z),stats=stats)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (11801,11802,11803):
        r=run(seed,a.assets);out.append(r);Path(__file__).with_name('A59_RESULTS.json').write_text(json.dumps(dict(scope='same source key alternate actual witnessed values; current local geometry lease, full-vocab candidate receipt; no native',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
