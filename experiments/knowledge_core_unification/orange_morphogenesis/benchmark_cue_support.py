"""M27 matched 64D budget: baseline position-MAP vs split 32+32 sequence views
and empirical positive support. Both views derived from SAME BPE source, not
independent factual evidence. Independent fit/cal/held name+OOD phrase splits.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .revision_intervention import Owner,Pair
from .intervention_geometry import Observation
from .cue_intervention import CueObservation,fit
from .cue_support import fit_support
from .benchmark_intervention_geometry import PHRASES,UNKNOWN
from .benchmark_cue_intervention import HARD
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature


def unit(x):
    a=np.asarray(x,float);n=np.linalg.norm(a)
    if n<=1e-12:raise ValueError('empty cue view')
    return a/n


def make_views(seed):
    rng=np.random.default_rng(seed+271001);q=np.linalg.qr(rng.normal(size=(64,64)))[0];p=q[:,:32].T;s=q[:,32:].T
    edge1=rng.permutation(64);edge2=rng.permutation(64);sign1=rng.choice((-1,1),64);sign2=rng.choice((-1,1),64)
    length={i:unit(rng.normal(size=64)) for i in range(1,33)}
    def views(tokens):
        a=np.asarray(tokens,float)
        if not 1<=len(a)<=32:raise ValueError('bounded span')
        a=np.stack([unit(x) for x in a]);m=unit(feature(tokens,'position_map'))
        # Distinguish shared-token extensions/order via numeric endpoint and
        # observed span-size code; no token ID or lexical answer in read.
        edge=unit(a[0][edge1]*sign1+a[-1][edge2]*sign2+.5*length[len(a)])
        split=unit(np.concatenate((unit(p@m),unit(s@edge))))
        # Equal-dimensional duplicate-position control; orthogonal block
        # projections and normalization, identical computational budget.
        clone=unit(np.concatenate((unit(p@m),unit(s@m))))
        return {'map':m,'split':split,'duplicate':clone}
    return views


def run(seed,width,n,context):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,len(PHRASES))))[0].T
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)};cases=list(specs);counter=0
    def generate(d,key=None):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,.03/np.sqrt(width),width);g=f'm:{seed}:{width}:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.):return [generate(s*m*basis[i],key) for _ in range(count)]
    o=Owner(width);fr=[r for i in range(6) for s in (-1,1) for r in source(i,4,s=s)];cr=[r for i in range(6) for s in (-1,1) for r in source(i,3,s=s)];rng.shuffle(fr);rng.shuffle(cr);o=o.acquire(fr,cr,expected_digest=o.digest())
    for key,(i,s,m) in specs.items():o=o.bind(key,source(i,4,key,s,m),source(i,4,key,s,m),expected_digest=o.digest())
    pin=o.digest();names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit','cal','held'))}
    views=make_views(seed);cache={}
    def raw(key):
        if key not in cache:cache[key]=views(n.views(key))
        return cache[key]
    def cue(key,part):
        a,b=rng.choice(pools[part],size=2,replace=False);nu=raw(tuple(n.ids(a)+n.ids(b)));v=raw(key)
        return {k:tuple(map(float,unit(v[k]+context*nu[k]))) for k in v}
    # New hard negatives use shared token additions and scope-alike phrases;
    # lexical partition maintained across CAL and HELD.
    extra=('raise slowly','very high','lift gently','close down','turn around','push upwards','open slowly','lower gently','spin right','switch off','turn leftward','bright light','a bright light','darker','turn on','make colder')
    bad=list(dict.fromkeys(tuple(n.ids(w)) for w in UNKNOWN+HARD+extra if tuple(n.ids(w)) not in specs));neg_cal=bad[::2];neg_test=bad[1::2]
    fr=[];cr=[];held=[];ood=[]
    for k in cases:
        for _ in range(4):fr.append((k,cue(k,'fit')));cr.append((k,cue(k,'cal')));held.append((k,cue(k,'held')))
    for k in neg_cal:
        for _ in range(4):cr.append((None,cue(k,'cal')))
    for k in neg_test:
        for _ in range(4):ood.append((k,cue(k,'held')))
    compositions=[]
    for _ in range(48):
        ks=tuple(cases[int(i)] for i in rng.choice(len(cases),size=3,replace=False));compositions.append((ks,tuple(cue(k,'held') for k in ks)))
    modes={}
    for mode in ('map','split','duplicate'):
        f=[CueObservation(f'cue-fit:{j}',v[mode],k) for j,(k,v) in enumerate(fr)];c=[CueObservation(f'cue-cal:{j}',v[mode],k) for j,(k,v) in enumerate(cr)]
        for gate,method in (('negative',fit),('support',fit_support)):
            router=method(o,f,c,expected_owner=pin);rp=router.digest();correct=wrong=refused=false=0;bad_phrases=set()
            for k,v in held:
                routed=router.route(v[mode]);p=router.read(o,(v[mode],),expected_owner=pin,expected_digest=rp)
                if p.vector is None:refused+=1
                elif routed==k and p.vector==o.predict((k,),expected_digest=pin).vector:correct+=1
                else:wrong+=1
            for k,v in ood:
                if router.read(o,(v[mode],),expected_owner=pin,expected_digest=rp).vector is not None:false+=1;bad_phrases.add(k)
            composition=compwrong=compref=0
            for ks,vs in compositions:
                p=router.read(o,tuple(v[mode] for v in vs),expected_owner=pin,expected_digest=rp);truth=o.predict(ks,expected_digest=pin)
                if p.vector is None:compref+=1
                elif p.vector==truth.vector:composition+=1
                else:compwrong+=1
            modes[f'{mode}_{gate}']=dict(known=correct,wrong=wrong,refusal=refused,ood_accept=false,ood_phrase_accept=len(bad_phrases),composition=composition,composition_wrong=compwrong,composition_refusal=compref,gates=len(router.gates),theta=router.theta())
    assert n.initial==n.pins();return dict(seed=seed,width=width,context=context,held=len(held),ood=len(ood),ood_phrases=len(neg_test),compositions=len(compositions),modes=modes)

if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();rows=[]
    for seed in (27101,27109,27121):
        n=Native(a.assets,seed)
        for width in (256,512):
            for context in (0.,.25,.70):
                r=run(seed,width,n,context);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='same 64D native BPE span view budget, positive support and split endpoint geometry, independently learned M',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
