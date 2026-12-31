"""M24 actual 64D native BPE VSA cue -> 256/512D observed M.
Role/action span is independently supplied; surrounding native name views act
as explicit nuisance. No token IDs in read. Not open-language parsing or Flat.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .revision_intervention import Owner,Pair
from .intervention_geometry import Observation
from .cue_intervention import CueObservation,fit
from .benchmark_intervention_geometry import PHRASES,UNKNOWN
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature

HARD=('raise up','lift down','push','turn left','open up','close tightly','heating','warm up','light','dark','rotate clockwise','turn counter clockwise')

def run(seed,width,n,context):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,len(PHRASES))))[0].T
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)}
    cases=list(specs);counter=0
    def generate(d,key=None):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,.03/np.sqrt(width),width);g=f'm:{seed}:{width}:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.):return [generate(s*m*basis[i],key) for _ in range(count)]
    o=Owner(width);fr=[r for i in range(6) for s in (-1,1) for r in source(i,4,s=s)];cr=[r for i in range(6) for s in (-1,1) for r in source(i,3,s=s)];rng.shuffle(fr);rng.shuffle(cr);o=o.acquire(fr,cr,expected_digest=o.digest())
    for key,(i,s,m) in specs.items():o=o.bind(key,source(i,4,key,s,m),source(i,4,key,s,m),expected_digest=o.digest())
    pin=o.digest();names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));assert len(names)>90
    pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit','cal','held'))}
    cue_cache={}
    def raw(key):
        if key not in cue_cache:cue_cache[key]=np.asarray(feature(n.views(key),'position_map'))
        return cue_cache[key]
    def cue(key,part):
        # Observed role mask: intended action phrase and two separately
        # projected names, all from stock native token vectors. Context mix
        # is controlled, not an organism measurement or exact sentence parser.
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'))
        v=raw(key)+context*nu;return tuple(map(float,v/np.linalg.norm(v)))
    fr=[];cr=[];j=0
    def add(rows,k,part,key):
        nonlocal j
        j+=1;rows.append(CueObservation(f'cue:{seed}:{width}:{j}',cue(k,part),key))
    for k in cases:
        for _ in range(4):add(fr,k,'fit',k);add(cr,k,'cal',k)
    bad=[tuple(n.ids(w)) for w in UNKNOWN+HARD];bad=list(dict.fromkeys(k for k in bad if k not in specs))
    # Partition OOD lexemes by phrase, not context alone.
    neg_cal=bad[::2];neg_test=bad[1::2]
    for k in neg_cal:
        for _ in range(4):add(cr,k,'cal',None)
    router=fit(o,fr,cr,expected_owner=pin);rp=router.digest();theta=router.theta()
    known=wrong=refusal=0;direct_correct=0;raw_wrong=0
    held=[]
    for key in cases:
        for _ in range(4):held.append((key,cue(key,'held')))
    anchors=router.anchors;mat=np.asarray([v for k,v in anchors]);ak=[k for k,v in anchors]
    for k,v in held:
        r=router.read(o,(v,),expected_owner=pin,expected_digest=rp);truth=o.predict((k,),expected_digest=pin)
        routed=router.route(v)
        if routed is None:refusal+=1
        elif routed==k and r.vector==truth.vector:known+=1
        else:wrong+=1
        direct_correct+=int(bool(ak) and ak[int(np.argmax(mat@np.asarray(v)))]==k)
    for k in neg_test:
        for _ in range(4):raw_wrong+=int(router.read(o,(cue(k,'held'),),expected_owner=pin,expected_digest=rp).vector is not None)
    composed=compwrong=compref=0
    for _ in range(48):
        ks=tuple(cases[int(i)] for i in rng.choice(len(cases),size=3,replace=False));points=tuple(cue(k,'held') for k in ks)
        p=router.read(o,points,expected_owner=pin,expected_digest=rp);expected=o.predict(ks,expected_digest=pin)
        if p.vector is None:compref+=1
        elif p.vector==expected.vector:composed+=1
        else:compwrong+=1
    changed=cases[0];i,s,m=specs[changed];old_v=cue(changed,'held');before=router.read(o,(old_v,),expected_owner=pin,expected_digest=rp)
    u=o.bind(changed,source(i,4,changed,-s,m),source(i,4,changed,-s,m),expected_digest=pin,correction=True)
    re=router.refresh(o,u,expected_old=pin,expected_new=u.digest(),expected_digest=rp)
    after=re.read(u,(old_v,),expected_owner=u.digest(),expected_digest=re.digest())
    protected=0
    for k,v in held:
        if k==changed:continue
        a=router.read(o,(v,),expected_owner=pin,expected_digest=rp);b=re.read(u,(v,),expected_owner=u.digest(),expected_digest=re.digest())
        protected+=int(a.vector is not None and a.vector==b.vector and a.source_pins==b.source_pins)
    assert n.initial==n.pins()
    return dict(seed=seed,width=width,context=context,anchors=len(anchors),gates=len(router.gates),known=known,wrong=wrong,refusal=refusal,held=len(held),nearest_correct=direct_correct,ood=4*len(neg_test),ood_accept=raw_wrong,
        composition_correct=composed,composition_wrong=compwrong,composition_refusal=compref,theta_exact=re.theta()==theta,
        same_cue_corrected=bool(before.vector is not None and after.vector is not None and float(np.dot(before.vector,after.vector))<0),protected_exact=protected,
        stale_refused=router.read(u,(old_v,),expected_owner=u.digest(),expected_digest=rp).status=='foreign_generation',owner_axes=len(o.active_axes()))

if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args()
    rows=[]
    for seed in (24101,24109,24113):
        n=Native(a.assets,seed)
        for width in (256,512):
            for context in (0.,.25,.70):
                r=run(seed,width,n,context);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual native 64D BPE VSA action-span cue with controlled name nuisance -> detached 256/512D learned sensor owner',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
