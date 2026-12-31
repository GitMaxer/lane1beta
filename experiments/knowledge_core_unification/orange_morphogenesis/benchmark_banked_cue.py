"""M32 local chart M30 + source-qualified banked actual 64D cue M27.
Old chart and old numeric gate stay exact across storage/alias growth, new
bank cross-CAL known old/new and distinct OOD. Compare full global refit on
same evidence. Explicit unknown when two candidate banks disagree.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .local_chart_revision import LocalChartOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation
from .cue_intervention import CueObservation
from .cue_support import fit_support
from .banked_cue import BankedCue
from .benchmark_intervention_geometry import PHRASES,UNKNOWN
from .benchmark_cue_intervention import HARD
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit


def run(seed,width,n,context):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,6)))[0].T;basis[3]=.97*basis[0]+np.sqrt(1-.97**2)*basis[3];basis[4]=.97*basis[1]+np.sqrt(1-.97**2)*basis[4]
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)};counter=0
    def generate(d,key=None):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,.12/np.sqrt(width),width);g=f'm:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.):return [generate(s*m*basis[i],key) for _ in range(count)]
    owner=LocalChartOwner(width);geometry_groups=[]
    def acquire(o,i):
        fr=[r for s in (-1,1) for r in source(i,8,s=s)];cr=[r for s in (-1,1) for r in source(i,4,s=s)];rng.shuffle(fr);rng.shuffle(cr);geometry_groups.append(fr[0].group);o=o.acquire(fr,cr,expected_digest=o.digest())
        for k,(j,s,m) in specs.items():
            if i==j:o=o.bind(k,source(i,8,k,s,m),source(i,8,k,s,m),expected_digest=o.digest())
        return o
    for i in range(3):owner=acquire(owner,i)
    old=owner;op=old.digest();oldkeys=[k for k,(i,s,m) in specs.items() if i<3];newkeys=[k for k in specs if k not in oldkeys]
    names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit0','cal0','fit1','cal1','held'))};cache={}
    def cue(key,part):
        if key not in cache:cache[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'));return tuple(map(float,unit(cache[key]+context*nu)))
    bad=list(dict.fromkeys(tuple(n.ids(w)) for w in UNKNOWN+HARD if tuple(n.ids(w)) not in specs));ng=[bad[i::3] for i in range(3)]
    f0=[];c0=[];f1=[];c1=[];j=0
    for k in oldkeys:
        for _ in range(4):j+=1;f0.append(CueObservation(f'fit0:{j}',cue(k,'fit0'),k));c0.append(CueObservation(f'cal0:{j}',cue(k,'cal0'),k));c1.append(CueObservation(f'cross:{j}',cue(k,'cal1'),k))
    for k in ng[0]:
        for _ in range(4):j+=1;c0.append(CueObservation(f'cal0n:{j}',cue(k,'cal0'),None))
    bank=fit_support(old,f0,c0,expected_owner=op);stack=BankedCue.start(bank,expected_digest=bank.digest());sp=stack.digest()
    held_old=[(k,cue(k,'held')) for k in oldkeys for _ in range(4)];held_new=[(k,cue(k,'held')) for k in newkeys for _ in range(4)];ood=[cue(k,'held') for k in ng[2] for _ in range(4)]
    before=[stack.read(old,(v,),expected_owner=op,expected_digest=sp) for k,v in held_old];new_before=sum(stack.read(old,(v,),expected_owner=op,expected_digest=sp).vector is not None for k,v in held_new)
    for i in range(3,6):owner=acquire(owner,i)
    pin=owner.digest();ref=stack.refresh(old,owner,expected_old=op,expected_new=pin,expected_digest=sp)
    for k in newkeys:
        for _ in range(4):j+=1;f1.append(CueObservation(f'fit1:{j}',cue(k,'fit1'),k));c1.append(CueObservation(f'cal1:{j}',cue(k,'cal1'),k))
    for k in ng[1]:
        for _ in range(4):j+=1;c1.append(CueObservation(f'cal1n:{j}',cue(k,'cal1'),None))
    extended=ref.extend(owner,f1,c1,expected_owner=pin,expected_digest=ref.digest());global_refit=fit_support(owner,f0+f1,c0+c1,expected_owner=pin)
    assert extended.banks[0].theta()==bank.theta();modes={};compositions=[]
    for _ in range(48):
        ks=(oldkeys[int(rng.integers(len(oldkeys)))],newkeys[int(rng.integers(len(newkeys)))],newkeys[int(rng.integers(len(newkeys)))]);compositions.append((ks,tuple(cue(k,'held') for k in ks)))
    for mode,model in (('banked',extended),('global',global_refit)):
        modelpin=model.digest();read=lambda v:model.read(owner,(v,),expected_owner=pin,expected_digest=modelpin)
        stats={}
        for part,rows in (('old',held_old),('new',held_new)):
            good=wrong=refused=0
            for k,v in rows:
                p=read(v);truth=owner.predict((k,),expected_digest=pin)
                if p.vector is None:refused+=1
                elif p.vector==truth.vector:good+=1
                else:wrong+=1
            stats[part]=dict(good=good,wrong=wrong,refused=refused)
        after=[read(v) for k,v in held_old];stats['old_exact_proof']=sum(a.vector is not None and a==b for a,b in zip(before,after));stats['old_exact_value']=sum(a.vector is not None and a.vector==b.vector for a,b in zip(before,after));stats['old_before_admitted']=sum(x.vector is not None for x in before)
        stats['ood_accept']=sum(read(v).vector is not None for v in ood);comp=wrong=refused=0
        for ks,vs in compositions:
            p=model.read(owner,vs,expected_owner=pin,expected_digest=modelpin);truth=owner.predict(ks,expected_digest=pin)
            if p.vector is None:refused+=1
            elif p.vector==truth.vector:comp+=1
            else:wrong+=1
        stats['composition']=dict(good=comp,wrong=wrong,refused=refused);modes[mode]=stats
    rev=owner.revoke(geometry_groups[0],expected_digest=pin);rr=extended.refresh(owner,rev,expected_old=pin,expected_new=rev.digest(),expected_digest=extended.digest());preserved=missing=0
    for k,v in held_old+held_new:
        a=extended.read(owner,(v,),expected_owner=pin,expected_digest=extended.digest());b=rr.read(rev,(v,),expected_owner=rev.digest(),expected_digest=rr.digest())
        if specs[k][0]==0:missing+=int(a.vector is not None and b.vector is None)
        else:preserved+=int(a.vector is not None and a==b)
    return dict(seed=seed,width=width,context=context,old_cues=len(held_old),new_cues=len(held_new),ood=len(ood),new_before_false=new_before,old_theta_exact=extended.banks[0].theta()==bank.theta(),vetoes=len(extended.vetoes),rank=len(owner.active_axes()),revoked_missing=missing,revocation_protected_exact=preserved,revocation_theta_exact=rr.theta()==extended.theta(),modes=modes)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (32101,32111,32121):
        n=Native(a.assets,seed)
        for width in (256,512):
            for context in (.25,.70):
                r=run(seed,width,n,context);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='actual native 64D BPE cue bank expansion over independent raw local near-collinear charts',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
