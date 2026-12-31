"""M29 paired contrast credit vs absolute delayed event credit, same observed
source, same cue, only M corrected, actual dendritic receipts, no decoder.
Four arms: bound, equal-source flat, whole Gram sham, cue only.
"""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from .revision_intervention import Owner,Pair
from .intervention_geometry import Observation
from .cue_intervention import CueObservation,fit
from .benchmark_intervention_geometry import PHRASES,UNKNOWN
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import Receiver,interaction,unit
from .paired_credit import teach_pair,measure_pair


def run(seed,width,receiver_seed,n,centered):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,6)))[0].T
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)};keys=list(specs);counter=0
    def generate(d,key=None):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,.03/np.sqrt(width),width);g=f'm:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.):return [generate(s*m*basis[i],key) for _ in range(count)]
    owner=Owner(width);fr=[r for i in range(6) for s in (-1,1) for r in source(i,4,s=s)];cr=[r for i in range(6) for s in (-1,1) for r in source(i,3,s=s)];rng.shuffle(fr);rng.shuffle(cr);owner=owner.acquire(fr,cr,expected_digest=owner.digest());flat={}
    for key,(i,s,m) in specs.items():
        f=source(i,4,key,s,m);c=source(i,4,key,s,m);flat[key]=np.mean([r.delta() for r in f],axis=0);owner=owner.bind(key,f,c,expected_digest=owner.digest())
    pin=owner.digest();names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit','cal','train','held'))};cache={}
    def cue(key,part):
        if key not in cache:cache[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'));return tuple(map(float,unit(cache[key]+.25*nu)))
    f=[];c=[];j=0
    for k in keys:
        for _ in range(4):j+=1;f.append(CueObservation(f'cue-f:{j}',cue(k,'fit'),k));c.append(CueObservation(f'cue-c:{j}',cue(k,'cal'),k))
    for w in UNKNOWN:j+=1;c.append(CueObservation(f'cue-c:{j}',cue(tuple(n.ids(w)),'cal'),None))
    router=fit(owner,f,c,expected_owner=pin);rp=router.digest();theta=router.theta();permutation=rng.permutation(width);signs=rng.choice((-1.,1.),size=width);sham=lambda z:z[permutation]*signs
    replacements={};corrected_flat={};protected_exact=0;theta_exact=0;stale=0
    for k,(i,s,m) in specs.items():
        fr=source(i,4,k,-s,m);cr=source(i,4,k,-s,m);new=owner.bind(k,fr,cr,expected_digest=pin,correction=True);re=router.refresh(owner,new,expected_old=pin,expected_new=new.digest(),expected_digest=rp);replacements[k]=(new,re);corrected_flat[k]=np.mean([r.delta() for r in fr],axis=0);theta_exact+=int(re.theta()==theta)
        stale+=int(router.read(new,(cue(k,'held'),),expected_owner=new.digest(),expected_digest=rp).status=='foreign_generation')
        protected_exact+=sum(owner.predict((q,),expected_digest=pin)==new.predict((q,),expected_digest=new.digest()) for q in keys if q!=k)
    def make(ks,part):
        change=ks[0];points=tuple(cue(k,part) for k in ks);x=unit(np.sum(points,axis=0));new,re=replacements[change]
        a=router.read(owner,points,expected_owner=pin,expected_digest=rp);b=re.read(new,points,expected_owner=new.digest(),expected_digest=re.digest())
        if a.vector is None or b.vector is None or any(router.route(v)!=k for v,k in zip(points,ks)):return None
        za,zb=np.asarray(a.vector),np.asarray(b.vector);fa=sum((flat[k] for k in ks),np.zeros(width));fb=fa-flat[change]+corrected_flat[change]
        true=sum((specs[k][1]*specs[k][2]*basis[specs[k][0]] for k in ks),np.zeros(width));i,s,m=specs[change];red=true-2*s*m*basis[i]
        return dict(cue=x,bound=(za,zb),flat=(fa,fb),sham=(sham(za),sham(zb)),cue_only=(np.zeros(width),np.zeros(width)),teacher=(generate(true).delta(),generate(red).delta()))
    trains=[make((keys[j],),'train') for j in range(len(keys)) if j%4 in (0,2)];testkeys=[keys[j] for j in range(len(keys)) if j%4 in (1,3)]
    held=[make((k,),'held') for k in testkeys]+[make(tuple(testkeys[int(j)] for j in rng.choice(len(testkeys),2,replace=False)),'held') for _ in range(4)]
    tr=[x for x in trains if x is not None];te=[x for x in held if x is not None]
    if not tr or not te:return dict(seed=seed,width=width,receiver_seed=receiver_seed,centered=centered,qualified=False,train=len(tr),held=len(te))
    a=np.stack([interaction(r['cue'],z) for r in tr+te for z in r['bound']]);b=np.stack([interaction(r['cue'],z) for r in tr+te for z in r['sham']]);gram=float(np.max(abs(a@a.T-b@b.T)));assert gram<1e-10
    ticks=16;teacher=Receiver(width,receiver_seed,teacher=True,centered=centered)
    tt=[tuple(teacher.episode(r['cue'],z,ticks=ticks) for z in r['teacher']) for r in tr];ht=[tuple(teacher.episode(r['cue'],z,ticks=ticks) for z in r['teacher']) for r in te]
    physical=2*ticks*(len(tt)+len(ht));arms={}
    for credit in ('absolute','contrast'):
        arms[credit]={}
        for mode in ('bound','sham','flat','cue_only'):
            receiver=Receiver(width,receiver_seed,centered=centered);theta0=receiver.theta()
            def measure():
                rows=[measure_pair(receiver,r['cue'],r[mode],t,ticks) for r,t in zip(te,ht)]
                return {k:(int(sum(x[k] for x in rows)) if k.endswith('distinct') else float(np.mean([x[k] for x in rows]))) for k in rows[0]}
            prior=measure();change=0;amount=0.;unidentifiable=0
            for r,t in zip(tr,tt):
                events=tuple(v['spikes'][:,1,0] for v in t);q=teach_pair(receiver,r['cue'],r[mode],events,ticks=ticks,mode=credit);change+=int(q['weight_change']);amount+=q['learn'];unidentifiable+=int(q['unidentifiable'])
            frozen=receiver.theta();after=measure();assert receiver.theta()==frozen;physical+=2*ticks*(2*len(te)+len(tr))
            arms[credit][mode]=dict(before=prior,after=after,changed=change,learn=amount,unidentifiable=unidentifiable,weight_change=theta0!=frozen)
    assert n.initial==n.pins();return dict(seed=seed,width=width,receiver_seed=receiver_seed,centered=centered,qualified=True,train=len(tr),held=len(te),physical_ticks=physical,whole_gram_delta=gram,theta_exact=theta_exact,stale_refused=stale,protected_exact=protected_exact,arms=arms)

if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();torch.set_num_threads(1);rows=[]
    for seed,width in ((29101,256),(29111,512)):
        n=Native(a.assets,seed)
        for rseed in (29151,29171):
            for centered in (False,True):
                r=run(seed,width,rseed,n,centered);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='isolated source-conditioned actual native pair contrast learning, same cue M-only correction, whole Gram and flat',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
