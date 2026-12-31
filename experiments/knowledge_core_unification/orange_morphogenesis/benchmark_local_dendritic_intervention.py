"""M25 physical local-learning probe with source-disjoint actual 64D cues.
Teacher is a frozen isolated native receiver of independently sampled sensor
transitions, not a class/target ID. Full-Gram signed permutation sham, same
training ticks and actual spike-only Mesh. No full Flat/generation claims.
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


def run(seed,width,receiver_seed,n,centered=False,credit="fep"):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,len(PHRASES))))[0].T
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)};keys=list(specs);counter=0
    def generate(d,key=None):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,.03/np.sqrt(width),width);g=f'm:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.):return [generate(s*m*basis[i],key) for _ in range(count)]
    o=Owner(width);fr=[r for i in range(6) for s in (-1,1) for r in source(i,4,s=s)];cr=[r for i in range(6) for s in (-1,1) for r in source(i,3,s=s)];rng.shuffle(fr);rng.shuffle(cr);o=o.acquire(fr,cr,expected_digest=o.digest());flat={}
    for key,(i,s,m) in specs.items():
        f=source(i,4,key,s,m);c=source(i,4,key,s,m);flat[key]=np.mean([r.delta() for r in f],axis=0);o=o.bind(key,f,c,expected_digest=o.digest())
    pin=o.digest();names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit','cal','train','held'))}
    raw={}
    def cue(key,part):
        if key not in raw:raw[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'));return tuple(map(float,unit(raw[key]+.25*nu)))
    f=[];c=[];j=0
    for k in keys:
        for _ in range(4):
            j+=1;f.append(CueObservation(f'cue-f:{j}',cue(k,'fit'),k));c.append(CueObservation(f'cue-c:{j}',cue(k,'cal'),k))
    for word in UNKNOWN:
        j+=1;c.append(CueObservation(f'cue-c:{j}',cue(tuple(n.ids(word)),'cal'),None))
    router=fit(o,f,c,expected_owner=pin);rp=router.digest()
    permutation=rng.permutation(width);signs=rng.choice((-1.,1.),size=width)
    sham=lambda z:z[permutation]*signs
    def make(ks,part):
        points=tuple(cue(k,part) for k in ks);x=unit(np.sum(points,axis=0));p=router.read(o,points,expected_owner=pin,expected_digest=rp)
        if p.vector is None or any(router.route(v)!=k for v,k in zip(points,ks)):return None
        z=np.asarray(p.vector);dense=sum((flat[k] for k in ks),np.zeros(width));true=sum((specs[k][1]*specs[k][2]*basis[specs[k][0]] for k in ks),np.zeros(width));obs=generate(true).delta()
        return dict(cue=x,bound=z,flat=dense,sham=sham(z),cue_only=np.zeros(width),teacher=obs)
    # Native learner sees two of four aliases per axis; held compositions use
    # the remaining aliases and new names, not used in physical fitting.
    trains=[make((keys[j],),'train') for j in range(len(keys)) if j%4 in (0,2)]
    testkeys=[keys[j] for j in range(len(keys)) if j%4 in (1,3)]
    held=[make((k,),'held') for k in testkeys]+[make(tuple(testkeys[int(j)] for j in rng.choice(len(testkeys),2,replace=False)),'held') for _ in range(12)]
    tr=[x for x in trains if x is not None];te=[x for x in held if x is not None]
    if not tr or not te:return dict(seed=seed,width=width,receiver_seed=receiver_seed,centered=centered,qualified=False,train=len(tr),held=len(te))
    a=np.stack([interaction(r['cue'],r['bound']) for r in tr+te]);b=np.stack([interaction(r['cue'],r['sham']) for r in tr+te]);gram=float(np.max(abs(a@a.T-b@b.T)));assert gram<1e-10
    teacher=Receiver(width,receiver_seed,teacher=True,centered=centered);ticks=16
    tt=[teacher.episode(r['cue'],r['teacher'],ticks=ticks) for r in tr];ht=[teacher.episode(r['cue'],r['teacher'],ticks=ticks) for r in te]
    arms={};phys_ticks=(len(tt)+len(ht))*ticks
    for mode in ('bound','sham','flat','cue_only'):
        receiver=Receiver(width,receiver_seed,centered=centered);before=receiver.theta()
        def measure():
            pred=[receiver.episode(r['cue'],r[mode],ticks=ticks) for r in te]
            # Teacher and learner Mesh have same connectivity but distinct
            # memory-zone dendrites. No offline classifier or decoder training.
            return dict(spike_hamming=float(np.mean([np.mean(p['spikes'][:,1]!=t['spikes'][:,1]) for p,t in zip(pred,ht)])),
                        mesh_mse=float(np.mean([np.mean((p['mesh']-t['mesh'])**2) for p,t in zip(pred,ht)])),
                        mean_spikes=float(np.mean([p['spikes'][:,1].sum() for p in pred])),mean_atp=float(np.mean([p['atp'][:,1].mean() for p in pred])))
        prior=measure();amount=0.;changed=0
        for _epoch in range(2):
            for r,t in zip(tr,tt):
                out=receiver.episode(r['cue'],r[mode],teacher_trace=t['spikes'][:,1,0,:],eta=.005,ticks=ticks,credit=credit);amount+=out['learn'];changed+=int(out['weight_changed'])
        after=receiver.theta();result=measure();assert receiver.theta()==after
        phys_ticks+=(2*len(te)+2*len(tr))*ticks
        arms[mode]=dict(before=prior,after=result,learn=amount,changed_train_episodes=changed,weight_change=before!=after)
    assert n.initial==n.pins()
    return dict(seed=seed,width=width,receiver_seed=receiver_seed,centered=centered,qualified=True,train=len(tr),held=len(te),physical_ticks=phys_ticks,whole_gram_delta=gram,teacher_mean_spikes=float(np.mean([r['spikes'][:,1].sum() for r in ht])),arms=arms)

if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();torch.set_num_threads(1)
    rows=[]
    for seed,width in ((25111,256),(25119,512)):
        n=Native(a.assets,seed)
        for rseed in (25151,25169):
            for centered in (False,True):
                r=run(seed,width,rseed,n,centered);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='isolated actual native dendrite/soma/Mesh local teaching from independent physical sensory receiver',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
