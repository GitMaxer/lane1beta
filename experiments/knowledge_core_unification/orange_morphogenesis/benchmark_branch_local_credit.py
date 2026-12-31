"""M33 measured local dendritic voltage credit, four matched representations.
Source-qualified actual native input. Teacher is actual independently exposed
sensor branch. Old afferents frozen. Fixed topology sham tests wiring bias;
recoding-aligned sham tests equivariance, not inherent semantic superiority.
"""
from pathlib import Path
import argparse,json
from copy import deepcopy
import numpy as np
import torch
from .local_chart_revision import LocalChartOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation
from .cue_intervention import CueObservation
from .cue_support import fit_support
from .benchmark_intervention_geometry import PHRASES,UNKNOWN
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import Receiver,unit,pin,interaction
from .branch_local_credit import physical_input,measured_voltage,train_branch,recode_tree


def run(seed,width,receiver_seed,n,centered):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,6)))[0].T;basis[3]=.97*basis[0]+np.sqrt(1-.97**2)*basis[3];basis[4]=.88*basis[1]+np.sqrt(1-.88**2)*basis[4]
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)};keys=list(specs);counter=0
    def generate(d,key=None):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,.12/np.sqrt(width),width);g=f'm:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.):return [generate(s*m*basis[i],key) for _ in range(count)]
    owner=LocalChartOwner(width);flat={}
    for i in range(6):
        f=[r for s in (-1,1) for r in source(i,8,s=s)];c=[r for s in (-1,1) for r in source(i,4,s=s)];rng.shuffle(f);rng.shuffle(c);owner=owner.acquire(f,c,expected_digest=owner.digest())
        for k,(j,s,m) in specs.items():
            if i==j:
                f=source(i,8,k,s,m);c=source(i,8,k,s,m);flat[k]=np.mean([r.delta() for r in f],axis=0);owner=owner.bind(k,f,c,expected_digest=owner.digest())
    op=owner.digest();names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit','cal','train','held'))};cache={}
    def cue(key,part):
        if key not in cache:cache[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'));return tuple(map(float,unit(cache[key]+.25*nu)))
    fr=[];cr=[];j=0
    for k in keys:
        for _ in range(4):j+=1;fr.append(CueObservation(f'cue-f:{j}',cue(k,'fit'),k));cr.append(CueObservation(f'cue-c:{j}',cue(k,'cal'),k))
    for w in UNKNOWN:j+=1;cr.append(CueObservation(f'cue-c:{j}',cue(tuple(n.ids(w)),'cal'),None))
    router=fit_support(owner,fr,cr,expected_owner=op);rp=router.digest();perm=rng.permutation(width);sign=rng.choice((-1.,1.),size=width)
    sham=lambda z:z[perm]*sign
    def get(ks,part,correction=False):
        points=tuple(cue(k,part) for k in ks);x=unit(np.sum(points,axis=0));a=router.read(owner,points,expected_owner=op,expected_digest=rp)
        if a.vector is None or any(router.route(v)!=k for v,k in zip(points,ks)):return None
        z=np.asarray(a.vector);d=sum((flat[k] for k in ks),np.zeros(width));t=sum((specs[k][1]*specs[k][2]*basis[specs[k][0]] for k in ks),np.zeros(width));row=dict(cue=x,bound=z,flat=d,sham=sham(z),aligned=sham(z),teacher=generate(t).delta())
        if correction:
            k=ks[0];i,s,m=specs[k];f=source(i,8,k,-s,m);c=source(i,8,k,-s,m);new=owner.bind(k,f,c,expected_digest=op,correction=True);re=router.refresh(owner,new,expected_old=op,expected_new=new.digest(),expected_digest=rp);b=re.read(new,points,expected_owner=new.digest(),expected_digest=re.digest())
            if b.vector is None:return None
            assert re.theta()==router.theta();zb=np.asarray(b.vector);row['correction']=dict(cue=x,bound=zb,flat=d-flat[k]+np.mean([r.delta() for r in f],axis=0),sham=sham(zb),aligned=sham(zb),teacher=generate(t-2*s*m*basis[i]).delta())
        return row
    ks0=[keys[j] for j in range(len(keys)) if j%4 in (0,2)];ks1=[k for k in keys if k not in ks0]
    train=[get((k,),'train') for k in ks0]+[get(tuple(ks0[int(j)] for j in rng.choice(len(ks0),2,replace=False)),'train') for _ in range(6)]
    held=[get((k,),'held',True) for k in ks1]+[get(tuple(ks1[int(j)] for j in rng.choice(len(ks1),2,replace=False)),'held',True) for _ in range(6)]
    train=[r for r in train if r is not None];held=[r for r in held if r is not None]
    if not train or not held:return dict(seed=seed,width=width,receiver_seed=receiver_seed,centered=centered,qualified=False,train=len(train),held=len(held))
    pairs=[p for r in held for p in (r,r['correction'])];allrows=train+pairs;gram=float(np.max(abs(np.stack([interaction(r['cue'],r['bound']) for r in allrows])@np.stack([interaction(r['cue'],r['bound']) for r in allrows]).T-np.stack([interaction(r['cue'],r['sham']) for r in allrows])@np.stack([interaction(r['cue'],r['sham']) for r in allrows]).T)));assert gram<1e-10
    template=Receiver(width,receiver_seed,centered=centered);teacher=Receiver(width,receiver_seed,centered=centered);teacher.trees[1]=deepcopy(template.trees[1]);tg=torch.Generator().manual_seed(receiver_seed+330019);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=tg)*(.9/(width/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:]);assert torch.equal(t.w_syn[:,:64],template.trees[1].w_syn[:,:64])
    targets=[measured_voltage(t,physical_input(r['cue'],r['teacher'])) for r in train];ticks=16;truth=[teacher.episode(r['cue'],r['teacher'],ticks=ticks) for r in pairs];vh=[measured_voltage(t,physical_input(r['cue'],r['teacher'])) for r in pairs];physical=len(pairs)*ticks;branch_ticks=len(train)+len(pairs);arms={}
    for mode in ('bound','flat','sham','aligned'):
        receiver=Receiver(width,receiver_seed,centered=centered)
        if mode=='aligned':receiver.trees[1]=recode_tree(receiver.trees[1],perm,sign)
        tree=receiver.trees[1];prefix=tree.w_syn[:,:64].clone();alpha=pin(tree.alpha);cascade=pin(tree.w_branch_cascade);initial=receiver.theta()
        xs=[physical_input(r['cue'],r[mode]) for r in train]
        def measure():
            nonlocal physical,branch_ticks
            vals=[measured_voltage(tree,physical_input(r['cue'],r[mode])) for r in pairs];branch_ticks+=len(vals)
            pred=[receiver.episode(r['cue'],r[mode],ticks=ticks) for r in pairs];physical+=len(pairs)*ticks
            spike=np.stack([r['spikes'][:,1,0] for r in pred]);ts=np.stack([r['spikes'][:,1,0] for r in truth]);mesh=np.stack([r['mesh'] for r in pred]);tm=np.stack([r['mesh'] for r in truth]);ds=spike[::2]-spike[1::2];dt=ts[::2]-ts[1::2];dm=mesh[::2]-mesh[1::2];td=tm[::2]-tm[1::2]
            return dict(voltage_mse=float(np.mean([float((a-b).square().mean()) for a,b in zip(vals,vh)])),spike_hamming=float(np.mean(spike!=ts)),mesh_mse=float(np.mean((mesh-tm)**2)),contrast_spike_mse=float(np.mean((ds-dt)**2)),contrast_mesh_mse=float(np.mean((dm-td)**2)),learner_distinct=int(sum(bool(np.any(a)) for a in ds)),teacher_distinct=int(sum(bool(np.any(a)) for a in dt)))
        prior=measure();updates=0;last=0.
        for epoch in range(12):
            for x,y in zip(xs,targets):loss,changed=train_branch(tree,x,y,eta=.005);updates+=changed;last=loss;branch_ticks+=1
        after=measure();assert torch.equal(tree.w_syn[:,:64],prefix) and pin(tree.alpha)==alpha and pin(tree.w_branch_cascade)==cascade and initial[:5]==receiver.theta()[:5] and initial[8:]==receiver.theta()[8:]
        arms[mode]=dict(before=prior,after=after,updated_elements=updates,last_train_loss=last)
    assert n.initial==n.pins();return dict(seed=seed,width=width,receiver_seed=receiver_seed,centered=centered,qualified=True,train=len(train),held=len(held),physical_ticks=physical,branch_ticks=branch_ticks,whole_gram_delta=gram,arms=arms)

if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();torch.set_num_threads(1);rows=[]
    for seed,width in ((33101,256),(33111,512)):
        n=Native(a.assets,seed)
        for rseed in (33151,33171):
            for centered in (False,True):
                r=run(seed,width,rseed,n,centered);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual local branch voltage credit, independent raw sensor teacher, fixed and recoding-aligned sham, actual isolated spike/mesh held',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
