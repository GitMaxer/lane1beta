"""M127 nonlinear paired physical domain discovery.
Actual disjoint recording windows are positive pairs. Unlabelled FIT
IIC-style mutual information, optional same-source different-recording
negative MI penalty; source group never an inference feature. Sham
positive pairs mismatched within source. Independent CAL selects K by
excess hard-cluster MI, HELD action labels audit only.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import mismatch,mutual_information
from .latent_physical_domains import ari

def soft_mi(a,b):
    joint=a.T@b;joint=(joint+joint.T)*.5;joint=joint/joint.sum()
    prod=joint.sum(1)[:,None]*joint.sum(0)[None,:]
    return (joint*(torch.log(joint.clamp_min(1e-12))-torch.log(prod.clamp_min(1e-12)))).sum()

def fit(x,y,g,k,mode,seed,epochs=180):
    torch.manual_seed(seed);a=torch.as_tensor(x,dtype=torch.float32);b=torch.as_tensor(y,dtype=torch.float32)
    model=nn.Sequential(nn.Linear(x.shape[1],96),nn.GELU(),nn.Linear(96,48),nn.GELU(),nn.Linear(48,k))
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.001)
    for epoch in range(epochs):
        p=torch.softmax(model(a),dim=1);q=torch.softmax(model(b),dim=1)
        ix=torch.as_tensor(mismatch(g,seed+epoch),dtype=torch.long)
        pos=q[ix] if mode=='sham' else q
        mi=soft_mi(p,pos);neg=soft_mi(p,q[ix]);m=(p.mean(0)+q.mean(0))*.5;entropy=-(m*torch.log(m.clamp_min(1e-12))).sum()
        loss=-mi-.04*entropy+( .4*neg if mode=='contrast' else 0.)
        opt.zero_grad();loss.backward();opt.step()
    return model

def predict(model,x):
    with torch.no_grad():return model(torch.as_tensor(x,dtype=torch.float32)).argmax(1).numpy()

def run(seed,cache,users):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:27],'held':u[27:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows)
        x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1))
        return x,y,np.asarray([p for p,a in rows]),np.asarray([a for p,a in rows])
    x,y,g,_=pack('fit');a,b,gc,_=pack('cal');h,j,gh,labels=pack('held')
    allx=np.concatenate((x,y));mu=allx.mean(0);sd=allx.std(0);scale=np.maximum(sd,max(1e-8,float(np.median(sd))*1e-3))
    def norm(z):return np.clip((z-mu)/scale,-8,8)
    x,y,a,b,h,j=map(norm,(x,y,a,b,h,j));nulls=[mismatch(gc,seed+500+i) for i in range(4)];heldnulls=[mismatch(gh,seed+700+i) for i in range(4)]
    results={}
    for mode in ('plain','contrast','sham'):
        best=None;options=[]
        for k in (4,8,12,16,24):
            model=fit(x,y,g,k,mode,seed+k);l=predict(model,a);r=predict(model,b);active=min(len(np.unique(l)),len(np.unique(r)))
            if active<2:continue
            mi=mutual_information(l,r,k);null=float(np.mean([mutual_information(l,r[p],k) for p in nulls]));score=mi-null-.02*k-.05*(k-active)
            options.append(dict(k=k,active=active,score=score,mi=mi,null=null))
            if best is None or score>best[0]:best=(score,k,model,active,mi,null)
        if best is None:results[mode]=dict(qualified=False,options=options);continue
        score,k,model,active,mi,null=best;l=predict(model,h);r=predict(model,j);hm=mutual_information(l,r,k);hn=float(np.mean([mutual_information(l,r[p],k) for p in heldnulls]))
        results[mode]=dict(qualified=True,k=k,cal_active=active,cal_excess_mi=mi-null,held_excess_mi=hm-hn,held_pair_ari=ari(l,r),held_pair_exact=float(np.mean(l==r)),held_action_ari_window0=ari(l,labels),held_action_ari_window1=ari(r,labels),held_active_clusters=len(np.unique(l)),options=options,held_count=len(l))
    return dict(seed=seed,participants={k:len(v) for k,v in parts.items()},results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (124101,124111,124121):
        if any(v['seed']==seed for v in out):continue
        z=run(seed,cache,users);out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='nonlinear IIC physical paired discovery, same-source mismatched negative, no action input to FIT/CAL; HELD audit only',source='https://doi.org/10.24432/C5HK59',method_source='https://arxiv.org/abs/1807.06653',archive_sha=WISDM_SHA,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
