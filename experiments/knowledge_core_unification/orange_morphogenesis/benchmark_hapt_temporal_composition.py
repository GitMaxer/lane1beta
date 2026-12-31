"""M303 independent real inertial source temporal generalization (UCI HAPT).
Four contiguous 38-sample windows (.76 s at 50 Hz) from actual transition
recording incl adjacent measured states. Different modality and separate
scope from KIT. 42 resampled elements + 5 observable motion statistics;
no activity label or actor ID passed into the predictor. Compare equal
one FIT source transition per sequence vs full three, direct, persistence.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA
from .grouped_derived_field import GroupedDerivedField
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

def sequences(events,users):
    out=[]
    for (u,a),r in sorted(events.items()):
        if u not in users:continue
        raw=np.concatenate((r['before'],r['motion'],r['after']));n=38;left=int(np.clip(len(r['before'])+len(r['motion'])//2-2*n,0,max(0,len(raw)-4*n)))
        if len(raw)<4*n:continue
        def state(x):
            v=x.copy();v[:,3:]/=2.;y=np.stack([np.interp(np.linspace(0,len(v)-1,7),np.arange(len(v)),v[:,j]) for j in range(6)],axis=1).ravel();acc=np.linalg.norm(v[:,:3],axis=1);gyro=np.linalg.norm(v[:,3:],axis=1);extra=[acc.mean(),acc.std(),gyro.mean(),gyro.std(),np.linalg.norm(np.diff(v[:,:3],axis=0),axis=1).mean()];return np.tanh(np.r_[y,extra])
        s=np.stack([state(raw[left+j*n:left+(j+1)*n]) for j in range(4)]);assert s.shape==(4,47);out.append(dict(group=str(u),pin=sha256((r['source']+':observed-temporal-'+str(left)).encode()).hexdigest(),values=s))
    return out

def run(seed,seq):
    rng=np.random.default_rng(seed);G=np.array([s['group'] for s in seq]);groups=list(rng.permutation(np.unique(G)));n=len(groups);sets=[groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):]];fi=[];ca=[]
    for ids,gs in ((fi,sets[0]),(ca,sets[1])):
        for g in gs:ids.extend(rng.permutation(np.flatnonzero(G==g))[:4].tolist())
    he=np.flatnonzero(np.isin(G,sets[2]));scope='hapt-inertial-compose';context='observed-38sample-50hz-v1';preds=('next-window','two-windows','three-windows');entries=[];identities=['sensor'];selected=set();by={k:[] for k in preds}
    def enc(v):
        f={};level={}
        for j,z1 in enumerate(v):f[LABELS[j]]=[max(-float(z1),0),1-abs(float(z1)),max(float(z1),0)];level[LABELS[j]]=int(np.floor(63*abs(z1)))
        return f,level
    for part,ids in [('fit',fi),('validate',ca)]:
        for i in ids:
            r=seq[i];z=r['values'];phase=int(rng.integers(3))
            for k,edges in ((preds[0],((0,1),(1,2),(2,3))),(preds[1],((0,2),)),(preds[2],((0,3),))):
                for a,b in edges:
                    key='hapt-'+sha256((r['pin']+':'+str(a)+':'+str(b)).encode()).hexdigest();identities.append(key);f,fl=enc(z[a]);t,tl=enc(z[b]);entries.append((k,event(key,r['group'],key,k,'sensor',partition=part,scope=scope,context=context,time=int(i)*4+a,before=f,after=t,before_levels=fl,after_levels=tl)))
                    if k==preds[0] and a==phase:selected.add(key)
    core=ExperienceCore(KnowledgeBody('hapt-compose-v1',identities,{k:('prior','future') for k in preds},deep_limit=4096),'hapt-compose',scope=scope);r=[]
    for start in range(0,len(entries),256):r.extend(x.receipt for x in core.revise(tuple(v for _,v in entries[start:start+256]),expected_digest=core.digest()))
    for (k,_),receipt in zip(entries,r):by[k].append(receipt)
    assert len(r)==len(entries);g=core.digest();kw=dict(expected_generation=g,scope=scope,context=context);full={k:GroupedDerivedField(core,tuple(v),predicate=k,**kw) for k,v in by.items()};single_r=tuple(v for v in by[preds[0]] if v[0] in selected)
    # Receipts use canonical source identity, assert exact equal packet budget.
    if len(single_r)!=len(fi)+len(ca):
        _,body=core.views();single_r=tuple(v for v in by[preds[0]] if body._active[v[0]][1].event in selected)
    assert len(single_r)==len(fi)+len(ca);single=GroupedDerivedField(core,single_r,predicate=preds[0],**kw);z=np.stack([seq[i]['values'] for i in he]);q=z[:,0];_,ix,count=np.unique(G[he],return_inverse=True,return_counts=True);w=1./count[ix];p=q.copy();s=q.copy();result={}
    def mse(x,y):return float(np.average(np.mean((x-y)**2,axis=1),weights=w))
    for j,k in enumerate(preds,1):
        p=full[preds[0]].predict(core,p,expected_generation=g);s=single.predict(core,s,expected_generation=g);d=full[k].predict(core,q,expected_generation=g);result[str(j)]=dict(recursive_full=mse(p,z[:,j]),recursive_equal=mse(s,z[:,j]),direct=mse(d,z[:,j]),persistence=mse(q,z[:,j]))
    return dict(seed=seed,groups=[len(x) for x in sets],held_sequences=len(he),fit_sequences=len(fi),cal_sequences=len(ca),source_receipts=len(r),equal_source_count=len(single_r),direct_source_counts=[len(by[k]) for k in preds],horizons=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ev,users=load(a.assets/'hapt'/'hapt.zip');seq=sequences(ev,users);panels=[]
    for seed in (303101,303111,303121):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual independent HAPT inertial temporal composition, observed continuous windows, source-current HKB, participant-held matched source budget',source='https://doi.org/10.24432/C54G7M',license='CC BY 4.0',archive_sha=HAPT_SHA,total_sequences=len(seq),participants=len(users),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
