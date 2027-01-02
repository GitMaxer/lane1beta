"""Actual contiguous same-activity triples, 2 s accelerometer windows."""
import argparse,json,zipfile
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from .prepare_chain_shards import file_hash
from . import benchmark_multichart_acquisition as mh
from . import prepare_pamap2_sync as pm
from .benchmark_wisdm_interspace import weights,moments
from .temporal_atlas import fit_temporal,validate_times

SEEDS={'MHEALTH':(29009,29021,29027,29033,29059,29063),'PAMAP2':(29101,29123,29129,29131,29137,29147)}

def extract(path,dataset):
    M=dataset=='MHEALTH';expected=mh.MHEALTH_SHA if M else pm.PAMAP2_SHA
    if file_hash(path)!=expected:raise ValueError('archive SHA')
    actors=range(1,11)if M else range(101,109);activities=range(1,13)if M else pm.ACTIVITIES;W=100 if M else 200;desc=mh.descriptor if M else pm.descriptor
    rows=[]
    with zipfile.ZipFile(path)as z:
        for actor in actors:
            p=f'MHEALTHDATASET/mHealth_subject{actor}.log'if M else f'PAMAP2_Dataset/Protocol/subject{actor}.dat'
            with z.open(p)as f:
                a=np.loadtxt(f,usecols=(23,0,1,2,5,6,7,14,15,16)if M else(0,1,4,5,6,21,22,23,38,39,40))
            if M:
                # loadtxt preserves explicit usecols order.
                labels=a[:,0].astype(int);t=np.arange(len(a));v=a[:,1:];valid=np.isfinite(a).all(1);delta=1
            else:
                t=a[:,0];labels=a[:,1].astype(int);v=a[:,2:];valid=np.isfinite(a).all(1);delta=.01
            for act in activities:
                idx=np.flatnonzero(valid&(labels==act));split=np.flatnonzero((np.diff(idx)!=1)|(abs(np.diff(t[idx])-delta)>.005))+1 if len(idx)>1 else []
                starts=[int(run[j])for run in np.split(idx,split)for j in range(0,len(run)-3*W+1,3*W)]
                if not starts:continue
                for j in np.asarray(starts)[np.linspace(0,len(starts)-1,min(4,len(starts)),dtype=int)]:
                    times=validate_times(tuple(map(int,(j,j+W,j+2*W))),W)
                    assert valid[j:j+3*W].all()and np.all(labels[j:j+3*W]==act)and np.max(abs(np.diff(t[j:j+3*W])-delta))<=.005
                    triples=np.stack([np.stack([desc(v[k:k+W,i:i+3])for i in(0,3,6)])for k in times])
                    rows.append((actor,act,int(j),triples))
    common=tuple(act for act in activities if all(any(r[0]==u and r[1]==act for r in rows)for u in actors))
    return [r for r in rows if r[1]in common],common,W

def prepare(mhealth,pamap2,out):
    out.mkdir(parents=True,exist_ok=True);cases=[];sources={}
    for dataset,path in [('MHEALTH',mhealth),('PAMAP2',pamap2)]:
        rows,acts,step=extract(path,dataset);actors=sorted(set(r[0]for r in rows));sources[dataset]=dict(archive_sha=file_hash(path),triples=len(rows),activities=acts,step_samples=step)
        for seed in SEEDS[dataset]:
            rng=np.random.default_rng(seed);a=rng.permutation(actors);f,c,h=(a[:5],a[5:8],a[8:])if dataset=='MHEALTH'else(a[:4],a[4:6],a[6:]);known=rng.permutation(acts)[:max(2,len(acts)*2//3)]
            stem=f'{dataset}-{seed}';meta=dict(dataset=dataset,seed=seed,fit=list(map(int,f)),cal=list(map(int,c)),held=list(map(int,h)),known=list(map(int,known)))
            for part,groups in [('fit',f),('cal',c),('held',h)]:
                rr=[r for r in rows if r[0]in groups and (part=='held'or r[1]in known)];x=np.asarray([r[3]for r in rr]);g=np.asarray([r[0]for r in rr]);act=np.asarray([r[1]for r in rr]);ids=np.asarray([f'{r[0]}:{r[1]}:{r[2]}'for r in rr]);p=out/f'{stem}-{part}.npz'
                np.savez(p,x=x if part!='held'else x[:,0],g=g,act=act,ids=ids);meta[part+'_path']=p.name;meta[part+'_sha']=file_hash(p)
                if part=='held':
                    p=out/f'{stem}-audit.npz';np.savez(p,x=x[:,1:],ids=ids);meta['audit_path']=p.name;meta['audit_sha']=file_hash(p)
            cases.append(meta)
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.temporal-atlas.v1',sources=sources,cases=cases),sort_keys=True,indent=2))

def load(root,m,p):
    path=root/m[p+'_path'];assert file_hash(path)==m[p+'_sha']
    with np.load(path,allow_pickle=False)as f:return {k:f[k]for k in f.files}

def evaluate(root,m):
    F,C,H=(load(root,m,p)for p in ('fit','cal','held'));assert all(set(a['g']).isdisjoint(b['g'])for a,b in ((F,C),(F,H),(C,H)));models={};preds=[];digest=sha256()
    for role in range(3):
        x=F['x'][:,:,role];cx=C['x'][:,:,role];hx=H['x'][:,role];_,sy=moments(x[:,2],weights(F['g']))
        cw=weights(C['g']);base=np.mean(((cx[:,0]-cx[:,2])/sy)**2,axis=1)
        for kind in ('direct','direct_rank2_residual','shared','ordered_residual'):
            st=perf_counter();f=fit_temporal(x,F['g'],kind);fit_ms=(perf_counter()-st)*1000
            if kind=='shared':models[role]=(f,fit_ms)
            for name,rev in ((kind,False),(kind+'_reversed',True))if kind=='ordered_residual'else((kind,False),):
                st=perf_counter();p=f.predict(hx,reverse=rev);elapsed=(perf_counter()-st)*1000;cal=f.predict(cx[:,0],reverse=rev);loss=np.mean(((cal-cx[:,2])/sy)**2,axis=1);gain=1-float(cw@loss)/max(float(cw@base),1e-12);digest.update(p.tobytes());preds.append((role,name,p,sy,f.model_bytes,fit_ms,elapsed,gain,False))
        preds.append((role,'persistence',hx,sy,0,0.,0.,0.,False));digest.update(hx.tobytes())
    commitment=digest.hexdigest();A=load(root,m,'audit');assert np.array_equal(H['ids'],A['ids']);rows=[]
    for role in range(3):
        sy=moments(F['x'][:,2,role],weights(F['g']))[1];hx=H['x'][:,role];mid=A['x'][:,0,role];preds.extend(((role,'observed_mid_persistence',mid,sy,0,0.,0.,None,True),(role,'observed_velocity',2*mid-hx,sy,0,0.,0.,None,True)))
        f,fitms=models[role];st=perf_counter();pred=f.predict(mid,one_step=True);elapsed=(perf_counter()-st)*1000;preds.append((role,'observed_mid_one_step',pred,sy,f.model_bytes,fitms,elapsed,None,True))
    for role,name,p,sy,b,fit_ms,elapsed,gain,extra in preds:
        truth=A['x'][:,1,role];e=np.mean(((p-truth)/sy)**2,axis=1)
        for scope in ('known','held_activity'):
            known=np.isin(H['act'],m['known']);mask=known if scope=='known'else~known;w=weights(H['g'][mask]);rows.append(dict(dataset=m['dataset'],seed=m['seed'],role=role,model=name,scope=scope,model_bytes=b,fit_ms=fit_ms,query_ms=elapsed,cal_gain=gain,cal_qualified=gain is not None and gain>=.05,extra_observed_mid=extra,held_rows=int(mask.sum()),held_rms=float(np.sqrt(w@e[mask])),fit_observed_rows=len(F['g'])*3,held_input_rows=len(H['g'])*(2 if extra else 1),execution_permitted=False))
    return dict(prediction_commitment=commitment,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--pamap2',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.pamap2:prepare(a.mhealth,a.pamap2,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[evaluate(a.shards,v)for v in m['cases']];print(json.dumps(dict(manifest=m,cases=cases),sort_keys=True,allow_nan=False))
