"""Wave18H2: learn source-independent common mode deletion inside phase space.

A large shared ONSET vector may make all newly learned token columns compete
through the same feature. Remove one *observed source-independent* direction
within the existing phase mask, never an externally chosen token or role. The
read and transpose credit share the same symmetric projector. Mechanical CAL
uses independent source groups, never answer labels or free predictions.
"""
import contextlib,weakref
from functools import wraps
import numpy as np
import torch
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from .projection import typed_mask,scoped as phase_scope
from .learned import require

def axis(reads,groups,mask):
    x=np.asarray(reads,float)*mask;ids=tuple(sorted(set(groups),key=repr))
    require(len(ids)>=3 and len(x)==len(groups) and x.shape[1]==len(mask) and np.isfinite(x).all(),'actual source-disjoint FIT reads')
    means=np.stack([x[[g==k for g in groups]].mean(0) for k in ids])
    u=means.mean(0);require(np.linalg.norm(u)>1e-10,'observed common mode');u/=np.linalg.norm(u)
    return u

def project(x,u):
    x=np.asarray(x,float);return x-(x@u)[...,None]*u

def score(reads,groups,mask,u):
    x=np.asarray(reads,float)*mask;z=project(x,u);G=tuple(sorted(set(groups),key=repr));require(len(G)>=3,'separate observed CAL groups')
    mu=np.stack([x[[g==k for g in groups]].mean(0) for k in G]);mz=np.stack([z[[g==k for g in groups]].mean(0) for k in G]);i,j=np.triu_indices(len(G),1)
    b=float(np.sum((mu[i]-mu[j])**2));after=float(np.sum((mz[i]-mz[j])**2));require(b>1e-12,'nondegenerate actual source differences')
    e=float(np.sum(x*x));ez=float(np.sum(z*z));require(e>1e-12 and ez>1e-12,'event energy')
    wi=sum(float(np.sum((x[[g==k for g in groups]]-mu[i])**2))for i,k in enumerate(G))
    wz=sum(float(np.sum((z[[g==k for g in groups]]-mz[i])**2))for i,k in enumerate(G))
    return dict(between_retained=after/b,energy_retained=ez/e,relative_contrast_gain=(after/ez)/(b/e),within_retained=wz/max(wi,1e-12),phase_rank_removed=1)

def calibrate(reads,groups,fit,cal,mask,seed):
    X=np.asarray(reads,float);fit_ids=[i for i,g in enumerate(groups)if g in fit];cal_ids=[i for i,g in enumerate(groups)if g in cal]
    require(not set(fit)&set(cal),'independent source groups')
    f=X[fit_ids];fg=[groups[i]for i in fit_ids];c=X[cal_ids];cg=[groups[i]for i in cal_ids];u=axis(f,fg,mask)
    controls=[]
    for s in (101,103,107,109,113):
        v=np.random.default_rng(seed+s).normal(size=len(mask))*mask;v/=np.linalg.norm(v);controls.append(score(c,cg,mask,v))
    m=score(c,cg,mask,u);baseline=float(np.median([r['relative_contrast_gain']for r in controls]))
    qualified=m['between_retained']>=.90 and m['energy_retained']>=.10 and m['relative_contrast_gain']>=max(1.15,baseline+.05)
    return u,dict(cal=m,fit=score(f,fg,mask,u),controls=controls,qualified=bool(qualified),baseline_median=baseline)

@contextlib.contextmanager
def scoped(seed,u,mode,receipt):
    """Actual ONSET phase control provides the same rank-one symmetric operator
    to native decoder read and native learning. STOP unchanged. No token mask.
    """
    mask=typed_mask(seed);u=np.asarray(u,float)
    require(mode in ('centered','sham','stock')and u.shape==mask.shape and np.max(abs(u[~mask]))<1e-9 and abs(np.linalg.norm(u)-1)<1e-9,'qualified ONSET direction')
    state=weakref.WeakKeyDictionary()
    with phase_scope('phase_split',seed,receipt):
        pred=SpikingLanguageLoop.predict;dec=SpikingLanguageLoop.decoder_input
        @wraps(pred)
        def predict(self,cortical_out,token_ids,mode=None):
            phase=getattr(cortical_out,'language_onset',None)
            if type(phase)is bool:state[self]=phase
            return pred(self,cortical_out,token_ids,mode)
        @wraps(dec)
        def decode(self,vector):
            v=dec(self,vector)
            if state.get(self) is not True:return v
            a=torch.as_tensor(u,dtype=v.dtype,device=v.device)
            z=v if mode=='stock' else v-(v@a).unsqueeze(-1)*a
            receipt.append(dict(kind='actual_onset_decode',mode=mode,input_norm=float(v.detach().float().norm()),output_norm=float(z.detach().float().norm()),dot_before=float((v@a).detach().float().norm()),dot_after=float((z@a).detach().float().norm())))
            return z
        SpikingLanguageLoop.predict=predict;SpikingLanguageLoop.decoder_input=decode
        try:yield
        finally:SpikingLanguageLoop.predict=pred;SpikingLanguageLoop.decoder_input=dec

def audit(path,seed):
    import json
    from hashlib import sha256
    rows=[];expected=[];i=0
    for line in path.read_text().splitlines():
        r=json.loads(line)
        if r['kind']=='train_begin':
            expected=[];i=0
            for p in r['pairs']:expected.extend(((tuple(p['stimulus']),True),(tuple(p['stimulus']),False)))
        elif r['kind']=='teacher':
            g,phase=expected[i];i+=1;require(r['onset']==phase,'observed phase')
            if phase and r['eventful']:rows.append((g,r['read']))
        elif r['kind']=='train_end':require(i==len(expected),'complete native teacher scope')
    G=sorted({g for g,_ in rows},key=lambda g:sha256(str(g).encode()).hexdigest());fit=set(G[:len(G)//2]);cal=set(G[len(G)//2:])
    return calibrate([r for _,r in rows],[g for g,_ in rows],fit,cal,typed_mask(seed+291),seed)
if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();u,r=audit(a.trace,a.seed);r.update(scope='existing_exposed_calibration_exploratory',native_ticks_added=0,live_write=False);a.out.write_text(json.dumps(r,indent=2));print(r)
