"""Detached chronological W-read residual accounting on actual native receipts.

Unlike ONSET input/common-mode suppression, only candidate final W update
features are residualized, with raw inference reads and stock error frozen.
A same-angle random within-ONSET tangent is a control. No native weights
installed; other vocabulary columns stay unspecified, so report conservative
winner certificates only for hypothetical changes to the six probe columns.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from .wave21_analyze import load
from .wave21_native import WORDS

def transform(v,mean,fraction,rng=None):
    n=np.linalg.norm(v);m=np.linalg.norm(mean)
    if n<1e-12 or m<1e-12:return v.copy(),0.
    u=mean/m;x=v/n;z=x-fraction*u*float(u@x);zn=np.linalg.norm(z)
    if zn<1e-12:return v.copy(),0.
    z=z/zn;cos=float(np.clip(x@z,-1.,1.));angle=float(np.arccos(cos))
    if rng is not None:
        q=rng.normal(size=len(v));q*=np.abs(v)>1e-10;q-=x*float(q@x);qn=np.linalg.norm(q)
        if qn<1e-12:return v.copy(),0.
        z=x*cos+q/qn*math.sqrt(max(0.,1-cos*cos))
    return n*z,angle

def audit(native,trace):
    T,F,ids=load(trace);gate=[r for r in F if r['stage']=='gate'and r['pos']==0];cases={r['prompt']:r for r in native['cases']};col={t:i for i,t in enumerate(ids)};target=[col[ids[WORDS.index(cases[r['prompt']]['answer'])]]for r in gate];X=np.asarray([r['read']for r in gate]);W0=np.asarray(T[0]['w_before']);W1=np.asarray(T[-1]['w_after']);stock=X@W1.T
    data=[];coverage=0;closure=0.
    for r in T:
        d=np.asarray(r['w_after'])-np.asarray(r['w_before']);v=np.asarray(r['read']);norm=float(v@v)
        if norm<1e-12:coeff=np.zeros(len(ids))
        else:coeff=d@v/norm
        residual=np.linalg.norm(d-np.outer(coeff,v));closure=max(closure,float(residual));coverage+=int(residual<1e-5)
        data.append((r,d,v,coeff))
    def evaluate(W):
        s=X@W.T;out=[]
        for i,r in enumerate(gate):
            y=target[i];rival=max(s[i,k]for k in range(len(ids))if k!=y);full_max=r['score']['probe'][str(ids[y])]['score']-r['score']['probe'][str(ids[y])]['margin'];out.append(dict(split=cases[r['prompt']]['split'],margin=float(s[i,y]-rival),probe_correct=bool(s[i,y]>rival+1e-7),certified_against_unchanged_unprobed=bool(s[i,y]>max(rival,full_max)+1e-5)))
        return {k:dict(n=sum(q['split']==k for q in out),probe_correct=sum(q['probe_correct']for q in out if q['split']==k),certificate=sum(q['certified_against_unchanged_unprobed']for q in out if q['split']==k),median_margin=float(np.median([q['margin']for q in out if q['split']==k])))for k in ('cal_train','old_train')}
    arms={'stock':evaluate(W1)}
    for frac in (.25,.5,.75):
        for mode in ('residual','angle_sham'):
            W=W0.copy();mean=np.zeros(X.shape[1]);count=0;angles=[];rng=np.random.default_rng(native['seed']+519)
            for r,d,v,coeff in data:
                # Preserve observed actual delta and replace only rank-one
                # component; rounded closure remains in both arms. No future
                # read (teacher or held) defines the running reference.
                if r['onset']and r['eventful']and count>=8:
                    w,angle=transform(v,mean,frac,rng if mode=='angle_sham'else None);W+=d+np.outer(coeff,w-v);angles.append(angle)
                else:W+=d
                if r['onset']and r['eventful']:
                    mean+=v/max(1e-12,np.linalg.norm(v));count+=1
            arms[f'{mode}_{frac}']=dict(evaluate(W),mean_angle=float(np.mean(angles)),W_update_net=float(np.linalg.norm(W-W0)))
    return dict(seed=native['seed'],status='detached_frozen_teacher_reads_no_native_write',native_ticks_added=0,rank1_rows=coverage,total=len(T),max_rank1_roundoff=closure,stock_reconstructed_max=float(np.max(abs(W0+sum((x[1]for x in data),np.zeros_like(W0))-W1))),arms=arms)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=audit(json.loads(a.native.read_text()),a.trace);a.out.write_text(json.dumps(r,indent=2)+'\n');print(r)
