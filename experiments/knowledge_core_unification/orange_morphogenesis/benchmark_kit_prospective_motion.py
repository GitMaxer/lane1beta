"""M194 actual human caption and measured first one second -> next one
second physical effect. Caption describes recorded whole motion, not
an experimentally delivered command. Future raw frames never enter cue.
Separate subject groups, equal-budget deranged text control.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit

def motion(r):
    t=r['time']-r['time'][0];a=r['angles'];p=r['position'];rot=r['rotation']
    pre=np.flatnonzero(t<1.);post=np.flatnonzero((t>=1.)&(t<2.))
    if len(pre)<8 or len(post)<8 or t[-1]<1.95:return None
    def desc(ix):
        zz=a[ix];dp=np.diff(p[ix],axis=0)/np.diff(t[ix])[:,None]/1000.;da=np.arctan2(np.sin(np.diff(zz,axis=0)),np.cos(np.diff(zz,axis=0)))/np.diff(t[ix])[:,None]
        return np.concatenate((np.sin(zz).mean(0),np.cos(zz).mean(0),np.sin(zz).std(0),np.cos(zz).std(0),np.tanh(da.mean(0)/4),np.tanh(np.abs(da).mean(0)/4),[np.mean(p[ix,2])/1000.,np.tanh(np.linalg.norm(dp[:,:2],axis=1).mean()),np.tanh(dp[:,2].mean()),np.tanh(np.abs(dp[:,2]).mean())]))
    x=desc(pre);target=desc(post)-x
    # Fixed real-time windows; no global duration or future pose at input.
    return x,target

def run(seed,rs,cache):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=max(1,int(.6*len(groups)));nc=max(1,int(.2*len(groups)))
    sets=[set(groups[:nf]),set(groups[nf:nf+nc]),set(groups[nf+nc:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('fit','cal','held'),sets)}
    fi,ca,he=(split[k] for k in ('fit','cal','held'))
    if min(map(len,split.values()))<5:return dict(seed=seed,qualified=False,counts={k:len(v) for k,v in split.items()})
    xx=np.stack([r['pre'] for r in rs]);yy=np.stack([r['effect'] for r in rs])
    xm=xx[fi].mean(0);xs=np.maximum(xx[fi].std(0),.05);_,_,vt=np.linalg.svd((xx[fi]-xm)/xs,full_matrices=False)
    xp=(xx-xm)/xs@vt[:min(16,len(fi)-1)].T
    ys=np.maximum(yy[fi].std(0),.025);Y=yy/ys
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    def cr(k):return [(i,q) for i in split[k] for q in caps[i]]
    A,B,C=(cr(k) for k in ('fit','cal','held'))
    if min(map(len,(A,B,C)))<8:return dict(seed=seed,qualified=False)
    ai,bi,ci=(np.array([i for i,q in z]) for z in (A,B,C));wt=np.sqrt([1/len(caps[i]) for i in ai]);yt=Y[ai]*wt[:,None]
    vx=sorted({v for _,q in A for v in cache[q]['bpe']});vi={v:i for i,v in enumerate(vx)};df=np.zeros(len(vx))
    for _,q in A:
        for t in set(cache[q]['bpe']):df[vi[t]]+=1
    idf=np.log((len(A)+1)/(df+1))+1
    H=np.stack([np.random.default_rng(seed+104729*int(t)).choice((-1.,1.),size=512) for t in vx])
    def cue(q,mode):
        if mode not in ('bpe_tfidf','bpe_hdc512'):return np.asarray(cache[q][mode])
        v=np.zeros(len(vi))
        for t in cache[q]['bpe']:
            if t in vi:v[vi[t]]+=1
        v*=idf
        if mode=='bpe_hdc512':v=v@H
        return unit(v) if np.linalg.norm(v)>0 else v
    def norm(a):return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    def score(p,idx):
        t=Y[idx];e=np.mean((p-t)**2,axis=1);den=np.maximum(np.mean(t*t,axis=1),1e-9)
        cosine=np.sum(norm(p)*norm(t),axis=1)
        return dict(n=len(idx),mse=float(np.mean(e)),relative_mse=float(np.mean(e/den)),mean_cosine=float(np.mean(cosine)),positive_direction=int(np.sum(cosine>0)),per_case_mse=[float(v) for v in e])
    def rbf(x,y):
        d=np.maximum(np.sum(x*x,axis=1)[:,None]+np.sum(y*y,axis=1)[None,:]-2*x@y.T,0)
        return np.exp(-d/scale)
    scale=max(float(np.median(np.sum((xp[fi][:,None]-xp[fi][None,:])**2,axis=2))),1e-8)
    Kx=rbf(xp[ai],xp[ai]);Bx=rbf(xp[bi],xp[ai]);Cx=rbf(xp[ci],xp[ai])
    choices=(.05,.2,1.,5.)
    def fit(K,lam):return np.linalg.solve(K*wt[:,None]*wt[None,:]+lam*np.eye(len(A)),yt)
    def predict(K,v):return (K*wt[None,:])@v
    l=min(choices,key=lambda l:score(predict(Bx,fit(Kx,l)),bi)['mse']);base=score(predict(Cx,fit(Kx,l)),ci)
    zero=score(np.zeros_like(Y[ci]),ci)
    models={}
    # Real captions from different measured motion clips, deterministic
    # derangement at source level, same source and per-clip sample weight.
    shuffle=list(rng.permutation(fi));mis=dict(zip(shuffle,shuffle[1:]+shuffle[:1]))
    a_wrong=[caps[mis[i]][j%len(caps[mis[i]])] if caps[mis[i]] else q for j,(i,q) in enumerate(A)]
    hshuffle=list(rng.permutation(he));hmis=dict(zip(hshuffle,hshuffle[1:]+hshuffle[:1]))
    c_wrong=[caps[hmis[i]][j%len(caps[hmis[i]])] if caps[hmis[i]] else q for j,(i,q) in enumerate(C)]
    for mode in ('native64','native_position64','hdc512','bpe_tfidf','bpe_hdc512'):
        at=np.stack([cue(q,mode) for i,q in A]);bt=np.stack([cue(q,mode) for i,q in B]);ct=np.stack([cue(q,mode) for i,q in C]);aw=np.stack([cue(q,mode) for q in a_wrong]);cw=np.stack([cue(q,mode) for q in c_wrong])
        Aq=at@at.T;Bq=bt@at.T;Cq=ct@at.T
        # Context-specific multiplicative kernel is a distributed binding:
        # physical context and linguistic geometry coactivate shared memory.
        combos={'text':(0.,1.,0.),'additive':(.5,.5,0.),'bound':(.4,.2,.4),'bound_only':(0.,0.,1.)}
        def combine(x,q,b):return b[0]*x+b[1]*q+b[2]*x*q
        opt={}
        for name,b in combos.items():
            K=combine(Kx,Aq,b);KB=combine(Bx,Bq,b);KC=combine(Cx,Cq,b)
            lam=min(choices,key=lambda l:score(predict(KB,fit(K,l)),bi)['mse']);W=fit(K,lam)
            cal=score(predict(KB,W),bi);real=score(predict(KC,W),ci)
            S=combine(Kx,aw@aw.T,b);SC=combine(Cx,ct@aw.T,b);sham=score(predict(SC,fit(S,lam)),ci)
            wrong=score(predict(combine(Cx,cw@at.T,b),W),ci)
            opt[name]=dict(lambda_cal=lam,cal=cal,held=real,train_deranged=sham,query_deranged=wrong)
        selected=min(opt,key=lambda name:opt[name]['cal']['mse'])
        models[mode]=dict(selected=selected,arms=opt)
    best=min(models,key=lambda m:models[m]['arms'][models[m]['selected']]['cal']['mse'])
    return dict(seed=seed,qualified=True,counts={k:len(v) for k,v in split.items()},subject_groups={k:len(v) for k,v in zip(split,sets)},fit_captions=len(A),held_captions=len(C),prefix_only=base,zero=zero,selected=best,selected_held=models[best]['arms'][models[best]['selected']]['held'],models=models)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);r2=[]
    for r in rs:
        f=motion(r)
        if f is not None:r2.append(dict(r,pre=f[0],effect=f[1]))
    native=Native(a.assets,186101);cache=encode(native,r2,186101);panels=[]
    for seed in (194101,194111,194121,194131,194141,194151):
        v=run(seed,r2,cache);panels.append(v);print(seed,v.get('selected'),{k:v.get('selected_held',{}).get(k) for k in ('n','mse','relative_mse','mean_cosine')},v.get('prefix_only',{}).get('mse'),flush=True)
    a.out.write_text(json.dumps(dict(scope='actual human motion captions and fixed measured prefix first 1 second, predicted physical effect 1-2 seconds; whole-motion caption retrospectively observed, no future raw at input; no command or speech claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,clips=len(r2),caption_count=len(cache),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
