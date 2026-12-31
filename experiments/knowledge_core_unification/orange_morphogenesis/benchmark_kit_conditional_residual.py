"""M195 guarded cross-fitted linguistic residual on a physical precursor.
No full-motion duration or suffix raw enters query; language describes the
whole clip retrospectively. Physics-only model may refuse lexical update.
CAL chooses zero gain if residual cannot improve independent groups.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit

def motion(r,*,pre_end=.5,future_start=1.5,future_end=3.):
    t=r['time']-r['time'][0];a=r['angles'];p=r['position'];pre=np.flatnonzero(t<pre_end);post=np.flatnonzero((t>=future_start)&(t<future_end))
    if len(pre)<8 or len(post)<8 or t[-1]<future_end-.05:return None
    def desc(ix):
        zz=a[ix];dp=np.diff(p[ix],axis=0)/np.diff(t[ix])[:,None]/1000.;da=np.arctan2(np.sin(np.diff(zz,axis=0)),np.cos(np.diff(zz,axis=0)))/np.diff(t[ix])[:,None]
        return np.concatenate((np.sin(zz).mean(0),np.cos(zz).mean(0),np.sin(zz).std(0),np.cos(zz).std(0),np.tanh(da.mean(0)/4),np.tanh(np.abs(da).mean(0)/4),[np.mean(p[ix,2])/1000.,np.tanh(np.linalg.norm(dp[:,:2],axis=1).mean()),np.tanh(dp[:,2].mean()),np.tanh(np.abs(dp[:,2]).mean())]))
    x=desc(pre);return x,desc(post)-x

def run(seed,rs,cache):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=max(1,int(.6*len(groups)));nc=max(1,int(.2*len(groups)))
    sets=[set(groups[:nf]),set(groups[nf:nf+nc]),set(groups[nf+nc:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('fit','cal','held'),sets)}
    fi,ca,he=(split[k] for k in ('fit','cal','held'))
    if min(map(len,split.values()))<5:return dict(seed=seed,qualified=False,counts={k:len(v) for k,v in split.items()})
    xx=np.stack([r['pre'] for r in rs]);yy=np.stack([r['effect'] for r in rs])
    xm=xx[fi].mean(0);xs=np.maximum(xx[fi].std(0),.05);_,_,vt=np.linalg.svd((xx[fi]-xm)/xs,full_matrices=False)
    xp=(xx-xm)/xs@vt[:min(16,len(fi)-1)].T;ys=np.maximum(yy[fi].std(0),.025);Y=yy/ys
    scale=max(float(np.median(np.sum((xp[fi][:,None]-xp[fi][None,:])**2,axis=2))),1e-8)
    def rbf(x,y):
        d=np.maximum(np.sum(x*x,axis=1)[:,None]+np.sum(y*y,axis=1)[None,:]-2*x@y.T,0)
        return np.exp(-d/scale)
    choices=(.05,.2,1.,5.)
    K=rbf(xp[fi],xp[fi]);KC=rbf(xp[ca],xp[fi]);KH=rbf(xp[he],xp[fi])
    def fit_base(l,inds,query):return rbf(xp[query],xp[inds])@np.linalg.solve(rbf(xp[inds],xp[inds])+l*np.eye(len(inds)),Y[inds])
    l=min(choices,key=lambda l:float(np.mean((fit_base(l,fi,ca)-Y[ca])**2)))
    baseC=fit_base(l,fi,ca);baseH=fit_base(l,fi,he)
    # OOF physical prediction uses only other FIT source actors. This is
    # critical: memorized train trajectories cannot create actual residual.
    oof={}
    for g in sorted(sets[0]):
        train=[i for i in fi if rs[i]['group']!=g];test=[i for i in fi if rs[i]['group']==g]
        if test and train:
            for i,z in zip(test,fit_base(l,train,test)):oof[i]=z
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    def cr(k):return [(i,q) for i in split[k] for q in caps[i]]
    A,B,C=(cr(k) for k in ('fit','cal','held'))
    if min(map(len,(A,B,C)))<8 or any(i not in oof for i,q in A):return dict(seed=seed,qualified=False)
    ai,bi,ci=(np.array([i for i,q in z]) for z in (A,B,C));wt=np.sqrt([1/len(caps[i]) for i in ai]);R=np.stack([Y[i]-oof[i] for i in ai]);Rt=R*wt[:,None]
    bc=np.stack([baseC[ca.index(i)] for i in bi]);bh=np.stack([baseH[he.index(i)] for i in ci])
    def per_case(p,idx):return np.mean((p-Y[idx])**2,axis=1)
    def metrics(p,idx,base):
        e=per_case(p,idx);b=per_case(base,idx);den=np.maximum(np.mean(Y[idx]**2,axis=1),1e-9)
        return dict(n=len(idx),mse=float(np.mean(e)),relative_mse=float(np.mean(e/den)),improved=int(np.sum(e<b-1e-12)),hurt=int(np.sum(e>b+1e-12)),equal=int(np.sum(abs(e-b)<=1e-12)))
    vx=sorted({v for _,q in A for v in cache[q]['bpe']});vi={v:i for i,v in enumerate(vx)};df=np.zeros(len(vx))
    for _,q in A:
        for t in set(cache[q]['bpe']):df[vi[t]]+=1
    idf=np.log((len(A)+1)/(df+1))+1;H=np.stack([np.random.default_rng(seed+104729*int(t)).choice((-1.,1.),size=512) for t in vx])
    def cue(q,mode):
        if mode not in ('bpe_tfidf','bpe_hdc512'):return np.asarray(cache[q][mode])
        v=np.zeros(len(vi))
        for t in cache[q]['bpe']:
            if t in vi:v[vi[t]]+=1
        v*=idf
        if mode=='bpe_hdc512':v=v@H
        return unit(v) if np.linalg.norm(v)>0 else v
    Kx=rbf(xp[ai],xp[ai]);Bx=rbf(xp[bi],xp[ai]);Cx=rbf(xp[ci],xp[ai])
    hshuffle=list(rng.permutation(he));hmis=dict(zip(hshuffle,hshuffle[1:]+hshuffle[:1]))
    wrong=[caps[hmis[i]][j%len(caps[hmis[i]])] if caps[hmis[i]] else q for j,(i,q) in enumerate(C)]
    cal0=per_case(bc,bi);models={}
    for mode in ('native64','hdc512','bpe_tfidf','bpe_hdc512'):
        at=np.stack([cue(q,mode) for i,q in A]);bt=np.stack([cue(q,mode) for i,q in B]);ct=np.stack([cue(q,mode) for i,q in C]);cw=np.stack([cue(q,mode) for q in wrong])
        Aq=at@at.T;Bq=bt@at.T;Cq=ct@at.T;Wq=cw@at.T
        opts=[]
        for bind in (False,True):
            K=Aq*Kx if bind else Aq;KB=Bq*Bx if bind else Bq;KC=Cq*Cx if bind else Cq;KW=Wq*Cx if bind else Wq
            for lam in choices:
                W=np.linalg.solve(K*wt[:,None]*wt[None,:]+lam*np.eye(len(A)),Rt)
                db=(KB*wt[None,:])@W;dh=(KC*wt[None,:])@W;dw=(KW*wt[None,:])@W
                # Physical & cue high confidence optional; cut from CAL
                # distribution, not held. Joint max is comparison support.
                confB=(np.maximum(Bq,0)*Bx).max(1);confH=(np.maximum(Cq,0)*Cx).max(1);confW=(np.maximum(Wq,0)*Cx).max(1)
                for quant in (0.,.5,.75):
                    cut=float(np.quantile(confB,quant)) if quant>0 else -1.
                    for gain in (0.,.25,.5,1.):
                        p=bc+gain*db*(confB>=cut)[:,None];err=per_case(p,bi)
                        gdiff=[np.mean(err[bi==i]-cal0[bi==i]) for i in ca if np.any(bi==i)]
                        # Conservative CAL: >=1% mean improvement and
                        # majority of clip sources not harmed; otherwise zero.
                        if gain and (np.mean(err)>.99*np.mean(cal0) or sum(v<=1e-12 for v in gdiff)<len(gdiff)/2):continue
                        opts.append((float(np.mean(err)),gain,bind,lam,cut,dh,dw,confH,confW))
        chosen=min(opts,key=lambda x:(x[0],x[1]));cost,gain,bind,lam,cut,dh,dw,confH,confW=chosen
        pred=bh+gain*dh*(confH>=cut)[:,None];sham=bh+gain*dw*(confW>=cut)[:,None]
        models[mode]=dict(cal_mse=cost,gain=gain,bound=bind,lambda_cal=lam,confidence_cut=cut,held=metrics(pred,ci,bh),query_deranged=metrics(sham,ci,bh),active_queries=int(np.sum(confH>=cut)) if gain else 0)
    best=min(models,key=lambda m:(models[m]['cal_mse'],models[m]['gain']))
    return dict(seed=seed,qualified=True,counts={k:len(v) for k,v in split.items()},base_lambda=l,cal_base_mse=float(np.mean(cal0)),held_base=metrics(bh,ci,bh),selected=best,selected_held=models[best]['held'],models=models)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);r2=[]
    for r in rs:
        f=motion(r)
        if f is not None:r2.append(dict(r,pre=f[0],effect=f[1]))
    native=Native(a.assets,186101);cache=encode(native,r2,186101);panels=[]
    for seed in (195101,195111,195121,195131,195141,195151):
        v=run(seed,r2,cache);panels.append(v);print(seed,v.get('selected'),v.get('selected_held'),v.get('held_base'),flush=True)
    a.out.write_text(json.dumps(dict(scope='guarded group-cross-fitted language residual, actual human caption, first .5s -> actual 1.5-3s effect; no suffix raw input; matched vs deranged query; CAL may zero gain',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,clips=len(r2),caption_count=len(cache),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
