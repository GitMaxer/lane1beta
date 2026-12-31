"""M56 local source-disjoint refinement of unlabelled coarse domains.
No action labels. Parent partition frozen. Independent refinement CAL
decides whether each parent has a supported stable child split.
"""
import numpy as np
from .latent_physical_domains import kmeans,nearest,ari,silhouette

def refine(fit,cal,fit_parent,cal_parent,seed):
    rng=np.random.default_rng(seed);models={};diagnostic={}
    for parent in sorted(set(fit_parent)):
        fg=np.asarray(fit_parent)==parent;cg=np.asarray(cal_parent)==parent
        if sum(fg)<8 or sum(cg)<4:continue
        options=[]
        for name in sorted(fit):
            x=np.asarray(fit[name])[fg];y=np.asarray(cal[name])[cg];mean=x.mean(0);scale=max(float(np.median(np.linalg.norm(x[:,None]-x[None,:],axis=2)[np.triu_indices(len(x),1)])),1e-9);x=(x-mean)/scale;y=(y-mean)/scale
            for k in range(2,min(4,len(x)//3,len(y)//2)+1):
                c=kmeans(x,k,seed+parent*100+k);lf=nearest(x,c);lc=nearest(y,c)
                if min(np.bincount(lf,minlength=k))<3 or min(np.bincount(lc,minlength=k))<2:continue
                st=[]
                for j in range(5):
                    sub=rng.choice(len(x),max(k*2,int(.8*len(x))),replace=False);cc=kmeans(x[sub],k,seed+1000+j);st.append(ari(lc,nearest(y,cc)))
                s=silhouette(y,lc);st=float(np.mean(st));score=s+.4*st-.025*k;options.append((score,name,k,c,mean,scale,s,st))
        if not options:continue
        best=max(options,key=lambda q:q[0]);score,name,k,c,mean,scale,s,st=best;diagnostic[int(parent)]=dict(view=name,children=k,sil=s,stability=st,accepted=bool(s>=.20 and st>=.50))
        if s>=.20 and st>=.50:models[int(parent)]=best
    return models,diagnostic

def leaf(parent,views,models):
    parent=int(parent)
    if parent not in models:return (parent,0)
    _,name,k,c,mean,scale,_,_=models[parent];return (parent,int(nearest(((np.asarray(views[name])-mean)/scale)[None,:],c)[0]))
