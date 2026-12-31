"""M57 cross-modal child proposal by unlabelled numeric cue clusters.
Separate measured-effect CAL must confirm actual conditional benefit.
No action IDs in fit; diagnosis labels only external evaluation.
"""
import numpy as np
from .latent_physical_domains import kmeans,nearest
def relmse(p,y):return np.sum((p-y)**2,axis=-1)/np.maximum(np.sum(y*y,axis=-1),1e-12)

def refine(cue_fit,effect_fit,cue_cal,effect_cal,seed):
    x,y,q,z=(np.asarray(a,float) for a in (cue_fit,effect_fit,cue_cal,effect_cal))
    if x.ndim!=2 or q.ndim!=2 or y.ndim!=2 or z.ndim!=2 or x.shape[1]!=q.shape[1] or y.shape[1]!=z.shape[1] or len(x)!=len(y) or len(q)!=len(z) or not np.isfinite(np.concatenate([x.ravel(),y.ravel(),q.ravel(),z.ravel()])).all():raise ValueError('paired independent numeric observations')
    if not len(x):raise ValueError('no FIT')
    parent=y.mean(0);base=float(np.mean(relmse(parent,z))) if len(z) else None;options=[]
    if len(x)>=8 and len(q)>=4:
        for k in range(2,min(6,len(x)//3,len(q)//2)+1):
            c=kmeans(x,k,seed+k);f=nearest(x,c);g=nearest(q,c)
            if min(np.bincount(f,minlength=k))<3 or min(np.bincount(g,minlength=k))<2:continue
            fields=np.stack([y[f==i].mean(0) for i in range(k)]);errors=relmse(fields[g],z);wrong=np.stack([relmse(m,z) for m in fields],axis=1);nearest_field=wrong.argmin(1);ratio=float(np.mean(errors))/max(base,1e-12);exact=float(np.mean(nearest_field==g))
            per=[float(np.mean(errors[g==i]))/max(float(np.mean(relmse(parent,z[g==i]))),1e-12) for i in range(k)]
            # Every proposed child must carry measurable benefit, no admission
            # based merely on lexical separability; independent physical CAL.
            accepted=base>1e-12 and ratio<=.90 and exact>=.60 and max(per)<=1.05
            options.append(dict(k=k,ratio=ratio,physical_agreement=exact,per_child_ratio=per,accepted=accepted,centers=c,fields=fields))
    admitted=[v for v in options if v['accepted']];best=min(admitted,key=lambda v:v['ratio']+.015*v['k']) if admitted else None
    return parent,best,tuple({k:v for k,v in q.items() if k not in ('fields','centers')} for q in options)
