"""M55 detached physical domain discovery.
Unlabelled numeric FIT rows only. K and view selected via independent
unlabelled CAL compactness/stability. No supplied action IDs or fixed K=6.
"""
import numpy as np

def distances(x,c):
    """Exact direct subtraction/square/reduction, bounded temporary size.
    Do not substitute dot-product identity: it can reorder near ties.
    """
    x,c=np.asarray(x),np.asarray(c)
    if x.ndim!=2 or c.ndim!=2 or x.shape[1]!=c.shape[1]:raise ValueError("matrix distance")
    # Keep temporary arrays under a conservative ~4 MiB each (float64).
    # Dtype and reduction order match original NumPy direct expression.
    block=max(1,min(len(x),524288//max(1,len(c)*x.shape[1])))
    out=None
    for start in range(0,len(x),block):
        part=np.sum((x[start:start+block,None,:]-c[None,:,:])**2,axis=2)
        if out is None:out=np.empty((len(x),len(c)),dtype=part.dtype)
        out[start:start+block]=part
    return out if out is not None else np.sum((x[:,None,:]-c[None,:,:])**2,axis=2)
def nearest(x,c):return distances(x,c).argmin(axis=1)
def kmeans(x,k,seed):
    rng=np.random.default_rng(seed);best=None
    for _ in range(6):
        c=[x[int(rng.integers(len(x)))]]
        for j in range(1,k):
            d=distances(x,np.asarray(c)).min(1)
            c.append(x[int(rng.choice(len(x),p=d/d.sum()))] if d.sum()>1e-12 else x[int(rng.integers(len(x)))])
        c=np.asarray(c)
        for j in range(40):
            pred=nearest(x,c);new=np.stack([x[pred==i].mean(0) if np.any(pred==i) else c[i] for i in range(k)])
            if np.allclose(new,c,atol=1e-10,rtol=0):break
            c=new
        loss=float(distances(x,c).min(1).sum())
        if best is None or loss<best[0]:best=(loss,c)
    return best[1]
def silhouette(x,labels):
    d=np.sqrt(distances(x,x));classes=np.unique(labels);vals=[]
    if len(classes)<2:return -1.
    for i,k in enumerate(labels):
        own=np.flatnonzero(labels==k);own=own[own!=i]
        if len(own)==0:vals.append(0.);continue
        a=d[i,own].mean();b=min(d[i,labels==j].mean() for j in classes if j!=k);vals.append((b-a)/max(a,b,1e-12))
    return float(np.mean(vals))
def ari(a,b):
    # Adjusted Rand, evaluated over arbitrary cluster IDs.
    a,b=np.asarray(a),np.asarray(b);n=len(a)
    if n<2:return 0.
    z=np.zeros((len(np.unique(a)),len(np.unique(b))),int)
    for i,j in zip(np.unique(a,return_inverse=True)[1],np.unique(b,return_inverse=True)[1]):z[i,j]+=1
    comb=lambda x:np.sum(x*(x-1)/2)
    same=comb(z);sa=comb(z.sum(0));sb=comb(z.sum(1));total=n*(n-1)/2;e=sa*sb/total;den=.5*(sa+sb)-e
    return float((same-e)/den) if abs(den)>1e-12 else 1.
def discover(views_fit,views_cal,seed):
    if set(views_fit)!=set(views_cal) or not views_fit:raise ValueError('same unlabelled views')
    rng=np.random.default_rng(seed);models=[]
    for name in sorted(views_fit):
        x,y=np.asarray(views_fit[name],float),np.asarray(views_cal[name],float)
        if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1] or min(len(x),len(y))<12 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('finite independent observations')
        center=x.mean(0);scale=max(float(np.median(np.sqrt(distances(x,x))[np.triu_indices(len(x),1)])),1e-9);x=(x-center)/scale;y=(y-center)/scale
        for k in range(2,min(10,len(x)//4)+1):
            c=kmeans(x,k,seed+k);l=nearest(y,c);fx=nearest(x,c);counts=np.bincount(fx,minlength=k)
            if np.min(counts)<3 or len(np.unique(l))<k:continue
            stable=[]
            for j in range(4):
                sub=rng.choice(len(x),size=int(.8*len(x)),replace=False);cc=kmeans(x[sub],k,seed+100+j);stable.append(ari(l,nearest(y,cc)))
            sil=silhouette(y,l);st=float(np.mean(stable));score=sil+.4*st-.015*k
            models.append((score,name,k,c,center,scale,sil,st))
    if not models:raise ValueError('no stable supported domains')
    return max(models,key=lambda v:v[0]),[(float(s),n,int(k),float(si),float(st)) for s,n,k,c,ce,sc,si,st in models]
