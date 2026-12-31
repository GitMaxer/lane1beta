"""M361 local source-equivalence learning in sparse per-neuron AMPA synapses.
Fixed balanced coordinate allocation, each row two rich weights, fixed row
norm. Train on observed same-endpoint source fields (not output labels);
CAL chooses bounded local interpolation. Shuffled-pair hard control.
"""
import numpy as np
def fit_sparse_pairs(weight,index,fit,cal,*,mode='paired'):
    w=np.asarray(weight,dtype=np.float64);idx=np.asarray(index);X=np.asarray(fit,dtype=np.float64);C=np.asarray(cal,dtype=np.float64)
    if w.ndim!=2 or w.shape[1]!=2 or idx.shape!=w.shape or not np.issubdtype(idx.dtype,np.integer) or X.ndim!=3 or C.ndim!=3 or X.shape[1:]!=C.shape[1:] or X.shape[1]!=2 or min(len(X),len(C))<2 or np.any(idx<0) or np.any(idx>=X.shape[2]) or mode not in ('paired','shuffled','unpaired') or not all(np.isfinite(v).all() for v in (w,X,C)):raise ValueError('bounded two-slot source-equivalence fit')
    z=w.copy();info=[];angles=np.arange(32)*2*np.pi/32;directions=np.stack([np.cos(angles),np.sin(angles)],axis=1)
    def score(data,v,unpaired=False):
        y=np.maximum(data@v,0.)
        if unpaired:return float(np.var(y))
        between=float(np.var(y.mean(1)));within=float(np.mean((y[:,0]-y[:,1])**2))/4
        # Regularized inequality avoids near-zero field/variance exploit.
        return between/(within+1e-5)
    for k,row in enumerate(idx):
        x=X[:,:,row].copy();c=C[:,:,row];norm=float(np.linalg.norm(w[k]))
        if norm<1e-12:info.append((0.,0.,0.));continue
        if mode=='shuffled':x[:,1]=np.roll(x[:,1],1,axis=0)
        best=max(range(len(directions)),key=lambda i:(score(x,directions[i]*norm,mode=='unpaired'),-i));v=directions[best]*norm
        choices=[(score(c,w[k]),0.,w[k])]
        for step in (.25,.5,.75,1.):
            a=(1-step)*w[k]+step*v;n=float(np.linalg.norm(a))
            if n>1e-12:a*=norm/n;choices.append((score(c,a),step,a))
        value,step,z[k]=max(choices,key=lambda a:(a[0],-a[1]));info.append((step,score(c,w[k]),value))
    assert np.allclose(np.linalg.norm(z,axis=1),np.linalg.norm(w,axis=1),rtol=1e-12,atol=1e-12)
    return z,info
