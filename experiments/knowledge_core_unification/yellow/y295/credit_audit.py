"""Independent NumPy replay of native FP32 nonstructural credit update."""
import numpy as np
def proposed(before,trace,targets,credit,rate,mod,da,nmda=1.):
    b=np.asarray(before,dtype='<f4');t=np.asarray(trace,dtype='<f4');idx=np.asarray(targets)
    c=np.asarray(credit,dtype='<f4')
    assert b.shape==t.shape==idx.shape and idx.dtype.kind in 'iu' and c.shape==(128,) and np.all((idx>=0)&(idx<128))
    assert np.isfinite(b).all() and np.isfinite(t).all() and np.isfinite(c).all() and np.isfinite([rate,mod,da,nmda]).all()
    assert mod>0 and .1<=nmda<=2 and np.all((b>=0)&(b<=1))
    gain=max(.25,min(2.,.5+da));delta=np.float32(rate*mod*gain*nmda)*t*c[idx];delta*=b>0
    p=np.clip(b+delta,0.,1.);prune=np.any((b>0)&(p<=0),axis=-1,keepdims=True)
    p=np.where(prune,b,p);total=np.sum(p,axis=-1,keepdims=True,dtype=np.float32);normalized=p/np.maximum(total,np.float32(1e-8))
    changed=np.any(p!=b,axis=-1,keepdims=True);repair=(total>1e-8)&(abs(total-1)>8*np.finfo(np.float32).eps*b.shape[-1])
    return np.where((~prune)&(changed|repair),np.where(total>1e-8,normalized,p),b)
