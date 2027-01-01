"""Post-learning projector protection in actual decoder coordinates, no norm assumption.
Blockwise FP64 projection; actual FP32 candidate and measured fit logits are the authority.
"""
import numpy as np
import torch

def basis(x,rtol=1e-10):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or len(a)==0 or not np.isfinite(a).all() or not 0<rtol<1:raise ValueError('finite rank-fit rows')
    _,s,v=np.linalg.svd(a,full_matrices=False);rank=int((s>s[0]*rtol).sum()) if s[0]>0 else 0
    if not rank:raise ValueError('no physical fit direction')
    return torch.from_numpy(v[:rank].T.copy()),s

def project(a,b,u,*,block=1024,scale=1.):
    if a.shape!=b.shape or a.dtype!=torch.float32 or b.dtype!=torch.float32 or a.ndim!=2 or u.ndim!=2 or u.shape[0]!=a.shape[0] or u.dtype!=torch.float64 or a.device.type!='cpu' or b.device.type!='cpu':raise ValueError('actual native projector shape')
    if not torch.allclose(u.T@u,torch.eye(u.shape[1],dtype=torch.float64),atol=1e-10,rtol=0) or not np.isfinite(scale) or scale<0:raise ValueError('orthonormal direction / scale')
    out=torch.empty_like(a);raw=kept=actual=0.
    for i in range(0,a.shape[1],block):
        x=a[:,i:i+block].double();d=b[:,i:i+block].double()-x;p=d-u@(u.T@d)
        q=(x+scale*p).float();out[:,i:i+block]=q;raw+=float((d*d).sum());kept+=float((p*p).sum());actual+=float(((q.double()-x)**2).sum())
    return out,dict(raw_norm=raw**.5,projected_norm=kept**.5,represented_norm=actual**.5)

def errors(x,a,b):
    x=torch.as_tensor(x,dtype=torch.float32)
    # Full registered projector CPU GEMV: exact native operation for each row.
    old=torch.stack([r@a for r in x]);new=torch.stack([r@b for r in x]);return dict(max_logit_drift=float(abs(old-new).max()),rms_logit_drift=float(((old-new)**2).mean().sqrt()),old_winners=old.argmax(1).tolist(),new_winners=new.argmax(1).tolist())
