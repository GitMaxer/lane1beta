"""Exact dyadic per-column/per-slot dose control, detached and source independent."""
import numpy as np
EXP=22

def quantize(d,exp=EXP):
    a=np.asarray(d)
    if a.ndim!=2 or a.dtype!=np.float32 or not np.isfinite(a).all() or np.any(a<0):raise ValueError('finite nonnegative FP32 dose')
    if type(exp) is not int or not 1<=exp<=22:raise ValueError('exact dyadic exponent')
    u=np.rint(a.astype('f8')*(2**exp)).astype(np.int64);u[(a>0)&(u==0)]=1
    if np.max(u,initial=0)>2**24:raise ValueError('FP32 integer limit')
    q=(u.astype('f4')/(2**exp)).astype('f4')
    if not np.array_equal(q>0,a>0) or not np.array_equal(q.astype('f8')*(2**exp),u):raise ValueError('unrepresentable dyadic support')
    return q,u

def slot_sham(d,electrodes):
    e=tuple(electrodes);a=np.asarray(d)
    if len(set(e))!=len(e) or len(e)<2 or any(type(i) is not int or not 0<=i<a.shape[1] for i in e):raise ValueError('native branch electrodes')
    mask=np.ones(a.shape[1],dtype=bool);mask[list(e)]=False
    if (a[:,mask]!=0).any():raise ValueError('unsupported drive outside branch electrodes')
    q=np.zeros_like(a);q[:,list(e)]=np.roll(a[:,list(e)],1,axis=1)
    assert np.array_equal(np.sort(q,axis=1),np.sort(a,axis=1))
    return q

def actual_exact(base,d):
    x=np.asarray(base,dtype=np.float32);q=np.asarray(d,dtype=np.float32).reshape(x.shape)
    return bool(np.array_equal(((x+q)-x),q))
