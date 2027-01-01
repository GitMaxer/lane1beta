"""Per-slot exact representability, current afferent only, no outcomes/labels.
DP enforces same fixed dyadic total and positive support. A failed slot remains
an observed diagnostic and may not qualify the paired physical comparison.
"""
import numpy as np
EXP=22

def allocate(x,q,*,radius=16,exp=EXP):
    a=np.asarray(x);d=np.asarray(q);shape=d.shape
    if a.dtype!=np.float32 or d.dtype!=np.float32 or a.size!=d.size or not np.isfinite(a).all() or not np.isfinite(d).all() or np.any(d<0):raise ValueError('finite FP32 actual input and dose')
    if type(radius) is not int or not 0<=radius<=32 or type(exp) is not int or not 1<=exp<=22:raise ValueError('bounded dyadic solver')
    a=a.ravel();u=d.ravel().astype('f8')*2**exp
    if not np.array_equal(u,np.rint(u)) or np.max(u,initial=0)>2**24:raise ValueError('dyadic target')
    u=u.astype(np.int64);support=np.flatnonzero(u>0)
    if len(support)>14:raise ValueError('bounded branch support')
    if not len(support):return d.copy(),dict(status='exact',squared=0,changed=0,max_units=0)
    if np.array_equal((a+d.ravel())-a,d.ravel()):return d.copy(),dict(status='exact',squared=0,changed=0,max_units=0)
    # Admissible offsets are enumerated, then exact zero-sum minimum squared
    # perturbation (tie lexicographic in fixed physical electrode order).
    vals=range(-radius,radius+1);dp={0:(0,())}
    for i in support:
        opts=[]
        for k in vals:
            if not 0<u[i]+k<=2**24:continue
            v=np.float32((u[i]+k)/2**exp)
            if np.float32(np.float32(a[i]+v)-a[i])==v:opts.append(k)
        nxt={}
        for s,(cost,seq) in dp.items():
            for k in opts:
                c=(cost+k*k,seq+(k,));key=s+k
                if key not in nxt or c<nxt[key]:nxt[key]=c
        dp=nxt
        if not dp:break
    if 0 not in dp:return d.copy(),dict(status='unmatched',squared=None,changed=0,max_units=None)
    cost,offset=dp[0];v=u.copy();v[support]+=np.asarray(offset);out=(v.astype('f4')/2**exp).astype('f4')
    assert np.array_equal(v>0,u>0) and v.sum()==u.sum() and np.array_equal((a+out)-a,out)
    return out.reshape(shape),dict(status='exact',squared=int(cost),changed=int(np.count_nonzero(offset)),max_units=int(max(abs(k) for k in offset)))

def torch_adjust(x,delta):
    q,info=allocate(x.detach().cpu().contiguous().numpy(),delta.detach().cpu().contiguous().numpy());return delta.new_tensor(q),info
