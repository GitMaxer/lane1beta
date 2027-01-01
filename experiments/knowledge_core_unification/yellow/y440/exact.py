"""Fine-ULP exact sum solver, no teacher/response information.
Each candidate is a representable FP32 configured and realized increment;
exact Fraction arithmetic proves the fixed per-slot sum and minimization.
"""
from fractions import Fraction
import numpy as np

def allocate(x,q,*,radius=16,state_limit=100000):
    a=np.asarray(x);d=np.asarray(q);shape=d.shape
    if a.dtype!=np.float32 or d.dtype!=np.float32 or a.size!=d.size or not np.isfinite(a).all() or not np.isfinite(d).all() or np.any(d<0):raise ValueError('finite FP32 actual input and dose')
    if type(radius) is not int or not 1<=radius<=32 or type(state_limit) is not int or not 1<=state_limit<=100000:raise ValueError('bounded ULP solver')
    a=a.ravel();u=d.ravel();support=np.flatnonzero(u>0)
    if len(support)>14:raise ValueError('bounded branch support')
    if np.array_equal((a+u)-a,u):return d.copy(),dict(status='exact',changed=0,max_ulp=0,delta_max=0.)
    dp={Fraction(0):(Fraction(0),(),())}
    for i in support:
        opts=[];origin=u[i];vs={0:origin};v=origin;w=origin
        for k in range(1,radius+1):
            v=np.nextafter(v,np.float32(np.inf));w=np.nextafter(w,np.float32(0));vs[k]=v;vs[-k]=w
        for k,v in sorted(vs.items()):
            if v<=0 or not np.isfinite(v) or np.float32(np.float32(a[i]+v)-a[i])!=v:continue
            off=Fraction(float(v))-Fraction(float(origin));opts.append((k,v,off))
        nxt={}
        for s,(cost,seq,values) in dp.items():
            for k,v,off in opts:
                c=(cost+off*off,seq+(k,),values+(v,));key=s+off
                if key not in nxt or c[:2]<nxt[key][:2]:nxt[key]=c
                if len(nxt)>state_limit:return d.copy(),dict(status='bounded_refusal',changed=0,max_ulp=None,delta_max=None)
        dp=nxt
        if not dp:break
    if 0 not in dp:return d.copy(),dict(status='unmatched',changed=0,max_ulp=None,delta_max=None)
    cost,offset,values=dp[0];out=u.copy();out[support]=values
    assert np.array_equal(out>0,u>0) and sum(Fraction(float(v)) for v in out)==sum(Fraction(float(v)) for v in u) and np.array_equal((a+out)-a,out)
    return out.reshape(shape),dict(status='exact',changed=int(np.count_nonzero(offset)),max_ulp=int(max(abs(k) for k in offset)),delta_max=float(np.max(abs(out-u))))

def torch_adjust(x,delta):
    q,info=allocate(x.detach().cpu().contiguous().numpy(),delta.detach().cpu().contiguous().numpy());return delta.new_tensor(q),info
