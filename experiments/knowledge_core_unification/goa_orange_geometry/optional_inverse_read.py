"""Finite conditional inverse scoring and typed canonical action."""
import numpy as np
from .contextual_relation_orientation import margins
from .typed_inverse_role_action import support_mask,typed_predict

def support_closed(support,p):
    m=np.asarray(support,bool);p=np.asarray(p,int)
    if m.shape!=p.shape or p.ndim!=1 or not len(p)or np.any(p<0)or np.any(p>=len(p))or not np.array_equal(p[p],np.arange(len(p))):raise ValueError("valid typed action")
    return bool(np.array_equal(m,m[p]))
def pre_gate(base,threshold,alpha,closed=True):
    if not np.isfinite(threshold)or not np.isfinite(alpha)or not 0<=alpha<=1 or not np.isfinite(base).all():raise ValueError("finite bounded read gate")
    return (margins(base)<=threshold)if alpha>0 and closed else np.zeros(len(base),bool)
def blend_admitted(base,admitted,inverse,p,support,alpha,mode):
    a=np.asarray(base,float);m=np.asarray(admitted,bool);z=np.array(a,copy=True);b=np.asarray(inverse,float);p=np.asarray(p,int)
    if a.ndim!=2 or not np.isfinite(a).all()or m.shape!=(len(a),)or b.shape!=(int(m.sum()),a.shape[1])or not np.isfinite(b).all()or not 0<=alpha<=1 or not support_closed(support,p) and m.any():raise ValueError("complete supported inverse read inventory")
    mixed=np.zeros(len(a),bool)
    if m.any()and alpha>0:
        q=b[:,p];old=a[m];od=np.argmax(old,axis=1);nd=np.argmax(q,axis=1)
        if mode=='all':ok=np.ones(len(q),bool)
        elif mode=='stronger_disagree':ok=(od!=nd)&(margins(q)>margins(old))
        elif mode=='agree':ok=od==nd
        else:raise ValueError("known read refinement rule")
        i=np.flatnonzero(m)[ok];z[i]=old[ok]+alpha*(q[ok]-old[ok]);mixed[i]=True
        # The input score support is already enforced; closed support makes the
        # unavailable set the same under inverse permutation. No hidden refill.
    if z[~mixed].tobytes()!=a[~mixed].tobytes():raise AssertionError("outside inverse mix changed")
    return z,mixed
def random_mask(n,count,seed):
    if type(n)is not int or type(count)is not int or not 0<=count<=n:raise ValueError("bounded matched read budget")
    m=np.zeros(n,bool);m[np.random.default_rng(seed).choice(n,count,replace=False)]=True;return m
