"""Ordered adjacent observed times, separate numerical forecast. No discovery."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from .benchmark_wisdm_interspace import weights,moments
from .support_composition import _fit

@dataclass(frozen=True)
class TemporalOperator:
    kind:str
    operators:tuple # (left,right,bias), rank1 residuals have identity flag
    alpha:float
    execution_permitted:bool=field(default=False,init=False)

    @property
    def model_bytes(self):
        return sum(a.nbytes+b.nbytes+(0 if r is None else r.nbytes)for a,r,b in self.operators)
    @property
    def digest(self):
        h=sha256(repr((self.kind,self.alpha)).encode())
        for a,r,b in self.operators:
            for v in (a,r,b):
                if v is not None:h.update(np.asarray(v,dtype='<f8').tobytes())
        return h.hexdigest()
    def predict(self,x,*,reverse=False,one_step=False):
        z=np.asarray(x,float)
        ops=self.operators[::-1] if reverse else self.operators
        if self.kind=='shared' and not one_step:ops=ops*2
        if one_step and self.kind!='shared':raise ValueError('only pooled one-step model')
        for a,r,b in ops:
            y=z@a
            if r is not None:y=y@r
            z=(z+y+b)if self.kind in ('ordered_residual','direct_rank2_residual')else(y+b)
        return z

def _fit_ops(x,g,kind,alpha):
    if kind=='direct':pairs=((x[:,0],x[:,2]),)
    elif kind=='direct_rank2_residual':pairs=((x[:,0],x[:,2]-x[:,0]),)
    elif kind=='shared':
        pairs=((np.concatenate((x[:,0],x[:,1])),np.concatenate((x[:,1],x[:,2]))),)
    elif kind=='ordered_residual':pairs=((x[:,0],x[:,1]-x[:,0]),(x[:,1],x[:,2]-x[:,1]))
    else:raise ValueError('explicit temporal operator')
    out=[]
    for a,b in pairs:
        gg=np.tile(g,2)if kind=='shared'else g
        L,R,v,_=_fit(a,b,gg,'rank'if kind in ('ordered_residual','direct_rank2_residual')else'affine',alpha,2 if kind=='direct_rank2_residual'else 1)
        out.append((L,R,v))
    return TemporalOperator(kind,tuple(out),float(alpha))

def fit_temporal(x,g,kind):
    x=np.asarray(x,float);g=np.asarray(g)
    if x.ndim!=3 or x.shape[1]!=3 or x.shape[2]<2 or len(g)!=len(x)or not np.isfinite(x).all()or len(set(g))<3:raise ValueError('complete ordered FIT triples and independent groups')
    scores=[]
    for alpha in (.001,.01,.1,1.):
        loss=[]
        for u in sorted(set(g)):
            m=g!=u;f=_fit_ops(x[m],g[m],kind,alpha);_,scale=moments(x[m,2],weights(g[m]))
            loss.append(float(np.mean(((f.predict(x[~m,0])-x[~m,2])/scale)**2)))
        scores.append((float(np.mean(loss)),alpha))
    f=_fit_ops(x,g,kind,min(scores)[1]);cap=8*x.shape[2]*(x.shape[2]+1)
    if f.model_bytes>cap:raise ValueError('serving cap')
    return f

def validate_times(times,step):
    if type(times)is not tuple or len(times)!=3 or any(type(t)is not int or t<0 for t in times)or type(step)is not int or step<=0 or times[1]-times[0]!=step or times[2]-times[1]!=step:raise ValueError('exact ordered adjacent observed times')
    return times
