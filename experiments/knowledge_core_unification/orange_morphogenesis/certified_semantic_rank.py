"""M375 conservative progressive exact cosine winner pruning.
Resident full source field geometry; partial dot bounds via Cauchy-Schwarz
on uncomputed suffix. No lower-width semantic claim or observed relation
assertion. Numerical slack protects FP64 roundoff on bounded dimensions.
"""
import numpy as np
from .adaptive_semantic_width import scores,winner
class PreparedSemanticBank:
    def __init__(self,C,*,block=512):
        a=np.asarray(C,dtype=np.float64)
        if a.ndim!=2 or len(a)<2 or not 1<=a.shape[1]<=4096 or not np.isfinite(a).all() or type(block)is not int or not 1<=block<=a.shape[1]:raise ValueError('bounded finite semantic bank')
        n=np.linalg.norm(a,axis=1)
        if np.any(n<=1e-12):raise ValueError('nonzero source fields')
        self.original=a.copy();self.original.setflags(write=False);self.norm=n;self.unit=a/n[:,None];self.unit.setflags(write=False);self.width=a.shape[1];self.block=block
        self.ends=tuple(range(block,self.width,block))+(self.width,);self.tail={}
        for end in self.ends:self.tail[end]=np.sum(self.unit[:,end:]**2,axis=1)
    def rank(self,q):
        v=np.asarray(q,dtype=np.float64)
        if v.shape!=(self.width,) or not np.isfinite(v).all() or np.linalg.norm(v)<=1e-12:raise ValueError('finite nonzero query')
        x=v/np.linalg.norm(v);active=np.arange(len(self.original));partial=np.zeros(len(active));start=0;coords=0;steps=[]
        # Unit-normalized finite inputs. Conservative slack much larger than
        # gamma_n for n<=4096 FP64 operations and near-unit norm error.
        slack=1e-10
        for end in self.ends:
            partial[active]+=self.unit[active,start:end]@x[start:end];coords+=len(active)*(end-start)
            qt=float(np.sum(x[end:]**2));bound=np.sqrt(np.maximum(qt+slack,0.)*np.maximum(self.tail[end][active]+slack,0.))+slack
            low=partial[active]-bound;high=partial[active]+bound;keep=high>=float(np.max(low))-slack
            active=active[keep];steps.append((end,len(active)));start=end
            if len(active)==1:return dict(winner=int(active[0]),coords=coords,steps=steps,certified=True,recheck=0)
        # Numerical exact tie/order follows canonical full-score policy on
        # survivors. Re-evaluate the whole bank on near ties conservatively.
        subset=scores(v,self.original[active]);coords+=len(active)*self.width;j,gap=winner(subset)
        if j is None or gap<slack:
            s=scores(v,self.original);coords+=len(self.original)*self.width;j,_=winner(s);return dict(winner=j,coords=coords,steps=steps,certified=True,recheck=len(active)+len(self.original))
        return dict(winner=int(active[j]),coords=coords,steps=steps,certified=True,recheck=len(active))
