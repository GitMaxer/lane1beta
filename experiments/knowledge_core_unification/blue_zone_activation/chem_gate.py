"""Chemical sensitivity correction under the same gate rule for all arms.
At reference ATP=1, ADO=0, identical to original geometric benchmark.
Measured physiological state adjusts temperature and per-page operation cost.
No reset, no extra trainable parameters, no label at inference.
"""
import numpy as np
from .fast import LazyReader
class ChemReader(LazyReader):
    def route(self,frame,k=3,energy=1.,ado=0.,policy='adaptive'):
        if frame.mode!=self.mode or not 1<=k<=8 or not np.isfinite([energy,ado]).all():
            raise ValueError('invalid route')
        z=np.r_[frame.h,1.]@self.gate
        if policy=='uniform':z=np.zeros(8)
        elif policy=='permuted':z=z[[3,6,1,7,0,2,5,4]]
        elif policy!='adaptive':raise ValueError(policy)
        # One direct read versus seven nonlinear geometry operators. Positive
        # reserve deficit penalizes cost. Temperature changes even when
        # top-k ordering remains the same. The rule is prospective and
        # deliberately fixed, not learned from native evaluation outcomes.
        cost=(np.ones(8) if self.mode=='embedded' else np.r_[1.,np.full(7,1.5)] if self.mode=='external' else np.array([1.,1.,1.,1.5,1.5,1.5,1.4,1.8]))
        deficit=max(0.,1.-float(energy)+float(ado))
        z=z-.15*deficit*cost
        idx=np.argsort(-z,kind='stable')[:k]
        temperature=2*float(np.clip(float(energy)/(1.+max(0.,float(ado))),.30,1.30))
        weights=np.exp(temperature*(z[idx]-np.max(z[idx])))
        return idx,weights/weights.sum()
