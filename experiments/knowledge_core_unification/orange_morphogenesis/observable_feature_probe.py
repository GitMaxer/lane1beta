"""Detached numerical observability gate for physical feature diagnostics.
Do not infer class information from sub-precision residues. Preserve only
FIT-centered singular directions above declared absolute FP32-scale floor.
No whitening of tiny singular values or use of held labels. This is a
conservative numerical audit, not a rigorous floating point interval
certificate or an inference-time abstention policy.
"""
from dataclasses import dataclass
import numpy as np

def _matrix(X):
    z=np.asarray(X,dtype=np.float64)
    if z.ndim!=2 or len(z)<1 or z.shape[1]<1 or not np.isfinite(z).all():raise ValueError('finite feature matrix required')
    return z

@dataclass(frozen=True)
class ObservableProbe:
    mean: np.ndarray
    basis: np.ndarray
    weight: np.ndarray
    intercept: float
    floor: float
    singular_floor: float
    def predict(self,X):
        z=_matrix(X)
        if z.shape[1]!=len(self.mean):raise ValueError('feature dimensions changed')
        if self.basis.shape[1]==0:return np.zeros(len(z),dtype=int),np.zeros(len(z)),np.zeros(len(z),dtype=bool)
        q=(z-self.mean)@self.basis
        score=q@self.weight+self.intercept
        # A low-amplitude projected field or decision near a numerical
        # floor does not qualify as physical feature discrimination.
        present=np.linalg.norm(q,axis=1)>self.floor
        margin_floor=self.floor*(1.+float(np.linalg.norm(self.weight)))
        qualified=present&(abs(score)>margin_floor)
        return np.where(qualified,np.sign(score),0).astype(int),score,qualified

def fit_observable(X,y,*,floor=1e-5,lam=.01):
    z=_matrix(X);t=np.asarray(y,dtype=np.float64)
    if t.shape!=(len(z),) or not np.isfinite(t).all() or not np.isin(t,(-1.,1.)).all() or not np.isfinite(floor) or not 1e-10<=floor<=.1 or not 0<lam<=100:raise ValueError('bounded probe inputs')
    mu=z.mean(0);c=z-mu
    # floor is a per-row absolute feature length; sqrt(N) converts it to a
    # singular-scale cutoff. This prevents replicated tiny differences
    # from becoming "observable" merely through more observations.
    sf=floor*np.sqrt(len(z))
    _,sv,vt=np.linalg.svd(c,full_matrices=False)
    keep=sv>sf;V=vt[keep].T
    if not keep.any():return ObservableProbe(mu,V,np.zeros(0),0.,floor,sf)
    q=c@V
    W=np.linalg.solve(q.T@q+lam*np.eye(q.shape[1]),q.T@(t-t.mean()))
    return ObservableProbe(mu,V,W,float(t.mean()),floor,sf)
