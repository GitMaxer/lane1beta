"""M417: confidence-limited dual read metric. No geometry/weight mutation.
Gate selection uses only explicit CAL-A comparisons. CAL-B and old-domain
holdout can only veto; if refused distance preference is exactly fixed HMT.
The gate predicts a source rank, never qualifies a new fact or semantic role.
"""
from dataclasses import dataclass
import numpy as np

TOL=1e-12
@dataclass(frozen=True)
class Gate:
    old_ceiling: float=0.
    ratio: float=0.
    status: str='no_gate'
    fit_gains: int=0
    cal_gains: int=0
    protected_gains: int=0
    cal_losses: int=0
    protected_losses: int=0

def _panel(panel):
    p=np.asarray(panel,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<2 or not np.isfinite(p).all():raise ValueError('finite [n, old margin, new margin, exact sign] panel required')
    if np.any(~np.isin(p[:,2],[-1,0,1])):raise ValueError('exact source sign must be -1/0/1')
    return p

def override(old,new,ceiling,ratio):
    old,new=np.asarray(old),np.asarray(new)
    return (np.sign(old)!=np.sign(new))&(abs(old)<=ceiling+TOL)&(abs(new)>ratio*np.maximum(abs(old),TOL))

def _score(p,ceiling,ratio):
    o,n,s=p.T;mask=override(o,n,ceiling,ratio)&(s!=0)
    gain=int((mask&(o*s<=TOL)&(n*s>TOL)).sum());loss=int((mask&(o*s>TOL)&(n*s<=TOL)).sum());ties=int((override(o,n,ceiling,ratio)&(s==0)).sum())
    return gain,loss,ties,int(mask.sum())

def qualify(fit,cal,protected):
    f,c,p=map(_panel,(fit,cal,protected));best=None
    # Fixed physical units; no HELD- or CAL-B-derived thresholds.
    for threshold in (.0025,.005,.01,.02,.04,.08,.16,.32):
        for ratio in (1.,1.5,2.,3.,4.,8.,16.):
            gains,loss,ties,count=_score(f,threshold,ratio)
            if gains<2 or loss or ties:continue
            rank=(gains,-count,-threshold,ratio)
            if best is None or rank>best[0]:best=(rank,threshold,ratio)
    if best is None:return Gate(status='no_fit_gate')
    rank,threshold,ratio=best;cg,cl,ct,_=_score(c,threshold,ratio);pg,pl,pt,_=_score(p,threshold,ratio)
    status='selected' if cg>=1 and not (cl or ct or pl or pt)else ('cal_rejected' if cg<1 or cl or ct else 'retention_rejected')
    return Gate(threshold,ratio,status,rank[0],cg,pg,cl,pl)

def apply(gate,old,new,*,allow_unqualified=False):
    """Use `allow_unqualified` only for labelled offline counterfactual audit."""
    o,n=np.asarray(old),np.asarray(new)
    if o.shape!=n.shape or not np.isfinite(o).all() or not np.isfinite(n).all():raise ValueError('incompatible finite margins')
    if gate.status!='selected'and not (allow_unqualified and gate.status in ('cal_rejected','retention_rejected')):return o.copy()
    return np.where(override(o,n,gate.old_ceiling,gate.ratio),n,o)
