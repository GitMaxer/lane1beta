"""G43 relation-only chart alignment under source-group translation nuisance.

Fit centered observations within each declared FIT group; this is equivalent
to fitting all within-group pair displacements up to group weighting, not
an assertion of independent pair witnesses. Return output overlap only,
not absolute position or a full mean-filled target coordinate.
"""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.reduced_rank_interspace import select_rank_family,RankMap

def group_center(X,groups):
    x=np.asarray(X,dtype=float);g=np.asarray(groups)
    if x.ndim!=2 or g.shape!=(len(x),)or not np.isfinite(x).all()or len(set(g.tolist()))<3:raise ValueError('finite independent grouped input')
    out=np.empty_like(x)
    for k in sorted(set(g.tolist())):
        take=g==k
        if sum(take)<2:raise ValueError('within-group relation requires at least two observed points')
        out[take]=x[take]-x[take].mean(axis=0)
    return out

@dataclass(frozen=True)
class RelativeChart:
    map:RankMap
    mode:str
    execution_permitted:bool=field(default=False,init=False)
    @property
    def map_bytes(self):return self.map.P.nbytes+self.map.Q.nbytes
    @property
    def unknown_rank(self):return self.map.unknown_target_rank
    def displacement(self,left,right):
        x=np.asarray(left,dtype=float);y=np.asarray(right,dtype=float)
        if x.shape!=y.shape or x.shape[-1]!=self.map.P.shape[0]or not np.isfinite(x).all()or not np.isfinite(y).all():raise ValueError('finite same-chart observed source pair')
        return (y-x)@self.map.P

def fit_relative_family(X,Y,groups,*,ranks=(2,4,12),mode='relative'):
    if mode=='relative':x=group_center(X,groups);y=group_center(Y,groups)
    elif mode=='absolute_control':x=np.asarray(X,float);y=np.asarray(Y,float)
    else:raise ValueError('known relation mode')
    selected=select_rank_family(x,y,np.asarray(groups),ranks=ranks,kind='ridge',fractions=(0.,.01,.05,.1,.25,.5,1.))
    return tuple(RelativeChart(m,mode)for m in selected.per_rank),selected.fit_group_scores
