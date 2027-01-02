"""Independent local metric branches on one current chart; fixed-context mix.

Each branch is a previously fitted one-context numerical model, not an HKB
claim. Zero-share branches are not evaluated. Context changes across ranking
queries are allowed; triangle bounds across different mixtures are not implied.
"""
from dataclasses import dataclass
import numpy as np
from ..goa_orange_geometry.geometry import ContextMetric,_contexts,_finite,_no_collapse
from ..goa_orange_geometry.learned_orientation import OrientedMetric
from ..goa_orange_geometry.reserved_orientation import ReservedOrientation


def model_info(m):
    if type(m)is ContextMetric:return m.source_version,m.chart.width,m.anchor_count,m.evidence_ids
    if type(m)is OrientedMetric:return m.frame.source_version,m.frame.basis.shape[0],len(m.weights),m.evidence_ids
    if type(m)is ReservedOrientation:return m.frame.source_version,m.frame.basis.shape[0],len(m.base_weights),m.seen_evidence_ids
    raise ValueError('known local metric required')


@dataclass(frozen=True,eq=False)
class LocalizedMetric:
    branches:tuple[ContextMetric|OrientedMetric|ReservedOrientation,...]

    def __post_init__(self):
        bs=tuple(self.branches)
        if not 1<=len(bs)<=16:raise ValueError('bounded local context family required')
        info=[model_info(b)for b in bs]
        if any((v,w,c)!=(info[0][0],info[0][1],1)for v,w,c,_ in info):raise ValueError('common exact source chart and single-context models required')
        object.__setattr__(self,'branches',bs)

    @property
    def source_version(self):return model_info(self.branches[0])[0]
    @property
    def width(self):return model_info(self.branches[0])[1]
    @property
    def anchor_count(self):return len(self.branches)
    @property
    def numeric_nbytes(self):return sum(m.numeric_nbytes for m in self.branches)

    def evidence_ids_for(self,c):
        c=_contexts(c,self.anchor_count)
        if c.ndim!=1:raise ValueError('one context mixture required')
        return tuple(sorted({e for i,b in enumerate(self.branches)if c[i]>0 for e in model_info(b)[3]}))

    def squared_distance(self,left,right,context,*,source_version:str):
        if source_version!=self.source_version:raise ValueError('stale family source chart')
        x,y=np.broadcast_arrays(_finite(left,'left coordinate'),_finite(right,'right coordinate'))
        if x.ndim<1 or x.shape[-1]!=self.width:raise ValueError('coordinate width mismatch')
        c=_contexts(context,self.anchor_count);shape=np.broadcast_shapes(x.shape[:-1],c.shape[:-1]);x=np.broadcast_to(x,shape+(self.width,));y=np.broadcast_to(y,shape+(self.width,));c=np.broadcast_to(c,shape+(self.anchor_count,))
        xx=x.reshape(-1,self.width);yy=y.reshape(-1,self.width);cc=c.reshape(-1,self.anchor_count);out=np.zeros(len(xx))
        for k,b in enumerate(self.branches):
            active=cc[:,k]>0
            if not np.any(active):continue
            v=b.squared_distance(xx[active],yy[active],[1.],source_version=source_version)
            out[active]+=cc[active,k]*v
        _finite(out,'local mixture')
        return _no_collapse(out,xx,yy).reshape(shape)
