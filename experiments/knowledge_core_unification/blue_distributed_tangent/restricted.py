"""Known-mask restriction of a current learned geometry.

This is exact linear restriction of an already qualified chart, not acquisition
of unknown facets. A partial record is compressed only if its actually
observed coordinates project exactly into the restricted chart (or explicit
sparse residual mode). Cost gate decides whether additional local charts pay.
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from .manifold import Chart,EPS,_issue_chart
from .adaptive import _live

@lru_cache(maxsize=64)
def _restricted_arrays(parent_mask,parent_rank,mean_bytes,axes_bytes,mask):
    # Cache only immutable numeric arrays, never a calibration owner/journal.
    axes=[i for i in range(64) if parent_mask>>i&1]
    idx=[3*j+k for j,i in enumerate(axes) if mask>>i&1 for k in range(3)]
    mean=np.frombuffer(mean_bytes,"<f8")[idx];a=np.frombuffer(axes_bytes,"<f8").reshape(3*parent_mask.bit_count(),parent_rank);u,s,_=np.linalg.svd(a[idx],full_matrices=False)
    rank=int(np.count_nonzero(s>EPS))
    if not 0<rank<len(idx):return None
    # Canonicalize the projected subspace via ordered projected standard
    # basis columns. Avoid arbitrary SVD signs/rotations for repeated read.
    projection=u[:,:rank]@u[:,:rank].T;columns=[]
    for j in range(len(idx)):
        v=projection[:,j].copy()
        for _ in range(2):
            for q in columns:v-=q*(q@v)
        norm=np.linalg.norm(v)
        if norm>1e-10:columns.append(v/norm)
        if len(columns)==rank:break
    require(len(columns)==rank,"restriction basis")
    basis=np.column_stack(columns)
    require(np.max(np.abs(basis.T@basis-np.eye(rank)))<1e-10,"restriction orthogonality")
    return rank,mean.astype("<f8").tobytes(),basis.astype("<f8").tobytes()

def restrict(chart,mask):
    require(type(chart)is Chart and chart.current() and chart.accepted
            and type(mask)is int and 0<mask<1<<64 and mask&~chart.mask==0,"current subset chart")
    if mask==chart.mask:return chart
    result=_restricted_arrays(chart.mask,chart.rank,chart.mean,chart.axes,mask)
    if result is None:return None
    rank,mean_bytes,basis_bytes=result
    proof=sha256(encode(["hkb.chart-restriction.v1",chart.digest,hex(mask)])).hexdigest()
    p=Chart(chart.calibration,chart.epoch,chart.route,mask,rank,mean_bytes,
            basis_bytes,True,chart.fit_error,chart.cal_error,chart.groups,
            proof,"",chart._binding)
    return _issue_chart(Chart(chart.calibration,chart.epoch,chart.route,mask,rank,p.mean,p.axes,True,p.fit_error,p.cal_error,
                 p.groups,proof,p.computed(),chart._binding))

def discover_restrictions(body,predicates,parent_charts,*,max_masks=16):
    require(type(parent_charts)is tuple and all(type(c)is Chart and c.current() for c in parent_charts)
            and type(max_masks)is int and 0<=max_masks<=32,"bounded current parent charts")
    epoch=body._atlas.epoch
    count=Counter((s.key[:5]+(s.key[6],),s.mask) for s,_,_ in _live(body,predicates))
    out=[c for c in parent_charts if c.accepted]
    extras=[]
    for (route,mask),n in sorted(count.items(),key=lambda x:(-x[1],x[0]))[:max_masks]:
        for c in parent_charts:
            if not c.accepted or c.route!=route or mask==c.mask or mask&~c.mask:continue
            r=restrict(c,mask)
            if r is not None:extras.append(r)
    seen=set()
    result=tuple(c for c in (*out,*extras) if not (c.digest in seen or seen.add(c.digest)))
    require(body._atlas.epoch==epoch,"concurrent evidence")
    return result[:64]
