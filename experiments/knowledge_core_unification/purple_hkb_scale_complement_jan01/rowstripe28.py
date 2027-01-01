"""Exact low-peak contiguous rowstripe over source-complete factor universe."""
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import require
from tiled28 import require_current
from search27 import canon,merge
MAX_CELLS=8192
def rowstripe(p):
 require_current(p);no=len(p.a.O);width=p.a.m.width;step=max(1,MAX_CELLS//no);q=np.zeros(width,float);q[p.ix]=p.y;result=canon([],[]);n=0;cells=0
 for first in range(0,len(p.a.A),step):
  end=min(len(p.a.A),first+step);s=((p.a.A[first:end]*q)@p.a.O.T+p.pair_side[first:end,None]+p.obj_side[None,:]).ravel();ids=np.arange(first*no,end*no);result=merge(result,canon(ids,s));n+=len(ids);cells=max(cells,len(ids))
 require(n==p.total(),'incomplete contiguous stripe');require_current(p);return result,dict(products=n,coords=n*width,peak_cells=cells,rows_per_stripe=step)
