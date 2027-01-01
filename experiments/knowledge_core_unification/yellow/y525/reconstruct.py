"""Fuse repeated actual measurements without cherry-picking. A repeated
coordinate is not a new factual axis; require mutual consistency then
independent partial-simplex closure. Detached reference only."""
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y524.partial import close
def reconstruct(q,m,pin,observations,*,tolerance=1e-4,scope='archive'):
 if not math.isfinite(tolerance) or not 0<tolerance<=1e-4:raise ValueError('fixed physical bound')
 by={};receipts=set()
 for r in observations:
  i=r['position'];v=float(r['value']);rid=r['receipt_sha'];slot=tuple(r['slot'])
  if type(i) is not int or not 0<=i<256 or not math.isfinite(v) or v<=0 or not isinstance(rid,str) or len(rid)!=64 or any(c not in '0123456789abcdef' for c in rid) or len(slot)!=2 or any(type(x) is not int or x<0 for x in slot) or (rid,slot) in receipts:raise ValueError('unique actual physical observation')
  receipts.add((rid,slot));by.setdefault(i,[]).append(v)
 if any(max(v)-min(v)>2*tolerance for v in by.values()):raise ValueError('inconsistent repeated actual measurements')
 pos=tuple(sorted(by));val=np.array([np.mean(by[i],dtype='f8') for i in pos]);return close(q,m,pin,pos,val,tolerance=tolerance,scope=scope)
