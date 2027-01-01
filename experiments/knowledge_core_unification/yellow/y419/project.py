"""Exact capped integer water filling, preserving Y395's greedy tie order."""
from __future__ import annotations
import numpy as np
from ..y418.bank import Bank

def project_fast(m,lo,hi,total):
    m=np.asarray(m);lo=np.asarray(lo);hi=np.asarray(hi)
    if any(v.shape!=(16,) or v.dtype.kind not in 'iu' or np.any(v<0) or np.any(v>128) for v in (m,lo,hi)) or np.any(lo>m) or np.any(m>hi) or type(total) is not int or not int(lo.sum())<=total<=int(hi.sum()):raise ValueError('infeasible integer envelope')
    m=m.astype(np.int64);lo=lo.astype(np.int64);hi=hi.astype(np.int64);delta=total-int(m.sum())
    if not delta:return m.reshape(8,2)
    sign=1 if delta>0 else -1;cap=hi-m if sign>0 else m-lo;remaining=abs(delta)
    left=0;right=int(cap.max())
    while left<right:
        mid=(left+right+1)//2
        if int(np.minimum(cap,mid).sum())<=remaining:left=mid
        else:right=mid-1
    extra=np.minimum(cap,left);r=remaining-int(extra.sum());ids=np.flatnonzero(cap>left)
    if not 0<=r<=len(ids):raise ValueError('water-fill remainder')
    extra[ids[:r]]+=1;out=m+sign*extra
    if int(out.sum())!=total or np.any(out<lo) or np.any(out>hi):raise ValueError('water-fill verification')
    return out.reshape(8,2)

class FastBank(Bank):
    def exclude(self,source,*,owner,generation):
        data,receipt=self.envelope(source,owner=owner,generation=generation)
        return project_fast(*data),receipt
