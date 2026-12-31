"""Conservative accounting of actually observed native eligibility traces by cue owner."""
from __future__ import annotations
import numpy as np
DECAY=.85
class Attribution:
    """Decompose effective native trace increments, not hidden pre-clamp Hebbian drive.

    Existing source components decay. If FP32 rounding puts total carry just
    above the observed nonnegative trace, reduce carry proportionally; assign
    only the remaining effective observed increment to the current source.
    Under saturation lost increments are unidentifiable, never fabricated.
    """
    def __init__(self,x):
        a=np.asarray(x,float)
        if not np.isfinite(a).all() or np.any((a<0)|(a>8)):raise ValueError('native eligibility')
        self.parts={None:a.copy()};self.previous=a.copy()
    def step(self,source,current):
        c=np.asarray(current,float)
        if not isinstance(source,str) or not source or c.shape!=self.previous.shape or not np.isfinite(c).all() or np.any((c<0)|(c>8)):raise ValueError('observed source trace')
        ideal=DECAY*self.previous
        if np.any(c+2e-6<ideal):raise ValueError('trace below physically admissible retained baseline')
        for k in self.parts:self.parts[k]*=DECAY
        total=sum(self.parts.values(),np.zeros_like(c))
        # Rounding reconciliation only; observed carry is never invented.
        ratio=np.ones_like(c);np.divide(c,total,out=ratio,where=total>c)
        for k in self.parts:self.parts[k]*=ratio
        carry=sum(self.parts.values(),np.zeros_like(c));increment=np.maximum(c-carry,0.)
        self.parts[source]=self.parts.get(source,np.zeros_like(c))+increment
        total=sum(self.parts.values(),np.zeros_like(c))
        np.testing.assert_allclose(total,c,rtol=0.,atol=2e-12)
        self.previous=c.copy()
        return dict(effective_increment=increment,source_trace=self.parts[source].copy(),foreign_trace=np.maximum(c-self.parts[source],0.),max_partition_error=float(np.max(abs(total-c))))
