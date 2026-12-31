"""Quiescent single-writer detached read cache for a qualified compact chart.
One validated immutable ExperienceCore snapshot, one core instance. No
concurrency lock, no ABA guarantee outside the public owner contract.
Explicit requalification is required after any generation publication.
Cache retains an existing immutable blob reference until close.
"""
import numpy as np
from .experience_chart_archive import qualified_unpack
from .reliable_chart_delta import _basis

def frozen(z):
    a=np.asarray(z,dtype=np.float64,order='C')
    return np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape)

class PreparedExperienceChart:
    def __init__(self,core,record,base,receipts,**qualification):
        snapshot=core.snapshot()
        delta=qualified_unpack(core,record,base,receipts,**qualification)
        if core.snapshot() is not snapshot:raise ValueError('owner publication during qualification')
        U=_basis(base);a,b=delta.pair(U)
        self._core=core;self._snapshot=snapshot;self._generation=qualification['expected_generation']
        self._base=frozen(U);self._old=frozen(a);self._new=frozen(b)
    def project(self,core,x,*,expected_generation):
        if self._core is None or core is not self._core or type(expected_generation)is not str or expected_generation!=self._generation or core.snapshot() is not self._snapshot:
            raise ValueError('stale or foreign prepared chart; requalify')
        z=np.asarray(x,dtype=np.float64)
        if z.ndim<1 or z.shape[-1]!=self._base.shape[0] or not np.isfinite(z).all():raise ValueError('finite chart cue')
        out=(z@self._base)@self._base.T+(z@self._new)@self._new.T-(z@self._old)@self._old.T
        if core.snapshot() is not self._snapshot:raise ValueError('owner publication during detached read')
        return out
    def close(self):
        self._core=None;self._snapshot=None;self._base=None;self._old=None;self._new=None
