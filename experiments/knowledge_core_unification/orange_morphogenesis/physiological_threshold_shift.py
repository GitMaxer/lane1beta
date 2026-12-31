"""M330 bounded source-independent threshold operating-point experiment.
Uses native USNeuronPool.step's existing chemical vth_shift input; native
membrane, threshold comparator, refractory/metabolic latch, and homeostasis
remain active. No output spike/decoder change. Only research process scope.
"""
from contextlib import contextmanager
import math

@contextmanager
def threshold_shift_context(cls):
    original=cls.step
    def step(self,*args,**kw):
        x=float(getattr(self,'orange_threshold_offset',0.))
        if not math.isfinite(x) or not -1.<=x<=1.:raise ValueError('bounded threshold operating point')
        if x==0:return original(self,*args,**kw)
        kw=dict(kw);kw['vth_shift']=float(kw.get('vth_shift',0.))+x
        return original(self,*args,**kw)
    cls.step=step
    try:yield
    finally:cls.step=original
