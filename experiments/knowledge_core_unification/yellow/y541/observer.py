"""One real stock step provides the same local diagnostic as a disposable
clone; no predicted/selected tonic change is permitted in this path.
Unsupported local signature is a pre-call refusal. Known native clipping
refusal occurs before the first state write or OU draw, then stock is called
once without diagnostics. Other errors abort the enclosing transaction.
"""
import numpy as np
from experiments.knowledge_core_unification.yellow.y387.local import arr

def observed_stock(pool,call,args,kwargs):
 if pool.cfg.g_d<=0 or len(args)<4 or 'i_ext' in kwargs or kwargs.get('integration_factors') is not None or args[0].device.type!='cpu':
  return call(*args,**kwargs),None,'unsupported local predictor'
 if not np.all(arr(args[3])==1.5):
  return call(*args,**kwargs),None,'stock tonic current expected'
 e=arr(pool.refr)<=0;f={}
 try:
  o=call(*args,**dict(kwargs,integration_factors=f))
 except ValueError as ex:
  if str(ex)!='Clipped or nonfinite dendritic voltage cannot be linearly attributed':raise
  # Native neuron.step: clip guard before self.v_d,self.v_a, before RNG.
  return call(*args,**kwargs),None,str(ex)
 gap=arr(o.v_s_pre_reset)-arr(o.theta_eff)
 slope=arr(f['s_from_d'])/float(pool.cfg.g_d)
 eligible=e&~arr(f['down']).astype(bool);spike=arr(o.s)>0
 if not np.array_equal(spike,eligible&(gap>0)):return o,None,'baseline comparator mismatch'
 return o,(gap,slope,eligible,spike),None
