"""Exact CPU local disposable predictor; no host tick, no write, no key."""
from copy import copy,deepcopy
import numpy as np
import torch
from ..y387.local import clone_pool,arr
from ..y393.fast import fast
def propose(pool,args,kwargs,*,zone,target,sham=False):
    if pool.cfg.g_d<=0 or len(args)<4 or 'i_ext' in kwargs or kwargs.get('integration_factors') is not None:return None,None
    if args[0].device.type!='cpu':return None,None
    original=arr(args[3])
    if not np.all(original==1.5):return None,None
    # Same native pool step but a disposable local clone and exact RNG restore.
    # This is computational overhead, never a physical host tick.
    rng=torch.random.get_rng_state();c=clone_pool(pool);f={}
    try:
        try:o=type(pool).step(c,*args,**dict(kwargs,integration_factors=f))
        except ValueError:return None,None
    finally:torch.random.set_rng_state(rng)
    gap=arr(o.v_s_pre_reset)-arr(o.theta_eff);slope=arr(f['s_from_d'])/float(pool.cfg.g_d)
    m=arr(pool.refr)<=0;down=arr(f['down']).astype(bool);eligible=m&~down
    spike=arr(o.s)>0
    if not np.array_equal(spike,eligible&(gap>0)):return None,None
    priority=arr(args[0]);priority=np.roll(priority,47+14*zone) if sham else priority
    solution,status,shortcut=fast(gap,slope,eligible,priority,target)
    if solution is None:return original,dict(gap=gap,slope=slope,eligible=eligible,baseline_spikes=spike,target=target,shortcut=shortcut,solution_status=status,admitted_mask=False,base_count=int(spike.sum()),predicted_count=int(spike.sum()),l1=0.)
    current,mask,cert=solution
    return current.astype('<f4'),dict(gap=gap,slope=slope,eligible=eligible,baseline_spikes=spike,target=target,shortcut=shortcut,solution_status=status,admitted_mask=True,base_count=int(spike.sum()),predicted_count=int(mask.sum()),l1=float(np.abs(current-1.5).sum()))
