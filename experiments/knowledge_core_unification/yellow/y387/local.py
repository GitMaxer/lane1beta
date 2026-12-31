"""Exact CPU local disposable predictor; no host tick, no write, no key."""
from copy import copy,deepcopy
import numpy as np
import torch
from .allocator import optimize
def clone_pool(pool):
    c=copy(pool);c.__dict__={}
    for k,v in vars(pool).items():
        if k=='step':continue
        c.__dict__[k]=deepcopy(v)
    return c
def arr(t):
    return t.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def propose(pool,args,kwargs,*,zone,sham=False):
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
    current,r=optimize(gap,slope,eligible,spike,arr(args[0]),priority_sham=sham,zone=zone)
    return current,dict(gap=gap,slope=slope,eligible=eligible,baseline_spikes=spike,**r)
