"""M344 phase-multiplexed endpoint/trajectory fields and observed spike bursts.
Same dimension and energy per tick, independent role-specific components;
sign inversion of pathway component preserves common endpoint geometry.
No spike forcing, answer decoder or output mask.
"""
import numpy as np
def unit(x):
    a=np.asarray(x,float);n=float(np.linalg.norm(a))
    if a.ndim!=1 or not np.isfinite(a).all() or n<=1e-12:raise ValueError('finite nonzero field')
    return a/n
def carrier(endpoint,intermediate,mode,tick,*,half_period=2):
    e=unit(endpoint);i=unit(intermediate)
    if e.shape!=i.shape or type(tick)is not int or tick<0 or type(half_period)is not int or not 1<=half_period<=16 or mode not in ('static','phase','reverse','endpoint'):raise ValueError('bounded role phase')
    if mode=='endpoint':return e
    sign=1. if mode=='static' or ((tick%(2*half_period)<half_period)==(mode=='phase')) else -1.
    return unit(e+sign*.25*i)
def event_burst_features(prefix,spikes,gap=2):
    a=np.asarray(prefix);s=np.asarray(spikes)
    if type(gap)is not int or gap<1 or a.ndim!=2 or s.ndim!=2 or a.shape[1]!=s.shape[1] or len(a)<gap or len(s)<=2*gap or not np.isin(a,[0,1]).all() or not np.isin(s,[0,1]).all():raise ValueError('actual binary spike history')
    h=np.concatenate([a[-gap:],s]).astype(bool);events=np.zeros((len(s)-gap,s.shape[1]),bool);bursts=events.copy()
    for t in range(len(events)):
        k=t+gap;events[t]=h[k]&~h[k-gap:k].any(0);bursts[t]=events[t]&h[k+1:k+1+gap].any(0)
    ec=events.sum(0);bc=bursts.sum(0);return events.astype(float),bursts.astype(float),ec.astype(float),bc.astype(float),bc/np.maximum(ec,1)
