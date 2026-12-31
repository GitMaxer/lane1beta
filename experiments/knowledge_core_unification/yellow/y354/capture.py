"""Strict extraction of current transient basal compartment witness, upstream only."""
import numpy as np
from ..y332.geometry import feature
def current_feature(frame):
    tick=getattr(frame,'tick_id',None);sources=getattr(frame,'mesh_final_source',None);rows=getattr(frame,'basal_compartment_by_zone',None);active=getattr(frame,'active_zone_ids',None)
    if type(tick) is not int or tick<0 or type(rows) is not dict or type(active) is not tuple or set(rows)!=set(active) or any(type(i) is not int or i not in (0,1) for i in active):raise ValueError('missing/malformed physical witness')
    if sources is None or tuple(sources.shape)!=(1,128):raise ValueError('missing native current source map')
    q=sources.detach().cpu().contiguous().numpy()
    if not np.isin(q,(-2,-1,0,1)).all():raise ValueError('source lane')
    for i in np.unique(q[q>=0]):
        if int(i) not in rows:raise ValueError('active source missing actual basal witness')
    if not np.any(q>=0):return None
    a=np.zeros((2,128),dtype='<f4')
    for i,v in rows.items():
        if tuple(v.shape)!=(1,128):raise ValueError('physical basal shape')
        x=v.detach().float().cpu().contiguous().numpy().reshape(128)
        if not np.isfinite(x).all() or np.any(x<0):raise ValueError('physical basal values')
        a[i]=x
    return feature(a,'centered')
