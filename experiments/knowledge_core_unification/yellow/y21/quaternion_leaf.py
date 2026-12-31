"""Detached four-context signed-permutation algebra; no source or native authority."""
from __future__ import annotations
import numpy as np
# Left multiplication by quaternion units 1,i,j,k in contiguous 4D blocks.
PERMS=((0,1,2,3),(1,0,3,2),(2,3,0,1),(3,2,1,0))
SIGNS=((1,1,1,1),(-1,1,-1,1),(-1,1,1,-1),(-1,-1,1,1))
def event_action(anchor,axis):
    """Caller must separately bind axis to an exact current contextual source.
    No source string, response, inferred identity, row or authority is accepted.
    """
    if type(axis)is not int or not 0<=axis<4:raise ValueError('explicit bounded context coordinate')
    if type(anchor)is not np.ndarray or anchor.dtype!=np.float32 or anchor.shape!=(64,)or not np.isfinite(anchor).all()or not np.isclose(np.linalg.norm(anchor.astype(np.float64)),1,rtol=0,atol=1e-5):raise ValueError('finite native unit anchor')
    x=anchor.reshape(-1,4)
    return (x[:,PERMS[axis]]*np.asarray(SIGNS[axis],np.float32)).reshape(64)
def verify(anchor):
    a=np.stack([event_action(anchor,i)for i in range(4)]).astype(np.float64);G=a@a.T
    radius=float(anchor.astype(np.float64)@anchor.astype(np.float64))
    if not np.allclose(G,np.eye(4)*radius,rtol=0,atol=2e-15):raise ValueError('orthogonal same-anchor event geometry')
    return G
