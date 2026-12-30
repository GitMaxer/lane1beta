"""Read-through interop with the shared live UKC / Atlas contract.

The global coordinate chart remains a representation of qualified cells, not
an authority ledger. No extension charts are invented from categorical facts.
"""
import numpy as np
from .space import observation, digest, Route
from ..schema import INDEX
from ...microfield.read_frame import MemoryFrame, read_memory


def base_from_frame(frame):
    if type(frame) is not MemoryFrame:raise TypeError('exact live MemoryFrame')
    x=np.zeros((8,64));k=np.zeros((8,64),bool)
    if frame.identity is not None:
        for c in frame.categories:
            if c.status in ('observed','explicit_absence'):
                i=INDEX[c.label];x[0,i]=1. if c.status=='observed' else -1.;k[0,i]=True
    # Source receipt digest is not a new identity witness. Unknown/conflicts
    # remain masked. No levels, microzones or fine charts fabricated.
    return observation(x,k,digest('live_base',frame.scope,frame.role,frame.identity,frame.anchor_digest,tuple((c.label,c.status,c.pins) for c in frame.categories)))


def live_read(bridge,scope,cues,role,route,*,categories=(),parameters=(),min_groups=2):
    if type(route) is not Route:raise TypeError('exact proposal route')
    return read_memory(bridge,scope,cues,role,categories=categories,parameters=parameters,min_groups=min_groups,shortlist=tuple(h[0] for h in route.hits))
