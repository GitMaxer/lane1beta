"""Exploratory exact-chord fallback on nested protected faces.

This is NOT enabled in AGN10E-joint-event-lattice-v1. Every trial uses
the original nonlinear accept callback and strictly more locked cells.
No new physical event, no smaller dose, no risk credit or retroactive pulse.
"""
from copy import copy
import numpy as np
from sealed_fiber import Fiber
from schedule_lock import exact_chord
from agn10_manifold import EPS

def nested_face_chord(tube,direction,target,max_chord,remaining,accept):
    first=exact_chord(tube,direction,target,max_chord,remaining,accept)
    if first is not None:return first,dict(trials=0,rescued=False,locked=0)
    meta=dict(trials=0,rescued=False,locked=0)
    if direction is None or not tube.fiber.active or tube.p.scale<=EPS:return None,meta
    p=tube.p;f=tube.fiber
    chord=min(target/p.scale,max_chord)
    if chord<=EPS:return None,meta
    # Rank locally vulnerable coordinates from the same live antecedent.
    # This is conditional predicted erosion; never read later a posteriori.
    d=f.rotate(direction,chord);m=np.asarray(p.expected(p.physical(d)),float)
    harm=np.maximum(0.,np.sign(tube.mean)*(tube.mean-m))
    risk=tube.risk&f.free&(harm>1e-10)
    ids=np.flatnonzero(risk)
    if not len(ids):return None,meta
    pressure=harm[ids]/np.maximum(tube.reserve[ids],1e-8)
    ids=ids[np.argsort(-pressure,kind="stable")]
    for count in sorted(set(min(len(ids),i) for i in (1,2,4,8))):
        free=f.free.copy();free[ids[:count]]=False
        sub=copy(tube);sub.fiber=Fiber(p.direction,p.u,p.c,free)
        if not sub.fiber.active:continue
        sub.guarded=tube.guarded&free;sub.released=int(sub.guarded.sum())
        w=sub.fiber.steer(direction)
        if w is None:continue
        cap=min(max_chord*min(1.,sub.fiber.radius/f.radius),sub.max_chord(.45))
        meta["trials"]+=1
        # A stronger fiber implies the outer geometry, but explicitly
        # verify newly locked coordinates and the original nonlinear guard.
        def checked(v,y,cost):
            if not np.array_equal(y[~free],tube.base[~free]):return None
            if np.any((y<0)|(y>8)):return None
            if tube.guarded.any():
                m=np.asarray(p.expected(y),float)
                if np.any(np.sign(tube.mean[tube.guarded])*m[tube.guarded]+1e-8<tube.minimum[tube.guarded]):return None
            return accept(v,y,cost)
        best=exact_chord(sub,w,target,cap,remaining,checked)
        if best is not None:
            meta.update(rescued=True,locked=count)
            return best,meta
    return None,meta
