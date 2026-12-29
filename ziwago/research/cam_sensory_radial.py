"""Experimental local-radius novelty test on attested native input anchors.

Distances are squared unit chord/2 (1-cosine). A radius relative to a
resident neighbor is independent of the query's apparent runner-up gap.
No probability or open-world generalization guarantee.
"""
from __future__ import annotations

import math
from .cam_sensory_geometry import MIN_SEPARATION

RADIAL_KINDS=("nearest","third","query_second")


def radial_metrics(ranks,separations,geometry):
    invalid=dict(valid=False,nearest=None,third=None,query_second=None)
    if not geometry["valid"] or len(ranks)<4:return invalid
    _,score=ranks[0]
    d=sorted(float(separations[eid]) for eid,_ in ranks[1:])
    numerator=max(0.,1.-score)
    q2=1.-ranks[1][1]
    if (not all(math.isfinite(x) for x in d+[numerator,q2])
        or d[0]<=MIN_SEPARATION or q2<=MIN_SEPARATION):return invalid
    return dict(valid=True,nearest=numerator/d[0],third=numerator/d[2],query_second=numerator/q2,
                nearest_scale=d[0],third_scale=d[2],query_second_scale=q2)


def radial_choose(ranks,geometry,radial,policy):
    from .cam_sensory_geometry import geometry_choose
    selected=geometry_choose(ranks,geometry,policy)
    if selected is None or not radial["valid"]:return None
    return selected if radial[policy.radial_kind]<=policy.radial_limit else None
