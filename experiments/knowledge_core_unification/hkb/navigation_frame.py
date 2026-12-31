"""Optional Stream A Stage 2 provenance for a joint HKB read. No coordinate casts."""

from dataclasses import dataclass,field
from hashlib import sha256

import numpy as np

from .contract import decode, encode, require, MAX_READ_BYTES
from .joint import Joint, joint_read


def candidate_tree(value):
    """Generated research payload, not a nested execution grant."""
    todo=[value]
    while todo:
        item=todo.pop()
        if isinstance(item,dict):
            require(item.get("execution_permitted",False) is False,"nested candidate cannot grant execution authority")
            todo.extend(item.values())
        elif isinstance(item,list):
            todo.extend(item)
    return value


@dataclass(frozen=True)
class NavigationFrame:
    atlas_digest: str
    view_digest: str
    route: bytes
    joint: Joint
    execution_permitted: bool = field(default=False,init=False)

    def wire(self):
        raw=encode(
            {
                "version": "hkb.navigation.v1",
                "atlas_digest": self.atlas_digest,
                "view_digest": self.view_digest,
                "candidate": candidate_tree(decode(self.route, MAX_READ_BYTES)),
                "read": candidate_tree(decode(self.joint.wire(), MAX_READ_BYTES)),
                "execution_permitted": False,
            }
        )
        require(len(raw)<=MAX_READ_BYTES,"generated navigation frame budget")
        return raw


def _navigate_pinned(body, packet, catalog, view64, generation, *, proposal=None):
    """Internal read on an already pinned generation (not a public authority)."""
    from ..hmce.vsa2_projector.bridge import adaptive_navigation
    joint = joint_read(body, packet)
    context = joint.cues[0][3]["context"]
    route = adaptive_navigation(catalog, view64, context, proposal=proposal)
    require(
        route["version"] == "vsa2.adaptive-navigation.v1"
        and route["authority"] == route["semantic_spaces"]["authority"] == "candidate_only"
        and route["semantic_spaces"]["context"] == context,
        "incompatible candidate",
    )
    fingerprint = sha256(np.asarray(view64,dtype="<f8").tobytes()).hexdigest()
    return NavigationFrame(generation,fingerprint,encode(route),joint)


def navigate_read(body, packet, catalog, view64, *, proposal=None):
    """Read public mutable catalog; verify exact generation before and after."""
    generation=catalog.digest()
    frame=_navigate_pinned(body,packet,catalog,view64,generation,proposal=proposal)
    require(generation==catalog.digest(),"incompatible or stale candidate")
    return frame


def navigation_current(body, packet, catalog, view64, prior, *, proposal=None):
    return (
        type(prior) is NavigationFrame
        and prior.atlas_digest == catalog.digest()
        and prior == navigate_read(body, packet, catalog, view64, proposal=proposal)
    )
