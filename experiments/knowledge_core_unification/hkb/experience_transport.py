"""Opt-in Wave 15/16 read over the existing ExperienceCore. No second journal."""
from hashlib import sha256

from ..global_merge.experience_core import ExperienceCore, _current_chart
from ..global_merge.unified_read import UnifiedFrame
from .contract import SPATIAL_QUERY, decode, require
from .navigation_frame import _navigate_pinned
from .transport import RelationMemory


class ExperienceTransport:
    """Single-writer derived cache. Publication or restore always rechecks witnesses."""
    def __init__(self, core, location, operators, *, predicates=("sense",), width=256, seed=9413):
        require(type(core) is ExperienceCore and type(location) is tuple, "typed core and location")
        self._core = core
        self._config = location, operators, (predicates, width, seed)
        self._last = None

    def read(self, packet, view64, path, *, inverse=False, proposal=None, plan=None):
        core = self._core
        stamp = core.digest()
        catalog, body, bindings, scope, atlas = core._active()
        location, operators, key = self._config
        memory = core._read_memory(body, key)
        prior = self._last
        if prior is None or prior.memory is not memory:
            prior = RelationMemory.acquire(memory, location, operators, previous=prior)
            self._last = prior
        nav = _navigate_pinned(body, packet, catalog, view64, atlas, proposal=proposal)
        route = decode(nav.route, 4 << 20)["semantic_spaces"]
        request = decode(packet)
        status = route["status"]
        trajectory = None
        if request["scope"] != scope:
            status = "wrong_scope_navigation"
        elif status == "routed":
            if not _current_chart(catalog, body, bindings, route["active"][0]):
                status = "stale_navigation"
            elif request.get("version") != SPATIAL_QUERY:
                status = "joint_trajectory_unsupported"
            else:
                result = prior.read(packet, path, inverse=inverse, plan=plan)
                require(result.facts == nav.joint.facts, "inconsistent factual lanes")
                status, trajectory = result.status, result.wire()
        require(stamp == core.digest() and nav.atlas_digest == atlas and prior.current(),
                "generation changed during read")
        return UnifiedFrame(sha256(packet).hexdigest(), atlas, prior.generation,
                            prior.theta, status, nav.wire(), trajectory)
