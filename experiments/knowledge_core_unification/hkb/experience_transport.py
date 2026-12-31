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

    def read_concordant(self, packet, path, reader, observation, state, *,
                        expected_pin, expected_packet_sha, inverse=False):
        """Require two independent inputs before the ordinary HKB-06 read.

        The caller supplies a pre-existing, source-bound v2 orientation packet.
        No address or cue is filled in from a search result. Both fingerprints
        must come from the observer, independently of the received objects.
        """
        from .attention import Observation, Reader
        from .contract import Query
        from .superposition import address

        require(type(reader) is Reader and reader.core is self._core
                and type(observation) is Observation and type(packet) is bytes,
                "same observer and shared owner")
        require(sha256(packet).hexdigest()==expected_packet_sha, "changed external packet")
        query = Query.parse(packet)
        require(query.provenance==observation.source_sha and query.levels is not None
                and len(query.orientations)==1 and not query.uncertain,
                "independently observed single v2 orientation required")
        location, _, (predicates,width,seed) = self._config
        require(reader.location==location and reader.predicate in predicates and reader.seed==seed,
                "shared context and binding")
        decision = reader.read(observation,state,expected_pin=expected_pin)
        if decision.status!="candidate_only":
            return decision,None
        if decision.candidate!=address(query) or decision.width!=width:
            return decision,None
        require(type(observation.point) is tuple, "immutable observed point")
        if query.micro:
            # Queries may constrain already measured channels, never supply
            # extra measurements via the factual packet.
            observed = {i:reader.sensor.measure(observation.point,j)[1:]
                        for j,(i,_) in enumerate(reader.sensor.axes) if i in decision.measured}
            levels = dict(query.levels)
            if any(observed.get(i)!=(levels[i],p) for i,p in query.micro):
                return decision,None
        require(self._core.digest()==decision.generation, "stale attention")
        frame = self.read(packet, observation.point, path, inverse=inverse)
        require(self._core.digest()==decision.generation, "publication during transport")
        return decision,frame
