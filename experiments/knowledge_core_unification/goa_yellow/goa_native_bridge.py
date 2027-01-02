"""Join the actual GOA bounded proof/view to a detached RACR handoff.

The local owner supplies a current HKB map getter, and (separately) an owner-
authenticated lookup of the exact native page-role geometry binding. HKB
Ultimate presently stores positive typed observations, not those physical
vectors. Therefore this bridge does not fabricate a mapping or geometry if
that join is unavailable. A verified law callback is mandatory for derived
results; a closed path under a caller-supplied rule is not enough.
"""
from .extraction import GraphView, verify_current_view, ExtractionBudget
from .proofs import ReasonResult, verify, MAX_VIEW_EDGES, MAX_VIEW_SLOTS
from .goa_native import (SnapshotPin, FactPin, Request, Readout, cue_bytes,
                         VERIFIED, MAX_STEPS)


def request_from_reason(view: GraphView, result: ReasonResult, *, cue64,
                        operator: str, uncertainty: float) -> Request:
    """Preserve one unambiguous witness, path order, and all source receipts.

    This is request formation, not proof validation. Multiple endpoints are
    not silently reduced to one. Guard evidence is separately pinned but never
    reshaped into an output lane. Nonverified results yield no proof key or
    geometry-bearing support.
    """
    if type(view) is not GraphView or type(result) is not ReasonResult:
        raise ValueError("actual bounded view and reason result required")
    if len(view.edges) > MAX_VIEW_EDGES or len(view.slots) > MAX_VIEW_SLOTS:
        raise ValueError("bounded proof view required")
    snap = SnapshotPin.from_view(view)
    if (result.owner, result.generation, result.context, result.scope_version,
        result.view_digest) != (snap.owner, snap.generation, snap.context,
                                snap.scope_version, view.view_digest):
        raise ValueError("reason result/view owner or generation mismatch")
    if result.execution_permitted is not False:
        raise ValueError("graph proof cannot confer execution authority")
    cue = cue_bytes(cue64)
    certificate = result.certificate
    if result.status not in VERIFIED:
        return Request(snap, cue, operator, result.status, uncertainty, (), "",
                       reason=result.reason, trace_key=certificate)
    if (result.complete is not True or result.unresolved or result.conflicts or
            len(result.witnesses) != 1):
        raise ValueError("verified route requires one complete unambiguous witness")
    witness, = result.witnesses
    if (result.status == "fact" and witness.rule is not None or
        result.status == "derived" and not witness.rule):
        raise ValueError("wrong direct/derived witness authority")
    # Only the bounded edge inventory is indexed, never the owner's full Map.
    edges = {edge.id: edge for edge in view.edges}
    if len(edges) != len(view.edges):
        raise ValueError("ambiguous evidence identity in view")
    pins_count = 0
    def flatten(hops):
        nonlocal pins_count
        rows = []
        for hop in hops:
            if not hop.receipts:
                raise ValueError("unwitnessed typed hop")
            for receipt in hop.receipts:
                pins_count += 1
                if pins_count > MAX_STEPS:
                    raise ValueError("ordered proof receipt budget exceeded")
                edge = edges.get(receipt.id)
                if edge is None or (edge.subject, edge.predicate, edge.object,
                                     edge.source, edge.version, edge.scope_version) != (
                    hop.subject, hop.predicate, hop.object, receipt.source,
                    receipt.version, receipt.scope_version
                ):
                    raise ValueError("wrong-hop or stale source receipt")
                rows.append(FactPin.from_edge(edge))
        return tuple(rows)
    support, guards = flatten(witness.hops), flatten(witness.guards)
    return Request(snap, cue, operator, result.status, uncertainty, support,
                   certificate, guards, result.reason, certificate)


class ReasonViewOwner:
    """Adapter of existing HKB and proof entrypoints; no second fact store.

    `get_map` must resolve the owner's live immutable HKB Map each time,
    including after a revision. `resolve_lanes` must resolve actual current
    owner-certified geometry for a FactPin; an unbound fact returns (). It is
    a local trust boundary, not a way to accept geometry from the graph result.
    `qualify_law` must check the winning law's independent HKB qualification
    against the current owner. This callback is distinct from graph replay;
    default missing authority refuses derived routes. HKB proof rules remain
    its own responsibility. No callback may write HKB or run native ticks.

    The enclosing owner should use this object through Readout.issue/consume in a synchronous local session. Transport checks end at
    consume: neither proof nor current geometry authorizes physical dosing.
    """
    def __init__(self, *, owner: str, get_map, view: GraphView, result: ReasonResult,
                 cue64, operator: str, uncertainty: float, rules: tuple,
                 extraction_budget: ExtractionBudget, reason_budget: int,
                 resolve_lanes, qualify_law=None, force_rules=False):
        self._get_map = get_map
        self._owner = owner
        self._view = view
        self._result = result
        self._rules = rules
        self._extraction_budget = extraction_budget
        self._reason_budget = reason_budget
        self._resolve_lanes = resolve_lanes
        self._qualify_law = qualify_law
        self._force_rules = force_rules
        self.request = request_from_reason(view, result, cue64=cue64,
                                           operator=operator, uncertainty=uncertainty)
        if self.request.snapshot.owner != owner:
            raise ValueError("foreign proof owner")

    def snapshot(self):
        world = self._get_map()
        context = self._view.context
        return SnapshotPin(self._owner, world.version, context,
                           world.scope_versions.get(context, ""))

    def fact(self, identity):
        world = self._get_map()
        row = world.records.get(identity)
        if row is None or row.origin != "observation" or row.scope != self._view.context:
            return None
        role = world.schema.get(row.role)
        if (role is None or world.entities.get(row.subject) != role.domain or
                world.entities.get(row.obj) != role.target):
            return None
        return FactPin(row.key, row.subject, row.role, row.obj, row.scope, row.source,
                       world.version, 1, "observation", role.functional,
                       world.scope_versions.get(row.scope, ""))

    def verify_proof(self, request):
        if request != self.request or request.status not in VERIFIED:
            return False
        world = self._get_map()
        view_verification = verify_current_view(world, self._view,
                            self._extraction_budget, owner=self._owner)
        if view_verification.ok is not True:
            return False
        if not verify(self._view, self._result, self._rules,
                      current_owner=self._owner, current_generation=world.version,
                      current_scope_version=world.scope_versions.get(self._view.context, ""),
                      budget=self._reason_budget, current_law_versions=world.scope_versions,
                      force_rules=self._force_rules):
            return False
        if request.status == "derived":
            witness, = self._result.witnesses
            rules = tuple(r for r in self._rules if r.id == witness.rule)
            if (len(rules) != 1 or self._qualify_law is None or
                self._qualify_law(world, self._result, rules[0]) is not True):
                return False
        return True

    def lanes(self, fact):
        return self._resolve_lanes(fact)

    def readout(self, **bounds):
        return Readout(self, **bounds)
